"""Comprehensive unit and integration tests for agent-vault-mcp."""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_vault_mcp.cli import main as cli_main
from agent_vault_mcp.gatekeeper import (
    CandidateMemory,
    HeuristicGatekeeper,
    LlmApiGatekeeper,
)
from agent_vault_mcp.harvester import parse_transcript, sync_sessions
from agent_vault_mcp.index import VaultIndex
from agent_vault_mcp.mcp_server import VaultMcpServer
from agent_vault_mcp.normalizer import (
    extract_wikilinks,
    fold_accents,
    parse_frontmatter,
    serialize_frontmatter,
    slugify,
)
from agent_vault_mcp.vault_writer import (
    append_person_timeline,
    sanitize_person_name,
    write_memory_note,
)


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class NormalizerTests(unittest.TestCase):
    def test_fold_accents_and_ligatures(self) -> None:
        self.assertEqual(fold_accents("Integração & Decisão"), "integracao & decisao")
        self.assertEqual(fold_accents("Café Naïve Résumé Øresund"), "cafe naive resume oresund")

    def test_slugify_normalizes_accents_and_punctuation(self) -> None:
        self.assertEqual(slugify("Decisão: API Rate-Limit (v2)!"), "decisao-api-rate-limit-v2")
        self.assertEqual(slugify("   ---   "), "note")
        self.assertLessEqual(len(slugify("a-" * 60, max_length=25)), 25)

    def test_extract_wikilinks_handles_aliases_anchors_and_dedup(self) -> None:
        md = (
            "Met with [[Alice]], [[People/Bob|Bob S.]], and [[Alice#Timeline|Alice]]. "
            "See also [[Decisions/2026-04-01-api|API ADR]]."
        )
        self.assertEqual(
            extract_wikilinks(md),
            ["Alice", "People/Bob", "Decisions/2026-04-01-api"],
        )

    def test_frontmatter_roundtrip_with_special_characters_and_lists(self) -> None:
        original = {
            "type": "decision",
            "title": "API: Rate-Limiting #1 (Token Bucket)",
            "date": "2026-04-01",
            "importance": 5,
            "archived": False,
            "tags": ["api", "rate-limiting", "postgres"],
            "people": ["Alice", "João Silva"],
        }
        serialized = serialize_frontmatter(original)
        parsed, body = parse_frontmatter(serialized + "\n# Heading\nBody text.\n")
        self.assertEqual(parsed, original)
        self.assertEqual(body, "# Heading\nBody text.\n")

    def test_parse_frontmatter_inline_list_and_comments(self) -> None:
        raw = (
            "---\n"
            'title: "Quoted: value" # trailing comment\n'
            "tags: [sqlite, fts5, 'full-text']\n"
            "importance: 4\n"
            "---\n"
            "Body content\n"
        )
        meta, body = parse_frontmatter(raw)
        self.assertEqual(meta["title"], "Quoted: value")
        self.assertEqual(meta["tags"], ["sqlite", "fts5", "full-text"])
        self.assertEqual(meta["importance"], 4)
        self.assertEqual(body, "Body content\n")


class IndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_accent_insensitive_fts5_search_and_filters(self) -> None:
        write_memory_note(
            self.vault,
            title="Decisão de Integração OAuth",
            summary="Adotamos PKCE para integração com provedores externos.",
            category="decision",
            importance=5,
            people=["João"],
            tags=["auth", "integracao"],
            date="2026-04-01",
        )
        write_memory_note(
            self.vault,
            title="PostgreSQL B-Tree Index Pitfall",
            summary="Leading wildcard LIKE queries bypass standard B-Tree indexes.",
            category="knowledge",
            importance=4,
            tags=["postgres", "indexing"],
            date="2026-04-02",
        )

        with VaultIndex(self.vault) as idx:
            idx.sync()
            hits = idx.search("decisao integracao")
            self.assertEqual(len(hits), 2)
            self.assertEqual(hits[0].title, "Decisão de Integração OAuth")
            self.assertIn("Integração", hits[0].raw_snippet + hits[0].title)

            decision_hits = idx.search("decisao integracao", note_type="decision")
            self.assertEqual(len(decision_hits), 1)
            self.assertEqual(decision_hits[0].path, "Decisions/2026-04-01-decisao-de-integracao-oauth.md")

            hits_joao = idx.search("joao")
            self.assertGreaterEqual(len(hits_joao), 1)

            filtered = idx.search("postgres", note_type="knowledge", tag="indexing")
            self.assertEqual(len(filtered), 1)
            self.assertEqual(filtered[0].note_type, "knowledge")

            # Punctuation in user query must never raise FTS5 syntax error.
            self.assertEqual(idx.search("C++ ::: --- ???"), [])

    def test_incremental_sha256_reindex_and_deleted_file_pruning(self) -> None:
        note_path = self.vault / "Knowledge" / "cache-gotcha.md"
        note_path.parent.mkdir(parents=True, exist_ok=True)
        note_path.write_text("---\ntitle: Cache Gotcha\n---\nInitial body.\n", encoding="utf-8")

        with VaultIndex(self.vault) as idx:
            st1 = idx.sync()
            self.assertEqual((st1.added, st1.updated, st1.unchanged, st1.pruned), (1, 0, 0, 0))

            st2 = idx.sync()
            self.assertEqual((st2.added, st2.updated, st2.unchanged, st2.pruned), (0, 0, 1, 0))

            note_path.write_text(
                "---\ntitle: Cache Gotcha\n---\nUpdated invalidation invariant.\n",
                encoding="utf-8",
            )
            st3 = idx.sync()
            self.assertEqual((st3.added, st3.updated, st3.unchanged, st3.pruned), (0, 1, 0, 0))
            self.assertEqual(len(idx.search("invalidation")), 1)

            note_path.unlink()
            st4 = idx.sync()
            self.assertEqual((st4.added, st4.updated, st4.unchanged, st4.pruned), (0, 0, 0, 1))
            self.assertEqual(idx.search("invalidation"), [])

    def test_find_by_person_matches_frontmatter_and_wikilinks(self) -> None:
        write_memory_note(
            self.vault,
            title="Token Bucket ADR",
            summary="Alice led the architecture review.",
            category="decision",
            importance=5,
            people=["Alice"],
            date="2026-04-02",
        )
        manual_note = self.vault / "Knowledge" / "handoff.md"
        manual_note.parent.mkdir(parents=True, exist_ok=True)
        manual_note.write_text(
            "---\ntitle: Handoff Notes\ndate: 2026-04-03\n---\nCoordinate with [[Alice|Alice M.]].\n",
            encoding="utf-8",
        )

        with VaultIndex(self.vault) as idx:
            idx.sync()
            res = idx.find_by_person("alice")
            self.assertIsNotNone(res["profile"])
            self.assertEqual(res["profile"].path, "People/Alice.md")
            mention_paths = {m.path for m in res["mentions"]}
            self.assertIn("Decisions/2026-04-02-token-bucket-adr.md", mention_paths)
            self.assertIn("Knowledge/handoff.md", mention_paths)

    def test_recent_window_and_note_type_filter(self) -> None:
        write_memory_note(
            self.vault,
            title="Old Decision",
            summary="Legacy decision.",
            category="decision",
            importance=5,
            date="2020-01-01",
        )
        write_memory_note(
            self.vault,
            title="Fresh Gotcha",
            summary="Recent SQLite WAL checkpoint insight.",
            category="knowledge",
            importance=4,
        )
        with VaultIndex(self.vault) as idx:
            idx.sync()
            recent_all = idx.recent(days=30, limit=10)
            self.assertEqual([n.title for n in recent_all], ["Fresh Gotcha"])
            self.assertEqual(idx.recent(days=30, note_type="decision"), [])


class VaultWriterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_people_timeline_preserves_manual_sections_and_dedups(self) -> None:
        person_file = self.vault / "People" / "Alice.md"
        person_file.parent.mkdir(parents=True, exist_ok=True)
        initial_content = (
            "---\n"
            "type: person\n"
            "name: Alice\n"
            "---\n\n"
            "# Alice\n\n"
            "## Role\n\n"
            "Staff Backend Engineer (manual section).\n\n"
            "## Timeline\n\n"
            "- **2026-03-01** [note] Joined platform team.\n\n"
            "## Preferences\n\n"
            "Prefers async RFC reviews.\n"
        )
        person_file.write_text(initial_content, encoding="utf-8")

        rel1, written1 = append_person_timeline(
            self.vault,
            "Alice",
            date="2026-04-05",
            category="commitment",
            title="Schema migration",
            summary="Alice committed to ship the zero-downtime migration script.",
            source_sha256="abc123",
            tags=["postgres"],
        )
        self.assertTrue(written1)
        self.assertEqual(rel1, "People/Alice.md")

        # Duplicate with same source_sha256 must be a no-op.
        _, written2 = append_person_timeline(
            self.vault,
            "Alice",
            date="2026-04-05",
            category="commitment",
            title="Schema migration",
            summary="Alice committed to ship the zero-downtime migration script.",
            source_sha256="abc123",
            tags=["postgres"],
        )
        self.assertFalse(written2)

        final_text = person_file.read_text(encoding="utf-8")
        self.assertIn("Staff Backend Engineer (manual section).", final_text)
        self.assertIn("Prefers async RFC reviews.", final_text)
        self.assertEqual(final_text.count("source_sha256:abc123"), 1)
        # Timeline entry must appear before ## Preferences.
        self.assertLess(final_text.index("Schema migration"), final_text.index("## Preferences"))

    def test_collision_handling_and_person_name_sanitization(self) -> None:
        r1 = write_memory_note(
            self.vault,
            title="Shared Slug",
            summary="First insight.",
            category="knowledge",
            importance=4,
            source_sha256="sha-one",
        )
        r2 = write_memory_note(
            self.vault,
            title="Shared Slug",
            summary="Second distinct insight.",
            category="knowledge",
            importance=4,
            source_sha256="sha-two",
        )
        r1_dup = write_memory_note(
            self.vault,
            title="Shared Slug",
            summary="First insight.",
            category="knowledge",
            importance=4,
            source_sha256="sha-one",
        )
        self.assertEqual(r1.primary_path, "Knowledge/shared-slug.md")
        self.assertEqual(r2.primary_path, "Knowledge/shared-slug-2.md")
        self.assertTrue(r1_dup.skipped_duplicate)
        self.assertEqual(sanitize_person_name("../../etc/passwd"), "etc passwd")


class GatekeeperTests(unittest.TestCase):
    def test_heuristic_rejects_noise_and_promotes_high_signal(self) -> None:
        gk = HeuristicGatekeeper(min_importance=4)

        typo = gk.evaluate(
            CandidateMemory(
                title="Fix typo in README",
                summary="Corrected a comment typo and ran prettier formatting.",
                raw_text="Fix typo in README.md and run eslint + prettier formatting.",
            )
        )
        self.assertFalse(typo.accepted)
        self.assertLessEqual(typo.score, 2)

        decision = gk.evaluate(
            CandidateMemory(
                title="Choose FTS5 over external search daemon",
                summary=(
                    "We decided to use SQLite FTS5 instead of an external search service "
                    "because zero-dependency local search avoids daemon operational overhead."
                ),
                raw_text="Architecture decision trade-off over external daemon.",
            )
        )
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.score, 5)
        self.assertEqual(decision.category, "decision")

        gotcha = gk.evaluate(
            CandidateMemory(
                title="Postgres GIN index bloat post-mortem",
                summary=(
                    "Root cause: fastupdate pending list caused tail latency spikes under "
                    "concurrent writes; EXPLAIN ANALYZE revealed lock contention."
                ),
                raw_text="Post-mortem root cause gotcha in Postgres GIN index.",
            )
        )
        self.assertTrue(gotcha.accepted)
        self.assertGreaterEqual(gotcha.score, 4)
        self.assertEqual(gotcha.category, "knowledge")
        self.assertIn("postgres", gotcha.tags)

        commitment = gk.evaluate(
            CandidateMemory(
                title="OAuth migration ownership",
                summary="Bob committed to deliver the OAuth token rotation PR by Friday.",
                raw_text="Collaborator commitment: Bob committed to deliver OAuth migration.",
            )
        )
        self.assertTrue(commitment.accepted)
        self.assertGreaterEqual(commitment.score, 4)
        self.assertEqual(commitment.category, "commitment")
        self.assertIn("Bob", commitment.people)

    def test_llm_api_gatekeeper_openai_and_anthropic_mocked(self) -> None:
        candidate = CandidateMemory(
            title="Connection pool sizing",
            summary="Capped pool at 20 per worker.",
            raw_text="Decided pool limit to avoid Postgres connection exhaustion.",
        )

        openai_payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "score": 5,
                                "category": "decision",
                                "title": "Connection pool sizing",
                                "summary": "Cap Postgres pool at 20 per worker.",
                                "people": ["Alice"],
                                "tags": ["postgres"],
                                "reason": "Critical database stability decision.",
                            }
                        )
                    }
                }
            ]
        }
        with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(openai_payload)):
            gk_oai = LlmApiGatekeeper(provider="openai", api_key="test-key", min_importance=4)
            res = gk_oai.evaluate(candidate)
            self.assertTrue(res.accepted)
            self.assertEqual(res.score, 5)
            self.assertEqual(res.people, ["Alice"])

        anthropic_payload = {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "score": 2,
                            "category": "knowledge",
                            "title": "Minor tweak",
                            "summary": "Routine adjustment.",
                            "people": [],
                            "tags": [],
                            "reason": "Routine change.",
                        }
                    ),
                }
            ]
        }
        with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(anthropic_payload)):
            gk_ant = LlmApiGatekeeper(provider="anthropic", api_key="test-key", min_importance=4)
            res_low = gk_ant.evaluate(candidate)
            self.assertFalse(res_low.accepted)
            self.assertEqual(res_low.score, 2)


class HarvesterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.vault = self.root / "vault"
        self.sessions = self.root / "sessions"
        self.vault.mkdir()
        self.sessions.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_jsonl(self, rel: str, records: list[dict[str, object]], age_minutes: float = 60.0) -> Path:
        target = self.sessions / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        mtime = time.time() - age_minutes * 60.0
        os.utime(target, (mtime, mtime))
        return target

    def test_parse_transcript_strips_tool_noise_for_claude_and_codex(self) -> None:
        claude_file = self._write_jsonl(
            "claude/s1.jsonl",
            [
                {
                    "type": "user",
                    "timestamp": "2026-04-01T12:00:00Z",
                    "message": {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Diagnose deadlock in worker."},
                            {"type": "tool_result", "content": "HUGE RAW STDOUT BLOB"},
                        ],
                    },
                },
                {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "Internal chain"},
                            {"type": "tool_use", "name": "bash", "input": {}},
                            {"type": "text", "text": "Root cause: lock ordering inversion."},
                        ],
                    },
                },
            ],
        )
        u, a, d = parse_transcript(claude_file)
        self.assertEqual(u, ["Diagnose deadlock in worker."])
        self.assertEqual(a, ["Root cause: lock ordering inversion."])
        self.assertEqual(d, "2026-04-01")

        codex_file = self._write_jsonl(
            "codex/s2.jsonl",
            [
                {
                    "type": "response_item",
                    "timestamp": "2026-04-02T08:00:00Z",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Review API schema."}],
                    },
                },
                {
                    "type": "response_item",
                    "payload": {"type": "function_call_output", "output": "NOISY STDOUT"},
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Schema contract finalized."}],
                    },
                },
            ],
        )
        u2, a2, d2 = parse_transcript(codex_file)
        self.assertEqual(u2, ["Review API schema."])
        self.assertEqual(a2, ["Schema contract finalized."])
        self.assertEqual(d2, "2026-04-02")

    def test_sync_idle_filter_cursor_idempotency_and_dry_run(self) -> None:
        self._write_jsonl(
            "active.jsonl",
            [
                {
                    "role": "user",
                    "content": "Architecture decision: use gRPC instead of REST because of streaming.",
                },
                {"role": "assistant", "content": "Decided on gRPC streaming contract."},
            ],
            age_minutes=2.0,
        )
        self._write_jsonl(
            "idle-noise.jsonl",
            [
                {"role": "user", "content": "Fix typo in README."},
                {"role": "assistant", "content": "Fixed comment typo and ran ruff formatting."},
            ],
            age_minutes=45.0,
        )
        self._write_jsonl(
            "idle-decision.jsonl",
            [
                {
                    "role": "user",
                    "content": "Architecture decision: adopt idempotency keys on payment POST endpoints.",
                },
                {
                    "role": "assistant",
                    "content": "We decided to enforce Idempotency-Key headers because retries caused duplicate charges.",
                },
            ],
            age_minutes=45.0,
        )

        # Dry run must not write notes or cursor.json.
        dry = sync_sessions(self.vault, self.sessions, idle_minutes=20.0, dry_run=True)
        self.assertEqual((dry.scanned, dry.accepted, dry.rejected, dry.skipped_active), (3, 1, 1, 1))
        self.assertFalse((self.vault / ".agent-vault" / "cursor.json").exists())
        self.assertFalse((self.vault / "Decisions").exists())

        # Real sync writes accepted note and records both accepted & rejected in cursor.json.
        run1 = sync_sessions(self.vault, self.sessions, idle_minutes=20.0, dry_run=False)
        self.assertEqual((run1.scanned, run1.accepted, run1.rejected, run1.skipped_active), (3, 1, 1, 1))
        self.assertTrue((self.vault / ".agent-vault" / "cursor.json").exists())

        # Second run skips both previously evaluated idle files via cursor.
        run2 = sync_sessions(self.vault, self.sessions, idle_minutes=20.0, dry_run=False)
        self.assertEqual((run2.accepted, run2.rejected, run2.skipped_cursor, run2.skipped_active), (0, 0, 2, 1))


class McpServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_vault_read_blocks_path_traversal_and_hidden_paths(self) -> None:
        write_memory_note(
            self.vault,
            title="Safe Note",
            summary="Readable content.",
            category="knowledge",
            importance=4,
        )
        with VaultMcpServer(self.vault) as srv:
            ok = srv.call_tool("vault_read", {"path": "Knowledge/safe-note.md"})
            self.assertFalse(ok["isError"])
            self.assertIn("Readable content.", ok["content"][0]["text"])

            for bad_path in (
                "../../etc/passwd",
                "../outside.md",
                "/etc/passwd",
                ".agent-vault/index.db",
                "Knowledge/../../etc/passwd",
            ):
                res = srv.call_tool("vault_read", {"path": bad_path})
                self.assertTrue(res["isError"], f"Expected path rejection for {bad_path!r}")

    def test_vault_save_enforces_importance_bar_and_updates_fts(self) -> None:
        with VaultMcpServer(self.vault, min_importance=4) as srv:
            low = srv.call_tool(
                "vault_save",
                {
                    "title": "Minor formatting",
                    "summary": "Ran black.",
                    "category": "knowledge",
                    "importance": 3,
                },
            )
            self.assertTrue(low["isError"])
            self.assertIn("below threshold", low["content"][0]["text"])

            high = srv.call_tool(
                "vault_save",
                {
                    "title": "Decisão de Cache Redis",
                    "summary": "Use TTL jitter to avoid thundering herd.",
                    "category": "decision",
                    "importance": 5,
                    "people": ["Alice"],
                    "tags": ["caching"],
                },
            )
            self.assertFalse(high["isError"])

            search_res = srv.call_tool("vault_search", {"query": "decisao ttl", "note_type": "decision"})
            self.assertFalse(search_res["isError"])
            payload = json.loads(search_res["content"][0]["text"])
            self.assertEqual(payload["count"], 1)
            self.assertEqual(payload["results"][0]["title"], "Decisão de Cache Redis")

            # Unfiltered search finds both the Decision note and Alice's People timeline note.
            all_res = srv.call_tool("vault_search", {"query": "decisao ttl"})
            all_payload = json.loads(all_res["content"][0]["text"])
            self.assertEqual(all_payload["count"], 2)

    def test_full_stdio_jsonrpc_roundtrip(self) -> None:
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "vault_save",
                    "arguments": {
                        "title": "Integração Webhook",
                        "summary": "Sign payloads with HMAC-SHA256.",
                        "category": "decision",
                        "importance": 5,
                        "people": ["Bob"],
                        "tags": ["security"],
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "vault_search", "arguments": {"query": "integracao hmac"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "vault_person", "arguments": {"name": "bob"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "vault_recent", "arguments": {"days": 7}},
            },
        ]
        stdin_buf = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
        stdout_buf = io.StringIO()

        with VaultMcpServer(self.vault) as srv:
            srv.serve_stdio(stdin=stdin_buf, stdout=stdout_buf)

        responses = [json.loads(line) for line in stdout_buf.getvalue().strip().splitlines()]
        # 7 responses because notifications/initialized has no id and emits nothing.
        self.assertEqual([r["id"] for r in responses], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(responses[0]["result"]["serverInfo"]["name"], "agent-vault-mcp")
        tool_names = [t["name"] for t in responses[2]["result"]["tools"]]
        self.assertEqual(
            tool_names,
            ["vault_search", "vault_person", "vault_recent", "vault_read", "vault_save"],
        )
        search_payload = json.loads(responses[4]["result"]["content"][0]["text"])
        self.assertEqual(search_payload["count"], 2)
        self.assertEqual(search_payload["results"][0]["note_type"], "decision")
        person_payload = json.loads(responses[5]["result"]["content"][0]["text"])
        self.assertEqual(person_payload["profile"]["path"], "People/Bob.md")
        self.assertEqual(len(person_payload["mentions"]), 1)
        recent_payload = json.loads(responses[6]["result"]["content"][0]["text"])
        self.assertGreaterEqual(recent_payload["count"], 2)


    def test_vault_read_blocks_symlink_escape(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as ext:
            ext.write("secret outside vault\n")
            ext_path = Path(ext.name)
        try:
            link_path = self.vault / "Knowledge" / "escape.md"
            link_path.parent.mkdir(parents=True, exist_ok=True)
            link_path.symlink_to(ext_path)
            with VaultMcpServer(self.vault) as srv:
                res = srv.call_tool("vault_read", {"path": "Knowledge/escape.md"})
                self.assertTrue(res["isError"])
        finally:
            ext_path.unlink(missing_ok=True)

    def test_vault_save_commitment_updates_people_timeline(self) -> None:
        with VaultMcpServer(self.vault) as srv:
            res = srv.call_tool(
                "vault_save",
                {
                    "title": "API v2 Schema Review",
                    "summary": "Alice will review the OpenAPI diff before release.",
                    "category": "commitment",
                    "importance": 4,
                    "people": ["Alice"],
                    "tags": ["api"],
                },
            )
            self.assertFalse(res["isError"])
            data = json.loads(res["content"][0]["text"])
            self.assertEqual(data["primary_path"], "People/Alice.md")
            person = srv.call_tool("vault_person", {"name": "Alice"})
            person_data = json.loads(person["content"][0]["text"])
            self.assertIn("API v2 Schema Review", person_data["profile_content"])


class CliTests(unittest.TestCase):
    def test_cli_demo_exits_zero(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("accepted=2, rejected=1", out)
        self.assertIn("Integração & Decisão", out)

    def test_cli_sync_and_search_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vault = root / "vault"
            sessions = root / "sessions"
            vault.mkdir()
            sessions.mkdir()
            (sessions / "s.jsonl").write_text(
                json.dumps(
                    {
                        "role": "user",
                        "content": "Post-mortem root cause: connection pool deadlock in Postgres.",
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "role": "assistant",
                        "content": "Root cause was holding transaction locks across HTTP calls.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            buf_sync = io.StringIO()
            with patch("sys.stdout", buf_sync):
                c1 = cli_main(
                    ["sync", "--vault", str(vault), "--sessions-dir", str(sessions), "--idle-minutes", "0"]
                )
            self.assertEqual(c1, 0)
            self.assertIn("accepted=1", buf_sync.getvalue())

            buf_search = io.StringIO()
            with patch("sys.stdout", buf_search):
                c2 = cli_main(["search", "--vault", str(vault), "deadlock postgres"])
            self.assertEqual(c2, 0)
            self.assertIn("connection pool deadlock", buf_search.getvalue())


if __name__ == "__main__":
    unittest.main()
