"""Command-line interface for agent-vault-mcp."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from .gatekeeper import Gatekeeper, HeuristicGatekeeper, LlmApiGatekeeper
from .harvester import sync_sessions
from .index import VaultIndex
from .mcp_server import VaultMcpServer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-vault-mcp",
        description="Local-first Coding-Agent Memory Harvester & Diacritic-Insensitive Obsidian MCP Server.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run the JSON-RPC 2.0 stdio MCP server.")
    p_serve.add_argument("--vault", required=True, help="Path to the Obsidian vault directory.")
    p_serve.add_argument(
        "--min-importance",
        type=int,
        default=4,
        help="Minimum importance score (1-5) enforced by vault_save (default: 4).",
    )

    p_sync = sub.add_parser("sync", help="Harvest idle JSONL transcripts into the vault.")
    p_sync.add_argument("--vault", required=True, help="Path to the Obsidian vault directory.")
    p_sync.add_argument(
        "--sessions-dir",
        required=True,
        help="Directory containing Claude Code or Codex JSONL session logs.",
    )
    p_sync.add_argument(
        "--idle-minutes",
        type=float,
        default=20.0,
        help="Skip files modified within this many minutes (default: 20).",
    )
    p_sync.add_argument(
        "--min-importance",
        type=int,
        default=4,
        help="Minimum gatekeeper score (1-5) required to persist a note (default: 4).",
    )
    p_sync.add_argument(
        "--llm-provider",
        choices=["openai", "anthropic"],
        default=None,
        help="Optional LLM API provider for gatekeeper evaluation (uses env API key).",
    )
    p_sync.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate transcripts without writing notes, index entries, or cursor updates.",
    )

    p_search = sub.add_parser("search", help="Search the vault with accent-insensitive FTS5.")
    p_search.add_argument("--vault", required=True, help="Path to the Obsidian vault directory.")
    p_search.add_argument("query", help="Search query string.")
    p_search.add_argument("--note-type", default=None, help="Filter by note type.")
    p_search.add_argument("--tag", default=None, help="Filter by tag.")
    p_search.add_argument("--limit", type=int, default=10, help="Max results (default: 10).")

    sub.add_parser(
        "demo",
        help="Run a self-contained demo with synthetic JSONL transcripts and accent-insensitive FTS5 search.",
    )
    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    with VaultMcpServer(args.vault, min_importance=args.min_importance) as server:
        server.serve_stdio()
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    gatekeeper: Gatekeeper
    if args.llm_provider:
        gatekeeper = LlmApiGatekeeper(
            provider=args.llm_provider,
            min_importance=args.min_importance,
        )
    else:
        gatekeeper = HeuristicGatekeeper(min_importance=args.min_importance)

    report = sync_sessions(
        args.vault,
        args.sessions_dir,
        idle_minutes=args.idle_minutes,
        min_importance=args.min_importance,
        dry_run=args.dry_run,
        gatekeeper=gatekeeper,
    )
    mode = "DRY-RUN " if report.dry_run else ""
    print(
        f"{mode}Sync complete: scanned={report.scanned}, accepted={report.accepted}, "
        f"rejected={report.rejected}, skipped_active={report.skipped_active}, "
        f"skipped_cursor={report.skipped_cursor}, skipped_empty={report.skipped_empty}"
    )
    for item in report.items:
        dest = f" -> {item.note_path}" if item.note_path else ""
        print(f"  [{item.status.upper()} score={item.score}] {item.session_file}{dest} ({item.reason})")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    with VaultIndex(args.vault) as idx:
        idx.sync()
        results = idx.search(
            args.query,
            note_type=args.note_type,
            tag=args.tag,
            limit=args.limit,
        )
    if not results:
        print(f"No matches for query: {args.query!r}")
        return 0
    for rank, rec in enumerate(results, start=1):
        tags_str = ", ".join(rec.tags) if rec.tags else "-"
        print(
            f"{rank}. [{rec.note_type}] {rec.title} ({rec.path}) "
            f"| date={rec.date} | score={rec.score} | tags={tags_str}"
        )
        print(f"   {rec.raw_snippet}")
    return 0


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_demo() -> int:
    """Create a temp vault, sync 3 synthetic transcripts, and run an accent-insensitive search."""
    with tempfile.TemporaryDirectory(prefix="agent-vault-demo-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        vault_dir = tmp_root / "vault"
        sessions_dir = tmp_root / "sessions"
        vault_dir.mkdir(parents=True, exist_ok=True)

        # 1) Routine typo & lint fix (Claude Code shape) -> expected score 1 (rejected)
        _write_jsonl(
            sessions_dir / "claude" / "session-01-typo.jsonl",
            [
                {
                    "type": "user",
                    "timestamp": "2026-04-01T10:00:00Z",
                    "message": {
                        "role": "user",
                        "content": "Fix a typo in README.md and run ruff formatting.",
                    },
                },
                {
                    "type": "assistant",
                    "timestamp": "2026-04-01T10:01:00Z",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": "Fixed the comment typo in README.md and applied ruff formatting.",
                            }
                        ],
                    },
                },
            ],
        )

        # 2) Architectural decision (Claude Code shape) -> expected score 5 (accepted)
        _write_jsonl(
            sessions_dir / "claude" / "session-02-decision.jsonl",
            [
                {
                    "type": "user",
                    "timestamp": "2026-04-02T14:15:00Z",
                    "message": {
                        "role": "user",
                        "content": (
                            "Architecture decision: choose token-bucket rate limiting in Redis "
                            "with PostgreSQL fallback instead of fixed-window counters."
                        ),
                    },
                },
                {
                    "type": "assistant",
                    "timestamp": "2026-04-02T14:18:00Z",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "We decided on a distributed token-bucket rate limiter over "
                                    "fixed-window counters because burst boundaries caused 2x "
                                    "traffic spikes. Added a composite B-tree index on "
                                    "(tenant_id, bucket_key) in Postgres for durable quota fallback."
                                ),
                            }
                        ],
                    },
                },
            ],
        )

        # 3) Collaborator commitment with accents (Codex shape) -> expected score 4 (accepted)
        _write_jsonl(
            sessions_dir / "codex" / "session-03-commitment.jsonl",
            [
                {
                    "type": "response_item",
                    "timestamp": "2026-04-03T09:30:00Z",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": (
                                    "João committed to deliver the OAuth Integração & Decisão "
                                    "spec with Alice by Friday."
                                ),
                            }
                        ],
                    },
                },
                {
                    "type": "response_item",
                    "timestamp": "2026-04-03T09:32:00Z",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": (
                                    "Recorded commitment: João agreed to finalize the OAuth "
                                    "integração contract and Alice will review the schema migration "
                                    "before Friday."
                                ),
                            }
                        ],
                    },
                },
            ],
        )

        print("=== agent-vault-mcp Demo ===")
        print(f"Temporary vault: {vault_dir}\n")
        report = sync_sessions(
            vault_dir,
            sessions_dir,
            idle_minutes=0.0,
            min_importance=4,
        )
        print(
            f"1) Harvest Summary: scanned={report.scanned}, accepted={report.accepted}, "
            f"rejected={report.rejected}"
        )
        for item in report.items:
            dest = f" -> {item.note_path}" if item.note_path else ""
            people_note = (
                f" (people: {', '.join(item.people_updated)})" if item.people_updated else ""
            )
            print(
                f"   - {item.session_file}: {item.status.upper()} "
                f"[score={item.score}, category={item.category or '-'}]{dest}{people_note}"
            )

        query = "integracao decisao"
        print(f"\n2) Accent-Insensitive FTS5 Search for query={query!r}:")
        with VaultIndex(vault_dir) as idx:
            hits = idx.search(query, limit=5)
            for rank, rec in enumerate(hits, start=1):
                print(
                    f"   {rank}. [{rec.note_type}] {rec.title} ({rec.path}) "
                    f"| score={rec.score} | people={rec.people}"
                )
                print(f"      snippet: {rec.raw_snippet}")

        print("\nDemo completed cleanly.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "sync":
        return _cmd_sync(args)
    if args.command == "search":
        return _cmd_search(args)
    if args.command == "demo":
        return run_demo()
    parser.print_help(sys.stderr)
    return 2
