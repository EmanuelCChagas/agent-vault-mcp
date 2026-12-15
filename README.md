# agent-vault-mcp

**Zero-dependency, local-first Coding-Agent Memory Harvester & Diacritic-Insensitive SQLite FTS5 Obsidian MCP Server.**

`agent-vault-mcp` turns high-signal AI coding-agent transcripts (Claude Code and Codex JSONL logs) into structured, human-readable Obsidian Markdown notes while filtering out routine maintenance noise, and exposes your vault over Model Context Protocol (JSON-RPC 2.0 `stdio`).

Built entirely on the **Python 3.10+ standard library** (`sqlite3` with FTS5, `unicodedata`, `urllib.request`, `json`) with **zero third-party runtime dependencies**.

---

## Why This Exists

AI coding agents suffer from **session amnesia**: architectural trade-offs, PostgreSQL indexing gotchas, and collaborator commitments vanish as soon as a terminal session closes.

At the same time, **naive "save everything" memory systems fail** in the opposite direction. Dumping every typo fix, `ruff` lint pass, dependency bump, and raw tool stdout blob into memory pollutes retrieval context and buries high-leverage decisions under noise.

`agent-vault-mcp` solves both problems with two primitives:

1. **A strict 1–5 Importance Gatekeeper** that rejects routine chores (`score < 4`) and only persists durable decisions, post-mortem root causes, and explicit collaborator commitments (`score >= 4`).
2. **A diacritic-insensitive SQLite FTS5 index** (`NFKD` accent folding + `bm25` ranking) paired with an Obsidian vault layout (`Decisions/`, `Knowledge/`, `People/`) so queries like `"integracao decisao"` match `"Integração & Decisão"` immediately.

---

## Architecture

```mermaid
flowchart LR
    Logs["Coding Transcripts (Claude Code & Codex JSONL)"] --> Harvester["Harvester (Idle Filter & Cursor Dedup)"]
    Harvester -->|"User prompts + outcomes"| Gatekeeper["Importance Gatekeeper (1-5 Rubric)"]
    Gatekeeper -->|"Score 1-3: Rejected"| Cursor["cursor.json (No Vault Pollution)"]
    Gatekeeper -->|"Score 4-5: Accepted"| Writer["Atomic Vault Writer"]
    Writer --> Vault["Obsidian Vault (Decisions / Knowledge / People)"]
    Vault -->|"Incremental SHA-256 Sync"| Index["SQLite FTS5 Index (NFKD + BM25)"]
    Index --> MCP["MCP stdio Server (JSON-RPC 2.0)"]
    MCP --> Agents["Claude Code / Codex / MCP Clients"]
```

---

## The 1–5 Importance Gatekeeper Rubric

Only candidates scoring `>= min_importance` (default: `4`) are written to the vault, whether harvested from session logs (`sync`) or submitted live by an agent (`vault_save`).

| Score | Classification | Examples | Action |
| :---: | :--- | :--- | :--- |
| **1** | Trivial Noise | Typo fixes, `prettier`/`ruff`/`eslint` formatting, whitespace, dependency version bumps | **Rejected** |
| **2** | Routine Task | Local bugfix with no systemic insight, standard CRUD wiring, minor test tweak | **Rejected** |
| **3** | Useful Context | Localized debugging note without durable architectural or cross-team impact | **Rejected** |
| **4** | High-Signal Memory | Post-mortem root-cause gotcha, non-obvious DB/protocol constraint, explicit collaborator commitment | **Persisted** |
| **5** | Critical Memory | Explicit architectural decision with trade-offs, breaking API/schema contract, core system invariant | **Persisted** |

- **Offline by default:** `HeuristicGatekeeper` runs 100% locally with deterministic pattern scoring, category classification (`decision` | `knowledge` | `commitment`), and collaborator/tag extraction.
- **Optional LLM evaluator:** `LlmApiGatekeeper` uses stdlib `urllib.request` with OpenAI (`OPENAI_API_KEY`) or Anthropic (`ANTHROPIC_API_KEY`) when `--llm-provider` is passed to `sync`.

---

## Obsidian Vault Layout

```text
<vault>/
├── Decisions/
│   └── 2026-04-02-token-bucket-rate-limiter.md   # Architectural & contract ADRs
├── Knowledge/
│   └── postgres-gin-index-bloat.md               # Gotchas, invariants, post-mortems
├── People/
│   └── João.md                                   # Non-destructive append-only timelines
└── .agent-vault/
    ├── index.db                                  # SQLite FTS5 index (gitignored)
    └── cursor.json                               # Processed transcript SHA-256 cursor
```

- **Incremental SHA-256 Indexing:** Only new or modified `.md` files are re-parsed and re-indexed; deleted notes are automatically pruned from both `notes` and `notes_fts`.
- **Non-Destructive `People/<Name>.md` Updates:** Manual sections (`## Notes`, `## Role`, etc.) are preserved byte-for-byte. Timeline bullets carry `<!-- source_sha256:... -->` markers to guarantee idempotency.

---

## Quickstart

Run the self-contained demo (no installation or external services required):

```bash
PYTHONPATH=src python3 -m agent_vault_mcp demo
```

The demo provisions a temporary Obsidian vault, runs `sync` across 3 synthetic Claude Code and Codex JSONL transcripts (rejecting a routine typo fix at score `1`, persisting a Redis/Postgres rate-limiter decision at score `5`, and recording an accented collaborator commitment), and executes an accent-insensitive FTS5 query (`"integracao decisao"`).

### Install & CLI Usage

```bash
pip install -e .
```

```bash
# Harvest idle sessions (>20m untouched) into your Obsidian vault
agent-vault-mcp sync \
  --vault ~/Obsidian/EngineeringVault \
  --sessions-dir ~/.claude/projects \
  --idle-minutes 20 \
  --min-importance 4

# Preview what would be accepted/rejected without touching disk
agent-vault-mcp sync \
  --vault ~/Obsidian/EngineeringVault \
  --sessions-dir ~/.codex/sessions \
  --dry-run

# Search the vault (diacritic-insensitive FTS5)
agent-vault-mcp search --vault ~/Obsidian/EngineeringVault "decisao integracao"

# Start the JSON-RPC 2.0 stdio MCP server
agent-vault-mcp serve --vault ~/Obsidian/EngineeringVault
```

---

## MCP Server Configuration

### Exposed MCP Tools

| Tool | Arguments | Behavior |
| :--- | :--- | :--- |
| `vault_search` | `query`, `note_type?`, `tag?`, `limit?` | Diacritic-insensitive SQLite FTS5 search with BM25 ranking |
| `vault_person` | `name` | Returns `People/<Name>.md` plus all notes linking `[[Name]]` or listing `name` in `people` |
| `vault_recent` | `days?`, `limit?`, `note_type?` | Lists recent notes within the trailing day window |
| `vault_read` | `path` | Reads a vault-relative Markdown file with strict path-traversal & symlink-escape blocking |
| `vault_save` | `title`, `summary`, `category`, `importance`, `people?`, `tags?`, `source_ref?` | Enforces `importance >= 4`, writes note atomically, and updates FTS5 immediately |

### Claude Code

```bash
claude mcp add agent-vault -- \
  agent-vault-mcp serve --vault /path/to/your/obsidian-vault
```

Or without global installation:

```bash
claude mcp add agent-vault -e PYTHONPATH=/path/to/agent-vault-mcp/src -- \
  python3 -m agent_vault_mcp serve --vault /path/to/your/obsidian-vault
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.agent_vault]
command = "agent-vault-mcp"
args = ["serve", "--vault", "/path/to/your/obsidian-vault"]
```

---

## Development & Verification

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m agent_vault_mcp demo
```

## License

MIT License — see [LICENSE](LICENSE).
