"""JSON-RPC 2.0 stdio Model Context Protocol (MCP) server for agent-vault-mcp."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .index import NoteRecord, VaultIndex
from .vault_writer import write_memory_note

SUPPORTED_PROTOCOL_VERSION = "2024-11-05"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "vault_search",
        "description": (
            "Search the Obsidian memory vault using diacritic-insensitive SQLite FTS5 BM25 ranking."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query (accent-insensitive, e.g. 'decisao integracao').",
                },
                "note_type": {
                    "type": "string",
                    "description": "Optional note type filter: decision, knowledge, commitment, or person.",
                },
                "tag": {
                    "type": "string",
                    "description": "Optional tag filter (without leading '#').",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default 10).",
                    "default": 10,
                    "minimum": 1,
                    "maximum": 100,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "vault_person",
        "description": (
            "Retrieve a collaborator's People/<Name>.md profile and every vault note "
            "linking [[Name]] or listing them in frontmatter."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Collaborator name (accent- and case-insensitive).",
                },
            },
            "required": ["name"],
        },
    },
    {
        "name": "vault_recent",
        "description": "List recently created or updated notes within a trailing day window.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "Trailing days window (default 14).",
                    "default": 14,
                    "minimum": 1,
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of notes to return (default 20).",
                    "default": 20,
                    "minimum": 1,
                    "maximum": 100,
                },
                "note_type": {
                    "type": "string",
                    "description": "Optional note type filter: decision, knowledge, commitment, or person.",
                },
            },
        },
    },
    {
        "name": "vault_read",
        "description": "Read the full Markdown content of a note by vault-relative path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Vault-relative path (e.g. 'Decisions/2026-04-01-rate-limiter.md').",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "vault_save",
        "description": (
            "Persist a durable memory note into Decisions/, Knowledge/, or People/ timelines. "
            "Enforces the importance >= 4 gatekeeper bar and updates the FTS5 index immediately."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Concise note title."},
                "summary": {"type": "string", "description": "Markdown summary of decision/gotcha/commitment."},
                "category": {
                    "type": "string",
                    "enum": ["decision", "knowledge", "commitment"],
                    "description": "Memory category.",
                },
                "importance": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5,
                    "description": "1-5 importance score (must be >= 4 to be saved).",
                },
                "people": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional collaborator names associated with this memory.",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional topic tags.",
                },
                "source_ref": {
                    "type": "string",
                    "description": "Optional source transcript or ticket reference.",
                },
            },
            "required": ["title", "summary", "category", "importance"],
        },
    },
]


def resolve_vault_path_safe(vault_root: Path, raw_rel_path: str) -> Path:
    """Resolve `raw_rel_path` strictly inside `vault_root`, blocking traversal and escapes."""
    if not isinstance(raw_rel_path, str) or not raw_rel_path.strip():
        raise ValueError("Path must be a non-empty vault-relative string.")

    cleaned = raw_rel_path.strip().replace("\\", "/")
    candidate = Path(cleaned)
    if candidate.is_absolute() or cleaned.startswith("/"):
        raise PermissionError(f"Absolute paths are forbidden: {raw_rel_path!r}")
    if ".." in candidate.parts:
        raise PermissionError(f"Path traversal is forbidden: {raw_rel_path!r}")

    root_resolved = vault_root.resolve()
    target_resolved = (root_resolved / candidate).resolve()
    if not target_resolved.is_relative_to(root_resolved) or target_resolved == root_resolved:
        raise PermissionError(f"Path escapes vault root: {raw_rel_path!r}")

    rel_parts = target_resolved.relative_to(root_resolved).parts
    if any(part.startswith(".") for part in rel_parts):
        raise PermissionError(f"Hidden internal paths cannot be read: {raw_rel_path!r}")

    return target_resolved


def _record_to_dict(rec: NoteRecord) -> dict[str, Any]:
    return asdict(rec)


def _tool_ok(payload: Any) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, ensure_ascii=False)
    return {
        "content": [{"type": "text", "text": text}],
        "isError": False,
    }


def _tool_err(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    }


class VaultMcpServer:
    """Stateful MCP JSON-RPC 2.0 handler backed by an Obsidian vault and VaultIndex."""

    def __init__(self, vault_root: str | Path, *, min_importance: int = 4) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.vault_root.mkdir(parents=True, exist_ok=True)
        self.min_importance = min_importance
        self.index = VaultIndex(self.vault_root)
        self.index.sync()

    def close(self) -> None:
        self.index.close()

    def __enter__(self) -> VaultMcpServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def read_note(self, path: str) -> str:
        """Read a Markdown note inside the vault with strict path-traversal enforcement."""
        target = resolve_vault_path_safe(self.vault_root, path)
        if not target.is_file():
            raise FileNotFoundError(f"Note not found: {path}")
        return target.read_text(encoding="utf-8")

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch an MCP `tools/call` invocation."""
        args = arguments or {}
        if not isinstance(args, dict):
            return _tool_err("Invalid tool arguments: expected JSON object.")

        if name == "vault_search":
            query = args.get("query")
            if not isinstance(query, str):
                return _tool_err("Missing required string argument 'query'.")
            note_type = args.get("note_type")
            tag = args.get("tag")
            limit = int(args.get("limit", 10))
            self.index.sync()
            hits = self.index.search(query, note_type=note_type, tag=tag, limit=limit)
            return _tool_ok({"count": len(hits), "results": [_record_to_dict(h) for h in hits]})

        if name == "vault_person":
            person_name = args.get("name")
            if not isinstance(person_name, str) or not person_name.strip():
                return _tool_err("Missing required string argument 'name'.")
            self.index.sync()
            res = self.index.find_by_person(person_name)
            profile: NoteRecord | None = res["profile"]
            profile_content: str | None = None
            if profile is not None:
                try:
                    profile_content = self.read_note(profile.path)
                except OSError:
                    profile_content = None
            return _tool_ok(
                {
                    "name": res["name"],
                    "profile": _record_to_dict(profile) if profile else None,
                    "profile_content": profile_content,
                    "mentions": [_record_to_dict(m) for m in res["mentions"]],
                }
            )

        if name == "vault_recent":
            days = int(args.get("days", 14))
            limit = int(args.get("limit", 20))
            note_type = args.get("note_type")
            self.index.sync()
            notes = self.index.recent(days=days, limit=limit, note_type=note_type)
            return _tool_ok({"count": len(notes), "results": [_record_to_dict(n) for n in notes]})

        if name == "vault_read":
            rel_path = args.get("path")
            if not isinstance(rel_path, str):
                return _tool_err("Missing required string argument 'path'.")
            try:
                content = self.read_note(rel_path)
            except (PermissionError, ValueError, FileNotFoundError) as exc:
                return _tool_err(f"Error reading path {rel_path!r}: {exc}")
            return _tool_ok({"path": rel_path, "content": content})

        if name == "vault_save":
            title = args.get("title")
            summary = args.get("summary")
            category = args.get("category")
            importance = args.get("importance")
            if not isinstance(title, str) or not title.strip():
                return _tool_err("Missing required non-empty string 'title'.")
            if not isinstance(summary, str) or not summary.strip():
                return _tool_err("Missing required non-empty string 'summary'.")
            if not isinstance(category, str) or category.strip().lower() not in (
                "decision",
                "knowledge",
                "commitment",
            ):
                return _tool_err("'category' must be one of: decision, knowledge, commitment.")
            try:
                imp_int = int(importance)
            except (TypeError, ValueError):
                return _tool_err("'importance' must be an integer between 1 and 5.")
            if not 1 <= imp_int <= 5:
                return _tool_err("'importance' must be between 1 and 5.")
            if imp_int < self.min_importance:
                return _tool_err(
                    f"Rejected by gatekeeper: importance {imp_int} is below threshold {self.min_importance}."
                )

            people = [str(p) for p in args.get("people", [])] if isinstance(args.get("people"), list) else []
            tags = [str(t) for t in args.get("tags", [])] if isinstance(args.get("tags"), list) else []
            source_ref = str(args.get("source_ref") or "mcp:vault_save")

            write_res = write_memory_note(
                self.vault_root,
                title=title,
                summary=summary,
                category=category,
                importance=imp_int,
                people=people,
                tags=tags,
                source_ref=source_ref,
            )
            if write_res.primary_path:
                self.index.index_file(write_res.primary_path)
            for p_rel in write_res.people_updated:
                self.index.index_file(p_rel)

            return _tool_ok(
                {
                    "saved": True,
                    "primary_path": write_res.primary_path,
                    "people_updated": write_res.people_updated,
                    "skipped_duplicate": write_res.skipped_duplicate,
                    "category": category.strip().lower(),
                    "importance": imp_int,
                }
            )

        return _tool_err(f"Unknown tool: {name}")

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request or notification.

        Returns `None` for notifications (messages without an `id`).
        """
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": msg.get("id") if isinstance(msg, dict) else None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }

        has_id = "id" in msg and msg["id"] is not None
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params")

        if not isinstance(method, str):
            if not has_id:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing method"},
            }

        # Notifications have no id and expect no JSON-RPC response.
        if not has_id or method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_proto = (
                params.get("protocolVersion")
                if isinstance(params, dict) and isinstance(params.get("protocolVersion"), str)
                else SUPPORTED_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_proto or SUPPORTED_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "agent-vault-mcp",
                        "version": __version__,
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOL_DEFINITIONS},
            }

        if method == "tools/call":
            if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: missing tool name"},
                }
            tool_result = self.call_tool(params["name"], params.get("arguments"))
            return {"jsonrpc": "2.0", "id": req_id, "result": tool_result}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Run the blocking line-delimited JSON-RPC 2.0 loop over stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout

        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            response = self.handle_message(msg)
            if response is not None:
                out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                out_stream.flush()
