"""JSONL coding-agent transcript harvester for Claude Code and Codex session logs."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .gatekeeper import CandidateMemory, Gatekeeper, GatekeeperResult, HeuristicGatekeeper
from .index import VaultIndex
from .vault_writer import write_memory_note

_NOISY_TAG_RE = re.compile(
    r"<(?:system-reminder|local-command-stdout|command-stdout|tool_output|environment_context)>"
    r".*?"
    r"</(?:system-reminder|local-command-stdout|command-stdout|tool_output|environment_context)>",
    re.DOTALL | re.IGNORECASE,
)
_LARGE_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class HarvestItem:
    """Outcome for a single evaluated transcript file."""

    session_file: str
    status: str  # "accepted" | "rejected" | "skipped_active" | "skipped_cursor" | "skipped_empty"
    score: int = 0
    category: str = ""
    note_path: str = ""
    people_updated: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass(frozen=True)
class HarvestReport:
    """Aggregate report from a `sync` run."""

    scanned: int
    accepted: int
    rejected: int
    skipped_active: int
    skipped_cursor: int
    skipped_empty: int
    dry_run: bool
    items: list[HarvestItem]


def _clean_message_text(text: str) -> str:
    cleaned = _NOISY_TAG_RE.sub("", text)

    def _shrink_fence(match: re.Match[str]) -> str:
        body = match.group(1)
        if body.count("\n") > 12 or len(body) > 800:
            return "[omitted verbose output]"
        return match.group(0)

    cleaned = _LARGE_FENCE_RE.sub(_shrink_fence, cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return _clean_message_text(content)
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                cleaned = _clean_message_text(block)
                if cleaned:
                    parts.append(cleaned)
            elif isinstance(block, dict):
                btype = str(block.get("type") or "").lower()
                if btype in ("text", "input_text", "output_text"):
                    text_val = block.get("text")
                    if isinstance(text_val, str):
                        cleaned = _clean_message_text(text_val)
                        if cleaned:
                            parts.append(cleaned)
        return "\n".join(parts).strip()
    return ""


def _extract_record_date(record: dict[str, Any]) -> str | None:
    for key in ("timestamp", "created_at", "ts"):
        val = record.get(key)
        if isinstance(val, str) and len(val) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}", val):
            return val[:10]
    return None


def parse_transcript(jsonl_path: str | Path) -> tuple[list[str], list[str], str | None]:
    """Parse user prompts and assistant outcomes from Claude Code, Codex, or generic JSONL.

    Returns `(user_prompts, assistant_messages, date_str)`.
    """
    path = Path(jsonl_path)
    user_prompts: list[str] = []
    assistant_messages: list[str] = []
    found_date: str | None = None

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue

            if found_date is None:
                found_date = _extract_record_date(record)

            rec_type = str(record.get("type") or "").lower()

            # Claude Code format: {"type": "user"|"assistant", "message": {"role": ..., "content": ...}}
            if rec_type in ("user", "assistant") and isinstance(record.get("message"), dict):
                msg = record["message"]
                role = str(msg.get("role") or rec_type).lower()
                text = _extract_text_blocks(msg.get("content"))
                if text:
                    if role == "user":
                        user_prompts.append(text)
                    elif role == "assistant":
                        assistant_messages.append(text)
                continue

            # Codex response_item format
            if rec_type == "response_item" and isinstance(record.get("payload"), dict):
                payload = record["payload"]
                if str(payload.get("type") or "").lower() == "message":
                    role = str(payload.get("role") or "").lower()
                    text = _extract_text_blocks(payload.get("content"))
                    if text:
                        if role == "user":
                            user_prompts.append(text)
                        elif role == "assistant":
                            assistant_messages.append(text)
                continue

            # Codex event_msg format
            if rec_type == "event_msg" and isinstance(record.get("payload"), dict):
                payload = record["payload"]
                ev_type = str(payload.get("type") or "").lower()
                msg_text = payload.get("message")
                if isinstance(msg_text, str):
                    cleaned = _clean_message_text(msg_text)
                    if cleaned:
                        if ev_type == "user_message":
                            user_prompts.append(cleaned)
                        elif ev_type == "agent_message":
                            assistant_messages.append(cleaned)
                continue

            # Generic {role, content} format
            role = str(record.get("role") or record.get("speaker") or "").lower()
            if role in ("user", "assistant"):
                raw_content = record.get("content") if "content" in record else record.get("text")
                text = _extract_text_blocks(raw_content)
                if text:
                    if role == "user":
                        user_prompts.append(text)
                    else:
                        assistant_messages.append(text)

    return user_prompts, assistant_messages, found_date


def _derive_title(user_prompts: list[str], assistant_messages: list[str], fallback_stem: str) -> str:
    seed = ""
    if user_prompts:
        seed = user_prompts[0]
    elif assistant_messages:
        seed = assistant_messages[-1]
    if not seed:
        return fallback_stem
    first_line = seed.splitlines()[0].strip().lstrip("#").strip()
    # Strip polite lead-ins for cleaner Obsidian titles
    first_line = re.sub(
        r"^(?:please|can you|could you|help me)\s+", "", first_line, flags=re.IGNORECASE
    )
    sentence = re.split(r"(?<=[.!?])\s+", first_line, maxsplit=1)[0].strip()
    title = sentence or first_line
    if len(title) > 90:
        title = title[:87].rstrip() + "..."
    return title or fallback_stem


def _build_candidate(jsonl_path: Path, source_sha256: str) -> CandidateMemory | None:
    user_prompts, assistant_messages, rec_date = parse_transcript(jsonl_path)
    if not user_prompts and not assistant_messages:
        return None

    date_str = rec_date or datetime.fromtimestamp(
        jsonl_path.stat().st_mtime, tz=timezone.utc
    ).strftime("%Y-%m-%d")

    title = _derive_title(user_prompts, assistant_messages, jsonl_path.stem)
    final_outcome = assistant_messages[-1] if assistant_messages else ""
    primary_prompt = user_prompts[0] if user_prompts else ""

    summary_parts: list[str] = []
    if primary_prompt:
        summary_parts.append(f"**Prompt:** {primary_prompt[:400]}")
    if final_outcome:
        summary_parts.append(f"**Outcome:** {final_outcome[:1200]}")
    summary = "\n\n".join(summary_parts).strip()

    raw_text = "\n\n".join([*user_prompts, *assistant_messages])
    return CandidateMemory(
        title=title,
        summary=summary,
        category="knowledge",
        source_ref=jsonl_path.name,
        source_sha256=source_sha256,
        date=date_str,
        raw_text=raw_text,
    )


def _load_cursor(cursor_path: Path) -> dict[str, Any]:
    if not cursor_path.exists():
        return {"version": 1, "processed": {}}
    try:
        data = json.loads(cursor_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("processed"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"version": 1, "processed": {}}


def _save_cursor(cursor_path: Path, cursor: dict[str, Any]) -> None:
    cursor_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cursor_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cursor, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(cursor_path)


def sync_sessions(
    vault_root: str | Path,
    sessions_dir: str | Path,
    *,
    idle_minutes: float = 20.0,
    min_importance: int = 4,
    dry_run: bool = False,
    gatekeeper: Gatekeeper | None = None,
    now_epoch: float | None = None,
) -> HarvestReport:
    """Harvest idle JSONL transcripts from `sessions_dir` into `vault_root`."""
    vault = Path(vault_root).resolve()
    sessions_path = Path(sessions_dir).resolve()
    cursor_path = vault / ".agent-vault" / "cursor.json"
    cursor = _load_cursor(cursor_path)
    processed_map: dict[str, Any] = cursor["processed"]

    gk: Gatekeeper = gatekeeper or HeuristicGatekeeper(min_importance=min_importance)
    current_time = now_epoch if now_epoch is not None else time.time()
    idle_seconds = max(0.0, float(idle_minutes) * 60.0)

    jsonl_files = sorted(sessions_path.rglob("*.jsonl")) if sessions_path.exists() else []

    items: list[HarvestItem] = []
    accepted = 0
    rejected = 0
    skipped_active = 0
    skipped_cursor = 0
    skipped_empty = 0

    index: VaultIndex | None = None if dry_run else VaultIndex(vault)
    try:
        for file_path in jsonl_files:
            rel_session = file_path.relative_to(sessions_path).as_posix()
            stat = file_path.stat()
            if idle_seconds > 0 and (current_time - stat.st_mtime) < idle_seconds:
                skipped_active += 1
                items.append(
                    HarvestItem(
                        session_file=rel_session,
                        status="skipped_active",
                        reason=f"Modified within {idle_minutes}m idle window.",
                    )
                )
                continue

            raw_bytes = file_path.read_bytes()
            sha256 = hashlib.sha256(raw_bytes).hexdigest()
            if sha256 in processed_map:
                skipped_cursor += 1
                prev = processed_map[sha256]
                items.append(
                    HarvestItem(
                        session_file=rel_session,
                        status="skipped_cursor",
                        score=int(prev.get("score", 0)),
                        category=str(prev.get("category", "")),
                        note_path=str(prev.get("note_path", "")),
                        reason="Already recorded in cursor.",
                    )
                )
                continue

            candidate = _build_candidate(file_path, sha256)
            if candidate is None:
                skipped_empty += 1
                items.append(
                    HarvestItem(
                        session_file=rel_session,
                        status="skipped_empty",
                        reason="No user/assistant messages extracted.",
                    )
                )
                continue

            evaluation: GatekeeperResult = gk.evaluate(candidate)
            if not evaluation.accepted:
                rejected += 1
                items.append(
                    HarvestItem(
                        session_file=rel_session,
                        status="rejected",
                        score=evaluation.score,
                        category=evaluation.category,
                        reason=evaluation.reason,
                    )
                )
                if not dry_run:
                    processed_map[sha256] = {
                        "session_file": rel_session,
                        "status": "rejected",
                        "score": evaluation.score,
                        "category": evaluation.category,
                        "processed_at": datetime.now(timezone.utc).isoformat(),
                    }
                continue

            accepted += 1
            note_path = ""
            people_updated: list[str] = []
            if not dry_run:
                write_res = write_memory_note(
                    vault,
                    title=evaluation.title,
                    summary=evaluation.summary,
                    category=evaluation.category,
                    importance=evaluation.score,
                    people=evaluation.people,
                    tags=evaluation.tags,
                    source_ref=rel_session,
                    source_sha256=sha256,
                    date=candidate.date,
                )
                note_path = write_res.primary_path
                people_updated = write_res.people_updated
                assert index is not None
                if note_path:
                    index.index_file(note_path)
                for p_rel in people_updated:
                    index.index_file(p_rel)
                processed_map[sha256] = {
                    "session_file": rel_session,
                    "status": "accepted",
                    "score": evaluation.score,
                    "category": evaluation.category,
                    "note_path": note_path,
                    "people_updated": people_updated,
                    "processed_at": datetime.now(timezone.utc).isoformat(),
                }

            items.append(
                HarvestItem(
                    session_file=rel_session,
                    status="accepted",
                    score=evaluation.score,
                    category=evaluation.category,
                    note_path=note_path,
                    people_updated=people_updated,
                    reason=evaluation.reason,
                )
            )

        if not dry_run:
            _save_cursor(cursor_path, cursor)
            if index is not None:
                index.sync()
    finally:
        if index is not None:
            index.close()

    return HarvestReport(
        scanned=len(jsonl_files),
        accepted=accepted,
        rejected=rejected,
        skipped_active=skipped_active,
        skipped_cursor=skipped_cursor,
        skipped_empty=skipped_empty,
        dry_run=dry_run,
        items=items,
    )
