"""SQLite FTS5 vault index with diacritic folding and incremental SHA-256 sync."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .normalizer import extract_wikilinks, fold_accents, parse_frontmatter

_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[-_]|$)")
_H1_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class IndexStats:
    """Summary of an incremental vault re-index pass."""

    added: int = 0
    updated: int = 0
    unchanged: int = 0
    pruned: int = 0


@dataclass(frozen=True)
class NoteRecord:
    """Indexed metadata and snippet for a single Markdown note."""

    path: str
    note_type: str
    title: str
    date: str
    importance: int
    tags: list[str]
    people: list[str]
    wikilinks: list[str]
    source_ref: str
    source_sha256: str
    raw_snippet: str
    score: float = 0.0


def _infer_note_type(meta: dict[str, Any], rel_path: str) -> str:
    raw = meta.get("type") or meta.get("category")
    if isinstance(raw, str) and raw.strip():
        val = fold_accents(raw.strip())
        if val in ("people", "person"):
            return "person"
        if val in ("decisions", "decision"):
            return "decision"
        if val in ("knowledge", "note", "commitment"):
            return val
        return val
    top = rel_path.split("/", 1)[0].lower() if "/" in rel_path else ""
    if top == "decisions":
        return "decision"
    if top == "knowledge":
        return "knowledge"
    if top == "people":
        return "person"
    return "note"


def _infer_title(meta: dict[str, Any], body: str, rel_path: str) -> str:
    raw_title = meta.get("title") or meta.get("name")
    if isinstance(raw_title, str) and raw_title.strip():
        return raw_title.strip()
    h1_match = _H1_RE.search(body)
    if h1_match:
        return h1_match.group(1).strip()
    stem = Path(rel_path).stem
    date_match = _DATE_PREFIX_RE.match(stem)
    if date_match and len(stem) > len(date_match.group(0)):
        return stem[len(date_match.group(0)) :].replace("-", " ").strip() or stem
    return stem


def _infer_date(meta: dict[str, Any], rel_path: str, mtime_ns: int) -> str:
    for key in ("date", "updated", "created"):
        val = meta.get(key)
        if isinstance(val, str) and len(val.strip()) >= 10:
            candidate = val.strip()[:10]
            if re.match(r"^\d{4}-\d{2}-\d{2}$", candidate):
                return candidate
    stem = Path(rel_path).stem
    m = _DATE_PREFIX_RE.match(stem)
    if m:
        return m.group(1)
    return datetime.fromtimestamp(mtime_ns / 1_000_000_000, tz=timezone.utc).strftime("%Y-%m-%d")


def _normalize_str_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        items = [str(item).strip() for item in raw if str(item).strip()]
    elif isinstance(raw, str) and raw.strip():
        items = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = fold_accents(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _make_snippet(body: str, max_len: int = 320) -> str:
    # Strip HTML comments (e.g. source_sha256 dedup markers) for clean display.
    cleaned = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def _build_fts_query(query: str) -> str:
    folded = fold_accents(query)
    tokens = _TOKEN_RE.findall(folded)
    if not tokens:
        return ""
    parts = [f'"{tok}"*' if len(tok) >= 2 else f'"{tok}"' for tok in tokens]
    return " AND ".join(parts)


class VaultIndex:
    """Manages the SQLite + FTS5 search index for an Obsidian Markdown vault."""

    def __init__(self, vault_root: str | Path, db_path: str | Path | None = None) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.db_path = (
            Path(db_path).resolve()
            if db_path is not None
            else self.vault_root / ".agent-vault" / "index.db"
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    path TEXT PRIMARY KEY,
                    note_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    date TEXT NOT NULL,
                    importance INTEGER NOT NULL DEFAULT 0,
                    tags TEXT NOT NULL,
                    people TEXT NOT NULL,
                    wikilinks TEXT NOT NULL,
                    source_ref TEXT NOT NULL DEFAULT '',
                    source_sha256 TEXT NOT NULL DEFAULT '',
                    raw_snippet TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                    path UNINDEXED,
                    title,
                    body,
                    tags,
                    people,
                    tokenize = 'unicode61'
                )
                """
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> VaultIndex:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _iter_vault_markdown(self) -> list[Path]:
        results: list[Path] = []
        if not self.vault_root.exists():
            return results
        for root, dirs, files in os.walk(self.vault_root):
            # Skip hidden directories (.agent-vault, .obsidian, .git, etc.)
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for fname in sorted(files):
                if fname.endswith(".md") and not fname.startswith("."):
                    results.append(Path(root) / fname)
        return results

    def _upsert_file(self, rel_path: str, file_path: Path, raw_bytes: bytes, content_sha256: str, mtime_ns: int) -> None:
        text = raw_bytes.decode("utf-8", errors="replace")
        meta, body = parse_frontmatter(text)
        note_type = _infer_note_type(meta, rel_path)
        title = _infer_title(meta, body, rel_path)
        date_str = _infer_date(meta, rel_path, mtime_ns)
        raw_imp = meta.get("importance", 0)
        try:
            importance = int(raw_imp) if raw_imp is not None else 0
        except (TypeError, ValueError):
            importance = 0

        tags = _normalize_str_list(meta.get("tags"))
        people = _normalize_str_list(meta.get("people"))
        wikilinks = extract_wikilinks(body)
        source_ref = str(meta.get("source_ref") or "")
        source_sha256 = str(meta.get("source_sha256") or "")
        raw_snippet = _make_snippet(body)

        folded_title = fold_accents(title)
        folded_body = fold_accents(re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL))
        folded_tags = " ".join(fold_accents(t) for t in tags)
        folded_people = " ".join(fold_accents(p) for p in people)

        self._conn.execute(
            """
            INSERT INTO notes (
                path, note_type, title, date, importance, tags, people,
                wikilinks, source_ref, source_sha256, raw_snippet, content_sha256, mtime_ns
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                note_type = excluded.note_type,
                title = excluded.title,
                date = excluded.date,
                importance = excluded.importance,
                tags = excluded.tags,
                people = excluded.people,
                wikilinks = excluded.wikilinks,
                source_ref = excluded.source_ref,
                source_sha256 = excluded.source_sha256,
                raw_snippet = excluded.raw_snippet,
                content_sha256 = excluded.content_sha256,
                mtime_ns = excluded.mtime_ns
            """,
            (
                rel_path,
                note_type,
                title,
                date_str,
                importance,
                json.dumps(tags, ensure_ascii=False),
                json.dumps(people, ensure_ascii=False),
                json.dumps(wikilinks, ensure_ascii=False),
                source_ref,
                source_sha256,
                raw_snippet,
                content_sha256,
                mtime_ns,
            ),
        )
        self._conn.execute("DELETE FROM notes_fts WHERE path = ?", (rel_path,))
        self._conn.execute(
            "INSERT INTO notes_fts (path, title, body, tags, people) VALUES (?, ?, ?, ?, ?)",
            (rel_path, folded_title, folded_body, folded_tags, folded_people),
        )

    def index_file(self, rel_path: str | Path) -> None:
        """Index or update a single vault-relative Markdown file immediately."""
        rel_posix = Path(rel_path).as_posix()
        full_path = (self.vault_root / rel_posix).resolve()
        if not full_path.is_relative_to(self.vault_root) or not full_path.is_file():
            raise ValueError(f"Invalid vault file path: {rel_path}")
        raw_bytes = full_path.read_bytes()
        content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        mtime_ns = full_path.stat().st_mtime_ns
        with self._conn:
            self._upsert_file(rel_posix, full_path, raw_bytes, content_sha256, mtime_ns)

    def sync(self) -> IndexStats:
        """Incrementally synchronize the index with Markdown files on disk."""
        existing_rows = self._conn.execute(
            "SELECT path, content_sha256, mtime_ns FROM notes"
        ).fetchall()
        existing = {row["path"]: (row["content_sha256"], row["mtime_ns"]) for row in existing_rows}

        disk_files = self._iter_vault_markdown()
        seen_paths: set[str] = set()
        added = 0
        updated = 0
        unchanged = 0
        pruned = 0

        with self._conn:
            for file_path in disk_files:
                rel_path = file_path.relative_to(self.vault_root).as_posix()
                seen_paths.add(rel_path)
                mtime_ns = file_path.stat().st_mtime_ns
                raw_bytes = file_path.read_bytes()
                content_sha256 = hashlib.sha256(raw_bytes).hexdigest()

                prev = existing.get(rel_path)
                if prev is None:
                    self._upsert_file(rel_path, file_path, raw_bytes, content_sha256, mtime_ns)
                    added += 1
                elif prev[0] != content_sha256:
                    self._upsert_file(rel_path, file_path, raw_bytes, content_sha256, mtime_ns)
                    updated += 1
                else:
                    if prev[1] != mtime_ns:
                        self._conn.execute(
                            "UPDATE notes SET mtime_ns = ? WHERE path = ?",
                            (mtime_ns, rel_path),
                        )
                    unchanged += 1

            deleted_paths = [p for p in existing if p not in seen_paths]
            for del_path in deleted_paths:
                self._conn.execute("DELETE FROM notes WHERE path = ?", (del_path,))
                self._conn.execute("DELETE FROM notes_fts WHERE path = ?", (del_path,))
                pruned += 1

        return IndexStats(added=added, updated=updated, unchanged=unchanged, pruned=pruned)

    @staticmethod
    def _row_to_record(row: sqlite3.Row, score: float = 0.0) -> NoteRecord:
        return NoteRecord(
            path=row["path"],
            note_type=row["note_type"],
            title=row["title"],
            date=row["date"],
            importance=row["importance"],
            tags=json.loads(row["tags"]),
            people=json.loads(row["people"]),
            wikilinks=json.loads(row["wikilinks"]),
            source_ref=row["source_ref"],
            source_sha256=row["source_sha256"],
            raw_snippet=row["raw_snippet"],
            score=score,
        )

    def search(
        self,
        query: str,
        *,
        note_type: str | None = None,
        tag: str | None = None,
        limit: int = 10,
    ) -> list[NoteRecord]:
        """Search indexed notes using diacritic-insensitive FTS5 BM25 ranking."""
        limit = max(1, min(int(limit), 100))
        fts_expr = _build_fts_query(query)
        folded_type = fold_accents(note_type.strip()) if note_type else None
        folded_tag = fold_accents(tag.strip().lstrip("#")) if tag else None

        if not fts_expr:
            if query.strip():
                return []
            return self.recent(days=3650, limit=limit, note_type=note_type)

        sql = """
            SELECT n.*, bm25(notes_fts, 3.0, 1.0, 2.0, 2.0) AS rank
            FROM notes_fts
            JOIN notes n ON n.path = notes_fts.path
            WHERE notes_fts MATCH ?
        """
        params: list[Any] = [fts_expr]
        if folded_type:
            sql += " AND lower(n.note_type) = ?"
            params.append(folded_type)
        sql += " ORDER BY rank ASC, n.date DESC LIMIT ?"
        # Fetch extra rows if tag filtering is requested in Python.
        fetch_limit = limit * 5 if folded_tag else limit
        params.append(fetch_limit)

        rows = self._conn.execute(sql, params).fetchall()
        results: list[NoteRecord] = []
        for row in rows:
            rec = self._row_to_record(row, score=round(-float(row["rank"]), 4))
            if folded_tag:
                folded_tags = {fold_accents(t.lstrip("#")) for t in rec.tags}
                if folded_tag not in folded_tags:
                    continue
            results.append(rec)
            if len(results) >= limit:
                break
        return results

    def find_by_person(self, name: str) -> dict[str, Any]:
        """Find a person's profile note and all notes linking or listing them."""
        target_folded = fold_accents(name.strip())
        rows = self._conn.execute("SELECT * FROM notes ORDER BY date DESC, path ASC").fetchall()

        profile: NoteRecord | None = None
        mentions: list[NoteRecord] = []

        for row in rows:
            rec = self._row_to_record(row)
            rel_stem_folded = fold_accents(Path(rec.path).stem)
            if rec.note_type == "person" and (
                rel_stem_folded == target_folded or fold_accents(rec.title) == target_folded
            ):
                profile = rec
                continue

            people_folded = {fold_accents(p) for p in rec.people}
            links_folded = set()
            for link in rec.wikilinks:
                links_folded.add(fold_accents(link))
                if "/" in link:
                    links_folded.add(fold_accents(link.rsplit("/", 1)[-1]))

            if target_folded in people_folded or target_folded in links_folded:
                mentions.append(rec)

        return {
            "name": name.strip(),
            "profile": profile,
            "mentions": mentions,
        }

    def recent(
        self,
        *,
        days: int = 14,
        limit: int = 20,
        note_type: str | None = None,
    ) -> list[NoteRecord]:
        """Return recent notes within the trailing `days` window."""
        days = max(1, int(days))
        limit = max(1, min(int(limit), 100))
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
        folded_type = fold_accents(note_type.strip()) if note_type else None

        sql = "SELECT * FROM notes WHERE date >= ?"
        params: list[Any] = [cutoff]
        if folded_type:
            sql += " AND lower(note_type) = ?"
            params.append(folded_type)
        sql += " ORDER BY date DESC, mtime_ns DESC LIMIT ?"
        params.append(limit)

        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def has_source_sha256(self, source_sha256: str) -> str | None:
        """Return existing note path if a note with this source_sha256 is indexed."""
        if not source_sha256:
            return None
        row = self._conn.execute(
            "SELECT path FROM notes WHERE source_sha256 = ? LIMIT 1", (source_sha256,)
        ).fetchone()
        return row["path"] if row else None
