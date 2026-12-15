"""Atomic Markdown writer for Decisions/, Knowledge/, and append-only People/ timelines."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .normalizer import parse_frontmatter, serialize_frontmatter, slugify

_TIMELINE_HEADING_RE = re.compile(r"^##\s+timeline\s*$", re.IGNORECASE)
_ANY_H2_RE = re.compile(r"^##\s+\S")


@dataclass(frozen=True)
class WriteResult:
    """Result of writing or appending a memory note into the vault."""

    primary_path: str
    people_updated: list[str]
    skipped_duplicate: bool = False


def atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 text to `target` using a same-directory temp file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp_", suffix=".md", dir=str(target.parent), text=True
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def sanitize_person_name(name: str) -> str:
    """Sanitize a collaborator display name for safe use as a `People/<Name>.md` filename."""
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", name)
    cleaned = cleaned.replace("..", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().strip(".")
    if not cleaned:
        raise ValueError(f"Invalid person name: {name!r}")
    return cleaned


def _dedup_list(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        clean = item.strip()
        if clean and clean.casefold() not in seen:
            seen.add(clean.casefold())
            out.append(clean)
    return out


def _find_existing_by_source_sha(folder: Path, source_sha256: str) -> Path | None:
    if not source_sha256 or not folder.exists():
        return None
    for md_file in sorted(folder.glob("*.md")):
        try:
            text = md_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        meta, _ = parse_frontmatter(text)
        if str(meta.get("source_sha256") or "") == source_sha256:
            return md_file
    return None


def _resolve_unique_note_path(
    folder: Path, base_stem: str, source_sha256: str
) -> tuple[Path, bool]:
    """Return (target_path, is_existing_duplicate)."""
    existing_match = _find_existing_by_source_sha(folder, source_sha256)
    if existing_match is not None:
        return existing_match, True

    candidate = folder / f"{base_stem}.md"
    if not candidate.exists():
        return candidate, False

    meta, _ = parse_frontmatter(candidate.read_text(encoding="utf-8", errors="replace"))
    if source_sha256 and str(meta.get("source_sha256") or "") == source_sha256:
        return candidate, True

    counter = 2
    while True:
        alt = folder / f"{base_stem}-{counter}.md"
        if not alt.exists():
            return alt, False
        meta_alt, _ = parse_frontmatter(alt.read_text(encoding="utf-8", errors="replace"))
        if source_sha256 and str(meta_alt.get("source_sha256") or "") == source_sha256:
            return alt, True
        counter += 1


def _insert_timeline_entry(existing_text: str, entry_line: str) -> str:
    """Insert `entry_line` under `## Timeline` while preserving all existing sections."""
    normalized = existing_text.replace("\r\n", "\n")
    lines = normalized.split("\n")

    timeline_idx: int | None = None
    for idx, line in enumerate(lines):
        if _TIMELINE_HEADING_RE.match(line.strip()):
            timeline_idx = idx
            break

    if timeline_idx is None:
        base = normalized.rstrip("\n")
        return f"{base}\n\n## Timeline\n\n{entry_line}\n"

    # Find end of the `## Timeline` section (before next `## ...` heading or EOF).
    insert_at = len(lines)
    for idx in range(timeline_idx + 1, len(lines)):
        if _ANY_H2_RE.match(lines[idx].strip()):
            insert_at = idx
            break

    # Walk backward over trailing blank lines inside the Timeline section so entries stay contiguous.
    while insert_at > timeline_idx + 1 and lines[insert_at - 1].strip() == "":
        insert_at -= 1

    new_lines = lines[:insert_at] + [entry_line] + lines[insert_at:]
    result = "\n".join(new_lines)
    if not result.endswith("\n"):
        result += "\n"
    return result


def append_person_timeline(
    vault_root: str | Path,
    person_name: str,
    *,
    date: str,
    category: str,
    title: str,
    summary: str,
    source_sha256: str,
    tags: list[str] | None = None,
    linked_note_path: str | None = None,
) -> tuple[str, bool]:
    """Append a deduplicated timeline entry to `People/<Name>.md`.

    Returns `(relative_path, was_written)`. Existing manual sections are preserved intact.
    """
    root = Path(vault_root).resolve()
    safe_name = sanitize_person_name(person_name)
    people_dir = root / "People"
    target = (people_dir / f"{safe_name}.md").resolve()
    if not target.is_relative_to(people_dir.resolve()):
        raise ValueError(f"Unsafe person path resolved for {person_name!r}")

    rel_path = target.relative_to(root).as_posix()
    marker = f"<!-- source_sha256:{source_sha256} -->"

    one_line_summary = re.sub(r"\s+", " ", summary).strip()
    if len(one_line_summary) > 260:
        one_line_summary = one_line_summary[:257].rstrip() + "..."

    if linked_note_path:
        link_target = Path(linked_note_path).with_suffix("").as_posix()
        title_part = f"[[{link_target}|{title}]]"
    else:
        title_part = title.strip()

    clean_tags = _dedup_list(tags or [])
    tags_suffix = " ".join(f"#{slugify(t)}" for t in clean_tags)
    tags_part = f" ({tags_suffix})" if tags_suffix else ""
    entry_line = (
        f"- **{date}** [{category}] {title_part}: {one_line_summary}{tags_part} {marker}"
    )

    if target.exists():
        existing = target.read_text(encoding="utf-8", errors="replace")
        if source_sha256 and f"source_sha256:{source_sha256}" in existing:
            return rel_path, False
        updated = _insert_timeline_entry(existing, entry_line)
        atomic_write_text(target, updated)
        return rel_path, True

    frontmatter = serialize_frontmatter(
        {
            "type": "person",
            "name": safe_name,
            "updated": date,
            "tags": ["person", *clean_tags],
        }
    )
    content = (
        f"{frontmatter}\n"
        f"# {safe_name}\n\n"
        f"## Notes\n\n"
        f"_Manual notes added here are preserved across automated syncs._\n\n"
        f"## Timeline\n\n"
        f"{entry_line}\n"
    )
    atomic_write_text(target, content)
    return rel_path, True


def write_memory_note(
    vault_root: str | Path,
    *,
    title: str,
    summary: str,
    category: str,
    importance: int,
    people: list[str] | None = None,
    tags: list[str] | None = None,
    source_ref: str = "",
    source_sha256: str = "",
    date: str | None = None,
) -> WriteResult:
    """Persist a high-signal memory note into the appropriate Obsidian vault folder."""
    root = Path(vault_root).resolve()
    norm_category = category.strip().lower()
    if norm_category not in ("decision", "knowledge", "commitment"):
        raise ValueError(f"Unsupported category: {category!r}")

    note_date = (date or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10]
    clean_people = _dedup_list(people or [])
    clean_tags = _dedup_list(tags or [])
    if not source_sha256:
        digest_input = f"{norm_category}|{title.strip()}|{summary.strip()}|{note_date}"
        source_sha256 = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()

    if norm_category == "commitment" and clean_people:
        updated_people: list[str] = []
        any_written = False
        first_rel_path: str | None = None
        for person in clean_people:
            rel_p, written = append_person_timeline(
                root,
                person,
                date=note_date,
                category="commitment",
                title=title,
                summary=summary,
                source_sha256=source_sha256,
                tags=clean_tags,
            )
            if first_rel_path is None:
                first_rel_path = rel_p
            if written:
                any_written = True
                updated_people.append(rel_p)
        return WriteResult(
            primary_path=first_rel_path or "",
            people_updated=updated_people,
            skipped_duplicate=not any_written,
        )

    slug = slugify(title)
    if norm_category == "decision":
        folder = root / "Decisions"
        base_stem = f"{note_date}-{slug}"
    else:
        folder = root / "Knowledge"
        base_stem = slug

    folder.mkdir(parents=True, exist_ok=True)
    target_path, is_dup = _resolve_unique_note_path(folder, base_stem, source_sha256)
    rel_note_path = target_path.relative_to(root).as_posix()

    if not is_dup:
        meta = {
            "type": norm_category,
            "title": title.strip(),
            "date": note_date,
            "importance": int(importance),
            "tags": clean_tags,
            "people": clean_people,
            "source_ref": source_ref,
            "source_sha256": source_sha256,
        }
        frontmatter = serialize_frontmatter(meta)

        people_links = ", ".join(
            f"[[People/{sanitize_person_name(p)}|{sanitize_person_name(p)}]]"
            for p in clean_people
        )
        tags_line = " ".join(f"#{slugify(t)}" for t in clean_tags)
        sections = [
            frontmatter,
            f"# {title.strip()}",
            "",
            summary.strip(),
            "",
        ]
        meta_lines: list[str] = []
        if people_links:
            meta_lines.append(f"- **People:** {people_links}")
        if tags_line:
            meta_lines.append(f"- **Tags:** {tags_line}")
        if source_ref:
            meta_lines.append(f"- **Source:** `{source_ref}`")
        if meta_lines:
            sections.append("## Context")
            sections.append("")
            sections.extend(meta_lines)
            sections.append("")

        atomic_write_text(target_path, "\n".join(sections))

    updated_people: list[str] = []
    for person in clean_people:
        rel_p, written = append_person_timeline(
            root,
            person,
            date=note_date,
            category=norm_category,
            title=title,
            summary=summary,
            source_sha256=source_sha256,
            tags=clean_tags,
            linked_note_path=rel_note_path,
        )
        if written:
            updated_people.append(rel_p)

    return WriteResult(
        primary_path=rel_note_path,
        people_updated=updated_people,
        skipped_duplicate=is_dup and not updated_people,
    )
