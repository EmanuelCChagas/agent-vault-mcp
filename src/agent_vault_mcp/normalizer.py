"""Unicode accent folding, YAML frontmatter parsing/serialization, and WikiLink extraction."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

_EXTRA_FOLD_MAP = str.maketrans(
    {
        "ß": "ss",
        "ẞ": "ss",
        "æ": "ae",
        "Æ": "ae",
        "œ": "oe",
        "Œ": "oe",
        "ø": "o",
        "Ø": "o",
        "đ": "d",
        "Đ": "d",
        "ð": "d",
        "Ð": "d",
        "ł": "l",
        "Ł": "l",
    }
)

_WIKILINK_RE = re.compile(r"\[\[([^\]|\n]+?)(?:\|[^\]\n]*?)?\]\]")
_INT_RE = re.compile(r"^-?[0-9]+$")
_FLOAT_RE = re.compile(r"^-?[0-9]+\.[0-9]+$")
_SAFE_UNQUOTED_RE = re.compile(r"^[A-Za-z0-9_./+@-][A-Za-z0-9 _./+@:-]*[A-Za-z0-9_./+@-]$|^[A-Za-z0-9_./+@-]$")


def fold_accents(text: str) -> str:
    """Fold Unicode accents/diacritics to ASCII base characters and lowercase."""
    if not text:
        return ""
    mapped = text.translate(_EXTRA_FOLD_MAP)
    decomposed = unicodedata.normalize("NFKD", mapped)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def slugify(text: str, max_length: int = 80) -> str:
    """Convert arbitrary text into a lowercase ASCII URL/filename slug."""
    folded = fold_accents(text)
    slug = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")
    if len(slug) > max_length:
        slug = slug[:max_length].rstrip("-")
    return slug or "note"


def extract_wikilinks(text: str) -> list[str]:
    """Extract unique [[Target]] and [[Target|Alias]] links in order of appearance."""
    seen: set[str] = set()
    targets: list[str] = []
    for match in _WIKILINK_RE.finditer(text):
        raw_target = match.group(1).strip()
        target = raw_target.split("#", 1)[0].strip()
        if target and target not in seen:
            seen.add(target)
            targets.append(target)
    return targets


def _strip_inline_comment(raw: str) -> str:
    """Strip an unquoted trailing YAML comment."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(raw):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or raw[idx - 1].isspace():
                return raw[:idx].rstrip()
    return raw.rstrip()


def _parse_scalar(raw: str) -> Any:
    """Parse a YAML scalar token into Python types."""
    val = _strip_inline_comment(raw).strip()
    if not val:
        return ""
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        inner = val[1:-1]
        out: list[str] = []
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch == "\\" and i + 1 < len(inner):
                nxt = inner[i + 1]
                escapes = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"'}
                out.append(escapes.get(nxt, nxt))
                i += 2
            else:
                out.append(ch)
                i += 1
        return "".join(out)
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1].replace("''", "'")

    lowered = val.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("null", "~"):
        return None
    if _INT_RE.match(val):
        return int(val)
    if _FLOAT_RE.match(val):
        return float(val)
    return val


def _parse_inline_list(raw: str) -> list[Any]:
    """Parse a YAML inline list like [a, 'b, c', "d"]."""
    inner = raw.strip()[1:-1].strip()
    if not inner:
        return []
    items: list[Any] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False

    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_double and ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch == "," and not in_single and not in_double:
            token = "".join(buf).strip()
            if token:
                items.append(_parse_scalar(token))
            buf = []
        else:
            buf.append(ch)

    tail = "".join(buf).strip()
    if tail:
        items.append(_parse_scalar(tail))
    return items


def parse_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    """Parse leading YAML frontmatter from Markdown text.

    Returns (metadata, body). If no valid frontmatter block exists, returns ({}, content).
    """
    normalized = content.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return {}, content

    lines = normalized.split("\n")
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, content

    yaml_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :])
    if body.startswith("\n"):
        body = body[1:]

    data: dict[str, Any] = {}
    i = 0
    while i < len(yaml_lines):
        raw_line = yaml_lines[i]
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if ":" not in raw_line:
            i += 1
            continue

        key_part, val_part = raw_line.split(":", 1)
        key = key_part.strip().strip('"').strip("'")
        val_clean = _strip_inline_comment(val_part).strip()

        if val_clean.startswith("[") and val_clean.endswith("]"):
            data[key] = _parse_inline_list(val_clean)
            i += 1
            continue

        if val_clean == "":
            # Check for subsequent block list items (`- ...`)
            block_items: list[Any] = []
            j = i + 1
            while j < len(yaml_lines):
                sub = yaml_lines[j]
                sub_stripped = sub.strip()
                if not sub_stripped or sub_stripped.startswith("#"):
                    j += 1
                    continue
                if sub_stripped.startswith("- ") or sub_stripped == "-":
                    item_raw = sub_stripped[1:].strip()
                    block_items.append(_parse_scalar(item_raw))
                    j += 1
                else:
                    break
            if block_items:
                data[key] = block_items
                i = j
            else:
                data[key] = None
                i += 1
            continue

        data[key] = _parse_scalar(val_clean)
        i += 1

    return data, body


def _needs_quoting(value: str) -> bool:
    """Return True if a YAML string scalar requires double quotes for safe round-tripping."""
    if value == "":
        return True
    lowered = value.lower()
    if lowered in ("true", "false", "null", "~"):
        return True
    if _INT_RE.match(value) or _FLOAT_RE.match(value):
        return True
    if "\n" in value or "\r" in value or "\t" in value:
        return True
    if ": " in value or " #" in value or value.endswith(":"):
        return True
    if value[0] in "-?:,[]{}#&*!|>'\"%@` ":
        return True
    if value[-1] == " ":
        return True
    return not bool(_SAFE_UNQUOTED_RE.match(value))


def _format_scalar(value: Any) -> str:
    """Format a Python scalar into a safe YAML literal."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if _needs_quoting(text):
        escaped = (
            text.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )
        return f'"{escaped}"'
    return text


def serialize_frontmatter(data: dict[str, Any]) -> str:
    """Serialize a metadata dictionary into a YAML frontmatter block."""
    if not data:
        return ""
    lines: list[str] = ["---"]
    for key, value in data.items():
        safe_key = str(key).strip()
        if isinstance(value, (list, tuple)):
            if not value:
                lines.append(f"{safe_key}: []")
            else:
                lines.append(f"{safe_key}:")
                for item in value:
                    lines.append(f"  - {_format_scalar(item)}")
        else:
            lines.append(f"{safe_key}: {_format_scalar(value)}")
    lines.append("---")
    return "\n".join(lines) + "\n"
