"""Importance gatekeeper scoring coding sessions on a strict 1-5 rubric."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .normalizer import extract_wikilinks, fold_accents

_NOISE_PATTERNS = [
    r"\btypo\b",
    r"\btypos\b",
    r"\blint(?:ing|er)?\b",
    r"\beslint\b",
    r"\bruff\b",
    r"\bflake8\b",
    r"\bprettier\b",
    r"\bblack\b",
    r"\bformatting\b",
    r"\bwhitespace\b",
    r"\btrailing spaces?\b",
    r"\bunused imports?\b",
    r"\bbump(?:ed|ing)?\s+(?:version|deps|dependencies)\b",
    r"\bversion bump\b",
    r"\bdependabot\b",
    r"\brenovate\b",
    r"\btest tweak\b",
    r"\bfix(?:ed|ing)?\s+(?:a\s+)?typo\b",
    r"\bcomment typo\b",
    r"\breadme\s+update\b",
    r"\bchore:\b",
    r"\bstyle:\b",
]

_DECISION_PATTERNS = [
    r"\bdecid(?:ed|e|imos)\b",
    r"\bdecision\b",
    r"\bdecisao\b",
    r"\barchitecture\b",
    r"\barchitectural\b",
    r"\btrade-?offs?\b",
    r"\bchose\b",
    r"\bchosen over\b",
    r"\binstead of\b",
    r"\badr\b",
    r"\brfc\b",
    r"\bconsensus\b",
    r"\bprotocol\b",
    r"\bcontract\b",
    r"\bschema\b",
    r"\bmigration strategy\b",
    r"\brate[- ]limit(?:ing|er)?\b",
    r"\btoken[- ]bucket\b",
    r"\bidempoten(?:t|cy)\b",
    r"\bbreaking change\b",
]

_RATIONALE_PATTERNS = [
    r"\bbecause\b",
    r"\binstead of\b",
    r"\btrade-?offs?\b",
    r"\bover\b",
    r"\bto avoid\b",
    r"\bto prevent\b",
    r"\bsince\b",
    r"\bpara evitar\b",
    r"\bporque\b",
]

_KNOWLEDGE_PATTERNS = [
    r"\broot[- ]cause\b",
    r"\bpost[- ]?mortem\b",
    r"\bgotcha\b",
    r"\bpitfall\b",
    r"\binvariant\b",
    r"\bdeadlock\b",
    r"\brace condition\b",
    r"\bexplain analyze\b",
    r"\bb-?tree\b",
    r"\bgin index\b",
    r"\bpartial index\b",
    r"\bcomposite index\b",
    r"\bindex bloat\b",
    r"\bindexing\b",
    r"\bn\+1\b",
    r"\bconnection pool\b",
    r"\block contention\b",
    r"\bsilently (?:fails|drops|ignores)\b",
    r"\bworkaround\b",
]

_COMMITMENT_PATTERNS = [
    r"\bcommitted to\b",
    r"\bcommitment\b",
    r"\bcompromisso\b",
    r"\bpromised\b",
    r"\bagreed to\b",
    r"\bwe agreed\b",
    r"\bwill deliver\b",
    r"\bwill implement\b",
    r"\bwill review\b",
    r"\bwill migrate\b",
    r"\bwill handle\b",
    r"\bassigned to\b",
    r"\bresponsible for\b",
    r"\bdeadline\b",
    r"\bby (?:monday|tuesday|wednesday|thursday|friday|next week|eod)\b",
    r"\bate (?:segunda|terca|quarta|quinta|sexta)\b",
    r"\bfollow[- ]?up\b",
    r"\bcombinado\b",
]

_NON_PERSON_TOKENS = {
    "the",
    "this",
    "that",
    "these",
    "those",
    "when",
    "where",
    "what",
    "which",
    "while",
    "after",
    "before",
    "during",
    "because",
    "instead",
    "postgres",
    "postgresql",
    "sqlite",
    "fts5",
    "python",
    "rust",
    "typescript",
    "javascript",
    "claude",
    "codex",
    "openai",
    "anthropic",
    "github",
    "obsidian",
    "markdown",
    "linux",
    "docker",
    "redis",
    "kafka",
    "api",
    "mcp",
    "sql",
    "json",
    "jsonl",
    "http",
    "https",
    "oauth",
    "jwt",
    "readme",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "decision",
    "decisions",
    "knowledge",
    "people",
    "summary",
    "context",
    "user",
    "assistant",
    "system",
    "fix",
    "update",
    "add",
    "use",
    "ensure",
    "avoid",
    "note",
    "notes",
}

_DOMAIN_TAGS: dict[str, tuple[str, ...]] = {
    "postgres": ("postgres", "postgresql", "btree", "gin index", "explain analyze"),
    "sqlite": ("sqlite", "fts5"),
    "fts5": ("fts5",),
    "indexing": ("index", "indexing", "btree", "gin index", "partial index"),
    "api": ("api", "endpoint", "rest", "graphql", "grpc"),
    "architecture": ("architecture", "architectural", "trade-off", "tradeoff", "adr"),
    "rate-limiting": ("rate limit", "rate-limit", "rate limiting", "token bucket"),
    "auth": ("auth", "authentication", "authorization", "oauth", "jwt", "rbac"),
    "security": ("security", "path traversal", "xss", "csrf", "injection"),
    "migration": ("migration", "migrate", "schema"),
    "concurrency": ("concurrency", "deadlock", "race condition", "lock contention"),
    "performance": ("performance", "latency", "throughput", "n+1", "caching"),
    "mcp": ("mcp", "json-rpc", "model context protocol"),
    "postmortem": ("postmortem", "post-mortem", "root cause"),
    "commitment": ("commitment", "committed", "compromisso", "agreed", "deadline"),
}


@dataclass(frozen=True)
class CandidateMemory:
    """Normalized candidate extracted from a transcript or tool call."""

    title: str
    summary: str
    category: str = "knowledge"
    people: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    source_ref: str = ""
    source_sha256: str = ""
    date: str = ""
    raw_text: str = ""


@dataclass(frozen=True)
class GatekeeperResult:
    """Importance evaluation outcome."""

    score: int
    accepted: bool
    category: str
    title: str
    summary: str
    people: list[str]
    tags: list[str]
    reason: str


class Gatekeeper(Protocol):
    """Protocol implemented by heuristic and LLM-backed gatekeepers."""

    min_importance: int

    def evaluate(self, candidate: CandidateMemory) -> GatekeeperResult: ...


def _count_matches(folded_text: str, patterns: list[str]) -> int:
    return sum(1 for pat in patterns if re.search(pat, folded_text))


def extract_people(text: str, existing: list[str] | None = None) -> list[str]:
    """Extract likely collaborator names from explicit markers, wikilinks, and commitment verbs."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(raw_name: str) -> None:
        clean = raw_name.strip().strip(".,;:!?()[]")
        if not clean or len(clean) < 2:
            return
        folded = fold_accents(clean)
        if folded in _NON_PERSON_TOKENS:
            return
        # Reject all-uppercase acronyms or words with digits
        if clean.isupper() or any(ch.isdigit() for ch in clean):
            return
        if folded not in seen:
            seen.add(folded)
            found.append(clean)

    for p in existing or []:
        _add(p)

    # Wikilinks like [[Alice]] or [[People/Alice]]
    for link in extract_wikilinks(text):
        name = link.rsplit("/", 1)[-1] if "/" in link else link
        if link.lower().startswith("people/") or (name[:1].isupper() and " " not in name):
            _add(name)

    # Explicit metadata labels: "Collaborator: Alice", "People: Alice, Bob", "@Alice"
    for match in re.finditer(
        r"(?:collaborator|people|owner|assigned to)\s*:\s*([^\n]+)", text, re.IGNORECASE
    ):
        for part in re.split(r"[,&]|\band\b", match.group(1)):
            tok = part.strip()
            if tok and tok[:1].isupper():
                _add(tok)

    for match in re.finditer(r"@([A-ZÀ-ÖØ-Þ][a-zà-öø-ÿA-ZÀ-ÖØ-Þ'-]{1,24})", text):
        _add(match.group(1))

    # Name followed by action/commitment verb: "Alice will", "João committed", "Bob agreed"
    name_pat = r"([A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'-]{1,20}(?:\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'-]{1,20})?)"
    verb_pat = (
        r"(?:committed|agreed|promised|will\s+(?:deliver|implement|review|migrate|handle|own|update)"
        r"|comprometeu|vai\s+(?:entregar|revisar|implementar)|ira\s+(?:entregar|revisar))"
    )
    for match in re.finditer(rf"\b{name_pat}\s+{verb_pat}\b", text):
        _add(match.group(1))

    # Preposition + Name in collaborative phrasing: "with Alice", "from Bob", "com João"
    for match in re.finditer(
        rf"\b(?:with|from|to|com|para)\s+([A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'-]{{2,20}})\b", text
    ):
        _add(match.group(1))

    return found


def extract_tags(text: str, existing: list[str] | None = None) -> list[str]:
    """Extract normalized technical domain tags and explicit #hashtags."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(tag: str) -> None:
        clean = fold_accents(tag.strip().lstrip("#"))
        clean = re.sub(r"[^a-z0-9-]+", "-", clean).strip("-")
        if clean and len(clean) >= 2 and clean not in seen:
            seen.add(clean)
            found.append(clean)

    for t in existing or []:
        _add(t)

    for match in re.finditer(r"(?:^|\s)#([a-zA-Z][a-zA-Z0-9_-]{1,30})\b", text):
        _add(match.group(1))

    folded = fold_accents(text)
    for tag, triggers in _DOMAIN_TAGS.items():
        if any(re.search(rf"\b{re.escape(trig)}\b", folded) for trig in triggers):
            _add(tag)

    return found


class HeuristicGatekeeper:
    """Deterministic offline 1-5 importance scorer for coding agent sessions."""

    def __init__(self, min_importance: int = 4) -> None:
        if not 1 <= min_importance <= 5:
            raise ValueError("min_importance must be between 1 and 5")
        self.min_importance = min_importance

    def evaluate(self, candidate: CandidateMemory) -> GatekeeperResult:
        combined = f"{candidate.title}\n{candidate.summary}\n{candidate.raw_text}".strip()
        folded = fold_accents(combined)

        noise_hits = _count_matches(folded, _NOISE_PATTERNS)
        decision_hits = _count_matches(folded, _DECISION_PATTERNS)
        rationale_hits = _count_matches(folded, _RATIONALE_PATTERNS)
        knowledge_hits = _count_matches(folded, _KNOWLEDGE_PATTERNS)
        commitment_hits = _count_matches(folded, _COMMITMENT_PATTERNS)

        people = extract_people(combined, candidate.people)
        tags = extract_tags(combined, candidate.tags)

        high_signal_hits = decision_hits + knowledge_hits + commitment_hits

        # Determine score on the 1..5 rubric.
        if len(folded) < 25 and high_signal_hits == 0:
            score = 1
            reason = "Rejected: trivial/short session with no durable architectural or commitment signal."
        elif noise_hits > 0 and high_signal_hits == 0:
            score = 1
            reason = "Rejected: routine maintenance noise (typo, lint, formatting, or dependency bump)."
        elif noise_hits > high_signal_hits and decision_hits == 0 and commitment_hits == 0:
            score = 2
            reason = "Rejected: routine fix/chore outweighs durable engineering signal."
        elif decision_hits >= 2 or (decision_hits >= 1 and rationale_hits >= 1):
            score = 5
            reason = "Accepted (5/5): explicit architectural or contract decision with rationale."
        elif (knowledge_hits >= 2) or (commitment_hits >= 1 and decision_hits >= 1):
            score = 5
            reason = "Accepted (5/5): critical root-cause gotcha or decision-backed commitment."
        elif decision_hits >= 1 or knowledge_hits >= 1 or (commitment_hits >= 1 and len(people) >= 1) or commitment_hits >= 2:
            score = 4
            reason = "Accepted (4/5): durable technical gotcha, decision, or collaborator commitment."
        elif len(tags) >= 2 and len(folded) >= 180 and noise_hits == 0:
            score = 3
            reason = "Rejected (3/5): useful context, but lacks explicit decision, gotcha, or commitment."
        else:
            score = 2
            reason = "Rejected (2/5): routine implementation task without durable cross-session signal."

        # Classify category.
        if commitment_hits > 0 and (commitment_hits >= decision_hits and commitment_hits >= knowledge_hits) and people:
            category = "commitment"
        elif decision_hits >= knowledge_hits and decision_hits > 0:
            category = "decision"
        elif knowledge_hits > 0:
            category = "knowledge"
        elif commitment_hits > 0:
            category = "commitment"
        else:
            category = candidate.category if candidate.category in ("decision", "knowledge", "commitment") else "knowledge"

        if category == "commitment" and "commitment" not in tags:
            tags.append("commitment")

        accepted = score >= self.min_importance
        return GatekeeperResult(
            score=score,
            accepted=accepted,
            category=category,
            title=candidate.title.strip(),
            summary=candidate.summary.strip(),
            people=people,
            tags=tags,
            reason=reason,
        )


class LlmApiGatekeeper:
    """Optional OpenAI/Anthropic stdlib HTTP evaluator for the 1-5 importance rubric."""

    def __init__(
        self,
        *,
        provider: str = "openai",
        model: str | None = None,
        api_key: str | None = None,
        min_importance: int = 4,
        timeout_seconds: float = 20.0,
        base_url: str | None = None,
    ) -> None:
        self.provider = provider.strip().lower()
        if self.provider not in ("openai", "anthropic"):
            raise ValueError(f"Unsupported LLM provider: {provider!r}")
        if not 1 <= min_importance <= 5:
            raise ValueError("min_importance must be between 1 and 5")
        self.min_importance = min_importance
        self.timeout_seconds = timeout_seconds

        if self.provider == "openai":
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
            self.model = model or "gpt-4o-mini"
            self.base_url = (base_url or "https://api.openai.com/v1/chat/completions").rstrip("/")
        else:
            self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            self.model = model or "claude-3-5-haiku-latest"
            self.base_url = (base_url or "https://api.anthropic.com/v1/messages").rstrip("/")

        if not self.api_key:
            raise ValueError(f"Missing API key for provider {self.provider!r}")

    def _build_prompt(self, candidate: CandidateMemory) -> str:
        return (
            "Score this coding-agent session summary on a 1..5 durability rubric:\n"
            "1: typo/lint/formatting/bump noise\n"
            "2: routine local bugfix or boilerplate\n"
            "3: useful context but no durable architectural/commitment impact\n"
            "4: durable post-mortem root-cause gotcha or explicit collaborator commitment\n"
            "5: critical architectural/schema/contract decision with trade-offs\n\n"
            "Return strict JSON only with keys: "
            '{"score": int, "category": "decision"|"knowledge"|"commitment", '
            '"title": str, "summary": str, "people": [str], "tags": [str], "reason": str}.\n\n'
            f"Title: {candidate.title}\n"
            f"Summary: {candidate.summary}\n"
            f"Excerpt:\n{candidate.raw_text[:2000]}"
        )

    def _call_api(self, prompt: str) -> dict[str, Any]:
        if self.provider == "openai":
            payload = {
                "model": self.model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "You are a strict engineering memory gatekeeper."},
                    {"role": "user", "content": prompt},
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
        else:
            payload = {
                "model": self.model,
                "max_tokens": 512,
                "temperature": 0,
                "system": "You are a strict engineering memory gatekeeper. Output JSON only.",
                "messages": [{"role": "user", "content": prompt}],
            }
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            }

        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw_body = resp.read().decode("utf-8")

        parsed = json.loads(raw_body)
        if self.provider == "openai":
            content_text = parsed["choices"][0]["message"]["content"]
        else:
            content_text = "".join(
                block.get("text", "")
                for block in parsed.get("content", [])
                if isinstance(block, dict) and block.get("type") == "text"
            )

        # Strip optional markdown code fences if returned by model.
        cleaned = content_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        return json.loads(cleaned)

    def evaluate(self, candidate: CandidateMemory) -> GatekeeperResult:
        data = self._call_api(self._build_prompt(candidate))
        score = max(1, min(5, int(data["score"])))
        category = str(data.get("category") or candidate.category).strip().lower()
        if category not in ("decision", "knowledge", "commitment"):
            category = "knowledge"
        people = [str(p).strip() for p in data.get("people", candidate.people) if str(p).strip()]
        tags = [str(t).strip().lower() for t in data.get("tags", candidate.tags) if str(t).strip()]
        title = str(data.get("title") or candidate.title).strip()
        summary = str(data.get("summary") or candidate.summary).strip()
        reason = str(data.get("reason") or f"LLM scored {score}/5").strip()
        return GatekeeperResult(
            score=score,
            accepted=score >= self.min_importance,
            category=category,
            title=title,
            summary=summary,
            people=people,
            tags=tags,
            reason=reason,
        )
