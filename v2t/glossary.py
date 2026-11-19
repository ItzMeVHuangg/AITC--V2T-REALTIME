"""Medical glossary (EN → VI) and speech-recognition key terms."""

from __future__ import annotations

import csv
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

# Deepgram allows 500 tokens of key terms per request. We estimate conservatively.
KEYTERM_TOKEN_BUDGET = 450
KEYTERM_MAX_COUNT = 100


@dataclass(frozen=True)
class Term:
    en: tuple[str, ...]  # English variants; en[0] is the main form
    vi: tuple[str, ...]  # acceptable Vietnamese variants; vi[0] is the preferred one

    @property
    def main_en(self) -> str:
        return self.en[0]

    @property
    def main_vi(self) -> str:
        return self.vi[0]


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _split_variants(cell: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in cell.split("|") if v.strip())


def _data_lines(path: Path) -> list[str]:
    if not path.exists():
        log.warning("File not found: %s", path)
        return []
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def load_glossary(path: Path) -> list[Term]:
    """Read a CSV with columns en,vi. Lines starting with # are comments."""
    rows = csv.reader(_data_lines(path))
    terms: list[Term] = []
    for i, row in enumerate(rows):
        if len(row) < 2:
            continue
        en, vi = _split_variants(row[0]), _split_variants(row[1])
        if i == 0 and en and en[0].lower() == "en":
            continue  # header
        if en and vi:
            terms.append(Term(en=en, vi=vi))
    return terms


def load_keyterms(path: Path, glossary: list[Term]) -> list[str]:
    """Key terms for speech recognition: extra terms file + every English glossary variant.

    Deduplicated (case-insensitive), order preserved, trimmed to fit Deepgram's limit.
    """
    candidates = [ln.strip() for ln in _data_lines(path)]
    for term in glossary:
        candidates.extend(term.en)

    seen: set[str] = set()
    result: list[str] = []
    tokens = 0
    for term in candidates:
        key = term.casefold()
        if not term or key in seen:
            continue
        cost = estimate_tokens(term)
        if len(result) >= KEYTERM_MAX_COUNT or tokens + cost > KEYTERM_TOKEN_BUDGET:
            log.warning("Key-term limit reached; skipping %r and later terms", term)
            break
        seen.add(key)
        result.append(term)
        tokens += cost
    return result


def estimate_tokens(term: str) -> int:
    # Rough upper bound: medical words often split into 2-3 tokens.
    return sum(max(1, -(-len(word) // 4)) for word in term.split())


def glossary_prompt_block(terms: list[Term]) -> str:
    """Glossary as text for the translator prompt (stable order, so it caches)."""
    lines = []
    for t in terms:
        en = " / ".join(t.en)
        alt = f" (also acceptable: {', '.join(t.vi[1:])})" if len(t.vi) > 1 else ""
        lines.append(f"- {en} → {t.main_vi}{alt}")
    return "\n".join(lines)


def _contains(haystack_norm: str, needle: str) -> bool:
    pattern = r"(?<!\w)" + re.escape(_norm(needle)) + r"(?!\w)"
    return re.search(pattern, haystack_norm) is not None


def terms_in(english: str, terms: list[Term]) -> list[Term]:
    """Glossary terms whose English form appears in the text."""
    text = _norm(english)
    return [t for t in terms if any(_contains(text, v) for v in t.en)]


def missing_terms(english: str, vietnamese: str, terms: list[Term]) -> list[Term]:
    """Terms spoken in English whose Vietnamese translation is missing from the output."""
    vi_text = _norm(vietnamese)
    return [t for t in terms_in(english, terms) if not any(_contains(vi_text, v) for v in t.vi)]
