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


def load_keyterms(path: Path, glossary: list[Term], lang: str = "en") -> list[str]:
    """Key terms for speech recognition, in the speaker's language.

    English ("en"): extra terms file + every English glossary variant.
    Vietnamese ("vi"): every Vietnamese glossary variant + the extra terms file (names, drugs and
    devices that Vietnamese doctors usually say in English).
    Deduplicated (case-insensitive), order preserved, trimmed to fit Deepgram's limit.
    """
    extra = [ln.strip() for ln in _data_lines(path)]
    from_glossary = [v for term in glossary for v in (term.vi if lang == "vi" else term.en)]
    candidates = from_glossary + extra if lang == "vi" else extra + from_glossary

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


def glossary_prompt_block(terms: list[Term], mode: str = "en-vi") -> str:
    """Glossary as text for the translator prompt (stable order, so it caches).

    "en-vi": English → Vietnamese. "vi-en": Vietnamese → English.
    """
    lines = []
    for t in terms:
        if mode == "vi-en":
            alt = f" (also acceptable: {', '.join(t.en[1:])})" if len(t.en) > 1 else ""
            lines.append(f"- {' / '.join(t.vi)} → {t.main_en}{alt}")
        else:
            alt = f" (also acceptable: {', '.join(t.vi[1:])})" if len(t.vi) > 1 else ""
            lines.append(f"- {' / '.join(t.en)} → {t.main_vi}{alt}")
    return "\n".join(lines)


def _contains(haystack_norm: str, needle: str) -> bool:
    pattern = r"(?<!\w)" + re.escape(_norm(needle)) + r"(?!\w)"
    return re.search(pattern, haystack_norm) is not None


def terms_in(text: str, terms: list[Term], lang: str = "en") -> list[Term]:
    """Glossary terms whose form in `lang` appears in the text."""
    norm = _norm(text)
    return [t for t in terms if any(_contains(norm, v) for v in (t.vi if lang == "vi" else t.en))]


def missing_terms(source: str, translation: str, terms: list[Term], mode: str = "en-vi") -> list[Term]:
    """Terms spoken in the source language whose translation is missing from the output."""
    out = _norm(translation)
    src_lang = "vi" if mode == "vi-en" else "en"
    return [t for t in terms_in(source, terms, src_lang)
            if not any(_contains(out, v) for v in (t.en if mode == "vi-en" else t.vi))]


def term_label(term: Term, mode: str = "en-vi") -> str:
    """How a flagged term is named on screen: in the speaker's language."""
    return term.main_vi if mode == "vi-en" else term.main_en
