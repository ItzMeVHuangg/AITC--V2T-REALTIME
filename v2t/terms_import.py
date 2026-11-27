"""Adding terms for a meeting from the control page.

A doctor or the operator gives the meeting's description (pasted text) or a photo of its programme or
slides; the AI lists English–Vietnamese term pairs and proper names (speakers, institutions, devices, drugs).
Nothing is added until a person has checked the list: the page shows it for review, then
`add_terms` writes the accepted rows into config/glossary.csv and config/keyterms.txt, and the pipeline
reloads them while running.

New terms go to the TOP of both files: speech recognition only boosts the first ~100 terms, and the
terms of the meeting about to start matter most.
"""

from __future__ import annotations

import csv
import io
import logging
import re
import unicodedata
from datetime import datetime
from pathlib import Path

from .glossary import load_glossary

log = logging.getLogger(__name__)

MAX_TEXT_CHARS = 20000
MAX_TERMS = 120          # returned by one extraction / accepted by one add
MAX_NAMES = 60
MAX_FIELD_CHARS = 120

EXTRACT_SYSTEM = """You help prepare live English ↔ Vietnamese interpreting for a medical conference in \
Vietnam. You receive the conference description and/or images of its programme, agenda or slides.

Task:
1. "terms": the specialised medical terms a live interpreter must get right at THIS conference: diseases, \
procedures, techniques, investigations, anatomy, drugs classes, scales, abbreviations. For each give:
   - "en": the English term as speakers say it; add common spoken variants or the abbreviation after "|" \
(e.g. "stereo-electroencephalography|SEEG").
   - "vi": the standard Vietnamese term that Vietnamese doctors use. If Vietnamese doctors normally keep \
the English abbreviation, put it first (e.g. "SEEG|điện não đồ định vị lập thể"). Never add English in brackets.
   Include terms that are not written but are clearly central to the listed topics only if you are sure.
   Skip everyday words and general words like "patient", "treatment", "hospital".
2. "names": proper names a speech recogniser may mishear: speakers, institutions, societies, devices, \
drug brand names, genes, trials. Write them exactly as printed.
3. "source_text": when images were given, the text you read from them (programme titles, speakers), \
at most 3000 characters; otherwise "".

Rules: use only what the input supports; do not invent speakers or topics. At most 80 terms and 40 names, \
most important first. Return JSON exactly like:
{"terms": [{"en": "...", "vi": "..."}], "names": ["..."], "source_text": "..."}"""


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold().strip()


def clean_field(value: object) -> str:
    """One CSV cell: single line, trimmed, no control characters, at most MAX_FIELD_CHARS."""
    text = unicodedata.normalize("NFC", str(value or ""))
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip().strip(",;")
    parts = [p.strip() for p in text.split("|") if p.strip()]
    return "|".join(parts)[:MAX_FIELD_CHARS].strip(" |")


def known_english(glossary_path: Path) -> set[str]:
    return {_norm(v) for term in load_glossary(glossary_path) for v in term.en}


def known_names(keyterms_path: Path) -> set[str]:
    if not keyterms_path.exists():
        return set()
    lines = keyterms_path.read_text(encoding="utf-8-sig").splitlines()
    return {_norm(ln) for ln in lines if ln.strip() and not ln.lstrip().startswith("#")}


def normalise_result(data: dict, glossary_path: Path, keyterms_path: Path) -> dict:
    """The AI's answer as rows for the review table, each marked when it is already in the glossary."""
    have, have_names = known_english(glossary_path), known_names(keyterms_path)
    terms, seen = [], set()
    for item in data.get("terms") or []:
        if not isinstance(item, dict):
            continue
        en, vi = clean_field(item.get("en")), clean_field(item.get("vi"))
        key = _norm(en.split("|")[0])
        if not en or not vi or key in seen:
            continue
        seen.add(key)
        exists = any(_norm(v) in have for v in en.split("|"))
        terms.append({"en": en, "vi": vi, "exists": exists})
        if len(terms) >= MAX_TERMS:
            break
    names, seen_names = [], set()
    for n in data.get("names") or []:
        name = clean_field(n).replace("|", " ")
        if name and _norm(name) not in seen_names:
            seen_names.add(_norm(name))
            names.append({"name": name, "exists": _norm(name) in have_names or _norm(name) in have})
        if len(names) >= MAX_NAMES:
            break
    source_text = str(data.get("source_text") or "")[:3000].strip()
    return {"terms": terms, "names": names, "source_text": source_text}


async def extract_terms(llm, text: str = "", images: list[tuple[bytes, str]] | None = None) -> dict:
    """Ask the AI for term pairs and names. Returns its raw JSON (normalise_result makes it safe to show)."""
    text = (text or "").strip()[:MAX_TEXT_CHARS]
    if not text and not images:
        raise ValueError("Give a description of the meeting or an image of its programme")
    user = ("Conference description:\n" + text) if text else "Read the attached image(s) of the conference programme."
    if text and images:
        user += "\n\nAlso read the attached image(s) of the programme or slides."
    return await llm.json(EXTRACT_SYSTEM, user, max_tokens=6000, images=images)


def _insert_after_header(lines: list[str], header_is_data: bool) -> int:
    """Index where new rows go: after the CSV header line (glossary) or after the leading comments (key terms)."""
    for i, ln in enumerate(lines):
        if ln.strip() and not ln.lstrip().startswith("#"):
            return i + 1 if header_is_data else i
    return len(lines)


def add_terms(glossary_path: Path, keyterms_path: Path, terms: list[dict], names: list[str],
              source: str = "") -> dict:
    """Write accepted rows at the top of the glossary and key-terms files. Rows already there are skipped."""
    have, have_names = known_english(glossary_path), known_names(keyterms_path)
    stamp = f"# Thêm từ trang điều khiển {datetime.now():%Y-%m-%d %H:%M}" + (f" · {clean_field(source)}" if source else "")

    rows, skipped = [], 0
    for t in terms[:MAX_TERMS]:
        en, vi = clean_field(t.get("en")), clean_field(t.get("vi"))
        variants = [_norm(v) for v in en.split("|") if v.strip()]
        if not en or not vi or any(v in have for v in variants):
            skipped += bool(en and vi)
            continue
        have.update(variants)
        rows.append((en, vi))
    new_names = []
    for n in names[:MAX_NAMES]:
        name = clean_field(n).replace("|", " ")
        if name and _norm(name) not in have_names and _norm(name) not in have:
            have_names.add(_norm(name))
            new_names.append(name)

    if rows:
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rows)
        lines = glossary_path.read_text(encoding="utf-8-sig").splitlines() if glossary_path.exists() else []
        if not any(ln.strip() and not ln.lstrip().startswith("#") for ln in lines):
            lines.append("en,vi")
        at = _insert_after_header(lines, header_is_data=True)
        lines[at:at] = [stamp, *buf.getvalue().splitlines()]
        glossary_path.parent.mkdir(parents=True, exist_ok=True)
        glossary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if new_names:
        lines = keyterms_path.read_text(encoding="utf-8-sig").splitlines() if keyterms_path.exists() else []
        at = _insert_after_header(lines, header_is_data=False)
        lines[at:at] = [stamp, *new_names]
        keyterms_path.parent.mkdir(parents=True, exist_ok=True)
        keyterms_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Terms added from the control page: %d terms, %d names, %d already there", len(rows), len(new_names),
             skipped)
    return {"added": len(rows), "names_added": len(new_names), "skipped": skipped}


def glossary_rows(glossary_path: Path) -> list[dict]:
    return [{"en": "|".join(t.en), "vi": "|".join(t.vi)} for t in load_glossary(glossary_path)]
