"""Measurement report for one session: accuracy, medical terms, delay, cost, and a review table.

Input:  transcripts/session_<stamp>.jsonl (+ _summary.json written at the end of a --measure run)
Output: transcripts/session_<stamp>_report.md
"""

from __future__ import annotations

import json
import re
import statistics
from datetime import datetime
from pathlib import Path

from .glossary import Term, _contains, _norm

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
        "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


# ---------- text normalisation and word error rate ----------

def _num_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + _num_words(rest))
    return str(n)


def normalize_words(text: str) -> list[str]:
    """Lowercase words without punctuation; digits spelled out ("45" → "forty five")."""
    text = _norm(text).replace("-", " ").replace("’", "'")
    text = re.sub(r"\d+", lambda m: f" {_num_words(int(m.group()))} ", text)
    text = re.sub(r"[^\w\s']", " ", text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def word_errors(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein distance on words (substitutions + deletions + insertions)."""
    prev = list(range(len(hypothesis) + 1))
    for i, r in enumerate(reference, 1):
        cur = [i] + [0] * len(hypothesis)
        for j, h in enumerate(hypothesis, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def term_recall(reference: str, hypothesis: str, terms: list[str]) -> tuple[list[str], list[str]]:
    """Medical terms in the reference text that speech recognition got right / missed."""
    ref, hyp = _norm(reference), _norm(hypothesis)
    found, missed = [], []
    for t in terms:
        if _contains(ref, t):
            (found if _contains(hyp, t) else missed).append(t)
    return found, missed


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(p) - 1]


def _s(ms: float | None) -> str:
    return "–" if ms is None else f"{ms / 1000:.2f} s"


def _cell(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ")


# ---------- report ----------

def build_report(jsonl_path: Path, terms: list[Term], keyterms: list[str],
                 reference_text: str | None = None,
                 reference_pairs: list[tuple[str, str]] | None = None,
                 usd_to_vnd: int = 26000) -> tuple[str, dict]:
    records = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records.sort(key=lambda r: r.get("id", 0))  # parallel translations may finish out of order
    summary_path = jsonl_path.with_name(jsonl_path.stem + "_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    settings = summary.get("settings", {})
    usd_to_vnd = summary.get("usd_to_vnd", usd_to_vnd)

    ok = [r for r in records if r.get("vi")]
    first = [r["first_token_ms"] for r in ok if r.get("first_token_ms") is not None]
    total = [r["latency_ms"] for r in ok]
    waits = [r.get("wait_ms", 0) for r in records]
    shown = [r.get("wait_ms", 0) + r["first_token_ms"] for r in ok if r.get("first_token_ms") is not None]
    endpointing = settings.get("endpointing_ms", 400)

    audio_s = summary.get("audio_seconds") or 0.0
    dg_usd = audio_s / 60 * summary.get("deepgram_usd_per_min", 0.0077)
    draft_usd = summary.get("draft_cost_usd", 0.0) or 0.0
    claude_usd = sum(r.get("cost_usd", 0.0) for r in records) + draft_usd
    total_usd = dg_usd + claude_usd
    per_hour = total_usd / (audio_s / 3600) if audio_s else None

    tokens = {k: sum(r.get(k, 0) or 0 for r in records)
              for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")}
    cacheable = tokens["input_tokens"] + tokens["cache_read_tokens"] + tokens["cache_write_tokens"]
    cache_hit = tokens["cache_read_tokens"] / cacheable if cacheable else None

    flagged = [r for r in records if r.get("flags")]
    errors = [r for r in records if r.get("error")]

    hypothesis = " ".join(r["en"] for r in records)
    metrics: dict = {
        "segments": len(records),
        "audio_seconds": audio_s,
        "first_word_median_ms": _pct(first, 50), "first_word_p90_ms": _pct(first, 90),
        "translation_median_ms": _pct(total, 50), "translation_p90_ms": _pct(total, 90),
        "shown_after_phrase_median_ms": _pct(shown, 50), "shown_after_phrase_p90_ms": _pct(shown, 90),
        "max_wait_ms": max(waits) if waits else None,
        "glossary_flagged_segments": len(flagged), "errors": len(errors),
        "cost_usd": round(total_usd, 4), "cost_vnd": int(total_usd * usd_to_vnd),
        "cost_per_hour_usd": round(per_hour, 3) if per_hour else None,
        "cache_hit_rate": cache_hit,
    }

    all_terms = list(dict.fromkeys([v for t in terms for v in t.en] + keyterms))
    if reference_text:
        ref_words, hyp_words = normalize_words(reference_text), normalize_words(hypothesis)
        errs = word_errors(ref_words, hyp_words)
        found, missed = term_recall(reference_text, hypothesis, all_terms)
        metrics.update(wer=errs / max(1, len(ref_words)), term_found=found, term_missed=missed)

    L: list[str] = []
    L.append(f"# Measurement report: {jsonl_path.stem}")
    L.append("")
    model = settings.get("translation_model") or (records[0]["model"] if records else "?")
    L.append(f"Generated {datetime.now():%Y-%m-%d %H:%M}. "
             f"Translation model: **{model}** "
             f"(effort/thinking {settings.get('translation_effort', '?')}), speech recognition: "
             f"**{settings.get('deepgram_model', '?')}**, pause detection {endpointing} ms, "
             f"{settings.get('keyterms', '?')} key terms, {settings.get('glossary_terms', len(terms))} glossary terms.")
    L.append("")
    L.append("## Summary")
    L.append("")
    L.append("| Measure | Result |")
    L.append("|---|---|")
    L.append(f"| Audio processed | {audio_s / 60:.1f} min |")
    L.append(f"| Segments translated | {len(ok)} of {len(records)} |")
    if reference_text:
        L.append(f"| Speech recognition word error rate (vs. script) | **{metrics['wer'] * 100:.1f}%** "
                 f"(accuracy ≈ {100 - metrics['wer'] * 100:.1f}%) |")
        n_terms = len(metrics["term_found"]) + len(metrics["term_missed"])
        L.append(f"| Medical terms recognised correctly | **{len(metrics['term_found'])} / {n_terms}** |")
    L.append(f"| Vietnamese starts appearing, after the phrase is recognised (median / p90) | "
             f"**{_s(metrics['shown_after_phrase_median_ms'])}** / {_s(metrics['shown_after_phrase_p90_ms'])} |")
    L.append(f"| Translation finished (median / p90) | {_s(metrics['translation_median_ms'])} / "
             f"{_s(metrics['translation_p90_ms'])} |")
    L.append(f"| Longest wait in the translation queue | {_s(metrics['max_wait_ms'])} |")
    L.append(f"| Segments with a glossary warning | {len(flagged)} |")
    L.append(f"| Errors | {len(errors)} |")
    if summary.get("live_draft"):
        L.append(f"| Live draft updates | {summary.get('draft_count', 0)} "
                 f"(cost ${draft_usd:.3f}, included in translation cost) |")
    L.append(f"| Prompt cache hit rate | {'–' if cache_hit is None else f'{cache_hit * 100:.0f}%'} |")
    L.append(f"| **Cost of this run** | **${total_usd:.3f} ≈ {int(total_usd * usd_to_vnd):,} VND** "
             f"(speech ${dg_usd:.3f} + translation ${claude_usd:.3f}) |")
    if per_hour:
        L.append(f"| Projected cost per hour / for 7 hours | ${per_hour:.2f} ≈ {int(per_hour * usd_to_vnd):,} VND / "
                 f"${per_hour * 7:.2f} ≈ {int(per_hour * 7 * usd_to_vnd):,} VND |")
    L.append("")
    L.append(f"*Delay note:* the speaker's pause must last {endpointing} ms before a phrase is recognised, so the "
             f"Vietnamese appears roughly {endpointing / 1000:.1f}–{endpointing / 1000 + 0.3:.1f} s later than the "
             "\"after the phrase is recognised\" figure, counted from the end of the phrase. Costs are estimates from "
             "list prices; check the Deepgram and Anthropic dashboards for exact amounts.")
    if str(model).startswith("gemini"):
        L.append("")
        L.append("*Gemini:* translation cost is shown as $0 because it isn't estimated (the free tier costs nothing). "
                 "Check usage in Google AI Studio.")
    L.append("")

    if reference_text:
        L.append("## Medical terms (speech recognition)")
        L.append("")
        L.append(f"- Recognised: {', '.join(metrics['term_found']) or '–'}")
        L.append(f"- **Missed:** {', '.join(metrics['term_missed']) or 'none'}")
        L.append("")
        L.append("Add missed terms to `config/keyterms.txt`, then measure again.")
        L.append("")

    if flagged or errors:
        L.append("## Warnings and errors")
        L.append("")
        for r in flagged:
            L.append(f"- Segment {r['id']}: Vietnamese term missing for **{', '.join(r['flags'])}**")
        for r in errors:
            L.append(f"- Segment {r['id']}: error: {r['error']}")
        L.append("")

    L.append("## Segments: for doctors to review")
    L.append("")
    L.append("Rate each Vietnamese line from 1 (wrong or confusing) to 5 (correct and natural).")
    L.append("")
    L.append("| # | English (as recognised) | Vietnamese (live) | Shown after | Rating 1–5 | Comment |")
    L.append("|---|---|---|---|---|---|")
    for r in records:
        delay = (r.get("wait_ms", 0) + r["first_token_ms"]) if r.get("first_token_ms") is not None else None
        vi = r.get("vi") or f"*({r.get('error') or 'no translation'})*"
        if r.get("flags"):
            vi += f" ⚠ {', '.join(r['flags'])}"
        L.append(f"| {r['id']} | {_cell(r['en'])} | {_cell(vi)} | {_s(delay)} |  |  |")
    L.append("")

    if reference_pairs:
        L.append("## Reference: the script with prepared translations")
        L.append("")
        L.append("For comparison only. Live segments are split by the speaker's pauses, so they don't line up "
                 "one-to-one with these sentences.")
        L.append("")
        L.append("| English script | Prepared Vietnamese |")
        L.append("|---|---|")
        for en, vi in reference_pairs:
            L.append(f"| {_cell(en)} | {_cell(vi)} |")
        L.append("")

    return "\n".join(L), metrics


def write_report(jsonl_path: Path, terms: list[Term], keyterms: list[str], reference: str | None,
                 usd_to_vnd: int = 26000) -> tuple[Path, dict]:
    """reference: None, "demo" (the built-in 5-minute script), or a path to a text file."""
    pairs = None
    ref_text = None
    if reference == "demo":
        from .demo_script import DEMO_SCRIPT

        pairs = DEMO_SCRIPT
        ref_text = " ".join(en for en, _ in DEMO_SCRIPT)
    elif reference:
        ref_text = Path(reference).read_text(encoding="utf-8")
    md, metrics = build_report(jsonl_path, terms, keyterms, ref_text, pairs, usd_to_vnd)
    out = jsonl_path.with_name(jsonl_path.stem + "_report.md")
    out.write_text(md, encoding="utf-8")
    return out, metrics
