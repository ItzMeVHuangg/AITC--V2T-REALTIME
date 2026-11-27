"""Same sentences through three translators, to show what V2T's medical layer adds.

  A. V2T                       the live system: medical glossary + previous sentences as context
  B. V2T without medical layer the same AI model, glossary and context removed (shows the gain is not just "using AI")
  C. Google Translate          a general-purpose machine translator, as used by generic translation apps

Two test sets, both real or realistic for the hospital:
  en-vi  the 5-minute neurosurgery talk in v2t/demo_script.py (clean English text)
  vi-en  a real Vietnamese stroke lecture as recognised live on 2026-11-22 (speech recognition errors included)

Outputs (benchmark/results/):
  compare_<time>.md      summary table + every sentence side by side, missing terms marked
  blind_<time>.csv       for doctors: source + translations X/Y/Z in random order, score columns empty
  blind_key_<time>.csv   which system each letter is (keep it away from the raters)

The term score checks that the glossary's term appears in the translation. It favours V2T, which is told
to use those exact words; a general translator may use an acceptable synonym. So the doctors' blind
scores, not this number, are the main evidence. Read the side-by-side table before quoting the number.

Usage:  python benchmark/compare_generic.py            (both sets, ~2 minutes, costs < 2,000 VND)
        python benchmark/compare_generic.py --limit 10  (quick try)
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from v2t.config import Settings  # noqa: E402
from v2t.demo_script import DEMO_SCRIPT  # noqa: E402
from v2t.glossary import Term, load_glossary, missing_terms, term_label, terms_in  # noqa: E402
from v2t.translator import make_translator  # noqa: E402

OUT = ROOT / "benchmark" / "results"
VI_SESSION = ROOT / "transcripts" / "session_2026-11-22_102645.jsonl"
SYSTEMS = ("v2t", "no_layer", "google")
LABELS = {"v2t": "V2T (thuật ngữ + ngữ cảnh)", "no_layer": "Cùng mô hình AI, bỏ lớp y khoa",
          "google": "Google Translate"}


def google_translate(text: str, mode: str) -> tuple[str, int]:
    sl, tl = ("vi", "en") if mode == "vi-en" else ("en", "vi")
    q = urllib.parse.urlencode({"client": "gtx", "sl": sl, "tl": tl, "dt": "t", "q": text})
    t0 = time.perf_counter()
    with urllib.request.urlopen(f"https://translate.googleapis.com/translate_a/single?{q}", timeout=15) as r:
        data = json.loads(r.read().decode("utf-8"))
    return "".join(part[0] for part in data[0] if part and part[0]).strip(), int((time.perf_counter() - t0) * 1000)


def load_sets(limit: int | None) -> dict[str, list[str]]:
    en = [s for s, _ in DEMO_SCRIPT]
    vi = []
    if VI_SESSION.exists():
        for line in VI_SESSION.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("mode") == "vi-en" and len(row["en"].split()) >= 4:  # "en" = the speaker's original text
                vi.append(row["en"])
    else:
        print(f"(skipping vi-en: {VI_SESSION.name} not found)")
    sets = {"en-vi": en, "vi-en": vi}
    return {k: v[:limit] if limit else v for k, v in sets.items() if v}


async def run_llm(settings: Settings, terms: list[Term], sentences: list[str], mode: str,
                  with_layer: bool) -> list[tuple[str, int]]:
    if not with_layer:
        settings = Settings.from_env()
        settings.context_segments = 0
        settings.meeting_topic = "General conversation"
    tr = make_translator(settings, terms if with_layer else [])
    out = []

    async def ignore(_: str) -> None:
        pass

    for s in sentences:  # one by one, in order, like a live talk (the context grows as it goes)
        r = await tr.translate(s, ignore, mode=mode)
        out.append((r.vietnamese if not r.error else f"[lỗi: {r.error}]", r.latency_ms))
    return out


def score(sentences: list[str], outputs: list[str], terms: list[Term], mode: str) -> tuple[int, int, list[list[str]]]:
    src_lang = "vi" if mode == "vi-en" else "en"
    total = missed = 0
    misses = []
    for s, o in zip(sentences, outputs):
        n = len(terms_in(s, terms, src_lang))
        m = [term_label(t, mode) for t in missing_terms(s, o, terms, mode)]
        total += n
        missed += len(m)
        misses.append(m)
    return total, missed, misses


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="first N sentences of each set")
    args = ap.parse_args()
    settings = Settings.from_env()
    terms = load_glossary(settings.glossary_path)
    stroke = settings.glossary_path.parent / "glossary_stroke.csv"
    if stroke.exists():  # the stroke lecture's own terms, as loaded for that talk
        terms = load_glossary(stroke) + terms
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    OUT.mkdir(parents=True, exist_ok=True)
    md = [f"# V2T so với dịch AI không có lớp y khoa và Google Translate ({stamp})", "",
          f"Mô hình dịch: `{settings.translator}` · bảng thuật ngữ: {len(terms)} thuật ngữ", ""]
    summary = ["| Bộ câu | Hệ thống | Thuật ngữ dịch đúng | Tỉ lệ | Thời gian dịch TB / câu |", "|---|---|---|---|---|"]
    detail: list[str] = []
    blind_rows, key_rows = [], []
    rng = random.Random(20261127)

    for mode, sentences in load_sets(args.limit).items():
        print(f"{mode}: {len(sentences)} câu…")
        res = {
            "v2t": await run_llm(settings, terms, sentences, mode, True),
            "no_layer": await run_llm(settings, terms, sentences, mode, False),
            "google": [google_translate(s, mode) for s in sentences],
        }
        scores = {k: score(sentences, [o for o, _ in v], terms, mode) for k, v in res.items()}
        name = "EN → VI · bài nói phẫu thuật thần kinh (văn bản chuẩn)" if mode == "en-vi" else \
            "VI → EN · bài giảng đột quỵ thật, nhận dạng giọng nói trực tiếp 22/11"
        for k in SYSTEMS:
            total, missed, _ = scores[k]
            ms = sum(t for _, t in res[k]) / len(res[k])
            pct = f"{(total - missed) / total * 100:.0f}%" if total else "–"
            summary.append(f"| {name} | {LABELS[k]} | {total - missed} / {total} | **{pct}** | {ms / 1000:.2f} s |")
        detail += ["", f"## {name}", "", "Thuật ngữ thiếu được ghi trong ngoặc vuông ⚠[…].", "",
                   "| # | Nguồn | V2T | Bỏ lớp y khoa | Google Translate |", "|---|---|---|---|---|"]
        for i, s in enumerate(sentences):
            cells = []
            for k in SYSTEMS:
                o, m = res[k][i][0], scores[k][2][i]
                cells.append(o.replace("|", "/") + (f" ⚠[{', '.join(m)}]" if m else ""))
            detail.append(f"| {i + 1} | {s.replace('|', '/')} | " + " | ".join(cells) + " |")
            order = list(SYSTEMS)
            rng.shuffle(order)
            rid = f"{mode}-{i + 1}"
            blind_rows.append([rid, mode, s] + [res[k][i][0] for k in order] + ["", "", "", ""])
            key_rows.append([rid] + order)

    md += ["## Tóm tắt", ""] + summary + ["", "> Tỉ lệ thuật ngữ đo việc bản dịch có dùng đúng thuật ngữ trong bảng thuật ngữ "
           "chuyên khoa (đã được bác sĩ duyệt). Chỉ số này có lợi cho V2T vì V2T được yêu cầu dùng đúng các từ đó; "
           "công cụ khác có thể dùng từ đồng nghĩa chấp nhận được. Bằng chứng chính là điểm chấm mù của bác sĩ "
           f"(file `blind_{stamp}.csv`)."] + detail
    (OUT / f"compare_{stamp}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with (OUT / f"blind_{stamp}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "chiều", "câu gốc", "bản dịch X", "bản dịch Y", "bản dịch Z",
                    "điểm X (1-5)", "điểm Y (1-5)", "điểm Z (1-5)", "bản tốt nhất (X/Y/Z)"])
        w.writerows(blind_rows)
    with (OUT / f"blind_key_{stamp}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "X", "Y", "Z"])
        w.writerows(key_rows)
    print("\n".join(summary))
    print(f"\nĐã lưu: {OUT / f'compare_{stamp}.md'}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(asyncio.run(main()))
