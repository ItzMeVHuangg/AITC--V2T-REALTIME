"""Figures for one meeting day, from the transcripts the app saved during the meeting.

Usage:  python benchmark/meeting_stats.py 2026-11-23
Prints a summary and writes benchmark/results/meeting_<date>.md (numbers only, no transcript text).
"""

from __future__ import annotations

import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS = ROOT / "transcripts"
USD_TO_VND = 26000


def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def main(day: str) -> int:
    files = sorted(TRANSCRIPTS.glob(f"session_{day}_*.jsonl"))
    rows, sessions = [], []
    for f in files:
        part = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not part:
            continue
        times = [datetime.fromisoformat(r["time"]) for r in part]
        sessions.append((f.stem, min(times), max(times), len(part)))
        rows += part
    if not rows:
        print(f"No transcripts for {day}")
        return 1
    real = [r for r in rows if r.get("model") != "demo"]
    delays = [r["delay_ms"] / 1000 for r in real if r.get("delay_ms")]
    latency = [r["latency_ms"] / 1000 for r in real if r.get("latency_ms")]
    by_mode: dict[str, int] = {}
    for r in real:
        by_mode[r.get("mode", "en-vi")] = by_mode.get(r.get("mode", "en-vi"), 0) + 1
    words = sum(len(r["en"].split()) for r in real)
    errors = sum(1 for r in real if r.get("error"))
    flagged = sum(1 for r in real if r.get("flags"))
    cost_tr = sum(r.get("cost_usd") or 0 for r in real)
    # Time with the system translating: sessions longer than 5 minutes (short ones were sound checks).
    long_sessions = [s for s in sessions if (s[2] - s[1]).total_seconds() > 300]
    active_h = sum((e - b).total_seconds() for _, b, e, _ in long_sessions) / 3600
    first, last = min(s[1] for s in sessions), max(s[2] for s in sessions)
    models = sorted({r.get("model") for r in real if r.get("model")})

    lines = [
        f"# Buổi hội thảo {day}: số liệu từ log của hệ thống",
        "",
        f"- Thời gian: {first:%H:%M} – {last:%H:%M} · {len(sessions)} phiên chạy ({len(long_sessions)} phiên > 5 phút)",
        f"- Thời gian dịch thực tế (các phiên > 5 phút): **{active_h:.1f} giờ**",
        f"- Số câu đã dịch: **{len(real):,}** ({', '.join(f'{k.upper()}: {v:,}' for k, v in sorted(by_mode.items()))})",
        f"- Số từ của diễn giả đã xử lý: {words:,}",
        f"- Câu lỗi không dịch được: {errors} ({errors / len(real) * 100:.2f}%)",
        f"- Câu bị cảnh báo thiếu thuật ngữ: {flagged} ({flagged / len(real) * 100:.1f}%)",
        f"- Mô hình dịch: {', '.join(models)}",
    ]
    if delays:
        lines += [
            f"- Độ trễ lời nói → bản dịch hoàn chỉnh: trung vị **{statistics.median(delays):.1f} s**, "
            f"90% câu trong {pct(delays, 90):.1f} s ({len(delays):,} câu có đo)",
        ]
    if latency:
        lines.append(f"- Riêng bước dịch AI: trung vị {statistics.median(latency):.2f} s")
    lines += [
        f"- Chi phí phần dịch (ghi trong log): ${cost_tr:.2f} ≈ {cost_tr * USD_TO_VND:,.0f} ₫ "
        "(chưa gồm nhận dạng giọng nói; xem dashboard Deepgram/OpenAI để có tổng chính xác)",
        "",
        "## Các phiên",
        "",
        "| Phiên | Bắt đầu | Kết thúc | Số câu |",
        "|---|---|---|---|",
    ]
    lines += [f"| {name} | {b:%H:%M} | {e:%H:%M} | {n} |" for name, b, e, n in sessions]
    out = ROOT / "benchmark" / "results" / f"meeting_{day}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\nĐã lưu: {out}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "2026-11-23"))
