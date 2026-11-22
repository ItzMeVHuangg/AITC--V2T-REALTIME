"""Measure accuracy and real delay on a recorded talk, with the real APIs (same settings as live use).

    python measure_delay.py talk.mp4 --mode vi-en              # a video or audio file (any format)
    python measure_delay.py talk.wav --mode en-vi --seconds 120

The file is played in real time, exactly as if it were live audio. While it runs, the display page
(http://localhost:8000) shows the live translation. At the end it prints:

  - delay: from the moment a word is spoken (speech-recognition timestamps) until its translation
    is complete on screen, for the OLDEST word of each phrase (what the audience waits for at
    most) and for the LAST word (how soon after the speaker finishes a phrase it is translated);
  - a table of every phrase: when it was said, its delay, what was recognised and the translation,
    with an empty column to mark errors. It is saved as transcripts/delay_<time>.md.

Cost: about the same as live use for the length of the file (2 minutes ≈ 200-500 VND).
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def to_wav(path: Path, seconds: float | None) -> Path:
    """Any audio/video file → 16 kHz mono 16-bit WAV (needs: pip install imageio-ffmpeg)."""
    if path.suffix.lower() == ".wav" and not seconds:
        return path
    try:
        import imageio_ffmpeg
    except ImportError:
        sys.exit("To read this file, install the converter first:  pip install imageio-ffmpeg")
    import subprocess

    out = Path(tempfile.gettempdir()) / f"v2t_measure_{int(time.time())}.wav"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(path)]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        sys.exit(f"Could not read {path.name}: {result.stderr.strip()[:300]}")
    return out


def pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * p))]


async def run(wav: Path, mode: str, port: int) -> tuple[list[dict], object]:
    import uvicorn

    import v2t.pipeline as pm
    from v2t.audio import WavFileSource
    from v2t.config import Settings
    from v2t.server import create_app

    settings = Settings.from_env()
    settings.mode = mode
    source = WavFileSource(wav)
    holder: dict = {}
    word_times: list[float] = []  # audio time of every recognised word, in order
    seg_start: dict[int, tuple[str, float]] = {}
    seg_done: dict[int, tuple[float, str]] = {}
    state = {"t0": None}
    finished = asyncio.Event()

    def make_pipeline(hub):
        p = pm.Pipeline(settings, hub, source=source)
        orig_msg = p._on_asr_message

        async def on_msg(data):
            if data.get("type") == "Results" and data.get("is_final"):
                alt = (data.get("channel") or {}).get("alternatives", [{}])[0]
                tokens = (alt.get("transcript") or "").split()
                ws = alt.get("words") or []
                if tokens and ws:
                    a, b = ws[0]["start"], ws[-1]["end"]
                    word_times.extend(a + (b - a) * i / max(1, len(tokens) - 1) for i in range(len(tokens)))
            await orig_msg(data)

        p._on_asr_message = on_msg  # the recognizers' handlers call this
        orig_audio = p._on_audio

        def on_audio(chunk):
            if state["t0"] is None:
                state["t0"] = time.monotonic()
            orig_audio(chunk)

        p._on_audio = on_audio
        o_start, o_done = hub.segment_start, hub.segment_done

        async def h_start(sid, en, placeholder="", mode="en-vi"):
            seg_start[sid] = (en, time.monotonic())
            await o_start(sid, en, placeholder=placeholder, mode=mode)

        async def h_done(sid, vi, flags, error):
            seg_done[sid] = (time.monotonic(), vi or f"({error})")
            await o_done(sid, vi, flags, error)

        hub.segment_start, hub.segment_done = h_start, h_done
        source.on_end = p.source_ended
        p.on_finished = finished.set
        holder["pipeline"] = p
        return p

    app = create_app(make_pipeline, port)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    serve = asyncio.create_task(server.serve())
    await finished.wait()
    server.should_exit = True
    await serve

    t0, idx, rows = state["t0"], 0, []
    for sid in sorted(seg_start):
        en, _ = seg_start[sid]
        n = len(en.split())
        times = word_times[idx: idx + n]
        idx += n
        if not times or sid not in seg_done:
            continue
        done_at, vi = seg_done[sid]
        rows.append({"id": sid, "at": times[0], "source": en, "translation": vi,
                     "oldest": done_at - (t0 + times[0]), "last": done_at - (t0 + times[-1])})
    return rows, holder["pipeline"]


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path, help="recorded talk: .wav, .mp3, .mp4, .m4a, ...")
    ap.add_argument("--mode", choices=("en-vi", "vi-en"), default="vi-en",
                    help="vi-en = Vietnamese speaker (default), en-vi = English speaker")
    ap.add_argument("--seconds", type=float, help="only the first N seconds of the file")
    ap.add_argument("--port", type=int, default=8001, help="display page port while measuring (default 8001, so it can run next to the live app)")
    args = ap.parse_args()
    if not args.file.exists():
        sys.exit(f"File not found: {args.file}")

    import logging
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    wav = to_wav(args.file, args.seconds)
    import array
    import wave
    with wave.open(str(wav), "rb") as w:
        length = w.getnframes() / w.getframerate()
        samples = array.array("h")
        samples.frombytes(w.readframes(w.getnframes()))
    peak = max((abs(x) for x in samples[::97]), default=0)
    if peak < 33:  # quieter than -60 dBFS everywhere
        sys.exit(f"{args.file.name} has no sound (its audio track is silent). If it is a screen recording, "
                 "turn on 'record system audio' in the recorder, or record the talk with:\n"
                 "  python run.py --record talk.wav --device <Stereo Mix number>")
    print(f"Playing {args.file.name} ({length / 60:.1f} min) in real time, mode {args.mode}.")
    print(f"Watch it live at http://localhost:{args.port}/  (Ctrl+C to stop)\n")

    rows, p = asyncio.run(run(wav, args.mode, args.port))
    if not rows:
        print("No phrases were recognised. Check the API keys and that the file has speech.")
        return 1

    st = p.status()
    oldest = [r["oldest"] for r in rows]
    last = [r["last"] for r in rows]
    src, dst = ("VI", "EN") if args.mode == "vi-en" else ("EN", "VI")
    lines = [
        f"# Delay and accuracy: {args.file.name}",
        "",
        f"- Mode {args.mode} · speech recognition `{st['asr_model']}` · translation `{st['model']}`",
        f"- {len(rows)} phrases from {length / 60:.1f} min of audio · cost ≈ {st['cost_vnd']:,} VND "
        f"(${st['cost_usd']['total']:.3f})",
        "",
        "| Delay until the translation is complete | Median | 90% within | Worst |",
        "|---|---|---|---|",
        f"| Oldest word of each phrase (longest wait) | {statistics.median(oldest):.1f} s | {pct(oldest, .9):.1f} s "
        f"| {max(oldest):.1f} s |",
        f"| Last word of each phrase | {statistics.median(last):.1f} s | {pct(last, .9):.1f} s | {max(last):.1f} s |",
        "",
        f"| # | Said at | Delay | {src} (recognised) | {dst} (translation) | Error? |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        m, s = divmod(int(r["at"]), 60)
        lines.append(f"| {r['id']} | {m}:{s:02d} | {r['oldest']:.1f} s | {r['source']} | {r['translation']} | |")
    out = ROOT / "transcripts" / f"delay_{datetime.now():%Y-%m-%d_%H%M%S}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines[:9]))
    if st.get("avg_delay_ms") is not None:
        print(f"\n(The control page's live delay figure, last 20 phrases: {st['avg_delay_ms'] / 1000:.1f} s)")
    print(f"\nFull table (every phrase, with a column to mark errors): {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
