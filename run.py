"""V2T-REALTIME: real-time English speech → Vietnamese text for medical meetings.

Live use:
  python run.py --list-devices              # show audio inputs
  python run.py --device 3                  # live: capture from input device #3
  python run.py --demo                      # no API keys: scripted 5-minute talk, prepared translations
  python run.py --browser                   # web: the control page's browser sends the microphone

5-minute real-API measurement:
  python run.py --print-script > reading_script.txt   # the text to read aloud
  python run.py --record talk.wav --device 3          # record someone reading it (Ctrl+C to stop)
  python run.py --wav talk.wav --measure              # run it through the real APIs, then write a report

Other:
  python run.py --wav talk.wav              # rehearsal: play a WAV file as if it were live
  python run.py --translate "Text to test"  # translate one sentence with Claude and exit
  python run.py --brief 2026-11-23          # meeting record: AI summary + full text for doctors
  python run.py --report transcripts/session_X.jsonl --reference demo   # rebuild a report
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from v2t.config import Settings


def use_utf8_console() -> None:
    # Windows consoles default to a code page that can't print Vietnamese.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def setup_logging(verbose: bool, to_file: bool = False) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if to_file:
        # Keep a log of every run, so problems during a session can be diagnosed afterwards.
        from datetime import datetime

        from v2t.config import ROOT

        log_dir = ROOT / "logs"
        log_dir.mkdir(exist_ok=True)
        handlers.append(logging.FileHandler(log_dir / f"v2t_{datetime.now():%Y-%m-%d_%H%M%S}.log", encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )
    for noisy in ("httpx", "httpx2", "websockets", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def parse_device(value: str | None):
    return int(value) if value and value.isdigit() else value


def cmd_list_devices() -> None:
    from v2t.audio import list_input_devices

    print("Audio input devices (use the number with --device):\n")
    for d in list_input_devices():
        print(f"  [{d['index']:>2}] {d['name']}  ({d['hostapi']}, {d['sample_rate']} Hz)")
    print("\nTip: to capture the computer's own sound (online meeting), choose 'Stereo Mix'"
          " or a virtual audio cable such as VB-CABLE Output.")


def cmd_print_script() -> None:
    from v2t.demo_script import DEMO_SCRIPT

    print("Read this aloud at a normal lecture pace (about 5 minutes). Pause briefly between paragraphs.\n")
    for i, (en, _) in enumerate(DEMO_SCRIPT):
        print(en, end="\n\n" if i % 4 == 3 else " ")
    print()


def cmd_record(path: Path, device, seconds: float | None) -> int:
    from v2t.audio import record_wav

    print(f"Recording to {path}. Read the script now. Press Ctrl+C to stop"
          + (f" (stops by itself after {seconds:.0f} s)." if seconds else "."))
    duration = record_wav(path, device, seconds)
    print(f"Saved {duration / 60:.1f} min to {path}")
    print(f"Next: python run.py --wav {path} --measure")
    return 0


def cmd_report(settings: Settings, jsonl: Path, reference: str | None) -> int:
    from v2t.glossary import load_glossary, load_keyterms
    from v2t.report import write_report

    terms = load_glossary(settings.glossary_path)
    keyterms = load_keyterms(settings.keyterms_path, terms)
    out, m = write_report(jsonl, terms, keyterms, reference, settings.usd_to_vnd)
    print_summary(out, m)
    return 0


def print_summary(path: Path, m: dict) -> None:
    def s(ms):
        return "–" if ms is None else f"{ms / 1000:.2f} s"

    print("\n================ MEASUREMENT ================")
    print(f"Audio:                     {m['audio_seconds'] / 60:.1f} min, {m['segments']} segments")
    if "wer" in m:
        n = len(m["term_found"]) + len(m["term_missed"])
        print(f"Speech recognition:        {100 - m['wer'] * 100:.1f}% word accuracy (WER {m['wer'] * 100:.1f}%)")
        print(f"Medical terms recognised:  {len(m['term_found'])} / {n}"
              + (f"   missed: {', '.join(m['term_missed'])}" if m["term_missed"] else ""))
    print(f"Vietnamese appears after:  {s(m['shown_after_phrase_median_ms'])} median,"
          f" {s(m['shown_after_phrase_p90_ms'])} p90 (after the phrase is recognised)")
    print(f"Glossary warnings:         {m['glossary_flagged_segments']}    errors: {m['errors']}")
    print(f"Cost of this run:          ${m['cost_usd']:.3f} ≈ {m['cost_vnd']:,} VND"
          + (f"   (≈ ${m['cost_per_hour_usd']:.2f}/hour)" if m.get("cost_per_hour_usd") else ""))
    print(f"Full report:               {path}")
    print("=============================================\n")


async def cmd_translate(settings: Settings, text: str) -> int:
    from v2t.glossary import load_glossary, missing_terms, term_label
    from v2t.translator import make_translator

    terms = load_glossary(settings.glossary_path)
    tr = make_translator(settings, terms)
    mode = settings.mode
    src, dst = ("VI", "EN") if mode == "vi-en" else ("EN", "VI")

    async def on_delta(t: str) -> None:
        print(t, end="", flush=True)

    print(f"Translator: {settings.translator} · model: {tr.model} · mode: {mode}\n{src}: {text}\n{dst}: ",
          end="", flush=True)
    result = await tr.translate(text, on_delta, mode=mode)
    print()
    if result.error:
        print(f"ERROR: {result.error}")
        return 1
    if result.refused:
        print("Translation declined.")
        return 1
    flags = [term_label(t, mode) for t in missing_terms(text, result.vietnamese, terms, mode)]
    u = tr.usage
    print(f"\nFirst word after {result.first_token_ms} ms, done after {result.latency_ms} ms"
          f" | tokens in={u.input_tokens} out={u.output_tokens} cache_read={u.cache_read_tokens}"
          f" cache_write={u.cache_write_tokens} | cost ${u.cost_usd:.5f}")
    if flags:
        print(f"Glossary check: missing translated term for {flags}")
    return 0


async def cmd_brief(settings: Settings, date: str, title: str, with_summary: bool, start: str = "",
                    end: str = "") -> int:
    from v2t.brief import build_brief

    def progress(step: str, done: int, total: int) -> None:
        print(f"\r  {step}: {done}/{total}   ", end="", flush=True)

    try:
        path, summary = await build_brief(settings, date, title, with_summary, progress, start, end)
    except ValueError as e:
        print(e)
        return 1
    print()
    if summary is not None:
        print(f"Summary: {len(summary.sections)} sections, {len(summary.takeaways)} key points"
              f" · {summary.model} · ${summary.cost_usd:.3f} ≈ {summary.cost_usd * settings.usd_to_vnd:,.0f} VND")
    print(f"Saved: {path}")
    print("Doctors read it at  /brief  on the display server, or send them the file itself.")
    return 0


def check_environment(needs_device: bool = True) -> bool:
    """Stop with a clear message if run with a Python that lacks this project's packages."""
    missing = []
    modules = ("fastapi", "uvicorn", "websockets", "segno", "dotenv")
    for module in (("sounddevice",) if needs_device else ()) + modules:
        try:
            __import__(module)
        except (ImportError, OSError):  # OSError: sounddevice without the PortAudio library
            missing.append(module)
    if not missing:
        return True
    here = Path(__file__).resolve().parent
    own = here / ".venv" / "Scripts" / "python.exe"
    print(f"Missing packages: {', '.join(missing)}")
    print(f"This Python is not the project's environment:\n  {sys.executable}")
    if own.exists():
        print("\nUse the project's own Python instead, for example:")
        print(f'  & "{own}" run.py --list-devices')
        print("or in this terminal:  deactivate ;  .venv\\Scripts\\activate")
        print("In VS Code: Ctrl+Shift+P → 'Python: Select Interpreter' → choose V2T-REALTIME\\.venv")
    else:
        print("\nInstall the packages:  pip install -r requirements.txt")
    return False


def main() -> int:
    use_utf8_console()
    if not check_environment(needs_device=not ({"--browser", "--demo"} & set(sys.argv))):
        return 3
    parser =argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--device", help="input device number or name (default: system default input)")
    src.add_argument("--wav", type=Path, help="play a 16-bit WAV file in real time instead of live audio")
    src.add_argument("--demo", action="store_true", help="scripted talk + prepared translations, no API keys")
    src.add_argument("--browser", action="store_true",
                     help="web deployment: the control page's browser sends the microphone (needs CONTROL_PIN"
                          " unless the browser runs on this computer)")
    parser.add_argument("--loop", action="store_true", help="with --wav: repeat the file forever")
    parser.add_argument("--measure", action="store_true",
                        help="with --wav: stop when the file ends and write a measurement report")
    parser.add_argument("--reference", default=None,
                        help='script read aloud, for accuracy: "demo" (built-in script) or a .txt file. '
                             'Default with --measure: demo')
    parser.add_argument("--no-reference", action="store_true", help="with --measure: skip accuracy vs. a script")
    parser.add_argument("--record", type=Path, metavar="OUT.wav", help="record an input device to a WAV file")
    parser.add_argument("--seconds", type=float, help="with --record: stop after this many seconds")
    parser.add_argument("--report", type=Path, metavar="SESSION.jsonl", help="rebuild the report for a session")
    parser.add_argument("--print-script", action="store_true", help="print the 5-minute script to read aloud")
    parser.add_argument("--list-devices", action="store_true", help="list audio input devices and exit")
    parser.add_argument("--brief", metavar="YYYY-MM-DD",
                        help="meeting record of that day: AI summary + full text, as transcripts/brief_<date>.html")
    parser.add_argument("--title", default="", help="with --brief: title of the meeting (default: from the summary)")
    parser.add_argument("--no-summary", action="store_true", help="with --brief: full text only, no AI summary")
    parser.add_argument("--from", dest="start", default="", metavar="HH:MM",
                        help="with --brief: meeting start (leaves out rehearsals before it)")
    parser.add_argument("--to", dest="end", default="", metavar="HH:MM", help="with --brief: meeting end")
    parser.add_argument("--translate", metavar="TEXT", help="translate one text and exit (direction: --mode)")
    parser.add_argument("--mode", choices=("en-vi", "vi-en"),
                        help="translation direction at start: en-vi = foreign speaker (default from .env MODE), "
                             "vi-en = Vietnamese speaker. Can be switched live on the control page")
    parser.add_argument("--port", type=int, help="web server port (default from .env, 8000)")
    parser.add_argument("--host", help="web server host (default 0.0.0.0 = reachable on the LAN)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    runs_server = not (args.list_devices or args.print_script or args.record or args.report or args.translate
                       or args.brief)
    setup_logging(args.verbose, to_file=runs_server)
    if runs_server:
        print("Starting V2T-REALTIME… wait for the line  'READY: speak now'  (a few seconds).")
    settings = Settings.from_env()
    if args.port:
        settings.port = args.port
    if args.host:
        settings.host = args.host
    if args.mode:
        settings.mode = args.mode
    reference = None if args.no_reference else (args.reference or ("demo" if args.measure else None))

    if args.list_devices:
        cmd_list_devices()
        return 0
    if args.print_script:
        cmd_print_script()
        return 0
    if args.record:
        return cmd_record(args.record, parse_device(args.device), args.seconds)
    if args.report:
        return cmd_report(settings, args.report, args.reference)
    if args.translate:
        return asyncio.run(cmd_translate(settings, args.translate))
    if args.brief:
        return asyncio.run(cmd_brief(settings, args.brief, args.title, not args.no_summary,
                                     args.start, args.end))
    if args.measure and not args.wav:
        parser.error("--measure needs --wav FILE (record one with --record)")

    source = None
    if not args.demo:
        if not settings.deepgram_api_key:
            print("DEEPGRAM_API_KEY is missing. Copy .env.example to .env and fill it in (or use --demo).")
            return 2
        if settings.translator == "gemini" and not settings.gemini_api_key:
            print("GEMINI_API_KEY is missing in .env (TRANSLATOR=gemini).")
            return 2
        if settings.translator in ("openai", "chatgpt") and not settings.openai_api_key:
            print("OPENAI_API_KEY is missing in .env (TRANSLATOR=openai).")
            return 2
        if settings.translator == "claude" and not os.getenv("ANTHROPIC_API_KEY"):
            print("Warning: ANTHROPIC_API_KEY is not set in .env; translation will fail unless another"
                  " Anthropic credential is configured. To test for free, set TRANSLATOR=gemini.")
        from v2t.audio import BrowserSource, DeviceSource, WavFileSource

        if args.browser:
            source = BrowserSource()
        elif args.wav:
            source = WavFileSource(args.wav, loop=args.loop and not args.measure)
        else:
            source = DeviceSource(parse_device(args.device))

    import uvicorn

    from v2t.pipeline import Pipeline
    from v2t.server import create_app

    holder: dict = {}

    def make_pipeline(hub):
        pipeline = Pipeline(settings, hub, source=source, demo=args.demo)
        if args.measure:
            source.on_end = pipeline.source_ended
            pipeline.on_finished = lambda: setattr(holder["server"], "should_exit", True)
        holder["pipeline"] = pipeline
        return pipeline

    app = create_app(make_pipeline, settings.port)
    server = uvicorn.Server(uvicorn.Config(app, host=settings.host, port=settings.port,
                                           log_level="warning", ws_ping_interval=20))
    holder["server"] = server
    server.run()

    if args.measure and "pipeline" in holder:
        jsonl = holder["pipeline"].writer.jsonl_path
        if jsonl.exists() and jsonl.stat().st_size > 0:
            return cmd_report(settings, jsonl, reference)
        print("No segments were produced. Check the console messages above (API keys, audio file).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
