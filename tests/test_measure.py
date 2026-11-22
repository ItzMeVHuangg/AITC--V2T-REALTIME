"""Report maths, plus an end-to-end --measure run against a fake local Deepgram server."""

import asyncio
import json
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import websockets

import v2t.asr_deepgram as asr_mod
import v2t.pipeline as pipeline_mod
from v2t.audio import WavFileSource
from v2t.config import Settings
from v2t.demo_script import DEMO_SCRIPT
from v2t.glossary import load_glossary, load_keyterms
from v2t.hub import Hub
from v2t.report import normalize_words, term_recall, word_errors, write_report
from v2t.translator import DemoTranslator

ROOT = Path(__file__).resolve().parent.parent


def test_normalize_numbers_and_punctuation():
    assert normalize_words("A 45-year-old woman, 24 hours.") == normalize_words(
        "a forty-five-year-old woman twenty four hours")


def test_word_errors():
    ref = "the brain the spinal cord".split()
    assert word_errors(ref, ref) == 0
    assert word_errors(ref, "the brain the spinal chord".split()) == 1
    assert word_errors(ref, "the brain spinal cord".split()) == 1


def test_term_recall():
    found, missed = term_recall("repair aneurysms with neuronavigation", "repair aneurysms with new navigation",
                                ["aneurysms", "neuronavigation", "craniotomy"])
    assert found == ["aneurysms"] and missed == ["neuronavigation"]


def _write_silence(path: Path, seconds: float, rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))


def test_measure_end_to_end_with_fake_deepgram(tmp_path, monkeypatch):
    sentences = [en for en, _ in DEMO_SCRIPT[:3]]
    seen = {"auth": None, "bytes": 0, "finalize": False, "keyterms": 0}

    async def fake_deepgram(ws):
        seen["auth"] = ws.request.headers.get("Authorization")
        seen["keyterms"] = ws.request.path.count("keyterm=")
        sent = 0
        async for msg in ws:
            if isinstance(msg, bytes):
                seen["bytes"] += len(msg)
                # one sentence per ~0.5 s of audio
                while sent < len(sentences) - 1 and seen["bytes"] > (sent + 1) * 16000:
                    words = sentences[sent].split()
                    await ws.send(json.dumps({"type": "Results", "is_final": False, "speech_final": False,
                                              "channel": {"alternatives": [{"transcript": " ".join(words[:3])}]}}))
                    await ws.send(json.dumps({"type": "Results", "is_final": True, "speech_final": True,
                                              "channel": {"alternatives": [{"transcript": sentences[sent]}]}}))
                    sent += 1
            else:
                data = json.loads(msg)
                if data["type"] == "Finalize":
                    seen["finalize"] = True
                    await ws.send(json.dumps({"type": "Results", "is_final": True, "speech_final": False,
                                              "channel": {"alternatives": [{"transcript": sentences[-1]}]}}))
                elif data["type"] == "CloseStream":
                    await ws.close()

    async def scenario():
        async with websockets.serve(fake_deepgram, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setattr(asr_mod, "DEEPGRAM_URL", f"ws://127.0.0.1:{port}/v1/listen")
            monkeypatch.setattr(pipeline_mod, "make_translator", lambda settings, terms: DemoTranslator(terms))

            wav = tmp_path / "talk.wav"
            _write_silence(wav, 2.0)
            settings = Settings.from_env()
            settings.deepgram_api_key = "test-key"
            settings.transcripts_dir = tmp_path / "transcripts"

            source = WavFileSource(wav, speed=4.0)  # play 4× faster to keep the test short
            pipeline = pipeline_mod.Pipeline(settings, Hub(), source=source)
            finished = asyncio.Event()
            source.on_end = pipeline.source_ended
            pipeline.on_finished = finished.set
            await pipeline.start()
            await asyncio.wait_for(finished.wait(), timeout=30)
            await pipeline.stop()
            return pipeline

    pipeline = asyncio.run(scenario())

    assert seen["auth"] == "Token test-key"
    assert seen["keyterms"] == len(pipeline.keyterms) > 0
    assert seen["bytes"] == 2.0 * 16000 * 2
    assert seen["finalize"]

    records = [json.loads(x) for x in pipeline.writer.jsonl_path.read_text(encoding="utf-8").splitlines()]
    # Phrases may be merged when they arrive faster than they're translated; no text may be lost.
    assert " ".join(r["en"] for r in records) == " ".join(sentences)
    assert all(r["vi"] and "wait_ms" in r and "cost_usd" in r for r in records)
    summary = json.loads(pipeline.writer.summary_path.read_text(encoding="utf-8"))
    assert summary["audio_seconds"] == 2.0

    terms = load_glossary(ROOT / "config" / "glossary.csv")
    out, metrics = write_report(pipeline.writer.jsonl_path, terms,
                                load_keyterms(ROOT / "config" / "keyterms.txt", terms), None)
    text = out.read_text(encoding="utf-8")
    assert "## Summary" in text and "Rating 1–5" in text
    assert metrics["segments"] == len(records) and metrics["errors"] == 0


def test_live_draft_shows_provisional_translation_then_clears(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from v2t.translator import TranslationResult, Usage

    calls = []

    class StubTranslator:
        model, effort, usage = "stub", "-", Usage()

        async def translate(self, segment, on_delta, draft=False, mode=None):
            calls.append((segment, draft))
            vi = ("NHÁP: " if draft else "") + segment.upper()
            if not draft:
                await on_delta(vi)
            return TranslationResult(vi, model="stub", latency_ms=1)

        def set_glossary(self, terms):
            pass

    monkeypatch.setattr(pipeline_mod, "make_translator", lambda settings, terms: StubTranslator())

    async def scenario():
        settings = Settings.from_env()
        settings.deepgram_api_key = "k"
        settings.transcripts_dir = tmp_path / "t"
        settings.live_draft = True
        settings.draft_interval_ms = 50
        hub = Hub()
        p = pipeline_mod.Pipeline(settings, hub, source=SimpleNamespace(sample_rate=16000, channels=1))
        loop_task = asyncio.create_task(p._draft_loop())
        worker = asyncio.create_task(p._translate_worker())

        def interim(text):
            return {"type": "Results", "is_final": False, "speech_final": False,
                    "channel": {"alternatives": [{"transcript": text}]}}

        await p._on_asr_message(interim("Neurosurgery is a"))
        await asyncio.sleep(0.4)
        first_draft = hub._draft
        await p._on_asr_message(interim("Neurosurgery is a medical specialty"))
        await asyncio.sleep(0.4)
        second_draft = hub._draft
        await p._on_asr_message({"type": "Results", "is_final": True, "speech_final": True,
                                 "channel": {"alternatives": [{"transcript": "Neurosurgery is a medical specialty."}]}})
        await asyncio.sleep(0.3)
        final_draft = hub._draft
        for t in (loop_task, worker):
            t.cancel()
        await asyncio.gather(loop_task, worker, return_exceptions=True)
        p.writer.close()
        return first_draft, second_draft, final_draft, p

    first, second, final, p = asyncio.run(scenario())
    assert first == "NHÁP: NEUROSURGERY IS A"
    assert second == "NHÁP: NEUROSURGERY IS A MEDICAL SPECIALTY"
    assert final == ""  # the final translation replaced the draft
    assert ("Neurosurgery is a medical specialty.", False) in calls
    assert p.draft_count == 2


def test_parallel_translations_keep_speaking_order(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from v2t.translator import TranslationResult, Usage

    finished = []

    class SlowFirst:
        model, effort, usage = "stub", "-", Usage()

        async def translate(self, segment, on_delta, draft=False, mode=None):
            await asyncio.sleep(0.6 if segment.startswith("First") else 0.05)  # first phrase is slow
            finished.append(segment)
            return TranslationResult(segment.upper(), model="stub", latency_ms=1, first_token_ms=1)

        def set_glossary(self, terms):
            pass

    monkeypatch.setattr(pipeline_mod, "make_translator", lambda settings, terms: SlowFirst())

    async def scenario():
        settings = Settings.from_env()
        settings.deepgram_api_key = "k"
        settings.transcripts_dir = tmp_path / "t"
        settings.live_draft = False
        hub = Hub()
        p = pipeline_mod.Pipeline(settings, hub, source=SimpleNamespace(sample_rate=16000, channels=1))
        worker = asyncio.create_task(p._translate_worker())
        p._enqueue(["First phrase is slow.", "Second phrase is fast."])
        started = asyncio.get_running_loop().time()
        while p._queue.qsize() or p._busy:
            await asyncio.sleep(0.02)
        elapsed = asyncio.get_running_loop().time() - started
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        p.writer.close()
        return hub, elapsed

    hub, elapsed = asyncio.run(scenario())
    assert finished == ["Second phrase is fast.", "First phrase is slow."]  # ran in parallel
    assert [s["en"] for s in hub._segments.values()] == ["First phrase is slow.", "Second phrase is fast."]
    assert all(s["done"] for s in hub._segments.values())
    assert elapsed < 0.6 + 0.3  # not 0.6 + 0.05 one after another plus overhead


def test_continuous_speech_is_forced_to_finalize_sentence_by_sentence(tmp_path, monkeypatch):
    """Real case (2026-11-19 15:28): 66 words stayed interim, then arrived as one block."""
    talk = ("Think of meningitis. Which is an inflammation of the layers surrounding the brain as opposed "
            "to encephalitis, which is an inflammation of the brain tissue itself. So meningitis is an "
            "inflammation of these three layers that surround the brain. If there's some injury to this "
            "tissue, you can form a hematoma.").split()
    state = {"heard": 0, "finalized": 0, "finalize_msgs": 0}

    async def fake_deepgram(ws):
        # Never finalizes on its own (continuous speech): only on a Finalize request.
        async for msg in ws:
            if isinstance(msg, bytes):
                if state["heard"] < len(talk):
                    state["heard"] += 1  # one word per audio chunk
                    words = talk[state["finalized"]:state["heard"]]
                    await ws.send(json.dumps({"type": "Results", "is_final": False, "speech_final": False,
                                              "channel": {"alternatives": [{"transcript": " ".join(words)}]}}))
            elif json.loads(msg)["type"] == "Finalize":
                state["finalize_msgs"] += 1
                words = talk[state["finalized"]:state["heard"]]
                state["finalized"] = state["heard"]
                if words:
                    await ws.send(json.dumps({"type": "Results", "is_final": True, "speech_final": False,
                                              "from_finalize": True,
                                              "channel": {"alternatives": [{"transcript": " ".join(words)}]}}))

    async def scenario():
        async with websockets.serve(fake_deepgram, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setattr(asr_mod, "DEEPGRAM_URL", f"ws://127.0.0.1:{port}/v1/listen")
            monkeypatch.setattr(pipeline_mod, "make_translator", lambda settings, terms: DemoTranslator(terms))
            monkeypatch.setattr(pipeline_mod, "FORCE_FINAL_MIN_GAP_S", 0.3)
            wav = tmp_path / "talk.wav"
            _write_silence(wav, len(talk) * 0.1 + 1.0)  # 100 ms chunks: one word each
            settings = Settings.from_env()
            settings.deepgram_api_key = "k"
            settings.transcripts_dir = tmp_path / "t"
            settings.live_draft = False
            source = WavFileSource(wav, speed=0.5)  # 200 ms per word ≈ fast speaker
            p = pipeline_mod.Pipeline(settings, Hub(), source=source)
            finished = asyncio.Event()
            source.on_end = p.source_ended
            p.on_finished = finished.set
            await p.start()
            await asyncio.wait_for(finished.wait(), timeout=60)
            await p.stop()
            return p

    p = asyncio.run(scenario())
    records = [json.loads(x) for x in p.writer.jsonl_path.read_text(encoding="utf-8").splitlines()]
    records.sort(key=lambda r: r["id"])  # written when each translation finishes (they run in parallel)
    sizes = [len(r["en"].split()) for r in records]
    assert state["finalize_msgs"] >= 3 and p.forced_finals >= 3
    assert " ".join(r["en"] for r in records) == " ".join(talk)  # nothing lost
    assert len(records) >= 4 and max(sizes) <= 25, sizes  # sentence-sized pieces, not one 60-word block
