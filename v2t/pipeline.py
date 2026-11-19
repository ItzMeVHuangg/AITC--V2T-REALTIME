"""Wires everything together: audio → Deepgram → segmenter → Claude → display + transcript."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque

from .asr_deepgram import DeepgramStreamer
from .audio import level_dbfs
from .config import Settings
from .demo import DemoStreamer
from .glossary import load_glossary, load_keyterms, missing_terms
from .hub import Hub, TranscriptWriter
from .segmenter import Segmenter
from .translator import DemoTranslator, Translator, make_translator

log = logging.getLogger(__name__)

DEEPGRAM_USD_PER_MIN = 0.0077  # Nova-3 Medical streaming list price (approximate)
MAX_MERGED_WORDS = 60  # when translation falls behind, merge waiting phrases up to this size
DRAFT_MIN_WORDS = 3  # start drafting once the unfinished phrase has this many words
DRAFT_MIN_NEW_WORDS = 2  # re-draft when at least this many new words were spoken
DRAFT_COOLDOWN_S = 20  # pause drafts this long after an error (e.g. free-tier rate limit)


class Pipeline:
    def __init__(self, settings: Settings, hub: Hub, source=None, demo: bool = False) -> None:
        self.settings = settings
        self.hub = hub
        self.source = source
        self.demo = demo

        self.terms = load_glossary(settings.glossary_path)
        self.keyterms = load_keyterms(settings.keyterms_path, self.terms)

        if demo:
            self.translator: Translator = DemoTranslator(self.terms, settings.context_segments)
            self.asr = DemoStreamer(self._on_asr_message, self._on_asr_state)
        else:
            self.translator = make_translator(settings, self.terms)
            self.asr = DeepgramStreamer(
                settings.deepgram_api_key,
                model=settings.deepgram_model,
                language=settings.deepgram_language,
                sample_rate=source.sample_rate,
                channels=source.channels,
                keyterms=self.keyterms,
                endpointing_ms=settings.endpointing_ms,
                utterance_end_ms=settings.utterance_end_ms,
                on_message=self._on_asr_message,
                on_state=self._on_asr_state,
            )

        self.segmenter = Segmenter(max_words=settings.max_segment_words,
                                   hold_incomplete_s=settings.hold_incomplete_ms / 1000)
        self.writer = TranscriptWriter(settings.transcripts_dir)
        self._queue: asyncio.Queue[tuple[str, float]] = asyncio.Queue()  # (text, time queued)
        self._tasks: list[asyncio.Task] = []
        self._busy = False
        self.on_finished = None  # called after a WAV file has been fully processed (measure mode)

        # Live draft: provisional translation of the phrase that is still being spoken.
        self.live_draft = settings.live_draft and not demo
        self._draft_task: asyncio.Task | None = None
        self._draft_gen = 0  # bumped when a final translation starts; older drafts are discarded
        self._last_draft_en = ""
        self._last_draft_at = 0.0
        self._draft_cooldown_until = 0.0
        self.draft_count = 0
        self.draft_cost_usd = 0.0

        self.paused = False
        self.started_at = time.monotonic()
        self.seg_id = 0
        self.level_db = -90.0
        self._last_audio_at = 0.0
        self.asr_detail = ""
        self.flagged = 0
        self.errors = 0
        self.last_error = ""
        self._latencies: deque[int] = deque(maxlen=20)
        self._first_tokens: deque[int] = deque(maxlen=20)

    # ---------- lifecycle ----------

    async def start(self) -> None:
        log.info("Glossary: %d terms | key terms for speech recognition: %d", len(self.terms), len(self.keyterms))
        log.info("Transcript: %s", self.writer.txt_path)
        self._tasks = [
            asyncio.create_task(self.asr.run(), name="asr"),
            asyncio.create_task(self._translate_worker(), name="translate"),
            asyncio.create_task(self._status_loop(), name="status"),
        ]
        if self.live_draft:
            self._tasks.append(asyncio.create_task(self._draft_loop(), name="draft"))
        if self.source is not None:
            await self.source.start(self._on_audio)

    async def stop(self) -> None:
        if self.source is not None:
            await self.source.stop()
        await self.asr.stop()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self.writer.close()

    async def pause(self) -> None:
        if self.paused:
            return
        self.paused = True
        self._enqueue(self.segmenter.reset())
        await self.hub.interim("")
        await self.hub.draft("")
        await self.asr.pause()
        log.info("Paused (audio is no longer sent)")

    async def resume(self) -> None:
        if not self.paused:
            return
        self.paused = False
        await self.asr.resume()
        log.info("Resumed")

    async def reload_terms(self) -> dict:
        self.terms = load_glossary(self.settings.glossary_path)
        self.keyterms = load_keyterms(self.settings.keyterms_path, self.terms)
        self.translator.set_glossary(self.terms)
        await self.asr.set_keyterms(self.keyterms)
        log.info("Reloaded: %d glossary terms, %d key terms", len(self.terms), len(self.keyterms))
        return {"glossary": len(self.terms), "keyterms": len(self.keyterms)}

    # ---------- audio → speech recognition ----------

    def _on_audio(self, chunk: bytes) -> None:
        if self.paused:
            return
        self.level_db = level_dbfs(chunk)
        self._last_audio_at = time.monotonic()
        self.asr.send_audio(chunk)

    async def _on_asr_state(self, state: str, detail: str) -> None:
        self.asr_detail = detail
        log.info("Speech recognition: %s %s", state, detail)
        await self._push_status()

    async def _on_asr_message(self, data: dict) -> None:
        kind = data.get("type")
        if kind == "Results":
            alts = (data.get("channel") or {}).get("alternatives") or [{}]
            transcript = alts[0].get("transcript", "") or ""
            segments = self.segmenter.on_result(
                transcript, bool(data.get("is_final")), bool(data.get("speech_final"))
            )
            self._enqueue(segments)
            await self.hub.interim(self.segmenter.preview())
        elif kind == "UtteranceEnd":
            self._enqueue(self.segmenter.on_utterance_end())
            await self.hub.interim(self.segmenter.preview())

    def _enqueue(self, segments: list[str]) -> None:
        now = time.monotonic()
        for s in segments:
            self._queue.put_nowait((s, now))

    # ---------- end of a WAV file (measure mode) ----------

    def source_ended(self) -> None:
        asyncio.get_running_loop().create_task(self._finish_after_source())

    async def _finish_after_source(self) -> None:
        log.info("Audio finished; collecting the last results…")
        await self.asr.finalize()
        await asyncio.sleep(3.0)  # let the last speech-recognition results arrive
        self._enqueue(self.segmenter.reset())
        await self.hub.interim("")
        while not self._queue.empty() or self._busy:
            await asyncio.sleep(0.2)
        self.writer.write_summary(self.summary())
        log.info("Measurement finished. Session files: %s", self.writer.jsonl_path.parent)
        if self.on_finished:
            self.on_finished()

    def summary(self) -> dict:
        s = self.settings
        return {
            "status": self.status(),
            "audio_seconds": round(self.asr.audio_seconds, 1),
            "settings": {
                "translator": "demo" if self.demo else s.translator,
                "translation_model": self.translator.model,
                "translation_effort": self.translator.effort,
                "deepgram_model": s.deepgram_model,
                "endpointing_ms": s.endpointing_ms,
                "utterance_end_ms": s.utterance_end_ms,
                "max_segment_words": s.max_segment_words,
                "context_segments": s.context_segments,
                "keyterms": len(self.keyterms),
                "glossary_terms": len(self.terms),
            },
            "live_draft": self.live_draft,
            "draft_count": self.draft_count,
            "draft_cost_usd": round(self.draft_cost_usd, 6),
            "deepgram_usd_per_min": DEEPGRAM_USD_PER_MIN,
            "usd_to_vnd": s.usd_to_vnd,
        }

    # ---------- translation ----------

    async def _translate_worker(self) -> None:
        while True:
            segment, queued_at = await self._queue.get()
            self._busy = True
            # If translation fell behind, merge waiting phrases so we catch up.
            while not self._queue.empty() and len(segment.split()) < MAX_MERGED_WORDS:
                more, _ = self._queue.get_nowait()
                segment = f"{segment} {more}"
            try:
                await self._translate_one(segment, queued_at)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Translation step failed")
            finally:
                self._busy = False

    async def _translate_one(self, segment: str, queued_at: float) -> None:
        wait_ms = int((time.monotonic() - queued_at) * 1000)
        self.seg_id += 1
        sid = self.seg_id
        # The final translation takes over from the draft of this phrase.
        self._draft_gen += 1
        self._last_draft_en = ""
        await self.hub.draft("")
        await self.hub.segment_start(sid, segment)

        async def on_delta(text: str) -> None:
            await self.hub.segment_delta(sid, text)

        result = await self.translator.translate(segment, on_delta)

        error = result.error
        if result.refused:
            error = "Không dịch được đoạn này (bị từ chối) / translation declined"
        flags: list[str] = []
        if result.vietnamese:
            flags = [t.main_en for t in missing_terms(segment, result.vietnamese, self.terms)]
            self._latencies.append(result.latency_ms)
            if result.first_token_ms is not None:
                self._first_tokens.append(result.first_token_ms)
        if flags:
            self.flagged += 1
            log.warning("Glossary check: missing Vietnamese for %s in segment %d", flags, sid)
        if error:
            self.errors += 1
            self.last_error = error

        await self.hub.segment_done(sid, result.vietnamese, flags, error)
        self.writer.write(
            sid, segment, result.vietnamese, flags, result.model, result.latency_ms, error,
            wait_ms=wait_ms,
            first_token_ms=result.first_token_ms,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cache_read_tokens=result.cache_read_tokens,
            cache_write_tokens=result.cache_write_tokens,
            cost_usd=round(result.cost_usd, 6),
        )

    # ---------- live draft ----------

    async def _draft_loop(self) -> None:
        interval = self.settings.draft_interval_ms / 1000
        while True:
            await asyncio.sleep(0.2)
            now = time.monotonic()
            if self.paused or now < self._draft_cooldown_until or now - self._last_draft_at < interval:
                continue
            if self._draft_task is not None and not self._draft_task.done():
                continue  # one draft at a time
            text = self.segmenter.preview()
            words = len(text.split())
            if words < DRAFT_MIN_WORDS or text == self._last_draft_en:
                continue
            # Skip tiny changes unless the draft is getting old.
            if (words - len(self._last_draft_en.split()) < DRAFT_MIN_NEW_WORDS
                    and now - self._last_draft_at < interval * 2):
                continue
            self._last_draft_en = text
            self._last_draft_at = now
            self._draft_task = asyncio.create_task(self._run_draft(text, self._draft_gen), name="draft-request")

    async def _run_draft(self, text: str, gen: int) -> None:
        async def ignore(_: str) -> None:
            pass

        try:
            result = await self.translator.translate(text, ignore, draft=True)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Draft translation failed")
            return
        self.draft_count += 1
        self.draft_cost_usd += result.cost_usd
        if result.error:
            # Never let drafts compete with final translations for a rate limit.
            self._draft_cooldown_until = time.monotonic() + DRAFT_COOLDOWN_S
            log.info("Live draft paused for %ds: %s", DRAFT_COOLDOWN_S, result.error)
            return
        if gen == self._draft_gen and result.vietnamese and self.segmenter.preview():
            await self.hub.draft(result.vietnamese)

    # ---------- status ----------

    async def _status_loop(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            if not self.paused:
                stale = self.segmenter.flush_if_stale()
                if stale:
                    self._enqueue(stale)
                    await self.hub.interim(self.segmenter.preview())
                if (self.hub.has_draft and not self.segmenter.preview()
                        and self._queue.empty() and not self._busy):
                    await self.hub.draft("")  # the phrase was dropped as noise
            if time.monotonic() - self._last_audio_at > 1.0:
                self.level_db = -90.0
            await self._push_status()

    def status(self) -> dict:
        usage = self.translator.usage
        dg_usd = 0.0 if self.demo else self.asr.audio_seconds / 60 * DEEPGRAM_USD_PER_MIN
        total_usd = dg_usd + usage.cost_usd

        def avg(values: deque[int]) -> int | None:
            return int(sum(values) / len(values)) if values else None

        return {
            "demo": self.demo,
            "paused": self.paused,
            "asr_state": self.asr.state,
            "asr_detail": self.asr_detail,
            "source": getattr(self.source, "name", "demo"),
            "level_db": round(self.level_db, 1),
            "model": self.translator.model,
            "segments": self.seg_id,
            "drafts": self.draft_count if self.live_draft else None,
            "queue": self._queue.qsize(),
            "avg_latency_ms": avg(self._latencies),
            "avg_first_token_ms": avg(self._first_tokens),
            "flagged": self.flagged,
            "errors": self.errors,
            "last_error": self.last_error,
            "glossary_terms": len(self.terms),
            "keyterms": len(self.keyterms),
            "audio_minutes": round(self.asr.audio_seconds / 60, 1),
            "dropped_audio_chunks": self.asr.dropped_chunks,
            "tokens": {
                "input": usage.input_tokens,
                "output": usage.output_tokens,
                "cache_read": usage.cache_read_tokens,
                "cache_write": usage.cache_write_tokens,
            },
            "cost_usd": {"speech": round(dg_usd, 3), "translation": round(usage.cost_usd, 3),
                         "total": round(total_usd, 3)},
            "cost_vnd": int(total_usd * self.settings.usd_to_vnd),
            "uptime_s": int(time.monotonic() - self.started_at),
            "clients": self.hub.client_count,
        }

    async def _push_status(self) -> None:
        await self.hub.status(self.status())
