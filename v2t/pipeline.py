"""Wires everything together: audio → Deepgram → segmenter → Claude → display + transcript."""

from __future__ import annotations

import asyncio
import logging
import re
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
MAX_MERGED_WORDS = 30  # when translation falls behind, merge waiting phrases up to this size
# Continuous speech: Deepgram may keep everything as interim text for a long time. Ask it to
# finalize once the interim text holds a finished sentence (and enough words) or gets long.
FORCE_FINAL_MIN_WORDS = 8
FORCE_FINAL_MAX_WORDS = 14
FORCE_FINAL_MIN_GAP_S = 1.5
INNER_SENTENCE_END = re.compile(r"[.?!]\s+\S")
DRAFT_MIN_WORDS = 3  # start drafting once the unfinished phrase has this many words
DRAFT_MIN_NEW_WORDS = 2  # re-draft when at least this many new words were spoken
DRAFT_COOLDOWN_S = 20  # pause drafts this long after an error (e.g. free-tier rate limit)
DRAFT_MAX_LATENCY_MS = 2500  # skip drafts while final translations take longer than this to start
MAX_PARALLEL = 3  # translations allowed to run at the same time
DISPLAY_STYLES = ("paragraph", "lines")
LATE_RETRY_S = 2.5  # one extra try for a final translation that failed because the service was busy
DRAFT_MAX_INTERVAL_S = 6.0  # slowest draft rate after repeated rate-limit errors
SPEAKING_DBFS = -45.0  # audio louder than this counts as "someone is speaking" (control page banner)



def _is_temporary(error: str) -> bool:
    e = error.lower()
    return _is_rate_limit(error) or "network" in e or " 50" in e or "overload" in e or "high demand" in e


def _is_rate_limit(error: str) -> bool:
    e = error.lower()
    return "rate limit" in e or "quota" in e or "429" in e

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
        self._inflight = 0  # translations currently running
        self._running: set[asyncio.Task] = set()
        self.on_finished = None  # called after a WAV file has been fully processed (measure mode)

        # Live draft: provisional translation of the phrase that is still being spoken.
        self.live_draft = settings.live_draft and not demo
        self._draft_task: asyncio.Task | None = None
        self._draft_gen = 0  # bumped when a final translation starts; older drafts are discarded
        self._last_draft_en = ""
        self._last_draft_at = 0.0
        self._draft_cooldown_until = 0.0
        self._draft_interval = settings.draft_interval_ms / 1000  # grows after rate-limit errors
        self.draft_count = 0
        self.draft_cost_usd = 0.0

        self.paused = False
        self.show_english = settings.show_english
        self.display_style = settings.display_style if settings.display_style in DISPLAY_STYLES else "paragraph"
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
        self._last_force_final = 0.0
        self.forced_finals = 0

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
        tasks = [*self._tasks, *self._running]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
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

    async def set_show_english(self, show: bool) -> None:
        """Show or hide the English original on every open display page."""
        self.show_english = show
        log.info("English original on display: %s", "shown" if show else "hidden")
        await self._push_status()

    async def set_display_style(self, style: str) -> None:
        """'paragraph' (flowing text) or 'lines' (one line per phrase) on every open display page."""
        self.display_style = style
        log.info("Display style: %s", style)
        await self._push_status()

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
        if state == "connected" and not self.paused:
            log.info("=========== READY: speak now ===========")
        await self._push_status()

    def phase(self) -> str:
        """One word for the operator: what the app is doing right now."""
        if self.paused:
            return "paused"
        state = self.asr.state
        if state == "error":
            return "error"
        if state != "connected":
            return "connecting"
        speaking = self.level_db > SPEAKING_DBFS and time.monotonic() - self._last_audio_at < 1.0
        return "listening" if speaking else "ready"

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
            if not data.get("is_final"):
                self._maybe_force_final(transcript)
        elif kind == "UtteranceEnd":
            self._enqueue(self.segmenter.on_utterance_end())
            await self.hub.interim(self.segmenter.preview())

    def _maybe_force_final(self, interim: str) -> None:
        """Ask Deepgram to finalize now if the speaker keeps talking past a sentence end."""
        now = time.monotonic()
        if now - self._last_force_final < FORCE_FINAL_MIN_GAP_S:
            return
        words = len(interim.split())
        finished_sentence_inside = words >= FORCE_FINAL_MIN_WORDS and INNER_SENTENCE_END.search(interim)
        if finished_sentence_inside or words >= FORCE_FINAL_MAX_WORDS:
            self._last_force_final = now
            self.forced_finals += 1
            asyncio.get_running_loop().create_task(self.asr.finalize())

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

    @property
    def _busy(self) -> bool:
        return self._inflight > 0

    async def _translate_worker(self) -> None:
        """Start translations in speaking order, up to MAX_PARALLEL at once.

        Lines are added to the display in order when they start, so a phrase that finishes
        translating early still appears in the right place.
        """
        slots = asyncio.Semaphore(MAX_PARALLEL)
        running = self._running
        while True:
            segment, queued_at = await self._queue.get()
            all_busy = slots.locked()
            await slots.acquire()
            # Only if every slot was busy (we fell behind): merge waiting phrases to catch up.
            while all_busy and not self._queue.empty() and len(segment.split()) < MAX_MERGED_WORDS:
                more, _ = self._queue.get_nowait()
                segment = f"{segment} {more}"
            self._inflight += 1
            self.seg_id += 1
            sid = self.seg_id
            # The final translation takes over from the draft of this phrase.
            self._draft_gen += 1
            self._last_draft_en = ""
            draft_vi = self.hub.current_draft
            await self.hub.draft("")
            await self.hub.segment_start(sid, segment, placeholder=draft_vi)
            task = asyncio.create_task(self._translate_one(sid, segment, queued_at, draft_vi),
                                       name=f"translate-{sid}")
            running.add(task)

            def done(t: asyncio.Task) -> None:
                running.discard(t)
                self._inflight -= 1
                slots.release()
                if not t.cancelled() and t.exception():
                    log.error("Translation step failed", exc_info=t.exception())

            task.add_done_callback(done)

    async def _translate_one(self, sid: int, segment: str, queued_at: float, draft_vi: str = "") -> None:
        wait_ms = int((time.monotonic() - queued_at) * 1000)

        async def on_delta(text: str) -> None:
            await self.hub.segment_delta(sid, text)

        result = await self.translator.translate(segment, on_delta)
        if result.error and not result.vietnamese and _is_temporary(result.error):
            # Busy/overloaded service: one more try a little later. The line keeps its place on screen.
            log.info("Segment %d: %s; retrying in %.1fs", sid, result.error, LATE_RETRY_S)
            await asyncio.sleep(LATE_RETRY_S)
            result = await self.translator.translate(segment, on_delta)

        error = result.error
        if error and draft_vi and not result.vietnamese:
            # Final translation failed (e.g. quota): keep the live draft rather than a gap.
            log.warning("Segment %d: final translation failed (%s); showing the draft instead", sid, error)
            result.vietnamese, error = draft_vi, None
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
        if result.error and _is_rate_limit(result.error):
            self._slow_down_drafts(result.error)  # finals come first: drafts give up their share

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

    def _slow_down_drafts(self, reason: str) -> None:
        """After a rate-limit error: pause drafts and halve how often they are requested (max 6 s)."""
        self._draft_interval = min(self._draft_interval * 2, DRAFT_MAX_INTERVAL_S)
        self._draft_cooldown_until = time.monotonic() + DRAFT_COOLDOWN_S
        log.info("Live draft paused for %ds and slowed to every %.1fs: %s",
                 DRAFT_COOLDOWN_S, self._draft_interval, reason)

    async def _draft_loop(self) -> None:
        while True:
            await asyncio.sleep(0.2)
            interval = self._draft_interval
            now = time.monotonic()
            if self.paused or now < self._draft_cooldown_until or now - self._last_draft_at < interval:
                continue
            if self._draft_task is not None and not self._draft_task.done():
                continue  # one draft at a time
            slow = self._first_tokens and sum(self._first_tokens) / len(self._first_tokens) > DRAFT_MAX_LATENCY_MS
            if slow or self._inflight >= MAX_PARALLEL:
                continue  # the service is slow or busy: drafts would arrive too late and only add load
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
            if _is_rate_limit(result.error):
                self._slow_down_drafts(result.error)
            else:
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
            "phase": self.phase(),
            "paused": self.paused,
            "show_english": self.show_english,
            "display_style": self.display_style,
            "asr_state": self.asr.state,
            "asr_detail": self.asr_detail,
            "source": getattr(self.source, "name", "demo"),
            "level_db": round(self.level_db, 1),
            "model": self.translator.model,
            "segments": self.seg_id,
            "drafts": self.draft_count if self.live_draft else None,
            "forced_finals": self.forced_finals,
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
