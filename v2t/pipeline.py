"""Wires everything together: audio → speech recognition → segmenter → translator → display + transcript.

Speech recognition: Deepgram (streaming) for English speakers; for Vietnamese speakers, OpenAI
gpt-transcribe on pieces cut at pauses (asr_chunked.py), because Deepgram's Vietnamese got most
medical terms wrong. Both run side by side; switching the mode pauses one and resumes the other.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import re
import time
from collections import deque

from .asr_chunked import ChunkedTranscriber
from .asr_deepgram import DeepgramStreamer
from .audio import level_dbfs
from .config import MODES, Settings
from .demo import DemoStreamer
from .glossary import load_glossary, load_keyterms, missing_terms, term_label
from .hub import Hub, TranscriptWriter
from .segmenter import Segmenter
from .translator import DemoTranslator, Translator, make_translator

log = logging.getLogger(__name__)

# Offered on the control page; any other model name can be typed too.
MODEL_SUGGESTIONS = {
    "openai": ["gpt-6-luna", "gpt-6.1-terra"],
    "claude": ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"],
    "gemini": ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.6-flash"],
}


async def _ignore(_: str) -> None:
    pass


async def check_deepgram_key(key: str) -> None:
    """Raise ValueError if Deepgram refuses the key (checked before switching to it)."""
    import httpx2 as httpx

    try:
        async with httpx.AsyncClient(timeout=10) as http:
            r = await http.get("https://api.deepgram.com/v1/projects", headers={"Authorization": f"Token {key}"})
    except httpx.HTTPError as e:
        raise ValueError(f"Could not reach Deepgram to check the key: {e}") from None
    if r.status_code in (401, 403):
        raise ValueError("Deepgram refused this key, nothing was changed")

DEEPGRAM_USD_PER_MIN = 0.0077  # Nova-3 Medical streaming list price (approximate)
# TRANSLATOR setting → whose API key pays for translation (control page: credit per key).
TRANSLATOR_PROVIDER = {"claude": "anthropic", "gemini": "gemini", "openai": "openai", "chatgpt": "openai"}
MAX_MERGED_WORDS = 30  # when translation falls behind, merge waiting phrases up to this size
# Continuous speech: Deepgram may keep everything as interim text for a long time. Ask it to
# finalize once the interim text holds a finished sentence, gets long, or has waited too long
# (so the segmenter's delay cap has finished words to work with).
FORCE_FINAL_MIN_WORDS = 5
FORCE_FINAL_MAX_WORDS = 10
FORCE_FINAL_MIN_GAP_S = 1.0
FORCE_FINAL_AGE_FRACTION = 0.6  # ...or once the waiting text is this share of MAX_SEGMENT_AGE old
INNER_SENTENCE_END = re.compile(r"[.?!]\s+\S")
DRAFT_MIN_WORDS = 3  # start drafting once the unfinished phrase has this many words
DRAFT_MIN_NEW_WORDS = 2  # re-draft when at least this many new words were spoken
DRAFT_COOLDOWN_S = 20  # pause drafts this long after an error (e.g. free-tier rate limit)
DRAFT_MAX_LATENCY_MS = 2500  # skip drafts while final translations take longer than this to start
MAX_PARALLEL = 4  # translations allowed to run at the same time
DISPLAY_STYLES = ("paragraph", "lines")
LATE_RETRY_S = 2.5  # one extra try for a final translation that failed because the service was busy
DRAFT_MAX_INTERVAL_S = 6.0  # slowest draft rate after repeated rate-limit errors
SPEAKING_DBFS = -45.0  # audio louder than this counts as "someone is speaking" (control page banner)
TICK_S = 0.25  # how often waiting text is checked against the hold / delay-cap rules
SOURCE_LANG = {"en-vi": "en", "vi-en": "vi"}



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
        self._vi_fallback = ""  # why Vietnamese moved from OpenAI to Deepgram ("" = it did not)
        self._retired_asrs: list = []  # recognizers switched off for good (still counted in the cost)

        self.mode = settings.mode if settings.mode in MODES else "en-vi"
        self.terms = load_glossary(settings.glossary_path)
        self._load_keyterms()

        # One recognizer per speaker language ("en", "vi"); the same object when Deepgram does both.
        self._asrs: dict = {}
        if demo:
            self.translator: Translator = DemoTranslator(self.terms, settings.context_segments, self.mode)
            demo_asr = DemoStreamer(self._on_asr_message, self._on_asr_state)
            self._asrs = {"en": demo_asr, "vi": demo_asr}
        else:
            self.translator = make_translator(settings, self.terms)
            self.translator.mode = self.mode
            chunked_vi = self._chunked_vi()
            model, language, keyterms = self._asr_params("en-vi" if chunked_vi else self.mode)
            deepgram = DeepgramStreamer(
                settings.deepgram_api_key,
                model=model,
                language=language,
                sample_rate=source.sample_rate,
                channels=source.channels,
                keyterms=keyterms,
                endpointing_ms=settings.endpointing_ms,
                utterance_end_ms=settings.utterance_end_ms,
                on_message=self._message_from("en"),
                on_state=self._state_from("en"),
            )
            self._asrs = {"en": deepgram, "vi": deepgram}
            if chunked_vi:
                self._asrs["vi"] = ChunkedTranscriber(
                    settings.openai_api_key,
                    model=settings.vi_asr_model,
                    language="vi",
                    sample_rate=source.sample_rate,
                    channels=source.channels,
                    keyterms=self._keyterms_by_lang["vi"],
                    topic=settings.vi_asr_topic,
                    max_piece_s=settings.vi_piece_max_ms / 1000,
                    on_message=self._message_from("vi"),
                    on_state=self._state_from("vi"),
                    on_fatal=self._fallback_vi_to_deepgram,
                )
        self.asr = self._asrs[SOURCE_LANG[self.mode]]

        self.segmenter = Segmenter(max_words=settings.max_segment_words,
                                   hold_incomplete_s=settings.hold_incomplete_ms / 1000,
                                   max_age_s=settings.max_segment_age_ms / 1000,
                                   lang=SOURCE_LANG[self.mode])
        self.writer = TranscriptWriter(settings.transcripts_dir)
        self._queue: asyncio.Queue[tuple[str, float, str]] = asyncio.Queue()  # (text, time queued, mode)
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
        self._delays: deque[int] = deque(maxlen=20)  # speech → translation complete, per phrase (ms)
        self._first_tokens: deque[int] = deque(maxlen=20)
        self._last_force_final = 0.0
        self.forced_finals = 0
        # Translation spending per provider before the last live switch (see apply_ai_config).
        self._translation_by_provider: dict[str, float] = {}
        self._translation_baseline = 0.0

    # ---------- lifecycle ----------

    async def start(self) -> None:
        log.info("Glossary: %d terms | key terms for speech recognition: %d", len(self.terms), len(self.keyterms))
        log.info("Transcript: %s", self.writer.txt_path)
        for asr in self._all_asrs():
            if asr is not self.asr:
                await asr.pause()  # the other language's recognizer waits until the mode changes
        self._tasks = [
            *(asyncio.create_task(a.run(), name=f"asr-{i}") for i, a in enumerate(self._all_asrs())),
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
        for asr in self._all_asrs() + self._retired_asrs:
            await asr.stop()
        tasks = [*self._tasks, *self._running]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.writer.close()

    async def pause(self) -> None:
        if self.paused:
            return
        self.paused = True
        self._enqueue(self.segmenter.reset(), spoken_at=self._pending_spoken_at())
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

    async def reset_display(self) -> None:
        """Clear every open display (e.g. between sessions). The transcript files keep everything."""
        await self.hub.reset()
        log.info("Display cleared by the operator")

    # ---------- switching AI provider, model or API keys while running ----------

    def ai_config(self) -> dict:
        s = self.settings

        def masked(key: str) -> str:
            return f"…{key[-4:]}" if len(key) > 8 else ("set" if key else "")

        return {
            "demo": self.demo,
            "translator": TRANSLATOR_PROVIDER.get(s.translator, s.translator),
            "model": self.translator.model,
            "models": MODEL_SUGGESTIONS,
            "keys": {"deepgram": masked(s.deepgram_api_key), "openai": masked(s.openai_api_key),
                     "anthropic": masked(os.getenv("ANTHROPIC_API_KEY", "")), "gemini": masked(s.gemini_api_key)},
        }

    async def apply_ai_config(self, translator: str | None = None, model: str | None = None,
                              keys: dict[str, str] | None = None) -> dict:
        """Switch translation provider/model and/or API keys without restarting.

        A new translator is tried on one short sentence first; if that fails nothing changes. The context of
        the previous sentences and the session's cost carry over. A new Deepgram key reconnects speech
        recognition (about a second, buffered); a new OpenAI key is used from the next Vietnamese piece.
        """
        if self.demo:
            raise ValueError("Demo mode has no API to switch")
        keys = {k: v.strip() for k, v in (keys or {}).items() if v and v.strip()}
        s = self.settings
        provider = {"anthropic": "claude", "chatgpt": "openai"}.get(translator or "", translator or "") \
            or s.translator
        if provider not in ("claude", "openai", "gemini"):
            raise ValueError("Translator must be openai, claude or gemini")
        if "deepgram" in keys:
            await check_deepgram_key(keys["deepgram"])

        # Settings as they would be after the change, tried on a copy first.
        new = dataclasses.replace(s, translator=provider)
        old_env_key = os.environ.get("ANTHROPIC_API_KEY")
        if "openai" in keys:
            new.openai_api_key = keys["openai"]
        if "gemini" in keys:
            new.gemini_api_key = keys["gemini"]
        if model:
            setattr(new, {"openai": "openai_model", "gemini": "gemini_model"}.get(provider, "claude_model"),
                     model.strip())
        rebuild = bool(translator or model or {"openai", "gemini", "anthropic"} & keys.keys())
        tested: dict = {}
        if rebuild:
            if "anthropic" in keys:
                os.environ["ANTHROPIC_API_KEY"] = keys["anthropic"]
            try:
                candidate = make_translator(new, self.terms)
                result = await candidate.translate("Good morning, everyone.", _ignore, draft=True, mode="en-vi")
            except Exception as e:  # SDK missing, bad settings
                result = None
                error = str(e)
            else:
                error = result.error or ("translation declined" if result.refused else "")
            if result is None or error:
                if "anthropic" in keys:  # put the old key back
                    if old_env_key is None:
                        os.environ.pop("ANTHROPIC_API_KEY", None)
                    else:
                        os.environ["ANTHROPIC_API_KEY"] = old_env_key
                raise ValueError(f"The new setting did not work, nothing was changed: {error}")
            tested = {"sample": result.vietnamese, "latency_ms": result.latency_ms}
            # Keep the running totals and the context of previous sentences.
            old = self.translator
            self._translation_by_provider[TRANSLATOR_PROVIDER.get(s.translator, s.translator)] = \
                self._translation_by_provider.get(TRANSLATOR_PROVIDER.get(s.translator, s.translator), 0.0) \
                + old.usage.cost_usd - self._translation_baseline
            self._translation_baseline = old.usage.cost_usd
            candidate.usage = old.usage
            candidate._histories = old._histories
            candidate.mode = self.mode
            self.translator = candidate

        # Commit the settings (shared with the credit tracker).
        s.translator = new.translator
        s.openai_model, s.claude_model, s.gemini_model = new.openai_model, new.claude_model, new.gemini_model
        s.openai_api_key, s.gemini_api_key = new.openai_api_key, new.gemini_api_key
        if "openai" in keys:
            for asr in self._all_asrs() + self._retired_asrs:
                if getattr(asr, "provider", "") == "openai":
                    asr.api_key = keys["openai"]
        if "deepgram" in keys:
            s.deepgram_api_key = keys["deepgram"]
            for asr in self._all_asrs():
                if isinstance(asr, DeepgramStreamer):
                    await asr.set_api_key(keys["deepgram"])
        log.info("AI settings changed: translator %s, model %s, new keys: %s", s.translator, self.translator.model,
                 ", ".join(sorted(keys)) or "none")
        await self._push_status()
        return {**self.ai_config(), "test": tested}

    def _chunked_vi(self) -> bool:
        """Use gpt-transcribe for Vietnamese speakers (VI_ASR=openai, the default) if there is a key."""
        if self.settings.vi_asr != "openai" or self._vi_fallback:
            return False
        if not self.settings.openai_api_key:
            log.warning("VI_ASR=openai but OPENAI_API_KEY is empty: Vietnamese speech will use Deepgram "
                        "(much less accurate on medical terms)")
            return False
        return True

    def _all_asrs(self) -> list:
        out: list = []
        for asr in self._asrs.values():
            if all(asr is not a for a in out):
                out.append(asr)
        return out

    async def _fallback_vi_to_deepgram(self, reason: str) -> None:
        """The OpenAI key ran out of credit (or was rejected): Vietnamese speech goes to Deepgram from now on.

        Deepgram is less accurate on Vietnamese medical terms, but the meeting keeps going. The switch is
        immediate; at most the piece being transcribed is lost (a few seconds).
        """
        old, deepgram = self._asrs.get("vi"), self._asrs.get("en")
        if self._vi_fallback or old is None or old is deepgram or deepgram is None:
            return
        self._vi_fallback = reason
        self._retired_asrs.append(old)
        self._asrs["vi"] = deepgram
        self._keyterms_by_lang["vi"] = []  # Deepgram Vietnamese drops speech with key terms (see _load_keyterms)
        log.error("OpenAI speech recognition stopped (%s). Vietnamese speech now uses Deepgram %s.",
                  reason, self.settings.deepgram_model_vi)
        await old.pause()
        if self.mode == "vi-en":
            self.keyterms = []
            self.asr = deepgram
            model, language, keyterms = self._asr_params("vi-en")
            await deepgram.set_language(model, language, keyterms)
            if not self.paused:
                await deepgram.resume()
        await self._push_status()

    def _message_from(self, lang: str):
        async def handler(data: dict) -> None:
            if self._asrs.get(lang) is self.asr:  # ignore late results from the recognizer just switched off
                await self._on_asr_message(data)
        return handler

    def _state_from(self, lang: str):
        async def handler(state: str, detail: str) -> None:
            if self._asrs.get(lang) is self.asr:
                await self._on_asr_state(state, detail)
        return handler

    def _load_keyterms(self) -> None:
        # Key terms for Deepgram Vietnamese are off: tested 2026-11-22, Nova-3 "vi" with key terms
        # dropped most of the speech. gpt-transcribe gets the Vietnamese glossary terms as a prompt.
        vi = load_keyterms(self.settings.keyterms_path, self.terms, "vi") if self._chunked_vi() else []
        self._keyterms_by_lang = {"en": load_keyterms(self.settings.keyterms_path, self.terms, "en"), "vi": vi}
        self.keyterms = self._keyterms_by_lang[SOURCE_LANG[self.mode]]

    def _asr_params(self, mode: str) -> tuple[str, str, list[str]]:
        """(Deepgram model, language, key terms) for the speaker's language in this mode."""
        s = self.settings
        if mode == "vi-en":
            return s.deepgram_model_vi, "vi", self._keyterms_by_lang["vi"]
        return s.deepgram_model, s.deepgram_language, self._keyterms_by_lang["en"]

    async def set_mode(self, mode: str) -> None:
        """Switch the translation direction live: "en-vi" (foreign speaker) or "vi-en" (Vietnamese speaker).

        Text already heard is translated in the old direction; speech recognition reconnects in the
        new language (about 1 s); display pages start a new paragraph.
        """
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}")
        if mode == self.mode:
            return
        old = self.mode
        self._enqueue(self.segmenter.reset(), old, spoken_at=self._pending_spoken_at())
        self._draft_gen += 1  # a draft still running belongs to the old direction
        self._last_draft_en = ""
        await self.hub.interim("")
        await self.hub.draft("")
        self.mode = mode
        self.translator.mode = mode
        self.segmenter.set_language(SOURCE_LANG[mode])
        self.keyterms = self._keyterms_by_lang[SOURCE_LANG[mode]]
        new_asr = self._asrs[SOURCE_LANG[mode]]
        if new_asr is self.asr:  # Deepgram for both languages: reconnect in the new one
            model, language, keyterms = self._asr_params(mode)
            await self.asr.set_language(model, language, keyterms)
        else:
            old_asr, self.asr = self.asr, new_asr
            await old_asr.pause()
            if not self.paused:
                await self.asr.resume()
        log.info("Mode: %s → %s (speech recognition: %s, language %s)", old, mode,
                 getattr(self.asr, "model", "demo"), SOURCE_LANG[mode])
        await self._push_status()

    async def reload_terms(self) -> dict:
        self.terms = load_glossary(self.settings.glossary_path)
        self._load_keyterms()
        self.translator.set_glossary(self.terms)
        en_asr, vi_asr = self._asrs["en"], self._asrs["vi"]
        if vi_asr is en_asr:
            await en_asr.set_keyterms(self._asr_params(self.mode)[2])
        else:
            await en_asr.set_keyterms(self._keyterms_by_lang["en"])
            await vi_asr.set_keyterms(self._keyterms_by_lang["vi"])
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
            # When the oldest word now being sent was spoken: exact for gpt-transcribe pieces; for
            # Deepgram, when it first appeared as interim text (slightly after it was spoken).
            spoken_at = data.get("spoken_at") or self._pending_spoken_at()
            segments = self.segmenter.on_result(
                transcript, bool(data.get("is_final")), bool(data.get("speech_final"))
            )
            if data.get("chunk_final"):
                # A piece cut at a pause (gpt-transcribe): translate all of it now, don't wait for more.
                segments += self.segmenter.reset()
            self._enqueue(segments, spoken_at=spoken_at)
            await self.hub.interim(self.segmenter.preview())
            if not data.get("is_final"):
                self._maybe_force_final(transcript)
        elif kind == "UtteranceEnd":
            spoken_at = self._pending_spoken_at()
            self._enqueue(self.segmenter.on_utterance_end(), spoken_at=spoken_at)
            await self.hub.interim(self.segmenter.preview())

    def _maybe_force_final(self, interim: str) -> None:
        """Ask Deepgram to finalize now if the speaker keeps talking past a sentence end."""
        now = time.monotonic()
        if now - self._last_force_final < FORCE_FINAL_MIN_GAP_S:
            return
        words = len(interim.split())
        finished_sentence_inside = words >= FORCE_FINAL_MIN_WORDS and INNER_SENTENCE_END.search(interim)
        max_age = self.settings.max_segment_age_ms / 1000
        waited_long = (max_age > 0 and words >= FORCE_FINAL_MIN_WORDS
                       and self.segmenter.pending_age(now) >= max_age * FORCE_FINAL_AGE_FRACTION)
        if finished_sentence_inside or waited_long or words >= FORCE_FINAL_MAX_WORDS:
            self._last_force_final = now
            self.forced_finals += 1
            asyncio.get_running_loop().create_task(self.asr.finalize())

    def _pending_spoken_at(self) -> float:
        return time.monotonic() - self.segmenter.pending_age()

    def _enqueue(self, segments: list[str], mode: str | None = None, spoken_at: float | None = None) -> None:
        now = time.monotonic()
        for s in segments:
            self._queue.put_nowait((s, now, mode or self.mode, spoken_at or now))

    # ---------- end of a WAV file (measure mode) ----------

    def source_ended(self) -> None:
        asyncio.get_running_loop().create_task(self._finish_after_source())

    async def _finish_after_source(self) -> None:
        log.info("Audio finished; collecting the last results…")
        await self.asr.finalize()
        await asyncio.sleep(3.0)  # let the last speech-recognition results arrive
        self._enqueue(self.segmenter.reset(), spoken_at=self._pending_spoken_at())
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
            "audio_seconds": round(sum(a.audio_seconds for a in self._all_asrs()), 1),
            "settings": {
                "translator": "demo" if self.demo else s.translator,
                "translation_model": self.translator.model,
                "translation_effort": self.translator.effort,
                "mode": self.mode,
                "deepgram_model": getattr(self.asr, "model", "demo"),
                "endpointing_ms": s.endpointing_ms,
                "utterance_end_ms": s.utterance_end_ms,
                "max_segment_words": s.max_segment_words,
                "max_segment_age_ms": s.max_segment_age_ms,
                "hold_incomplete_ms": s.hold_incomplete_ms,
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
            segment, queued_at, mode, spoken_at = await self._queue.get()
            all_busy = slots.locked()
            await slots.acquire()
            # Only if every slot was busy (we fell behind): merge waiting phrases to catch up
            # (never across a change of direction).
            while (all_busy and not self._queue.empty() and len(segment.split()) < MAX_MERGED_WORDS
                   and self._queue._queue[0][2] == mode):  # type: ignore[attr-defined]
                more, _, _, _ = self._queue.get_nowait()
                segment = f"{segment} {more}"
            self._inflight += 1
            self.seg_id += 1
            sid = self.seg_id
            # The final translation takes over from the draft of this phrase.
            self._draft_gen += 1
            self._last_draft_en = ""
            draft_vi = self.hub.current_draft
            await self.hub.draft("")
            if mode != self.mode:
                draft_vi = ""  # the draft on screen belongs to the new direction
            await self.hub.segment_start(sid, segment, placeholder=draft_vi, mode=mode)
            task = asyncio.create_task(self._translate_one(sid, segment, queued_at, draft_vi, mode, spoken_at),
                                       name=f"translate-{sid}")
            running.add(task)

            def done(t: asyncio.Task) -> None:
                running.discard(t)
                self._inflight -= 1
                slots.release()
                if not t.cancelled() and t.exception():
                    log.error("Translation step failed", exc_info=t.exception())

            task.add_done_callback(done)

    async def _translate_one(self, sid: int, segment: str, queued_at: float, draft_vi: str = "",
                             mode: str = "en-vi", spoken_at: float | None = None) -> None:
        wait_ms = int((time.monotonic() - queued_at) * 1000)

        async def on_delta(text: str) -> None:
            await self.hub.segment_delta(sid, text)

        result = await self.translator.translate(segment, on_delta, mode=mode)
        if result.error and not result.vietnamese and _is_temporary(result.error):
            # Busy/overloaded service: one more try a little later. The line keeps its place on screen.
            log.info("Segment %d: %s; retrying in %.1fs", sid, result.error, LATE_RETRY_S)
            await asyncio.sleep(LATE_RETRY_S)
            result = await self.translator.translate(segment, on_delta, mode=mode)

        error = result.error
        if error and draft_vi and not result.vietnamese:
            # Final translation failed (e.g. quota): keep the live draft rather than a gap.
            log.warning("Segment %d: final translation failed (%s); showing the draft instead", sid, error)
            result.vietnamese, error = draft_vi, None
        if result.refused:
            error = "Không dịch được đoạn này (bị từ chối) / translation declined"
        flags: list[str] = []
        if result.vietnamese:
            flags = [term_label(t, mode) for t in missing_terms(segment, result.vietnamese, self.terms, mode)]
            self._latencies.append(result.latency_ms)
            if spoken_at:
                self._delays.append(int((time.monotonic() - spoken_at) * 1000))
            if result.first_token_ms is not None:
                self._first_tokens.append(result.first_token_ms)
        if flags:
            self.flagged += 1
            log.warning("Glossary check: missing translation for %s in segment %d", flags, sid)
        if error:
            self.errors += 1
            self.last_error = error
        if result.error and _is_rate_limit(result.error):
            self._slow_down_drafts(result.error)  # finals come first: drafts give up their share

        await self.hub.segment_done(sid, result.vietnamese, flags, error)
        self.writer.write(
            sid, segment, result.vietnamese, flags, result.model, result.latency_ms, error,
            mode=mode,
            delay_ms=int((time.monotonic() - spoken_at) * 1000) if spoken_at else None,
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
            self._draft_task = asyncio.create_task(self._run_draft(text, self._draft_gen, self.mode),
                                                   name="draft-request")

    async def _run_draft(self, text: str, gen: int, mode: str = "en-vi") -> None:
        async def ignore(_: str) -> None:
            pass

        try:
            result = await self.translator.translate(text, ignore, draft=True, mode=mode)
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
        if gen == self._draft_gen and mode == self.mode and result.vietnamese and self.segmenter.preview():
            await self.hub.draft(result.vietnamese)

    # ---------- status ----------

    async def _status_loop(self) -> None:
        tick = 0
        while True:
            await asyncio.sleep(TICK_S)
            tick += 1
            if not self.paused:
                spoken_at = self._pending_spoken_at()
                stale = self.segmenter.flush_if_stale()
                if stale:
                    self._enqueue(stale, spoken_at=spoken_at)
                    await self.hub.interim(self.segmenter.preview())
                if (self.hub.has_draft and not self.segmenter.preview()
                        and self._queue.empty() and not self._busy):
                    await self.hub.draft("")  # the phrase was dropped as noise
            if time.monotonic() - self._last_audio_at > 1.0:
                self.level_db = -90.0
            if tick % 2 == 0:  # status twice a second is enough
                await self._push_status()

    def _billed_asrs(self) -> list:
        return self._all_asrs() + [a for a in self._retired_asrs if all(a is not b for b in self._all_asrs())]

    def api_usage(self) -> dict[str, dict]:
        """Per API key (provider): what it is used for and its estimated spend this session, in USD."""
        out: dict[str, dict] = {}
        if self.demo:
            return out

        def add(provider: str, role: str, usd: float) -> None:
            entry = out.setdefault(provider, {"roles": [], "spent_usd": 0.0})
            if role not in entry["roles"]:
                entry["roles"].append(role)
            entry["spent_usd"] += usd

        for asr in self._billed_asrs():
            langs = [lang.upper() for lang, a in self._asrs.items() if a is asr]
            role = f"Speech recognition ({'/'.join(langs)})" if langs else "Speech recognition (stopped)"
            add(getattr(asr, "provider", "deepgram"), role,
                asr.audio_seconds / 60 * getattr(asr, "usd_per_min", DEEPGRAM_USD_PER_MIN))
        for provider, usd in getattr(self, "_translation_by_provider", {}).items():
            add(provider, "Translation (earlier)", usd)
        add(TRANSLATOR_PROVIDER.get(self.settings.translator, self.settings.translator), "Translation",
            self.translator.usage.cost_usd - getattr(self, "_translation_baseline", 0.0))
        return out

    def status(self) -> dict:
        usage = self.translator.usage
        dg_usd = 0.0 if self.demo else sum(a.audio_seconds / 60 * getattr(a, "usd_per_min", DEEPGRAM_USD_PER_MIN)
                                           for a in self._billed_asrs())
        total_usd = dg_usd + usage.cost_usd

        def avg(values: deque[int]) -> int | None:
            return int(sum(values) / len(values)) if values else None

        return {
            "demo": self.demo,
            "mode": self.mode,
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
            "avg_delay_ms": avg(self._delays),
            "max_delay_ms": max(self._delays) if self._delays else None,
            "avg_first_token_ms": avg(self._first_tokens),
            "flagged": self.flagged,
            "errors": self.errors,
            "last_error": self.last_error,
            "glossary_terms": len(self.terms),
            "keyterms": len(self.keyterms),
            "audio_minutes": round(sum(a.audio_seconds for a in self._billed_asrs()) / 60, 1),
            "vi_fallback": self._vi_fallback,
            "dropped_audio_chunks": sum(a.dropped_chunks for a in self._all_asrs()),
            "asr_model": getattr(self.asr, "model", "demo"),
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
            "browser_mic": self._browser_mic(),
        }

    def _browser_mic(self) -> dict | None:
        """Microphone sent from the control page's browser (web deployment); None for a local device/WAV."""
        src = self.source
        if src is None or not hasattr(src, "attach"):
            return None
        return {"connected": src.connected, "label": src.device_label,
                "receiving": src.connected and time.monotonic() - src.last_chunk_at < 2}

    async def _push_status(self) -> None:
        await self.hub.status(self.status())
