"""Speech recognition in short pieces cut at the speaker's pauses, each transcribed by an LLM-based
speech model (OpenAI gpt-transcribe). Used for Vietnamese speakers (VI → EN mode).

Why: on a real Vietnamese neurosurgery lecture (2026-11-22), Deepgram Nova-3/Nova-2 Vietnamese got
most medical terms wrong ("nhồi máu não ác tính" → "nhiều màu nã ác tính"), so the translation was
nonsense. gpt-transcribe, given the topic, the glossary and the previous text, got them right, in
about 0.8 s per piece.

How:
  - audio is converted to 16 kHz mono and split into 30 ms frames; a frame is speech if it is
    clearly louder than the recent background (adaptive noise floor);
  - a piece is cut at a pause (PAUSE_S of quiet after at least MIN_PIECE_S), or at the quietest
    moment once it reaches MAX_PIECE_S, so words are not cut in half;
  - pieces without real speech are never sent (LLM speech models invent text on silence);
  - pieces are transcribed one at a time, in order, each with the previous text as context.

Same interface as DeepgramStreamer: each piece arrives as a final "Results" message with
"chunk_final": true, so the pipeline translates it right away.
"""

from __future__ import annotations

import array
import asyncio
import io
import logging
import math
import time
import wave
from collections import deque
from typing import Awaitable, Callable

log = logging.getLogger(__name__)

OnMessage = Callable[[dict], Awaitable[None]]
OnState = Callable[[str, str], Awaitable[None]]

OPENAI_TRANSCRIBE_URL = "https://api.openai.com/v1/audio/transcriptions"
RATE = 16000
FRAME_S = 0.03
FRAME_SAMPLES = int(RATE * FRAME_S)
MIN_PIECE_S = 1.5  # don't cut at a pause before the piece is this long (more context, better words)
PAUSE_S = 0.35  # quiet this long ends a piece
END_PAUSE_S = 0.8  # ...or this long, whatever the length (end of an utterance)
PREROLL_S = 0.3  # quiet audio kept before speech starts
MIN_SPEECH_S = 0.3  # pieces with less speech than this are not sent
FLOOR_WINDOW_S = 15.0  # background loudness is estimated over this window
SPEECH_ABOVE_FLOOR_DB = 9.0
SPEECH_MIN_DB = -58.0
WARMUP_SPEECH_DB = -45.0  # first 0.3 s, before the background is known
SPEECH_MAX_THRESHOLD_DB = -40.0
MAX_MERGED_S = 15.0  # if transcription falls behind, waiting pieces are sent together up to this long
PROMPT_TERMS_CHARS = 1500  # topic + glossary terms (gpt-transcribe accepted 1.4k chars, 2026-11-22)
PROMPT_CONTEXT_CHARS = 300  # end of the previous text
TRANSCRIBE_TIMEOUT_S = 20.0  # hard limit per piece, retries included
USD_PER_MIN = 0.0045  # gpt-transcribe list price (Nov 2026); check https://openai.com/api/pricing

# OpenAI error codes meaning this key will not work again today (unlike a short rate limit).
OUT_OF_CREDIT_CODES = {"insufficient_quota", "billing_hard_limit_reached", "billing_not_active",
                       "account_deactivated", "access_terminated"}


def _error_code(r) -> str:
    try:
        err = r.json().get("error") or {}
        return str(err.get("code") or err.get("type") or "")
    except Exception:
        return ""


def key_problem(status: int, code: str) -> str:
    """Why the OpenAI key can no longer be used ("" if the error is temporary)."""
    if code in OUT_OF_CREDIT_CODES or status == 402:
        return "out of credit"
    if status == 401:
        return "API key invalid or revoked"
    if status == 403:
        return "API key not allowed to use this model"
    return ""

# Phrases speech models are known to invent on silence or music (video outros, etc.).
HALLUCINATIONS = (
    "subscribe", "đăng ký kênh", "đăng kí kênh", "theo dõi kênh", "cảm ơn các bạn đã theo dõi",
    "cảm ơn các bạn đã xem", "hẹn gặp lại các bạn", "like và share", "ghiền mì gõ", "bấm chuông",
)


def to_mono_16k(chunk: bytes, rate: int, channels: int) -> array.array:
    """16-bit PCM (any rate, any channels) → 16 kHz mono, by averaging channels and linear interpolation."""
    src = array.array("h")
    src.frombytes(chunk[: len(chunk) - len(chunk) % (2 * channels)])
    if channels > 1:
        src = array.array("h", (sum(src[i:i + channels]) // channels for i in range(0, len(src), channels)))
    if rate == RATE or not src:
        return src
    n = int(len(src) * RATE / rate)
    step = rate / RATE
    last = len(src) - 1
    out = array.array("h", bytes(2 * n))
    for i in range(n):
        x = i * step
        j = int(x)
        if j >= last:
            out[i] = src[last]
        else:
            f = x - j
            out[i] = int(src[j] * (1 - f) + src[j + 1] * f)
    return out


def frame_db(samples: array.array) -> float:
    if not samples:
        return -90.0
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    return 20 * math.log10(rms / 32768) if rms > 0 else -90.0


def wav_bytes(samples: array.array) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def clean_text(text: str) -> str:
    """Drop the "…" the model adds where a piece was cut mid-sentence (it would be translated too)."""
    text = text.strip()
    while text.endswith(("...", "…")):
        text = text[:-3].rstrip() if text.endswith("...") else text[:-1].rstrip()
    while text.startswith(("...", "…")):
        text = text[3:].lstrip() if text.startswith("...") else text[1:].lstrip()
    return text


def is_hallucination(text: str) -> bool:
    t = text.lower()
    return any(h in t for h in HALLUCINATIONS)


class Splitter:
    """Cuts a stream of 30 ms frames into speech pieces at pauses (no network; easy to test)."""

    def __init__(self, max_piece_s: float = 6.0) -> None:
        self.max_frames = int(max_piece_s / FRAME_S)
        self._frames: list[tuple[array.array, float, bool]] = []  # (samples, dB, is_speech)
        self._history: deque[float] = deque(maxlen=int(FLOOR_WINDOW_S / FRAME_S))
        self._pending = array.array("h")
        self.frames_seen = 0  # total frames, for audio timestamps
        self._start_frame = 0  # stream frame index of self._frames[0]

    def reset(self) -> None:
        self._start_frame = self.frames_seen
        self._frames = []
        self._pending = array.array("h")

    def feed(self, samples: array.array) -> list[tuple[array.array, float, float]]:
        """Add audio; return finished pieces as (samples, start_s, end_s)."""
        self._pending.extend(samples)
        out = []
        while len(self._pending) >= FRAME_SAMPLES:
            frame = self._pending[:FRAME_SAMPLES]
            del self._pending[:FRAME_SAMPLES]
            piece = self._add_frame(frame)
            if piece:
                out.append(piece)
        return out

    def flush(self) -> list[tuple[array.array, float, float]]:
        piece = self._cut(len(self._frames)) if self._has_speech(self._frames) else None
        self.reset()
        return [piece] if piece else []

    def _threshold(self) -> float:
        """Loudness above which a frame counts as speech."""
        if len(self._history) < 10:
            return WARMUP_SPEECH_DB  # background not measured yet: only clearly loud audio is speech
        ordered = sorted(self._history)
        floor = ordered[int(len(ordered) * 0.10)]
        # Capped: during long unbroken speech the "background" estimate climbs to the speech level,
        # which would turn speech into "silence" and lose it. Speech is louder than SPEECH_MAX_THRESHOLD_DB.
        return min(max(floor + SPEECH_ABOVE_FLOOR_DB, SPEECH_MIN_DB), SPEECH_MAX_THRESHOLD_DB)

    def _add_frame(self, frame: array.array):
        db = frame_db(frame)
        speech = db > self._threshold()
        self._history.append(db)
        self.frames_seen += 1
        self._frames.append((frame, db, speech))
        frames = self._frames

        if not self._has_speech(frames):
            keep = int(PREROLL_S / FRAME_S)
            if len(frames) > keep:  # only background so far: keep a short pre-roll
                drop = len(frames) - keep
                del frames[:drop]
                self._start_frame += drop
            return None

        quiet = 0
        for _, _, s in reversed(frames):
            if s:
                break
            quiet += 1
        length_s = len(frames) * FRAME_S
        if quiet * FRAME_S >= END_PAUSE_S or (length_s >= MIN_PIECE_S and quiet * FRAME_S >= PAUSE_S):
            return self._cut(len(frames))
        if len(frames) >= self.max_frames:
            return self._cut(self._quietest_cut())
        return None

    def _quietest_cut(self) -> int:
        """Index to cut at: the quietest 90 ms in the second half of the piece."""
        frames = self._frames
        lo = len(frames) // 2
        best, best_db = len(frames), 1e9
        for i in range(lo, len(frames) - 2):
            db = (frames[i][1] + frames[i + 1][1] + frames[i + 2][1]) / 3
            if db < best_db:
                best, best_db = i + 2, db
        return best

    @staticmethod
    def _has_speech(frames) -> bool:
        return sum(1 for f in frames if f[2]) * FRAME_S >= MIN_SPEECH_S

    def _cut(self, n: int):
        piece, rest = self._frames[:n], self._frames[n:]
        start = self._start_frame * FRAME_S
        self._start_frame += n
        self._frames = rest
        if not self._has_speech(piece):
            return None
        samples = array.array("h")
        for f, _, _ in piece:
            samples.extend(f)
        return samples, start, start + n * FRAME_S


class ChunkedTranscriber:
    """Same interface as DeepgramStreamer, backed by OpenAI's transcription endpoint."""

    usd_per_min = USD_PER_MIN
    provider = "openai"  # whose API key pays for it (control page: credit per key)

    def __init__(self, api_key: str, *, model: str, language: str, sample_rate: int, channels: int,
                 keyterms: list[str], topic: str, max_piece_s: float, on_message: OnMessage,
                 on_state: OnState, on_fatal: Callable[[str], Awaitable[None]] | None = None) -> None:
        import httpx2 as httpx

        self._httpx = httpx
        self.api_key = api_key
        self.model = model
        self.language = language
        self.sample_rate = sample_rate
        self.channels = channels
        self.keyterms = keyterms
        self.topic = topic
        self._on_message = on_message
        self._on_state = on_state
        self._on_fatal = on_fatal  # called once the key is out of credit or rejected
        self._fatal = ""
        self._splitter = Splitter(max_piece_s)
        self._queue: asyncio.Queue[tuple[array.array, float, float]] = asyncio.Queue()
        self._active = True
        self._stopped = asyncio.Event()
        self._context = ""  # recent transcript, sent as context with the next piece
        self.state = "starting"
        self.audio_seconds = 0.0  # audio sent for transcription (for the cost estimate)
        self.dropped_chunks = 0
        self.pieces = 0
        self.skipped = 0  # pieces dropped as invented text

    # ---------- public API (as DeepgramStreamer) ----------

    def send_audio(self, chunk: bytes) -> None:
        if not self._active or self._stopped.is_set():
            return
        pieces = self._splitter.feed(to_mono_16k(chunk, self.sample_rate, self.channels))
        if pieces:
            # Audio time "now" = everything heard so far; a piece cut at its quietest moment ended
            # earlier than now, so its first word was spoken (audio_now - start) seconds ago.
            now, audio_now = time.monotonic(), self._splitter.frames_seen * FRAME_S
            for samples, start, end in pieces:
                self._queue.put_nowait((samples, start, end, now - (audio_now - start)))

    async def pause(self) -> None:
        self._active = False
        self._splitter.reset()
        while not self._queue.empty():
            self._queue.get_nowait()
        await self._set_state("paused", "")

    async def resume(self) -> None:
        self._active = True
        self._splitter.reset()
        await self._set_state("connected", f"{self.model}")

    async def set_keyterms(self, keyterms: list[str]) -> None:
        self.keyterms = keyterms

    async def set_language(self, model: str, language: str, keyterms: list[str]) -> None:
        self.model, self.language, self.keyterms = model, language, keyterms
        self._context = ""

    async def finalize(self) -> None:
        """Send what has been heard so far (end of a file)."""
        now, audio_now = time.monotonic(), self._splitter.frames_seen * FRAME_S
        for samples, start, end in self._splitter.flush():
            self._queue.put_nowait((samples, start, end, now - (audio_now - start)))

    async def stop(self) -> None:
        self._stopped.set()

    async def run(self) -> None:
        if self._active:
            await self._set_state("connected", f"{self.model}")
        async with self._httpx.AsyncClient(timeout=self._httpx.Timeout(15.0, connect=5.0)) as client:
            worker = asyncio.create_task(self._worker(client), name="transcribe-worker")
            try:
                await self._stopped.wait()
            finally:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
        await self._set_state("stopped", "")

    # ---------- transcription ----------

    def prompt(self) -> str:
        """Topic + glossary terms (spelling hints) + the end of what was just said (context)."""
        head = self.topic
        if self.keyterms:
            terms = ""
            for t in self.keyterms:
                if len(head) + len(terms) + len(t) + 14 > PROMPT_TERMS_CHARS:
                    break
                terms = f"{terms}, {t}" if terms else t
            head = f"{head} Thuật ngữ: {terms}."
        tail = self._context[-PROMPT_CONTEXT_CHARS:]
        if tail and len(tail) == PROMPT_CONTEXT_CHARS and " " in tail:
            tail = tail.split(" ", 1)[1]  # don't start in the middle of a word
        return f"{head} {tail}".strip()

    async def _worker(self, client) -> None:
        while True:
            samples, start, end, spoken_at = await self._queue.get()
            # Fell behind: send the waiting pieces together (one request, more context).
            while not self._queue.empty() and end - start < MAX_MERGED_S:
                more, _, end, _ = self._queue.get_nowait()
                samples = samples + more
            if not self._active:
                continue
            try:
                text = await asyncio.wait_for(self._transcribe(client, samples), TRANSCRIBE_TIMEOUT_S)
            except asyncio.TimeoutError:
                log.warning("Transcription of a %.1f s piece timed out; skipped", len(samples) / RATE)
                continue
            if not text or not self._active:
                continue
            if is_hallucination(text):
                self.skipped += 1
                log.info("Ignored invented transcription: %r", text)
                continue
            self.pieces += 1
            self._context = f"{self._context} {text}"[-2000:]
            message = {
                "type": "Results", "is_final": True, "speech_final": True, "chunk_final": True,
                "start": start, "duration": end - start,
                "spoken_at": spoken_at,  # time.monotonic() when the first word of the piece was spoken
                "channel": {"alternatives": [{"transcript": text, "words": [{"start": start, "end": end}]}]},
            }
            try:
                await self._on_message(message)
            except Exception:
                log.exception("Error handling a transcribed piece")

    async def _transcribe(self, client, samples: array.array) -> str:
        httpx = self._httpx
        data = {"model": self.model, "language": self.language, "prompt": self.prompt()}
        audio = wav_bytes(samples)
        for attempt in range(2):
            try:
                r = await client.post(OPENAI_TRANSCRIBE_URL, headers={"Authorization": f"Bearer {self.api_key}"},
                                      files={"file": ("speech.wav", audio, "audio/wav")}, data=data)
            except (httpx.TransportError, httpx.TimeoutException) as e:
                log.warning("Transcription network error: %r", e)
                if attempt == 0:
                    continue
                await self._set_state("reconnecting", "network error")
                return ""
            if r.status_code == 200:
                self.audio_seconds += len(samples) / RATE
                if self.state != "connected":
                    await self._set_state("connected", f"{self.model}")
                return clean_text(r.json().get("text") or "")
            detail = r.text[:200]
            fatal = key_problem(r.status_code, _error_code(r))
            if fatal:
                log.error("OpenAI transcription cannot continue: %s (HTTP %d %s)", fatal, r.status_code, detail)
                if self._on_fatal is not None:
                    self._fatal = fatal
                    try:
                        await self._on_fatal(fatal)  # the pipeline switches Vietnamese to Deepgram
                    except Exception:
                        log.exception("fallback after an OpenAI key problem failed")
                    return ""
                await self._set_state("error", f"OpenAI: {fatal}: check OPENAI_API_KEY")
                return ""
            if (r.status_code == 429 or r.status_code >= 500) and attempt == 0:
                await asyncio.sleep(0.5)
                continue
            log.error("Transcription failed: HTTP %d %s", r.status_code, detail)
            return ""
        return ""

    async def _set_state(self, state: str, detail: str) -> None:
        if state == self.state and not detail:
            return
        self.state = state
        try:
            await self._on_state(state, detail)
        except Exception:
            log.exception("state callback failed")
