"""Streaming speech recognition with Deepgram (WebSocket), built to run for many hours.

- Reconnects automatically with backoff; audio is buffered (up to ~60 s) while reconnecting.
- Sends KeepAlive during silence so the server doesn't close the stream.
- Pause closes the stream (no audio billed); resume reconnects.
- Changing key terms reconnects with the new list.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Awaitable, Callable
from urllib.parse import urlencode

import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

log = logging.getLogger(__name__)

DEEPGRAM_URL = "wss://api.deepgram.com/v1/listen"
KEEPALIVE_EVERY_S = 4.0
BUFFER_CHUNKS = 600  # at 100 ms per chunk ≈ 60 s of audio

OnMessage = Callable[[dict], Awaitable[None]]
OnState = Callable[[str, str], Awaitable[None]]  # (state, detail)


def _rejection_reason(response) -> str:
    """Deepgram's explanation of a refused connection (dg-error header or JSON body), "" if none."""
    reason = response.headers.get("dg-error") or ""
    if not reason and response.body:
        try:
            reason = json.loads(response.body).get("err_msg") or ""
        except (ValueError, AttributeError):
            reason = response.body[:200].decode("utf-8", "replace")
    return reason


class DeepgramStreamer:
    provider = "deepgram"  # whose API key pays for it (control page: credit per key)

    def __init__(
        self,
        api_key: str,
        *,
        model: str,
        language: str,
        sample_rate: int,
        channels: int,
        keyterms: list[str],
        endpointing_ms: int,
        utterance_end_ms: int,
        on_message: OnMessage,
        on_state: OnState,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.language = language
        self.sample_rate = sample_rate
        self.channels = channels
        self.keyterms = keyterms
        self.endpointing_ms = endpointing_ms
        self.utterance_end_ms = utterance_end_ms
        self._on_message = on_message
        self._on_state = on_state

        self._queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=BUFFER_CHUNKS)
        self._active = asyncio.Event()
        self._active.set()
        self._stopped = False
        self._ws: websockets.ClientConnection | None = None
        self._last_audio_sent = 0.0
        self._intentional_close = False  # we closed it (pause / new key terms): reconnect without delay
        self.state = "starting"
        self.audio_seconds = 0.0  # audio actually sent (for the cost estimate)
        self.dropped_chunks = 0

    # ---------- public API ----------

    def send_audio(self, chunk: bytes) -> None:
        """Called for every audio chunk. Never blocks; drops the oldest audio if the buffer is full."""
        if not self._active.is_set() or self._stopped:
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self.dropped_chunks += 1
            except asyncio.QueueEmpty:
                pass
        self._queue.put_nowait(chunk)

    async def pause(self) -> None:
        self._active.clear()
        self._clear_queue()
        self._intentional_close = True
        await self._close_stream()

    async def resume(self) -> None:
        self._active.set()

    async def set_keyterms(self, keyterms: list[str]) -> None:
        self.keyterms = keyterms
        self._intentional_close = True
        await self._close_stream()  # run() reconnects with the new list

    async def set_api_key(self, api_key: str) -> None:
        """New Deepgram key while running: reconnect with it (about a second of audio is buffered meanwhile)."""
        self.api_key = api_key
        self._intentional_close = True
        await self._close_stream()

    async def set_language(self, model: str, language: str, keyterms: list[str]) -> None:
        """Switch the speaker's language (e.g. English → Vietnamese): reconnect right away."""
        self.model, self.language, self.keyterms = model, language, keyterms
        self._intentional_close = True
        await self._close_stream()  # run() reconnects with the new model and language

    async def finalize(self) -> None:
        """Ask Deepgram to return final results for all audio sent so far (used at end of a file)."""
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "Finalize"}))
            except Exception:
                pass

    async def stop(self) -> None:
        self._stopped = True
        self._active.set()
        await self._close_stream()

    def url(self) -> str:
        params: list[tuple[str, str]] = [
            ("model", self.model),
            ("language", self.language),
            ("encoding", "linear16"),
            ("sample_rate", str(self.sample_rate)),
            ("channels", str(self.channels)),
            ("interim_results", "true"),
            ("punctuate", "true"),
            ("smart_format", "true"),
            ("endpointing", str(self.endpointing_ms)),
            ("utterance_end_ms", str(self.utterance_end_ms)),
            ("vad_events", "true"),
        ]
        params += [("keyterm", t) for t in self.keyterms]
        return f"{DEEPGRAM_URL}?{urlencode(params)}"

    # ---------- main loop ----------

    async def run(self) -> None:
        backoff = 0.5
        while not self._stopped:
            if not self._active.is_set():
                await self._set_state("paused", "")
                await self._active.wait()
                continue

            connected_at = time.monotonic()
            await self._set_state("connecting", "")
            try:
                async with websockets.connect(
                    self.url(),
                    additional_headers={"Authorization": f"Token {self.api_key}"},
                    open_timeout=10,
                    ping_interval=20,
                    ping_timeout=20,
                    max_queue=None,
                ) as ws:
                    self._ws = ws
                    if not self._active.is_set() or self._stopped:
                        # Paused while we were still connecting: don't keep an idle stream open.
                        await ws.send(json.dumps({"type": "CloseStream"}))
                        continue
                    await self._set_state("connected", f"{len(self.keyterms)} key terms")
                    await self._session(ws)
            except InvalidStatus as e:
                status = e.response.status_code
                reason = _rejection_reason(e.response)
                if status == 400 and "keyterm" in reason.lower() and self.keyterms:
                    # Deepgram counts tokens differently from our estimate: drop the last terms, retry now.
                    keep = max(0, int(len(self.keyterms) * 0.85))
                    log.warning("Deepgram: %s. Retrying with %d of %d key terms.", reason, keep, len(self.keyterms))
                    self.keyterms = self.keyterms[:keep]
                    continue
                detail = f"Deepgram rejected the connection (HTTP {status})"
                if reason:
                    log.error("Deepgram says: %s", reason)
                if status in (401, 403):
                    detail += ": check DEEPGRAM_API_KEY"
                elif status == 400:
                    detail += ": check model / key terms / parameters"
                log.error(detail)
                await self._set_state("error", detail)
                backoff = max(backoff, 15.0)
            except (OSError, ConnectionClosed, asyncio.TimeoutError, websockets.InvalidURI,
                    websockets.InvalidHandshake) as e:
                if not self._stopped and self._active.is_set():
                    log.warning("Deepgram connection problem: %r", e)
                    await self._set_state("reconnecting", type(e).__name__)
            finally:
                self._ws = None

            if self._stopped:
                break
            if not self._active.is_set():
                continue  # paused: wait at the top of the loop
            if self._intentional_close or time.monotonic() - connected_at > 30:
                # We closed it ourselves (pause/resume, new key terms) or it was healthy: reconnect now.
                self._intentional_close = False
                backoff = 0.5
            else:
                await self._set_state("reconnecting", f"retry in {backoff:.1f}s")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 15.0)

        await self._set_state("stopped", "")

    async def _session(self, ws: websockets.ClientConnection) -> None:
        tasks = [
            asyncio.create_task(self._sender(ws), name="dg-sender"),
            asyncio.create_task(self._receiver(ws), name="dg-receiver"),
            asyncio.create_task(self._keepalive(ws), name="dg-keepalive"),
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                exc = t.exception()
                if exc and not isinstance(exc, ConnectionClosed):
                    raise exc
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _sender(self, ws: websockets.ClientConnection) -> None:
        bytes_per_second = self.sample_rate * self.channels * 2
        while True:
            chunk = await self._queue.get()
            await ws.send(chunk)
            self._last_audio_sent = time.monotonic()
            self.audio_seconds += len(chunk) / bytes_per_second

    async def _keepalive(self, ws: websockets.ClientConnection) -> None:
        while True:
            await asyncio.sleep(KEEPALIVE_EVERY_S)
            if time.monotonic() - self._last_audio_sent >= KEEPALIVE_EVERY_S - 0.5:
                await ws.send(json.dumps({"type": "KeepAlive"}))

    async def _receiver(self, ws: websockets.ClientConnection) -> None:
        async for raw in ws:
            if isinstance(raw, bytes):
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            try:
                await self._on_message(data)
            except Exception:  # never let a handler bug kill the stream
                log.exception("Error handling Deepgram message")

    # ---------- helpers ----------

    async def _close_stream(self) -> None:
        ws = self._ws
        if ws is None:
            return
        try:
            await ws.send(json.dumps({"type": "CloseStream"}))
            await asyncio.wait_for(ws.close(), timeout=3)
        except Exception:
            pass

    def _clear_queue(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def _set_state(self, state: str, detail: str) -> None:
        if state == self.state and not detail:
            return
        self.state = state
        try:
            await self._on_state(state, detail)
        except Exception:
            log.exception("state callback failed")
