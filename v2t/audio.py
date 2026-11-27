"""Audio sources: an input device (microphone, Stereo Mix, virtual cable) or a WAV file.

Both deliver 16-bit PCM chunks of ~100 ms to a callback on the asyncio event loop.
No resampling is needed: Deepgram is told the source's real sample rate.
"""

from __future__ import annotations

import array
import asyncio
import logging
import math
import time
import wave
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

OnChunk = Callable[[bytes], None]
CHUNK_MS = 100


def level_dbfs(chunk: bytes) -> float:
    """Rough loudness of a 16-bit PCM chunk in dBFS (0 = max, about -60 = silence)."""
    samples = array.array("h")
    samples.frombytes(chunk[: len(chunk) - len(chunk) % 2])
    if not samples:
        return -90.0
    step = max(1, len(samples) // 400)  # sample a subset; cheap and good enough for a meter
    picked = samples[::step]
    rms = math.sqrt(sum(s * s for s in picked) / len(picked))
    return 20 * math.log10(rms / 32768) if rms > 0 else -90.0


def list_input_devices() -> list[dict]:
    import sounddevice as sd

    devices = []
    hostapis = sd.query_hostapis()
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            devices.append({
                "index": idx,
                "name": dev["name"],
                "hostapi": hostapis[dev["hostapi"]]["name"],
                "channels": dev["max_input_channels"],
                "sample_rate": int(dev["default_samplerate"]),
            })
    return devices


class DeviceSource:
    """Live capture from an input device via PortAudio (sounddevice)."""

    def __init__(self, device: int | str | None = None) -> None:
        import sounddevice as sd

        self._sd = sd
        info = sd.query_devices(device, "input")
        self.device = device
        self.name = info["name"]
        self.sample_rate = int(info["default_samplerate"])
        self.channels = 1
        self._stream = None

    async def start(self, on_chunk: OnChunk) -> None:
        loop = asyncio.get_running_loop()

        def callback(indata, frames, time_info, status) -> None:  # runs on the audio thread
            if status:
                log.debug("audio status: %s", status)
            loop.call_soon_threadsafe(on_chunk, bytes(indata))

        self._stream = self._sd.RawInputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            blocksize=int(self.sample_rate * CHUNK_MS / 1000),
            device=self.device,
            callback=callback,
        )
        self._stream.start()
        log.info("Capturing from %r at %d Hz", self.name, self.sample_rate)

    async def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class WavFileSource:
    """Plays a 16-bit PCM WAV file in real time, as if it were live audio (for rehearsal)."""

    def __init__(self, path: Path, loop: bool = False, speed: float = 1.0,
                 on_end: Callable[[], None] | None = None) -> None:
        self.path = Path(path)
        self.loop = loop
        self.speed = speed
        self.on_end = on_end
        with wave.open(str(self.path), "rb") as w:
            if w.getsampwidth() != 2:
                raise ValueError(
                    f"{self.path.name}: only 16-bit PCM WAV is supported. Convert it first, e.g.\n"
                    f"  ffmpeg -i input.mp3 -ac 1 -ar 16000 -sample_fmt s16 output.wav"
                )
            self.sample_rate = w.getframerate()
            self.channels = w.getnchannels()
        self.name = self.path.name
        self._task: asyncio.Task | None = None

    async def start(self, on_chunk: OnChunk) -> None:
        self._task = asyncio.create_task(self._play(on_chunk), name="wav-player")

    async def _play(self, on_chunk: OnChunk) -> None:
        frames_per_chunk = int(self.sample_rate * CHUNK_MS / 1000)
        chunk_s = CHUNK_MS / 1000 / self.speed
        while True:
            with wave.open(str(self.path), "rb") as w:
                next_at = time.monotonic()
                while True:
                    data = w.readframes(frames_per_chunk)
                    if not data:
                        break
                    on_chunk(data)
                    next_at += chunk_s
                    await asyncio.sleep(max(0.0, next_at - time.monotonic()))
            log.info("Finished playing %s", self.name)
            if not self.loop:
                if self.on_end:
                    self.on_end()
                return

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)


class BrowserSource:
    """Live audio sent by the control page's browser (getUserMedia) over a WebSocket.

    Used when the app runs on a web server: the operator's laptop captures the microphone in the browser,
    the page converts it to 16 kHz mono 16-bit PCM and sends ~100 ms chunks to /ws/audio.
    Only one sender at a time; a newer one takes over.
    """

    SAMPLE_RATE = 16000
    MAX_CHUNK_BYTES = SAMPLE_RATE * 2  # 1 s; anything bigger is not from our page

    def __init__(self) -> None:
        self.sample_rate = self.SAMPLE_RATE
        self.channels = 1
        self.name = "Browser microphone"
        self._on_chunk: OnChunk | None = None
        self.sender_id = 0  # increases with every new sender; 0 = nobody has connected yet
        self.connected = False
        self.device_label = ""
        self.last_chunk_at = 0.0

    async def start(self, on_chunk: OnChunk) -> None:
        self._on_chunk = on_chunk

    def attach(self, label: str = "") -> int:
        """A browser starts sending. Returns its id; chunks from older senders are ignored."""
        self.sender_id += 1
        self.connected = True
        self.device_label = label[:120]
        log.info("Browser microphone connected: %s", self.device_label or "(no name)")
        return self.sender_id

    def detach(self, sender: int) -> None:
        if sender == self.sender_id:
            self.connected = False
            log.info("Browser microphone disconnected")

    def feed(self, sender: int, chunk: bytes) -> bool:
        if sender != self.sender_id or not chunk or len(chunk) > self.MAX_CHUNK_BYTES or len(chunk) % 2:
            return False
        self.last_chunk_at = time.monotonic()
        if self._on_chunk is not None:
            self._on_chunk(chunk)
        return True

    async def stop(self) -> None:
        self._on_chunk = None
        self.connected = False


def record_wav(path: Path, device: int | str | None = None, seconds: float | None = None) -> float:
    """Record from an input device to a 16-bit mono WAV until `seconds` pass or Ctrl+C. Returns duration."""
    import sounddevice as sd

    info = sd.query_devices(device, "input")
    rate = int(info["default_samplerate"])
    frames = 0
    started = time.monotonic()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        with sd.RawInputStream(samplerate=rate, channels=1, dtype="int16", device=device,
                               blocksize=int(rate * CHUNK_MS / 1000)) as stream:
            try:
                while seconds is None or time.monotonic() - started < seconds:
                    data, _ = stream.read(int(rate * CHUNK_MS / 1000))
                    w.writeframes(bytes(data))
                    frames += len(data) // 2
                    elapsed = frames / rate
                    if int(elapsed * 10) % 50 == 0:  # every 5 s
                        print(f"\r  recording {elapsed:5.0f} s   level {level_dbfs(bytes(data)):6.1f} dBFS", end="",
                              flush=True)
            except KeyboardInterrupt:
                pass
    print()
    return frames / rate
