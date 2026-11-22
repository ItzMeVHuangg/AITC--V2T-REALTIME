"""Offline demo speech recognizer: replays a scripted ~5-minute talk as Deepgram-style messages.

Lets you show the display and control pages without API keys or audio.
"""

from __future__ import annotations

import asyncio

from .demo_script import DEMO_SCRIPT

SAMPLE_TALK = [en for en, _ in DEMO_SCRIPT]
WORD_DELAY_S = 0.5  # ≈ 120 words per minute, a calm lecture pace (about 5 minutes in total)
PAUSE_BETWEEN_S = 0.8
RESTART_AFTER_S = 10.0


def demo_duration_s(word_delay: float = WORD_DELAY_S) -> float:
    words = sum(len(s.split()) for s in SAMPLE_TALK)
    return words * word_delay + len(SAMPLE_TALK) * PAUSE_BETWEEN_S


class DemoStreamer:
    """Same interface as DeepgramStreamer."""

    def __init__(self, on_message, on_state, word_delay: float = WORD_DELAY_S) -> None:
        self._on_message = on_message
        self._on_state = on_state
        self._word_delay = word_delay
        self._active = asyncio.Event()
        self._active.set()
        self._stopped = False
        self.state = "starting"
        self.keyterms: list[str] = []
        self.audio_seconds = 0.0
        self.dropped_chunks = 0

    def send_audio(self, chunk: bytes) -> None:
        pass

    async def pause(self) -> None:
        self._active.clear()
        await self._set_state("paused")

    async def resume(self) -> None:
        self._active.set()

    async def finalize(self) -> None:
        pass

    async def set_keyterms(self, keyterms: list[str]) -> None:
        self.keyterms = keyterms

    async def set_language(self, model: str, language: str, keyterms: list[str]) -> None:
        self.keyterms = keyterms  # the demo talk is always English

    async def stop(self) -> None:
        self._stopped = True
        self._active.set()

    async def run(self) -> None:
        await self._set_state("connected")
        while not self._stopped:
            for sentence in SAMPLE_TALK:
                words = sentence.split()
                for i in range(1, len(words) + 1):
                    await self._active.wait()
                    if self.state != "connected":
                        await self._set_state("connected")
                    if self._stopped:
                        return
                    await asyncio.sleep(self._word_delay)
                    self.audio_seconds += self._word_delay
                    await self._result(" ".join(words[:i]), is_final=False, speech_final=False)
                await self._result(sentence, is_final=True, speech_final=True)
                await asyncio.sleep(PAUSE_BETWEEN_S)
            await asyncio.sleep(RESTART_AFTER_S)

    async def _result(self, text: str, is_final: bool, speech_final: bool) -> None:
        await self._on_message({
            "type": "Results",
            "is_final": is_final,
            "speech_final": speech_final,
            "channel": {"alternatives": [{"transcript": text}]},
        })

    async def _set_state(self, state: str) -> None:
        self.state = state
        await self._on_state(state, "demo")
