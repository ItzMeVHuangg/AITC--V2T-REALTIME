"""Pushes live updates to every open display page, and saves the transcript to disk."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

from fastapi import WebSocket

log = logging.getLogger(__name__)

HISTORY_SEGMENTS = 40  # segments replayed to a page that connects late or reconnects


class Hub:
    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._segments: OrderedDict[int, dict] = OrderedDict()
        self._interim = ""
        self._draft = ""
        self._status: dict = {}

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)
        snapshot = {
            "type": "snapshot",
            "segments": list(self._segments.values()),
            "interim": self._interim,
            "draft": self._draft,
            "status": self._status,
        }
        await ws.send_text(json.dumps(snapshot, ensure_ascii=False))

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    # ---- state updates (also kept for late joiners) ----

    async def interim(self, text: str) -> None:
        if text == self._interim:
            return
        self._interim = text
        await self._broadcast({"type": "interim", "en": text})

    @property
    def current_draft(self) -> str:
        return self._draft

    @property
    def has_draft(self) -> bool:
        return bool(self._draft)

    async def draft(self, vi: str) -> None:
        """Provisional Vietnamese for the phrase still being spoken ("" clears it)."""
        if vi == self._draft:
            return
        self._draft = vi
        await self._broadcast({"type": "draft", "vi": vi})

    async def segment_start(self, seg_id: int, en: str, placeholder: str = "") -> None:
        t = int(time.time() * 1000)
        self._segments[seg_id] = {"id": seg_id, "en": en, "vi": "", "done": False, "flags": [], "t": t}
        while len(self._segments) > HISTORY_SEGMENTS:
            self._segments.popitem(last=False)
        await self._broadcast({"type": "segment_start", "id": seg_id, "en": en, "t": t,
                               "placeholder": placeholder})

    async def segment_delta(self, seg_id: int, text: str) -> None:
        if seg_id in self._segments:
            self._segments[seg_id]["vi"] += text
        await self._broadcast({"type": "delta", "id": seg_id, "text": text})

    async def segment_done(self, seg_id: int, vi: str, flags: list[str], error: str | None) -> None:
        seg = self._segments.get(seg_id)
        if seg is not None:
            seg.update(vi=vi, done=True, flags=flags, error=error)
        await self._broadcast({"type": "segment_done", "id": seg_id, "vi": vi, "flags": flags, "error": error})

    async def status(self, status: dict) -> None:
        self._status = status
        await self._broadcast({"type": "status", **status})

    async def _broadcast(self, message: dict) -> None:
        if not self._clients:
            return
        text = json.dumps(message, ensure_ascii=False)
        clients = list(self._clients)
        results = await asyncio.gather(
            *(asyncio.wait_for(ws.send_text(text), timeout=2) for ws in clients),
            return_exceptions=True,
        )
        for ws, result in zip(clients, results):
            if isinstance(result, Exception):
                self._clients.discard(ws)


class TranscriptWriter:
    """Appends every translated segment to a .jsonl file and a readable .txt file, flushed immediately."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.jsonl_path = directory / f"session_{stamp}.jsonl"
        self.txt_path = directory / f"session_{stamp}.txt"
        self._jsonl = self.jsonl_path.open("a", encoding="utf-8")
        self._txt = self.txt_path.open("a", encoding="utf-8")

    @property
    def summary_path(self) -> Path:
        return self.jsonl_path.with_name(self.jsonl_path.stem + "_summary.json")

    def write_summary(self, summary: dict) -> None:
        self.summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def write(self, seg_id: int, en: str, vi: str, flags: list[str], model: str, latency_ms: int,
              error: str | None = None, **extra) -> None:
        now = datetime.now()
        record = {"id": seg_id, "time": now.isoformat(timespec="seconds"), "en": en, "vi": vi,
                  "flags": flags, "model": model, "latency_ms": latency_ms, "error": error, **extra}
        self._jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._jsonl.flush()
        self._txt.write(f"[{now:%H:%M:%S}] EN: {en}\n           VI: {vi or '(' + (error or 'no translation') + ')'}\n\n")
        self._txt.flush()

    def close(self) -> None:
        self._jsonl.close()
        self._txt.close()
