"""Web deployment: PIN-protected control, microphone from the browser, doctors' ratings."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from v2t.audio import BrowserSource
from v2t.server import create_app

PIN = "482913"
VERCEL = "https://v2t-demo.vercel.app"


class FakeSettings:
    def __init__(self, tmp: Path):
        self.transcripts_dir = tmp


class FakePipeline:
    def __init__(self, hub, tmp: Path, source=None):
        self.paused = False
        self.mode = "en-vi"
        self.settings = FakeSettings(tmp)
        self.source = source
        self.chunks: list[bytes] = []

    async def start(self):
        if self.source is not None:
            await self.source.start(self.chunks.append)

    async def stop(self):
        pass

    async def pause(self):
        self.paused = True

    def status(self):
        return {"paused": self.paused}


def _client(tmp_path, pin=PIN, source=None, origins=(VERCEL,)):
    holder = {}

    def factory(hub):
        holder["p"] = FakePipeline(hub, tmp_path, source)
        return holder["p"]

    app = create_app(factory, 8000, control_pin=pin, allowed_origins=list(origins),
                     public_url="https://v2t-demo.vercel.app/")
    return TestClient(app), holder


def test_pin_required_for_control(tmp_path):
    c, _ = _client(tmp_path)
    with c:
        assert c.post("/api/pause").status_code == 401
        assert c.post("/api/pause", headers={"X-Control-Pin": "000000"}).status_code == 401
        assert c.get("/api/status").json() == {"paused": False}
        assert c.post("/api/pause", headers={"X-Control-Pin": PIN, "Origin": VERCEL}).status_code == 200
        assert c.get("/api/status").json() == {"paused": True}


def test_control_page_is_served_with_pin_mode(tmp_path):
    c, _ = _client(tmp_path)
    with c:
        # In PIN mode the page loads from anywhere (it is useless without the PIN).
        assert c.get("/control", headers={"Host": "v2t.onrender.com"}).status_code == 200


def test_wrong_pins_are_locked_out(tmp_path):
    c, _ = _client(tmp_path)
    with c:
        for _ in range(10):
            assert c.post("/api/pause", headers={"X-Control-Pin": "1"}).status_code == 401
        assert c.post("/api/pause", headers={"X-Control-Pin": PIN}).status_code == 429


def test_cors_allows_only_listed_site(tmp_path):
    c, _ = _client(tmp_path)
    with c:
        pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-control-pin"}
        ok = c.options("/api/pause", headers={"Origin": VERCEL, **pre})
        assert ok.headers.get("access-control-allow-origin") == VERCEL
        bad = c.options("/api/pause", headers={"Origin": "https://evil.example", **pre})
        assert bad.headers.get("access-control-allow-origin") is None


def test_qr_and_display_url_use_public_address(tmp_path):
    c, _ = _client(tmp_path)
    with c:
        assert c.get("/api/display-url").json()["url"] == "https://v2t-demo.vercel.app/"


def test_browser_microphone_reaches_pipeline(tmp_path):
    src = BrowserSource()
    c, holder = _client(tmp_path, source=src)
    with c:
        with c.websocket_connect(f"/ws/audio?pin={PIN}&label=USB%20mic", headers={"Origin": VERCEL}) as ws:
            ws.send_bytes(b"\x01\x00" * 1600)  # 100 ms at 16 kHz
            ws.send_bytes(b"\x01")             # odd length: not 16-bit PCM, ignored
            ws.send_bytes(b"\x02\x00" * 1600)
            ws.close()
        assert holder["p"].chunks == [b"\x01\x00" * 1600, b"\x02\x00" * 1600]
        assert src.device_label == "USB mic"
        assert src.connected is False


def test_browser_microphone_needs_pin_and_allowed_site(tmp_path):
    c, _ = _client(tmp_path, source=BrowserSource())
    with c:
        with pytest.raises(WebSocketDisconnect) as e:
            with c.websocket_connect("/ws/audio?pin=bad") as ws:
                ws.receive_text()
        assert e.value.code == 4401
        with pytest.raises(WebSocketDisconnect) as e:
            with c.websocket_connect(f"/ws/audio?pin={PIN}", headers={"Origin": "https://evil.example"}) as ws:
                ws.receive_text()
        assert e.value.code == 4403


def test_newer_browser_takes_over_microphone():
    src = BrowserSource()
    got = []
    import asyncio
    asyncio.run(src.start(got.append))
    first = src.attach("laptop")
    second = src.attach("tablet")
    assert not src.feed(first, b"\x00\x00")
    assert src.feed(second, b"\x00\x00")
    src.detach(first)  # the old sender leaving does not mark the new one disconnected
    assert src.connected
    assert got == [b"\x00\x00"]


def test_local_mode_still_refuses_remote_microphone(tmp_path):
    c, _ = _client(tmp_path, pin="", source=BrowserSource(), origins=())
    with c:
        with pytest.raises(WebSocketDisconnect) as e:
            with c.websocket_connect("/ws/audio", headers={"Origin": "https://evil.example"}) as ws:
                ws.receive_text()
        assert e.value.code == 4403


def test_feedback_is_saved_summarised_and_exported(tmp_path):
    c, _ = _client(tmp_path)
    with c:
        r = c.post("/api/feedback", json={"rating": 5, "terms": 4, "compare": "much_better", "reuse": "yes",
                                          "role": "doctor", "name": " BS. A ", "comment": "Dịch đúng thuật ngữ"})
        assert r.status_code == 200
        assert c.post("/api/feedback", json={"rating": 3, "role": "nurse"}).status_code == 200
        assert c.post("/api/feedback", json={"rating": 9}).status_code == 422
        assert c.get("/api/feedback/summary").status_code == 401  # doctors can rate, not read the results
        s = c.get("/api/feedback/summary", headers={"X-Control-Pin": PIN}).json()
        assert s["count"] == 2 and s["rating_avg"] == 4.0 and s["rating_4plus"] == 1
        assert s["compare"] == {"much_better": 1} and s["reuse"] == {"yes": 1}
        assert s["comments"][0]["name"] == "BS. A"
        csv_text = c.get("/api/export/feedback.csv", headers={"X-Control-Pin": PIN}).text
        assert "Dịch đúng thuật ngữ" in csv_text and csv_text.startswith("﻿")
    assert (tmp_path / "feedback.jsonl").exists()


def test_feedback_spam_is_limited(tmp_path):
    c, _ = _client(tmp_path)
    with c:
        codes = [c.post("/api/feedback", json={"rating": 5}).status_code for _ in range(10)]
        assert codes[:8] == [200] * 8 and codes[8:] == [429, 429]
