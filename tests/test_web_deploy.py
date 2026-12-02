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
        d = c.get("/api/display-url").json()
        # the QR code opens the attendee page; the projector page stays at the root
        assert d["url"] == "https://v2t-demo.vercel.app/live" and d["display"] == "https://v2t-demo.vercel.app/"
        assert c.get("/live").status_code == 200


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


def test_pin_is_public_only_when_asked(tmp_path, monkeypatch):
    c, _ = _client(tmp_path)
    with c:
        assert c.get("/api/public-info").json()["control_pin"] == ""
    monkeypatch.setenv("SHOW_CONTROL_PIN", "1")
    c, _ = _client(tmp_path)
    with c:
        assert c.get("/api/public-info").json()["control_pin"] == PIN


def test_qr_uses_the_web_address_when_public_url_is_not_set(tmp_path):
    def factory(hub):
        return FakePipeline(hub, tmp_path)

    import v2t.server as server_mod
    c = TestClient(server_mod.create_app(factory, 8000, control_pin=PIN, allowed_origins=[], public_url=""))
    with c:
        # a web host (Render): the address people opened, https behind the proxy
        d = c.get("/api/display-url", headers={"Host": "v2t-realtime.onrender.com", "X-Forwarded-Proto": "https"}).json()
        assert d == {"url": "https://v2t-realtime.onrender.com/live", "display": "https://v2t-realtime.onrender.com/",
                     "public": True}
        # another device on the same Wi-Fi: its LAN address, not reachable from 4G
        d = c.get("/api/display-url", headers={"Host": "192.168.1.20:8000"}).json()
        assert d["url"] == "http://192.168.1.20:8000/live" and d["public"] is False
        # the laptop itself: never localhost in the QR code
        assert "localhost" not in c.get("/api/display-url", headers={"Host": "localhost:8000"}).json()["url"]
