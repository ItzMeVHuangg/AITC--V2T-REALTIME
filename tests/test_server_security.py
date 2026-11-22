"""Control API accepts only the operator's own local page (no LAN access, no cross-site POST from a browser tab)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from v2t.server import create_app


class FakePipeline:
    def __init__(self, hub):
        self.paused = False

    async def start(self):
        pass

    async def stop(self):
        pass

    async def pause(self):
        self.paused = True

    def status(self):
        return {"paused": self.paused}


def _client():
    return TestClient(create_app(FakePipeline, 8000))


def test_local_control_page_can_pause():
    with _client() as c:
        assert c.post("/api/pause", headers={"Origin": "http://localhost:8000"}).status_code == 200
        assert c.post("/api/pause").status_code == 200  # curl / no Origin


def test_cross_site_post_is_refused():
    with _client() as c:
        r = c.post("/api/pause", headers={"Origin": "https://evil.example"})
        assert r.status_code == 403
        assert c.get("/api/status").json() == {"paused": False}


def test_dns_rebinding_host_is_refused():
    with _client() as c:
        assert c.post("/api/pause", headers={"Host": "attacker.example:8000"}).status_code == 403
