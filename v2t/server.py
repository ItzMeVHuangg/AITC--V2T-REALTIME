"""Web server: display page (for doctors), control page (for the operator), WebSocket updates."""

from __future__ import annotations

import io
import logging
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import segno
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from .config import MODES
from .credits import PROVIDERS, CreditTracker
from .hub import Hub
from .pipeline import Pipeline

log = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / "static"
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient", "testserver"}  # last two: FastAPI TestClient


def lan_ip() -> str:
    """Best guess at this computer's address on the local network."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class CreditIn(BaseModel):
    usd: float | None = None  # balance shown on the provider's billing page; null clears it


def create_app(pipeline_factory, port: int) -> FastAPI:
    hub = Hub()
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pipeline: Pipeline = pipeline_factory(hub)
        state["pipeline"] = pipeline
        await pipeline.start()
        url = f"http://{lan_ip()}:{port}/"
        log.info("Display page for doctors: %s", url)
        log.info("Control page (this computer only): http://localhost:%d/control", port)
        try:
            yield
        finally:
            await pipeline.stop()

    app = FastAPI(title="V2T-REALTIME", lifespan=lifespan)

    def require_local(request: Request) -> None:
        host = request.client.host if request.client else ""
        if host not in LOCAL_HOSTS:
            raise HTTPException(403, "Control is only allowed from the computer running the app")
        # A web page open in the operator's browser could otherwise POST to localhost (CSRF / DNS rebinding):
        # browsers always send Origin on cross-site POSTs, so accept only our own local pages.
        origin = request.headers.get("origin")
        if origin and (urlsplit(origin).hostname or "") not in LOCAL_HOSTS:
            raise HTTPException(403, "Control requests must come from the control page on this computer")
        if (urlsplit(f"http://{request.headers.get('host', '')}").hostname or "") not in LOCAL_HOSTS:
            raise HTTPException(403, "Open the control page as http://localhost:PORT/control")

    @app.get("/")
    async def display() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/control")
    async def control(request: Request) -> FileResponse:
        require_local(request)
        return FileResponse(STATIC / "control.html")

    @app.get("/api/status")
    async def status() -> JSONResponse:
        return JSONResponse(state["pipeline"].status())

    @app.post("/api/pause")
    async def pause(request: Request) -> dict:
        require_local(request)
        await state["pipeline"].pause()
        return {"paused": True}

    @app.post("/api/resume")
    async def resume(request: Request) -> dict:
        require_local(request)
        await state["pipeline"].resume()
        return {"paused": False}

    @app.post("/api/show-english/{state_value}")
    async def show_english(state_value: str, request: Request) -> dict:
        require_local(request)
        if state_value not in ("on", "off"):
            raise HTTPException(400, "Use /api/show-english/on or /api/show-english/off")
        await state["pipeline"].set_show_english(state_value == "on")
        return {"show_english": state_value == "on"}

    @app.post("/api/display-style/{style}")
    async def display_style(style: str, request: Request) -> dict:
        require_local(request)
        if style not in ("paragraph", "lines"):
            raise HTTPException(400, "Use /api/display-style/paragraph or /api/display-style/lines")
        await state["pipeline"].set_display_style(style)
        return {"display_style": style}

    @app.post("/api/mode/{mode}")
    async def set_mode(mode: str, request: Request) -> dict:
        """Translation direction: en-vi (foreign speaker) or vi-en (Vietnamese speaker)."""
        require_local(request)
        if mode not in MODES:
            raise HTTPException(400, "Use /api/mode/en-vi or /api/mode/vi-en")
        await state["pipeline"].set_mode(mode)
        return {"mode": mode}

    @app.post("/api/reload")
    async def reload(request: Request) -> dict:
        require_local(request)
        return await state["pipeline"].reload_terms()

    def credit_tracker() -> CreditTracker:
        if "credits" not in state:
            p = state["pipeline"]
            state["credits"] = CreditTracker(
                getattr(p, "settings", None),
                getattr(p, "api_usage", dict),
                lambda: time.monotonic() - getattr(p, "started_at", time.monotonic()),
            )
        return state["credits"]

    @app.get("/api/credits")
    async def credits(request: Request, refresh: bool = False) -> dict:
        """Credit left on each API key in use. Local only: it is account information, not for the displays."""
        require_local(request)
        return await credit_tracker().report(force=refresh)

    @app.post("/api/credits/{provider}")
    async def set_credit(provider: str, body: CreditIn, request: Request) -> dict:
        require_local(request)
        if provider not in PROVIDERS:
            raise HTTPException(400, "Unknown provider: use " + ", ".join(PROVIDERS))
        try:
            credit_tracker().set_manual(provider, body.usd)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return await credit_tracker().report()

    @app.get("/api/display-url")
    async def display_url() -> dict:
        return {"url": f"http://{lan_ip()}:{port}/"}

    @app.get("/api/qr.svg")
    async def qr() -> Response:
        buf = io.BytesIO()
        segno.make(f"http://{lan_ip()}:{port}/", error="m").save(buf, kind="svg", scale=8, border=2,
                                                                  dark="#000", light="#fff")
        return Response(buf.getvalue(), media_type="image/svg+xml")

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await hub.connect(ws)
        try:
            while True:
                await ws.receive_text()  # we don't expect messages; this just detects disconnects
        except WebSocketDisconnect:
            pass
        finally:
            hub.disconnect(ws)

    return app
