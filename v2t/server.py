"""Web server: display page (for doctors), control page (for the operator), WebSocket updates."""

from __future__ import annotations

import io
import logging
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import segno
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response

from .config import MODES
from .hub import Hub
from .pipeline import Pipeline

log = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / "static"
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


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
