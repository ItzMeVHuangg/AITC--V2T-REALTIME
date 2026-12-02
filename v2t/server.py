"""Web server: display page (for doctors), control page (for the operator), WebSocket updates."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import html
import io
import ipaddress
import json
import logging
import os
import socket
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import segno
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from .brief import DATE_RE, LLM, available_dates, build_brief, load_day
from .config import ENV_FILE, MODEL_ATTR, MODES, ROOT, provider_model, update_env_file
from .credits import PROVIDERS, CreditTracker
from .hub import Hub
from .pipeline import Pipeline
from .qa import MAX_QUESTION_CHARS, QA
from .terms_import import MAX_TEXT_CHARS, add_terms, extract_terms, glossary_rows, normalise_result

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


MODEL_NAME = r"^[A-Za-z0-9._:\-/]*$"


class DirectionIn(BaseModel):
    provider: Literal["openai", "claude", "gemini"]
    model: str = Field(default="", max_length=80, pattern=MODEL_NAME)


class TranslationIn(BaseModel):
    """Translation: provider + model per direction, and the translation API keys."""
    en_vi: DirectionIn | None = Field(default=None, alias="en-vi")
    vi_en: DirectionIn | None = Field(default=None, alias="vi-en")
    keys: dict[Literal["openai", "anthropic", "gemini"], str] | None = None
    save: bool = False  # also write to .env, so the next start uses it


class SpeechIn(BaseModel):
    """Speech recognition: Deepgram for English speakers; OpenAI transcribe or Deepgram for Vietnamese ones."""
    en_model: str = Field(default="", max_length=80, pattern=MODEL_NAME)
    vi_engine: Literal["openai", "deepgram"] | None = None
    vi_model: str = Field(default="", max_length=80, pattern=MODEL_NAME)
    keys: dict[Literal["deepgram", "openai_asr"], str] | None = None
    save: bool = False


class CreditIn(BaseModel):
    usd: float | None = None  # balance shown on the provider's billing page; null clears it


class TermIn(BaseModel):
    en: str = Field(max_length=200)
    vi: str = Field(max_length=200)


class TermsExtractIn(BaseModel):
    """Description of the meeting and/or images of its programme (data: URLs), for the AI to list terms."""
    text: str = Field(default="", max_length=MAX_TEXT_CHARS)
    images: list[str] = Field(default_factory=list, max_length=4)


class TermsAddIn(BaseModel):
    """Rows a person checked on the control page."""
    terms: list[TermIn] = Field(default_factory=list, max_length=200)
    names: list[str] = Field(default_factory=list, max_length=100)
    source: str = Field(default="", max_length=80)


class AskIn(BaseModel):
    """A question from an attendee. date / at: answer as of that moment of that day (trying it on a past meeting)."""
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    lang: Literal["vi", "en"] = "vi"
    date: str = Field(default="", max_length=10)
    at: str = Field(default="", max_length=8)


IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
MAX_IMAGE_BYTES = 6 * 1024 * 1024


def decode_image(data_url: str) -> tuple[bytes, str]:
    """'data:image/jpeg;base64,...' → (bytes, media type). ValueError when it is not a supported image."""
    head, sep, b64 = data_url.partition(",")
    mime = head.removeprefix("data:").removesuffix(";base64")
    if not sep or not head.startswith("data:") or not head.endswith(";base64") or mime not in IMAGE_TYPES:
        raise ValueError("Images must be JPEG, PNG, WebP or GIF")
    if len(b64) > MAX_IMAGE_BYTES * 4 // 3 + 4:
        raise ValueError("Image too large (max 6 MB)")
    try:
        return base64.b64decode(b64, validate=True), mime
    except (binascii.Error, ValueError):
        raise ValueError("Image is not valid base64") from None


class _Attempts:
    """Sliding-window counter per client address (wrong PINs)."""

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit, self.window_s = limit, window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def blocked(self, key: str) -> bool:
        hits, now = self._hits[key], time.monotonic()
        while hits and now - hits[0] > self.window_s:
            hits.popleft()
        return len(hits) >= self.limit

    def add(self, key: str) -> None:
        self._hits[key].append(time.monotonic())


def _page(title: str, body: str, status: int = 200) -> HTMLResponse:
    """Small standalone page (list of meeting records, reader code form)."""
    return HTMLResponse(f"""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<style>body{{margin:0;background:#f6f8fb;color:#0f172a;font-family:"Segoe UI",system-ui,Roboto,Arial,sans-serif}}
@media (prefers-color-scheme:dark){{body{{background:#0b1220;color:#e8edf5}} .c{{background:#111a2c!important;border-color:#1f2a40!important}}}}
.w{{max-width:640px;margin:0 auto;padding:32px 18px}} h1{{font-size:1.4rem}} .k{{color:#0d9488;font-weight:700;font-size:.8rem;
letter-spacing:.08em;text-transform:uppercase}} .c{{display:block;background:#fff;border:1px solid #e3e8f0;border-radius:14px;
padding:14px 16px;margin:10px 0;color:inherit;text-decoration:none}} .c b{{display:block}} .c span{{color:#5b6880;font-size:.9rem}}
input,button{{font:inherit;padding:10px 12px;border-radius:10px;border:1px solid #cbd5e1}} button{{background:#0d9488;color:#fff;
border:0;font-weight:600}}</style></head><body><div class="w"><div class="k">V2T · Biên bản hội thảo</div>{body}</div></body></html>""",
                        status_code=status)


def create_app(pipeline_factory, port: int, control_pin: str | None = None,
               allowed_origins: list[str] | None = None, public_url: str | None = None,
               reader_code: str | None = None) -> FastAPI:
    """control_pin: when set (web deployment), the control API works from anywhere with this PIN, sent as the
    X-Control-Pin header (or ?pin= on the audio WebSocket). When empty, only the computer running the app can
    control it, as before.
    allowed_origins: other sites whose pages may call the API, e.g. the Vercel address of the pages.
    public_url: address of the display page, for the QR code (default: this computer's LAN address)."""
    control_pin = (os.getenv("CONTROL_PIN", "") if control_pin is None else control_pin).strip()
    if allowed_origins is None:
        allowed_origins = [o.strip().rstrip("/") for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    public_url = (os.getenv("PUBLIC_URL", "") if public_url is None else public_url).strip()
    # Meeting records may hold case discussions: when READER_CODE is set, readers type it once (kept 30 days).
    reader_code = (os.getenv("READER_CODE", "") if reader_code is None else reader_code).strip()
    # Prototype shown to judges and doctors: SHOW_CONTROL_PIN=1 prints the PIN under the pages so they can try
    # the control page. Off by default; turn it off again after the review.
    show_pin = os.getenv("SHOW_CONTROL_PIN", "").strip().lower() in ("1", "true", "yes")
    brief_job: dict = {"running": False, "date": "", "step": "", "done": 0, "total": 0, "error": "",
                       "cost_usd": 0.0, "finished_at": ""}
    hub = Hub()
    state: dict = {}
    failed_pins = _Attempts(limit=10, window_s=600)
    # Questions to the assistant cost money: a few per minute per person, and a ceiling per day for everyone.
    ask_minute, ask_hour = _Attempts(limit=8, window_s=60), _Attempts(limit=60, window_s=3600)
    ask_day_limit = int(os.getenv("QA_DAILY_LIMIT", "3000") or 3000)
    ask_day: dict = {"date": "", "count": 0}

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
    if allowed_origins:
        app.add_middleware(CORSMiddleware, allow_origins=allowed_origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type", "X-Control-Pin", "X-Reader-Code"], max_age=600)

    def client_key(conn) -> str:
        # Behind a web host's proxy, the proxy appends the real address as the LAST X-Forwarded-For entry
        # (earlier entries can be typed by the client, so they are not used for the PIN lockout).
        fwd = conn.headers.get("x-forwarded-for", "")
        return fwd.split(",")[-1].strip() or (conn.client.host if conn.client else "?")

    def check_pin(given: str | None, key: str) -> None:
        if failed_pins.blocked(key):
            raise HTTPException(429, "Too many wrong PINs. Wait 10 minutes.")
        if not given or not hmac.compare_digest(given.encode(), control_pin.encode()):
            failed_pins.add(key)
            raise HTTPException(401, "PIN required" if not given else "Wrong PIN")

    def require_control(request: Request) -> None:
        if control_pin:
            check_pin(request.headers.get("x-control-pin"), client_key(request))
        else:
            require_local(request)

    def site_address(request: Request | None) -> tuple[str, bool]:
        """(address of this site, reachable from any network?). PUBLIC_URL when set. Otherwise the address the
        request came to (a web host such as Render), except from this computer itself, where phones need the LAN
        address instead of localhost."""
        if public_url:
            return public_url, True
        host = request.headers.get("host", "") if request is not None else ""
        name = urlsplit(f"http://{host}").hostname or ""
        if host and name not in LOCAL_HOSTS:
            proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip().lower()
            try:
                private = ipaddress.ip_address(name).is_private
            except ValueError:
                private = False  # a domain name
            return f"{proto if proto in ('http', 'https') else 'http'}://{host}/", not private
        return f"http://{lan_ip()}:{port}/", False

    def display_url(request: Request | None = None) -> str:
        return site_address(request)[0]

    def attendee_url(request: Request | None = None) -> str:
        """Page for each attendee's phone or laptop (translation + summary + questions): what the QR code opens."""
        return display_url(request).rstrip("/") + "/live"

    def data_dir() -> Path:
        settings = getattr(state.get("pipeline"), "settings", None)
        d = getattr(settings, "transcripts_dir", None) or ROOT / "transcripts"
        d.mkdir(parents=True, exist_ok=True)
        return d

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

    @app.get("/live")
    async def attendee_page() -> FileResponse:
        return FileResponse(STATIC / "live.html")

    @app.get("/control")
    async def control(request: Request) -> FileResponse:
        if not control_pin:  # with a PIN the page itself is public; everything it does needs the PIN
            require_local(request)
        return FileResponse(STATIC / "control.html")

    @app.get("/config.js")
    async def config_js() -> Response:
        # Served by this server: the pages talk to it directly. The Vercel copy sets the server's address.
        return Response("window.V2T_API = window.V2T_API || '';\n", media_type="text/javascript",
                        headers={"Cache-Control": "no-cache"})

    @app.get("/assets/{name}")
    async def asset(name: str) -> FileResponse:
        path = (STATIC / "assets" / name).resolve()
        if path.parent != (STATIC / "assets").resolve() or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path)

    @app.get("/health")
    async def health() -> dict:
        return {"ok": True}

    @app.get("/api/auth")
    async def auth(request: Request) -> dict:
        """Lets the control page check the PIN before showing the controls."""
        require_control(request)
        return {"ok": True, "pin": bool(control_pin)}

    @app.get("/api/status")
    async def status() -> JSONResponse:
        return JSONResponse(state["pipeline"].status())

    @app.post("/api/pause")
    async def pause(request: Request) -> dict:
        require_control(request)
        await state["pipeline"].pause()
        return {"paused": True}

    @app.post("/api/resume")
    async def resume(request: Request) -> dict:
        require_control(request)
        await state["pipeline"].resume()
        return {"paused": False}

    @app.post("/api/show-english/{state_value}")
    async def show_english(state_value: str, request: Request) -> dict:
        require_control(request)
        if state_value not in ("on", "off"):
            raise HTTPException(400, "Use /api/show-english/on or /api/show-english/off")
        await state["pipeline"].set_show_english(state_value == "on")
        return {"show_english": state_value == "on"}

    @app.post("/api/display-style/{style}")
    async def display_style(style: str, request: Request) -> dict:
        require_control(request)
        if style not in ("paragraph", "lines"):
            raise HTTPException(400, "Use /api/display-style/paragraph or /api/display-style/lines")
        await state["pipeline"].set_display_style(style)
        return {"display_style": style}

    @app.post("/api/mode/{mode}")
    async def set_mode(mode: str, request: Request) -> dict:
        """Translation direction: en-vi (foreign speaker) or vi-en (Vietnamese speaker)."""
        require_control(request)
        if mode not in MODES:
            raise HTTPException(400, "Use /api/mode/en-vi or /api/mode/vi-en")
        await state["pipeline"].set_mode(mode)
        return {"mode": mode}

    @app.post("/api/reload")
    async def reload(request: Request) -> dict:
        require_control(request)
        return await state["pipeline"].reload_terms()

    # ---- terms for the meeting: typed, or listed by the AI from a description / programme photo ----

    def term_files() -> tuple[Path, Path]:
        s = getattr(state.get("pipeline"), "settings", None)
        g, k = getattr(s, "glossary_path", None), getattr(s, "keyterms_path", None)
        if g is None or k is None:
            raise HTTPException(503, "Glossary files are not configured")
        return Path(g), Path(k)

    @app.get("/api/terms")
    async def terms_list(request: Request) -> dict:
        require_control(request)
        glossary_path, _ = term_files()
        rows = glossary_rows(glossary_path)
        return {"count": len(rows), "rows": rows}

    @app.post("/api/terms/extract")
    async def terms_extract(body: TermsExtractIn, request: Request) -> dict:
        """AI suggestions only: nothing is saved until a person checks them and calls /api/terms/add."""
        require_control(request)
        glossary_path, keyterms_path = term_files()
        try:
            images = [decode_image(u) for u in body.images]
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        if not body.text.strip() and not images:
            raise HTTPException(400, "Give a description of the meeting or an image of its programme")
        settings = state["pipeline"].settings
        llm = LLM(settings)
        try:
            data = await extract_terms(llm, body.text, images)
        except Exception as e:  # provider error, bad key, no vision support: shown on the page
            log.warning("Term extraction failed: %s", e)
            raise HTTPException(502, f"AI could not list the terms: {str(e)[:300]}") from None
        return {**normalise_result(data, glossary_path, keyterms_path), "model": getattr(llm, "model", ""),
                "cost_usd": round(getattr(llm, "cost_usd", 0.0), 5)}

    @app.post("/api/terms/add")
    async def terms_add(body: TermsAddIn, request: Request) -> dict:
        require_control(request)
        glossary_path, keyterms_path = term_files()
        result = add_terms(glossary_path, keyterms_path, [t.model_dump() for t in body.terms], body.names, body.source)
        pipeline = state["pipeline"]
        reloaded = await pipeline.reload_terms() if hasattr(pipeline, "reload_terms") else {}
        return {**result, **reloaded}

    @app.get("/api/terms/export")
    async def terms_export(request: Request) -> Response:
        require_control(request)
        glossary_path, _ = term_files()
        text = glossary_path.read_text(encoding="utf-8-sig") if glossary_path.exists() else "en,vi\n"
        return Response("\ufeff" + text, media_type="text/csv; charset=utf-8",  # BOM: Excel reads UTF-8
                        headers={"Content-Disposition": 'attachment; filename="glossary.csv"'})

    @app.post("/api/reset-display")
    async def reset_display(request: Request) -> dict:
        """Clear every display page. Transcripts on disk are not touched."""
        require_control(request)
        await state["pipeline"].reset_display()
        return {"ok": True}

    @app.get("/api/ai-config")
    async def get_ai_config(request: Request) -> dict:
        require_control(request)
        return {**state["pipeline"].ai_config(), "can_save": ENV_FILE.exists()}

    # Keys are never sent back to the page, only their last 4 characters.

    @app.post("/api/ai-config/translation")
    async def set_translation(body: TranslationIn, request: Request) -> dict:
        require_control(request)
        pipeline = state["pipeline"]
        choice = {m: d.model_dump() for m, d in (("en-vi", body.en_vi), ("vi-en", body.vi_en)) if d}
        try:
            result = await pipeline.apply_translation(choice, body.keys)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        saved = False
        if body.save:
            s = pipeline.settings
            updates = {"TRANSLATOR": s.translator, MODEL_ATTR[s.translator].upper(): provider_model(s, s.translator),
                       "TRANSLATOR_VI_EN": s.translator_vi_en, "MODEL_VI_EN": s.model_vi_en}
            names = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}
            updates |= {names[k]: v.strip() for k, v in (body.keys or {}).items() if v.strip()}
            saved = update_env_file(updates)
        return {**result, "saved": saved, "can_save": ENV_FILE.exists()}

    @app.post("/api/ai-config/speech")
    async def set_speech(body: SpeechIn, request: Request) -> dict:
        require_control(request)
        pipeline = state["pipeline"]
        try:
            result = await pipeline.apply_speech(body.en_model, body.vi_engine, body.vi_model, body.keys)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        saved = False
        if body.save:
            s = pipeline.settings
            updates = {"DEEPGRAM_MODEL": s.deepgram_model, "VI_ASR": s.vi_asr, "VI_ASR_MODEL": s.vi_asr_model,
                       "DEEPGRAM_MODEL_VI": s.deepgram_model_vi}
            names = {"deepgram": "DEEPGRAM_API_KEY", "openai_asr": "VI_ASR_OPENAI_API_KEY"}
            updates |= {names[k]: v.strip() for k, v in (body.keys or {}).items() if v.strip()}
            saved = update_env_file(updates)
        return {**result, "saved": saved, "can_save": ENV_FILE.exists()}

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
        require_control(request)
        return await credit_tracker().report(force=refresh)

    @app.post("/api/credits/{provider}")
    async def set_credit(provider: str, body: CreditIn, request: Request) -> dict:
        require_control(request)
        if provider not in PROVIDERS:
            raise HTTPException(400, "Unknown provider: use " + ", ".join(PROVIDERS))
        try:
            credit_tracker().set_manual(provider, body.usd)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return await credit_tracker().report()

    @app.get("/api/public-info")
    async def public_info() -> dict:
        """What every visitor may see. control_pin only when SHOW_CONTROL_PIN is on (prototype review)."""
        return {"control_pin": control_pin if show_pin else "",
                "meeting_title": os.getenv("MEETING_TITLE", "").strip()[:200]}

    # ---- questions from attendees, answered from what has been said (Hỏi AI) ----

    def qa() -> QA:
        if "qa" not in state:
            state["qa"] = QA(state["pipeline"].settings, model=os.getenv("QA_MODEL", "").strip())
        return state["qa"]

    def require_reader(request: Request) -> None:
        """Answers and summaries quote the whole day: same rule as the meeting records when a reader code is set."""
        if not reader_code:
            return
        given = request.headers.get("x-reader-code") or request.cookies.get("v2t_reader", "")
        if failed_pins.blocked(client_key(request)):
            raise HTTPException(429, "Sai mã quá nhiều lần. Thử lại sau 10 phút.")
        if not hmac.compare_digest(given.encode(), reader_code.encode()):
            if given:
                failed_pins.add(client_key(request))
            raise HTTPException(401, "Cần mã đọc do ban tổ chức gửi")

    @app.get("/api/summary")
    async def summary(request: Request, date: str = "") -> dict:
        """The day's summary (overview, key points, one part per talk) once the meeting record has been made."""
        require_reader(request)
        date = date or datetime.now().strftime("%Y-%m-%d")
        if not DATE_RE.match(date):
            raise HTTPException(400, "Date must look like 2026-11-23")
        path = data_dir() / f"brief_{date}.json"
        try:
            d = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (ValueError, OSError):
            d = {}
        keep = ("title", "overview", "takeaways", "sections")
        return {"ready": bool(d.get("sections") or d.get("overview")), "date": date, **{k: d.get(k) for k in keep if k in d}}

    @app.post("/api/ask")
    async def ask(body: AskIn, request: Request) -> dict:
        if os.getenv("QA_ENABLED", "1").strip().lower() in ("0", "false", "no", "off"):
            raise HTTPException(503, "Hỏi AI đang tắt")
        require_reader(request)
        key = client_key(request)
        if ask_minute.blocked(key) or ask_hour.blocked(key):
            raise HTTPException(429, "Bạn hỏi nhanh quá, chờ một chút rồi hỏi tiếp.")
        today = datetime.now().strftime("%Y-%m-%d")
        if ask_day["date"] != today:
            ask_day.update(date=today, count=0)
        if ask_day["count"] >= ask_day_limit:
            raise HTTPException(429, "Hôm nay đã hết lượt hỏi AI.")
        ask_minute.add(key)
        ask_hour.add(key)
        ask_day["count"] += 1
        try:
            answer = await qa().ask(body.question, body.lang, body.date, body.at)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        log.info("Question answered (%s, %d ms, $%.4f)", answer.status, answer.latency_ms, answer.cost_usd)
        return answer.to_dict()

    @app.get("/api/ask/stats")
    async def ask_stats(request: Request) -> dict:
        """For the operator: how many questions and what they cost since the server started."""
        require_control(request)
        q = state.get("qa")
        return {"asked": q.asked if q else 0, "cost_usd": round(q.cost_usd, 4) if q else 0.0,
                "today": ask_day["count"], "daily_limit": ask_day_limit}

    @app.get("/api/display-url")
    async def get_display_url(request: Request) -> dict:
        return {"url": attendee_url(request), "display": display_url(request), "public": site_address(request)[1]}

    @app.get("/api/qr.svg")
    async def qr(request: Request) -> Response:
        buf = io.BytesIO()
        segno.make(attendee_url(request), error="m").save(buf, kind="svg", scale=8, border=2, dark="#000", light="#fff")
        return Response(buf.getvalue(), media_type="image/svg+xml")

    @app.get("/api/export/transcript")
    async def export_transcript(request: Request, fmt: Literal["txt", "jsonl"] = "txt") -> Response:
        require_control(request)
        writer = getattr(state.get("pipeline"), "writer", None)
        path = getattr(writer, "txt_path" if fmt == "txt" else "jsonl_path", None)
        if path is None or not Path(path).exists():
            raise HTTPException(404, "No transcript yet")
        return PlainTextResponse(Path(path).read_text(encoding="utf-8"), headers={
            "Content-Disposition": f'attachment; filename="{Path(path).name}"'})

    # ---- meeting record: the whole day as text + AI summary, for doctors to read again ----

    def reader_gate(request: Request, date_path: str = "") -> Response | None:
        """None when the reader may see the records; otherwise the page to show instead."""
        if not reader_code:
            return None
        given = request.query_params.get("code", "")
        if given:
            if failed_pins.blocked(client_key(request)):
                return _page("Biên bản", "<h1>Sai mã quá nhiều lần</h1><p>Thử lại sau 10 phút.</p>", 429)
            if hmac.compare_digest(given.encode(), reader_code.encode()):
                resp = RedirectResponse(request.url.path, status_code=303)
                resp.set_cookie("v2t_reader", reader_code, max_age=30 * 86400, httponly=True, samesite="lax",
                                secure=request.url.scheme == "https")
                return resp
            failed_pins.add(client_key(request))
        if hmac.compare_digest(request.cookies.get("v2t_reader", "").encode(), reader_code.encode()):
            return None
        wrong = "<p style='color:#dc2626'>Mã không đúng.</p>" if given else ""
        return _page("Biên bản", f"""<h1>Nhập mã để đọc biên bản</h1><p>Mã do ban tổ chức gửi cho người tham dự.</p>
            {wrong}<form method="get"><input name="code" type="password" autofocus aria-label="Mã đọc"> <button>Mở</button></form>""",
                     401)

    @app.get("/brief")
    async def brief_list(request: Request) -> Response:
        if (gate := reader_gate(request)) is not None:
            return gate
        files = sorted(data_dir().glob("brief_*.html"), reverse=True)
        items = []
        for f in files:
            date = f.stem.removeprefix("brief_")
            meta = data_dir() / f"brief_{date}.json"
            title = ""
            if meta.exists():
                try:
                    title = json.loads(meta.read_text(encoding="utf-8")).get("title", "")
                except ValueError:
                    pass
            d = datetime.strptime(date, "%Y-%m-%d")
            items.append(f"<a class='c' href='/brief/{date}'><b>{html.escape(title or 'Hội thảo')}</b>"
                         f"<span>Ngày {d:%d/%m/%Y} · tóm tắt + toàn văn</span></a>")
        body = "".join(items) or "<p>Chưa có biên bản nào. Ban tổ chức sẽ tạo sau buổi họp.</p>"
        return _page("Biên bản hội thảo", f"<h1>Biên bản các buổi họp</h1>{body}")

    @app.get("/brief/{date}")
    async def brief_page(date: str, request: Request, download: bool = False) -> Response:
        if not DATE_RE.match(date):
            raise HTTPException(404)
        if (gate := reader_gate(request)) is not None:
            return gate
        path = data_dir() / f"brief_{date}.html"
        if not path.exists():
            return _page("Biên bản", f"<h1>Chưa có biên bản ngày {html.escape(date)}</h1>", 404)
        headers = {"Content-Disposition": f'attachment; filename="bien-ban-{date}.html"'} if download else {}
        return FileResponse(path, media_type="text/html", headers=headers)

    @app.get("/api/brief")
    async def brief_status(request: Request) -> dict:
        require_control(request)
        return {**brief_job, "dates": available_dates(data_dir()),
                "ready": sorted((f.stem.removeprefix("brief_") for f in data_dir().glob("brief_*.html")), reverse=True),
                "reader_code": bool(reader_code)}

    @app.post("/api/brief")
    async def brief_make(request: Request, date: str = "", summary: bool = True, title: str = "",
                         start: str = "", end: str = "") -> dict:
        require_control(request)
        date = date or datetime.now().strftime("%Y-%m-%d")
        if not DATE_RE.match(date):
            raise HTTPException(400, "Date must look like 2026-11-23")
        if brief_job["running"]:
            raise HTTPException(409, "A meeting record is already being made")
        settings = getattr(state.get("pipeline"), "settings", None)
        try:
            found = settings is not None and load_day(data_dir(), date, start, end)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        if not found:
            raise HTTPException(404, f"No transcript for {date}")

        def progress(step: str, done: int, total: int) -> None:
            brief_job.update(step=step, done=done, total=total)

        async def job() -> None:
            try:
                _, s = await build_brief(settings, date, title[:200], summary, progress, start, end)
                brief_job.update(step="Xong", cost_usd=round(s.cost_usd, 4) if s else 0.0)
            except Exception as e:  # shown on the control page
                log.exception("Meeting record for %s failed", date)
                brief_job.update(step="Lỗi", error=str(e)[:300])
            finally:
                brief_job.update(running=False, finished_at=datetime.now().isoformat(timespec="seconds"))

        brief_job.update(running=True, date=date, step="Đang đọc bản ghi", done=0, total=0, error="", cost_usd=0.0)
        state["brief_task"] = asyncio.create_task(job())
        return brief_job

    @app.websocket("/ws/audio")
    async def ws_audio(ws: WebSocket) -> None:
        """Microphone audio from the control page (web deployment): 16 kHz mono 16-bit PCM, ~100 ms per message."""
        origin = ws.headers.get("origin", "")
        same_site = bool(origin) and urlsplit(origin).netloc == ws.headers.get("host", "")
        if control_pin:
            try:
                check_pin(ws.query_params.get("pin"), client_key(ws))
            except HTTPException as e:
                await ws.close(code=4401 if e.status_code == 401 else 4429, reason=str(e.detail))
                return
            if origin and not same_site and origin.rstrip("/") not in allowed_origins:
                await ws.close(code=4403, reason="This site may not send audio")
                return
        elif ((urlsplit(origin).hostname or "") if origin else "localhost") not in LOCAL_HOSTS or (
                ws.client and ws.client.host not in LOCAL_HOSTS):
            await ws.close(code=4403, reason="Control is only allowed from the computer running the app")
            return
        source = getattr(state.get("pipeline"), "source", None)
        if source is None or not hasattr(source, "attach"):
            await ws.close(code=4400, reason="This server records its own audio input. Start it with --browser")
            return
        await ws.accept()
        sender = source.attach(ws.query_params.get("label", ""))
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    source.feed(sender, msg["bytes"])
                if sender != source.sender_id:  # another browser took over the microphone
                    await ws.close(code=4409, reason="Another browser is now sending audio")
                    break
        except WebSocketDisconnect:
            pass
        finally:
            source.detach(sender)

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
