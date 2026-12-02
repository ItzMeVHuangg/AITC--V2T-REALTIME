"""Meeting record for doctors: the whole day as readable text, with an AI summary on top.

Built from the transcripts the app saves during the meeting (transcripts/session_<date>_*.jsonl).
Output: one self-contained HTML page per day (transcripts/brief_<date>.html) that doctors open from a link
or a file sent to them, read on a phone, search, and print to PDF. Nothing on it loads from the internet.

The summary is written in Vietnamese from the speakers' ORIGINAL words (not the live translation, so
translation slips are not repeated), in two steps: each ~12 minutes of talk is summarised, then the
pieces are combined into an overview, key points and one section per talk.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from .translator import OPENAI_URL, PRICES_PER_MTOK

log = logging.getLogger(__name__)

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CHUNK_CHARS = 12000          # original speech per summary piece (~12 minutes of talk)
BREAK_S = 15 * 60            # a silence this long (coffee break, lunch) also starts a new piece
MIN_SESSION_SEGMENTS = 10    # shorter sessions were sound checks ("Hello. Hello.")
PARALLEL = 4                 # summary requests running at once

MAP_SYSTEM = """Bạn là thư ký khoa học của một hội thảo y khoa. Bạn nhận một đoạn bản ghi lời nói của \
diễn giả (nhận dạng giọng nói tự động nên có thể có từ bị nghe nhầm). Viết tóm tắt bằng tiếng Việt để các bác \
sĩ đã dự đọc lại.

Quy tắc:
- Chỉ dùng thông tin có trong đoạn. Không thêm kiến thức ngoài, không bịa số liệu.
- Giữ chính xác số liệu, liều thuốc, thang điểm, tên nghiên cứu, tên thuốc, tên kỹ thuật.
- Dùng thuật ngữ y khoa tiếng Việt chuẩn mà bác sĩ Việt Nam dùng.
- Chỗ nào rõ ràng bị nghe nhầm và không đoán chắc được nghĩa thì bỏ qua.
- Không ghi tên, tuổi kèm địa chỉ hay thông tin định danh của bệnh nhân; ca bệnh chỉ ghi dạng "bệnh nhân nam 73 tuổi".
- Bỏ qua lời chào hỏi, thử micro, chuyện hậu cần.

Trả về JSON đúng dạng:
{"topic": "chủ đề chính của đoạn, ngắn gọn", "speaker": "tên diễn giả nếu được nói rõ trong đoạn, nếu không thì rỗng", \
"points": ["3 đến 8 ý chính, mỗi ý một câu đầy đủ"]}
Nếu đoạn không có nội dung chuyên môn, trả về {"topic": "", "speaker": "", "points": []}."""

REDUCE_SYSTEM = """Bạn là thư ký khoa học của một hội thảo y khoa. Bạn nhận các tóm tắt ngắn của từng \
đoạn liên tiếp trong ngày (kèm giờ). Hãy viết bản tóm tắt cả ngày bằng tiếng Việt cho các bác sĩ đã dự đọc lại.

Quy tắc:
- Chỉ dùng thông tin có trong các tóm tắt. Không thêm kiến thức ngoài.
- Gộp các đoạn liền nhau thuộc cùng một bài trình bày thành một phần, ghi số thứ tự các đoạn đó. \
Tối đa 12 phần. Mỗi phần 3 đến 6 ý, mỗi ý không quá 35 từ.
- Giữ chính xác số liệu và thuật ngữ.

Trả về JSON đúng dạng:
{"title": "tên ngắn của hội thảo, suy ra từ nội dung", \
"overview": "đoạn 3–5 câu: hội thảo nói về gì, các chủ đề lớn", \
"takeaways": ["5 đến 8 điểm mấu chốt quan trọng nhất cho thực hành lâm sàng"], \
"sections": [{"pieces": [1, 2, 3], "title": "tên bài/chủ đề", "speaker": "tên diễn giả hoặc rỗng", \
"points": ["3 đến 6 ý chính"]}]}"""


@dataclass
class Seg:
    t: datetime
    mode: str          # "en-vi" (English speaker) or "vi-en" (Vietnamese speaker)
    source: str        # what the speaker said
    translation: str

    @property
    def vi(self) -> str:   # the Vietnamese text, whichever language was spoken
        return self.translation if self.mode == "en-vi" else self.source

    @property
    def en(self) -> str:
        return self.source if self.mode == "en-vi" else self.translation


@dataclass
class Summary:
    title: str = ""
    overview: str = ""
    takeaways: list[str] = field(default_factory=list)
    sections: list[dict] = field(default_factory=list)
    model: str = ""
    cost_usd: float = 0.0


def available_dates(transcripts_dir: Path) -> list[str]:
    dates = {p.name.split("_")[1] for p in transcripts_dir.glob("session_*_*.jsonl") if p.stat().st_size > 0}
    return sorted((d for d in dates if DATE_RE.match(d)), reverse=True)


TIME_RE = re.compile(r"^([01]?\d|2[0-3]):[0-5]\d$")


def load_day(transcripts_dir: Path, date: str, start: str = "", end: str = "") -> list[Seg]:
    """Every translated phrase of the day, in spoken order; demo runs and sound checks left out.
    start / end ("HH:MM", optional): keep only the meeting itself, without rehearsals before it."""
    if not DATE_RE.match(date):
        raise ValueError("Date must look like 2026-11-23")
    for t in (start, end):
        if t and not TIME_RE.match(t):
            raise ValueError("Time must look like 08:30")
    segs = [s for s in _load_all(transcripts_dir, date)
            if (not start or f"{s.t:%H:%M}" >= start.zfill(5)) and (not end or f"{s.t:%H:%M}" <= end.zfill(5))]
    return segs


def _load_all(transcripts_dir: Path, date: str) -> list[Seg]:
    segs: list[Seg] = []
    for path in sorted(transcripts_dir.glob(f"session_{date}_*.jsonl")):
        part = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("model") == "demo" or not (r.get("en") or "").strip():
                continue
            part.append(Seg(datetime.fromisoformat(r["time"]), r.get("mode") or "en-vi",
                            r["en"].strip(), (r.get("vi") or "").strip()))
        if len(part) >= MIN_SESSION_SEGMENTS:
            segs += part
    segs.sort(key=lambda s: s.t)
    return segs


def chunks(segs: list[Seg]) -> list[list[Seg]]:
    out: list[list[Seg]] = []
    cur: list[Seg] = []
    size = 0
    for s in segs:
        if cur and (size + len(s.source) > CHUNK_CHARS or (s.t - cur[-1].t).total_seconds() > BREAK_S):
            out.append(cur)
            cur, size = [], 0
        cur.append(s)
        size += len(s.source) + 1
    if cur:
        out.append(cur)
    return out


# ---------- a plain (non-streaming) request to the chosen AI provider ----------

class LLM:
    """model: overrides the provider's model (same provider). timeout_s / attempts: shorter for questions people
    are waiting on (the meeting record can take minutes)."""

    def __init__(self, settings, model: str = "", timeout_s: float = 180.0, attempts: int = 3) -> None:
        self.settings = settings
        self.provider = settings.translator if settings.translator != "chatgpt" else "openai"
        self.model = model or {"openai": settings.openai_model, "gemini": settings.gemini_model}.get(
            self.provider, settings.claude_model)
        self.timeout_s, self.attempts = timeout_s, max(1, attempts)
        self.cost_usd = 0.0
        self.cached_tokens = 0  # prompt tokens the provider served from its cache (last request)

    def _add_cost(self, tokens_in: int, tokens_out: int, cached: int = 0, cache_write: int = 0) -> None:
        """tokens_in: prompt tokens billed at the normal price (cached and cache-write tokens not included)."""
        self.cached_tokens = cached
        p = PRICES_PER_MTOK.get(self.model)
        if p:
            self.cost_usd += (tokens_in * p[0] + tokens_out * p[1] + cached * p[2] + cache_write * p[3]) / 1_000_000

    async def json(self, system: str, user: str, max_tokens: int = 4000,
                   images: list[tuple[bytes, str]] | None = None, prefix: str = "") -> dict:
        """images: optional (bytes, media type) pairs sent with the user message, e.g. a photo of the programme.
        prefix: a long text that comes before `user` and stays the same between requests (e.g. the transcript), so
        the provider can reuse it from its prompt cache."""
        for attempt in range(self.attempts):
            try:
                text = await self._complete(system, user, max_tokens, images or [], prefix)
                return _parse_json(text)
            except (ValueError, RuntimeError) as e:
                if attempt == self.attempts - 1:
                    raise RuntimeError(f"AI request failed: {e}") from e
                await asyncio.sleep(2 * (attempt + 1))
        return {}

    async def _complete(self, system: str, user: str, max_tokens: int,
                        images: list[tuple[bytes, str]] | None = None, prefix: str = "") -> str:
        import base64

        import httpx2 as httpx

        s = self.settings
        pics = [(base64.b64encode(data).decode(), mime) for data, mime in (images or [])]
        full = prefix + user  # OpenAI and Gemini cache a repeated prompt start by themselves
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout_s, connect=10.0)) as http:
            if self.provider == "openai":
                body = {"model": self.model, "max_completion_tokens": max_tokens,
                        "response_format": {"type": "json_object"},
                        "messages": [{"role": "developer", "content": system}, {"role": "user", "content": [
                            {"type": "text", "text": full},
                            *({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                              for b64, mime in pics)] if pics else full}]}
                if s.openai_reasoning_effort:  # "none" for translation; reasoning would use up the token budget
                    body["reasoning_effort"] = s.openai_reasoning_effort
                r = await http.post(OPENAI_URL, headers={"Authorization": f"Bearer {s.openai_api_key}"}, json=body)
                if r.status_code != 200:
                    raise RuntimeError(f"OpenAI {r.status_code}: {r.text[:200]}")
                d = r.json()
                u = d.get("usage") or {}
                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
                self._add_cost(u.get("prompt_tokens", 0) - cached, u.get("completion_tokens", 0), cached)
                choice = d["choices"][0]
                if not choice["message"].get("content"):
                    raise RuntimeError(f"empty answer (finish_reason={choice.get('finish_reason')}, usage={u})")
                return choice["message"]["content"]
            if self.provider == "gemini":
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
                body = {"systemInstruction": {"parts": [{"text": system}]},
                        "contents": [{"role": "user", "parts": [
                            {"text": full}, *({"inlineData": {"mimeType": mime, "data": b64}} for b64, mime in pics)]}],
                        "generationConfig": {"maxOutputTokens": max_tokens, "responseMimeType": "application/json"}}
                r = await http.post(url, params={"key": s.gemini_api_key}, json=body)
                if r.status_code != 200:
                    raise RuntimeError(f"Gemini {r.status_code}: {r.text[:200]}")
                d = r.json()
                u = d.get("usageMetadata") or {}
                cached = u.get("cachedContentTokenCount", 0) or 0
                self._add_cost(u.get("promptTokenCount", 0) - cached, u.get("candidatesTokenCount", 0), cached)
                return "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
        import anthropic

        client = anthropic.AsyncAnthropic(max_retries=1 if self.attempts == 1 else 2, timeout=self.timeout_s)
        texts = [{"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}}] if prefix else []
        content = [*({"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}
                     for b64, mime in pics), *texts, {"type": "text", "text": user}] if (pics or prefix) else user
        msg = await client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                           messages=[{"role": "user", "content": content}])
        u = msg.usage
        self._add_cost(u.input_tokens, u.output_tokens, getattr(u, "cache_read_input_tokens", 0) or 0,
                       getattr(u, "cache_creation_input_tokens", 0) or 0)
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def _parse_json(text: str) -> dict:
    text = text.strip()
    if not text.startswith("{"):
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError("no JSON in the answer")
        text = m.group(0)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("answer is not a JSON object")
    return data


def _strs(value, limit: int = 12) -> list[str]:
    return [str(v).strip() for v in (value or []) if str(v).strip()][:limit] if isinstance(value, list) else []


async def summarize(segs: list[Seg], llm: LLM, progress: Callable[[str, int, int], None] | None = None) -> Summary:
    pieces = chunks(segs)
    done = 0
    sem = asyncio.Semaphore(PARALLEL)

    async def one(piece: list[Seg]) -> dict:
        nonlocal done
        lines = [f"[{s.t:%H:%M}] ({'EN' if s.mode == 'en-vi' else 'VI'}) {s.source}" for s in piece]
        async with sem:
            try:
                d = await llm.json(MAP_SYSTEM, "\n".join(lines), max_tokens=1500)
            except RuntimeError as e:
                log.warning("Summary of %s–%s failed: %s", piece[0].t, piece[-1].t, e)
                d = {}
        done += 1
        if progress:
            progress("Đang tóm tắt từng đoạn", done, len(pieces))
        return {"start": f"{piece[0].t:%H:%M}", "end": f"{piece[-1].t:%H:%M}", "topic": str(d.get("topic", "")),
                "speaker": str(d.get("speaker", "")), "points": _strs(d.get("points"), 8)}

    parts = await asyncio.gather(*(one(p) for p in pieces))
    parts = [p for p in parts if p["points"]]
    if progress:
        progress("Đang viết tóm tắt cả ngày", len(pieces), len(pieces))
    if not parts:
        return Summary(model=llm.model, cost_usd=llm.cost_usd)
    user = "\n\n".join(
        f"Đoạn {i + 1} [{p['start']}–{p['end']}] Chủ đề: {p['topic']}"
        + (f" · Diễn giả: {p['speaker']}" if p["speaker"] else "")
        + "\n" + "\n".join(f"- {x}" for x in p["points"]) for i, p in enumerate(parts))
    fallback = {"sections": [{"pieces": [i + 1], "title": p["topic"], "speaker": p["speaker"], "points": p["points"]}
                             for i, p in enumerate(parts)]}
    try:
        d = await llm.json(REDUCE_SYSTEM, user, max_tokens=12000)
    except RuntimeError as e:
        log.warning("Day summary failed (%s); showing the piece summaries instead", e)
        d = fallback
    sections = []
    used: set[int] = set()  # each piece belongs to one section only, so time ranges never overlap
    for sec in d.get("sections") or []:
        if not isinstance(sec, dict) or not _strs(sec.get("points")):
            continue
        # Times come from the pieces themselves, never from the model's text.
        idx = sorted({int(n) - 1 for n in sec.get("pieces") or []
                      if str(n).isdigit() and 0 < int(n) <= len(parts)} - used)
        used.update(idx)
        if not idx:
            continue
        sections.append({"start": parts[idx[0]]["start"], "end": parts[idx[-1]]["end"],
                         "title": str(sec.get("title", "")).strip(), "speaker": str(sec.get("speaker", "")).strip(),
                         "points": _strs(sec.get("points"), 8)})
    sections.sort(key=lambda s: s["start"])
    return Summary(title=str(d.get("title", "")).strip(), overview=str(d.get("overview", "")).strip(),
                   takeaways=_strs(d.get("takeaways"), 12), sections=sections, model=llm.model, cost_usd=llm.cost_usd)


# ---------- the page ----------

def _blocks(segs: list[Seg]) -> list[list[Seg]]:
    """Paragraphs for reading: a new one after a pause of 20 s, a change of speaker language, or 6 phrases."""
    out: list[list[Seg]] = []
    for s in segs:
        if out and (s.t - out[-1][-1].t).total_seconds() <= 20 and s.mode == out[-1][-1].mode and len(out[-1]) < 6:
            out[-1].append(s)
        else:
            out.append([s])
    return out


def _anchor(hhmm: str, blocks: list[list[Seg]]) -> str:
    """Id of the first paragraph at or after HH:MM, for 'read the full text' links."""
    for b in blocks:
        if f"{b[0].t:%H:%M}" >= hhmm:
            return f"t{b[0].t:%H%M%S}"
    return ""


def render_html(date: str, segs: list[Seg], summary: Summary | None, title: str = "") -> str:
    e = html.escape
    blocks = _blocks(segs)
    day = datetime.strptime(date, "%Y-%m-%d")
    title = title or (summary.title if summary and summary.title else "") or f"Hội thảo ngày {day:%d/%m/%Y}"
    words = sum(len(s.source.split()) for s in segs)
    span = f"{segs[0].t:%H:%M} – {segs[-1].t:%H:%M}" if segs else ""

    parts: list[str] = []
    if summary and (summary.overview or summary.sections):
        parts.append('<section class="card" id="summary"><h2>Tóm tắt nhanh</h2>')
        if summary.overview:
            parts.append(f"<p class='overview'>{e(summary.overview)}</p>")
        if summary.takeaways:
            parts.append("<h3>Điểm mấu chốt</h3><ol class='takeaways'>"
                         + "".join(f"<li>{e(x)}</li>" for x in summary.takeaways) + "</ol>")
        parts.append("</section>")
        if summary.sections:
            parts.append('<section id="sections"><h2 class="sec-title">Nội dung theo từng phần</h2>')
            for sec in summary.sections:
                a = _anchor(sec["start"], blocks)
                link = f"<a class='jump' href='#{a}'>Đọc toàn văn từ {e(sec['start'])} →</a>" if a else ""
                speaker = f"<div class='speaker'>{e(sec['speaker'])}</div>" if sec["speaker"] else ""
                parts.append(
                    f"<article class='card part'><div class='when'>{e(sec['start'])} – {e(sec['end'])}</div>"
                    f"<h3>{e(sec['title'] or 'Phần trình bày')}</h3>{speaker}<ul>"
                    + "".join(f"<li>{e(p)}</li>" for p in sec["points"]) + f"</ul>{link}</article>")
            parts.append("</section>")
    elif summary is not None:
        parts.append("<section class='card'><p class='muted'>Chưa tạo được tóm tắt. Toàn văn ở bên dưới.</p></section>")

    body = []
    for b in blocks:
        vi = " ".join(s.vi for s in b if s.vi)
        en = " ".join(s.en for s in b if s.en)
        lang = "EN" if b[0].mode == "en-vi" else "VI"
        body.append(f"<div class='blk' id='t{b[0].t:%H%M%S}'><div class='bt'>{b[0].t:%H:%M:%S}"
                    f"<span class='lg'>{lang}</span></div><p class='vi'>{e(vi)}</p><p class='en'>{e(en)}</p></div>")

    note = (f"Tóm tắt viết tự động bằng AI ({e(summary.model)}) từ lời diễn giả, có thể có sai sót: "
            "đối chiếu với toàn văn trước khi trích dẫn." if summary and summary.sections else "")
    return PAGE.format(
        title=e(title), date=f"{day:%d/%m/%Y}", span=e(span), count=f"{len(segs):,}".replace(",", "."),
        words=f"{words:,}".replace(",", "."), summary="\n".join(parts), transcript="\n".join(body), note=note,
        generated=f"{datetime.now():%H:%M %d/%m/%Y}")


async def build_brief(settings, date: str, title: str = "", with_summary: bool = True,
                      progress: Callable[[str, int, int], None] | None = None,
                      start: str = "", end: str = "") -> tuple[Path, Summary | None]:
    """Writes transcripts/brief_<date>.html (+ brief_<date>.json with the summary). Returns the page's path."""
    out_dir: Path = settings.transcripts_dir
    segs = load_day(out_dir, date, start, end)
    if not segs:
        raise ValueError(f"Không có bản ghi nào cho ngày {date}")
    summary = None
    if with_summary:
        summary = await summarize(segs, LLM(settings), progress)
        (out_dir / f"brief_{date}.json").write_text(json.dumps(summary.__dict__, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
    path = out_dir / f"brief_{date}.html"
    path.write_text(render_html(date, segs, summary, title), encoding="utf-8")
    return path, summary


PAGE = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · {date}</title>
<style>
  :root {{ --bg:#f6f8fb; --panel:#fff; --text:#0f172a; --muted:#5b6880; --line:#e3e8f0; --accent:#0d9488;
          --soft:rgba(13,148,136,.09); --mark:#fde68a; --fs:1.06rem; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --bg:#0b1220; --panel:#111a2c; --text:#e8edf5; --muted:#93a1b8;
          --line:#1f2a40; --accent:#2dd4bf; --soft:rgba(45,212,191,.1); --mark:#854d0e; }} }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text); font-size:var(--fs); line-height:1.6;
         font-family:"Be Vietnam Pro","Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif; }}
  .wrap {{ max-width:880px; margin:0 auto; padding:24px 18px 60px; }}
  header.hero {{ padding:8px 0 18px; }}
  .kicker {{ color:var(--accent); font-weight:700; font-size:.8rem; letter-spacing:.08em; text-transform:uppercase; }}
  h1 {{ font-size:1.7rem; line-height:1.3; margin:6px 0 10px; letter-spacing:-.01em; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:8px; }}
  .stats span {{ background:var(--panel); border:1px solid var(--line); border-radius:999px; padding:4px 12px; font-size:.85rem; color:var(--muted); }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:18px 20px; margin:14px 0; }}
  h2 {{ font-size:1.15rem; margin:0 0 10px; }} h3 {{ font-size:1.02rem; margin:14px 0 6px; }}
  .sec-title {{ margin:28px 0 4px; }}
  .overview {{ margin:0; }}
  .takeaways li, .part li {{ margin:4px 0; }}
  .part h3 {{ margin-top:4px; }}
  .when {{ color:var(--accent); font-weight:700; font-size:.85rem; font-variant-numeric:tabular-nums; }}
  .speaker {{ color:var(--muted); font-size:.9rem; margin-top:-2px; }}
  .jump {{ display:inline-block; margin-top:6px; color:var(--accent); font-weight:600; font-size:.9rem; text-decoration:none; }}
  .note {{ color:var(--muted); font-size:.82rem; }}
  .muted {{ color:var(--muted); }}
  .bar {{ position:sticky; top:0; z-index:2; background:color-mix(in srgb,var(--bg) 88%,transparent); backdrop-filter:blur(8px);
          display:flex; gap:8px; align-items:center; flex-wrap:wrap; padding:10px 0; border-bottom:1px solid var(--line); margin-top:30px; }}
  .bar h2 {{ margin:0 auto 0 0; }}
  .bar input {{ font:inherit; font-size:.92rem; padding:8px 12px; border-radius:10px; border:1px solid var(--line);
                background:var(--panel); color:var(--text); width:220px; }}
  .bar button {{ font:inherit; font-size:.85rem; padding:7px 12px; border-radius:10px; border:1px solid var(--line);
                 background:var(--panel); color:var(--text); cursor:pointer; font-weight:600; }}
  .bar button.on {{ background:var(--accent); color:#fff; border-color:transparent; }}
  #count {{ color:var(--muted); font-size:.85rem; width:100%; }}
  .blk {{ padding:12px 0; border-bottom:1px solid var(--line); scroll-margin-top:80px; }}
  .blk:target {{ background:var(--soft); border-radius:10px; padding:12px; }}
  .bt {{ font-size:.78rem; color:var(--accent); font-weight:700; font-variant-numeric:tabular-nums; }}
  .lg {{ margin-left:8px; color:var(--muted); font-weight:600; border:1px solid var(--line); border-radius:6px; padding:0 5px; font-size:.7rem; }}
  .blk p {{ margin:4px 0 0; }}
  .blk .en {{ display:none; color:var(--muted); font-size:.92em; }}
  body.show-en .blk .en {{ display:block; }}
  body.en-first .blk .vi {{ display:none; }} body.en-first .blk .en {{ display:block; color:var(--text); font-size:1em; }}
  mark {{ background:var(--mark); color:inherit; border-radius:3px; }}
  .hidden {{ display:none; }}
  footer {{ margin-top:30px; color:var(--muted); font-size:.8rem; text-align:center; }}
  @media print {{ .bar input, .bar button, .jump {{ display:none; }} .bar {{ position:static; }} body {{ background:#fff; color:#000; }}
                  .card {{ break-inside:avoid; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div class="kicker">Biên bản hội thảo · V2T</div>
    <h1>{title}</h1>
    <div class="stats"><span>Ngày {date}</span><span>{span}</span><span>{count} câu</span><span>{words} từ của diễn giả</span></div>
  </header>
  {summary}
  <p class="note">{note}</p>
  <div class="bar">
    <h2>Toàn văn</h2>
    <input id="q" type="search" placeholder="Tìm trong biên bản…" aria-label="Tìm trong biên bản">
    <button id="orig" type="button" title="Hiện lời gốc của diễn giả dưới bản tiếng Việt">Song ngữ</button>
    <button id="english" type="button" title="Đọc bằng tiếng Anh">English</button>
    <button id="print" type="button">In / PDF</button>
    <div id="count"></div>
  </div>
  <div id="transcript">
{transcript}
  </div>
  <footer>Bản ghi do hệ thống V2T tạo tự động từ nhận dạng giọng nói và dịch máy, có thể có sai sót.
    Tài liệu nội bộ dành cho người tham dự. Tạo lúc {generated}.</footer>
</div>
<script>
(() => {{
  const $ = (id) => document.getElementById(id);
  const blocks = [...document.querySelectorAll(".blk")];
  const fold = (t) => t.normalize("NFD").replace(/[\\u0300-\\u036f]/g, "").replace(/đ/g, "d").replace(/Đ/g, "D").toLowerCase();
  const plain = blocks.map((b) => [...b.querySelectorAll("p")].map((p) => p.textContent));
  const keys = plain.map((ps) => fold(ps.join(" ")));
  function mark(p, text, q) {{
    if (!q) {{ p.textContent = text; return; }}
    const f = fold(text); p.textContent = "";
    let i = 0, at;
    while ((at = f.indexOf(q, i)) !== -1) {{
      p.append(text.slice(i, at)); const m = document.createElement("mark"); m.textContent = text.slice(at, at + q.length);
      p.append(m); i = at + q.length;
    }}
    p.append(text.slice(i));
  }}
  let timer;
  $("q").addEventListener("input", () => {{
    clearTimeout(timer);
    timer = setTimeout(() => {{
      const q = fold($("q").value.trim());
      let n = 0;
      blocks.forEach((b, i) => {{
        const hit = !q || keys[i].includes(q);
        b.classList.toggle("hidden", !hit); if (hit && q) n++;
        b.querySelectorAll("p").forEach((p, j) => mark(p, plain[i][j], hit ? q : ""));
      }});
      $("count").textContent = q ? n + " đoạn có từ này" : "";
    }}, 200);
  }});
  $("orig").onclick = () => {{ document.body.classList.toggle("show-en"); $("orig").classList.toggle("on"); }};
  $("english").onclick = () => {{ document.body.classList.toggle("en-first"); $("english").classList.toggle("on"); }};
  $("print").onclick = () => window.print();
}})();
</script>
</body>
</html>
"""
