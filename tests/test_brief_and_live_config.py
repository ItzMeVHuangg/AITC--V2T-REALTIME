"""Meeting record (full text + summary), clearing the screens, and switching AI settings while running."""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

import v2t.pipeline as pipeline_mod
from v2t import brief
from v2t.audio import BrowserSource
from v2t.config import Settings, update_env_file
from v2t.hub import Hub
from v2t.server import create_app
from v2t.translator import TranslationResult, Usage

PIN = "135790"
REJECTED = "rejected"  # a test key the fake provider refuses


def _write_session(d: Path, name: str, rows: list[tuple[str, str, str, str]], model: str = "gpt-6-luna") -> None:
    with (d / f"session_{name}.jsonl").open("w", encoding="utf-8") as f:
        for i, (t, mode, src, tr) in enumerate(rows, 1):
            f.write(json.dumps({"id": i, "time": t, "mode": mode, "en": src, "vi": tr, "model": model}) + "\n")


def _meeting(tmp: Path) -> None:
    # A sound check (too short), a demo run, and the meeting itself.
    _write_session(tmp, "2026-11-23_063000", [("2026-11-23T06:30:00", "en-vi", "Hello.", "Xin chào.")])
    _write_session(tmp, "2026-11-23_070000", [("2026-11-23T07:00:00", "en-vi", "Demo line", "Dòng demo")] * 20,
                   model="demo")
    rows = [(f"2026-11-23T08:{i:02d}:00", "en-vi", f"Seizure semiology point {i} <b>.", f"Ý {i} về triệu chứng học cơn.")
            for i in range(30)]
    rows += [(f"2026-11-23T09:{i:02d}:00", "vi-en", f"Phẫu thuật động kinh ý {i}.", f"Epilepsy surgery point {i}.")
             for i in range(10)]
    _write_session(tmp, "2026-11-23_083000", rows)


def test_load_day_skips_sound_checks_and_demo_and_filters_time(tmp_path):
    _meeting(tmp_path)
    segs = brief.load_day(tmp_path, "2026-11-23")
    assert len(segs) == 40 and segs[0].t.hour == 8
    assert segs[-1].vi == "Phẫu thuật động kinh ý 9." and segs[-1].en == "Epilepsy surgery point 9."
    assert len(brief.load_day(tmp_path, "2026-11-23", start="09:00")) == 10
    assert len(brief.load_day(tmp_path, "2026-11-23", end="08:09")) == 10
    with pytest.raises(ValueError):
        brief.load_day(tmp_path, "../etc")
    assert brief.available_dates(tmp_path) == ["2026-11-23"]


def test_page_escapes_text_and_links_sections_to_the_full_text(tmp_path):
    _meeting(tmp_path)
    segs = brief.load_day(tmp_path, "2026-11-23")
    s = brief.Summary(title="Động kinh <script>", overview="Tổng quan", takeaways=["Điểm 1"],
                      sections=[{"start": "09:00", "end": "09:09", "title": "Phẫu thuật", "speaker": "", "points": ["A"]}],
                      model="m")
    page = brief.render_html("2026-11-23", segs, s)
    assert "<script>" not in page.split("<script>\n(() =>")[0].replace("<script>\n", "")  # only our own script tag
    assert "Động kinh &lt;script&gt;" in page and "&lt;b&gt;" in page
    assert "href='#t090000'" in page and "id='t090000'" in page
    assert "Ngày 23/11/2026" in page


def test_summary_times_come_from_pieces_and_never_overlap(tmp_path, monkeypatch):
    _meeting(tmp_path)
    segs = brief.load_day(tmp_path, "2026-11-23")
    monkeypatch.setattr(brief, "CHUNK_CHARS", 400)  # several pieces

    class FakeLLM:
        model, cost_usd = "fake", 0.0

        async def json(self, system, user, max_tokens=0):
            if system == brief.MAP_SYSTEM:
                return {"topic": "Chủ đề", "speaker": "", "points": ["Ý chính"]}
            # The model claims made-up times and puts piece 2 in two sections.
            return {"title": "T", "overview": "O", "takeaways": ["K"],
                    "sections": [{"pieces": [1, 2], "start": "23:00", "title": "A", "points": ["x"]},
                                 {"pieces": [2, 3], "title": "B", "points": ["y"]},
                                 {"pieces": [99], "title": "C", "points": ["z"]}]}

    s = asyncio.run(brief.summarize(segs, FakeLLM()))
    assert [x["title"] for x in s.sections] == ["A", "B"]
    assert s.sections[0]["start"] == "08:00"
    assert s.sections[0]["end"] < s.sections[1]["start"]


def test_parse_json_handles_extra_text():
    assert brief._parse_json('Here: {"a": 1} done') == {"a": 1}
    with pytest.raises(ValueError):
        brief._parse_json("no json")


def test_update_env_file(tmp_path):
    env = tmp_path / ".env"
    assert update_env_file({"A": "1"}, env) is False
    env.write_text("# comment A=x\nA=old\nB=2\n", encoding="utf-8")
    assert update_env_file({"A": "new", "C": "3"}, env)
    assert env.read_text(encoding="utf-8") == "# comment A=x\nA=new\nB=2\nC=3\n"


# ---------- server: record pages, reader code, clearing screens ----------

class FakePipeline:
    def __init__(self, hub, tmp):
        self.hub = hub
        self.settings = Settings.from_env()
        self.settings.transcripts_dir = tmp
        self.cleared = 0

    async def start(self):
        pass

    async def stop(self):
        pass

    async def reset_display(self):
        self.cleared += 1
        await self.hub.reset()

    def status(self):
        return {}


def _client(tmp, reader_code=""):
    holder = {}

    def factory(hub):
        holder["p"] = FakePipeline(hub, tmp)
        return holder["p"]

    return TestClient(create_app(factory, 8000, control_pin=PIN, allowed_origins=[], public_url="",
                                 reader_code=reader_code)), holder


def test_record_made_from_control_page_and_read_by_doctors(tmp_path):
    _meeting(tmp_path)
    c, _ = _client(tmp_path)
    with c:
        assert c.post("/api/brief?date=2026-11-23&summary=false").status_code == 401
        assert c.post("/api/brief?date=2026-11-24&summary=false", headers={"X-Control-Pin": PIN}).status_code == 404
        r = c.post("/api/brief?date=2026-11-23&summary=false&start=08:30", headers={"X-Control-Pin": PIN})
        assert r.status_code == 200
        for _ in range(50):
            st = c.get("/api/brief", headers={"X-Control-Pin": PIN}).json()
            if not st["running"]:
                break
            asyncio.run(asyncio.sleep(0.05))
        assert st["ready"] == ["2026-11-23"] and not st["error"]
        page = c.get("/brief/2026-11-23")
        assert page.status_code == 200 and "Phẫu thuật động kinh ý 9." in page.text
        assert "Seizure semiology point 0" not in page.text  # before 08:30
        assert "2026-11-23" in c.get("/brief").text
        assert "attachment" in c.get("/brief/2026-11-23?download=1").headers["content-disposition"]
        assert c.get("/brief/../../.env").status_code == 404


def test_reader_code_protects_records(tmp_path):
    _meeting(tmp_path)
    (tmp_path / "brief_2026-11-23.html").write_text("<p>record</p>", encoding="utf-8")
    c, _ = _client(tmp_path, reader_code="hoithao23")
    with c:
        r = c.get("/brief/2026-11-23")
        assert r.status_code == 401 and "record" not in r.text
        assert c.get("/brief/2026-11-23?code=wrong").status_code == 401
        r = c.get("/brief/2026-11-23?code=hoithao23", follow_redirects=False)
        assert r.status_code == 303
        assert "record" in c.get("/brief/2026-11-23").text  # cookie kept


def test_reset_clears_every_display(tmp_path):
    c, holder = _client(tmp_path)
    with c:
        hub = holder["p"].hub
        asyncio.run(hub.segment_start(1, "Hello", mode="en-vi"))
        with c.websocket_connect("/ws") as ws:
            assert len(json.loads(ws.receive_text())["segments"]) == 1
            assert c.post("/api/reset-display").status_code == 401
            assert c.post("/api/reset-display", headers={"X-Control-Pin": PIN}).status_code == 200
            assert json.loads(ws.receive_text()) == {"type": "reset"}
        with c.websocket_connect("/ws") as ws:  # a page opened later starts empty too
            assert json.loads(ws.receive_text())["segments"] == []


# ---------- switching translator / model / keys while running ----------

class FakeTranslator:
    def __init__(self, provider, model, fail=False):
        self.provider, self.model, self.fail = provider, model, fail
        self.usage = Usage()
        self._histories = {"en-vi": [], "vi-en": []}
        self.mode = "en-vi"
        self.effort = ""
        self.calls = []

    async def translate(self, segment, on_delta, draft=False, mode=None):
        self.calls.append(mode)
        if self.fail:
            return TranslationResult("", error="key rejected")
        return TranslationResult("Chào buổi sáng mọi người.", latency_ms=500)

    def set_glossary(self, terms):
        pass


def _pipeline(monkeypatch, made, tmp, vi_en=("openai", "gpt-6-luna")):
    def fake_make(settings, terms):
        model = {"openai": settings.openai_model, "gemini": settings.gemini_model}.get(settings.translator,
                                                                                       settings.claude_model)
        t = FakeTranslator(settings.translator, model, fail=settings.openai_api_key.startswith(REJECTED))
        made.append(t)
        return t

    monkeypatch.setattr(pipeline_mod, "make_translator", fake_make)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test-key-0000")
    s = Settings.from_env()
    s.translator, s.claude_model, s.openai_model = "claude", "claude-sonnet-5-5", "gpt-6-luna"
    s.openai_api_key, s.deepgram_api_key, s.vi_asr, s.vi_asr_api_key = "old-key-aaaa1111", "dg", "deepgram", ""
    s.translator_vi_en, s.model_vi_en = vi_en
    s.transcripts_dir = tmp  # never write test sessions next to real meeting transcripts
    return pipeline_mod.Pipeline(s, Hub(), source=BrowserSource())


def test_vietnamese_speakers_use_their_own_gpt_translator(monkeypatch, tmp_path):
    made = []
    p = _pipeline(monkeypatch, made, tmp_path, vi_en=("openai", "gpt-6.2-astra"))
    assert p._tr("en-vi").model == "claude-sonnet-5-5" and p._tr("vi-en").model == "gpt-6.2-astra"
    cfg = p.ai_config()["translation"]
    assert cfg == {"en-vi": {"provider": "claude", "model": "claude-sonnet-5-5"},
                   "vi-en": {"provider": "openai", "model": "gpt-6.2-astra"}}
    p._tr("en-vi").usage.cost_usd, p._tr("vi-en").usage.cost_usd = 0.4, 0.1
    assert abs(p.status()["cost_usd"]["translation"] - 0.5) < 1e-3
    usage = p.api_usage()
    assert abs(usage["anthropic"]["spent_usd"] - 0.4) < 1e-9 and abs(usage["openai"]["spent_usd"] - 0.1) < 1e-9


def test_switch_one_direction_keeps_context_and_cost(monkeypatch, tmp_path):
    made = []
    p = _pipeline(monkeypatch, made, tmp_path)
    en_vi, vi_en = p._tr("en-vi"), p._tr("vi-en")
    vi_en.usage.cost_usd = 0.5
    vi_en._histories["vi-en"].append(("a", "b"))
    out = asyncio.run(p.apply_translation({"vi-en": {"provider": "openai", "model": "gpt-6.1-terra"}}))
    assert p._tr("en-vi") is en_vi  # untouched direction stays as it was
    assert p._tr("vi-en").model == "gpt-6.1-terra" and list(p._tr("vi-en")._histories["vi-en"]) == [("a", "b")]
    assert out["test"]["vi-en"]["sample"] and "en-vi" not in out["test"]
    assert p.settings.translator_vi_en == "openai" and p.settings.model_vi_en == "gpt-6.1-terra"
    p._tr("vi-en").usage.cost_usd = 0.2
    assert abs(p.api_usage()["openai"]["spent_usd"] - 0.7) < 1e-9  # the replaced translator still counts


def test_bad_key_changes_nothing(monkeypatch, tmp_path):
    made = []
    p = _pipeline(monkeypatch, made, tmp_path)
    before = (p._tr("en-vi"), p._tr("vi-en"))
    with pytest.raises(ValueError, match="nothing was changed"):
        asyncio.run(p.apply_translation(None, {"openai": REJECTED + "-1"}))
    assert (p._tr("en-vi"), p._tr("vi-en")) == before and p.settings.openai_api_key == "old-key-aaaa1111"


def test_keys_are_never_sent_back_whole(monkeypatch, tmp_path):
    made = []
    p = _pipeline(monkeypatch, made, tmp_path)
    asyncio.run(p.apply_translation({"en-vi": {"provider": "gemini", "model": "gemini-3.6-flash"}},
                                    {"gemini": "gem-key-99998888"}))
    cfg = p.ai_config()
    assert cfg["translation"]["en-vi"] == {"provider": "gemini", "model": "gemini-3.6-flash"}
    assert cfg["keys"]["gemini"] == "…8888" and "gem-key" not in json.dumps(cfg)


class FakeChunked:
    provider = "openai"

    def __init__(self, api_key, *, model, **kw):
        self.api_key, self.model, self.state, self.paused = api_key, model, "connected", False
        self.audio_seconds, self.dropped_chunks = 0.0, 0

    async def run(self):
        await asyncio.sleep(0)

    async def pause(self):
        self.paused = True

    async def resume(self):
        self.paused = False

    async def stop(self):
        pass


def test_speech_switches_vietnamese_engine_both_ways(monkeypatch, tmp_path):
    made = []
    p = _pipeline(monkeypatch, made, tmp_path)
    monkeypatch.setattr(pipeline_mod, "ChunkedTranscriber", FakeChunked)

    async def ok_key(key):
        pass

    async def calls(*a, **k):
        pass

    monkeypatch.setattr(pipeline_mod, "check_openai_key", ok_key)
    deepgram = p._asrs["en"]
    monkeypatch.setattr(deepgram, "set_language", calls)
    monkeypatch.setattr(deepgram, "pause", calls)

    async def run():
        p._tasks = []
        assert p.ai_config()["speech"]["vi_engine"] == "deepgram"
        cfg = await p.apply_speech(None, "openai", "gpt-transcribe", {"openai_asr": "sk-asr-key-1234"})
        assert cfg["speech"]["vi_engine"] == "openai" and cfg["keys"]["openai_asr"] == "…1234"
        assert isinstance(p._asrs["vi"], FakeChunked) and p._asrs["vi"].api_key == "sk-asr-key-1234"
        assert p.settings.openai_api_key == "old-key-aaaa1111"  # the translation key is a separate setting
        cfg = await p.apply_speech(None, "deepgram", "nova-3", None)
        assert cfg["speech"]["vi_engine"] == "deepgram" and p._asrs["vi"] is deepgram
        for t in p._tasks:
            await t

    asyncio.run(run())


def test_web_endpoints_for_both_parts(tmp_path):
    class P(FakePipeline):
        def ai_config(self):
            return {"demo": False}

        async def apply_translation(self, choice, keys):
            self.got = (choice, keys)
            return {"translation": choice}

        async def apply_speech(self, en_model, vi_engine, vi_model, keys):
            self.speech = (en_model, vi_engine, vi_model, keys)
            return {"speech": vi_engine}

    holder = {}

    def factory(hub):
        holder["p"] = P(hub, tmp_path)
        return holder["p"]

    c = TestClient(create_app(factory, 8000, control_pin=PIN, allowed_origins=[], public_url="", reader_code=""))
    h = {"X-Control-Pin": PIN}
    with c:
        assert c.post("/api/ai-config/translation", json={}).status_code == 401
        r = c.post("/api/ai-config/translation", headers=h,
                   json={"vi-en": {"provider": "openai", "model": "gpt-6.2-astra"}, "keys": {"anthropic": "x"}})
        assert r.status_code == 200
        assert holder["p"].got == ({"vi-en": {"provider": "openai", "model": "gpt-6.2-astra"}}, {"anthropic": "x"})
        assert c.post("/api/ai-config/translation", headers=h,
                      json={"en-vi": {"provider": "openai", "model": "bad name; rm"}}).status_code == 422
        r = c.post("/api/ai-config/speech", headers=h, json={"vi_engine": "openai", "keys": {"openai_asr": "k"}})
        assert r.status_code == 200 and holder["p"].speech == ("", "openai", "", {"openai_asr": "k"})
