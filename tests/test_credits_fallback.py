"""Credit left per API key, the OpenAI → Deepgram fallback for Vietnamese speech, and Deepgram key-term trimming."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx2 as httpx
from fastapi.testclient import TestClient

from v2t.asr_chunked import ChunkedTranscriber, key_problem
from v2t.credits import BalanceError, CreditTracker
from v2t.pipeline import Pipeline
from v2t.server import create_app


# ---------- OpenAI key problems ----------

def test_key_problem_separates_out_of_credit_from_rate_limit():
    assert key_problem(429, "insufficient_quota") == "out of credit"
    assert key_problem(429, "rate_limit_exceeded") == ""  # temporary: retried, no switch
    assert key_problem(401, "invalid_api_key") != ""
    assert key_problem(500, "") == ""


def test_transcriber_reports_out_of_credit_once_to_fallback():
    calls = []

    def handler(request):
        return httpx.Response(429, json={"error": {"code": "insufficient_quota", "type": "insufficient_quota"}})

    async def on_fatal(reason):
        calls.append(reason)

    async def nop(*_):
        pass

    async def scenario():
        t = ChunkedTranscriber("k", model="gpt-transcribe", language="vi", sample_rate=16000, channels=1,
                               keyterms=[], topic="", max_piece_s=6.0, on_message=nop, on_state=nop,
                               on_fatal=on_fatal)
        import array
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            text = await t._transcribe(client, array.array("h", [0] * 16000))
        return text

    assert asyncio.run(scenario()) == ""
    assert calls == ["out of credit"]


class FakeASR:
    def __init__(self, provider, usd_per_min=0.01):
        self.provider, self.usd_per_min = provider, usd_per_min
        self.audio_seconds, self.dropped_chunks, self.state, self.model = 0.0, 0, "connected", provider
        self.calls = []

    async def pause(self):
        self.calls.append("pause")

    async def resume(self):
        self.calls.append("resume")

    async def set_language(self, model, language, keyterms):
        self.calls.append(("set_language", model, language, tuple(keyterms)))


def _bare_pipeline(mode):
    p = Pipeline.__new__(Pipeline)  # only the fields the fallback and cost code use
    deepgram, openai = FakeASR("deepgram"), FakeASR("openai")
    p.settings = SimpleNamespace(deepgram_model_vi="nova-3", deepgram_model="nova-3-medical",
                                 deepgram_language="en", translator="claude")
    p.demo, p.paused, p.mode = False, False, mode
    p._vi_fallback, p._retired_asrs = "", []
    p._asrs = {"en": deepgram, "vi": openai}
    p.asr = p._asrs["vi" if mode == "vi-en" else "en"]
    p._keyterms_by_lang = {"en": ["craniotomy"], "vi": ["động kinh"]}
    p.keyterms = p._keyterms_by_lang["vi" if mode == "vi-en" else "en"]
    p.translator = SimpleNamespace(usage=SimpleNamespace(cost_usd=0.5))

    async def push():
        pass
    p._push_status = push
    return p, deepgram, openai


def test_fallback_moves_vietnamese_speech_to_deepgram_immediately():
    p, deepgram, openai = _bare_pipeline("vi-en")
    openai.audio_seconds = 120  # 2 min already transcribed by OpenAI
    asyncio.run(p._fallback_vi_to_deepgram("out of credit"))
    assert p.asr is deepgram and p._asrs["vi"] is deepgram
    assert openai.calls == ["pause"]
    assert ("set_language", "nova-3", "vi", ()) in deepgram.calls and "resume" in deepgram.calls
    assert p._vi_fallback == "out of credit"
    assert p.api_usage()["openai"]["spent_usd"] > 0  # what OpenAI already cost is still counted
    asyncio.run(p._fallback_vi_to_deepgram("again"))  # second report: nothing happens
    assert openai.calls == ["pause"]


def test_fallback_in_english_mode_only_prepares_deepgram_for_later():
    p, deepgram, openai = _bare_pipeline("en-vi")
    asyncio.run(p._fallback_vi_to_deepgram("out of credit"))
    assert p.asr is deepgram and p._asrs["vi"] is deepgram
    assert not deepgram.calls  # English stream untouched; set_mode reconnects it in Vietnamese later


# ---------- credit left ----------

def _tracker(usage, uptime=3600.0, balance=(20.0, "usd"), credits=None):
    settings = SimpleNamespace(deepgram_api_key="dg", openai_api_key="", gemini_api_key="",
                               usd_to_vnd=26000, credits_usd=credits or {})
    fetched = []

    async def fetch(key):
        fetched.append(key)
        if isinstance(balance, Exception):
            raise balance
        return balance

    return CreditTracker(settings, lambda: usage, lambda: uptime, fetch_deepgram=fetch), fetched


def test_deepgram_balance_is_live_and_cached():
    usage = {"deepgram": {"roles": ["Speech recognition (EN)"], "spent_usd": 0.5}}
    t, fetched = _tracker(usage)
    row = asyncio.run(t.report())["providers"][0]
    assert row["source"] == "live" and row["remaining_usd"] == 20.0
    assert row["rate_usd_per_hour"] == 0.5 and row["hours_left"] == 40.0
    asyncio.run(t.report())
    assert len(fetched) == 1  # cached
    asyncio.run(t.report(force=True))
    assert len(fetched) == 2


def test_manual_balance_counts_spending_since_it_was_typed():
    usage = {"anthropic": {"roles": ["Translation"], "spent_usd": 1.0}}
    t, _ = _tracker(usage)
    assert asyncio.run(t.report())["providers"][0]["remaining_usd"] is None
    t.set_manual("anthropic", 10.0)
    usage["anthropic"]["spent_usd"] = 1.5
    row = asyncio.run(t.report())["providers"][0]
    assert row["source"] == "manual" and row["remaining_usd"] == 9.5


def test_deepgram_falls_back_to_typed_balance_when_key_cannot_read_billing():
    usage = {"deepgram": {"roles": [], "spent_usd": 0.2}}
    t, _ = _tracker(usage, balance=BalanceError("this key may not read billing"), credits={"deepgram": 5.0})
    row = asyncio.run(t.report())["providers"][0]
    assert row["source"] == "manual" and row["remaining_usd"] == 4.8 and "billing" in row["error"]


class FakePipeline:
    def __init__(self, hub):
        self.settings = SimpleNamespace(deepgram_api_key="", openai_api_key="", gemini_api_key="",
                                        usd_to_vnd=26000, credits_usd={})

    async def start(self):
        pass

    async def stop(self):
        pass

    def api_usage(self):
        return {"openai": {"roles": ["Translation"], "spent_usd": 0.25}}


def test_credit_api_is_local_only_and_accepts_a_balance():
    with TestClient(create_app(FakePipeline, 8000)) as c:
        assert c.get("/api/credits").json()["providers"][0]["provider"] == "openai"
        r = c.post("/api/credits/openai", json={"usd": 3.0}, headers={"Origin": "http://localhost:8000"})
        assert r.status_code == 200 and r.json()["providers"][0]["remaining_usd"] == 3.0
        assert c.post("/api/credits/openai", json={"usd": -1}).status_code == 400
        assert c.post("/api/credits/nope", json={"usd": 1}).status_code == 400
        assert c.post("/api/credits/openai", json={"usd": 1}, headers={"Origin": "http://evil.example"}).status_code == 403
        assert c.get("/api/credits", headers={"Host": "10.0.0.5:8000"}).status_code == 403
