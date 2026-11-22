"""OpenAI (ChatGPT) translator against a fake streaming endpoint (no network, no key)."""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx2 as httpx

from v2t.config import Settings
from v2t.glossary import Term
from v2t.translator import OpenAITranslator, make_translator

TERMS = [Term(("aneurysm", "aneurysms"), ("phình mạch", "túi phình"))]


def _sse(*chunks) -> bytes:
    lines = [f"data: {c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks]
    return "".join(lines).encode()


def _translator(handler) -> OpenAITranslator:
    tr = OpenAITranslator("sk-test", "gpt-6-luna", "none", "topic", TERMS)
    tr._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return tr


def test_openai_streams_text_and_sends_glossary():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=_sse(
            {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "Sửa túi phình "}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "(aneurysm)."}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 800, "completion_tokens": 12,
                                      "prompt_tokens_details": {"cached_tokens": 600}}},
            "[DONE]",
        ), headers={"content-type": "text/event-stream"})

    tr = _translator(handler)
    deltas = []

    async def on_delta(t):
        deltas.append(t)

    result = asyncio.run(tr.translate("Repair the aneurysm.", on_delta))
    # The English term in brackets is removed, also while streaming (doctors asked for Vietnamese only).
    assert result.vietnamese == "Sửa túi phình."
    assert "".join(deltas) == "Sửa túi phình."
    assert result.error is None and result.first_token_ms is not None
    assert result.input_tokens == 200 and result.cache_read_tokens == 600 and result.output_tokens == 12
    assert result.cost_usd > 0
    assert seen["auth"] == "Bearer sk-test"
    body = seen["body"]
    assert body["model"] == "gpt-6-luna" and body["stream"] is True
    assert body["reasoning_effort"] == "none" and body["stream_options"] == {"include_usage": True}
    assert body["messages"][0]["role"] == "developer" and "aneurysm" in body["messages"][0]["content"]


def test_openai_errors():
    def no_credit(request):
        return httpx.Response(429, json={"error": {"message": "You exceeded your current quota, check billing."}})

    def bad_key(request):
        return httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})

    async def on_delta(t):
        pass

    r1 = asyncio.run(_translator(no_credit).translate("hello", on_delta))
    assert r1.error == "OpenAI account has no credit: add billing at platform.openai.com"
    r2 = asyncio.run(_translator(bad_key).translate("hello", on_delta))
    assert r2.error == "OpenAI API key is invalid: check OPENAI_API_KEY"


def test_make_translator_openai():
    s = Settings.from_env()
    s.translator, s.openai_api_key = "openai", "sk-x"
    assert isinstance(make_translator(s, TERMS), OpenAITranslator)
    s.translator = "chatgpt"
    assert isinstance(make_translator(s, TERMS), OpenAITranslator)
