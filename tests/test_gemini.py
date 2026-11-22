"""Gemini translator against a fake Gemini streaming endpoint (no network, no key)."""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx2 as httpx

from v2t.config import Settings
from v2t.glossary import Term
from v2t.translator import GeminiTranslator, Translator, make_translator

TERMS = [Term(("aneurysm", "aneurysms"), ("phình mạch", "túi phình"))]


def _sse(*chunks: dict) -> bytes:
    return "".join(f"data: {json.dumps(c, ensure_ascii=False)}\r\n\r\n" for c in chunks).encode()


def _translator(handler) -> GeminiTranslator:
    tr = GeminiTranslator("test-key", "gemini-3.5-flash-lite", "MINIMAL", "topic", TERMS)
    tr._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return tr


def test_gemini_streams_text_and_sends_glossary():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("x-goog-api-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=_sse(
            {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "Sửa túi phình "}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "(aneurysm)."}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 800, "candidatesTokenCount": 12, "thoughtsTokenCount": 3}},
        ), headers={"content-type": "text/event-stream"})

    tr = _translator(handler)
    deltas = []

    async def on_delta(t):
        deltas.append(t)

    result = asyncio.run(tr.translate("Repair the aneurysm.", on_delta))
    # The English term in brackets is removed, also while streaming (doctors asked for Vietnamese only).
    assert result.vietnamese == "Sửa túi phình."
    assert "".join(deltas) == "Sửa túi phình."  # thought parts are not shown
    assert result.first_token_ms is not None and result.error is None
    assert result.input_tokens == 800 and result.output_tokens == 15
    assert ":streamGenerateContent" in seen["url"] and "alt=sse" in seen["url"]
    assert seen["key"] == "test-key" and "test-key" not in seen["url"]  # key in a header, never in the URL
    assert "aneurysm" in seen["body"]["systemInstruction"]["parts"][0]["text"]
    assert seen["body"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}


def test_gemini_bad_key_and_retry_on_429():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": {"message": "quota"}})
        return httpx.Response(400, json={"error": {"message": "API key not valid. Please pass a valid API key."}})

    tr = _translator(handler)

    async def on_delta(t):
        pass

    result = asyncio.run(tr.translate("hello", on_delta))
    assert calls["n"] == 2
    assert result.error == "Gemini API key is invalid: check GEMINI_API_KEY"


def test_make_translator_picks_backend():
    s = Settings.from_env()
    s.translator, s.gemini_api_key = "gemini", "k"
    assert isinstance(make_translator(s, TERMS), GeminiTranslator)
    s.translator = "claude"
    t = make_translator(s, TERMS)
    assert type(t) is Translator
