"""English → Vietnamese translation with Claude (streaming, glossary-aware, cached prompt)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Awaitable, Callable


from .glossary import Term, glossary_prompt_block

log = logging.getLogger(__name__)

OnDelta = Callable[[str], Awaitable[None]]

# Approximate USD prices per million tokens, used only for the cost estimate on the
# control page. Check https://www.anthropic.com/pricing for current prices.
# (input, output, cache_read, cache_write_1h)
PRICES_PER_MTOK: dict[str, tuple[float, float, float, float]] = {
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 4.00),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.20),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 8.00),
    # OpenAI: cached input assumed at 10% of the input price (check https://openai.com/api/pricing)
    "gpt-6-luna": (0.10, 0.50, 0.01, 0.0),
    "gpt-6.1-terra": (1.00, 5.00, 0.10, 0.0),
}

# Models that accept the server-side refusal fallback (beta).
FALLBACK_MODELS = ("claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2", "claude-fable-5-1")
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_TEMPLATE = """You are a professional medical interpreter. You translate a live English \
medical talk into Vietnamese text that Vietnamese doctors read on a screen in real time.

Meeting topic: {topic}

How the input works:
- Each request contains one NEW English segment from live speech recognition, plus a few \
previous segments and their translations as context.
- The segment may be an incomplete sentence. Translate it as it is; do not complete, \
summarize or add anything.
- The English may contain speech-recognition errors. If a word is obviously a misheard \
medical term (for example "new navigation" for "neuronavigation"), translate the term the \
speaker clearly meant. Do not guess beyond obvious cases.

How to translate:
- Write natural Vietnamese, the way a Vietnamese neurosurgeon would say it to colleagues.
- Use the glossary below exactly for the listed terms.
- For important medical terms, put the English term in parentheses after the Vietnamese the \
first time it appears in a segment, e.g. "phình mạch (aneurysm)".
- Keep numbers, units, drug names, device names, acronyms and people's names as spoken.
- The translation is shown directly after the previous segment's translation, as running text. \
If the NEW segment continues a sentence from the previous segment, translate it as the \
continuation of that sentence: start in lowercase and do not repeat words already translated.
- Output only the Vietnamese translation of the NEW segment: no quotes, no notes, no English \
original, no explanations.

Glossary (English → Vietnamese):
{glossary}
"""


@dataclass
class Usage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, model: str, u: object) -> None:
        inp = getattr(u, "input_tokens", 0) or 0
        out = getattr(u, "output_tokens", 0) or 0
        cr = getattr(u, "cache_read_input_tokens", 0) or 0
        cw = getattr(u, "cache_creation_input_tokens", 0) or 0
        self.requests += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.cache_read_tokens += cr
        self.cache_write_tokens += cw
        price = PRICES_PER_MTOK.get(model)
        if price:
            p_in, p_out, p_cr, p_cw = price
            self.cost_usd += (inp * p_in + out * p_out + cr * p_cr + cw * p_cw) / 1_000_000


@dataclass
class TranslationResult:
    vietnamese: str
    refused: bool = False
    error: str | None = None
    model: str = ""
    latency_ms: int = 0
    first_token_ms: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0


def build_request_options(model: str, effort: str) -> dict:
    """Model-specific options, chosen for the lowest latency on short translations."""
    opts: dict = {"output_config": {"effort": effort}}
    if model.startswith("claude-sonnet-5-5"):
        # Thinking off: plain translation doesn't benefit from it and it adds delay.
        opts["thinking"] = {"type": "between_tools"}
    elif model.startswith("claude-haiku-5-5"):
        opts["thinking"] = {"type": "disabled"}
    # Other models (Opus 5.5, Fable): leave thinking at its default (adaptive).
    if model.startswith(FALLBACK_MODELS):
        opts["betas"] = [FALLBACK_BETA]
        opts["fallbacks"] = "default"
    return opts


def final_text(message: object) -> str:
    """Text of the final message; if a fallback model took over, only its part."""
    parts: list[str] = []
    for block in getattr(message, "content", []) or []:
        btype = getattr(block, "type", "")
        if btype == "fallback":
            parts = []  # text before the switch came from the model that declined
        elif btype == "text":
            parts.append(block.text)
    return "".join(parts).strip()


class Translator:
    def __init__(self, model: str, effort: str, topic: str, terms: list[Term], context_segments: int = 3) -> None:
        self.model = model
        self.effort = effort
        self.topic = topic
        self.usage = Usage()
        self._history: deque[tuple[str, str]] = deque(maxlen=max(0, context_segments))
        import anthropic  # loaded only when Claude is used (the SDK takes ~3 s to import)

        self._sdk = anthropic
        self._client = anthropic.AsyncAnthropic(
            max_retries=2,
            timeout=anthropic.Timeout(20.0, read=8.0, connect=5.0),
        )
        self._options = build_request_options(model, effort)
        self.set_glossary(terms)

    def set_glossary(self, terms: list[Term]) -> None:
        self.terms = terms
        text = SYSTEM_TEMPLATE.format(topic=self.topic, glossary=glossary_prompt_block(terms) or "(empty)")
        # 1-hour cache so the prompt stays cached through coffee and lunch breaks.
        self._system = [{"type": "text", "text": text, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]

    def _user_message(self, segment: str) -> str:
        lines = []
        if self._history:
            lines.append("Previous segments (context only, already translated; do not translate again):")
            for en, vi in self._history:
                lines.append(f"EN: {en}\nVI: {vi}")
            lines.append("")
        lines.append("Translate this NEW segment into Vietnamese:")
        lines.append(f"<segment>{segment}</segment>")
        return "\n".join(lines)

    async def translate(self, segment: str, on_delta: OnDelta, draft: bool = False) -> TranslationResult:
        """Translate one segment. draft=True: a provisional translation of unfinished speech
        (no retries, not added to the context history)."""
        started = time.monotonic()
        first_token_ms: int | None = None
        opts = dict(self._options)
        betas = opts.pop("betas", None)
        kwargs = dict(
            model=self.model,
            max_tokens=1024,
            system=self._system,
            messages=[{"role": "user", "content": self._user_message(segment)}],
            **opts,
        )
        client = self._client.with_options(max_retries=0) if draft else self._client
        anthropic = self._sdk
        try:
            if betas:
                stream_cm = client.beta.messages.stream(betas=betas, **kwargs)
            else:
                stream_cm = client.messages.stream(**kwargs)
            async with stream_cm as stream:
                async for text in stream.text_stream:
                    if first_token_ms is None:
                        first_token_ms = int((time.monotonic() - started) * 1000)
                    await on_delta(text)
                message = await stream.get_final_message()
        except anthropic.AuthenticationError:
            return self._error("Anthropic API key is invalid or missing", started)
        except anthropic.PermissionDeniedError as e:
            return self._error(f"Anthropic permission denied: {e.message}", started)
        except anthropic.BadRequestError as e:
            return self._error(f"Bad request: {e.message}", started)
        except anthropic.RateLimitError:
            return self._error("Rate limited by Anthropic API", started)
        except anthropic.APIStatusError as e:
            return self._error(f"Anthropic API error {e.status_code}", started)
        except anthropic.APIConnectionError:
            return self._error("Network error calling Anthropic API", started)
        except TypeError as e:
            if "authentication" not in str(e).lower():
                raise
            return self._error("No Anthropic credentials: set ANTHROPIC_API_KEY in .env", started)
        except asyncio.CancelledError:
            raise

        cost_before = self.usage.cost_usd
        self.usage.add(self.model, message.usage)
        u = message.usage
        meta = dict(
            model=message.model,
            latency_ms=int((time.monotonic() - started) * 1000),
            first_token_ms=first_token_ms,
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
            cost_usd=self.usage.cost_usd - cost_before,
        )

        if message.stop_reason == "refusal":
            category = getattr(getattr(message, "stop_details", None), "category", None)
            log.warning("Translation declined (category=%s) for segment: %s", category, segment)
            return TranslationResult("", refused=True, **meta)

        vietnamese = final_text(message)
        if vietnamese and not draft:
            self._history.append((segment, vietnamese))
        return TranslationResult(vietnamese, **meta)

    def _error(self, msg: str, started: float) -> TranslationResult:
        log.error(msg)
        return TranslationResult("", error=msg, model=self.model,
                                 latency_ms=int((time.monotonic() - started) * 1000))


class DemoTranslator(Translator):
    """Offline stand-in for demos without API keys.

    Uses the prepared translations in demo_script.py. Any other text gets only its glossary
    terms swapped, marked [DEMO].
    """

    def __init__(self, terms: list[Term], context_segments: int = 3) -> None:
        self.model = "demo"
        self.effort = "-"
        self.topic = "demo"
        self.usage = Usage()
        self._history = deque(maxlen=context_segments)
        self.terms = terms

    def set_glossary(self, terms: list[Term]) -> None:
        self.terms = terms

    async def translate(self, segment: str, on_delta: OnDelta, draft: bool = False) -> TranslationResult:
        import re

        from .demo_script import DEMO_TRANSLATIONS

        started = time.monotonic()
        out = DEMO_TRANSLATIONS.get(segment.strip())
        if out is None:
            text = segment
            for t in sorted(self.terms, key=lambda t: -max(len(v) for v in t.en)):
                for v in t.en:
                    text = re.sub(rf"(?i)(?<!\w){re.escape(v)}(?!\w)", f"{t.main_vi} ({v})", text)
            out = f"[DEMO] {text}"
        await asyncio.sleep(0.6)  # similar to the real first-word delay
        first_token_ms = int((time.monotonic() - started) * 1000)
        words = out.split(" ")
        for i, word in enumerate(words):
            await on_delta(word if i == len(words) - 1 else word + " ")
            await asyncio.sleep(0.04)
        return TranslationResult(out, model="demo", latency_ms=int((time.monotonic() - started) * 1000),
                                 first_token_ms=first_token_ms)


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent"
GEMINI_BLOCKED = {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY"}


class GeminiTranslator(Translator):
    """Google Gemini API translator (same prompt, glossary and context as the Claude one).

    Uses the REST streaming endpoint directly, so no extra SDK is needed.
    """

    def __init__(self, api_key: str, model: str, thinking_level: str, topic: str, terms: list[Term],
                 context_segments: int = 3) -> None:
        import httpx2 as httpx

        self._httpx = httpx
        self.model = model
        self.effort = thinking_level or "default"
        self.topic = topic
        self.usage = Usage()
        self._api_key = api_key
        self._thinking_level = thinking_level
        self._history = deque(maxlen=max(0, context_segments))
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(20.0, read=8.0, connect=5.0))
        self.set_glossary(terms)

    def set_glossary(self, terms: list[Term]) -> None:
        self.terms = terms
        self._system_text = SYSTEM_TEMPLATE.format(topic=self.topic,
                                                   glossary=glossary_prompt_block(terms) or "(empty)")

    def _body(self, segment: str) -> dict:
        generation: dict = {"maxOutputTokens": 1024}
        if self._thinking_level:
            generation["thinkingConfig"] = {"thinkingLevel": self._thinking_level}
        return {
            "systemInstruction": {"parts": [{"text": self._system_text}]},
            "contents": [{"role": "user", "parts": [{"text": self._user_message(segment)}]}],
            "generationConfig": generation,
        }

    @staticmethod
    def _error_message(status: int, body: str) -> str:
        detail = ""
        try:
            detail = json.loads(body).get("error", {}).get("message", "")
        except (ValueError, AttributeError):
            pass
        if status in (400, 403) and "key" in detail.lower():
            return "Gemini API key is invalid: check GEMINI_API_KEY"
        if status == 403:
            return f"Gemini permission denied: {detail[:160]}"
        if status == 404:
            return "Gemini model not found: check GEMINI_MODEL"
        if status == 429:
            return "Gemini rate limit or free-tier quota reached"
        return f"Gemini API error {status}: {detail[:160]}"

    async def translate(self, segment: str, on_delta: OnDelta, draft: bool = False) -> TranslationResult:
        httpx = self._httpx
        started = time.monotonic()
        first_token_ms: int | None = None
        parts: list[str] = []
        finish = ""
        blocked = False
        usage: dict = {}
        url = GEMINI_URL.format(model=self.model)
        params = {"alt": "sse", "key": self._api_key}

        attempts = 1 if draft else 3
        for attempt in range(attempts):
            try:
                async with self._http.stream("POST", url, params=params, json=self._body(segment)) as resp:
                    if resp.status_code != 200:
                        body = (await resp.aread()).decode("utf-8", "replace")
                        retryable = resp.status_code == 429 or resp.status_code >= 500
                        if retryable and attempt < attempts - 1:
                            await asyncio.sleep(0.5 * (attempt + 1) ** 2)
                            continue
                        return self._error(self._error_message(resp.status_code, body), started)
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        try:
                            chunk = json.loads(line[5:])
                        except ValueError:
                            continue
                        if (chunk.get("promptFeedback") or {}).get("blockReason"):
                            blocked = True
                        for cand in chunk.get("candidates") or []:
                            for part in (cand.get("content") or {}).get("parts") or []:
                                text = part.get("text")
                                if not text or part.get("thought"):
                                    continue
                                if first_token_ms is None:
                                    first_token_ms = int((time.monotonic() - started) * 1000)
                                parts.append(text)
                                await on_delta(text)
                            finish = cand.get("finishReason") or finish
                        usage = chunk.get("usageMetadata") or usage
                break
            except (httpx.TransportError, httpx.TimeoutException):
                if parts or attempt == attempts - 1:
                    return self._error("Network error calling Gemini API", started)
                await asyncio.sleep(0.5 * (attempt + 1) ** 2)
            except asyncio.CancelledError:
                raise

        prompt = usage.get("promptTokenCount", 0) or 0
        cached = usage.get("cachedContentTokenCount", 0) or 0
        output = (usage.get("candidatesTokenCount", 0) or 0) + (usage.get("thoughtsTokenCount", 0) or 0)
        self.usage.add(self.model, _UsageView(prompt - cached, output, cached))
        meta = dict(model=self.model, latency_ms=int((time.monotonic() - started) * 1000),
                    first_token_ms=first_token_ms, input_tokens=prompt - cached, output_tokens=output,
                    cache_read_tokens=cached, cache_write_tokens=0, cost_usd=0.0)

        if blocked or (finish in GEMINI_BLOCKED and not parts):
            log.warning("Gemini blocked the translation (%s) for segment: %s", finish or "prompt", segment)
            return TranslationResult("", refused=True, **meta)
        vietnamese = "".join(parts).strip()
        if vietnamese and not draft:
            self._history.append((segment, vietnamese))
        return TranslationResult(vietnamese, **meta)


@dataclass
class _UsageView:
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int = 0


OPENAI_URL = "https://api.openai.com/v1/chat/completions"


class OpenAITranslator(Translator):
    """OpenAI (ChatGPT) API translator: same prompt, glossary and context as the others.

    Uses the streaming Chat Completions REST endpoint directly, so no extra SDK is needed.
    """

    def __init__(self, api_key: str, model: str, reasoning_effort: str, topic: str, terms: list[Term],
                 context_segments: int = 3) -> None:
        import httpx2 as httpx

        self._httpx = httpx
        self.model = model
        self.effort = reasoning_effort or "default"
        self.topic = topic
        self.usage = Usage()
        self._api_key = api_key
        self._reasoning_effort = reasoning_effort
        self._history = deque(maxlen=max(0, context_segments))
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(20.0, read=8.0, connect=5.0))
        self.set_glossary(terms)

    def set_glossary(self, terms: list[Term]) -> None:
        self.terms = terms
        self._system_text = SYSTEM_TEMPLATE.format(topic=self.topic,
                                                   glossary=glossary_prompt_block(terms) or "(empty)")

    def _body(self, segment: str) -> dict:
        body: dict = {
            "model": self.model,
            "messages": [
                {"role": "developer", "content": self._system_text},
                {"role": "user", "content": self._user_message(segment)},
            ],
            "max_completion_tokens": 1024,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self._reasoning_effort:
            body["reasoning_effort"] = self._reasoning_effort
        return body

    @staticmethod
    def _error_message(status: int, body: str) -> str:
        detail = ""
        try:
            detail = json.loads(body).get("error", {}).get("message", "")
        except (ValueError, AttributeError):
            pass
        if status == 401:
            return "OpenAI API key is invalid: check OPENAI_API_KEY"
        if status == 404:
            return "OpenAI model not found: check OPENAI_MODEL"
        if status == 429:
            if "quota" in detail.lower() or "billing" in detail.lower():
                return "OpenAI account has no credit: add billing at platform.openai.com"
            return "OpenAI rate limit reached"
        return f"OpenAI API error {status}: {detail[:160]}"

    async def translate(self, segment: str, on_delta: OnDelta, draft: bool = False) -> TranslationResult:
        httpx = self._httpx
        started = time.monotonic()
        first_token_ms: int | None = None
        parts: list[str] = []
        finish = ""
        usage: dict = {}
        headers = {"Authorization": f"Bearer {self._api_key}"}
        attempts = 1 if draft else 3

        for attempt in range(attempts):
            try:
                async with self._http.stream("POST", OPENAI_URL, headers=headers, json=self._body(segment)) as resp:
                    if resp.status_code != 200:
                        body = (await resp.aread()).decode("utf-8", "replace")
                        no_credit = resp.status_code == 429 and "quota" in body.lower()
                        retryable = (resp.status_code == 429 and not no_credit) or resp.status_code >= 500
                        if retryable and attempt < attempts - 1:
                            await asyncio.sleep(0.5 * (attempt + 1) ** 2)
                            continue
                        return self._error(self._error_message(resp.status_code, body), started)
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except ValueError:
                            continue
                        for choice in chunk.get("choices") or []:
                            text = (choice.get("delta") or {}).get("content")
                            if text:
                                if first_token_ms is None:
                                    first_token_ms = int((time.monotonic() - started) * 1000)
                                parts.append(text)
                                await on_delta(text)
                            finish = choice.get("finish_reason") or finish
                        usage = chunk.get("usage") or usage
                break
            except (httpx.TransportError, httpx.TimeoutException):
                if parts or attempt == attempts - 1:
                    return self._error("Network error calling OpenAI API", started)
                await asyncio.sleep(0.5 * (attempt + 1) ** 2)
            except asyncio.CancelledError:
                raise

        prompt = usage.get("prompt_tokens", 0) or 0
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        output = usage.get("completion_tokens", 0) or 0
        cost_before = self.usage.cost_usd
        self.usage.add(self.model, _UsageView(prompt - cached, output, cached))
        meta = dict(model=self.model, latency_ms=int((time.monotonic() - started) * 1000),
                    first_token_ms=first_token_ms, input_tokens=prompt - cached, output_tokens=output,
                    cache_read_tokens=cached, cache_write_tokens=0, cost_usd=self.usage.cost_usd - cost_before)

        if finish == "content_filter" and not parts:
            log.warning("OpenAI filtered the translation for segment: %s", segment)
            return TranslationResult("", refused=True, **meta)
        vietnamese = "".join(parts).strip()
        if vietnamese and not draft:
            self._history.append((segment, vietnamese))
        return TranslationResult(vietnamese, **meta)


def make_translator(settings, terms: list[Term]) -> Translator:
    """Build the translator chosen by TRANSLATOR in .env."""
    if settings.translator == "gemini":
        return GeminiTranslator(settings.gemini_api_key, settings.gemini_model, settings.gemini_thinking_level,
                                settings.meeting_topic, terms, settings.context_segments)
    if settings.translator in ("openai", "chatgpt"):
        return OpenAITranslator(settings.openai_api_key, settings.openai_model, settings.openai_reasoning_effort,
                                settings.meeting_topic, terms, settings.context_segments)
    if settings.translator != "claude":
        raise ValueError(f"Unknown TRANSLATOR={settings.translator!r}: use 'claude', 'gemini' or 'openai'")
    return Translator(model=settings.claude_model, effort=settings.claude_effort, topic=settings.meeting_topic,
                      terms=terms, context_segments=settings.context_segments)
