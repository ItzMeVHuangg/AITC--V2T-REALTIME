"""Live speech translation with an LLM: English → Vietnamese or Vietnamese → English.

Streaming, glossary-aware, cached prompt. The provider-specific classes only implement
_translate_raw(); the shared translate() adds the bracket filter and the context history.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from typing import Awaitable, Callable


from .config import MODES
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
- Segments are short pieces of continuous speech, often an incomplete sentence. Translate it as \
it is; do not complete, summarize or add anything.
- The English may contain speech-recognition errors. If a word is obviously a misheard \
medical term (for example "new navigation" for "neuronavigation"), translate the term the \
speaker clearly meant. Do not guess beyond obvious cases.

How to translate:
- Write natural Vietnamese, the way a Vietnamese neurosurgeon would say it to colleagues.
- Use the glossary below exactly for the listed terms.
- Write the Vietnamese term only. Never add the English term in parentheses: write \
"phẫu thuật thần kinh", not "phẫu thuật thần kinh (neurosurgery)".
- Keep numbers, units, drug names, device names, acronyms and people's names as spoken.
- The translation is shown directly after the previous segment's translation, as running text. \
If the NEW segment continues a sentence from the previous segment, translate it as the \
continuation of that sentence: start in lowercase and do not repeat words already translated.
- If the NEW segment stops mid-sentence, stop the translation there too, without adding "…" or "...".
- Output only the Vietnamese translation of the NEW segment: no quotes, no notes, no English \
original, no explanations.

Glossary (English → Vietnamese):
{glossary}
"""

SYSTEM_TEMPLATE_VI_EN = """You are a professional medical interpreter. You translate a live \
Vietnamese medical talk into English text that foreign doctors read on a screen in real time.

Meeting topic: {topic}

How the input works:
- Each request contains one NEW Vietnamese segment from live speech recognition, plus a few \
previous segments and their translations as context.
- Segments are short pieces of continuous speech, often an incomplete sentence. Translate it as \
it is; do not complete, summarize or add anything.
- The Vietnamese may contain speech-recognition errors: wrong or missing tone marks, and \
English medical terms or acronyms written the way they sound (for example "em a ai" for \
"MRI"). If a word is obviously a misheard term, translate the term the speaker clearly meant. \
Do not guess beyond obvious cases.
- Never add a clinical finding, diagnosis, measurement or number that is not in the segment. If \
part of the segment makes no sense, translate the words that are clear and leave the rest out; \
a gap is better than a wrong medical statement.

How to translate:
- Write clear, natural English, the way a native English-speaking neurosurgeon would say it to \
colleagues.
- Use the glossary below exactly for the listed terms.
- Write English only. Never add the Vietnamese original in parentheses.
- Keep numbers, units, drug names, device names, acronyms and people's names as spoken.
- Translate Vietnamese forms of address naturally ("thưa các thầy cô" → "dear colleagues").
- The translation is shown directly after the previous segment's translation, as running text. \
If the NEW segment continues a sentence from the previous segment, translate it as the \
continuation of that sentence: start in lowercase and do not repeat words already translated.
- If the NEW segment stops mid-sentence, stop the translation there too, without adding "…" or "...".
- Output only the English translation of the NEW segment: no quotes, no notes, no Vietnamese \
original, no explanations.

Glossary (Vietnamese → English):
{glossary}
"""

TARGET_LANGUAGE = {"en-vi": "Vietnamese", "vi-en": "English"}
TRANSLATE_TIMEOUT_S = 20.0


def remove_foreign_script(text: str) -> str:
    """Drop letters from scripts that never belong in Vietnamese or English output.

    Small models occasionally emit a stray token in another script ("马会", "કમ"). Latin letters
    (including every Vietnamese letter) and Greek letters (α, β in medicine) are kept, as are
    digits, punctuation and symbols.
    """
    if text.isascii():
        return text
    out = []
    for ch in text:
        if unicodedata.category(ch) in ("Cn", "Co", "Cs"):
            continue  # unassigned / private-use code points: garbage tokens shown as boxes ("não񎟿")
        if ch.isalpha() and not ch.isascii():
            cp = ord(ch)
            # Latin-1, Latin Extended, IPA, Greek (µ, α, β…) and Latin Extended Additional (Vietnamese).
            keep = cp < 0x0400 or 0x1E00 <= cp <= 0x1FFF or unicodedata.name(ch, "").startswith(("LATIN", "GREEK"))
            if not keep:
                continue
        elif unicodedata.category(ch) in ("Mn", "Mc") and not ch.isascii():
            # Combining marks: keep the ones Vietnamese uses (U+0300-U+036F), drop other scripts' vowel signs.
            if not 0x0300 <= ord(ch) <= 0x036F:
                continue
        out.append(ch)
    return "".join(out)


def build_system_text(mode: str, topic: str, terms: list[Term]) -> str:
    template = SYSTEM_TEMPLATE_VI_EN if mode == "vi-en" else SYSTEM_TEMPLATE
    return template.format(topic=topic, glossary=glossary_prompt_block(terms, mode) or "(empty)")


# ---------- removing source-language terms in brackets ----------
# Doctors asked for "phẫu thuật thần kinh", not "phẫu thuật thần kinh (neurosurgery)". The prompt
# says so; this filter catches the cases where the model adds them anyway.

_VI_LETTERS = re.compile(r"[À-ỹđĐ]")
_ENGLISH_ONLY = re.compile(r"[A-Za-z0-9\s.,'’/+&-]+")
PAREN_MAX_CHARS = 60  # longer brackets are real content, not a term
_PARENS = re.compile(r"\s*\(([^()]{1,%d})\)" % PAREN_MAX_CHARS)


def is_source_term(inner: str, mode: str) -> bool:
    """True if the text inside brackets is the speaker's-language original of a term."""
    inner = inner.strip()
    if not inner or inner[0].isdigit():
        return False  # "(5 mm)", "(2019)": keep
    if mode == "vi-en":
        return bool(_VI_LETTERS.search(inner))
    return bool(_ENGLISH_ONLY.fullmatch(inner) and re.search(r"[A-Za-z]{2,}", inner))


def strip_source_terms(text: str, mode: str) -> str:
    out = _PARENS.sub(lambda m: "" if is_source_term(m.group(1), mode) else m.group(0), text)
    if out == text:
        return text
    out = re.sub(r"[ \t]{2,}", " ", out)
    return re.sub(r"\s+([.,;:!?…])", r"\1", out).strip()


class ParenFilter:
    """Streaming version of strip_source_terms: holds back "(…" until ")" decides it."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self._space = ""  # whitespace not sent yet: dropped together with a removed bracket
        self._held = ""  # " (…" while waiting for ")"

    def feed(self, text: str) -> str:
        out: list[str] = []
        for ch in text:
            if not self._held:
                if ch == "(":
                    self._held, self._space = self._space + ch, ""
                elif ch.isspace():
                    self._space += ch
                else:
                    out.append(self._space + ch)
                    self._space = ""
                continue
            if ch == "(":  # a new bracket: release what was held and start again
                out.append(self._held)
                self._held = ch
                continue
            self._held += ch
            if ch == ")":
                inner = self._held[self._held.index("(") + 1:-1]
                if not is_source_term(inner, self.mode):
                    out.append(self._held)
                self._held = ""
            elif len(self._held) > PAREN_MAX_CHARS + 2:
                out.append(self._held)  # too long to be a term: real content
                self._held = ""
        return "".join(out)

    def flush(self) -> str:
        rest, self._space, self._held = self._space + self._held, "", ""
        return rest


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
    vietnamese: str  # the translated text (Vietnamese in en-vi mode, English in vi-en mode)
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
    """Claude translator; also the shared base of the other providers."""

    def __init__(self, model: str, effort: str, topic: str, terms: list[Term], context_segments: int = 3,
                 mode: str = "en-vi") -> None:
        self.model = model
        self.effort = effort
        self.topic = topic
        self.mode = mode
        self.usage = Usage()
        self._init_history(context_segments)
        import anthropic  # loaded only when Claude is used (the SDK takes ~3 s to import)

        self._sdk = anthropic
        self._client = anthropic.AsyncAnthropic(
            max_retries=2,
            timeout=anthropic.Timeout(20.0, read=8.0, connect=5.0),
        )
        self._options = build_request_options(model, effort)
        self.set_glossary(terms)

    # ---------- shared by all providers ----------

    def _init_history(self, context_segments: int) -> None:
        # One context history per direction, so switching speakers never mixes languages.
        self._histories = {m: deque(maxlen=max(0, context_segments)) for m in MODES}

    def _build_system_texts(self, terms: list[Term]) -> None:
        self.terms = terms
        self._system_texts = {m: build_system_text(m, self.topic, terms) for m in MODES}

    def set_glossary(self, terms: list[Term]) -> None:
        self._build_system_texts(terms)
        # 1-hour cache so the prompt stays cached through coffee and lunch breaks.
        self._systems = {m: [{"type": "text", "text": text, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
                         for m, text in self._system_texts.items()}

    def _user_message(self, segment: str, mode: str = "en-vi") -> str:
        lines = []
        history = self._histories[mode]
        if history:
            lines.append("Previous segments (context only, already translated; do not translate again):")
            src, dst = ("VI", "EN") if mode == "vi-en" else ("EN", "VI")
            for source, target in history:
                lines.append(f"{src}: {source}\n{dst}: {target}")
            lines.append("")
        lines.append(f"Translate this NEW segment into {TARGET_LANGUAGE[mode]}:")
        lines.append(f"<segment>{segment}</segment>")
        return "\n".join(lines)

    async def translate(self, segment: str, on_delta: OnDelta, draft: bool = False,
                        mode: str | None = None) -> TranslationResult:
        """Translate one segment in the given direction (default: self.mode).

        draft=True: a provisional translation of unfinished speech (no retries, not added to the
        context history). Speaker's-language terms in brackets are removed, also while streaming.
        """
        mode = mode or self.mode
        filt = ParenFilter(mode)

        async def filtered(text: str) -> None:
            out = filt.feed(remove_foreign_script(text))
            if out:
                await on_delta(out)

        started = time.monotonic()
        try:
            # Hard limit: one stuck request must never hold up the line (or the app) for long.
            result = await asyncio.wait_for(self._translate_raw(segment, filtered, draft, mode),
                                            TRANSLATE_TIMEOUT_S)
        except asyncio.TimeoutError:
            result = self._error(f"Translation timed out after {TRANSLATE_TIMEOUT_S:.0f} s (network?)", started)
        rest = filt.flush()
        if rest:
            await on_delta(rest)
        if result.vietnamese:
            result.vietnamese = strip_source_terms(remove_foreign_script(result.vietnamese).strip(), mode)
        if result.vietnamese and not draft and not result.refused:
            self._histories[mode].append((segment, result.vietnamese))
        return result

    def _error(self, msg: str, started: float) -> TranslationResult:
        log.error(msg)
        return TranslationResult("", error=msg, model=self.model,
                                 latency_ms=int((time.monotonic() - started) * 1000))

    # ---------- Claude ----------

    async def _translate_raw(self, segment: str, on_delta: OnDelta, draft: bool, mode: str) -> TranslationResult:
        started = time.monotonic()
        first_token_ms: int | None = None
        opts = dict(self._options)
        betas = opts.pop("betas", None)
        kwargs = dict(
            model=self.model,
            max_tokens=1024,
            system=self._systems[mode],
            messages=[{"role": "user", "content": self._user_message(segment, mode)}],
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

        return TranslationResult(final_text(message), **meta)


class DemoTranslator(Translator):
    """Offline stand-in for demos without API keys.

    Uses the prepared translations in demo_script.py. Any other English text gets only its
    glossary terms swapped, marked [DEMO]. Vietnamese → English is not simulated.
    """

    def __init__(self, terms: list[Term], context_segments: int = 3, mode: str = "en-vi") -> None:
        self.model = "demo"
        self.effort = "-"
        self.topic = "demo"
        self.mode = mode
        self.usage = Usage()
        self._init_history(context_segments)
        self.terms = terms

    def set_glossary(self, terms: list[Term]) -> None:
        self.terms = terms

    async def _translate_raw(self, segment: str, on_delta: OnDelta, draft: bool, mode: str) -> TranslationResult:
        from .demo_script import DEMO_TRANSLATIONS

        started = time.monotonic()
        out = DEMO_TRANSLATIONS.get(segment.strip()) if mode == "en-vi" else None
        if out is None:
            text = segment
            if mode == "en-vi":
                for t in sorted(self.terms, key=lambda t: -max(len(v) for v in t.en)):
                    for v in t.en:
                        text = re.sub(rf"(?i)(?<!\w){re.escape(v)}(?!\w)", t.main_vi, text)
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
                 context_segments: int = 3, mode: str = "en-vi") -> None:
        import httpx2 as httpx

        self._httpx = httpx
        self.model = model
        self.effort = thinking_level or "default"
        self.topic = topic
        self.mode = mode
        self.usage = Usage()
        self._api_key = api_key
        self._thinking_level = thinking_level
        self._init_history(context_segments)
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(20.0, read=8.0, connect=5.0))
        self.set_glossary(terms)

    def set_glossary(self, terms: list[Term]) -> None:
        self._build_system_texts(terms)

    def _body(self, segment: str, mode: str = "en-vi") -> dict:
        generation: dict = {"maxOutputTokens": 1024}
        if self._thinking_level:
            generation["thinkingConfig"] = {"thinkingLevel": self._thinking_level}
        return {
            "systemInstruction": {"parts": [{"text": self._system_texts[mode]}]},
            "contents": [{"role": "user", "parts": [{"text": self._user_message(segment, mode)}]}],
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

    async def _translate_raw(self, segment: str, on_delta: OnDelta, draft: bool, mode: str) -> TranslationResult:
        httpx = self._httpx
        started = time.monotonic()
        first_token_ms: int | None = None
        parts: list[str] = []
        finish = ""
        blocked = False
        usage: dict = {}
        url = GEMINI_URL.format(model=self.model)
        params = {"alt": "sse"}
        headers = {"x-goog-api-key": self._api_key}  # header, not ?key=: URLs end up in logs and error messages

        attempts = 1 if draft else 3
        for attempt in range(attempts):
            try:
                async with self._http.stream("POST", url, params=params, headers=headers,
                                             json=self._body(segment, mode)) as resp:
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
        return TranslationResult("".join(parts).strip(), **meta)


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
                 context_segments: int = 3, mode: str = "en-vi") -> None:
        import httpx2 as httpx

        self._httpx = httpx
        self.model = model
        self.effort = reasoning_effort or "default"
        self.topic = topic
        self.mode = mode
        self.usage = Usage()
        self._api_key = api_key
        self._reasoning_effort = reasoning_effort
        self._init_history(context_segments)
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(20.0, read=8.0, connect=5.0))
        self.set_glossary(terms)

    def set_glossary(self, terms: list[Term]) -> None:
        self._build_system_texts(terms)

    def _body(self, segment: str, mode: str = "en-vi") -> dict:
        body: dict = {
            "model": self.model,
            "messages": [
                {"role": "developer", "content": self._system_texts[mode]},
                {"role": "user", "content": self._user_message(segment, mode)},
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

    async def _translate_raw(self, segment: str, on_delta: OnDelta, draft: bool, mode: str) -> TranslationResult:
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
                async with self._http.stream("POST", OPENAI_URL, headers=headers,
                                             json=self._body(segment, mode)) as resp:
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
        return TranslationResult("".join(parts).strip(), **meta)


def make_translator(settings, terms: list[Term]) -> Translator:
    """Build the translator chosen by TRANSLATOR in .env."""
    mode = getattr(settings, "mode", "en-vi")
    if settings.translator == "gemini":
        return GeminiTranslator(settings.gemini_api_key, settings.gemini_model, settings.gemini_thinking_level,
                                settings.meeting_topic, terms, settings.context_segments, mode)
    if settings.translator in ("openai", "chatgpt"):
        return OpenAITranslator(settings.openai_api_key, settings.openai_model, settings.openai_reasoning_effort,
                                settings.meeting_topic, terms, settings.context_segments, mode)
    if settings.translator != "claude":
        raise ValueError(f"Unknown TRANSLATOR={settings.translator!r}: use 'claude', 'gemini' or 'openai'")
    return Translator(model=settings.claude_model, effort=settings.claude_effort, topic=settings.meeting_topic,
                      terms=terms, context_segments=settings.context_segments, mode=mode)
