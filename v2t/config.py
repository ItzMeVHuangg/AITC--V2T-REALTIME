"""Settings loaded from environment variables (and the .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    return int(value) if value else default


def _str(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _credits() -> dict[str, float]:
    """Starting balance (USD) per API key, from DEEPGRAM_CREDIT_USD, ANTHROPIC_CREDIT_USD, ... (empty = unknown)."""
    out: dict[str, float] = {}
    for provider in ("deepgram", "anthropic", "openai", "gemini"):
        value = os.getenv(f"{provider.upper()}_CREDIT_USD", "").strip()
        if value:
            out[provider] = float(value)
    return out


def _path(name: str, default: str) -> Path:
    p = Path(_str(name, default))
    return p if p.is_absolute() else ROOT / p


ENV_FILE = ROOT / ".env"


def update_env_file(updates: dict[str, str], path: Path = ENV_FILE) -> bool:
    """Write NAME=value lines into .env (replacing existing ones), so the next start uses them too.
    Returns False when there is no .env (e.g. on a web host, where settings live in its dashboard)."""
    if not path.exists():
        return False
    lines = path.read_text(encoding="utf-8").splitlines()
    left = dict(updates)
    for i, line in enumerate(lines):
        name = line.split("=", 1)[0].strip()
        if "=" in line and not line.lstrip().startswith("#") and name in left:
            lines[i] = f"{name}={left.pop(name)}"
    lines += [f"{k}={v}" for k, v in left.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


# Model setting for each translation provider.
MODEL_ATTR = {"openai": "openai_model", "claude": "claude_model", "gemini": "gemini_model"}


def provider_model(settings, provider: str) -> str:
    return getattr(settings, MODEL_ATTR.get(provider, "claude_model"))


# Translation directions. "en-vi": a foreign speaker, Vietnamese text on screen.
# "vi-en": a Vietnamese speaker, English text on screen. Switchable live on the control page.
MODES = ("en-vi", "vi-en")


def _mode(value: str) -> str:
    value = value.lower().replace("_", "-").replace(">", "-")
    if value not in MODES:
        raise ValueError(f"MODE={value!r}: use 'en-vi' (English speaker) or 'vi-en' (Vietnamese speaker)")
    return value


@dataclass
class Settings:
    deepgram_api_key: str
    translator: str  # "claude" or "gemini"
    gemini_api_key: str
    gemini_model: str
    gemini_thinking_level: str
    openai_api_key: str
    openai_model: str
    openai_reasoning_effort: str
    claude_model: str
    claude_effort: str
    meeting_topic: str
    mode: str
    deepgram_model: str
    deepgram_language: str
    deepgram_model_vi: str
    vi_asr: str  # "openai" (gpt-transcribe, accurate) or "deepgram" (streaming, weak on Vietnamese terms)
    vi_asr_model: str
    vi_asr_api_key: str  # OpenAI key for Vietnamese speech recognition (default: OPENAI_API_KEY)
    translator_vi_en: str  # provider for VI → EN (Vietnamese speaker); default OpenAI GPT
    model_vi_en: str
    vi_asr_topic: str
    vi_piece_max_ms: int
    endpointing_ms: int
    utterance_end_ms: int
    max_segment_words: int
    hold_incomplete_ms: int
    max_segment_age_ms: int
    live_draft: bool
    draft_interval_ms: int
    show_english: bool
    display_style: str
    context_segments: int
    glossary_path: Path
    keyterms_path: Path
    transcripts_dir: Path
    host: str
    port: int
    usd_to_vnd: int
    credits_usd: dict[str, float] = field(default_factory=dict)  # balance typed by the operator, per provider

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            deepgram_api_key=_str("DEEPGRAM_API_KEY", ""),
            translator=_str("TRANSLATOR", "claude").lower(),
            gemini_api_key=_str("GEMINI_API_KEY", "") or _str("GOOGLE_API_KEY", ""),
            gemini_model=_str("GEMINI_MODEL", "gemini-3.1-flash-lite"),
            gemini_thinking_level=os.getenv("GEMINI_THINKING_LEVEL", "MINIMAL").strip().upper(),
            openai_api_key=_str("OPENAI_API_KEY", ""),
            openai_model=_str("OPENAI_MODEL", "gpt-6-luna"),
            openai_reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "none").strip().lower(),
            claude_model=_str("CLAUDE_MODEL", "claude-sonnet-5-5"),
            claude_effort=_str("CLAUDE_EFFORT", "low"),
            meeting_topic=_str(
                "MEETING_TOPIC",
                "Neurosurgery lecture (brain, spine, peripheral nerves) for Vietnamese doctors",
            ),
            mode=_mode(_str("MODE", "en-vi")),
            deepgram_model=_str("DEEPGRAM_MODEL", "nova-3-medical"),
            deepgram_language=_str("DEEPGRAM_LANGUAGE", "en"),
            # nova-3-medical is English only; Vietnamese uses the general Nova-3 model.
            deepgram_model_vi=_str("DEEPGRAM_MODEL_VI", "nova-3"),
            vi_asr=_str("VI_ASR", "openai").lower(),
            vi_asr_model=_str("VI_ASR_MODEL", "gpt-transcribe"),
            vi_asr_api_key=_str("VI_ASR_OPENAI_API_KEY", "") or _str("OPENAI_API_KEY", ""),
            translator_vi_en=_str("TRANSLATOR_VI_EN", "openai" if _str("OPENAI_API_KEY", "")
                                  else _str("TRANSLATOR", "claude")).lower(),
            model_vi_en=_str("MODEL_VI_EN", ""),
            vi_asr_topic=_str("VI_ASR_TOPIC",
                              "Bài giảng y khoa chuyên ngành phẫu thuật thần kinh bằng tiếng Việt, tại hội nghị bác sĩ."),
            vi_piece_max_ms=_int("VI_PIECE_MAX_MS", 3500),
            endpointing_ms=_int("ENDPOINTING_MS", 300),
            utterance_end_ms=_int("UTTERANCE_END_MS", 1000),
            max_segment_words=_int("MAX_SEGMENT_WORDS", 12),
            hold_incomplete_ms=_int("HOLD_INCOMPLETE_MS", 1200),
            max_segment_age_ms=_int("MAX_SEGMENT_AGE_MS", 2500),
            live_draft=_str("LIVE_DRAFT", "true").lower() in ("1", "true", "yes", "on"),
            draft_interval_ms=_int("DRAFT_INTERVAL_MS", 1200),
            show_english=_str("SHOW_ENGLISH", "true").lower() in ("1", "true", "yes", "on"),
            display_style=_str("DISPLAY_STYLE", "paragraph").lower(),
            context_segments=_int("CONTEXT_SEGMENTS", 4),
            glossary_path=_path("GLOSSARY_PATH", "config/glossary.csv"),
            keyterms_path=_path("KEYTERMS_PATH", "config/keyterms.txt"),
            transcripts_dir=_path("TRANSCRIPTS_DIR", "transcripts"),
            host=_str("HOST", "0.0.0.0"),
            port=_int("PORT", 8000),
            usd_to_vnd=_int("USD_TO_VND", 26000),
            credits_usd=_credits(),
        )
