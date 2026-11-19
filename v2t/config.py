"""Settings loaded from environment variables (and the .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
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


def _path(name: str, default: str) -> Path:
    p = Path(_str(name, default))
    return p if p.is_absolute() else ROOT / p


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
    deepgram_model: str
    deepgram_language: str
    endpointing_ms: int
    utterance_end_ms: int
    max_segment_words: int
    hold_incomplete_ms: int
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
            deepgram_model=_str("DEEPGRAM_MODEL", "nova-3-medical"),
            deepgram_language=_str("DEEPGRAM_LANGUAGE", "en"),
            endpointing_ms=_int("ENDPOINTING_MS", 400),
            utterance_end_ms=_int("UTTERANCE_END_MS", 1000),
            max_segment_words=_int("MAX_SEGMENT_WORDS", 20),
            hold_incomplete_ms=_int("HOLD_INCOMPLETE_MS", 2000),
            live_draft=_str("LIVE_DRAFT", "true").lower() in ("1", "true", "yes", "on"),
            draft_interval_ms=_int("DRAFT_INTERVAL_MS", 1200),
            show_english=_str("SHOW_ENGLISH", "true").lower() in ("1", "true", "yes", "on"),
            display_style=_str("DISPLAY_STYLE", "paragraph").lower(),
            context_segments=_int("CONTEXT_SEGMENTS", 3),
            glossary_path=_path("GLOSSARY_PATH", "config/glossary.csv"),
            keyterms_path=_path("KEYTERMS_PATH", "config/keyterms.txt"),
            transcripts_dir=_path("TRANSCRIPTS_DIR", "transcripts"),
            host=_str("HOST", "0.0.0.0"),
            port=_int("PORT", 8000),
            usd_to_vnd=_int("USD_TO_VND", 26000),
        )
