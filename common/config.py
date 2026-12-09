"""Settings for every project, read from the `.env` file at the repo root.

Why a settings object instead of `os.environ[...]` scattered everywhere?
- One place documents every knob the projects use.
- A missing key fails EARLY with a helpful message, not deep inside an API call.
- Tests can build a Settings object by hand, no .env needed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import find_dotenv, load_dotenv

# find_dotenv() searches this file's folder, then each parent folder, for `.env`,
# so every project finds the one file at the repo root.
load_dotenv(find_dotenv())

# Gemini's OpenAI-compatible endpoint: we use the standard `openai` client
# (the industry's common request format) but Gemini answers and your Gemini key pays.
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class ConfigError(RuntimeError):
    """Raised when a required setting is missing."""


@dataclass(frozen=True)
class Settings:
    api_key: str
    model: str = "gemini-3.5-flash-lite"           # chat model (tool calling + JSON output)
    embed_model: str = "gemini-embedding-001"      # embedding model (RAG projects)
    base_url: str = GEMINI_OPENAI_BASE_URL
    max_retries: int = 6        # the client waits and retries 429 rate limits / network errors
    timeout_s: float = 120.0    # one request may not take longer than this


def get_settings() -> Settings:
    """Build Settings from the environment (.env). Fails with a clear hint if the key is missing."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env at the repo root and paste your key "
            "(free key: https://aistudio.google.com/apikey)."
        )
    defaults = Settings(api_key="unused")
    return Settings(
        api_key=api_key,
        model=os.environ.get("GEMINI_MODEL", "").strip() or defaults.model,
        embed_model=os.environ.get("GEMINI_EMBED_MODEL", "").strip() or defaults.embed_model,
    )
