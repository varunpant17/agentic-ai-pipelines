"""Decide what is worth remembering: one structured LLM call at the end of a session.

Why at the END of a session and not after every message? One call per session instead of one per turn,
and the model sees the whole context ("actually, make that July" corrects an earlier message).
Products like ChatGPT's memory run this step in the background, after the reply is sent.

Two safety layers, because memory is PERSONAL DATA:
1. The prompt tells the model not to store secrets or sensitive data.
2. Code checks every value anyway (`is_sensitive`). Never rely on a prompt alone for a rule that
   must always hold: a prompt is a request, code is a guarantee.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from common.structured import generate

EXTRACT_PROMPT = """You maintain a personal assistant's long-term memory about its user.
From the conversation, extract:
- "facts": stable facts about the user as snake_case key + short value (name, city, job, diet,
  allergies, family, preferences...). Reuse the keys of the CURRENT PROFILE when the topic is the same.
  If a fact changed, output the new value under the same key. If the user asked to forget something,
  output that key with an empty value.
- "memories": specific events, plans or opinions worth recalling later, each one self-contained
  (e.g. "Planning a trek to Hampta Pass in June with two friends").
NEVER store passwords, card or bank numbers, government ids, or health details other than allergies.
Only store what the USER said about themselves, not the assistant's suggestions.
Return empty lists if there is nothing new."""


class Fact(BaseModel):
    key: str = Field(description="snake_case, e.g. home_city")
    value: str = Field(description="short value; empty string means forget this key")


class Extraction(BaseModel):
    facts: list[Fact] = Field(default_factory=list)
    memories: list[str] = Field(default_factory=list)


# Secrets and identifiers that must never be stored. The key/token shapes are the ones the AIOS project's
# log redaction (app/observability/redaction.py) scrubs; the same list protects memory here.
_SENSITIVE = [
    re.compile(r"\b(?:\d[ -]?){13,19}\b"),                                   # card numbers
    re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}\b"),                   # IBAN bank accounts
    re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9]{16,}\b"),                         # API keys (OpenAI style)
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),                                # Google API keys
    re.compile(r"\bAKIA[0-9A-Z]{12,}\b"),                                     # AWS access keys
    re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\b"),  # JWT tokens
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),           # auth headers
    re.compile(r"\b\w+://[^:\s]+:[^@\s]+@"),                                  # URLs with a password inside
    re.compile(r"\b(password|passcode|pin|cvv|otp|aadhaar|ssn|card number|iban|api key|secret)\b",
               re.IGNORECASE),                                                # anything announcing a secret
]


def is_sensitive(text: str) -> bool:
    return any(p.search(text) for p in _SENSITIVE)


def clean_key(key: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", key.strip().lower()).strip("_")


def extract(transcript: str, profile_text: str, llm) -> tuple[Extraction, list[str]]:
    """-> (what to store, what was blocked). Blocked items are reported, never stored."""
    messages = [{"role": "system", "content": EXTRACT_PROMPT},
                {"role": "user", "content": f"CURRENT PROFILE:\n{profile_text}\n\nCONVERSATION:\n{transcript}"}]
    raw = generate(llm, messages, Extraction)
    blocked: list[str] = []
    facts = []
    for fact in raw.facts:
        key = clean_key(fact.key)
        if not key:
            continue
        if is_sensitive(f"{key} {fact.value}"):
            blocked.append(f"fact {key}")
        else:
            facts.append(Fact(key=key, value=fact.value.strip()))
    memories = []
    for memory in raw.memories:
        if is_sensitive(memory):
            blocked.append(f"memory '{memory[:30]}...'")
        elif memory.strip():
            memories.append(memory.strip())
    return Extraction(facts=facts, memories=memories), blocked
