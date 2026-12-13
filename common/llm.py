"""The LLM client every project uses, plus a FakeLLM for tests.

Two classes share one small interface:
- `GeminiLLM` talks to the real model.
- `FakeLLM` returns scripted answers, so tests run offline, free and deterministic.

Every project accepts "an llm" and does not care which one it gets. That is called
dependency injection, and it is the reason the projects are testable.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from common.config import Settings, get_settings

RATE_LIMIT_RETRIES = 3          # extra attempts after a per-minute 429
RATE_LIMIT_BASE_WAIT_S = 15     # waits ~15, 30, 60 s (half of it random)
RATE_LIMIT_MAX_WAIT_S = 60


def _sleep(seconds: float) -> None:
    """Indirection so tests can skip real waiting."""
    time.sleep(seconds)


# --------------------------------------------------------------------------- data types
@dataclass
class ToolCall:
    """One tool request from the model. `arguments` is the raw JSON string the model wrote."""
    id: str
    name: str
    arguments: str
    # Provider data that must be sent back unchanged. Gemini 3+ attaches a "thought signature"
    # to each tool call and rejects the next request (HTTP 400) if it is missing.
    extra_content: dict | None = None


@dataclass
class LLMResponse:
    """What one model call returns: either text, or tool calls, or both."""
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    # Hidden "thinking" tokens. Thinking models (e.g. gemini-3.5-flash) reason before answering; those
    # tokens are NOT in completion_tokens but ARE billed as output. Found in project 15: 16 visible
    # output tokens, ~390 hidden ones.
    reasoning_tokens: int = 0
    latency_s: float = 0.0

    @property
    def billed_output_tokens(self) -> int:
        return self.output_tokens + self.reasoning_tokens

    def as_message(self) -> dict:
        """The assistant message to append to the conversation history.
        ONE message lists ALL tool calls; then one `tool` message per call follows it."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.text or ""}
        if self.tool_calls:
            msg["tool_calls"] = []
            for c in self.tool_calls:
                call: dict[str, Any] = {"id": c.id, "type": "function",
                                        "function": {"name": c.name, "arguments": c.arguments}}
                if c.extra_content:
                    call["extra_content"] = c.extra_content
                msg["tool_calls"].append(call)
        return msg


def tool_message(call_id: str, content: Any) -> dict:
    """The message that hands a tool's result back to the model."""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, default=str)
    return {"role": "tool", "tool_call_id": call_id, "content": content}


@dataclass
class UsageTracker:
    """Counts calls, tokens and time, so every project can report its cost."""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_s: float = 0.0

    def add(self, r: LLMResponse) -> None:
        self.calls += 1
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.reasoning_tokens += r.reasoning_tokens
        self.latency_s += r.latency_s

    def summary(self) -> str:
        thinking = f" (+{self.reasoning_tokens} thinking)" if self.reasoning_tokens else ""
        return (f"{self.calls} LLM calls | tokens in/out {self.input_tokens}/{self.output_tokens}{thinking} "
                f"| {self.latency_s:.1f}s waiting for the model")


# --------------------------------------------------------------------------- the real client
class GeminiLLM:
    """Gemini through its OpenAI-compatible endpoint."""

    def __init__(self, settings: Settings | None = None, model: str | None = None):
        from openai import OpenAI  # imported here so tests never need network libraries configured

        self.settings = settings or get_settings()
        self.model = model or self.settings.model
        self.embed_model = self.settings.embed_model
        self.usage = UsageTracker()
        self._client = OpenAI(
            base_url=self.settings.base_url,
            api_key=self.settings.api_key,
            max_retries=self.settings.max_retries,
            timeout=self.settings.timeout_s,
        )

    def chat(self, messages: list[dict], tools: list[dict] | None = None, *,
             json_schema: dict | None = None, temperature: float | None = None) -> LLMResponse:
        """One model call. Pass `tools` for tool calling, or `json_schema` for structured JSON output."""
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        if temperature is not None:
            kwargs["temperature"] = temperature
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": json_schema},
            }
        started = time.perf_counter()
        resp = self._with_rate_limit_retry(lambda: self._client.chat.completions.create(**kwargs))
        msg = resp.choices[0].message
        result = LLMResponse(
            text=msg.content,
            tool_calls=[ToolCall(c.id, c.function.name, c.function.arguments or "{}",
                                 (c.model_extra or {}).get("extra_content"))
                        for c in (msg.tool_calls or [])],
            input_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
            reasoning_tokens=reasoning_tokens(resp.usage),
            latency_s=time.perf_counter() - started,
        )
        self.usage.add(result)
        return result

    def _with_rate_limit_retry(self, request: Callable[[], Any]) -> Any:
        """Retry PER-MINUTE rate limits with exponential backoff + jitter; fail fast on DAILY quotas.

        The OpenAI client already retries 429s, but only for a few seconds; a free-tier quota that resets
        every minute needs longer waits. A daily quota can't be fixed by waiting, so it is raised at once.
        (The same policy as the AIOS project's llm/resilience.py: only retry what can succeed.)
        """
        from openai import RateLimitError

        for attempt in range(RATE_LIMIT_RETRIES + 1):
            try:
                return request()
            except RateLimitError as e:
                if is_daily_quota(e) or attempt == RATE_LIMIT_RETRIES:
                    raise
                delay = min(RATE_LIMIT_MAX_WAIT_S, RATE_LIMIT_BASE_WAIT_S * 2 ** attempt)
                delay = delay / 2 + random.uniform(0, delay / 2)       # jitter: callers don't retry in sync
                print(f"   (rate limited: waiting {delay:.0f}s before retrying)", flush=True)
                _sleep(delay)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embedding vectors, one row per text, normalised to length 1 (so dot product = cosine similarity)."""
        rows: list[list[float]] = []
        for i in range(0, len(texts), 100):  # the API accepts at most 100 texts per request
            batch = texts[i:i + 100]
            resp = self._with_rate_limit_retry(lambda: self._client.embeddings.create(model=self.embed_model, input=batch))
            rows += [d.embedding for d in resp.data]
        return normalize(np.array(rows, dtype=np.float32))


# --------------------------------------------------------------------------- the fake client (tests)
Responder = Callable[[list[dict], list[dict] | None, dict | None], "LLMResponse | str"]


class FakeLLM:
    """A scripted LLM for tests.

    Give it a list of answers (strings or LLMResponse objects) and it returns them in order,
    or give it a function `responder(messages, tools, json_schema)` that decides each answer.
    It records every request in `.requests`, so tests can check what the agent sent.
    Its `embed` uses a word-hashing trick: texts that share words get similar vectors.
    """

    def __init__(self, script: list[LLMResponse | str] | None = None, responder: Responder | None = None,
                 model: str = "fake-model"):
        self.script = list(script or [])
        self.responder = responder
        self.model = model
        self.embed_model = "fake-hash-embedding"
        self.usage = UsageTracker()
        self.requests: list[dict] = []

    def chat(self, messages, tools=None, *, json_schema=None, temperature=None) -> LLMResponse:
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools, "json_schema": json_schema})
        if self.responder is not None:
            answer = self.responder(messages, tools, json_schema)
        elif self.script:
            answer = self.script.pop(0)
        else:
            raise AssertionError("FakeLLM ran out of scripted answers: the code made more calls than the test expected")
        result = LLMResponse(text=answer) if isinstance(answer, str) else answer
        result.input_tokens = result.input_tokens or sum(len(str(m.get("content", ""))) // 4 for m in messages)
        result.output_tokens = result.output_tokens or len(result.text or "") // 4
        self.usage.add(result)
        return result

    def embed(self, texts: list[str]) -> np.ndarray:
        return normalize(np.array([_hash_vector(t) for t in texts], dtype=np.float32))


def fake_tool_call(name: str, *, call_id: str | None = None, thought: str | None = None, **arguments) -> LLMResponse:
    """Test helper: an LLMResponse in which the model asks for one tool (optionally with a thought).
    Every other keyword becomes a tool argument, e.g. fake_tool_call("add", a=1, b=2)."""
    return LLMResponse(text=thought, tool_calls=[ToolCall(call_id or f"call_{name}", name, json.dumps(arguments))])


# --------------------------------------------------------------------------- helpers
def is_daily_quota(error: Exception) -> bool:
    """True for a DAILY quota error (waiting a minute won't help). The quota name is in the response BODY:
    for some errors str(error) is only "Error code: 429", so checking the message alone missed it
    (found in project 15, where the big model allows only 20 requests per day)."""
    response = getattr(error, "response", None)
    text = f"{error} {getattr(error, 'body', '')} {getattr(response, 'text', '') if response is not None else ''}"
    return "PerDay" in text
def reasoning_tokens(usage) -> int:
    """Thinking tokens of one response. Gemini's OpenAI endpoint does not report them separately, but its
    total_tokens includes them: thinking = total - prompt - completion. Prefer the explicit field if present."""
    if usage is None:
        return 0
    details = getattr(usage, "completion_tokens_details", None)
    explicit = getattr(details, "reasoning_tokens", None) if details else None
    if explicit:
        return explicit
    total, prompt, completion = (getattr(usage, f, 0) or 0 for f in ("total_tokens", "prompt_tokens", "completion_tokens"))
    return max(0, total - prompt - completion)


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def _hash_vector(text: str, dim: int = 256) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    return vec
