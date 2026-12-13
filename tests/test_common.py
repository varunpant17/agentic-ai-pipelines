"""Tests for the shared building blocks. All offline: they use FakeLLM, never the network."""
import json

import pytest
from pydantic import BaseModel, Field

from common.agent import run_tool_loop
from common.llm import FakeLLM, LLMResponse, ToolCall, fake_tool_call
from common.schema import llm_schema
from common.structured import StructuredOutputError, extract_json, generate
from common.tools import Tool, ToolRegistry


class AddArgs(BaseModel):
    a: float = Field(description="first number")
    b: float = Field(description="second number")


def add(a: float, b: float) -> float:
    return a + b


def boom() -> None:
    raise RuntimeError("tool crashed")


class NoArgs(BaseModel):
    pass


REGISTRY = ToolRegistry([
    Tool("add", "Add two numbers.", AddArgs, add),
    Tool("boom", "Always fails.", NoArgs, boom),
])


# ---------------------------------------------------------------- schema
class Inner(BaseModel):
    x: int


class Outer(BaseModel):
    items: list[Inner]


def test_llm_schema_removes_titles_and_inlines_refs():
    schema = llm_schema(Outer)
    text = json.dumps(schema)
    assert "title" not in text and "$ref" not in text and "$defs" not in text
    assert schema["properties"]["items"]["items"]["properties"]["x"]["type"] == "integer"


# ---------------------------------------------------------------- tools
def test_tool_registry_runs_valid_call():
    assert REGISTRY.execute("add", '{"a": 2, "b": 3}') == {"result": 5.0}


@pytest.mark.parametrize("name, args, expected_error", [
    ("nope", "{}", "unknown tool"),
    ("add", "{not json", "not valid JSON"),
    ("add", '{"a": "two", "b": 3}', "invalid arguments"),
    ("boom", "{}", "RuntimeError: tool crashed"),
])
def test_tool_registry_turns_every_failure_into_an_error_dict(name, args, expected_error):
    result = REGISTRY.execute(name, args)
    assert expected_error in result["error"]


def test_tool_schema_is_openai_format():
    schema = REGISTRY.schemas()[0]
    assert schema["type"] == "function"
    assert schema["function"]["parameters"]["required"] == ["a", "b"]


# ---------------------------------------------------------------- structured output
class Verdict(BaseModel):
    ok: bool
    reason: str


def test_extract_json_strips_fences_and_prose():
    assert json.loads(extract_json('Sure! ```json\n{"ok": true}\n``` done')) == {"ok": True}


def test_generate_retries_with_error_feedback():
    llm = FakeLLM(["not json at all", '{"ok": true, "reason": "fine"}'])
    verdict = generate(llm, [{"role": "user", "content": "judge"}], Verdict)
    assert verdict == Verdict(ok=True, reason="fine")
    assert "invalid" in llm.requests[1]["messages"][-1]["content"]  # the error was fed back


def test_generate_gives_up_after_retries():
    with pytest.raises(StructuredOutputError):
        generate(FakeLLM(["bad"] * 3), [{"role": "user", "content": "x"}], Verdict, retries=2)


# ---------------------------------------------------------------- agent loop
def test_loop_runs_tool_then_answers():
    llm = FakeLLM([fake_tool_call("add", a=2, b=3), "The answer is 5."])
    result = run_tool_loop(llm, [{"role": "user", "content": "2+3?"}], REGISTRY)
    assert result.answer == "The answer is 5."
    assert result.stop_reason == "answered"
    assert result.tools_used == ["add"]
    # history: user, assistant(tool call), tool result, assistant(answer)
    assert [m["role"] for m in result.messages] == ["user", "assistant", "tool", "assistant"]


def test_loop_records_parallel_tool_calls_in_one_assistant_message():
    two_calls = LLMResponse(tool_calls=[ToolCall("c1", "add", '{"a":1,"b":1}'), ToolCall("c2", "add", '{"a":2,"b":2}')])
    result = run_tool_loop(FakeLLM([two_calls, "done"]), [{"role": "user", "content": "x"}], REGISTRY)
    assistant = result.messages[1]
    assert len(assistant["tool_calls"]) == 2
    assert [m["role"] for m in result.messages] == ["user", "assistant", "tool", "tool", "assistant"]


def test_loop_stops_at_max_steps():
    llm = FakeLLM(responder=lambda *_: fake_tool_call("add", a=1, b=1))  # never answers
    result = run_tool_loop(llm, [{"role": "user", "content": "x"}], REGISTRY, max_steps=3)
    assert result.stop_reason == "max_steps" and result.answer is None
    assert len(llm.requests) == 3


def test_before_tool_hook_can_block():
    llm = FakeLLM([fake_tool_call("add", a=1, b=1), "ok"])
    result = run_tool_loop(llm, [{"role": "user", "content": "x"}], REGISTRY,
                           before_tool=lambda name, args: (False, "not today"))
    assert "blocked by policy: not today" in result.steps[0].result["error"]


# ---------------------------------------------------------------- fake embeddings
def test_fake_embeddings_are_similar_for_shared_words():
    v = FakeLLM().embed(["refund policy for orders", "orders refund", "weather in pune"])
    assert v[0] @ v[1] > v[0] @ v[2]


def test_provider_extra_content_is_echoed_back_in_history():
    # Gemini rejects the next request if a tool call's thought signature is not sent back.
    signed = LLMResponse(tool_calls=[ToolCall("c1", "add", '{"a":1,"b":2}', {"google": {"thought_signature": "sig"}})])
    message = signed.as_message()
    assert message["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "sig"}}


def test_clean_schema_keeps_a_field_named_title():
    """Regression: a FIELD called "title" must survive (only cosmetic titles are dropped)."""
    class Note(BaseModel):
        title: str
        body: str

    schema = llm_schema(Note)
    assert "title" not in schema
    assert set(schema["properties"]) == {"title", "body"}
    assert "title" not in schema["properties"]["title"]


def test_cli_hints_match_the_most_specific_error(capsys):
    import httpx
    import openai

    from common import cli

    request = httpx.Request("POST", "https://example.invalid")
    for error, expected in [(openai.APITimeoutError(request=request), "took too long"),
                            (openai.APIConnectionError(request=request), "internet connection"),
                            (openai.InternalServerError("x", response=httpx.Response(503, request=request), body=None),
                             "overloaded")]:
        def main(error=error):
            raise error
        with pytest.raises(SystemExit):
            cli.run(main)
        assert expected in capsys.readouterr().out


def _rate_limit_error(message, body_text=""):
    import httpx
    import openai

    request = httpx.Request("POST", "https://example.invalid")
    return openai.RateLimitError(message, response=httpx.Response(429, request=request, text=body_text), body=None)


def test_per_minute_rate_limits_are_retried(monkeypatch):
    from common import llm as llm_module
    from common.config import Settings

    waits = []
    monkeypatch.setattr(llm_module, "_sleep", waits.append)
    client = llm_module.GeminiLLM(Settings(api_key="test"))
    attempts = iter([_rate_limit_error("GenerateRequestsPerMinutePerProject"), _rate_limit_error("PerMinute"), "ok"])

    def request():
        outcome = next(attempts)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert client._with_rate_limit_retry(request) == "ok"
    assert len(waits) == 2 and waits[1] > 0


def test_daily_quota_fails_fast(monkeypatch):
    import openai

    from common import llm as llm_module
    from common.config import Settings

    waits = []
    monkeypatch.setattr(llm_module, "_sleep", waits.append)
    client = llm_module.GeminiLLM(Settings(api_key="test"))

    def request():
        raise _rate_limit_error("quota GenerateRequestsPerDayPerProjectPerModel-FreeTier exceeded")

    with pytest.raises(openai.RateLimitError):
        client._with_rate_limit_retry(request)
    assert waits == []


def test_hidden_thinking_tokens_are_counted():
    from types import SimpleNamespace as NS
    from common.llm import UsageTracker, LLMResponse, reasoning_tokens
    # gemini-3.5-flash, measured: 47 prompt + 16 visible output tokens, total 450 -> 387 thinking tokens
    assert reasoning_tokens(NS(prompt_tokens=47, completion_tokens=16, total_tokens=450)) == 387
    assert reasoning_tokens(NS(prompt_tokens=47, completion_tokens=19, total_tokens=66)) == 0
    assert reasoning_tokens(NS(prompt_tokens=1, completion_tokens=1, total_tokens=99,
                               completion_tokens_details=NS(reasoning_tokens=5))) == 5
    assert reasoning_tokens(None) == 0
    usage = UsageTracker()
    usage.add(LLMResponse(text="x", input_tokens=47, output_tokens=16, reasoning_tokens=387))
    assert usage.reasoning_tokens == 387 and "+387 thinking" in usage.summary()
    assert LLMResponse(output_tokens=16, reasoning_tokens=387).billed_output_tokens == 403


def test_daily_quota_found_in_the_response_body():
    """Real case: str(error) was only "Error code: 429"; the quota name was in the body."""
    from common.llm import is_daily_quota
    body = '{"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}'
    assert is_daily_quota(_rate_limit_error("Error code: 429", body_text=body))
    assert not is_daily_quota(_rate_limit_error("Error code: 429", body_text='{"quotaId": "PerMinute"}'))
