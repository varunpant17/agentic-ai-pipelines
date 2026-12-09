"""Offline tests: the safe evaluator, and the agent loop driven by a scripted FakeLLM."""
import pytest

from common.llm import FakeLLM, fake_tool_call
from p01_tool_calling_calculator.agent import MAX_STEPS, run
from p01_tool_calling_calculator.tools import TOOLS, evaluate


# ---------------------------------------------------------------- the evaluator
@pytest.mark.parametrize("expression, expected", [
    ("13*7+2", 93.0), ("(13*7+2)/4", 23.25), ("-3**2", -9.0), ("2**-3", 0.125), ("7//2 + 7%2", 4.0),
])
def test_evaluate_computes_arithmetic(expression, expected):
    assert evaluate(expression) == expected


@pytest.mark.parametrize("expression, message", [
    ("__import__('os').system('dir')", "only numbers"),  # code injection attempt
    ("True + 1", "only numbers"),
    ("9**9**9**9", "too large"),                         # would freeze the program
    ("1/0", "division by zero"),
    ("(-8)**0.5", "not a real number"),
    ("2 +", "not a valid expression"),
    ("1+" * 200 + "1", "too long"),
])
def test_evaluate_refuses_unsafe_or_invalid_input(expression, message):
    with pytest.raises(ValueError, match=message):
        evaluate(expression)


def test_tool_errors_reach_the_model_instead_of_crashing():
    assert "division by zero" in TOOLS.execute("evaluate", '{"expression": "1/0"}')["error"]


# ---------------------------------------------------------------- the agent loop
def test_agent_calls_a_tool_then_answers():
    llm = FakeLLM([fake_tool_call("evaluate", expression="13*7+2"), "13*7+2 = 93"])
    assert run("what is 13*7+2?", llm) == "13*7+2 = 93"
    # the second request must contain the tool result, so the model can use it
    last_message = llm.requests[1]["messages"][-1]
    assert last_message["role"] == "tool" and "93.0" in last_message["content"]


def test_agent_answers_directly_when_no_math_is_needed():
    llm = FakeLLM(["Hi! I'm doing well."])
    assert run("hi, how are you?", llm) == "Hi! I'm doing well."
    assert len(llm.requests) == 1


def test_agent_chains_two_tool_calls():
    llm = FakeLLM([fake_tool_call("multiply", a=6, b=7), fake_tool_call("add", a=42, b=4), "46"])
    assert run("6*7, then add 4", llm) == "46"
    assert len(llm.requests) == 3


def test_agent_stops_at_max_steps():
    llm = FakeLLM(responder=lambda *_: fake_tool_call("add", a=1, b=1))  # never gives an answer
    assert run("loop forever", llm) is None
    assert len(llm.requests) == MAX_STEPS
