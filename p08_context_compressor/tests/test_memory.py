"""Offline tests for project 08."""
import pytest

from common.llm import FakeLLM
from p08_context_compressor.bot import evaluate_strategy, load_conversation, reply
from p08_context_compressor.memory import ConversationMemory, estimate_tokens


def fill(memory, n, llm=None, size=100):
    for i in range(n):
        memory.add("user" if i % 2 == 0 else "assistant", f"message {i} " + "x" * size, llm)


def test_estimate_tokens():
    assert estimate_tokens("abcd" * 10) == 10 and estimate_tokens("") == 1


def test_full_keeps_everything():
    memory = ConversationMemory("full")
    fill(memory, 20)
    assert len(memory.messages) == 20 and memory.summary == ""


def test_window_keeps_only_recent():
    memory = ConversationMemory("window", keep_recent=4)
    fill(memory, 10)
    assert [m["content"].split()[1] for m in memory.messages] == ["6", "7", "8", "9"]


def test_summary_compresses_over_budget():
    llm = FakeLLM(responder=lambda messages, tools, schema: "SUMMARY: user is Ravi")
    memory = ConversationMemory("summary", budget_tokens=100, keep_recent=2)
    fill(memory, 6, llm)                      # 6 x ~27 tokens: over budget several times
    assert memory.compressions >= 1
    assert len(memory.messages) <= 3
    assert memory.messages[-1]["content"].startswith("message 5")   # the latest is never summarised away
    built = memory.build("SYS")
    assert built[0] == {"role": "system", "content": "SYS"}
    assert "SUMMARY: user is Ravi" in built[1]["content"]


def test_summariser_receives_old_summary_and_old_messages():
    llm = FakeLLM(["first summary", "second summary"])
    memory = ConversationMemory("summary", budget_tokens=10_000, keep_recent=2)
    fill(memory, 4)
    memory.compress(llm)
    fill(memory, 2)
    memory.compress(llm)
    second_request = llm.requests[1]["messages"][1]["content"]
    assert "first summary" in second_request and "message 2" in second_request
    assert memory.summary == "second summary"


def test_compress_with_nothing_old_makes_no_call():
    llm = FakeLLM([])
    memory = ConversationMemory("summary", keep_recent=6)
    fill(memory, 2, llm)
    memory.compress(llm)
    assert llm.requests == []


def test_summary_strategy_needs_an_llm():
    memory = ConversationMemory("summary", budget_tokens=1)
    with pytest.raises(ValueError):
        memory.add("user", "hello there")


def test_unknown_strategy():
    with pytest.raises(ValueError):
        ConversationMemory("magic")


def test_reply_stores_both_sides():
    llm = FakeLLM(["Hi Ravi!"])
    memory = ConversationMemory("full")
    assert reply(memory, "I'm Ravi", llm) == "Hi Ravi!"
    assert [m["role"] for m in memory.messages] == ["user", "assistant"]


def test_evaluation_scores_quiz_answers():
    conversation = {"turns": [{"user": "I'm Ravi, order VC-1", "assistant": "Hi"}],
                    "quiz": [{"question": "order?", "answer_contains": ["VC-1"]},
                             {"question": "name?", "answer_contains": ["Ravi"]}]}
    llm = FakeLLM(["It is VC-1.", "I don't know."])
    result = evaluate_strategy("full", conversation, llm)
    assert (result.correct, result.total) == (1, 2)
    assert "VC-1" in llm.requests[0]["messages"][1]["content"]   # the remembered turn was sent


def test_recorded_conversation_is_valid():
    conversation = load_conversation()
    assert len(conversation["turns"]) >= 20
    assert all(q["answer_contains"] for q in conversation["quiz"])
