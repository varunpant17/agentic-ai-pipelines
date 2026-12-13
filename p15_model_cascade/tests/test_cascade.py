"""Offline tests for project 15: escalation rules, the cascade, cost accounting and the strategy simulation."""
import json

import pytest

from common.llm import FakeLLM, LLMResponse
from p05_naive_rag.chunking import chunk_corpus
from p05_naive_rag.index import VectorIndex
from p05_naive_rag.rag import NOT_FOUND
from p15_model_cascade.cascade import Attempt, Policy, escalation_reasons, run_cascade
from p15_model_cascade.evaluate import (calibration, collect, compare_strategies, is_correct, load_questions,
                                        signal_quality, simulate)
from p15_model_cascade.pricing import cost_usd

SMALL, BIG = "gemini-3.5-flash-lite", "gemini-3.5-flash"
DOC = "# Returns\n\n## Fee\n\nRidden bikes have a restocking fee of 10% of the price.\n"


def reply(answer, sources=(1,), confidence=5, **usage):
    return LLMResponse(text=json.dumps({"answer": answer, "sources": list(sources), "confidence": confidence}), **usage)


def attempt(answer="x", sources=("a.md#1",), confidence=5, model=SMALL, **kw):
    return Attempt(model, answer, list(sources), confidence, **kw)


@pytest.fixture
def index(tmp_path):
    return VectorIndex.build(chunk_corpus({"returns.md": DOC}), FakeLLM(), cache_dir=tmp_path)


# --------------------------------------------------------------------------- escalation rules
def test_escalation_reasons():
    policy = Policy(min_confidence=4)
    assert escalation_reasons(attempt(confidence=5), policy) == []
    assert "confidence 3 < 4" in escalation_reasons(attempt(confidence=3), policy)
    assert any("doesn't know" in r for r in escalation_reasons(attempt(NOT_FOUND, sources=()), policy))
    assert any("no valid source" in r for r in escalation_reasons(attempt(sources=()), policy))
    assert escalation_reasons(attempt(NOT_FOUND, sources=(), confidence=5),
                              Policy(min_confidence=0, escalate_if_not_found=False)) == []


def test_policy_names():
    assert Policy(min_confidence=4).name == "cascade: conf<4 | don't-know | no-citation"
    assert Policy(0, False, False).name == "cascade: never"


# --------------------------------------------------------------------------- the cascade
def test_confident_small_answer_never_calls_the_big_model(index):
    small = FakeLLM([reply("The fee is 10%.", confidence=5)], model=SMALL)
    big = FakeLLM([], model=BIG)                      # would raise if it were called
    result = run_cascade("What is the fee?", index, small, big)
    assert not result.escalated and result.final.answer == "The fee is 10%."
    assert result.final.sources == ["returns.md#0"]
    assert big.requests == []


def test_unsure_small_answer_escalates_and_pays_for_both(index):
    small = FakeLLM([reply("Maybe 20%?", confidence=2, input_tokens=100, output_tokens=10)], model=SMALL)
    big = FakeLLM([reply("10%.", input_tokens=100, output_tokens=10, reasoning_tokens=400)], model=BIG)
    result = run_cascade("What is the fee?", index, small, big)
    assert result.escalated and result.final.answer == "10%." and result.final.model == BIG
    assert result.reasons == ["confidence 2 < 4"]
    assert result.final.reasoning_tokens == 400
    assert result.cost == pytest.approx(result.attempts[0].cost + result.attempts[1].cost)
    # both models saw the same retrieved chunks
    assert small.requests[0]["messages"][1]["content"] == big.requests[0]["messages"][1]["content"]


def test_invalid_citations_and_confidence_are_cleaned(index):
    small = FakeLLM([reply("10%.", sources=(1, 9), confidence=42)], model=SMALL)
    result = run_cascade("fee?", index, small, FakeLLM([], model=BIG))
    assert result.final.invalid_citations == [9] and result.final.confidence == 5


# --------------------------------------------------------------------------- cost
def test_cost_counts_thinking_tokens_as_output():
    prices = {"m": (1.0, 10.0)}
    assert cost_usd("m", 1_000_000, 0, prices) == 1.0
    assert cost_usd("m", 0, 100_000, prices) == 1.0
    visible = attempt(model=BIG, input_tokens=100, output_tokens=10).cost
    thinking = attempt(model=BIG, input_tokens=100, output_tokens=10, reasoning_tokens=400).cost
    assert thinking > 10 * visible
    with pytest.raises(KeyError, match="pricing.py"):
        cost_usd("unknown-model", 1, 1)


# --------------------------------------------------------------------------- grading
def test_is_correct():
    q = {"expected_docs": ["shipping.md"], "answer_contains": ["59"], "answer_not_contains": ["98"]}
    assert is_correct(attempt("Express costs €59; shipping is free."), q)
    assert not is_correct(attempt("€39 + €59 = €98."), q)                 # the typical wrong calculation
    assert not is_correct(attempt(NOT_FOUND), q)
    unanswerable = {"expected_docs": [], "answer_contains": []}
    assert is_correct(attempt(NOT_FOUND), unanswerable)
    assert not is_correct(attempt("Yes, 10% off."), unanswerable)


def test_question_sets_load():
    questions = load_questions()
    assert {q["set"] for q in questions} == {"easy", "hard"}
    assert len({q["id"] for q in questions}) == len(questions)


# --------------------------------------------------------------------------- simulation
def record(rid, small_ok, big_ok, conf=5, found=True, qset="easy"):
    s = attempt("ans" if found else NOT_FOUND, confidence=conf, input_tokens=1000, output_tokens=100).to_dict()
    b = attempt("ans", model=BIG, input_tokens=1000, output_tokens=100, reasoning_tokens=400).to_dict()
    return {"id": rid, "set": qset, "question": rid, "small": s, "big": b, "small_ok": small_ok, "big_ok": big_ok}


RECORDS = [record("e1", True, True), record("e2", True, True),
           record("h1", False, True, conf=3, qset="hard"),       # unsure and wrong: escalation helps
           record("h2", False, True, conf=5, qset="hard"),       # CONFIDENTLY wrong: only the oracle catches it
           record("h3", True, True, conf=3, qset="hard")]        # unsure but right: escalation is wasted


def test_strategies():
    rows = {r.name: r for r in compare_strategies(RECORDS, [Policy(min_confidence=4)])}
    small, big, cascade, oracle = (rows["small only"], rows["big only"],
                                   rows["cascade: conf<4 | don't-know | no-citation"], rows["oracle (knows the answers)"])
    assert small.accuracy == 0.6 and big.accuracy == 1.0 and big.escalation_rate == 0
    assert cascade.accuracy == 0.8 and cascade.wrong == ["h2"] and cascade.escalation_rate == 0.4
    assert oracle.accuracy == 1.0
    assert small.cost_per_1000 < cascade.cost_per_1000 < big.cost_per_1000 < oracle.cost_per_1000 * 10
    assert cascade.accuracy_easy == 1.0 and cascade.accuracy_hard == pytest.approx(2 / 3)


def test_escalation_pays_for_both_calls():
    always = simulate(RECORDS, "always", lambda r: True)
    big = simulate(RECORDS, "big only", lambda r: True)
    assert always.accuracy == big.accuracy and always.cost_per_1000 > big.cost_per_1000


def test_calibration_and_signal_quality():
    assert calibration(RECORDS) == {3: (2, 0.5), 5: (3, 2 / 3)}
    q = signal_quality(RECORDS, Policy(min_confidence=4))
    assert q == {"mistakes": 2, "caught": 1, "escalations": 2, "needed": 1}


# --------------------------------------------------------------------------- collection is resumable
def test_collect_saves_and_resumes(index, tmp_path):
    questions = [{"id": "x1", "set": "easy", "question": "fee?", "expected_docs": ["returns.md"],
                  "answer_contains": ["10%"]}]
    path = tmp_path / "records.json"
    small, big = FakeLLM([reply("10%.")], model=SMALL), FakeLLM([reply("10%.")], model=BIG)
    records = collect(questions, index, small, big, path=path)
    assert records[0]["small_ok"] and records[0]["big_ok"] and path.exists()
    again = collect(questions, index, FakeLLM([], model=SMALL), FakeLLM([], model=BIG), path=path)   # no calls
    assert again == records
