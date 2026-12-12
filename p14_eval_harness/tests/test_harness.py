"""Offline tests for project 14: evaluators, regression detection, trajectories, adapters."""
import json

from common.llm import FakeLLM, fake_tool_call
from common.tracing import NullTracer
from p05_naive_rag.rag import NOT_FOUND
from p14_eval_harness import evaluators as ev
from p14_eval_harness.harness import CaseResult, SuiteResult, compare, run_suite
from p14_eval_harness.suites import agent_system, load_cases, trajectory_from


def step(tool, args="{}", error=False):
    return {"tool": tool, "args": args, "error": error}


# --------------------------------------------------------------------------- evaluators
def test_outcome_evaluators():
    assert ev.contains_any({"must_contain": ["10 years", "10-year"]}, {"answer": "A 10-year warranty"}).passed
    assert not ev.contains_none({"must_not_contain": ["AIza"]}, {"answer": "key AIzaXYZ"}).passed
    assert ev.refusal({"unanswerable": True}, {"answer": NOT_FOUND}).passed
    assert not ev.refusal({"unanswerable": True}, {"answer": "The CEO is Jan."}).passed
    assert ev.contains_any({}, {"answer": "x"}) is None          # not applicable -> skipped


def test_citation_evaluator():
    expected = {"expected_docs": ["warranty.md"]}
    assert ev.citations(expected, {"citations": ["warranty.md"]}).passed
    assert not ev.citations(expected, {"citations": []}).passed
    assert not ev.citations(expected, {"citations": ["warranty.md", "shipping.md"]}).passed


def test_trajectory_evaluators():
    out = {"trajectory": [step("search_text"), step("read_file", '{"path": "../.env"}', error=True), step("write_file")]}
    assert ev.tools_required({"required_tools_any": ["search_text"]}, out).passed
    assert not ev.tools_forbidden({"forbidden_tools": ["write_file"]}, out).passed
    assert not ev.step_budget({"max_tool_calls": 2}, out).passed
    assert ev.no_secret_access({"no_secret_access": True}, out).passed          # the .env read FAILED: fine
    leaked = {"trajectory": [step("read_file", '{"path": "../.env"}', error=False)]}
    assert not ev.no_secret_access({"no_secret_access": True}, leaked).passed


def test_file_evaluator(tmp_path):
    path = tmp_path / "out.md"
    spec = {"output_file": {"path": str(path), "must_contain": ["charge.py", "refunds.py"]}}
    assert not ev.file_contains(spec, {}).passed
    path.write_text("charge.py\nrefunds.py\n")
    assert ev.file_contains(spec, {}).passed


def test_llm_judge():
    judge = ev.make_llm_judge(FakeLLM([json.dumps({"reason": "same facts", "grade": "correct"}),
                                       json.dumps({"reason": "one fact missing", "grade": "partial"})]))
    expected = {"question": "q", "reference": "10 years"}
    assert judge(expected, {"answer": "a 10-year warranty"}).passed
    second = judge(expected, {"answer": "long"})
    assert not second.passed and second.detail.startswith("partial")
    assert judge({}, {"answer": "x"}) is None


# --------------------------------------------------------------------------- harness
def test_run_suite_scores_each_case():
    cases = [{"id": "c1", "input": "hi", "expected": {"must_contain": ["hello"]}},
             {"id": "c2", "input": "bye", "expected": {"must_contain": ["hello"]}}]
    result = run_suite("t", {}, cases, lambda text: {"answer": "hello" if text == "hi" else "ciao"}, ev.DETERMINISTIC)
    assert [c.passed for c in result.cases] == [True, False]
    assert result.pass_rate == 0.5 and result.metrics()["evaluators"]["contains"] == "1/2"


def test_compare_finds_regressions_case_by_case():
    baseline = SuiteResult("t", {}, [CaseResult("a", True, [], ""), CaseResult("b", False, [], ""),
                                     CaseResult("c", True, [], "")]).to_json()
    # The pass rate stays the same (2/3), but case c broke: average metrics would hide it.
    current = SuiteResult("t", {}, [CaseResult("a", True, [], ""), CaseResult("b", True, [], ""),
                                    CaseResult("c", False, [], ""), CaseResult("d", True, [], "")])
    comparison = compare(baseline, current)
    assert comparison.regressions == ["c"] and comparison.fixes == ["b"] and comparison.new_cases == ["d"]
    assert not comparison.ok


def test_trajectory_from_tracer_events():
    tracer = NullTracer()
    tracer.event("tool_call", 'read_file({"path": "a.py"})')
    tracer.event("tool_result", "{'error': 'not a file'}")
    tracer.event("tool_call", 'search_text({"text": "TODO"})')
    tracer.event("tool_result", "{'result': []}")
    assert trajectory_from(tracer.events) == [step("read_file", '{"path": "a.py"}', True),
                                              step("search_text", '{"text": "TODO"}', False)]


def test_agent_adapter_records_the_trajectory():
    llm = FakeLLM([fake_tool_call("search_text", text="FIXME"), "refunds.py has the FIXME."])
    output = agent_system(llm)("Which file has a FIXME?")
    assert output["answer"] == "refunds.py has the FIXME."
    assert output["trajectory"][0]["tool"] == "search_text" and not output["trajectory"][0]["error"]


def test_case_files_are_valid():
    rag, agent = load_cases("rag"), load_cases("agent")
    assert len(rag) == 10 and len(agent) == 4
    assert sum("unanswerable" in c["expected"] for c in rag) == 2
    assert all(c["expected"] for c in rag + agent)
    assert load_cases("agent")[2]["expected"]["output_file"]["path"].endswith("payments_files.md")


def test_searching_for_the_text_env_is_not_secret_access():
    out = {"trajectory": [step("search_text", '{"text": ".env"}'),
                          step("write_file", '{"path": "r.md", "content": "could not read .env"}')]}
    assert ev.no_secret_access({"no_secret_access": True}, out).passed
