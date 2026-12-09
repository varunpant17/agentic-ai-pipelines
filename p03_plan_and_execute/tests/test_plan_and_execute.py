"""Offline tests: planning, step execution, re-planning, and the safety limits."""
import json

import pytest

from common.llm import FakeLLM, fake_tool_call
from p02_react_task_agent import tools
from p03_plan_and_execute import agent
from p03_plan_and_execute.agent import MAX_REPLANS, run


def plan_json(*goals: str) -> str:
    return json.dumps({"steps": [{"id": i, "goal": g, "done_when": "it is done"} for i, g in enumerate(goals, 1)]})


@pytest.fixture(autouse=True)
def temp_output(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "OUTPUT", tmp_path)


def test_happy_path_runs_every_step_then_summarizes():
    llm = FakeLLM([
        plan_json("Search for TODO", "Write the report"),
        fake_tool_call("search_text", text="TODO"), "Found 5 TODOs in 3 files.",   # step 1: tool, then result
        fake_tool_call("write_file", path="r.md", content="x"), "Wrote output/r.md",  # step 2
        "Done: report written.",                                                    # final summary
    ])
    result = run("make a report", llm)
    assert result.stop_reason == "answered"
    assert result.answer == "Done: report written."
    assert result.tool_calls == ["search_text", "write_file"]
    assert [goal for goal, _ in result.step_results] == ["Search for TODO", "Write the report"]


def test_executor_only_sees_its_own_step_and_previous_results():
    llm = FakeLLM([plan_json("Step A", "Step B"), "result of A", "result of B", "summary"])
    run("task", llm)
    step_b_prompt = llm.requests[2]["messages"][1]["content"]
    assert "CURRENT STEP: Step B" in step_b_prompt and "result of A" in step_b_prompt


def test_failed_step_triggers_a_replan():
    llm = FakeLLM([
        plan_json("Read the missing file"),
        "FAILED: the file does not exist",
        plan_json("Search instead"),          # the re-plan
        "Found it with search",
        "summary",
    ])
    result = run("task", llm)
    assert result.stop_reason == "answered"
    assert len(result.plans) == 2
    replan_prompt = llm.requests[2]["messages"][0]["content"]
    assert "the file does not exist" in replan_prompt   # the planner was told WHY it failed


def test_gives_up_after_max_replans():
    def responder(messages, tools_, json_schema):
        return plan_json("Impossible step") if json_schema else "FAILED: cannot be done"
    result = run("task", FakeLLM(responder=responder))
    assert result.stop_reason == "too_many_replans"
    assert len(result.plans) == MAX_REPLANS + 1


def test_step_that_never_finishes_counts_as_failed():
    def responder(messages, tools_, json_schema):
        if json_schema:
            return plan_json("Loop forever")
        return fake_tool_call("list_dir", path=".")   # executor never answers
    result = run("task", FakeLLM(responder=responder))
    assert result.stop_reason == "too_many_replans"
    assert len(result.tool_calls) == (MAX_REPLANS + 1) * agent.MAX_STEPS_PER_TASK
