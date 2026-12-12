"""Offline tests for project 12: the graphs' wiring, routing and safety caps, with a FakeLLM."""
import json

from common.llm import FakeLLM, LLMResponse, fake_tool_call
from p05_naive_rag.chunking import chunk_document
from p06_hybrid_retrieval.retriever import HybridRetriever
from p12_supervisor_team import graphs
from p12_supervisor_team.__main__ import is_correct, load_tickets
from p12_supervisor_team.graphs import build_fixed_graph, build_supervisor_graph, run, state_summary
from p12_supervisor_team.team import Team

DOC = """# Returns

## Returning a bike
Ridden bikes under 100 km can be returned with a 10% restocking fee.
"""


def route(next_worker):
    return json.dumps({"reason": "r", "next": next_worker})


def review(approved, *problems):
    return json.dumps({"approved": approved, "problems": list(problems)})


def make_team(script, tmp_path):
    llm = FakeLLM(script)
    return Team(llm, HybridRetriever(chunk_document("returns.md", DOC), llm, cache_dir=tmp_path), k=1), llm


def test_fixed_pipeline_runs_every_worker_once(tmp_path):
    team, llm = make_team([fake_tool_call("multiply", a=2190, b=0.9), LLMResponse(text="Refund: €1,971"),
                           "You get €1,971 back.", review(True)], tmp_path)
    state = run(build_fixed_graph(team), "refund for my €2,190 bike?")
    assert state["route"] == ["researcher", "calculator", "writer", "reviewer"]
    assert "restocking fee" in state["notes"][0]                         # retrieval, no LLM call
    assert state["calculation"] == "Refund: €1,971" and state["review"]["approved"]
    assert state["calls"] == 4


def test_supervisor_can_skip_workers(tmp_path):
    team, llm = make_team([route("researcher"), route("writer"), "We're open 9-14.",
                           route("reviewer"), review(True), route("FINISH")], tmp_path)
    state = run(build_supervisor_graph(team), "opening hours?")
    workers = [s for s in state["route"] if not s.startswith("supervisor")]
    assert workers == ["researcher", "writer", "reviewer"]               # no calculator
    assert state["calls"] == 6                                           # 4 routing + writer + reviewer


def test_supervisor_loops_back_after_a_rejected_review(tmp_path):
    team, llm = make_team([route("researcher"), route("writer"), "draft 1", route("reviewer"),
                           review(False, "wrong amount"), route("writer"), "draft 2",
                           route("reviewer"), review(True), route("FINISH")], tmp_path)
    state = run(build_supervisor_graph(team), "refund?")
    assert state["draft"] == "draft 2" and state["review"]["approved"]
    rewrite_prompt = llm.requests[6]["messages"][1]["content"]           # 2nd writer call (after 6 others)
    assert "wrong amount" in rewrite_prompt and "draft 1" in rewrite_prompt


def test_step_cap_stops_a_supervisor_that_never_finishes(tmp_path, monkeypatch):
    monkeypatch.setattr(graphs, "MAX_WORKER_STEPS", 3)
    team, llm = make_team([], tmp_path)
    llm.responder = lambda messages, tools, schema: route("researcher")  # always "researcher" again
    state = run(build_supervisor_graph(team), "loop forever")
    assert state["route"][-1] == "FINISH(step cap)"
    assert [s for s in state["route"] if s == "researcher"] == ["researcher"] * 3


def test_state_summary_shows_review_status():
    text = state_summary({"ticket": "t", "route": ["researcher"], "notes": ["n"], "review": {"approved": False, "problems": ["x"]}})
    assert "REJECTED" in text and "researcher" in text


def test_tickets_and_scoring():
    tickets = load_tickets()
    assert len(tickets) == 6
    assert is_correct({"draft": "You get €1,971 back"}, tickets["t1"])
    assert not is_correct({"draft": "You get €2,190 back"}, tickets["t1"])
