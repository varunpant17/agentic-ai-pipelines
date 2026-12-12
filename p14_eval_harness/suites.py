"""Adapters: turn earlier projects into `System` functions (input text -> output dict) the harness can test.

The harness never imports project internals into its scoring: each adapter returns the same small output
shape, so evaluating a new system only means writing one more adapter.
"""
from __future__ import annotations

import json
from pathlib import Path

from common.tracing import NullTracer
from p05_naive_rag.chunking import chunk_corpus, load_corpus
from p05_naive_rag.index import VectorIndex
from p05_naive_rag.rag import answer as rag_answer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
CASES = HERE / "cases"
BASELINES = HERE / "baselines"


def load_cases(suite: str) -> list[dict]:
    cases = json.loads((CASES / f"{suite}.json").read_text(encoding="utf-8"))
    for case in cases:                                    # artifact paths are relative to the repo root
        spec = case["expected"].get("output_file")
        if spec:
            spec["path"] = str(REPO_ROOT / spec["path"])
    return cases


def rag_system(llm, k: int = 4):
    """Project 05's RAG. Output: the answer and the DOCUMENTS it cited (for the citation check)."""
    index = VectorIndex.build(chunk_corpus(load_corpus()), llm)

    def system(question: str) -> dict:
        result = rag_answer(question, index, llm, k=k)
        return {"answer": result.answer, "citations": sorted({c.split("#")[0] for c in result.citations})}
    return system


def trajectory_from(events: list[dict]) -> list[dict]:
    """Rebuild [{tool, args, error}] from a tracer's events: tool_call is followed by its tool_result."""
    steps, pending = [], None
    for event in events:
        if event["kind"] == "tool_call":
            name, _, rest = event["message"].partition("(")
            pending = {"tool": name.strip(), "args": rest.rsplit(")", 1)[0], "error": False}
        elif event["kind"] == "tool_result" and pending is not None:
            pending["error"] = event["message"].startswith("{'error'")
            steps.append(pending)
            pending = None
    return steps


def agent_system(llm):
    """Project 02's ReAct agent. Output: the answer plus the full trajectory (from an in-memory tracer)."""
    from p02_react_task_agent import tools as p02_tools
    from p02_react_task_agent.agent import run

    def system(task: str) -> dict:
        for leftover in p02_tools.OUTPUT.glob("*.md"):    # each case starts from a clean output folder
            leftover.unlink()
        tracer = NullTracer()
        result = run(task, llm, tracer)
        return {"answer": result.answer or "", "trajectory": trajectory_from(tracer.events),
                "stop_reason": result.stop_reason}
    return system
