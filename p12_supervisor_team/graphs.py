"""Two ways to connect the same team, both as LangGraph graphs.

FIXED PIPELINE: the route is decided by the programmer, once.
    START ─► researcher ─► calculator ─► writer ─► reviewer ─► END

SUPERVISOR: the route is decided by an LLM, at every step.
                   ┌──────────────► researcher ─┐
    START ─► SUPERVISOR ─────────► calculator ──┤
               ▲   │   └──────────► writer ─────┤
               │   └──────────────► reviewer ───┤
               └────────────────────────────────┘     ... until it routes to FINISH (or the step cap)

LangGraph in one paragraph: a graph has a STATE (a dict), NODES (functions that return state updates)
and EDGES (which node runs next). A *conditional* edge calls a function that looks at the state and
returns the next node's name: that's where the supervisor's decision plugs in. LangGraph runs the loop,
merges each node's update into the state (here `route` is appended, not overwritten), and enforces
a recursion limit. It doesn't care which LLM you use: here it's our own `common.llm` client.
"""
from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from common.structured import generate
from p12_supervisor_team.team import Team, TeamState

WORKERS = ("researcher", "calculator", "writer", "reviewer")
MAX_WORKER_STEPS = 8          # the supervisor is forced to finish after this many worker runs

SUPERVISOR_PROMPT = """You manage a customer-support team and decide who works next.
Workers:
- researcher: finds the relevant policy passages. Needed before anyone can answer.
- calculator: does arithmetic (refunds, totals, credits). Only if the answer needs a number computed.
- writer: drafts the reply from the notes and calculations (or fixes it after a failed review).
- reviewer: checks the draft. A reply must be reviewed and approved before you FINISH.
Choose FINISH only when an approved draft exists. Don't repeat a worker unless something changed."""


class Route(BaseModel):
    reason: str
    next: Literal["researcher", "calculator", "writer", "reviewer", "FINISH"]


def state_summary(state: TeamState) -> str:
    review = state.get("review") or {}
    review_text = ("approved" if review.get("approved") else f"REJECTED: {review.get('problems')}") if review else "none"
    return (f"Ticket: {state['ticket']}\n"
            f"Steps so far: {' -> '.join(state.get('route', [])) or 'none'}\n"
            f"Policy notes: {'yes' if state.get('notes') else 'no'}\n"
            f"Calculation: {state.get('calculation') or 'none'}\n"
            f"Draft: {'yes' if state.get('draft') else 'no'}\n"
            f"Review: {review_text}")


def build_supervisor_graph(team: Team):
    def supervisor(state: TeamState) -> TeamState:
        workers_run = [s for s in state.get("route", []) if s in WORKERS]
        if len(workers_run) >= MAX_WORKER_STEPS:          # hard cap: code, not the LLM, enforces it
            return {"route": ["FINISH(step cap)"], "calls": 0}
        before = team.llm.usage.calls
        decision = generate(team.llm, [{"role": "system", "content": SUPERVISOR_PROMPT},
                                       {"role": "user", "content": state_summary(state)}], Route)
        return {"route": [f"supervisor:{decision.next}"], "calls": team.llm.usage.calls - before}

    def next_node(state: TeamState) -> str:
        last = state["route"][-1]
        choice = last.split(":", 1)[1] if last.startswith("supervisor:") else "FINISH"
        return END if choice == "FINISH" else choice

    graph = StateGraph(TeamState)
    graph.add_node("supervisor", supervisor)
    for name in WORKERS:
        graph.add_node(name, getattr(team, name))
        graph.add_edge(name, "supervisor")                 # every worker reports back to the supervisor
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", next_node, {**{w: w for w in WORKERS}, END: END})
    return graph.compile()


def build_fixed_graph(team: Team):
    graph = StateGraph(TeamState)
    for name in WORKERS:
        graph.add_node(name, getattr(team, name))
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "calculator")
    graph.add_edge("calculator", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_edge("reviewer", END)
    return graph.compile()


def run(graph, ticket: str) -> TeamState:
    # recursion_limit is LangGraph's own safety net (node executions), on top of MAX_WORKER_STEPS.
    return graph.invoke({"ticket": ticket, "route": [], "calls": 0}, {"recursion_limit": 40})
