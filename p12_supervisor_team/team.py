"""The team: four specialists that read and write ONE shared state.

    researcher   finds the relevant policy passages       (hybrid search from project 06: no LLM call!)
    calculator   does any arithmetic the answer needs     (an LLM with project 01's calculator tools)
    writer       drafts the reply to the customer         (LLM)
    reviewer     checks the draft against notes and maths (LLM, structured verdict)

Each worker is a plain function: state in, partial state out. That's all LangGraph needs from a "node".
Not every agent needs an LLM: the researcher is ordinary code, which makes it fast, free and predictable.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field

from common.agent import run_tool_loop
from common.structured import generate
from p01_tool_calling_calculator.tools import TOOLS as CALCULATOR_TOOLS


class TeamState(TypedDict, total=False):
    ticket: str
    notes: list[str]                              # researcher output
    calculation: str                              # calculator output
    draft: str                                    # writer output
    review: dict                                  # reviewer output: {"approved": bool, "problems": [...]}
    route: Annotated[list[str], operator.add]     # every step taken; operator.add = APPEND, don't overwrite
    calls: Annotated[int, operator.add]           # LLM calls made, summed across nodes


CALCULATOR_PROMPT = """You do the arithmetic for a customer-support team. From the ticket and the policy notes,
work out every number the reply needs (refunds, totals, credits, fees), using the tools for EVERY calculation.
Finish with one short line per result, e.g. "Refund: €1,971 (€2,190 minus 10% restocking fee)".
If no calculation is needed, answer exactly: no calculation needed."""

WRITER_PROMPT = """You write replies for Voltera Cycles customer support. Use ONLY the policy notes and the
calculation results provided; never invent rules or numbers. Answer the customer's question directly in the
first sentence, include exact amounts, and keep it under 120 words. Output only the reply."""

REVIEWER_PROMPT = """You review a support reply before it is sent. Approve it only if every rule and number in
it matches the policy notes and calculation results, and it actually answers the customer's question.
Otherwise list each concrete problem."""


class Review(BaseModel):
    approved: bool
    problems: list[str] = Field(default_factory=list)


def _context(state: TeamState) -> str:
    notes = "\n".join(f"- {n}" for n in state.get("notes", [])) or "(none yet)"
    return (f"TICKET: {state['ticket']}\n\nPOLICY NOTES:\n{notes}\n\n"
            f"CALCULATION RESULTS:\n{state.get('calculation') or '(none)'}")


class Team:
    """Holds the dependencies (LLM, retriever) the workers need, so the graph code stays clean."""

    def __init__(self, llm, retriever, k: int = 4):
        self.llm, self.retriever, self.k = llm, retriever, k

    def researcher(self, state: TeamState) -> TeamState:
        hits = self.retriever.search(state["ticket"], "hybrid", self.k)
        return {"notes": [h.chunk.text for h in hits], "route": ["researcher"], "calls": 0}

    def calculator(self, state: TeamState) -> TeamState:
        before = self.llm.usage.calls
        result = run_tool_loop(self.llm, [{"role": "system", "content": CALCULATOR_PROMPT},
                                          {"role": "user", "content": _context(state)}],
                               CALCULATOR_TOOLS, max_steps=6)
        return {"calculation": (result.answer or "").strip(), "route": ["calculator"],
                "calls": self.llm.usage.calls - before}

    def writer(self, state: TeamState) -> TeamState:
        feedback = ""
        review = state.get("review")
        if review and not review.get("approved"):
            feedback = ("\n\nYOUR PREVIOUS DRAFT:\n" + state.get("draft", "") +
                        "\n\nA reviewer found these problems; fix them:\n" +
                        "\n".join(f"- {p}" for p in review.get("problems", [])))
        reply = self.llm.chat([{"role": "system", "content": WRITER_PROMPT},
                               {"role": "user", "content": _context(state) + feedback}])
        # A new draft invalidates the old review.
        return {"draft": (reply.text or "").strip(), "review": {}, "route": ["writer"], "calls": 1}

    def reviewer(self, state: TeamState) -> TeamState:
        before = self.llm.usage.calls
        review = generate(self.llm, [{"role": "system", "content": REVIEWER_PROMPT},
                                     {"role": "user", "content": f"{_context(state)}\n\nREPLY TO REVIEW:\n{state.get('draft', '')}"}],
                          Review)
        return {"review": review.model_dump(), "route": ["reviewer"], "calls": self.llm.usage.calls - before}
