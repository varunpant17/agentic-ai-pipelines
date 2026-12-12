"""Did reflection actually help? Ask an independent judge to compare two texts BLIND.

Pitfalls this judge avoids (they're the same for any "LLM-as-judge"):
- Self-grading: the critic's own scores are not evidence. It wanted to find problems, then saw them fixed.
  The judge doesn't know which text was revised.
- Position bias: LLM judges often prefer whichever text comes first (or second). So we ask TWICE, with
  the order swapped. If the two verdicts disagree, the honest answer is "tie".
- Vague questions: the judge gets the brief and the facts, and must say why.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from common.structured import generate
from p10_writer_critic.checks import Task
from p10_writer_critic.reflection import task_text

JUDGE_PROMPT = """You compare two texts written for the same brief. Decide which one better fulfils the brief:
accurate to the facts (nothing invented), complete, clear, right tone, right length.
Answer "A", "B", or "tie" if they are equally good, with a one-sentence reason."""


class Verdict(BaseModel):
    reason: str
    winner: Literal["A", "B", "tie"]


def ask(task: Task, first: str, second: str, llm) -> str:
    messages = [{"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": f"{task_text(task)}\n\nTEXT A:\n{first}\n\nTEXT B:\n{second}"}]
    return generate(llm, messages, Verdict).winner


def compare(task: Task, baseline: str, candidate: str, llm) -> str:
    """-> "candidate", "baseline" or "tie". Two calls: (baseline, candidate) then (candidate, baseline)."""
    if baseline.strip() == candidate.strip():
        return "tie"                      # nothing changed: no need to pay a judge
    first = {"A": "baseline", "B": "candidate", "tie": "tie"}[ask(task, baseline, candidate, llm)]
    second = {"A": "candidate", "B": "baseline", "tie": "tie"}[ask(task, candidate, baseline, llm)]
    return first if first == second else "tie"     # the verdict flipped with the order: position bias
