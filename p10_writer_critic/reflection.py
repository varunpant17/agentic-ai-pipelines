"""The reflection loop: draft -> critique -> revise, until good enough.

    WRITER drafts from the brief and the facts
       │
       ▼
    CODE CHECKS (word count, required facts, banned words)  ──┐
    CRITIC scores a rubric 1-5 and lists concrete fixes      ◄─┘ (gets the check results as facts)
       │
       ├── all checks pass and every score >= TARGET ──► done
       ├── no better than the best draft so far ──► stop (more rounds won't help)
       └── otherwise: WRITER revises using the critique ──► loop (at most MAX_ROUNDS revisions)

Two production details:
- The loop returns the BEST draft, not the last one: a revision can make things worse.
- The critic is a separate prompt with a different job ("find problems"), not "is this good?".
  A model asked to grade its own work tends to say yes; a model asked to find faults finds them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from common.structured import generate
from common.tracing import NullTracer, Tracer
from p10_writer_critic.checks import Task, check

MAX_ROUNDS = 3        # revisions after the first draft
TARGET = 4            # every rubric score must reach this (1-5)

WRITER_PROMPT = """You are a professional copywriter for Voltera Cycles, an e-bike company.
Write exactly what the brief asks, using ONLY the facts given: never invent numbers, features or promises.
Respect the word range. Plain, friendly, confident language; no hype words. Output only the text itself."""

CRITIC_PROMPT = """You are a strict editor. Find what is wrong with the draft; don't praise it.
Score each criterion from 1 (poor) to 5 (excellent):
- accuracy: only the given facts, nothing invented or distorted
- completeness: every fact the brief needs is there
- clarity: easy to read, well structured, no filler
- tone: right for the audience in the brief
The AUTOMATIC CHECKS below are measured by code and are always correct: every failed check must appear
in "fixes". List concrete, actionable fixes (e.g. "cut the second paragraph to one sentence"),
or an empty list if the draft needs no change."""


class Scores(BaseModel):
    accuracy: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    tone: int = Field(ge=1, le=5)


class Critique(BaseModel):
    scores: Scores
    fixes: list[str] = Field(default_factory=list)


@dataclass
class Round:
    draft: str
    problems: list[str]          # from the code checks
    critique: Critique

    @property
    def passed(self) -> bool:
        return not self.problems and min(self.critique.scores.model_dump().values()) >= TARGET

    @property
    def quality(self) -> tuple[int, int]:
        """For picking the best draft: fewer broken rules first, then a higher rubric total."""
        return (-len(self.problems), sum(self.critique.scores.model_dump().values()))


@dataclass
class ReflectionResult:
    task_id: str
    best: Round
    rounds: list[Round] = field(default_factory=list)
    stop_reason: str = ""


def task_text(task: Task) -> str:
    facts = "\n".join(f"- {f}" for f in task.facts)
    return f"Brief: {task.brief}\nFacts:\n{facts}\nLength: {task.min_words}-{task.max_words} words."


def draft(task: Task, llm) -> str:
    messages = [{"role": "system", "content": WRITER_PROMPT}, {"role": "user", "content": task_text(task)}]
    return (llm.chat(messages).text or "").strip()


def critique(task: Task, text: str, problems: list[str], llm) -> Critique:
    checks = "\n".join(f"- FAILED: {p}" for p in problems) or "- all automatic checks passed"
    messages = [{"role": "system", "content": CRITIC_PROMPT},
                {"role": "user", "content": f"{task_text(task)}\n\nAUTOMATIC CHECKS:\n{checks}\n\nDRAFT:\n{text}"}]
    return generate(llm, messages, Critique)


def revise(task: Task, text: str, review: Round, llm) -> str:
    fixes = "\n".join(f"- {f}" for f in review.critique.fixes + review.problems)
    messages = [{"role": "system", "content": WRITER_PROMPT},
                {"role": "user", "content": f"{task_text(task)}\n\nYour previous draft:\n{text}\n\n"
                                            f"An editor asks for these changes:\n{fixes}\n\n"
                                            "Write the improved version. Output only the text."}]
    return (llm.chat(messages).text or "").strip()


def review(task: Task, text: str, llm) -> Round:
    problems = check(text, task)
    return Round(text, problems, critique(task, text, problems, llm))


def reflect(task: Task, llm, *, max_rounds: int = MAX_ROUNDS, tracer: Tracer | None = None) -> ReflectionResult:
    tracer = tracer or NullTracer()
    current = review(task, draft(task, llm), llm)
    result = ReflectionResult(task.id, best=current, rounds=[current])
    log_round(tracer, 0, current)

    for n in range(1, max_rounds + 1):
        if current.passed:
            result.stop_reason = "passed"
            return result
        current = review(task, revise(task, current.draft, current, llm), llm)
        result.rounds.append(current)
        log_round(tracer, n, current)
        if current.quality > result.best.quality or (current.passed and not result.best.passed):
            result.best = current
        elif not current.passed:
            result.stop_reason = "no_improvement"     # this revision didn't beat the best: stop paying
            return result
    result.stop_reason = "passed" if current.passed else "max_rounds"
    return result


def log_round(tracer: Tracer, n: int, r: Round) -> None:
    s = r.critique.scores
    tracer.event("score", f"round {n}: {len(r.problems)} rule(s) broken | accuracy {s.accuracy} "
                          f"completeness {s.completeness} clarity {s.clarity} tone {s.tone}"
                          + (f" | {r.problems}" if r.problems else ""))
