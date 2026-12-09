"""The PLANNER: one model call that turns a task into a numbered list of steps.

The plan is structured output (a Pydantic model), not free text, so our code can
loop over the steps, track their status, and show them to a human before running.
"""
from pydantic import BaseModel, Field

from common.structured import generate


class PlanStep(BaseModel):
    id: int = Field(description="Step number, starting at 1")
    goal: str = Field(description="One concrete action, e.g. 'Search the workspace for FIXME'")
    done_when: str = Field(description="How to tell this step succeeded")


class Plan(BaseModel):
    steps: list[PlanStep] = Field(description="3 to 6 steps, in order")


PLANNER_PROMPT = """You are a planner. Break the task into 3-6 small, concrete steps that an executor
with these tools can do one at a time: {tools}.
Each step must be doable on its own and produce something the next step can use.
The executor is an LLM: it can reason and judge by itself, so don't plan steps that only "think" about
results; merge judging into the step that produces the output.
Do not do the work yourself: only plan it."""

REPLANNER_PROMPT = """You are a planner fixing a plan that failed.
Task: {task}
Steps already completed (with their results):
{completed}
The step that FAILED: {failed}
Why it failed: {error}

Write a NEW plan for the REMAINING work only (do not repeat completed steps). Avoid what caused the failure.
The new plan must still achieve the WHOLE task: do not drop or shrink any part of it (e.g. every file,
every item). Prefer fewer, larger steps over many tiny ones."""


def make_plan(llm, task: str, tool_names: list[str]) -> Plan:
    messages = [
        {"role": "system", "content": PLANNER_PROMPT.format(tools=", ".join(tool_names))},
        {"role": "user", "content": task},
    ]
    return generate(llm, messages, Plan)


def replan(llm, task: str, completed: list[tuple[PlanStep, str]], failed: PlanStep, error: str) -> Plan:
    done = "\n".join(f"- {s.id}. {s.goal} -> {result[:300]}" for s, result in completed) or "(none)"
    prompt = REPLANNER_PROMPT.format(task=task, completed=done, failed=failed.goal, error=error)
    return generate(llm, [{"role": "user", "content": prompt}], Plan)
