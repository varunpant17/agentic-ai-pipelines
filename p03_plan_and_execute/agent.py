"""Plan-and-Execute: plan first, then run each step with a small tool loop, re-plan on failure.

    task ─► PLANNER ─► [step 1, step 2, step 3 …]
                         │
                         ▼   for each step:
                       EXECUTOR (the ReAct loop from p02, limited to that ONE step)
                         │ ok?  ─► next step
                         │ failed ─► RE-PLANNER writes a new plan for the remaining work
                         ▼
                       FINAL ANSWER from all step results

Compared with p02 (ReAct), the big picture is decided ONCE, up front. Each executor
call sees only its own step plus the results so far, so its context stays small.
"""
from dataclasses import dataclass, field

from common.agent import run_tool_loop
from common.tracing import NullTracer, Tracer
from p02_react_task_agent.tools import TOOLS  # same tools as p02: a fair comparison
from p03_plan_and_execute.planner import Plan, PlanStep, make_plan, replan

EXECUTOR_PROMPT = """You are an executor. Do ONLY the current step of a larger plan, using the tools.
Rules:
- If the results so far already contain what this step needs, do NOT call tools: just reason and reply.
- As soon as the step is done, reply with a short result the next steps can use (file names, line numbers,
  facts). Do not re-check work that a tool already confirmed (e.g. don't re-read a file you just wrote).
- If the step is impossible, start your reply with "FAILED:" and say why."""

MAX_STEPS_PER_TASK = 8      # model calls allowed for ONE plan step (reading 4 files + answering = 5)
MAX_REPLANS = 2             # how many times the plan may be rewritten
MAX_PLAN_STEPS_TOTAL = 10   # hard cap on steps executed, across all plans


@dataclass
class RunResult:
    answer: str | None
    stop_reason: str                                   # "answered" | "too_many_replans" | "step_limit"
    plans: list[Plan] = field(default_factory=list)
    step_results: list[tuple[str, str]] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)


def run(task: str, llm, tracer: Tracer | None = None) -> RunResult:
    tracer = tracer or NullTracer()
    tracer.event("question", task)

    plan = make_plan(llm, task, TOOLS.names)
    result = RunResult(None, "answered", plans=[plan])
    _show_plan(tracer, plan)

    completed: list[tuple[PlanStep, str]] = []
    queue = list(plan.steps)
    replans = 0

    while queue:
        if len(completed) >= MAX_PLAN_STEPS_TOTAL:
            tracer.event("warning", f"Stopped: executed {MAX_PLAN_STEPS_TOTAL} steps.")
            result.stop_reason = "step_limit"
            return result
        step = queue.pop(0)
        tracer.event("info", f"Step {step.id}: {step.goal}")
        outcome, ok = _execute_step(llm, task, step, completed, result, tracer)

        if ok:
            completed.append((step, outcome))
            result.step_results.append((step.goal, outcome))
            continue

        # The step failed: rewrite the plan for the remaining work.
        if replans >= MAX_REPLANS:
            tracer.event("warning", f"Stopped: step failed after {MAX_REPLANS} re-plans: {outcome}")
            result.stop_reason = "too_many_replans"
            return result
        replans += 1
        tracer.event("warning", f"Step {step.id} failed ({outcome[:120]}). Re-planning ({replans}/{MAX_REPLANS})…")
        plan = replan(llm, task, completed, step, outcome)
        result.plans.append(plan)
        _show_plan(tracer, plan)
        queue = list(plan.steps)

    result.answer = _summarize(llm, task, completed)
    tracer.event("answer", result.answer)
    return result


def _execute_step(llm, task, step, completed, result, tracer) -> tuple[str, bool]:
    """Run the tool loop for ONE step. Returns (outcome text, succeeded?)."""
    context = "\n".join(f"- {s.goal}: {r}" for s, r in completed) or "(nothing yet)"
    messages = [
        {"role": "system", "content": EXECUTOR_PROMPT},
        {"role": "user", "content": f"Overall task: {task}\n\nResults so far:\n{context}\n\n"
                                    f"CURRENT STEP: {step.goal}\nDone when: {step.done_when}"},
    ]
    loop = run_tool_loop(llm, messages, TOOLS, max_steps=MAX_STEPS_PER_TASK, tracer=tracer)
    result.tool_calls += loop.tools_used
    if loop.stop_reason != "answered":
        return f"step did not finish within {MAX_STEPS_PER_TASK} tool rounds", False
    answer = (loop.answer or "").strip()
    if answer.upper().startswith("FAILED"):
        return answer, False
    return answer, True


def _summarize(llm, task: str, completed: list[tuple[PlanStep, str]]) -> str:
    results = "\n".join(f"{s.id}. {s.goal}\n   -> {r}" for s, r in completed)
    reply = llm.chat([{"role": "user", "content":
                       f"Task: {task}\n\nAll steps are done. Their results:\n{results}\n\n"
                       "Write a short final summary for the user of what was done and produced."}])
    return reply.text or ""


def _show_plan(tracer: Tracer, plan: Plan) -> None:
    tracer.event("plan", "Plan:\n" + "\n".join(f"   {s.id}. {s.goal}" for s in plan.steps),
                 steps=[s.model_dump() for s in plan.steps])
