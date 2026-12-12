"""ReAct = REASON + ACT. The same loop as project 01, given a real multi-step task.

    THOUGHT      the model writes what it knows and what it will do next
    ACTION       it calls ONE tool
    OBSERVATION  it reads the result ... and decides again

New compared with project 01:
- the model's THOUGHT is printed, so you can follow its reasoning
- a STOP REASON: answered, hit the step limit, or too many errors in a row
- ERROR RECOVERY: a failed tool returns an error the model can react to; but if it keeps
  failing, we stop instead of burning money
"""
from dataclasses import dataclass, field

from common.llm import tool_message
from common.tracing import NullTracer, Tracer
from p02_react_task_agent.tools import TOOLS

SYSTEM_PROMPT = """You are a careful task agent working in a small code workspace.

Work in a loop. Before EVERY tool call, write one short THOUGHT: what you know, what you still
need, and what you will do next. Then call exactly one tool. Read its result and adapt.

Rules:
- Explore before you act: list or search first, then read only the files you need.
- Never guess what a file contains: read it.
- If a tool returns an error, read the message and try something different.
- You may write files ONLY to the output folder, and ONLY when the task asks for a file. A question
  just needs an answer, not a report.
- If the sandbox refuses a path, don't try other routes to the same place: explain and stop.
- When the task is complete, reply with a short summary of what you did. No tool call."""

DEFAULT_TASK = (
    "Find every TODO and FIXME comment in the workspace. Write output/todo_report.md containing a "
    "markdown table with columns: file, line, type (TODO/FIXME), text, and a priority (high/medium/low) "
    "with one-line reasoning. Security and data-loss issues are high. End with a 2-line summary."
)

MAX_STEPS = 15                 # multi-step tasks need more room than the calculator
MAX_ERRORS_IN_A_ROW = 3        # stop if the agent keeps failing: it is stuck


@dataclass
class RunResult:
    answer: str | None
    stop_reason: str                      # "answered" | "max_steps" | "too_many_errors"
    tool_calls: list[str] = field(default_factory=list)


def run(task: str, llm, tracer: Tracer | None = None) -> RunResult:
    tracer = tracer or NullTracer()
    tracer.event("question", task)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task}]
    tool_calls: list[str] = []
    errors_in_a_row = 0

    for _ in range(MAX_STEPS):
        response = llm.chat(messages, tools=TOOLS.schemas())
        messages.append(response.as_message())

        if not response.tool_calls:                                   # REASON → done
            tracer.event("answer", response.text or "")
            return RunResult(response.text, "answered", tool_calls)

        if response.text:                                             # REASON (the thought)
            tracer.event("thought", response.text.strip())

        for call in response.tool_calls:                              # ACT
            tracer.event("tool_call", f"{call.name}({call.arguments})")
            result = TOOLS.execute(call.name, call.arguments)
            tool_calls.append(call.name)
            tracer.event("tool_result", _short(result))               # OBSERVE
            messages.append(tool_message(call.id, result))

            errors_in_a_row = errors_in_a_row + 1 if "error" in result else 0
            if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
                tracer.event("warning", f"Stopped: {errors_in_a_row} tool errors in a row, the agent is stuck.")
                return RunResult(None, "too_many_errors", tool_calls)

    tracer.event("warning", f"Stopped: reached MAX_STEPS={MAX_STEPS}.")
    return RunResult(None, "max_steps", tool_calls)


def _short(result: dict, limit: int = 160) -> str:
    text = str(result)
    return text if len(text) <= limit else text[:limit] + " …"
