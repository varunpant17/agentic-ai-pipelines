"""The tool loop from project 02, packaged so later projects can reuse it.

    while not done:
        ask the model (with the tool menu)
        no tool calls?  -> that's the final answer, stop
        tool calls?     -> run each one, append results, loop again

Read p01 and p02 first: they write this loop by hand so you understand every line.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Literal

from common.llm import tool_message
from common.tools import ToolRegistry
from common.tracing import NullTracer, Tracer

# A hook that runs BEFORE every tool call. Return (True, "") to allow it,
# or (False, "reason") to block it. Project 13 (guardrails) plugs in here.
BeforeTool = Callable[[str, dict], tuple[bool, str]]


@dataclass
class Step:
    """One tool call the agent made: what it asked for and what it got back."""
    tool: str
    arguments: str
    result: dict
    thought: str | None = None


@dataclass
class AgentResult:
    answer: str | None
    stop_reason: Literal["answered", "max_steps"]
    steps: list[Step] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)

    @property
    def tools_used(self) -> list[str]:
        return [s.tool for s in self.steps]


def run_tool_loop(llm, messages: list[dict], registry: ToolRegistry, *, max_steps: int = 10,
                  tracer: Tracer | None = None, before_tool: BeforeTool | None = None) -> AgentResult:
    """Run the agent until it answers or hits `max_steps` model calls. `messages` is not modified."""
    tracer = tracer or NullTracer()
    history = list(messages)
    steps: list[Step] = []

    for _ in range(max_steps):
        resp = llm.chat(history, tools=registry.schemas())
        history.append(resp.as_message())

        if not resp.tool_calls:  # no tool requested: this is the final answer
            tracer.event("answer", resp.text or "", tokens=resp.input_tokens + resp.output_tokens)
            return AgentResult(resp.text, "answered", steps, history)

        if resp.text:
            tracer.event("thought", resp.text)
        for call in resp.tool_calls:
            tracer.event("tool_call", f"{call.name}({call.arguments})", tool=call.name)
            allowed, reason = (True, "")
            if before_tool is not None:
                try:
                    allowed, reason = before_tool(call.name, json.loads(call.arguments or "{}"))
                except json.JSONDecodeError:
                    allowed, reason = False, "arguments are not valid JSON"
            if allowed:
                result = registry.execute(call.name, call.arguments)
            else:
                result = {"error": f"blocked by policy: {reason}"}
                tracer.event("blocked", f"{call.name} blocked: {reason}", tool=call.name)
            tracer.event("tool_result", _preview(result), tool=call.name, ok="error" not in result)
            steps.append(Step(call.name, call.arguments, result, resp.text))
            history.append(tool_message(call.id, result))

    tracer.event("warning", f"stopped: reached max_steps={max_steps} without a final answer")
    return AgentResult(None, "max_steps", steps, history)


def _preview(result: dict, limit: int = 200) -> str:
    text = json.dumps(result, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + " …"
