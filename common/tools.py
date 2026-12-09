"""Tools an agent can call: a function + a Pydantic model describing its arguments.

The Pydantic model is the SINGLE SOURCE OF TRUTH:
1. it generates the tool's JSON schema (the "menu" the model reads), and
2. it validates the model's arguments before the function ever runs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from common.schema import llm_schema


@dataclass(frozen=True)
class Tool:
    name: str
    description: str          # the model reads this to decide WHEN to use the tool: write it carefully
    args: type[BaseModel]     # argument model: schema + validation
    fn: Callable[..., Any]    # the real Python function; receives the validated arguments
    side_effect: bool = False  # True = changes the world (writes, sends, pays): guardrails treat it specially

    def schema(self) -> dict:
        """The OpenAI-format tool definition."""
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": llm_schema(self.args)}}


class ToolRegistry:
    """Holds the tools, produces the menu, and runs a requested tool safely."""

    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def execute(self, name: str, raw_arguments: str) -> dict:
        """Run a tool and ALWAYS return {"result": ...} or {"error": ...}.

        A bad tool name, invalid JSON, wrong arguments or a crashing tool all become an
        error dict the model can read and recover from, instead of crashing the agent.
        """
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"unknown tool '{name}'. Available tools: {', '.join(self._tools)}"}
        try:
            data = json.loads(raw_arguments or "{}")
            args = tool.args.model_validate(data)
        except json.JSONDecodeError as e:
            return {"error": f"arguments for {name} are not valid JSON: {e}"}
        except ValidationError as e:
            problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
            return {"error": f"invalid arguments for {name}: {problems}"}
        try:
            return {"result": tool.fn(**args.model_dump())}
        except Exception as e:  # the tool itself failed: report it, keep the agent alive
            return {"error": f"{type(e).__name__}: {e}"}
