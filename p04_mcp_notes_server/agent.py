"""An agent whose tools live in a SEPARATE PROCESS and are discovered over MCP.

Compare with p01/p02: the loop is identical. Two things changed:
1. The tool menu is DISCOVERED from the server at startup (list_tools), not imported.
2. Each tool call is SENT to the server (call_tool), not run in this process.

So any MCP server (GitHub, a database, your filesystem …) plugs into this same agent
with zero code changes: that is the point of a protocol.
"""
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client

from common.llm import tool_message
from common.schema import clean_schema
from common.tracing import NullTracer, Tracer

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_STEPS = 8

SYSTEM_PROMPT = """You are a personal notes assistant. Your tools come from a notes server.
Use them to save, find and delete notes. Search before answering questions about notes:
never invent note contents. Only delete when the user explicitly asks. Be brief."""


def server_parameters(db_path: Path | None = None) -> StdioServerParameters:
    """How to start the server: `python -m p04_mcp_notes_server.server`, from the repo root."""
    env = get_default_environment()       # a minimal, safe environment (no secrets are passed on)
    if db_path is not None:
        env["NOTES_DB"] = str(db_path)
    return StdioServerParameters(command=sys.executable, args=["-m", "p04_mcp_notes_server.server"],
                                 cwd=str(REPO_ROOT), env=env)


def to_openai_tool(mcp_tool) -> dict:
    """An MCP tool description -> the OpenAI tool format our LLM client sends."""
    return {"type": "function", "function": {
        "name": mcp_tool.name,
        "description": mcp_tool.description or "",
        "parameters": clean_schema(mcp_tool.inputSchema or {"type": "object", "properties": {}}),
    }}


async def call_mcp_tool(session: ClientSession, name: str, raw_arguments: str) -> dict:
    """Send one tool call to the server. Always returns {"result": ...} or {"error": ...}."""
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as e:
        return {"error": f"arguments are not valid JSON: {e}"}
    response = await session.call_tool(name, arguments)
    text = "\n".join(part.text for part in response.content if getattr(part, "text", None))
    if response.isError:
        return {"error": text or "tool failed"}
    structured = response.structuredContent
    if structured is not None:
        # FastMCP wraps non-dict return values (like a list) as {"result": value}: unwrap it once.
        if isinstance(structured, dict) and set(structured) == {"result"}:
            structured = structured["result"]
        return {"result": structured}
    try:  # unstructured results usually carry JSON text: turn it back into data
        return {"result": json.loads(text)}
    except json.JSONDecodeError:
        return {"result": text}  # a plain-text tool: fine as it is


@dataclass
class RunResult:
    answer: str | None
    stop_reason: str
    discovered_tools: list[str] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)


async def run(task: str, llm, tracer: Tracer | None = None, db_path: Path | None = None) -> RunResult:
    tracer = tracer or NullTracer()
    tracer.event("question", task)

    # `async with` starts the server process, and stops it when the block ends (even on errors).
    async with stdio_client(server_parameters(db_path)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()                                   # handshake
            mcp_tools = (await session.list_tools()).tools               # DISCOVERY
            tools = [to_openai_tool(t) for t in mcp_tools]
            result = RunResult(None, "max_steps", [t.name for t in mcp_tools])
            tracer.event("info", f"Discovered over MCP: {', '.join(result.discovered_tools)}")

            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task}]
            for _ in range(MAX_STEPS):                                   # the same loop as p01/p02
                response = llm.chat(messages, tools=tools)
                messages.append(response.as_message())
                if not response.tool_calls:
                    tracer.event("answer", response.text or "")
                    result.answer, result.stop_reason = response.text, "answered"
                    return result
                for call in response.tool_calls:
                    tracer.event("tool_call", f"{call.name}({call.arguments})  → sent to the MCP server")
                    outcome = await call_mcp_tool(session, call.name, call.arguments)
                    result.tool_calls.append(call.name)
                    tracer.event("tool_result", str(outcome)[:200])
                    messages.append(tool_message(call.id, outcome))

            tracer.event("warning", f"Stopped after MAX_STEPS={MAX_STEPS}.")
            return result
