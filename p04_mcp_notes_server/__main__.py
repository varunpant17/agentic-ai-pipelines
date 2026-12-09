"""Command line:
    python -m p04_mcp_notes_server                       # demo: save two notes, then find one
    python -m p04_mcp_notes_server "what notes do I have about Kafka?"
    python -m p04_mcp_notes_server --inspect             # no LLM: show what the server offers
"""
import argparse
import asyncio

from mcp import ClientSession
from mcp.client.stdio import stdio_client

from common import cli
from common.llm import GeminiLLM
from common.tracing import Tracer
from p04_mcp_notes_server.agent import run, server_parameters

DEMO_TASK = ("Save a note titled 'Kafka idea' saying 'build an agent that consumes order events', tagged ideas. "
             "Save another titled 'Groceries' saying 'milk, rice, lentils', tagged home. "
             "Then tell me which of my notes are tagged ideas.")


async def inspect() -> None:
    """Talk to the server WITHOUT an LLM: exactly what a host app does at startup."""
    async with stdio_client(server_parameters()) as (read, write):
        async with ClientSession(read, write) as session:
            info = await session.initialize()
            print(f"server: {info.serverInfo.name} | protocol {info.protocolVersion}\n")
            for tool in (await session.list_tools()).tools:
                print(f"tool     {tool.name}: {tool.description.splitlines()[0]}")
            for resource in (await session.list_resources()).resources:
                print(f"resource {resource.uri}")
            for prompt in (await session.list_prompts()).prompts:
                print(f"prompt   {prompt.name}: {prompt.description}")


def main() -> int:
    parser = argparse.ArgumentParser(description="An agent using a notes MCP server.")
    parser.add_argument("task", nargs="*", help="what to ask (default: a short demo)")
    parser.add_argument("--inspect", action="store_true", help="list the server's tools/resources/prompts, no LLM")
    args = parser.parse_args()

    if args.inspect:
        asyncio.run(inspect())
        return 0
    llm = GeminiLLM()
    tracer = Tracer("p04_mcp_notes_server")
    result = asyncio.run(run(" ".join(args.task) or DEMO_TASK, llm, tracer))
    print(f"\nstop reason: {result.stop_reason} | tool calls: {result.tool_calls}")
    print(f"{llm.usage.summary()}\ntrace: {tracer.path}")
    return 0 if result.stop_reason == "answered" else 1


if __name__ == "__main__":
    cli.run(main)
