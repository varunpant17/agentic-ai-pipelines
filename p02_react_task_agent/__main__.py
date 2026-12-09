"""Command line:
    python -m p02_react_task_agent                      # the default task: TODO report
    python -m p02_react_task_agent "your own task"
"""
import argparse

from common import cli
from common.llm import GeminiLLM
from common.tracing import Tracer
from p02_react_task_agent.agent import DEFAULT_TASK, run
from p02_react_task_agent.tools import OUTPUT


def main() -> int:
    parser = argparse.ArgumentParser(description="A ReAct agent that explores a code workspace with file tools.")
    parser.add_argument("task", nargs="*", help="task for the agent (default: write a TODO report)")
    task = " ".join(parser.parse_args().task) or DEFAULT_TASK

    llm = GeminiLLM()
    tracer = Tracer("p02_react_task_agent")
    result = run(task, llm, tracer)

    print(f"\nstop reason: {result.stop_reason} | tool calls: {len(result.tool_calls)}")
    print(f"{llm.usage.summary()}\ntrace: {tracer.path}")
    if OUTPUT.exists():
        print("files in output/:", ", ".join(p.name for p in OUTPUT.iterdir()))
    return 0 if result.stop_reason == "answered" else 1


if __name__ == "__main__":
    cli.run(main)
