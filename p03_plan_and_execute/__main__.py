"""Command line:
    python -m p03_plan_and_execute                  # plan-and-execute on the TODO-report task
    python -m p03_plan_and_execute "your task"
    python -m p03_plan_and_execute --compare        # run p02 (ReAct) AND p03 on the same task, print a table
"""
import argparse
import time

from common import cli
from common.llm import GeminiLLM
from common.tracing import Tracer
from p02_react_task_agent import agent as react
from p02_react_task_agent.agent import DEFAULT_TASK
from p03_plan_and_execute import agent as plan_execute


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan first, execute step by step, re-plan on failure.")
    parser.add_argument("task", nargs="*", help="task (default: the TODO report from p02)")
    parser.add_argument("--compare", action="store_true", help="also run the p02 ReAct agent and compare")
    args = parser.parse_args()
    task = " ".join(args.task) or DEFAULT_TASK

    if not args.compare:
        llm = GeminiLLM()
        tracer = Tracer("p03_plan_and_execute")
        result = plan_execute.run(task, llm, tracer)
        print(f"\nstop reason: {result.stop_reason} | plans: {len(result.plans)} | tool calls: {len(result.tool_calls)}")
        print(f"{llm.usage.summary()}\ntrace: {tracer.path}")
        return 0 if result.stop_reason == "answered" else 1

    rows = []
    for name, module in [("ReAct (p02)", react), ("Plan-and-Execute (p03)", plan_execute)]:
        print(f"\n===== {name} =====")
        llm = GeminiLLM()
        started = time.perf_counter()
        result = module.run(task, llm, Tracer(f"p03_compare_{module.__name__.split('.')[0]}"))
        rows.append((name, result.stop_reason, len(result.tool_calls), llm.usage.calls,
                     llm.usage.input_tokens + llm.usage.output_tokens, time.perf_counter() - started))

    print("\n| approach | stop reason | tool calls | LLM calls | tokens | seconds |\n|---|---|---|---|---|---|")
    for name, stop, tools, calls, tokens, seconds in rows:
        print(f"| {name} | {stop} | {tools} | {calls} | {tokens} | {seconds:.0f} |")
    return 0


if __name__ == "__main__":
    cli.run(main)
