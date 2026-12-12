"""Command line:
    python -m p10_writer_critic                       # watch the loop on one task (product_blurb)
    python -m p10_writer_critic --task theft_email
    python -m p10_writer_critic --eval                # one-shot vs reflection on all 3 tasks + blind judge
"""
import argparse
import json
from pathlib import Path

from common import cli
from common.llm import GeminiLLM
from common.tracing import Tracer
from p10_writer_critic.checks import Task, check, word_count
from p10_writer_critic.judge import compare
from p10_writer_critic.reflection import reflect

TASKS_FILE = Path(__file__).resolve().parent / "tasks.json"


def load_tasks() -> dict[str, Task]:
    return {t["id"]: Task(**t) for t in json.loads(TASKS_FILE.read_text(encoding="utf-8"))}


def show(task: Task, llm, tracer) -> None:
    result = reflect(task, llm, tracer=tracer)
    print(f"\nfirst draft ({word_count(result.rounds[0].draft)} words):\n{result.rounds[0].draft}\n")
    if result.best is not result.rounds[0]:
        print(f"best draft ({word_count(result.best.draft)} words):\n{result.best.draft}\n")
    print(f"stop reason: {result.stop_reason} | rounds: {len(result.rounds)} | "
          f"rules broken: first {len(result.rounds[0].problems)} -> best {len(result.best.problems)}")


def evaluate(tasks: dict[str, Task], llm) -> None:
    rows, verdicts = [], []
    for task in tasks.values():
        calls_before = llm.usage.calls
        result = reflect(task, llm)
        reflect_calls = llm.usage.calls - calls_before
        one_shot = result.rounds[0].draft           # the first draft IS the one-shot baseline
        verdict = compare(task, one_shot, result.best.draft, llm)
        verdicts.append(verdict)
        rows.append((task.id, len(check(one_shot, task)), len(result.best.problems), len(result.rounds) - 1,
                     result.stop_reason, reflect_calls, verdict))
    print(f"\n{'task':15} {'rules broken':>14} {'revisions':>9} {'stop':>15} {'LLM calls':>9}  judge prefers")
    for task_id, first, best, revisions, stop, calls, verdict in rows:
        print(f"{task_id:15} {first:>6} -> {best:<5} {revisions:>9} {stop:>15} {calls:>9}  {verdict}")
    print(f"\nreflection won {verdicts.count('candidate')}, one-shot won {verdicts.count('baseline')}, "
          f"ties {verdicts.count('tie')} (each verdict = 2 judge calls, order swapped)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Writer-critic reflection loop.")
    parser.add_argument("--task", default="product_blurb", help="task id from tasks.json")
    parser.add_argument("--eval", action="store_true", help="compare one-shot and reflection on every task")
    args = parser.parse_args()

    tasks = load_tasks()
    if args.task not in tasks:
        parser.error(f"unknown task {args.task!r}; choose from {', '.join(tasks)}")
    llm = GeminiLLM()
    tracer = Tracer("p10_writer_critic")
    if args.eval:
        evaluate(tasks, llm)
    else:
        show(tasks[args.task], llm, tracer)
    print(f"\n{llm.usage.summary()}\ntrace: {tracer.path}")
    return 0


if __name__ == "__main__":
    cli.run(main)
