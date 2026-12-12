"""Command line:
    python -m p14_eval_harness rag                       # evaluate project 05's RAG on 10 golden cases
    python -m p14_eval_harness rag --save-baseline       # ... and store the result as the baseline
    python -m p14_eval_harness rag --k 1 --compare       # evaluate a CHANGE and compare: regressions fail
    python -m p14_eval_harness agent                     # evaluate project 02's agent (outcome + trajectory)
    python -m p14_eval_harness rag --no-judge            # deterministic checks only (cheaper)

Exit code 1 when --compare finds a regression: put this command in CI to block bad changes.
"""
import argparse
import json

from common import cli
from common.llm import GeminiLLM
from p14_eval_harness.evaluators import DETERMINISTIC, make_llm_judge
from p14_eval_harness.harness import compare, run_suite, save_baseline
from p14_eval_harness.suites import BASELINES, agent_system, load_cases, rag_system


def print_case(case) -> None:
    failed = [f"{s.name} ({s.detail})" for s in case.scores if not s.passed]
    print(f"  {case.id:4} {'PASS' if case.passed else 'FAIL'}  calls {case.calls:>2}  "
          + (f"failed: {'; '.join(failed)[:150]}" if failed else ""))


def judge_agreement(result) -> str:
    """How often the keyword check and the LLM judge agree: disagreements are worth reading."""
    pairs = [({s.name: s for s in c.scores}, c.id) for c in result.cases]
    both = [(s["contains"].passed, s["llm_judge"].passed, cid) for s, cid in pairs if "contains" in s and "llm_judge" in s]
    if not both:
        return ""
    disagree = [cid for k, j, cid in both if k != j]
    return f"keyword check vs LLM judge: agree on {len(both) - len(disagree)}/{len(both)}" + \
           (f" (disagree: {', '.join(disagree)})" if disagree else "")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluation harness with regression checks.")
    parser.add_argument("suite", choices=["rag", "agent"])
    parser.add_argument("--k", type=int, default=4, help="rag: chunks retrieved (try 1 to cause regressions)")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument("--save-baseline", action="store_true", help="store this run as the baseline")
    parser.add_argument("--compare", action="store_true", help="compare with the stored baseline")
    args = parser.parse_args()

    llm, judge_llm = GeminiLLM(), GeminiLLM()       # separate clients: system cost and judge cost stay apart
    if args.suite == "rag":
        system, config = rag_system(llm, args.k), {"k": args.k, "model": llm.model}
    else:
        system, config = agent_system(llm), {"model": llm.model}
    evaluators = DETERMINISTIC + ([] if args.no_judge else [make_llm_judge(judge_llm)])

    cases = load_cases(args.suite)
    print(f"suite {args.suite} | {len(cases)} cases | config {config}")
    result = run_suite(args.suite, config, cases, system, evaluators, llm=llm, on_case=print_case)
    print(f"\n{json.dumps(result.metrics(), indent=1)}")
    if agreement := judge_agreement(result):
        print(agreement)
    print(f"system: {llm.usage.summary()}\njudge:  {judge_llm.usage.summary()}")

    baseline_path = BASELINES / f"{args.suite}.json"
    if args.compare:
        if not baseline_path.exists():
            parser.error("no baseline yet: run once with --save-baseline")
        comparison = compare(json.loads(baseline_path.read_text(encoding="utf-8")), result)
        print(f"\nvs baseline: regressions {comparison.regressions or 'none'} | fixed {comparison.fixes or 'none'}"
              f" | metric changes {comparison.metric_changes or 'none'}")
        if not comparison.ok:
            print("❌ REGRESSION: cases that passed before now fail (baseline NOT updated)")
            return 1
        print("✅ no regressions")
    if args.save_baseline:                 # after comparing: never overwrite the baseline you compare against
        save_baseline(result, baseline_path)
        print(f"\nbaseline saved: {baseline_path.relative_to(BASELINES.parent.parent)}")
    return 0


if __name__ == "__main__":
    cli.run(main)
