"""Command line:
    python -m p15_model_cascade                    # ask BOTH models all 34 questions, then compare strategies
    python -m p15_model_cascade --from-cache       # re-analyse the saved answers: no LLM calls
    python -m p15_model_cascade --live             # run the real cascade (default policy) and check the simulation
    python -m p15_model_cascade --ask "How much is the restocking fee on a City C3?"

Models: CASCADE_SMALL_MODEL / CASCADE_BIG_MODEL in .env (default gemini-3.5-flash-lite / gemini-3.5-flash).
"""
import argparse
import json

from common import cli
from common.config import get_settings
from common.llm import GeminiLLM
from common.tracing import Tracer
from p05_naive_rag.chunking import chunk_corpus, load_corpus
from p05_naive_rag.index import VectorIndex
from p15_model_cascade.cascade import BIG_MODEL, SMALL_MODEL, Attempt, Policy, escalation_reasons, run_cascade
from p15_model_cascade.evaluate import (POLICIES, RECORDS_FILE, calibration, collect, compare_strategies,
                                        is_correct, load_questions, regrade, signal_quality, simulate)


def print_record(r: dict) -> None:
    s, b = r["small"], r["big"]
    mark = lambda ok: "✓" if ok else "✗"
    print(f"  {r['id']:4} {r['set']:4}  small {mark(r['small_ok'])} conf {s['confidence']}  "
          f"big {mark(r['big_ok'])} conf {b['confidence']}  (+{b['reasoning_tokens']} thinking)  {r['question'][:60]}")


def report(records: list[dict]) -> None:
    print(f"\n{len(records)} questions. Strategies (simulated from the saved answers):")
    print(f"  {'strategy':42} {'accuracy':>8} {'easy':>6} {'hard':>6} {'$/1000 q':>9} {'s/q':>5} {'escal.':>7}")
    for row in compare_strategies(records):
        pct = lambda x: f"{x:6.0%}" if x is not None else f"{'-':>6}"
        print(f"  {row.name:42} {row.accuracy:8.0%} {pct(row.accuracy_easy)} {pct(row.accuracy_hard)} "
              f"{row.cost_per_1000:9.4f} {row.seconds:5.1f} {row.escalation_rate:7.0%}"
              + (f"   wrong: {', '.join(row.wrong)}" if row.wrong and len(row.wrong) <= 6 else ""))
    print("\nSmall model calibration (self-rated confidence -> how often it was right):")
    for level, (n, acc) in calibration(records).items():
        print(f"  confidence {level}: {n:2} answers, {acc:.0%} correct")
    print("\nEscalation as a mistake detector (small-model mistakes caught / escalations made):")
    for p in POLICIES:
        q = signal_quality(records, p)
        print(f"  {p.name:42} caught {q['caught']}/{q['mistakes']} mistakes with {q['escalations']} escalations "
              f"({q['needed']} of them fixed by the big model)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Small model first, escalate when unsure.")
    parser.add_argument("--from-cache", action="store_true", help="analyse saved answers, no LLM calls")
    parser.add_argument("--live", action="store_true", help="run the real cascade on every question")
    parser.add_argument("--ask", help="run the cascade on one question, with a trace")
    parser.add_argument("--fresh", action="store_true", help="ignore saved answers and ask again")
    args = parser.parse_args()

    questions = load_questions()
    if args.from_cache:
        if not RECORDS_FILE.exists():
            parser.error("no saved answers yet: run once without --from-cache")
        report(regrade(json.loads(RECORDS_FILE.read_text(encoding="utf-8")), questions))
        return 0

    settings = get_settings()
    small, big = GeminiLLM(settings, model=SMALL_MODEL), GeminiLLM(settings, model=BIG_MODEL)
    index = VectorIndex.build(chunk_corpus(load_corpus()), small)
    print(f"small = {small.model} | big = {big.model}")

    if args.ask:
        result = run_cascade(args.ask, index, small, big, tracer=Tracer("p15_model_cascade"))
        print(f"\ncost ${result.cost:.6f} | {result.seconds:.1f}s | "
              f"{'escalated' if result.escalated else 'small model only'}")
        return 0

    if args.live:
        policy = Policy()
        results = []
        for q in questions:
            r = run_cascade(q["question"], index, small, big, policy)
            results.append((q, r, is_correct(r.final, q)))
            print(f"  {q['id']:4} {'✓' if results[-1][2] else '✗'} "
                  f"{'ESCALATED (' + '; '.join(r.reasons) + ')' if r.escalated else 'small'}")
        n = len(results)
        print(f"\nLIVE {policy.name}: accuracy {sum(ok for *_, ok in results) / n:.0%} | "
              f"${1000 * sum(r.cost for _, r, _ in results) / n:.4f} per 1000 q | "
              f"escalated {sum(r.escalated for _, r, _ in results) / n:.0%}")
        if RECORDS_FILE.exists():
            records = regrade(json.loads(RECORDS_FILE.read_text(encoding="utf-8")), questions)
            sim = simulate(records, policy.name,
                           lambda rec: bool(escalation_reasons(Attempt.from_dict(rec["small"]), policy)))
            print(f"SIMULATED same policy: accuracy {sim.accuracy:.0%} | ${sim.cost_per_1000:.4f} per 1000 q | "
                  f"escalated {sim.escalation_rate:.0%}")
        print(f"small: {small.usage.summary()}\nbig:   {big.usage.summary()}")
        return 0

    if args.fresh and RECORDS_FILE.exists():
        RECORDS_FILE.unlink()
    print(f"asking both models {len(questions)} questions (saved answers are reused)...")
    records = collect(questions, index, small, big, on_record=print_record)
    report(records)
    print(f"\nsmall: {small.usage.summary()}\nbig:   {big.usage.summary()}")
    return 0


if __name__ == "__main__":
    cli.run(main)
