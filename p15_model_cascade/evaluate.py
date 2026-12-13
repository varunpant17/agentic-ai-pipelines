"""Measure the cascade: accuracy vs cost for small-only, big-only, several escalation policies and an oracle.

The trick that keeps this cheap: ask BOTH models every question ONCE and save the answers ("records").
Every strategy is then SIMULATED from the records, without new calls:
- small-only = the small answers; big-only = the big answers;
- a cascade = the small answer, or (if the policy escalates) the big answer, paying for both calls;
- the ORACLE escalates exactly the questions the small model got wrong. It needs the answer key, so it
  is impossible in production, but it shows the best any escalation signal could do.

So comparing 10 policies costs the same as comparing 1. The simulation assumes the big model would give the
same answer inside the cascade as it did here, which holds because both see identical inputs (and
`--live` checks it for real).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from p05_naive_rag.index import VectorIndex
from p05_naive_rag.rag import load_questions as load_easy
from p15_model_cascade.cascade import TOP_K, Attempt, Policy, ask, escalation_reasons

HERE = Path(__file__).resolve().parent
HARD_FILE = HERE / "hard_questions.json"
RECORDS_FILE = HERE / "storage" / "records.json"        # gitignored: re-analyse later without new calls


def load_questions() -> list[dict]:
    """22 easy questions (shared with projects 05-07) + 12 hard ones (calculations, combining facts)."""
    easy = [{**q, "set": "easy"} for q in load_easy()]
    hard = [{**q, "set": "hard"} for q in json.loads(HARD_FILE.read_text(encoding="utf-8"))]
    return easy + hard


def is_correct(attempt: Attempt, question: dict) -> bool:
    """Keyword grading (explainable and free). Hard questions mostly have one exact number as the answer,
    and `answer_not_contains` catches typical wrong calculations (e.g. adding a fee that doesn't apply)."""
    if not question["expected_docs"]:                     # unanswerable: the right answer is "I don't know"
        return not attempt.found
    text = attempt.answer.lower()
    return (attempt.found and any(s.lower() in text for s in question["answer_contains"])
            and not any(s.lower() in text for s in question.get("answer_not_contains", [])))


# --------------------------------------------------------------------------- 1. collect (the only LLM calls)
def collect(questions: list[dict], index: VectorIndex, small, big, *, k: int = TOP_K,
            path: Path | None = RECORDS_FILE, on_record: Callable[[dict], None] | None = None) -> list[dict]:
    """Ask both models every question. Records are saved after EACH question, and questions already in the
    file are skipped: if the daily quota runs out, the next run continues where this one stopped."""
    done = {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))} if path and path.exists() else {}
    records = []
    for q in questions:
        if q["id"] in done:
            records.append(done[q["id"]])
            continue
        hits = index.search(q["question"], k)
        s, b = ask(small, q["question"], hits), ask(big, q["question"], hits)
        record = {"id": q["id"], "set": q["set"], "question": q["question"],
                  "small": s.to_dict(), "big": b.to_dict(), "small_ok": is_correct(s, q), "big_ok": is_correct(b, q)}
        records.append(record)
        done[q["id"]] = record
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(list(done.values()), indent=1, ensure_ascii=False), encoding="utf-8")
        if on_record:
            on_record(record)
    return records


def regrade(records: list[dict], questions: list[dict]) -> list[dict]:
    """Re-apply the grader to saved answers (after fixing a grading rule, no new calls needed)."""
    by_id = {q["id"]: q for q in questions}
    for r in records:
        q = by_id[r["id"]]
        r["small_ok"] = is_correct(Attempt.from_dict(r["small"]), q)
        r["big_ok"] = is_correct(Attempt.from_dict(r["big"]), q)
    return records


# --------------------------------------------------------------------------- 2. simulate strategies
@dataclass
class Summary:
    name: str
    accuracy: float
    accuracy_easy: float | None      # None = no questions of that set yet
    accuracy_hard: float | None
    cost_per_1000: float          # USD per 1,000 questions
    seconds: float                # average model time per question
    escalation_rate: float
    wrong: list[str]


Strategy = Callable[[dict], bool]     # record -> escalate?


def simulate(records: list[dict], name: str, escalate: Strategy) -> Summary:
    """`escalate(record)` decides per question; "small only" never escalates, "big only" skips the small call."""
    oks, costs, seconds, escalations, wrong = [], [], [], 0, []
    sets: dict[str, list[bool]] = {"easy": [], "hard": []}
    for r in records:
        small, big = Attempt.from_dict(r["small"]), Attempt.from_dict(r["big"])
        if name == "big only":
            ok, cost, secs = r["big_ok"], big.cost, big.seconds
        elif escalate(r):
            ok, cost, secs = r["big_ok"], small.cost + big.cost, small.seconds + big.seconds
            escalations += 1
        else:
            ok, cost, secs = r["small_ok"], small.cost, small.seconds
        oks.append(ok)
        sets.setdefault(r["set"], []).append(ok)
        costs.append(cost)
        seconds.append(secs)
        if not ok:
            wrong.append(r["id"])
    n = len(records) or 1
    rate = lambda xs: sum(xs) / len(xs) if xs else None
    return Summary(name, rate(oks) or 0.0, rate(sets["easy"]), rate(sets["hard"]), 1000 * sum(costs) / n,
                   sum(seconds) / n, escalations / n, wrong)


POLICIES = [
    Policy(min_confidence=0, escalate_if_not_found=True, escalate_if_no_citations=True),
    Policy(min_confidence=4),
    Policy(min_confidence=5),
    Policy(min_confidence=5, escalate_if_not_found=False),
]


def compare_strategies(records: list[dict], policies: list[Policy] = POLICIES) -> list[Summary]:
    small_of = lambda r: Attempt.from_dict(r["small"])
    rows = [simulate(records, "small only", lambda r: False),
            simulate(records, "big only", lambda r: True)]
    rows += [simulate(records, p.name, lambda r, p=p: bool(escalation_reasons(small_of(r), p))) for p in policies]
    rows.append(simulate(records, "oracle (knows the answers)", lambda r: not r["small_ok"]))
    return rows


# --------------------------------------------------------------------------- 3. is the confidence signal any good?
def calibration(records: list[dict]) -> dict[int, tuple[int, float]]:
    """For each self-rated confidence level of the SMALL model: (how many answers, share correct).
    Well calibrated = accuracy rises with confidence. If confidence-5 answers are often wrong,
    self-confidence alone is a poor escalation signal."""
    levels: dict[int, list[bool]] = {}
    for r in records:
        levels.setdefault(r["small"]["confidence"], []).append(r["small_ok"])
    return {c: (len(v), sum(v) / len(v)) for c, v in sorted(levels.items())}


def signal_quality(records: list[dict], policy: Policy) -> dict:
    """Treat escalation as a detector of small-model mistakes: how many mistakes does it catch (recall),
    and how many of its escalations were needed (precision)? Every unneeded escalation is wasted money."""
    flagged = [bool(escalation_reasons(Attempt.from_dict(r["small"]), policy)) for r in records]
    mistakes = [not r["small_ok"] for r in records]
    caught = sum(f and m for f, m in zip(flagged, mistakes))
    return {"mistakes": sum(mistakes), "caught": caught, "escalations": sum(flagged),
            "needed": sum(f and m and r["big_ok"] for f, m, r in zip(flagged, mistakes, records))}
