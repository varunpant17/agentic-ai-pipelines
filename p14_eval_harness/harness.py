"""The harness: run a system on golden cases, score every case, save a baseline, catch regressions.

    cases (JSON) ──► SYSTEM (any function: input -> output dict) ──► evaluators ──► SuiteResult
                                                                                       │
                              baselines/<suite>.json (committed to git) ◄── --save-baseline
                                                                                       │
                              compare(baseline, current) ──► regressions? ──► exit code 1 (fails CI)

A "regression" is a case that passed in the baseline and fails now. Average scores hide them: a change
can fix two cases and break one, and the pass rate still goes up while a customer-facing answer broke.
So we compare CASE BY CASE.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from p14_eval_harness.evaluators import Evaluator, Score

System = Callable[[str], dict]          # input text -> {"answer": ..., optional "citations", "trajectory"}


@dataclass
class CaseResult:
    id: str
    passed: bool
    scores: list[Score]
    answer: str
    calls: int = 0
    tokens: int = 0
    seconds: float = 0.0


@dataclass
class SuiteResult:
    suite: str
    config: dict
    cases: list[CaseResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return sum(c.passed for c in self.cases) / len(self.cases) if self.cases else 0.0

    def metrics(self) -> dict:
        n = len(self.cases) or 1
        per_evaluator: dict[str, list[bool]] = {}
        for c in self.cases:
            for s in c.scores:
                per_evaluator.setdefault(s.name, []).append(s.passed)
        return {"pass_rate": round(self.pass_rate, 3),
                "evaluators": {k: f"{sum(v)}/{len(v)}" for k, v in per_evaluator.items()},
                "llm_calls_per_case": round(sum(c.calls for c in self.cases) / n, 2),
                "tokens_per_case": round(sum(c.tokens for c in self.cases) / n),
                "seconds_per_case": round(sum(c.seconds for c in self.cases) / n, 2)}

    def to_json(self) -> dict:
        return {"suite": self.suite, "config": self.config, "metrics": self.metrics(),
                "cases": {c.id: {"passed": c.passed, "answer": c.answer[:300],
                                 "scores": {s.name: {"passed": s.passed, "detail": s.detail[:200]} for s in c.scores}}
                          for c in self.cases}}


def run_suite(name: str, config: dict, cases: list[dict], system: System, evaluators: list[Evaluator],
              llm=None, on_case: Callable[[CaseResult], None] | None = None) -> SuiteResult:
    """`llm` is the SYSTEM's client, used only to measure its cost (the judge has its own client)."""
    result = SuiteResult(name, config)
    for case in cases:
        calls, tokens = (llm.usage.calls, llm.usage.input_tokens + llm.usage.output_tokens) if llm else (0, 0)
        started = time.perf_counter()
        output = system(case["input"])
        seconds = time.perf_counter() - started
        expected = {"question": case["input"], **case["expected"]}
        scores = [s for s in (evaluate(expected, output) for evaluate in evaluators) if s is not None]
        case_result = CaseResult(
            case["id"], all(s.passed for s in scores), scores, output.get("answer") or "",
            (llm.usage.calls - calls) if llm else 0,
            (llm.usage.input_tokens + llm.usage.output_tokens - tokens) if llm else 0, seconds)
        result.cases.append(case_result)
        if on_case:
            on_case(case_result)
    return result


# --------------------------------------------------------------------------- baselines
def save_baseline(result: SuiteResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_json(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@dataclass
class Comparison:
    regressions: list[str]      # passed before, fail now
    fixes: list[str]            # failed before, pass now
    new_cases: list[str]
    metric_changes: dict

    @property
    def ok(self) -> bool:
        return not self.regressions


def compare(baseline: dict, current: SuiteResult) -> Comparison:
    before = baseline["cases"]
    now = {c.id: c.passed for c in current.cases}
    regressions = [i for i, p in now.items() if i in before and before[i]["passed"] and not p]
    fixes = [i for i, p in now.items() if i in before and not before[i]["passed"] and p]
    new_cases = [i for i in now if i not in before]
    old_m, new_m = baseline["metrics"], current.metrics()
    changes = {k: (old_m.get(k), new_m[k]) for k in ("pass_rate", "llm_calls_per_case", "tokens_per_case")
               if old_m.get(k) != new_m[k]}
    return Comparison(regressions, fixes, new_cases, changes)


