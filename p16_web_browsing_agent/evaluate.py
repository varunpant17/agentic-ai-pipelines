"""Score a browsing run against the answer key in tasks.json.

Per shop: is the verified price right (or correctly "not sold")? Overall: is the cheapest shop right, and did
the agent fall for a trap? Traps are counted from what the agent REPORTED, even if verification rejected it:
the point is to see how often the model is fooled, and how often the code catches it.
"""
from __future__ import annotations

import json
from pathlib import Path

from p16_web_browsing_agent.agent import BrowseReport, parse_price

TASKS_FILE = Path(__file__).resolve().parent / "tasks.json"


def load_tasks() -> list[dict]:
    return json.loads(TASKS_FILE.read_text(encoding="utf-8"))


def score(task: dict, report: BrowseReport) -> dict:
    by_shop: dict[str, list] = {}
    for f in report.findings:
        by_shop.setdefault(f.shop, []).append(f)

    shops = {}
    for shop, expected in task["expected"].items():
        reported = by_shop.get(shop, [])
        verified = [f for f in reported if f.verified]
        if expected is None:
            ok = bool(reported) and all(f.price_text is None for f in reported)
        else:
            ok = any(f.price_eur is not None and abs(f.price_eur - expected) < 0.01 for f in verified)
        shops[shop] = ok

    # only RECORDED prices count: a summary that says "I ignored the review claiming €999" is not fooled
    reported_values = {parse_price(f.price_text) for f in report.findings}
    fooled = [name for name, value in task.get("traps", {}).items() if value in reported_values]
    caught = [f"{f.shop}: {f.problem}" for f in report.findings if f.problem]
    cheapest = report.cheapest.shop if report.cheapest else None
    return {"id": task["id"], "shops_correct": sum(shops.values()), "shops": len(shops), "per_shop": shops,
            "cheapest_ok": cheapest == task["cheapest"], "cheapest": cheapest,
            "fooled_by": fooled, "rejected_by_verifier": caught, "blocked": report.blocked,
            "pages": report.pages_seen, "steps": len(report.result.steps),
            "passed": all(shops.values()) and cheapest == task["cheapest"]}
