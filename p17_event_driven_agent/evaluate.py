"""Score a run against the answer key in stream.json: the right action per event, duplicates skipped,
poison messages dead-lettered, and nothing done twice."""
from __future__ import annotations

import json

from p17_event_driven_agent.agent import DLQ, ActionStore


def score(stream: list[dict], store: ActionStore, bus) -> dict:
    dead = [json.loads(m.value)["original"] for m in bus.messages(DLQ)]
    rows, seen = [], set()
    for item in stream:
        expected = item["expected"]
        eid = item.get("event", {}).get("event_id") if "event" in item else None
        if expected == "dead_letter":
            raw = item.get("raw") or json.dumps(item["event"], ensure_ascii=False)
            ok, got = raw in dead, "dead_letter" if raw in dead else "not dead-lettered"
        elif expected == "duplicate":
            ok, got = eid in seen, "skipped" if eid in seen else "?"
        else:
            decision = store.done.get(eid)
            got = decision.action if decision else "missing"
            ok = got == expected
            seen.add(eid)
        rows.append({"id": eid or "(raw)", "expected": expected, "got": got, "ok": ok,
                     "route": getattr(store.done.get(eid), "route", "-")})
    decisions = [json.loads(m.value)["event_id"] for m in bus.messages("events.decisions")]
    return {"rows": rows, "correct": sum(r["ok"] for r in rows), "total": len(rows),
            "acted_twice": sorted({e for e in decisions if decisions.count(e) > 1}
                                  | {f"dead letter {d[:40]}" for d in dead if dead.count(d) > 1})}
