"""Tracing: record every step of an agent run.

Each event is printed as one readable line AND appended as one JSON line to
`runs/<project>/<timestamp>.jsonl`. The JSON file is what you'd send to a real
observability tool (LangFuse, LangSmith, OpenTelemetry); here you can open it
in any editor to see exactly what happened, in order, with timings.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

ICONS = {"question": "❓", "thought": "💭", "tool_call": "🔧", "tool_result": "📦", "answer": "✅",
         "warning": "⚠️ ", "plan": "🗺️ ", "info": "ℹ️ ", "blocked": "🛑", "score": "📊", "decision": "🔀"}


class Tracer:
    def __init__(self, project: str, *, verbose: bool = True, save: bool = True):
        self.project = project
        self.verbose = verbose
        self.events: list[dict[str, Any]] = []
        self._started = time.perf_counter()
        self.path: Path | None = None
        if save:
            folder = REPO_ROOT / "runs" / project
            folder.mkdir(parents=True, exist_ok=True)
            self.path = folder / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"

    def event(self, kind: str, message: str = "", **data: Any) -> None:
        record = {"t": round(time.perf_counter() - self._started, 3), "kind": kind, "message": message, **data}
        self.events.append(record)
        if self.verbose:
            icon = ICONS.get(kind, "•")
            print(f"{icon} {message}" if message else f"{icon} {kind} {data}")
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


class NullTracer(Tracer):
    """A tracer that records in memory only: no printing, no files. Used by tests and evals."""

    def __init__(self, project: str = "null"):
        super().__init__(project, verbose=False, save=False)
