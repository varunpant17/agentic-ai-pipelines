"""Publish the sample stream (stream.json) to the bus, the way other services would emit their events."""
from __future__ import annotations

import json
from pathlib import Path

from p17_event_driven_agent.agent import RAW
from p17_event_driven_agent.events import EVENT, event_key

STREAM_FILE = Path(__file__).resolve().parent / "stream.json"


def load_stream() -> list[dict]:
    return json.loads(STREAM_FILE.read_text(encoding="utf-8"))


def key_for(item: dict) -> str:
    """Valid events use their entity key; a broken one still needs SOME key to be published."""
    try:
        return event_key(EVENT.validate_python(item["event"]))
    except Exception:
        return str(item.get("event", {}).get("event_id", "unknown")) if "event" in item else "unknown"


def publish_stream(bus, stream: list[dict] | None = None) -> int:
    stream = load_stream() if stream is None else stream
    for item in stream:
        value = item["raw"] if "raw" in item else item["event"]
        bus.publish(RAW, key_for(item), value)
    return len(stream)
