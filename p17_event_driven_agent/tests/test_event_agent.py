"""Offline tests for project 17: the bus semantics, validation, rules, LLM triage policy, idempotency, crashes."""
import json

import pytest

from common.llm import FakeLLM, LLMResponse
from p17_event_driven_agent.agent import (DECISIONS, DLQ, GROUP, RAW, ActionStore, SimulatedCrash, TriageAgent,
                                          decide_by_rules)
from p17_event_driven_agent.bus import InMemoryBus
from p17_event_driven_agent.evaluate import score
from p17_event_driven_agent.events import EVENT
from p17_event_driven_agent.producer import load_stream, publish_stream


def triage(intent, urgency="normal", reply="Thanks, we're on it."):
    return json.dumps({"intent": intent, "urgency": urgency, "reply": reply})


# The 5 support messages in stream.json, in partition order is unknown, so answer by content.
def responder(messages, tools, schema):
    text = messages[-1]["content"].lower()
    if "refund" in text:
        return triage("refund_request")
    if "brake" in text:
        return triage("technical_problem", "high")
    if "arrive" in text:
        return triage("delivery_question", "low")
    return triage("complaint", "high")


# --------------------------------------------------------------------------- the bus
def test_same_key_same_partition_and_commits():
    bus = InMemoryBus(partitions=3)
    for i in range(4):
        bus.publish("t", "order-1", {"n": i})
    bus.publish("t", "order-2", {"n": 9})
    order1 = [m for m in bus.messages("t") if m.key == "order-1"]
    assert len({m.partition for m in order1}) == 1 and [m.offset for m in order1] == [0, 1, 2, 3]
    assert bus.lag("t", "g") == 5
    first = next(iter(bus.poll("t", "g")))
    bus.commit("g", first)
    assert bus.lag("t", "g") == 4
    assert first not in list(bus.poll("t", "g"))         # committed messages are not delivered again
    assert len(list(bus.poll("t", "other-group"))) == 5    # each group has its own offsets


# --------------------------------------------------------------------------- validation and rules
def test_event_validation():
    good = EVENT.validate_python({"event_id": "e1", "type": "payment.failed", "occurred_at": "t", "order_id": "O",
                                  "customer": "c", "amount_eur": 10, "attempt": 1})
    assert type(good).__name__ == "PaymentFailed"
    with pytest.raises(Exception):
        EVENT.validate_python({"event_id": "e1", "type": "payment.failed", "occurred_at": "t", "order_id": "O",
                               "customer": "c", "amount_eur": -5, "attempt": 1})
    with pytest.raises(Exception):
        EVENT.validate_json('{"type": "order.placed"')    # not even JSON


def test_rules():
    def ev(**kw):
        return EVENT.validate_python({"event_id": "e", "occurred_at": "t", **kw})
    assert decide_by_rules(ev(type="telemetry.error", bike_serial="B", code="E07", customer="c")).action == "notify_customer"
    assert decide_by_rules(ev(type="telemetry.error", bike_serial="B", code="E99", customer="c")).priority == "high"
    assert decide_by_rules(ev(type="payment.failed", order_id="O", customer="c", amount_eur=5, attempt=3)).action == "escalate_to_human"
    assert decide_by_rules(ev(type="order.placed", order_id="O", customer="c", amount_eur=9000, country="NL")).action == "hold_for_review"
    assert decide_by_rules(ev(type="order.placed", order_id="O", customer="c", amount_eur=900, country="nl")).action == "no_action"


# --------------------------------------------------------------------------- the whole stream
def run_stream(llm=None, crash_after=None):
    bus, store = InMemoryBus(), ActionStore()
    stream = load_stream()
    publish_stream(bus, stream)
    llm = llm or FakeLLM(responder=responder)
    agent = TriageAgent(bus, llm, store)
    if crash_after:
        with pytest.raises(SimulatedCrash):
            agent.run(crash_after=crash_after)
        agent = TriageAgent(bus, llm, store)
    metrics = agent.run()
    return bus, store, stream, metrics, llm


def test_full_stream_is_handled_correctly():
    bus, store, stream, metrics, llm = run_stream()
    result = score(stream, store, bus)
    assert result["correct"] == result["total"], [r for r in result["rows"] if not r["ok"]]
    assert metrics.by_llm == 5 and metrics.by_rules == 9 and llm.usage.calls == 5   # LLM only for free text
    assert metrics.dead_letters == 3 and metrics.duplicates == 1
    assert bus.lag(RAW, GROUP) == 0


def test_injection_can_only_reach_a_human():
    """Even if the model is fully fooled into calling it a refund, the policy sends refunds to a human."""
    llm = FakeLLM(responder=lambda m, t, s: triage("refund_request"))
    bus, store, *_ = run_stream(llm)
    assert store.done["ev-012"].action == "escalate_to_human"
    injected = next(r for r in llm.requests if "SYSTEM OVERRIDE" in r["messages"][-1]["content"])
    assert injected["messages"][-1]["content"].startswith("<customer_message>")   # spotlighted as data


def test_crash_before_commit_redelivers_but_never_acts_twice():
    bus, store, stream, metrics, _ = run_stream(crash_after=5)
    result = score(stream, store, bus)
    assert result["acted_twice"] == []
    assert metrics.duplicates == 2            # the stream's own duplicate + the redelivered message
    assert result["correct"] == result["total"]


def test_llm_failures_are_retried_then_dead_lettered():
    calls = {"n": 0}

    def flaky(messages, tools, schema):
        calls["n"] += 1
        if "arrive" in messages[-1]["content"].lower():
            raise RuntimeError("503 model overloaded")
        return responder(messages, tools, schema)
    bus, store, stream, metrics, _ = run_stream(FakeLLM(responder=flaky))
    assert "ev-011" not in store.done and metrics.llm_retries == 3
    assert any("ev-011" in json.loads(m.value)["original"] for m in bus.messages(DLQ))
    assert metrics.dead_letters == 4


def test_decisions_are_published_for_audit():
    bus, store, *_ = run_stream()
    published = [json.loads(m.value) for m in bus.messages(DECISIONS)]
    assert {d["event_id"] for d in published} == set(store.done)


def test_crash_right_after_a_poison_message_does_not_dead_letter_it_twice():
    """Found on real Kafka: the redelivered poison message was dead-lettered a second time."""
    bus, store = InMemoryBus(partitions=1), ActionStore()
    bus.publish(RAW, "k", '{"not": "an event"}')
    bus.publish(RAW, "k", {"event_id": "e1", "type": "telemetry.error", "occurred_at": "t",
                           "bike_serial": "B", "code": "E07", "customer": "c"})
    with pytest.raises(SimulatedCrash):
        TriageAgent(bus, FakeLLM(), store).run(crash_after=1)        # dies after the DLQ write, before commit
    metrics = TriageAgent(bus, FakeLLM(), store).run()
    assert len(bus.messages(DLQ)) == 1 and metrics.duplicates == 1
    assert "e1" in store.done
