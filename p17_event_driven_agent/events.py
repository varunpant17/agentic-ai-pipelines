"""Event schemas: the contract between producers and the agent.

Every message is validated against these models BEFORE the agent looks at it. In an event-driven system the
producer is another team's code (or a device in the field): it can send a missing field, a wrong type, or not
JSON at all. Such a "poison message" must not crash the consumer or block the partition behind it: it goes to
a DEAD-LETTER topic, where a human can inspect it, and the stream keeps flowing.

`type` decides which model applies (a "discriminated union").
"""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter


class _Base(BaseModel):
    event_id: str = Field(min_length=1)          # unique per event: the key for idempotency
    occurred_at: str


class TelemetryError(_Base):
    """A bike reported an error code over the app's Bluetooth link."""
    type: Literal["telemetry.error"]
    bike_serial: str
    code: str
    customer: str


class PaymentFailed(_Base):
    type: Literal["payment.failed"]
    order_id: str
    customer: str
    amount_eur: float = Field(gt=0)
    attempt: int = Field(ge=1)


class OrderPlaced(_Base):
    type: Literal["order.placed"]
    order_id: str
    customer: str
    amount_eur: float = Field(gt=0)
    country: str = Field(min_length=2, max_length=2)


class SupportMessage(_Base):
    """Free text written by a customer: the only event type that needs a language model."""
    type: Literal["support.message"]
    customer: str
    text: str = Field(min_length=1, max_length=4000)
    order_id: str | None = None


Event = Annotated[Union[TelemetryError, PaymentFailed, OrderPlaced, SupportMessage], Field(discriminator="type")]
EVENT = TypeAdapter(Event)


def event_key(event) -> str:
    """The partition key: all events of one order / bike / customer stay in order on one partition."""
    return getattr(event, "order_id", None) or getattr(event, "bike_serial", None) or event.customer
