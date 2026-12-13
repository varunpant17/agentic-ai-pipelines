"""An event bus with Kafka's semantics, in memory, plus a real Kafka adapter behind the same interface.

The Kafka ideas this project needs (and InMemoryBus reproduces):
- TOPIC: a named, append-only log of messages ("events.raw").
- PARTITION: a topic is split into partitions; messages with the same KEY always land in the same partition,
  so events of one order/bike are processed IN ORDER. Different keys can be processed in parallel.
- OFFSET: a message's position in its partition.
- CONSUMER GROUP + COMMIT: a group remembers, per partition, the offset up to which it has finished. After a
  crash it restarts from the last COMMITTED offset, so messages processed-but-not-committed come AGAIN
  ("at-least-once delivery"). Consumers must therefore be IDEMPOTENT: handling a message twice must not
  refund twice. That is the most important lesson of event-driven systems.

`KafkaBus` talks to a real broker (see docker-compose.yml) with the same three methods, so the agent code
doesn't change. It needs `pip install confluent-kafka` and is imported only when used.
"""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from typing import Iterator, Protocol


@dataclass(frozen=True)
class Message:
    topic: str
    partition: int
    offset: int
    key: str
    value: str                    # raw text: the consumer validates it (a producer can send anything)


class Bus(Protocol):
    def publish(self, topic: str, key: str, value: dict | str) -> None: ...
    def poll(self, topic: str, group: str) -> Iterator[Message]: ...
    def commit(self, group: str, message: Message) -> None: ...
    def restart_consumer(self, group: str) -> None: ...


def _encode(value: dict | str) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


class InMemoryBus:
    def __init__(self, partitions: int = 3):
        self.partitions = partitions
        self._log: dict[str, list[list[Message]]] = {}
        self._committed: dict[tuple[str, str, int], int] = {}     # (group, topic, partition) -> next offset

    def _topic(self, topic: str) -> list[list[Message]]:
        return self._log.setdefault(topic, [[] for _ in range(self.partitions)])

    def partition_for(self, key: str) -> int:
        return zlib.crc32(key.encode()) % self.partitions          # stable: same key -> same partition

    def publish(self, topic: str, key: str, value: dict | str) -> None:
        part = self.partition_for(key)
        log = self._topic(topic)[part]
        log.append(Message(topic, part, len(log), key, _encode(value)))

    def poll(self, topic: str, group: str) -> Iterator[Message]:
        """Every message after the group's committed offset, partition by partition (order kept per key)."""
        for part, log in enumerate(self._topic(topic)):
            start = self._committed.get((group, topic, part), 0)
            yield from log[start:]

    def commit(self, group: str, message: Message) -> None:
        key = (group, message.topic, message.partition)
        self._committed[key] = max(self._committed.get(key, 0), message.offset + 1)

    def restart_consumer(self, group: str) -> None:
        """Nothing to do: poll() always starts from the committed offsets, like a freshly started consumer."""

    def messages(self, topic: str) -> list[Message]:
        return [m for log in self._topic(topic) for m in log]

    def lag(self, topic: str, group: str) -> int:
        """How many messages the group has not committed yet: the standard health metric of a consumer."""
        return sum(len(log) - self._committed.get((group, topic, p), 0) for p, log in enumerate(self._topic(topic)))


class KafkaBus:
    """The same interface on a real Kafka broker (manual commits = at-least-once, like InMemoryBus)."""

    def __init__(self, bootstrap: str = "localhost:9092", idle_timeout_s: float = 10.0):
        from confluent_kafka import Consumer, Producer      # optional dependency

        self._Consumer = Consumer
        self.bootstrap, self.idle_timeout_s = bootstrap, idle_timeout_s
        # IPv4 only: "localhost" resolves to IPv6 (::1) first, where the container does not listen -> 2 s stalls.
        self._base = {"bootstrap.servers": bootstrap, "broker.address.family": "v4"}
        self._producer = Producer(self._base)
        self._consumers: dict[str, object] = {}

    def publish(self, topic: str, key: str, value: dict | str) -> None:
        self._producer.produce(topic, key=key.encode(), value=_encode(value).encode())
        self._producer.flush()

    def _consumer(self, topic: str, group: str):
        if group not in self._consumers:
            consumer = self._Consumer({**self._base, "group.id": group,
                                       "auto.offset.reset": "earliest", "enable.auto.commit": False})
            consumer.subscribe([topic])
            self._consumers[group] = consumer
        return self._consumers[group]

    def poll(self, topic: str, group: str) -> Iterator[Message]:
        """Yields until no message arrives for `idle_timeout_s` (a demo consumer, not a forever-running service)."""
        consumer = self._consumer(topic, group)
        while (msg := consumer.poll(self.idle_timeout_s)) is not None:
            if msg.error():
                raise RuntimeError(f"Kafka error: {msg.error()}")
            yield Message(msg.topic(), msg.partition(), msg.offset(), (msg.key() or b"").decode(),
                          (msg.value() or b"").decode())

    def commit(self, group: str, message: Message) -> None:
        from confluent_kafka import TopicPartition
        self._consumers[group].commit(offsets=[TopicPartition(message.topic, message.partition, message.offset + 1)],
                                      asynchronous=False)

    def restart_consumer(self, group: str) -> None:
        """Simulate a crashed process: drop the consumer WITHOUT committing. A real consumer remembers its
        position in memory, so reusing it would NOT redeliver; a new one starts from the committed offset."""
        consumer = self._consumers.pop(group, None)
        if consumer is not None:
            consumer.close()          # close() does not commit (enable.auto.commit is off)

    def messages(self, topic: str) -> list[Message]:
        """Read a whole topic from the beginning with a throwaway group (for scoring and inspection)."""
        import uuid
        reader = self._Consumer({**self._base, "group.id": f"reader-{uuid.uuid4().hex[:8]}",
                                 "auto.offset.reset": "earliest", "enable.auto.commit": False})
        reader.subscribe([topic])
        out = []
        try:
            while (msg := reader.poll(self.idle_timeout_s)) is not None:
                if not msg.error():
                    out.append(Message(msg.topic(), msg.partition(), msg.offset(), (msg.key() or b"").decode(),
                                       (msg.value() or b"").decode()))
        finally:
            reader.close()
        return out

    def close(self) -> None:
        for consumer in self._consumers.values():
            consumer.close()
