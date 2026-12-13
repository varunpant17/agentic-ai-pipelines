"""Command line:
    python -m p17_event_driven_agent                    # publish 18 sample events, the agent consumes them all
    python -m p17_event_driven_agent --crash-after 5    # the consumer dies mid-stream, restarts, nothing is done twice
    python -m p17_event_driven_agent --kafka localhost:9092   # the same, on a real Kafka (docker-compose.yml)
"""
import argparse

from common import cli
from common.llm import GeminiLLM
from common.tracing import Tracer
from p17_event_driven_agent.agent import DLQ, RAW, ActionStore, SimulatedCrash, TriageAgent
from p17_event_driven_agent.bus import InMemoryBus
from p17_event_driven_agent.evaluate import score
from p17_event_driven_agent.producer import load_stream, publish_stream


def main() -> int:
    parser = argparse.ArgumentParser(description="An agent that consumes an event stream.")
    parser.add_argument("--crash-after", type=int, help="simulate a crash after N messages, then restart")
    parser.add_argument("--kafka", metavar="BOOTSTRAP", help="use a real Kafka broker, e.g. localhost:9092")
    args = parser.parse_args()

    if args.kafka:
        try:
            from p17_event_driven_agent.bus import KafkaBus
            bus = KafkaBus(args.kafka)
        except ImportError:
            raise SystemExit("pip install confluent-kafka   (and start Kafka: see docker-compose.yml)") from None
    else:
        bus = InMemoryBus(partitions=3)

    stream = load_stream()
    print(f"producer: published {publish_stream(bus, stream)} events to '{RAW}'")
    llm, store, tracer = GeminiLLM(), ActionStore(), Tracer("p17_event_driven_agent")

    agent = TriageAgent(bus, llm, store, tracer=tracer)
    if args.crash_after:
        try:
            agent.run(crash_after=args.crash_after)
        except SimulatedCrash as e:
            lag = f", lag {bus.lag(RAW, agent.group)}" if hasattr(bus, "lag") else ""
            print(f"\n💥 {e}{lag}. Restarting the consumer (same group, same action store)...\n")
            previous = agent.metrics
            bus.restart_consumer(agent.group)          # a crashed process loses its consumer
            agent = TriageAgent(bus, llm, store, tracer=tracer)
            agent.metrics = previous
    metrics = agent.run()

    result = score(stream, store, bus)   # both buses can list a topic's messages
    print("\nevent     expected            got                 route")
    for r in result["rows"]:
        print(f"  {r['id']:8} {r['expected']:19} {r['got']:19} {r['route']:6} {'✓' if r['ok'] else '✗'}")
    print(f"\ncorrect {result['correct']}/{result['total']} | acted twice: {result['acted_twice'] or 'nothing'}"
          f" | dead letters {len(bus.messages(DLQ))}"
          + (f" | lag {bus.lag(RAW, agent.group)}" if isinstance(bus, InMemoryBus) else ""))
    print(f"metrics: {metrics}")
    print(llm.usage.summary())
    return 0


if __name__ == "__main__":
    cli.run(main)
