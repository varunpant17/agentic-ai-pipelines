"""Command line:
    python -m p12_supervisor_team                      # supervisor handles ticket t1, step by step
    python -m p12_supervisor_team --id t2 --fixed      # the fixed pipeline instead
    python -m p12_supervisor_team --eval               # supervisor vs fixed pipeline on 6 tickets
    python -m p12_supervisor_team --diagram            # print the graphs as Mermaid (no API call)
"""
import argparse
import json
from pathlib import Path

from common import cli
from common.llm import FakeLLM, GeminiLLM
from p05_naive_rag.chunking import chunk_corpus, load_corpus
from p06_hybrid_retrieval.retriever import HybridRetriever
from p12_supervisor_team.graphs import build_fixed_graph, build_supervisor_graph, run
from p12_supervisor_team.team import Team

TICKETS_FILE = Path(__file__).resolve().parent / "tickets.json"


def load_tickets() -> dict[str, dict]:
    return {t["id"]: t for t in json.loads(TICKETS_FILE.read_text(encoding="utf-8"))}


def is_correct(state: dict, ticket: dict) -> bool:
    return any(s.lower() in state.get("draft", "").lower() for s in ticket["answer_contains"])


def show(graph, ticket: dict) -> None:
    state = run(graph, ticket["ticket"])
    print(f"ticket: {ticket['ticket']}\n\nroute: {' -> '.join(state['route'])}\n")
    if state.get("calculation"):
        print(f"calculation:\n{state['calculation']}\n")
    print(f"reply:\n{state.get('draft', '(none)')}\n")
    print(f"review: {state.get('review')}\ncorrect: {is_correct(state, ticket)} | LLM calls: {state['calls']}")


def evaluate(team: Team, tickets: dict[str, dict]) -> None:
    graphs = {"supervisor": build_supervisor_graph(team), "fixed": build_fixed_graph(team)}
    totals = {name: [0, 0] for name in graphs}                # [correct, calls]
    print(f"{'id':3} {'method':10} {'ok':4} {'calls':>5}  route (workers only)")
    for ticket in tickets.values():
        for name, graph in graphs.items():
            state = run(graph, ticket["ticket"])
            ok = is_correct(state, ticket)
            totals[name][0] += ok
            totals[name][1] += state["calls"]
            workers = [s for s in state["route"] if not s.startswith(("supervisor", "FINISH"))]
            print(f"{ticket['id']:3} {name:10} {'PASS' if ok else 'FAIL':4} {state['calls']:>5}  {' > '.join(workers)}")
    n = len(tickets)
    for name, (correct, calls) in totals.items():
        print(f"{name:10} correct {correct}/{n} | {calls} LLM calls ({calls / n:.1f} per ticket)")


def main() -> int:
    parser = argparse.ArgumentParser(description="A supervisor-led agent team vs a fixed pipeline.")
    parser.add_argument("--id", default="t1", help="ticket id from tickets.json")
    parser.add_argument("--fixed", action="store_true", help="use the fixed pipeline")
    parser.add_argument("--eval", action="store_true", help="compare both on every ticket")
    parser.add_argument("--diagram", action="store_true", help="print both graphs as Mermaid diagrams")
    args = parser.parse_args()
    tickets = load_tickets()
    if args.id not in tickets:
        parser.error(f"unknown id {args.id!r}; choose from {', '.join(tickets)}")

    if args.diagram:   # no API calls: the graph structure doesn't depend on the model
        team = Team(FakeLLM(), None)
        for name, graph in (("supervisor", build_supervisor_graph(team)), ("fixed", build_fixed_graph(team))):
            print(f"%% {name}\n{graph.get_graph().draw_mermaid()}")
        return 0

    llm = GeminiLLM()
    team = Team(llm, HybridRetriever(chunk_corpus(load_corpus()), llm))
    if args.eval:
        evaluate(team, tickets)
    else:
        show(build_fixed_graph(team) if args.fixed else build_supervisor_graph(team), tickets[args.id])
    print(llm.usage.summary())
    return 0


if __name__ == "__main__":
    cli.run(main)
