"""Command line:
    python -m p11_debate_judge                     # watch one debate (question d05)
    python -m p11_debate_judge --id d08
    python -m p11_debate_judge --eval              # baseline vs informed judge vs blind judge on 11 questions
    python -m p11_debate_judge --eval --ids d10,d11 # only some questions (e.g. after a rate limit)
"""
import argparse
import json
from pathlib import Path

from common import cli
from common.llm import GeminiLLM
from common.tracing import Tracer
from p11_debate_judge.debate import baseline, run_debate

QUESTIONS_FILE = Path(__file__).resolve().parent / "questions.json"


def load_questions() -> dict[str, dict]:
    return {q["id"]: q for q in json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))}


def show(q: dict, llm, tracer) -> None:
    result = run_debate(q["question"], llm, tracer=tracer)
    print(f"\ncorrect answer: {q['answer']} ({q['why']})")
    print(f"informed judge: {result.informed.answer}  - {result.informed.reason}")
    print(f"blind judge:    {result.blind.answer}  - {result.blind.reason}")
    print(f"quotes: {result.verified_quotes} verified, {len(result.unverified_quotes)} not found "
          f"{result.unverified_quotes}")


def evaluate(questions: dict[str, dict], llm) -> None:
    score = {"baseline": 0, "informed": 0, "blind": 0}
    calls = {"baseline": 0, "debate": 0}
    fake_quotes = 0
    print(f"{'id':4} {'truth':5} {'baseline':8} {'informed':8} {'blind':6} fake quotes")
    for q in questions.values():
        before = llm.usage.calls
        base = baseline(q["question"], llm)
        middle = llm.usage.calls
        debate = run_debate(q["question"], llm)
        calls["baseline"] += middle - before
        calls["debate"] += llm.usage.calls - middle
        fake_quotes += len(debate.unverified_quotes)
        answers = {"baseline": base.answer, "informed": debate.informed.answer, "blind": debate.blind.answer}
        for name, answer in answers.items():
            score[name] += answer == q["answer"]
        marks = {name: f"{a}{'' if a == q['answer'] else ' ✗'}" for name, a in answers.items()}
        print(f"{q['id']:4} {q['answer']:5} {marks['baseline']:8} {marks['informed']:8} {marks['blind']:6} "
              f"{len(debate.unverified_quotes)}")
    n = len(questions)
    print(f"\naccuracy: baseline {score['baseline']}/{n} | debate + informed judge {score['informed']}/{n} "
          f"| debate + blind judge {score['blind']}/{n}")
    print(f"LLM calls: baseline {calls['baseline']} | debate {calls['debate']} (both judges included) "
          f"| made-up quotes caught: {fake_quotes}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Debate between two agents, decided by a judge.")
    parser.add_argument("--id", default="d05", help="question id from questions.json")
    parser.add_argument("--eval", action="store_true", help="score baseline and both judges on every question")
    parser.add_argument("--ids", help="with --eval: only these ids, comma-separated (e.g. after a rate limit)")
    args = parser.parse_args()

    questions = load_questions()
    if args.id not in questions:
        parser.error(f"unknown id {args.id!r}; choose from {', '.join(questions)}")
    llm = GeminiLLM()
    tracer = Tracer("p11_debate_judge")
    if args.eval:
        if args.ids:
            wanted = [i.strip() for i in args.ids.split(",")]
            unknown = [i for i in wanted if i not in questions]
            if unknown:
                parser.error(f"unknown ids: {', '.join(unknown)}")
            questions = {i: questions[i] for i in wanted}
        evaluate(questions, llm)
    else:
        tracer.event("question", questions[args.id]["question"])
        show(questions[args.id], llm, tracer)
    print(f"\n{llm.usage.summary()}\ntrace: {tracer.path}")
    return 0


if __name__ == "__main__":
    cli.run(main)
