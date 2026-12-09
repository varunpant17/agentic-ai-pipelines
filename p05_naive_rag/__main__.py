"""Command line:
    python -m p05_naive_rag                                   # ask a demo question
    python -m p05_naive_rag "Are brake pads covered by the warranty?"
    python -m p05_naive_rag --chunks                          # show how the corpus was chunked (no API call)
    python -m p05_naive_rag --eval                            # retrieval hit rate on 20 questions (embeddings only)
    python -m p05_naive_rag --eval --answers                  # also answer all 22 questions and score them
"""
import argparse

from common import cli
from common.llm import GeminiLLM
from common.tracing import Tracer
from p05_naive_rag.chunking import chunk_corpus, load_corpus
from p05_naive_rag.index import VectorIndex
from p05_naive_rag.rag import TOP_K, answer, answer_is_correct, load_questions, retrieval_hit_rate

DEMO_QUESTION = "My display shows E12. What should I do?"


def show_chunks() -> None:
    chunks = chunk_corpus(load_corpus())
    for c in chunks:
        print(f"{c.id:32} {len(c.text.split()):4} words | {c.section}")
    print(f"\n{len(chunks)} chunks from {len({c.doc for c in chunks})} documents")


def evaluate(index: VectorIndex, llm, with_answers: bool, k: int) -> None:
    questions = load_questions()
    rate, rows = retrieval_hit_rate(index, questions, k)
    top1 = sum(r["rank"] == 1 for r in rows) / len(rows)
    mrr = sum(1 / r["rank"] for r in rows if r["hit"]) / len(rows)   # mean reciprocal rank: 1st=1, 2nd=0.5 ...
    print(f"Retrieval hit rate@{k}: {rate:.0%} ({sum(r['hit'] for r in rows)}/{len(rows)} answerable questions)"
          f" | hit@1: {top1:.0%} | MRR: {mrr:.2f}\n")
    for r in rows:
        mark = f"rank {r['rank']}" if r["hit"] else "MISS  "
        print(f"  {r['id']} {mark:7} {r['question'][:60]:60}" + ("" if r["hit"] else f" got: {r['retrieved'][:2]}"))
    if not with_answers:
        return
    print("\nAnswering every question (one LLM call each) ...")
    correct = 0
    for q in questions:
        result = answer(q["question"], index, llm, k=k)
        ok = answer_is_correct(result, q)
        correct += ok
        print(f"  {q['id']} {'PASS' if ok else 'FAIL'}  {result.answer[:90]}")
    print(f"\nAnswer accuracy: {correct / len(questions):.0%} ({correct}/{len(questions)})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Naive RAG over the Voltera help centre.")
    parser.add_argument("question", nargs="*", help="your question (default: a demo question)")
    parser.add_argument("-k", type=int, default=TOP_K, help=f"chunks to retrieve (default {TOP_K})")
    parser.add_argument("--chunks", action="store_true", help="show the chunks, no API call")
    parser.add_argument("--eval", action="store_true", help="measure retrieval hit rate on data/questions.json")
    parser.add_argument("--answers", action="store_true", help="with --eval: also answer and score every question")
    args = parser.parse_args()

    if args.chunks:
        show_chunks()
        return 0
    llm = GeminiLLM()
    index = VectorIndex.build(chunk_corpus(load_corpus()), llm)
    if args.eval:
        evaluate(index, llm, args.answers, args.k)
    else:
        tracer = Tracer("p05_naive_rag")
        answer(" ".join(args.question) or DEMO_QUESTION, index, llm, k=args.k, tracer=tracer)
        print(f"trace: {tracer.path}")
    print(llm.usage.summary())
    return 0


if __name__ == "__main__":
    cli.run(main)
