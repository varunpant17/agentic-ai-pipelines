"""Command line:
    python -m p06_hybrid_retrieval                       # compare the 4 methods on one demo query
    python -m p06_hybrid_retrieval "E03 lever"
    python -m p06_hybrid_retrieval --eval                # dense vs keyword vs hybrid on 35 questions (no LLM)
    python -m p06_hybrid_retrieval --eval --rerank       # + LLM re-ranking (one LLM call per question)
"""
import argparse

from common import cli
from common.llm import GeminiLLM
from p05_naive_rag.chunking import chunk_corpus, load_corpus
from p05_naive_rag.rag import load_questions
from p06_hybrid_retrieval.evaluate import load_keyword_questions, score_method
from p06_hybrid_retrieval.retriever import METHODS, HybridRetriever

DEMO_QUERY = "E03 lever"
K = 4


def compare(retriever: HybridRetriever, query: str) -> None:
    print(f"query: {query!r}\n")
    vector = retriever.dense_index.embedder.embed([query])[0]
    for method in METHODS:
        hits = retriever.search(query, method, K, query_vector=vector)
        print(f"{method:8} " + "  ".join(f"{h.chunk.id}({h.score:.2f})" for h in hits))


def evaluate(retriever: HybridRetriever, with_rerank: bool) -> None:
    sets = {"natural (20)": load_questions(), "keyword (15)": load_keyword_questions()}
    methods = METHODS if with_rerank else METHODS[:3]
    print(f"{'question set':14} {'method':8} {'hit@1':>6} {'hit@' + str(K):>6} {'MRR':>5}  misses")
    for set_name, questions in sets.items():
        answerable = [q for q in questions if q["expected_docs"]]
        vectors = retriever.dense_index.embedder.embed([q["question"] for q in answerable])  # one request
        for method in methods:
            s = score_method(retriever, answerable, method, set_name, K, vectors)
            print(f"{set_name:14} {method:8} {s.hit_at_1:6.0%} {s.hit_at_k:6.0%} {s.mrr:5.2f}  {' '.join(s.misses)}")
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid retrieval: BM25 + dense + fusion + re-ranking.")
    parser.add_argument("query", nargs="*", help=f"a search query (default: {DEMO_QUERY!r})")
    parser.add_argument("--eval", action="store_true", help="score every method on the question sets")
    parser.add_argument("--rerank", action="store_true", help="with --eval: include LLM re-ranking (costs LLM calls)")
    args = parser.parse_args()

    llm = GeminiLLM()
    retriever = HybridRetriever(chunk_corpus(load_corpus()), llm, llm)
    if args.eval:
        evaluate(retriever, args.rerank)
    else:
        compare(retriever, " ".join(args.query) or DEMO_QUERY)
    print(llm.usage.summary())
    return 0


if __name__ == "__main__":
    cli.run(main)
