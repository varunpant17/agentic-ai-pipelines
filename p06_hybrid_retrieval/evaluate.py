"""Measure every retrieval method on the same questions. Numbers, not opinions."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from p06_hybrid_retrieval.retriever import HybridRetriever

KEYWORD_QUESTIONS = Path(__file__).resolve().parent / "keyword_questions.json"


@dataclass
class Scores:
    method: str
    question_set: str
    hit_at_1: float
    hit_at_k: float
    mrr: float
    misses: list[str]          # ids of questions whose expected doc wasn't in the top k


def first_relevant_rank(docs: list[str], expected: list[str]) -> int | None:
    return next((rank for rank, doc in enumerate(docs, start=1) if doc in expected), None)


def score_method(retriever: HybridRetriever, questions: list[dict], method: str, set_name: str,
                 k: int = 4, vectors=None) -> Scores:
    questions = [q for q in questions if q["expected_docs"]]     # unanswerable questions have no right doc
    ranks = []
    for i, q in enumerate(questions):
        vector = None if vectors is None else vectors[i]
        hits = retriever.search(q["question"], method, k, query_vector=vector)
        ranks.append(first_relevant_rank([h.chunk.doc for h in hits], q["expected_docs"]))
    n = len(questions) or 1
    return Scores(
        method=method, question_set=set_name,
        hit_at_1=sum(r == 1 for r in ranks) / n,
        hit_at_k=sum(r is not None for r in ranks) / n,
        mrr=sum(1 / r for r in ranks if r) / n,
        misses=[q["id"] for q, r in zip(questions, ranks) if r is None],
    )


def load_keyword_questions(path: Path = KEYWORD_QUESTIONS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))
