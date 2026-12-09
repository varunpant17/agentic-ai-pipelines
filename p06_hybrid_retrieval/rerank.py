"""Re-ranking: a slower, smarter model re-orders the top candidates of a fast retriever.

Retrieval is a funnel:
    all chunks ──(fast: BM25 + vectors)──► ~10 candidates ──(slow: reads each one)──► best 4

Embeddings compare the question and a chunk SEPARATELY (each became one vector earlier). A re-ranker
reads the question and the chunk TOGETHER, so it can tell "mentions E07" from "explains how to fix E07".
Production systems use a cross-encoder model (e.g. Cohere Rerank, bge-reranker) for this. Here an LLM
does the job with structured output: one call scores all candidates at once.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from common.structured import generate
from p05_naive_rag.index import Hit

RERANK_PROMPT = """Rate how useful each numbered passage is for answering the question.
3 = directly answers it, 2 = closely related, 1 = same topic but doesn't answer, 0 = unrelated.
Rate EVERY passage. Judge only the passage text, not your own knowledge."""


class PassageScore(BaseModel):
    passage: int = Field(description="the passage number")
    score: int = Field(ge=0, le=3)


class Ratings(BaseModel):
    ratings: list[PassageScore]


def llm_rerank(question: str, candidates: list[Hit], llm, k: int = 4) -> list[Hit]:
    """Return the k best candidates by LLM score. Ties (and passages the model forgot to rate) keep
    their original retrieval order, so a sloppy reply degrades gracefully instead of failing."""
    if not candidates:
        return []
    passages = "\n\n".join(f"[{n}] {hit.chunk.text}" for n, hit in enumerate(candidates, start=1))
    messages = [{"role": "system", "content": RERANK_PROMPT},
                {"role": "user", "content": f"Question: {question}\n\nPassages:\n\n{passages}"}]
    ratings = generate(llm, messages, Ratings).ratings
    score_of = {r.passage: r.score for r in ratings if 1 <= r.passage <= len(candidates)}
    order = sorted(range(len(candidates)), key=lambda i: (-score_of.get(i + 1, 0), i))
    return [Hit(candidates[i].chunk, float(score_of.get(i + 1, 0))) for i in order[:k]]
