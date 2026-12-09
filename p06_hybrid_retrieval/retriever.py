"""One retriever, four strategies, so they can be compared on the same questions.

    dense    embeddings only (project 05)
    keyword  BM25 only
    hybrid   dense + keyword, merged with Reciprocal Rank Fusion
    rerank   hybrid's top candidates, re-ordered by an LLM
"""
from __future__ import annotations

import numpy as np

from p05_naive_rag.chunking import Chunk
from p05_naive_rag.index import Hit, VectorIndex
from p06_hybrid_retrieval.bm25 import BM25Index
from p06_hybrid_retrieval.fusion import reciprocal_rank_fusion
from p06_hybrid_retrieval.rerank import llm_rerank

METHODS = ("dense", "keyword", "hybrid", "rerank")
CANDIDATES = 10   # how many hybrid results the re-ranker gets to read


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder, llm=None, cache_dir=None):
        kwargs = {} if cache_dir is None else {"cache_dir": cache_dir}
        self.dense_index = VectorIndex.build(chunks, embedder, **kwargs)
        self.keyword_index = BM25Index(chunks)
        self.by_id = {c.id: c for c in chunks}
        self.llm = llm

    def search(self, query: str, method: str = "hybrid", k: int = 4,
               query_vector: np.ndarray | None = None) -> list[Hit]:
        """`query_vector` lets an evaluation embed all questions in one batch instead of one call each."""
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}, choose from {METHODS}")
        if method == "keyword":
            return self.keyword_index.search(query, k)
        if query_vector is None:
            query_vector = self.dense_index.embedder.embed([query])[0]
        if method == "dense":
            return self.dense_index.search_by_vector(query_vector, k)

        # Each retriever proposes more than k, so fusion has something to work with.
        pool = max(k, CANDIDATES)
        dense_ids = [h.chunk.id for h in self.dense_index.search_by_vector(query_vector, pool)]
        keyword_ids = [h.chunk.id for h in self.keyword_index.search(query, pool)]
        fused = [Hit(self.by_id[cid], score) for cid, score in reciprocal_rank_fusion([dense_ids, keyword_ids])]
        if method == "hybrid":
            return fused[:k]
        if self.llm is None:
            raise ValueError("the rerank method needs an llm")
        return llm_rerank(query, fused[:CANDIDATES], self.llm, k)
