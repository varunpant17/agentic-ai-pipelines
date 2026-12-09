"""Combine several ranked lists into one with Reciprocal Rank Fusion (RRF).

Problem: BM25 scores (0 … ~15) and cosine similarities (0 … 1) are on different scales, so you can't
just add them. RRF ignores the scores and uses only the RANK of each item in each list:

    rrf_score(item) = sum over lists of  1 / (k + rank_in_that_list)

An item ranked high in BOTH lists beats one ranked first in only one. k (usually 60) dampens the
difference between rank 1 and rank 2, so one list can't dominate. RRF needs no tuning and no score
normalisation, which is why Elasticsearch, OpenSearch, Azure AI Search and others offer it.
"""
from __future__ import annotations

from collections import defaultdict

RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """rankings: lists of ids, best first. Returns (id, fused score), best first."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    # Sort by score; ties keep the order in which items were first seen (stable sort).
    return sorted(scores.items(), key=lambda kv: -kv[1])
