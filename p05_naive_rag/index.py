"""Step 2 of RAG: embed every chunk once, then find the chunks closest to a question.

An embedding model turns text into a vector (here 3072 numbers). Texts with similar MEANING get vectors
that point in similar directions, even with different words ("ship by plane" ~ "air freight").
Our vectors are normalised to length 1, so `dot product == cosine similarity`: 1 = same direction.

This is a "vector database" in ~40 lines: a numpy matrix and one matrix-vector product. Real vector DBs
(pgvector, Qdrant, Pinecone ...) add approximate search for millions of vectors, filters and persistence;
for a few hundred chunks, exact search with numpy is faster and simpler.

Embedding costs time and quota, so vectors are CACHED on disk, keyed by a hash of the embedding model
and every chunk's text. Change one word in the corpus and the cache rebuilds automatically.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from p05_naive_rag.chunking import Chunk

STORAGE = Path(__file__).resolve().parent / "storage"


@dataclass
class Hit:
    chunk: Chunk
    score: float   # cosine similarity, higher = closer


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder):
        if len(chunks) != len(vectors):
            raise ValueError("one vector per chunk expected")
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder   # anything with .embed(list[str]) -> np.ndarray (GeminiLLM or FakeLLM)

    @classmethod
    def build(cls, chunks: list[Chunk], embedder, cache_dir: Path | None = STORAGE) -> "VectorIndex":
        """Embed the chunks, or load the vectors from the cache when nothing changed."""
        model = getattr(embedder, "embed_model", "")  # new model -> new vectors
        key = hashlib.sha256(json.dumps([model, [c.text for c in chunks]]).encode()).hexdigest()[:16]
        cache = cache_dir / f"vectors-{key}.npy" if cache_dir else None
        if cache and cache.exists():
            return cls(chunks, np.load(cache), embedder)
        vectors = embedder.embed([c.text for c in chunks])
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, vectors)
        return cls(chunks, vectors, embedder)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        """The k chunks most similar to the query, best first."""
        query_vector = self.embedder.embed([query])[0]
        return self.search_by_vector(query_vector, k)

    def search_by_vector(self, query_vector: np.ndarray, k: int = 4) -> list[Hit]:
        scores = self.vectors @ query_vector          # one cosine similarity per chunk
        best = np.argsort(-scores)[:k]                # indices of the k highest scores
        return [Hit(self.chunks[i], float(scores[i])) for i in best]
