"""Keyword search with BM25: the ranking function behind Elasticsearch, OpenSearch and Lucene.

Embeddings capture MEANING but blur EXACT TOKENS: "E01" and "E03" look almost the same to an embedding
model, and a price like "€139" barely registers. Keyword search is the opposite: it can't tell "sent by
plane" from "air freight", but it never misses an exact code. Hybrid search uses both.

BM25 scores a chunk for a query by adding up, for every query word found in the chunk:

    idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * chunk_len / avg_len))

- idf (inverse document frequency): rare words count more. "E01" is in 1 chunk, "bike" in many.
- tf  (term frequency): more occurrences count more, but with diminishing returns (k1 caps it).
- length normalisation (b): a match in a short chunk counts more than one in a very long chunk.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from p05_naive_rag.chunking import Chunk
from p05_naive_rag.index import Hit

# Very common words carry no signal. IDF already shrinks them; removing them also speeds things up.
STOPWORDS = frozenset("""a an and are as at be by can do does for from how i if in is it its my of on or
the this to was what when where which who why will with you your""".split())

# Words, numbers and codes. Keeps "€149", "$49", "e07", "2.5" and "28" as single tokens.
TOKEN = re.compile(r"[€$]?[a-z0-9]+(?:[.,][0-9]+)?")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.term_counts = [Counter(tokenize(c.text)) for c in chunks]      # tf for every chunk
        self.lengths = [sum(tc.values()) for tc in self.term_counts]
        self.avg_len = sum(self.lengths) / len(chunks) if chunks else 0.0
        doc_freq = Counter(term for tc in self.term_counts for term in tc)   # how many chunks contain each word
        n = len(chunks)
        # The "+1" inside the log keeps idf positive even for words found in most chunks.
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()}

    def score(self, query_terms: list[str], i: int) -> float:
        tf_counts, length = self.term_counts[i], self.lengths[i]
        total = 0.0
        for term in query_terms:
            tf = tf_counts.get(term, 0)
            if tf:
                norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
                total += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return total

    def search(self, query: str, k: int = 4) -> list[Hit]:
        """The k best chunks. Chunks with score 0 (no shared word) are never returned."""
        terms = tokenize(query)
        scored = [(self.score(terms, i), i) for i in range(len(self.chunks))]
        scored = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])[:k]
        return [Hit(self.chunks[i], score) for score, i in scored]
