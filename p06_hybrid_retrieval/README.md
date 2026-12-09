# 06 · Hybrid retrieval

**Concept: combine keyword search and vector search, fuse the rankings, optionally re-rank, and measure
which one actually helps.**

## Why this exists

Project 05's vector search understands *meaning* but blurs *exact tokens*. To an embedding model, "E01" and
"E03" look nearly identical, and a price like "€139" barely registers. Users type exactly those things:
error codes, product names, order numbers, prices. Keyword search (BM25) is the opposite: it never misses an
exact token, but it can't tell that "sent by plane" means "air freight".

Production search systems (Elasticsearch, OpenSearch, Azure AI Search, Vespa …) run **both** and merge them.
This project builds every piece from scratch, then measures them side by side.

## How it works

```
             ┌─► dense (embeddings, project 05) ─► top 10 ─┐
 question ───┤                                               ├─► Reciprocal Rank Fusion ─► top 4  = "hybrid"
             └─► keyword (BM25)                ─► top 10 ─┘                │
                                                                           └─► top 10 ─► LLM re-ranker ─► top 4 = "rerank"
```

- **BM25** scores word overlap: rare words count more (IDF), repeats count with diminishing returns, and
  matches in short chunks count more.
- **RRF** merges ranked lists using only ranks: `score = Σ 1/(60 + rank)`. No score normalisation needed.
- **Re-ranking** reads question and passage *together* (a cross-encoder in production, an LLM here).

## Files (read in this order)

| File | What to look at |
|---|---|
| [`bm25.py`](bm25.py) | BM25 in ~40 lines, plus a tokenizer that keeps `€149`, `$49`, `e07`, `2.5` whole. |
| [`fusion.py`](fusion.py) | Reciprocal Rank Fusion in 6 lines. |
| [`rerank.py`](rerank.py) | One structured-output LLM call scores all candidates; sloppy replies degrade gracefully. |
| [`retriever.py`](retriever.py) | The four methods behind one `search(query, method, k)`. |
| [`evaluate.py`](evaluate.py) | hit@1, hit@k, MRR per method and question set. |
| [`keyword_questions.json`](keyword_questions.json) | 15 short "search box" queries: codes, prices, place names. |
| [`tests/test_hybrid.py`](tests/test_hybrid.py) | BM25 maths, RRF, re-ranker robustness, metrics: offline. |

## Run it

```powershell
python -m p06_hybrid_retrieval                  # the 4 methods side by side for "E03 lever"
python -m p06_hybrid_retrieval "€139"
python -m p06_hybrid_retrieval --eval           # dense vs keyword vs hybrid, 35 questions, embeddings only
python -m p06_hybrid_retrieval --eval --rerank  # + LLM re-ranking: 35 LLM calls, ~3 minutes
pytest p06_hybrid_retrieval
```

## Real results (k = 4)

| Question set | Method | hit@1 | hit@4 | MRR | Missed |
|---|---|---|---|---|---|
| natural (20) | dense | 95% | 100% | 0.97 | |
| | keyword | 80% | 100% | 0.90 | |
| | **hybrid** | **100%** | **100%** | **1.00** | |
| | rerank | 100% | 100% | 1.00 | |
| keyword (15) | dense | 80% | 87% | 0.83 | `€149`, `$49` |
| | keyword | 100% | 100% | 1.00 | |
| | **hybrid** | **100%** | **100%** | **1.00** | |
| | rerank | 100% | 100% | 1.00 | |

What the numbers say:

- **Each method alone has a blind spot.** Dense search couldn't find the documents for the bare prices `€149`
  and `$49` at all. Keyword search ranked the right document first only 80% of the time on natural
  questions, because people don't use the document's words.
- **Hybrid fixed both** and was the best method on both sets, for zero extra LLM cost.
- **The LLM re-ranker added nothing here, and cost 35 LLM calls, ~35k tokens and ~190 s.** With 29 clean
  chunks, hybrid is already perfect, so there is nothing left to fix. Re-ranking pays off with thousands of
  similar chunks, where the right one sits at rank 7 instead of 1. Always measure before adding a stage:
  "more AI" isn't automatically better.

This corpus is small, so these numbers are easy to reach. The *method* (one question set per kind of query,
every strategy scored the same way) is what transfers to real projects.

## Key ideas

- **Dense = meaning, sparse = exact tokens.** Real queries need both.
- **Fuse ranks, not scores.** BM25 scores and cosine similarities have different scales; RRF sidesteps that.
- **Retrieval is a funnel**: cheap methods over everything, expensive methods over a few candidates.
- **Build eval sets for each kind of query.** On the natural set alone, dense search looks nearly perfect and
  you'd never see the price problem.
- **Tokenization matters for BM25.** A naive `\w+` tokenizer turns `€149` into `149` and `2.5` into `2` and `5`.

## Exercises

1. In `bm25.py`, replace `TOKEN` with `re.compile(r"\w+")`. Run the tests and `--eval`: what breaks?
2. Try `RRF_K = 1` and `RRF_K = 1000`. What changes, and why?
3. Weight the methods: give dense results double weight in the fusion. Does any metric move?
4. Write 10 questions that are hard for *both* methods (synonyms + codes, like "the E-zero-seven thing").
   Does re-ranking help on those?
5. Plug `HybridRetriever` into project 05's `answer()` and rerun `--eval --answers`.

## Interview questions

- When does keyword search beat vector search, and vice versa?
- Explain BM25's IDF and length normalisation in plain words.
- How does Reciprocal Rank Fusion work, and why not just add the scores?
- What's the difference between a bi-encoder (embeddings) and a cross-encoder (re-ranker)?
- Your re-ranker improves quality by 2% but triples latency. How do you decide?

## What I learned

*(Your own words.)*
