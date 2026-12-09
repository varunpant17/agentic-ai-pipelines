# 05 · Naive RAG

**Concept: Retrieval-Augmented Generation: give the model the right pages before it answers.**
Chunking, embeddings, similarity search, grounded answers with citations, and measuring all of it.

## Why this exists

A model only knows what it saw in training. It has never seen your company's help centre, contracts or
code, and when asked anyway, it confidently invents answers. RAG fixes this without retraining: **find the
relevant text first, paste it into the prompt, and tell the model to answer only from it.** Most
"chat with your documents" products are RAG.

The corpus is the help centre of **Voltera Cycles, a made-up e-bike company** ([`data/`](../data/)). Because
it's made up, the model can't know the answers: if it gets them right, retrieval worked.

## How it works

```
 OFFLINE (once)                                  ONLINE (every question)
 8 docs ─► chunk ─► 29 chunks ─► embed ─► vectors     question ─► embed ─► cosine similarity vs all vectors
                                    │  (cached)                                  │
                                    └──────────────────────────────────────────► top-k chunks
                                                                                  │
                          prompt = rules + "[1] chunk … [2] chunk …" + question ◄┘
                                                                                  │
                                       LLM ─► {"answer": "...", "sources": [1]} ─► validate citations
```

"Naive" means: always retrieve top-k for the raw question, always answer from it, never check. Projects 06
and 07 fix those weaknesses, and this project's evaluation gives them a baseline to beat.

## Files (read in this order)

| File | What to look at |
|---|---|
| [`chunking.py`](chunking.py) | Split by `##` sections, window long ones with overlap, add a "Title > Section" header to each chunk. |
| [`index.py`](index.py) | A vector index in ~40 lines of numpy, plus a disk cache so the corpus is embedded only once. |
| [`rag.py`](rag.py) | Retrieve → augment → generate. The grounding prompt, citation checks, and the evaluation functions. |
| [`__main__.py`](__main__.py) | `--chunks`, `--eval`, `--eval --answers`. |
| [`tests/test_naive_rag.py`](tests/test_naive_rag.py) | Chunking, ranking, caching, citation validation, scoring: all offline. |

## Run it

```powershell
python -m p05_naive_rag --chunks                     # see the 29 chunks (no API call)
python -m p05_naive_rag                              # demo: "My display shows E12. What should I do?"
python -m p05_naive_rag "Can I return a helmet after 3 weeks?"
python -m p05_naive_rag --eval                       # retrieval quality: embeddings only, ~2 s
python -m p05_naive_rag --eval --answers             # + answer and score all 22 questions (~90 s)
pytest p05_naive_rag
```

## Real results (gemini-3.5-flash-lite + gemini-embedding-001, k = 4)

| Metric | Result | Meaning |
|---|---|---|
| Retrieval hit rate@4 | **100%** (20/20) | the right document was always among the 4 chunks |
| Hit@1 | **95%** | ranked first 19 times out of 20 (q07 "folding bike" was ranked 2nd) |
| MRR | **0.97** | mean reciprocal rank: 1.0 = always first |
| Answer accuracy | **21/22** on the first run | both unanswerable questions correctly got "I don't know" |
| Cost | 22 LLM calls, ~9.3k tokens in, ~83 s | about 420 input tokens per question |

The one "failure" was **the grader's fault, not the model's**: it answered "a 10-year warranty", and the
check looked for "10 years". The fix was adding `10-year` to the accepted answers. Remember this when you
build evals: string matching is cheap and transparent, but brittle. Project 14 adds an LLM judge for this.

A small, clean corpus makes naive RAG look perfect. It breaks down with many similar documents, exact codes
or names that embeddings blur ("T7" vs "T9"), and questions that need several chunks. Project 06 adds
keyword search for exactly that.

## Key ideas

- **Chunking is a trade-off.** Big chunks blur topics into one vector; tiny chunks lose context. Structure
  (headings) is usually the best place to cut, and a "Title > Section" header puts the context back.
- **Embeddings compare meaning, not words.** "sent by plane" finds "air freight". Normalise the vectors and
  similarity is just a dot product.
- **Measure retrieval separately from generation.** If the right chunk isn't retrieved, no prompt can save
  the answer. Hit rate costs only embedding calls, so run it after every change.
- **Grounding + citations make answers checkable.** Validate the citations too: a model can cite source [7]
  out of 4.
- **"I don't know" is a feature.** Questions with no answer in the corpus (q21, q22) are in the test set on
  purpose: a system that invents a CEO is worse than one that admits it doesn't know.
- **Cache embeddings.** They're deterministic, so key the cache by model + text and rebuild only on change.

## Exercises

1. Run `--eval` with `-k 1` and `-k 2`. Where does hit rate drop, and what does that cost in answer accuracy?
2. Set `MAX_WORDS = 40` in `chunking.py`, run `--chunks` and `--eval`. Then try 400. What happens to hit@1?
3. Remove the "Title > Section" header from chunk texts. Which questions get worse?
4. Add a 9th document about a "Voltera Road R5" road bike. Does q22 now get answered, and does anything else break?
5. Ask "Compare the weight of all four bikes." Naive RAG retrieves 4 chunks: is that enough? Why?

## Interview questions

- Explain RAG end to end. When would you fine-tune instead?
- How do you choose chunk size and overlap? How would you test the choice?
- How do you evaluate a RAG system? Which metrics, for retrieval and for answers?
- What is cosine similarity, and why normalise embeddings?
- How do you stop a RAG system from hallucinating when the answer isn't in the documents?

## What I learned

*(Your own words.)*
