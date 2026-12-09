"""Step 3 of RAG: retrieve -> put the chunks in the prompt -> answer WITH citations.

"Naive" RAG = always retrieve the top-k chunks for the raw question, and always answer from them.
No checking if retrieval was good, no second try. Projects 06 and 07 fix exactly those weaknesses,
and the evaluation below gives you the numbers to beat.

Two rules make RAG trustworthy:
1. GROUNDING: the model must answer only from the given context, and say so when the answer isn't there.
2. CITATIONS: every answer names the sources it used, so a human can check it. We validate the
   citations too: a model can cite source [7] when only 4 sources exist.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from common.structured import generate
from common.tracing import NullTracer, Tracer
from p05_naive_rag.index import Hit, VectorIndex

QUESTIONS_FILE = Path(__file__).resolve().parents[1] / "data" / "questions.json"
TOP_K = 4
NOT_FOUND = "I don't know based on the documents."

SYSTEM_PROMPT = f"""You answer customer questions for Voltera Cycles using ONLY the numbered sources below.
- Answer in 1-3 sentences. Include exact numbers, prices and codes from the sources.
- In "sources", list the numbers of the sources you actually used.
- If the sources do not contain the answer, set "answer" to exactly "{NOT_FOUND}" and "sources" to [].
  Never guess and never use outside knowledge."""


class RagReply(BaseModel):
    """What the model must return (validated by Pydantic, see common/structured.py)."""
    answer: str
    sources: list[int] = Field(default_factory=list, description="numbers of the sources used, e.g. [1, 3]")


@dataclass
class RagAnswer:
    question: str
    answer: str
    citations: list[str]                      # chunk ids, e.g. ["warranty.md#2"]
    hits: list[Hit] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return self.answer.strip() != NOT_FOUND


def format_context(hits: list[Hit]) -> str:
    """Number the chunks so the model can cite them: [1] ..., [2] ..."""
    return "\n\n".join(f"[{n}] (from {hit.chunk.doc})\n{hit.chunk.text}" for n, hit in enumerate(hits, start=1))


def answer(question: str, index: VectorIndex, llm, *, k: int = TOP_K, tracer: Tracer | None = None) -> RagAnswer:
    tracer = tracer or NullTracer()
    tracer.event("question", question)

    hits = index.search(question, k)                                        # 1. RETRIEVE
    for n, hit in enumerate(hits, start=1):
        tracer.event("tool_result", f"[{n}] {hit.chunk.id}  score={hit.score:.3f}")

    messages = [                                                            # 2. AUGMENT
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n\n{format_context(hits)}\n\nQuestion: {question}"},
    ]
    reply = generate(llm, messages, RagReply)                               # 3. GENERATE

    valid = [n for n in dict.fromkeys(reply.sources) if 1 <= n <= len(hits)]   # dedupe, keep order
    invalid = [n for n in reply.sources if not 1 <= n <= len(hits)]
    if invalid:
        tracer.event("warning", f"The model cited sources that don't exist: {invalid}")
    result = RagAnswer(question, reply.answer, [hits[n - 1].chunk.id for n in valid], hits, invalid)
    tracer.event("answer", f"{result.answer}\n   sources: {', '.join(result.citations) or 'none'}")
    return result


# --------------------------------------------------------------------------- evaluation
def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def retrieval_hit_rate(index: VectorIndex, questions: list[dict], k: int = TOP_K) -> tuple[float, list[dict]]:
    """Hit rate@k: for what share of questions is an expected document among the top-k chunks?

    This measures RETRIEVAL ONLY (no LLM call), so it's cheap and you can run it after every change
    to chunk size, k, or the embedding model. If the right chunk isn't retrieved, no prompt can save
    the answer. Unanswerable questions (no expected docs) are skipped here.
    """
    answerable = [q for q in questions if q["expected_docs"]]
    vectors = index.embedder.embed([q["question"] for q in answerable])   # one batch request
    rows = []
    for q, vector in zip(answerable, vectors):
        docs = [hit.chunk.doc for hit in index.search_by_vector(vector, k)]
        rank = next((i for i, d in enumerate(docs, start=1) if d in q["expected_docs"]), None)
        rows.append({"id": q["id"], "question": q["question"], "hit": rank is not None, "rank": rank, "retrieved": docs})
    rate = sum(r["hit"] for r in rows) / len(rows) if rows else 0.0
    return rate, rows


def answer_is_correct(result: RagAnswer, question: dict) -> bool:
    """Simple, explainable checks (project 14 adds an LLM judge for fuzzier answers)."""
    if not question["expected_docs"]:            # unanswerable: the correct answer is "I don't know"
        return not result.found
    text = result.answer.lower()
    return result.found and any(s.lower() in text for s in question["answer_contains"])
