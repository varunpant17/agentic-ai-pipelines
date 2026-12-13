"""A model cascade: ask the SMALL (cheap, fast) model first; escalate to the BIG model only when needed.

    question ─► retrieve chunks (once) ─► SMALL model ─► answer + self-rated confidence + sources
                                                            │
                                    escalation checks: low confidence? "I don't know"? no valid sources?
                                              │ no                                  │ yes
                                              ▼                                     ▼
                                      return small answer              BIG model, same chunks ─► answer

Why: most questions are easy, and a small model answers them just as well for a fraction of the cost.
Paying the big model for every question wastes money; using only the small one loses the hard ones.
A cascade tries to get big-model accuracy at close to small-model cost.

The hard part is the ESCALATION SIGNAL: how do we know the small model is wrong without the answer key?
We combine three cheap signals and then MEASURE how well each one works (see evaluate.py):
1. the model's self-rated confidence (1-5): free, but models are often overconfident;
2. "I don't know": the small model may just have failed to combine the facts;
3. citation checks: an answer that cites no valid source is not grounded.

Both models see the SAME retrieved chunks, so any difference in quality comes from the model alone.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from common.structured import generate
from common.tracing import NullTracer, Tracer
from p05_naive_rag.index import Hit, VectorIndex
from p05_naive_rag.rag import NOT_FOUND, SYSTEM_PROMPT as RAG_PROMPT, format_context
from p15_model_cascade.pricing import cost_usd

SMALL_MODEL = os.environ.get("CASCADE_SMALL_MODEL", "").strip() or "gemini-3.5-flash-lite"
BIG_MODEL = os.environ.get("CASCADE_BIG_MODEL", "").strip() or "gemini-3.5-flash"
TOP_K = 4

SYSTEM_PROMPT = RAG_PROMPT + """
- Some questions need you to combine facts from several sources or to calculate (fees, totals, dates).
  Do that step by step in your head and give the final number.
- In "confidence", rate from 1 to 5 how sure you are that your answer is correct AND fully supported:
  5 = stated directly in a source; 4 = a simple combination of facts; 3 = a calculation or several facts
  combined, and you might have made a mistake; 2 = partly supported; 1 = guessing."""


class CascadeReply(BaseModel):
    answer: str
    sources: list[int] = Field(default_factory=list, description="numbers of the sources used, e.g. [1, 3]")
    confidence: int = Field(description="1 (guessing) to 5 (stated directly in a source)")


@dataclass
class Attempt:
    """One model's answer, with what it cost."""
    model: str
    answer: str
    sources: list[str]                     # chunk ids
    confidence: int
    invalid_citations: list[int] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0                 # visible output
    reasoning_tokens: int = 0              # hidden thinking, billed as output
    seconds: float = 0.0

    @property
    def found(self) -> bool:
        return self.answer.strip() != NOT_FOUND

    @property
    def cost(self) -> float:
        return cost_usd(self.model, self.input_tokens, self.output_tokens + self.reasoning_tokens)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("model", "answer", "sources", "confidence", "invalid_citations",
                                              "input_tokens", "output_tokens", "reasoning_tokens", "seconds")}

    @classmethod
    def from_dict(cls, data: dict) -> "Attempt":
        return cls(**data)


@dataclass(frozen=True)
class Policy:
    """When to escalate. min_confidence=0 switches the confidence check off."""
    min_confidence: int = 4
    escalate_if_not_found: bool = True
    escalate_if_no_citations: bool = True

    @property
    def name(self) -> str:
        parts = [f"conf<{self.min_confidence}"] if self.min_confidence else []
        parts += ["don't-know"] if self.escalate_if_not_found else []
        parts += ["no-citation"] if self.escalate_if_no_citations else []
        return "cascade: " + (" | ".join(parts) or "never")


def escalation_reasons(attempt: Attempt, policy: Policy) -> list[str]:
    """Why the small model's answer should NOT be trusted (empty list = keep it)."""
    reasons = []
    if attempt.confidence < policy.min_confidence:
        reasons.append(f"confidence {attempt.confidence} < {policy.min_confidence}")
    if policy.escalate_if_not_found and not attempt.found:
        reasons.append("small model said it doesn't know")
    if policy.escalate_if_no_citations and attempt.found and not attempt.sources:
        reasons.append("answer cites no valid source")
    return reasons


def ask(llm, question: str, hits: list[Hit]) -> Attempt:
    """One model answers from the given chunks. Cost is measured from the client's usage counters."""
    before = (llm.usage.input_tokens, llm.usage.output_tokens, llm.usage.reasoning_tokens)
    started = time.perf_counter()
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Sources:\n\n{format_context(hits)}\n\nQuestion: {question}"}]
    reply = generate(llm, messages, CascadeReply)
    valid = [n for n in dict.fromkeys(reply.sources) if 1 <= n <= len(hits)]
    return Attempt(
        model=llm.model, answer=reply.answer, sources=[hits[n - 1].chunk.id for n in valid],
        confidence=min(5, max(1, reply.confidence)),                 # clamp: never trust model output
        invalid_citations=[n for n in reply.sources if not 1 <= n <= len(hits)],
        input_tokens=llm.usage.input_tokens - before[0], output_tokens=llm.usage.output_tokens - before[1],
        reasoning_tokens=llm.usage.reasoning_tokens - before[2], seconds=time.perf_counter() - started)


@dataclass
class CascadeResult:
    question: str
    attempts: list[Attempt]
    reasons: list[str]                     # why it escalated (empty = small answer kept)

    @property
    def final(self) -> Attempt:
        return self.attempts[-1]

    @property
    def escalated(self) -> bool:
        return len(self.attempts) > 1

    @property
    def cost(self) -> float:
        return sum(a.cost for a in self.attempts)   # escalation pays for BOTH calls

    @property
    def seconds(self) -> float:
        return sum(a.seconds for a in self.attempts)


def run_cascade(question: str, index: VectorIndex, small, big, policy: Policy = Policy(), *, k: int = TOP_K,
                tracer: Tracer | None = None) -> CascadeResult:
    tracer = tracer or NullTracer()
    tracer.event("question", question)
    hits = index.search(question, k)                      # retrieve ONCE: both models get the same chunks

    first = ask(small, question, hits)
    tracer.event("answer", f"[{first.model}] {first.answer}  (confidence {first.confidence}, "
                           f"sources {', '.join(first.sources) or 'none'})")
    reasons = escalation_reasons(first, policy)
    if not reasons:
        tracer.event("decision", "small answer kept")
        return CascadeResult(question, [first], [])

    tracer.event("decision", "escalate: " + "; ".join(reasons))
    second = ask(big, question, hits)
    tracer.event("answer", f"[{second.model}] {second.answer}  (confidence {second.confidence}, "
                           f"sources {', '.join(second.sources) or 'none'})")
    return CascadeResult(question, [first, second], reasons)
