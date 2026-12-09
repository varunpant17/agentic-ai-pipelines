"""Short-term memory for a chat: what to send to the model when the conversation gets long.

A model has no memory between calls: every request must re-send the conversation. That costs tokens on
EVERY turn (turn 50 re-sends turns 1-49), and eventually the conversation no longer fits in the context
window at all. Three strategies:

    full     send everything                     perfect recall, cost grows every turn, then breaks
    window   send only the last N messages       cheap and simple, but forgets everything older
    summary  rolling summary + last N messages   older turns are folded into a short summary when
                                                 the context goes over a token budget

"summary" is what most production chat assistants do. The risk is that the summary loses or garbles
facts, so the summariser prompt says exactly what must survive, and the evaluation checks it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

STRATEGIES = ("full", "window", "summary")

SUMMARY_PROMPT = """You maintain the running memory of a customer-support conversation.
Merge the CURRENT SUMMARY with the NEW MESSAGES into one updated summary. Always keep:
- who the user is and every identifier (names, order numbers, models, addresses)
- the user's preferences and constraints
- problems reported, what fixed them, and anything agreed or promised
- open questions or tasks
When new information replaces old information (e.g. a new address), keep ONLY the latest version and
note that it changed. Drop small talk and general advice. At most 150 words. Output only the summary."""


def estimate_tokens(text: str) -> int:
    """~4 characters per token for English. Good enough to decide WHEN to compress.
    (For billing, use the exact counts the API returns: see llm.usage.)"""
    return max(1, len(text) // 4)


@dataclass
class ConversationMemory:
    strategy: str = "summary"
    budget_tokens: int = 400       # compress when the stored messages exceed this
    keep_recent: int = 6           # messages kept word for word (an even number keeps user/assistant pairs)
    summary: str = ""
    messages: list[dict] = field(default_factory=list)
    compressions: int = 0

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy!r}, choose from {STRATEGIES}")

    def add(self, role: str, content: str, llm=None) -> None:
        self.messages.append({"role": role, "content": content})
        if self.strategy == "window":
            self.messages = self.messages[-self.keep_recent:]
        elif self.strategy == "summary" and self.stored_tokens() > self.budget_tokens:
            if llm is None:
                raise ValueError("the summary strategy needs an llm to compress with")
            self.compress(llm)

    def stored_tokens(self) -> int:
        return sum(estimate_tokens(m["content"]) for m in self.messages)

    def compress(self, llm) -> None:
        """Fold every message except the most recent ones into the summary (one LLM call)."""
        old, recent = self.messages[:-self.keep_recent], self.messages[-self.keep_recent:]
        if not old:
            return
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in old)
        request = [{"role": "system", "content": SUMMARY_PROMPT},
                   {"role": "user", "content": f"CURRENT SUMMARY:\n{self.summary or '(empty)'}\n\n"
                                               f"NEW MESSAGES:\n{transcript}"}]
        self.summary = (llm.chat(request, temperature=0).text or self.summary).strip()
        self.messages = recent
        self.compressions += 1

    def build(self, system_prompt: str) -> list[dict]:
        """The messages to send to the model for the next reply."""
        out = [{"role": "system", "content": system_prompt}]
        if self.summary:
            out.append({"role": "system", "content": f"Summary of the earlier conversation:\n{self.summary}"})
        return out + list(self.messages)
