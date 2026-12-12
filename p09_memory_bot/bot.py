"""A personal assistant that remembers you between sessions.

Every turn:   recall the memories most similar to the message -> answer with profile + recalls + chat
End session:  extract facts and memories from the transcript -> privacy filter -> save to disk
"""
from __future__ import annotations

from common.tracing import NullTracer, Tracer
from p09_memory_bot.extraction import extract
from p09_memory_bot.memory_store import MemoryStore, Recalled

RECALL_K = 3
DUPLICATE_SIMILARITY = 0.92   # a new memory this close to a stored one is the same memory: skip it

SYSTEM_PROMPT = """You are a friendly personal assistant with long-term memory.
What you know about the user (from earlier sessions):
{profile}

Memories that may be relevant to this message:
{memories}

Use this knowledge naturally when it helps; don't recite it. If you don't know something about the
user, say so: never guess personal details. Be brief."""


class MemoryBot:
    def __init__(self, store: MemoryStore, llm, tracer: Tracer | None = None):
        self.store, self.llm = store, llm
        self.tracer = tracer or NullTracer()
        self.session: list[dict] = []          # this session's messages (short-term memory)

    def recall(self, text: str) -> list[Recalled]:
        if not self.store.memories:
            return []                          # nothing stored: skip the embedding call
        return self.store.recall(self.llm.embed([text])[0], RECALL_K)

    def chat(self, user_text: str) -> str:
        recalled = self.recall(user_text)
        for r in recalled:
            self.tracer.event("info", f"recalled ({r.score:.2f}): {r.text}")
        system = SYSTEM_PROMPT.format(profile=self.store.profile_text(),
                                      memories="\n".join(f"- {r.text}" for r in recalled) or "(none)")
        self.session.append({"role": "user", "content": user_text})
        answer = self.llm.chat([{"role": "system", "content": system}] + self.session).text or ""
        self.session.append({"role": "assistant", "content": answer})
        return answer

    def end_session(self) -> dict:
        """Write what's worth keeping to long-term memory. Returns a report of what changed."""
        report = {"facts": {}, "forgotten": [], "memories": [], "duplicates": [], "blocked": []}
        if not self.session:
            return report
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in self.session)
        extraction, report["blocked"] = extract(transcript, self.store.profile_text(), self.llm)
        for fact in extraction.facts:
            if fact.value:
                self.store.set_fact(fact.key, fact.value)
                report["facts"][fact.key] = fact.value
            elif self.store.forget(fact.key):
                report["forgotten"].append(fact.key)
        if extraction.memories:
            vectors = self.llm.embed(extraction.memories)      # one batch request
            for text, vector in zip(extraction.memories, vectors):
                # Consolidation: talking about the same trek in a later session must not store it again.
                closest = self.store.recall(vector, k=1)
                if closest and closest[0].score >= DUPLICATE_SIMILARITY:
                    report["duplicates"].append(text)
                    continue
                self.store.add_memory(text, vector)
                report["memories"].append(text)
        self.store.save()
        self.session = []
        for kind in ("facts", "forgotten", "memories", "duplicates", "blocked"):
            if report[kind]:
                self.tracer.event("warning" if kind == "blocked" else "info", f"{kind}: {report[kind]}")
        return report
