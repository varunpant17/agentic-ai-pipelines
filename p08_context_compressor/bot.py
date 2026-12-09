"""A support chatbot whose short-term memory is a ConversationMemory, plus the strategy comparison."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from p08_context_compressor.memory import STRATEGIES, ConversationMemory

CONVERSATION_FILE = Path(__file__).resolve().parent / "conversation.json"

SYSTEM_PROMPT = """You are the support assistant of Voltera Cycles, an e-bike company.
Be brief and friendly. Use what you know about this customer from the conversation.
If you don't know something about the customer, say so instead of guessing."""


def reply(memory: ConversationMemory, user_text: str, llm) -> str:
    """One chat turn: remember the user message, answer from memory, remember the answer."""
    memory.add("user", user_text, llm)
    answer = llm.chat(memory.build(SYSTEM_PROMPT)).text or ""
    memory.add("assistant", answer, llm)
    return answer


# --------------------------------------------------------------------------- evaluation
@dataclass
class StrategyResult:
    strategy: str
    correct: int
    total: int
    quiz_input_tokens: int     # exact, from the API: what the 6 quiz requests cost
    summary_calls: int
    answers: list[tuple[str, str, bool]]   # (question, answer, correct?)


def load_conversation(path: Path = CONVERSATION_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_strategy(strategy: str, conversation: dict, llm, **memory_options) -> StrategyResult:
    """Replay a recorded conversation into memory (no LLM calls except summaries), then quiz the bot.

    Replaying recorded turns instead of chatting live keeps the test cheap and identical for every
    strategy: only the memory strategy differs. Quiz answers are NOT added to memory, so every
    question sees the same context.
    """
    memory = ConversationMemory(strategy=strategy, **memory_options)
    for turn in conversation["turns"]:
        memory.add("user", turn["user"], llm)
        memory.add("assistant", turn["assistant"], llm)

    tokens_before, answers = llm.usage.input_tokens, []
    for q in conversation["quiz"]:
        response = llm.chat(memory.build(SYSTEM_PROMPT) + [{"role": "user", "content": q["question"]}], temperature=0)
        text = response.text or ""
        ok = any(s.lower() in text.lower() for s in q["answer_contains"])
        answers.append((q["question"], text, ok))
    return StrategyResult(strategy, sum(a[2] for a in answers), len(answers),
                          llm.usage.input_tokens - tokens_before, memory.compressions, answers)


def compare(conversation: dict, llm, strategies=STRATEGIES, **memory_options) -> list[StrategyResult]:
    return [evaluate_strategy(s, conversation, llm, **memory_options) for s in strategies]
