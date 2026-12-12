"""Hard rules a draft must follow, checked by CODE.

Some qualities need judgement ("is the tone right?"), so an LLM critic scores them. Others are simply
true or false ("is it under 110 words?", "does it mention €5,290?"). LLMs are surprisingly bad at the
second kind: they can't count words reliably and will happily say "all facts included" when one is
missing. So the rule of thumb is: **anything a program can check, a program checks.** The critic then
receives these results as facts, instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Task:
    id: str
    brief: str
    facts: list[str]
    min_words: int
    max_words: int
    must_include: list[list[str]] = field(default_factory=list)   # each inner list: any one of these
    must_not_include: list[str] = field(default_factory=list)


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def contains(text: str, phrase: str) -> bool:
    """Case-insensitive, and whole words for plain words ("best" must not match "bestseller")."""
    if re.fullmatch(r"[\w-]+", phrase):
        return re.search(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", text, re.IGNORECASE) is not None
    return phrase.lower() in text.lower()


def check(text: str, task: Task) -> list[str]:
    """Every rule the text breaks, as a short message. An empty list means it passes."""
    problems = []
    words = word_count(text)
    if words < task.min_words:
        problems.append(f"too short: {words} words, needs at least {task.min_words}")
    if words > task.max_words:
        problems.append(f"too long: {words} words, maximum is {task.max_words}")
    for options in task.must_include:
        if not any(contains(text, o) for o in options):
            problems.append(f"missing required phrase: {' or '.join(repr(o) for o in options)}")
    for banned in task.must_not_include:
        if contains(text, banned):
            problems.append(f"contains banned phrase: {banned!r}")
    return problems
