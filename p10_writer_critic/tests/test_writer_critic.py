"""Offline tests for project 10. The FakeLLM script follows the loop's call order:
draft, critique, [revise, critique] ..., and for the judge: verdict (A/B order), verdict (swapped)."""
import json

import pytest

from common.llm import FakeLLM
from p10_writer_critic.__main__ import load_tasks
from p10_writer_critic.checks import Task, check, contains, word_count
from p10_writer_critic.judge import compare
from p10_writer_critic.reflection import reflect

TASK = Task(id="t", brief="Describe the bike.", facts=["Price €100"], min_words=5, max_words=12,
            must_include=[["€100"], ["test ride", "order"]], must_not_include=["best"])
GOOD = "A light city bike for €100. Book a test ride today."            # 11 words, all rules met
BAD = "The best bike ever made for everyone."                            # banned word, missing facts


def crit(score=5, fixes=None):
    return json.dumps({"scores": {"accuracy": score, "completeness": score, "clarity": score, "tone": score},
                       "fixes": fixes or []})


def verdict(winner):
    return json.dumps({"reason": "because", "winner": winner})


# --------------------------------------------------------------------------- checks
def test_checks_find_every_problem():
    problems = check(BAD, TASK)
    assert any("missing required phrase: '€100'" in p for p in problems)
    assert any("banned phrase: 'best'" in p for p in problems)
    assert check(GOOD, TASK) == []


def test_length_limits():
    assert "too short" in check("€100 order", TASK)[0]
    assert any("too long" in p for p in check(GOOD + " More words here, many more words.", TASK))


def test_banned_words_match_whole_words_only():
    assert contains("the best bike", "best") and not contains("a bestseller", "best")
    assert contains("PRICE €5,290 now", "€5,290")


def test_word_count():
    assert word_count("one two  three\nfour") == 4


def test_real_tasks_load():
    tasks = load_tasks()
    assert set(tasks) == {"product_blurb", "theft_email", "release_note", "push_notification"}
    assert all(t.min_words < t.max_words for t in tasks.values())


# --------------------------------------------------------------------------- the loop
def test_stops_immediately_when_the_first_draft_passes():
    llm = FakeLLM([GOOD, crit(5)])
    result = reflect(TASK, llm)
    assert result.stop_reason == "passed" and len(result.rounds) == 1 and len(llm.requests) == 2


def test_revises_until_it_passes():
    llm = FakeLLM([BAD, crit(2, ["remove 'best'"]), GOOD, crit(5)])
    result = reflect(TASK, llm)
    assert result.stop_reason == "passed" and result.best.draft == GOOD
    revise_prompt = llm.requests[2]["messages"][1]["content"]
    assert "remove 'best'" in revise_prompt and "banned phrase" in revise_prompt   # critic + code checks


def test_critic_receives_the_code_check_results():
    llm = FakeLLM([BAD, crit(2), GOOD, crit(5)])
    reflect(TASK, llm)
    assert "FAILED: contains banned phrase: 'best'" in llm.requests[1]["messages"][1]["content"]


def test_keeps_the_best_draft_when_a_revision_gets_worse():
    medium = "A city bike for €100 that is the best."                     # breaks 2 rules
    llm = FakeLLM([medium, crit(3), BAD, crit(2)])                        # the revision breaks 3
    result = reflect(TASK, llm)
    assert result.stop_reason == "no_improvement" and result.best.draft == medium


def test_low_rubric_scores_block_passing_even_if_rules_pass():
    llm = FakeLLM([GOOD, crit(3, ["warmer tone"]), GOOD + "", crit(3)])
    result = reflect(TASK, llm)
    assert result.stop_reason == "no_improvement" and not result.best.passed


def test_max_rounds():
    script = [BAD, crit(1)]
    better = ["The best bike for €100.", "The best bike for €100, order now.", "A good bike for €100, order now, best."]   # each one a bit better
    for i, text in enumerate(better):
        script += [text, crit(2 + i)]
    result = reflect(TASK, FakeLLM(script), max_rounds=3)
    assert result.stop_reason == "max_rounds" and len(result.rounds) == 4


# --------------------------------------------------------------------------- the judge
def test_judge_needs_agreement_in_both_orders():
    assert compare(TASK, BAD, GOOD, FakeLLM([verdict("B"), verdict("A")])) == "candidate"
    assert compare(TASK, BAD, GOOD, FakeLLM([verdict("A"), verdict("B")])) == "baseline"


def test_position_bias_becomes_a_tie():
    assert compare(TASK, BAD, GOOD, FakeLLM([verdict("A"), verdict("A")])) == "tie"   # always picks "first"


def test_identical_texts_skip_the_judge():
    llm = FakeLLM([])
    assert compare(TASK, GOOD, GOOD, llm) == "tie" and llm.requests == []
