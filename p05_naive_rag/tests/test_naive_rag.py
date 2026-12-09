"""Offline tests for project 05. FakeLLM's hash embeddings make texts that share words similar,
which is enough to test retrieval logic without any API call."""
import json

import pytest

from common.llm import FakeLLM
from p05_naive_rag.chunking import CORPUS_DIR, chunk_corpus, chunk_document, load_corpus, split_sections, windows
from p05_naive_rag.index import VectorIndex
from p05_naive_rag.rag import (NOT_FOUND, QUESTIONS_FILE, answer, answer_is_correct, format_context,
                               load_questions, retrieval_hit_rate)

DOC = """# Battery care

## Charging
Charge between 0 and 40 degrees. The fast charger costs 149 euro.

## Recycling
Drop old batteries at any service partner for free.
"""


# --------------------------------------------------------------------------- chunking
def test_split_sections_uses_headings():
    title, sections = split_sections(DOC)
    assert title == "Battery care"
    assert [h for h, _ in sections] == ["Charging", "Recycling"]


def test_chunks_carry_a_contextual_header():
    chunks = chunk_document("battery.md", DOC)
    assert [c.id for c in chunks] == ["battery.md#0", "battery.md#1"]
    assert chunks[0].text.startswith("Battery care > Charging\n")


def test_long_sections_are_split_with_overlap():
    words = [f"w{i}" for i in range(100)]
    parts = windows(words, size=40, overlap=10)
    assert all(len(p) <= 40 for p in parts)
    assert parts[0][-10:] == parts[1][:10]                 # neighbours share 10 words
    assert {w for p in parts for w in p} == set(words)     # nothing is lost


def test_overlap_must_be_smaller_than_window():
    with pytest.raises(ValueError):
        windows(["a"] * 10, size=5, overlap=5)


def test_real_corpus_chunks_are_unique_and_small():
    chunks = chunk_corpus(load_corpus())
    assert len({c.id for c in chunks}) == len(chunks)
    assert {c.doc for c in chunks} == {p.name for p in CORPUS_DIR.glob("*.md")}
    assert max(len(c.text.split()) for c in chunks) <= 200


# --------------------------------------------------------------------------- index
def make_index(tmp_path, llm=None):
    return VectorIndex.build(chunk_corpus({"battery.md": DOC}), llm or FakeLLM(), cache_dir=tmp_path)


def test_search_ranks_the_matching_chunk_first(tmp_path):
    hits = make_index(tmp_path).search("how do I recycle old batteries", k=2)
    assert hits[0].chunk.section == "Recycling"
    assert hits[0].score >= hits[1].score


def test_vectors_are_cached(tmp_path):
    class CountingLLM(FakeLLM):
        calls = 0

        def embed(self, texts):
            CountingLLM.calls += 1
            return super().embed(texts)

    make_index(tmp_path, CountingLLM())
    make_index(tmp_path, CountingLLM())           # same chunks + model: loaded from disk
    assert CountingLLM.calls == 1


# --------------------------------------------------------------------------- answering
def test_answer_maps_citations_to_chunks(tmp_path):
    llm = FakeLLM(['{"answer": "Drop them at a service partner.", "sources": [1, 1]}'])
    result = answer("how do I recycle old batteries", make_index(tmp_path), llm, k=2)
    assert result.citations == ["battery.md#1"]   # [1] = the top hit; duplicates removed
    assert result.found
    prompt = llm.requests[0]["messages"][1]["content"]
    assert "[1] (from battery.md)" in prompt and "[2]" in prompt


def test_citations_that_do_not_exist_are_dropped(tmp_path):
    llm = FakeLLM(['{"answer": "Yes.", "sources": [1, 7]}'])
    result = answer("recycle batteries", make_index(tmp_path), llm, k=2)
    assert result.citations == ["battery.md#1"] and result.invalid_citations == [7]


def test_not_found_answer(tmp_path):
    llm = FakeLLM([json.dumps({"answer": NOT_FOUND, "sources": []})])
    result = answer("who is the CEO", make_index(tmp_path), llm)
    assert not result.found and result.citations == []


def test_format_context_numbers_sources(tmp_path):
    hits = make_index(tmp_path).search("charger", k=2)
    assert format_context(hits).startswith("[1] (from battery.md)")


# --------------------------------------------------------------------------- evaluation
def test_question_set_is_valid():
    questions = load_questions(QUESTIONS_FILE)
    docs = set(load_corpus())
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        assert set(q["expected_docs"]) <= docs, q["id"]
        assert bool(q["expected_docs"]) == bool(q["answer_contains"]), q["id"]


def test_hit_rate_counts_expected_docs(tmp_path):
    index = make_index(tmp_path)
    questions = [
        {"id": "a", "question": "recycle old batteries", "expected_docs": ["battery.md"], "answer_contains": ["x"]},
        {"id": "b", "question": "who is the CEO", "expected_docs": [], "answer_contains": []},  # skipped
    ]
    rate, rows = retrieval_hit_rate(index, questions, k=1)
    assert rate == 1.0 and [r["id"] for r in rows] == ["a"] and rows[0]["rank"] == 1


def test_answer_scoring():
    from p05_naive_rag.rag import RagAnswer
    answerable = {"expected_docs": ["w.md"], "answer_contains": ["10 years", "ten years"]}
    unanswerable = {"expected_docs": [], "answer_contains": []}
    assert answer_is_correct(RagAnswer("q", "The frame has Ten years of cover.", []), answerable)
    assert not answer_is_correct(RagAnswer("q", NOT_FOUND, []), answerable)
    assert answer_is_correct(RagAnswer("q", NOT_FOUND, []), unanswerable)
    assert not answer_is_correct(RagAnswer("q", "The CEO is Jan.", []), unanswerable)
