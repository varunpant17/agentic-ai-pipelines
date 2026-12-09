"""Offline tests for project 06 (FakeLLM hash embeddings, no API calls)."""
import json

import pytest

from common.llm import FakeLLM
from p05_naive_rag.chunking import chunk_corpus, chunk_document, load_corpus
from p05_naive_rag.index import Hit
from p06_hybrid_retrieval.bm25 import BM25Index, tokenize
from p06_hybrid_retrieval.evaluate import first_relevant_rank, load_keyword_questions, score_method
from p06_hybrid_retrieval.fusion import reciprocal_rank_fusion
from p06_hybrid_retrieval.rerank import llm_rerank
from p06_hybrid_retrieval.retriever import HybridRetriever

DOC = """# Help

## Errors
Error E01 means the speed sensor failed. Error E03 means a brake lever is stuck.

## Charger
The fast charger costs €149 and charges the battery in 2.5 hours.

## Bikes
The bike is light. The bike is fast. The bike is great for every bike rider.
"""


@pytest.fixture
def chunks():
    return chunk_document("help.md", DOC)


# --------------------------------------------------------------------------- BM25
def test_tokenizer_keeps_codes_prices_and_decimals():
    assert tokenize("Is E07 €149 or $49 for 2.5 h?") == ["e07", "€149", "$49", "2.5", "h"]


def test_bm25_finds_exact_codes(chunks):
    hits = BM25Index(chunks).search("E03")
    assert [h.chunk.section for h in hits] == ["Errors"]       # only chunks containing the word


def test_rare_words_weigh_more_than_common_ones(chunks):
    index = BM25Index(chunks)
    assert index.idf["e01"] > index.idf["help"]       # "help" is in every chunk header


def test_no_shared_word_means_no_result(chunks):
    assert BM25Index(chunks).search("helicopter") == []


# --------------------------------------------------------------------------- fusion
def test_rrf_rewards_agreement():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert max(fused, key=fused.get) == "b"      # 2nd + 1st beats 1st + 3rd


def test_rrf_includes_items_from_either_list():
    assert {i for i, _ in reciprocal_rank_fusion([["a"], ["z"]])} == {"a", "z"}


# --------------------------------------------------------------------------- re-ranking
def test_rerank_orders_by_llm_score(chunks):
    candidates = [Hit(c, 0.0) for c in chunks]          # Errors, Charger, Bikes
    llm = FakeLLM(['{"ratings": [{"passage": 1, "score": 0}, {"passage": 2, "score": 3}, {"passage": 3, "score": 1}]}'])
    ranked = llm_rerank("price of the fast charger", candidates, llm, k=2)
    assert [h.chunk.section for h in ranked] == ["Charger", "Bikes"]


def test_rerank_tolerates_missing_and_bogus_ratings(chunks):
    candidates = [Hit(c, 0.0) for c in chunks]
    llm = FakeLLM(['{"ratings": [{"passage": 3, "score": 2}, {"passage": 9, "score": 3}]}'])
    ranked = llm_rerank("q", candidates, llm, k=3)
    assert [h.chunk.section for h in ranked] == ["Bikes", "Errors", "Charger"]   # unrated keep their order


def test_rerank_with_no_candidates_makes_no_call():
    llm = FakeLLM([])
    assert llm_rerank("q", [], llm) == [] and llm.requests == []


# --------------------------------------------------------------------------- retriever
def test_all_methods_return_k_results(chunks, tmp_path):
    llm = FakeLLM(['{"ratings": [{"passage": 1, "score": 3}]}'])
    retriever = HybridRetriever(chunks, llm, llm, cache_dir=tmp_path)
    for method in ("dense", "hybrid", "rerank"):
        assert len(retriever.search("E03 brake lever", method, k=2)) == 2
    assert retriever.search("E03 brake lever", "hybrid", k=1)[0].chunk.section == "Errors"


def test_unknown_method_and_missing_llm(chunks, tmp_path):
    retriever = HybridRetriever(chunks, FakeLLM(), cache_dir=tmp_path)
    with pytest.raises(ValueError):
        retriever.search("q", "magic")
    with pytest.raises(ValueError):
        retriever.search("q", "rerank")


# --------------------------------------------------------------------------- evaluation
def test_first_relevant_rank():
    assert first_relevant_rank(["a.md", "b.md"], ["b.md"]) == 2
    assert first_relevant_rank(["a.md"], ["b.md"]) is None


def test_score_method(chunks, tmp_path):
    retriever = HybridRetriever(chunks, FakeLLM(), cache_dir=tmp_path)
    questions = [{"id": "x", "question": "E01", "expected_docs": ["help.md"]},
                 {"id": "y", "question": "who", "expected_docs": []}]          # skipped
    s = score_method(retriever, questions, "keyword", "t", k=1)
    assert (s.hit_at_1, s.hit_at_k, s.mrr, s.misses) == (1.0, 1.0, 1.0, [])


def test_keyword_questions_point_at_real_docs():
    docs = set(load_corpus())
    questions = load_keyword_questions()
    assert len({q["id"] for q in questions}) == len(questions) == 15
    assert all(set(q["expected_docs"]) <= docs for q in questions)


def test_keyword_search_answers_every_keyword_question():
    """BM25 needs no API, so its result on the real corpus is a cheap regression test."""
    index = BM25Index(chunk_corpus(load_corpus()))
    for q in load_keyword_questions():
        assert index.search(q["question"], 1)[0].chunk.doc in q["expected_docs"], q["id"]
