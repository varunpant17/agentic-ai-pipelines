"""Offline tests for project 09. The PostgreSQL test runs only when DATABASE_URL is set."""
import json
import os
import uuid

import numpy as np
import pytest

from common.llm import FakeLLM
from p09_memory_bot.bot import MemoryBot
from p09_memory_bot.extraction import clean_key, extract, is_sensitive
from p09_memory_bot.memory_store import JsonBackend, MemoryStore, choose_backend


def extraction_reply(facts=None, memories=None):
    return json.dumps({"facts": [{"key": k, "value": v} for k, v in (facts or {}).items()],
                       "memories": memories or []})


@pytest.fixture
def store(tmp_path):
    return MemoryStore("tester", JsonBackend(tmp_path))


# --------------------------------------------------------------------------- store
def test_profile_and_memories_survive_a_restart(tmp_path):
    store = MemoryStore("ananya", JsonBackend(tmp_path))
    store.set_fact("city", "Pune")
    store.add_memory("trek in June", FakeLLM().embed(["trek in June"])[0])
    store.save()
    again = MemoryStore("ananya", JsonBackend(tmp_path))
    assert again.profile["city"]["value"] == "Pune"
    assert [m["text"] for m in again.memories] == ["trek in June"]


def test_recall_returns_most_similar_first(store):
    llm = FakeLLM()
    for text in ["planning a trek to Hampta Pass", "bought a new laptop", "sister's wedding in May"]:
        store.add_memory(text, llm.embed([text])[0])
    hits = store.recall(llm.embed(["when is the trek to Hampta"])[0], k=2)
    assert hits[0].text == "planning a trek to Hampta Pass" and len(hits) == 2


def test_forget_and_wipe(tmp_path):
    store = MemoryStore("u1", JsonBackend(tmp_path))
    store.set_fact("city", "Pune")
    assert store.forget("city") and not store.forget("city")
    store.set_fact("diet", "vegetarian")
    store.save()
    store.wipe()
    assert MemoryStore("u1", JsonBackend(tmp_path)).profile == {}
    assert not (tmp_path / "u1.json").exists()


@pytest.mark.parametrize("bad", ["../evil", "a b", "x;DROP TABLE", ""])
def test_user_names_are_restricted(bad, tmp_path):
    with pytest.raises(ValueError):
        MemoryStore(bad, JsonBackend(tmp_path))


def test_unknown_store():
    with pytest.raises(ValueError):
        choose_backend("redis")


# --------------------------------------------------------------------------- extraction + privacy
@pytest.mark.parametrize("text", ["card 4111 1111 1111 1111", "my password is hunter2",
                                  "key AIzaSyA1234567890abcdefghijk", "postgresql://u:pw@host/db",
                                  "Bearer abcdefghijklmnop", "IBAN NL91 ABNA 0417 1643 00"])
def test_sensitive_values_are_detected(text):
    assert is_sensitive(text)


@pytest.mark.parametrize("text", ["lives in Pune", "likes pineapple", "trek in June 2026", "has 2 kids"])
def test_normal_values_pass(text):
    assert not is_sensitive(text)


def test_extract_blocks_secrets_even_if_the_model_returns_them():
    llm = FakeLLM([extraction_reply({"Home City": "Pune", "card_number": "4111 1111 1111 1111"},
                                    ["Planning a trek", "Shared password hunter2"])])
    extraction, blocked = extract("...", "(nothing yet)", llm)
    assert [(f.key, f.value) for f in extraction.facts] == [("home_city", "Pune")]
    assert extraction.memories == ["Planning a trek"]
    assert len(blocked) == 2


def test_clean_key():
    assert clean_key(" Home City! ") == "home_city"


# --------------------------------------------------------------------------- bot
def test_end_session_saves_facts_and_memories(store):
    llm = FakeLLM(["Nice to meet you!", extraction_reply({"name": "Ananya"}, ["Planning a trek in June"])])
    bot = MemoryBot(store, llm)
    bot.chat("I'm Ananya, planning a trek in June")
    report = bot.end_session()
    assert report["facts"] == {"name": "Ananya"} and report["memories"] == ["Planning a trek in June"]
    assert store.profile["name"]["value"] == "Ananya" and len(store.memories) == 1
    assert bot.session == []


def test_profile_and_recalled_memories_reach_the_prompt(store):
    llm = FakeLLM(["Hi Ananya"])
    store.set_fact("name", "Ananya")
    store.add_memory("Planning a trek to Hampta Pass", llm.embed(["Planning a trek to Hampta Pass"])[0])
    MemoryBot(store, llm).chat("what about my trek?")
    system = llm.requests[0]["messages"][0]["content"]
    assert "name: Ananya" in system and "Hampta Pass" in system


def test_empty_value_means_forget(store):
    store.set_fact("city", "Pune")
    llm = FakeLLM(["ok", extraction_reply({"city": ""})])
    bot = MemoryBot(store, llm)
    bot.chat("please forget where I live")
    assert bot.end_session()["forgotten"] == ["city"] and "city" not in store.profile


def test_empty_session_makes_no_call(store):
    llm = FakeLLM([])
    assert MemoryBot(store, llm).end_session()["facts"] == {}
    assert llm.requests == []


# --------------------------------------------------------------------------- PostgreSQL (optional)
@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL not set (see GUIDE.md)")
def test_postgres_round_trip():
    backend = choose_backend("postgres")
    user = f"test_{uuid.uuid4().hex[:8]}"
    try:
        store = MemoryStore(user, backend)
        store.set_fact("city", "Pune")
        store.add_memory("trek in June", np.array([0.6, 0.8], dtype=np.float32))
        store.save()
        again = MemoryStore(user, backend)
        assert again.profile["city"]["value"] == "Pune"
        assert again.memories[0]["text"] == "trek in June"
        assert again.memories[0]["vector"] == pytest.approx([0.6, 0.8])
    finally:
        MemoryStore(user, backend).wipe()
    assert MemoryStore(user, backend).profile == {}


def test_near_duplicate_memories_are_not_stored_twice(store):
    llm = FakeLLM(["ok", extraction_reply(memories=["Planning a trek to Hampta Pass in June"]),
                   "ok", extraction_reply(memories=["Planning a trek to Hampta Pass in June", "Bought new boots"])])
    bot = MemoryBot(store, llm)
    bot.chat("trek!")
    bot.end_session()
    bot.chat("trek again, and I bought boots")
    report = bot.end_session()
    assert report["duplicates"] == ["Planning a trek to Hampta Pass in June"]
    assert report["memories"] == ["Bought new boots"]
    assert len(store.memories) == 2
