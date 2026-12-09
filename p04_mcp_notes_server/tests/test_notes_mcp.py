"""Offline tests: the SQLite store, a real MCP round trip (server subprocess, no LLM),
and the agent driven by FakeLLM through the real server."""
import asyncio

import pytest
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from common.llm import FakeLLM, fake_tool_call
from p04_mcp_notes_server.agent import call_mcp_tool, run, server_parameters
from p04_mcp_notes_server.store import NotesStore


# ---------------------------------------------------------------- the store (no MCP at all)
@pytest.fixture
def store(tmp_path):
    return NotesStore(tmp_path / "notes.sqlite3")


def test_add_and_get(store):
    note = store.add("Kafka idea", "agent that consumes events", ["Ideas", " ideas ", "work"])
    assert note["tags"] == ["ideas", "work"]          # cleaned, de-duplicated, sorted
    assert store.get(note["id"])["title"] == "Kafka idea"


def test_search_by_words_and_tag(store):
    store.add("Kafka idea", "agent that consumes events", ["ideas"])
    store.add("Groceries", "milk rice", ["home"])
    assert [n["title"] for n in store.search("consumes agent")] == ["Kafka idea"]   # all words must match
    assert [n["title"] for n in store.search(tag="home")] == ["Groceries"]
    assert store.search("nothing-matches") == []


def test_sql_injection_is_just_text(store):
    store.add("x", "y")
    assert store.search("' OR 1=1 --") == []          # parameters are escaped by SQLite
    assert len(store.search()) == 1


def test_delete_missing_note_raises(store):
    with pytest.raises(KeyError):
        store.delete(999)


# ---------------------------------------------------------------- the protocol (real server process)
def test_server_round_trip_over_mcp(tmp_path):
    async def scenario():
        async with stdio_client(server_parameters(tmp_path / "db.sqlite3")) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                names = {t.name for t in (await session.list_tools()).tools}
                added = await call_mcp_tool(session, "add_note", '{"title": "MCP", "body": "protocol test"}')
                found = await call_mcp_tool(session, "search_notes", '{"query": "protocol"}')
                missing = await call_mcp_tool(session, "get_note", '{"note_id": 999}')
                return names, added, found, missing

    names, added, found, missing = asyncio.run(scenario())
    assert names == {"add_note", "search_notes", "get_note", "delete_note"}
    assert added["result"]["title"] == "MCP"
    assert [n["title"] for n in found["result"]] == ["MCP"]
    assert "error" in missing                       # a server-side exception becomes an error result


# ---------------------------------------------------------------- the agent (FakeLLM + real server)
def test_agent_discovers_tools_and_uses_them(tmp_path):
    llm = FakeLLM([
        fake_tool_call("add_note", title="Kafka idea", body="consume events", tags=["ideas"]),
        fake_tool_call("search_notes", tag="ideas"),
        "You have one idea note: Kafka idea.",
    ])
    result = asyncio.run(run("save and find", llm, db_path=tmp_path / "db.sqlite3"))
    assert result.stop_reason == "answered"
    assert "search_notes" in result.discovered_tools
    assert result.tool_calls == ["add_note", "search_notes"]
    sent_tools = {t["function"]["name"] for t in llm.requests[0]["tools"]}
    assert sent_tools == set(result.discovered_tools)  # the menu came from the server
    assert "Kafka idea" in llm.requests[2]["messages"][-1]["content"]   # search result reached the model
