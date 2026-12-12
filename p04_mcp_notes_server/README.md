# 04 · MCP notes server

**Concept: tools as a separate service, connected through a standard protocol (MCP).** The agent loop is
the same as in project 01. What changes is where the tools live.

## Why this exists

In projects 01–03 the tools were Python functions imported into the agent. That doesn't scale: every app
would rewrite the same GitHub/database/filesystem tools. The **Model Context Protocol** fixes this. You
write a tool server once, and any MCP host (your agent, Claude Desktop, VS Code, Cursor …) can discover
and use it. This is how companies give agents access to internal systems today.

## How it works

```
 agent process                                 server process (python -m p04_mcp_notes_server.server)
 ─────────────                                 ──────────────────────────────────────────────────────
 start server ── stdin/stdout pipes ─────────► FastMCP("notes")
 initialize()  ◄──── handshake ──────────────► protocol version, capabilities
 list_tools()  ◄──── DISCOVERY ──────────────► add_note, search_notes, get_note, delete_note
 LLM picks a tool
 call_tool("add_note", {...}) ───────────────► NotesStore.add() ──► SQLite
               ◄──── result ─────────────────
 … same loop as p01 until the model answers
```

An MCP server can offer three kinds of things:

| Kind | Who uses it | Here |
|---|---|---|
| **Tools** | the *model* decides to call them | `add_note`, `search_notes`, `get_note`, `delete_note` |
| **Resources** | the *app* loads them by URI, read-only | `notes://recent` |
| **Prompts** | the *user* picks a ready-made template | `weekly_review` |

## Files (read in this order)

| File | What to look at |
|---|---|
| [`store.py`](store.py) | Plain SQLite storage. No MCP in it: keep business logic separate from the protocol. |
| [`server.py`](server.py) | The whole server in ~70 lines: type hints become schemas, docstrings become descriptions. Logs go to **stderr**. |
| [`agent.py`](agent.py) | Starts the server, **discovers** its tools, converts them to the OpenAI format, runs the loop. |
| [`__main__.py`](__main__.py) | `--inspect` talks to the server with no LLM at all. |
| [`tests/test_notes_mcp.py`](tests/test_notes_mcp.py) | The store, a real client↔server round trip, and the agent with a fake LLM. |

## Run it

```powershell
python -m p04_mcp_notes_server --inspect     # no LLM: what does the server offer?
python -m p04_mcp_notes_server               # demo: save 2 notes, then find the "ideas" one
python -m p04_mcp_notes_server "what notes do I have about Kafka?"
pytest p04_mcp_notes_server
```

A real run of the demo: 3 tool calls (`add_note`, `add_note`, `search_notes`), 2 LLM calls (the model
sent both `add_note` calls in one response), ~1.2k tokens, ~8 s. Notes are saved in
`storage/notes.sqlite3` (gitignored). Set `NOTES_DB` to use another file.

### Use the same server from Claude Desktop or VS Code

Because it speaks MCP, the server works in other hosts too, with no changes. Example config (Claude Desktop
`claude_desktop_config.json` uses `mcpServers`; VS Code `.vscode/mcp.json` uses `servers`):

```json
{
  "mcpServers": {
    "notes": {
      "command": "C:/path/to/.venv/Scripts/python.exe",
      "args": ["-m", "p04_mcp_notes_server.server"],
      "cwd": "C:/path/to/agentic-ai-pipelines"
    }
  }
}
```

## Bugs met while building it (worth knowing)

- **A tool field named `title` disappeared.** `common/schema.py` dropped every `"title"` key, which is right
  for Pydantic's cosmetic titles but wrong for a *property* called `title`. Gemini then refused the request:
  `schema at top-level requires unspecified property 'title'`. Fixed, and there's now a regression test.
  Lesson: schema keywords and field names live in the same JSON, so treat `properties` specially.
- **Results arrive in two shapes.** A tool returning a list comes back as *structured content*
  (`{"result": [...]}`); a tool returning a dict came back only as JSON *text*. `call_mcp_tool()` handles
  both, so the model always sees data.

- **CI broke when MCP 2.0 came out.** `requirements.txt` said `mcp>=1.10`, so GitHub installed the new 2.x,
  where `FastMCP` was renamed `MCPServer`. Locally 1.x was installed, so everything passed on this PC.
  Fixed by pinning `mcp>=1.10,<2`. Lesson: give dependencies an upper bound (or a lock file), and check CI
  after every push. Migrating to 2.x is a good exercise.

## Key ideas

- **Discovery over imports.** The agent has no idea which tools exist until it asks. Swap the server and the
  same agent manages a different system.
- **stdout is the wire.** In a stdio server, a stray `print()` corrupts the protocol. Log to stderr.
- **Least privilege still applies.** The server only receives a minimal environment
  (`get_default_environment()`), so your API key is never passed to it. `delete_note`'s description tells the
  model to delete only on an explicit request. Project 13 adds real approval checks.
- **The protocol is not the business logic.** `store.py` can be tested and reused without MCP.

## Exercises

1. Add an `update_note(note_id, body)` tool. Restart nothing on the agent side: it is discovered.
2. Read the `notes://recent` resource from `--inspect` and print it (`session.read_resource`).
3. Point the agent at a *different* public MCP server (for example the official filesystem server) and give it a task.
4. Make `search_notes` return at most 5 notes, plus a `"more": true` flag. Why does that help the model?

## Interview questions

- What problem does MCP solve? How is it different from plain function calling?
- What are tools, resources and prompts, and who controls each one?
- stdio vs HTTP transport: when would you use each?
- An MCP server you installed is malicious. What can it do to your agent, and how do you limit that?

## What I learned

*(Your own words.)*
