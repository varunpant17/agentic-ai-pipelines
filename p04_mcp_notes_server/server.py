"""The MCP server: exposes the notes store to ANY MCP client (our agent, Claude Desktop, VS Code …).

Run directly (it then waits for a client on stdin/stdout):
    python -m p04_mcp_notes_server.server

MCP has three kinds of things a server can offer:
- TOOLS     actions the MODEL decides to call        (add_note, search_notes …)
- RESOURCES read-only data the APP can load by URI   (notes://recent)
- PROMPTS   reusable prompt templates for the USER    (weekly_review)

IMPORTANT: in a stdio server, stdout IS the protocol channel. Never print() to it:
log to stderr instead, or the client receives garbage and disconnects.
"""
import json
import logging
import sys

from mcp.server.fastmcp import FastMCP

from p04_mcp_notes_server.store import NotesStore

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="[notes-server] %(message)s")
log = logging.getLogger(__name__)

mcp = FastMCP("notes")
store = NotesStore()


# --------------------------------------------------------------------------- tools
# FastMCP turns each function's type hints into the JSON schema and its docstring into
# the description the model reads. Same rules as project 01: describe WHEN to use it.
@mcp.tool()
def add_note(title: str, body: str, tags: list[str] | None = None) -> dict:
    """Save a new note. Use when the user wants to remember, save or write down something.
    tags: optional short labels like ["work", "ideas"]."""
    note = store.add(title, body, tags)
    log.info("added note %s", note["id"])
    return note


@mcp.tool()
def search_notes(query: str = "", tag: str = "") -> list[dict]:
    """Find notes whose title or body contains ALL words of `query`, optionally only notes with `tag`.
    Leave both empty to list the most recent notes."""
    return store.search(query, tag)


@mcp.tool()
def get_note(note_id: int) -> dict:
    """Get one note by its id."""
    return store.get(note_id)


@mcp.tool()
def delete_note(note_id: int) -> dict:
    """Permanently delete a note by id. Only use when the user explicitly asks to delete."""
    log.info("deleting note %s", note_id)
    return store.delete(note_id)


# --------------------------------------------------------------------------- resource
@mcp.resource("notes://recent")
def recent_notes() -> str:
    """The 10 most recent notes, as JSON."""
    return json.dumps(store.search(limit=10), indent=2)


# --------------------------------------------------------------------------- prompt
@mcp.prompt()
def weekly_review(tag: str = "") -> str:
    """A prompt template: review my notes and suggest what to do next."""
    scope = f"notes tagged '{tag}'" if tag else "my recent notes"
    return f"Use search_notes to read {scope}, then give me a 5-bullet weekly review and 3 next actions."


if __name__ == "__main__":
    mcp.run()  # stdio transport by default
