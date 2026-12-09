"""The notes database: plain Python + SQLite (built into Python, no server needed).

This file knows nothing about MCP or LLMs. Keeping storage separate from the
protocol layer means you can test it alone and swap either side later.
"""
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent / "storage" / "notes.sqlite3"


class NotesStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or os.environ.get("NOTES_DB") or DEFAULT_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS notes (
                              id INTEGER PRIMARY KEY AUTOINCREMENT,
                              title TEXT NOT NULL,
                              body TEXT NOT NULL,
                              tags TEXT NOT NULL DEFAULT '',
                              created_at TEXT NOT NULL)""")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row  # rows behave like dicts
        return db

    def add(self, title: str, body: str, tags: list[str] | None = None) -> dict:
        clean_tags = ",".join(sorted({t.strip().lower() for t in tags or [] if t.strip()}))
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as db:
            # "?" placeholders: the database inserts values safely (no SQL injection from model-written text)
            cursor = db.execute("INSERT INTO notes (title, body, tags, created_at) VALUES (?, ?, ?, ?)",
                                (title.strip(), body.strip(), clean_tags, now))
        return self.get(cursor.lastrowid)

    def get(self, note_id: int) -> dict:
        with self._connect() as db:
            row = db.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        if row is None:
            raise KeyError(f"no note with id {note_id}")
        return _to_dict(row)

    def search(self, query: str = "", tag: str = "", limit: int = 20) -> list[dict]:
        sql, params = "SELECT * FROM notes WHERE 1=1", []
        for word in query.split():  # every word must appear in the title or body
            sql += " AND (title LIKE ? OR body LIKE ?)"
            params += [f"%{word}%", f"%{word}%"]
        if tag:
            sql += " AND (',' || tags || ',') LIKE ?"
            params.append(f"%,{tag.strip().lower()},%")
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as db:
            return [_to_dict(r) for r in db.execute(sql, params).fetchall()]

    def delete(self, note_id: int) -> dict:
        note = self.get(note_id)  # raises KeyError if missing
        with self._connect() as db:
            db.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        return {"deleted": note_id, "title": note["title"]}


def _to_dict(row: sqlite3.Row) -> dict:
    note = dict(row)
    note["tags"] = [t for t in note["tags"].split(",") if t]
    return note
