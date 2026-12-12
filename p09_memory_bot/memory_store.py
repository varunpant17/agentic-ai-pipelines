"""Long-term memory that survives restarts, with two interchangeable storage backends.

Three kinds of memory (the standard names, also used in cognitive science):
- WORKING memory  = this session's messages. Lives in the bot, gone when the session ends (project 08).
- SEMANTIC memory = the PROFILE: stable facts as key -> value ("city": "Pune", "diet": "vegetarian").
  Small, sent with every request, and a new value REPLACES the old one (people move house).
- EPISODIC memory = MEMORIES: things that happened or were said ("planning a trek to Hampta Pass in
  June"). There can be many, so they are NOT all sent: each is stored with an embedding and only the
  few most similar to the current message are recalled (RAG over the user's own past, as in project 05).

Storage is separated from logic: `MemoryStore` does the work in memory, and a backend only knows how to
LOAD and SAVE one user's data. Swapping JSON for PostgreSQL changes no other line of the project.
That's the "repository" pattern: business logic never talks to the database directly.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np

STORAGE = Path(__file__).resolve().parent / "storage"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Recalled:
    text: str
    score: float
    created_at: str


# --------------------------------------------------------------------------- backends
class Backend(Protocol):
    def load(self, user: str) -> dict: ...                  # {"profile": {...}, "memories": [...]}
    def save(self, user: str, data: dict) -> None: ...
    def delete(self, user: str) -> None: ...


class JsonBackend:
    """One JSON file per user. Zero setup: the default."""

    def __init__(self, folder: Path = STORAGE):
        self.folder = folder

    def _path(self, user: str) -> Path:
        return self.folder / f"{user}.json"

    def load(self, user: str) -> dict:
        path = self._path(user)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def save(self, user: str, data: dict) -> None:
        path = self._path(user)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")          # write, then rename: a crash never leaves half a file
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def delete(self, user: str) -> None:
        self._path(user).unlink(missing_ok=True)


class PostgresBackend:
    """Two tables in the shared learning database (DATABASE_URL, see GUIDE.md).

    Vectors are stored as a plain REAL[] array and compared in Python. With the pgvector extension you
    would declare `embedding vector(3072)` instead and let the database find the nearest rows:
        SELECT text FROM p09_memories WHERE user_id = %s ORDER BY embedding <=> %s LIMIT 3;
    plus an HNSW index, so millions of rows stay fast. Same idea as project 05, inside the database.
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS p09_profile (
        user_id    TEXT NOT NULL,
        key        TEXT NOT NULL,
        value      TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (user_id, key)
    );
    CREATE TABLE IF NOT EXISTS p09_memories (
        id         BIGSERIAL PRIMARY KEY,
        user_id    TEXT NOT NULL,
        text       TEXT NOT NULL,
        embedding  REAL[] NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS p09_memories_user ON p09_memories (user_id);
    """

    def __init__(self, url: str):
        import psycopg  # imported here: only needed when this backend is chosen

        self._psycopg = psycopg
        self.url = url
        with psycopg.connect(url) as conn:
            conn.execute(self.SCHEMA)

    def load(self, user: str) -> dict:
        with self._psycopg.connect(self.url) as conn:
            profile = {key: {"value": value, "updated_at": updated}
                       for key, value, updated in conn.execute(
                           "SELECT key, value, updated_at FROM p09_profile WHERE user_id = %s", (user,))}
            memories = [{"text": text, "vector": list(vector), "created_at": created}
                        for text, vector, created in conn.execute(
                            "SELECT text, embedding, created_at FROM p09_memories WHERE user_id = %s ORDER BY id",
                            (user,))]
        return {"profile": profile, "memories": memories}

    def save(self, user: str, data: dict) -> None:
        # One transaction: either everything is saved or nothing is (`with conn` commits or rolls back).
        # Replacing the user's rows is simple and fine for small data; a big system would write only changes.
        with self._psycopg.connect(self.url) as conn:
            conn.execute("DELETE FROM p09_profile WHERE user_id = %s", (user,))
            conn.execute("DELETE FROM p09_memories WHERE user_id = %s", (user,))
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO p09_profile VALUES (%s, %s, %s, %s)",
                                [(user, k, v["value"], v["updated_at"]) for k, v in data["profile"].items()])
                cur.executemany("INSERT INTO p09_memories (user_id, text, embedding, created_at) VALUES (%s, %s, %s, %s)",
                                [(user, m["text"], m["vector"], m["created_at"]) for m in data["memories"]])

    def delete(self, user: str) -> None:
        with self._psycopg.connect(self.url) as conn:
            conn.execute("DELETE FROM p09_profile WHERE user_id = %s", (user,))
            conn.execute("DELETE FROM p09_memories WHERE user_id = %s", (user,))


def choose_backend(name: str = "json") -> Backend:
    if name == "json":
        return JsonBackend()
    if name == "postgres":
        url = os.environ.get("DATABASE_URL")
        if not url:
            raise ValueError("--store postgres needs DATABASE_URL in .env (see GUIDE.md)")
        return PostgresBackend(url)
    raise ValueError(f"unknown store {name!r}: use json or postgres")


# --------------------------------------------------------------------------- the store
class MemoryStore:
    def __init__(self, user: str, backend: Backend | None = None):
        if not user.isidentifier():
            raise ValueError("user must be a simple name (letters, digits, underscore)")  # no path or SQL tricks
        self.user = user
        self.backend = backend or JsonBackend()
        data = self.backend.load(user)
        self.profile: dict[str, dict] = data.get("profile", {})    # key -> {"value", "updated_at"}
        self.memories: list[dict] = data.get("memories", [])       # {"text", "vector", "created_at"}

    def save(self) -> None:
        self.backend.save(self.user, {"profile": self.profile, "memories": self.memories})

    # ----------------------------------------------------------------- profile (semantic memory)
    def set_fact(self, key: str, value: str) -> None:
        self.profile[key] = {"value": value, "updated_at": now()}

    def forget(self, key: str) -> bool:
        return self.profile.pop(key, None) is not None

    def profile_text(self) -> str:
        return "\n".join(f"- {k}: {v['value']}" for k, v in sorted(self.profile.items())) or "(nothing yet)"

    # ----------------------------------------------------------------- memories (episodic memory)
    def add_memory(self, text: str, vector: np.ndarray) -> None:
        self.memories.append({"text": text, "vector": [round(float(x), 6) for x in vector], "created_at": now()})

    def recall(self, query_vector: np.ndarray, k: int = 3) -> list[Recalled]:
        if not self.memories:
            return []
        matrix = np.array([m["vector"] for m in self.memories], dtype=np.float32)
        scores = matrix @ query_vector                    # vectors are normalised: cosine similarity
        best = np.argsort(-scores)[:k]
        return [Recalled(self.memories[i]["text"], float(scores[i]), self.memories[i]["created_at"]) for i in best]

    def wipe(self) -> None:
        """The "delete my data" button (a legal requirement in many countries, e.g. GDPR)."""
        self.profile, self.memories = {}, []
        self.backend.delete(self.user)
