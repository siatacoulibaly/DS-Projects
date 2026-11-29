"""SQLite-backed storage for browser-owned cooking chat sessions."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_owner_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class SessionStore:
    """Persists owners, chat threads, messages, and thread inventory in SQLite."""

    def __init__(self, database_path: str | os.PathLike[str] | None = None):
        configured_path = database_path or os.getenv("CHAT_DB_PATH", "data/chat_sessions.sqlite3")
        self.database_path = str(configured_path)
        if self.database_path != ":memory:":
            Path(self.database_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS owners (
                    owner_hash TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    owner_hash TEXT NOT NULL REFERENCES owners(owner_hash) ON DELETE CASCADE,
                    title TEXT NOT NULL DEFAULT 'New cooking chat',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS sessions_owner_updated
                    ON sessions(owner_hash, updated_at DESC);
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_session_id
                    ON messages(session_id, id);
                CREATE TABLE IF NOT EXISTS inventory_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    quantity TEXT NOT NULL DEFAULT '',
                    UNIQUE(session_id, name)
                );
                CREATE INDEX IF NOT EXISTS inventory_session_id
                    ON inventory_items(session_id, id);
                """
            )

    def ensure_owner(self, owner_hash: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO owners(owner_hash, created_at) VALUES (?, ?)",
                (owner_hash, _utc_now()),
            )

    def create_session(self, owner_hash: str) -> dict[str, str]:
        session_id = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO owners(owner_hash, created_at) VALUES (?, ?)",
                (owner_hash, now),
            )
            connection.execute(
                "INSERT INTO sessions(id, owner_hash, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, owner_hash, "New cooking chat", now, now),
            )
        return {"id": session_id, "title": "New cooking chat", "created_at": now, "updated_at": now}

    def list_sessions(self, owner_hash: str) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, title, created_at, updated_at FROM sessions "
                "WHERE owner_hash = ? ORDER BY updated_at DESC, id",
                (owner_hash,),
            ).fetchall()
        return [dict(row) for row in rows]

    def owns_session(self, owner_hash: str, session_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM sessions WHERE id = ? AND owner_hash = ?",
                (session_id, owner_hash),
            ).fetchone()
        return row is not None

    def get_messages(self, owner_hash: str, session_id: str) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT m.role, m.content, m.created_at FROM messages AS m "
                "JOIN sessions AS s ON s.id = m.session_id "
                "WHERE s.id = ? AND s.owner_hash = ? ORDER BY m.id",
                (session_id, owner_hash),
            ).fetchall()
        return [dict(row) for row in rows]

    def append_turn(self, owner_hash: str, session_id: str, question: str, answer: str) -> None:
        now = _utc_now()
        with self._connect() as connection:
            owns = connection.execute(
                "SELECT 1 FROM sessions WHERE id = ? AND owner_hash = ?",
                (session_id, owner_hash),
            ).fetchone()
            if owns is None:
                raise LookupError("Chat session not found")
            connection.execute(
                "INSERT INTO messages(session_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
                (session_id, question, now),
            )
            connection.execute(
                "INSERT INTO messages(session_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
                (session_id, answer, now),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ?, "
                "title = CASE WHEN title = 'New cooking chat' THEN ? ELSE title END WHERE id = ?",
                (now, question.strip()[:60] or "Cooking chat", session_id),
            )

    def get_inventory(self, owner_hash: str, session_id: str) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT i.name, i.quantity FROM inventory_items AS i "
                "JOIN sessions AS s ON s.id = i.session_id "
                "WHERE s.id = ? AND s.owner_hash = ? ORDER BY i.name COLLATE NOCASE",
                (session_id, owner_hash),
            ).fetchall()
        return [dict(row) for row in rows]

    def set_inventory(self, owner_hash: str, session_id: str, items: list[dict[str, str]]) -> None:
        with self._connect() as connection:
            owns = connection.execute(
                "SELECT 1 FROM sessions WHERE id = ? AND owner_hash = ?",
                (session_id, owner_hash),
            ).fetchone()
            if owns is None:
                raise LookupError("Chat session not found")
            connection.execute("DELETE FROM inventory_items WHERE session_id = ?", (session_id,))
            connection.executemany(
                "INSERT INTO inventory_items(session_id, name, quantity) VALUES (?, ?, ?)",
                [(session_id, item["name"], item.get("quantity", "")) for item in items],
            )


def serialize_inventory(items: list[dict[str, str]]) -> str:
    """Return a readable inventory block for the assistant prompt."""
    if not items:
        return "No saved inventory yet. Ask the user what ingredients they have when useful."
    lines = []
    for item in items:
        quantity = f" ({item['quantity']})" if item.get("quantity") else ""
        lines.append(f"- {item['name']}{quantity}")
    return "\n".join(lines)
