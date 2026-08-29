from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from threading import RLock
from typing import Any

from .models import ChatMessage, Memory, utc_now


_TOKEN_RE = re.compile(r"[\w'-]+", re.UNICODE)


class MemoryStore:
    """Small durable SQLite store for conversation turns and explicit memories."""

    def __init__(self, path: str | Path = "data/avatar.sqlite3") -> None:
        raw_path = str(path)
        self.path = raw_path if raw_path == ":memory:" else str(Path(raw_path).expanduser())
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 5000")
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._lock, self._connection:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
                    importance REAL NOT NULL DEFAULT 0.5
                        CHECK (importance >= 0.0 AND importance <= 1.0),
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_memories_created_at
                    ON memories(created_at DESC);

                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    source TEXT NOT NULL,
                    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_turns_session_created
                    ON conversation_turns(session_id, created_at DESC, id DESC);
                """
            )

    def add_memory(
        self,
        kind: str,
        content: str,
        *,
        importance: float = 0.5,
        metadata: dict[str, str] | None = None,
    ) -> Memory:
        kind = kind.strip()
        content = content.strip()
        if not kind:
            raise ValueError("memory kind must not be empty")
        if not content:
            raise ValueError("memory content must not be empty")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("memory importance must be between 0 and 1")
        created_at = utc_now()
        metadata = metadata or {}
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO memories(kind, content, importance, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (kind, content, importance, json.dumps(metadata, ensure_ascii=False), created_at),
            )
            memory_id = int(cursor.lastrowid)
        return Memory(memory_id, kind, content, importance, created_at, metadata)

    def search(self, query: str, *, limit: int = 5) -> list[Memory]:
        """Return relevant explicit memories using safe, explainable keyword matching."""

        if limit < 1:
            return []
        terms = [term.lower() for term in _TOKEN_RE.findall(query) if len(term) >= 2]
        with self._lock:
            if not terms:
                rows = self._connection.execute(
                    """
                    SELECT * FROM memories
                    ORDER BY importance DESC, created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                clauses = []
                params: list[Any] = []
                for term in terms:
                    clauses.append("(lower(content) LIKE ? OR lower(kind) LIKE ?)")
                    pattern = f"%{term}%"
                    params.extend((pattern, pattern))
                params.append(limit)
                rows = self._connection.execute(
                    f"""
                    SELECT * FROM memories
                    WHERE {' OR '.join(clauses)}
                    ORDER BY importance DESC, created_at DESC, id DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
        return [self._memory_from_row(row) for row in rows]

    def recent_turns(self, session_id: str = "default", *, limit: int = 12) -> list[ChatMessage]:
        if not session_id.strip():
            raise ValueError("session_id must not be empty")
        if limit < 1:
            return []
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT role, content, created_at
                FROM conversation_turns
                WHERE session_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [
            ChatMessage(role=row["role"], content=row["content"], created_at=row["created_at"])
            for row in reversed(rows)
        ]

    def record_turn(
        self,
        session_id: str,
        user_id: str,
        message: ChatMessage,
        *,
        source: str = "text",
    ) -> None:
        if message.role not in ("user", "assistant"):
            raise ValueError("only user and assistant turns can be persisted")
        if not session_id.strip() or not user_id.strip() or not source.strip():
            raise ValueError("session_id, user_id, and source must not be empty")
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO conversation_turns(
                    session_id, user_id, role, source, content, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, user_id, message.role, source, message.content, message.created_at),
            )

    @staticmethod
    def _memory_from_row(row: sqlite3.Row) -> Memory:
        try:
            metadata = json.loads(row["metadata_json"])
        except (TypeError, json.JSONDecodeError):
            metadata = {}
        if not isinstance(metadata, dict):
            metadata = {}
        return Memory(
            id=int(row["id"]),
            kind=str(row["kind"]),
            content=str(row["content"]),
            importance=float(row["importance"]),
            created_at=str(row["created_at"]),
            metadata={str(key): str(value) for key, value in metadata.items()},
        )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
