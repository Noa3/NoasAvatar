from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from threading import RLock
from typing import Any, Protocol

from .models import (
    AgentScope,
    ChatMessage,
    ConversationScope,
    Memory,
    MemoryScope,
    utc_now,
)


_TOKEN_RE = re.compile(r"[\w'-]+", re.UNICODE)


class MemoryBackend(Protocol):
    """Backend contract for SQLite, Hindsight, or another memory plugin."""

    def add_memory(
        self,
        scope: MemoryScope,
        kind: str,
        content: str,
        *,
        importance: float = 0.5,
        metadata: dict[str, str] | None = None,
    ) -> Memory: ...

    def search(self, scope: MemoryScope, query: str, *, limit: int = 5) -> list[Memory]: ...

    def add_persona_memory(
        self,
        scope: AgentScope,
        kind: str,
        content: str,
        *,
        importance: float = 0.5,
        metadata: dict[str, str] | None = None,
    ) -> Memory: ...

    def search_persona(
        self,
        scope: AgentScope,
        query: str,
        *,
        limit: int = 5,
    ) -> list[Memory]: ...

    def recent_turns(self, scope: ConversationScope, *, limit: int = 12) -> list[ChatMessage]: ...

    def record_turn(
        self,
        scope: ConversationScope,
        message: ChatMessage,
        *,
        source: str = "text",
    ) -> None: ...


class MemoryStore:
    """Durable SQLite backend with storage-enforced tenant and user boundaries."""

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
            # Old MVP tables have no authoritative scope. They are retained under a
            # quarantine name and can never be returned by the new scoped queries.
            self._quarantine_unscoped_table("memories", {"agent_id", "tenant_id", "user_id"})
            self._quarantine_unscoped_table(
                "conversation_turns",
                {"agent_id", "tenant_id", "user_id", "session_id"},
            )
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
                    importance REAL NOT NULL DEFAULT 0.5
                        CHECK (importance >= 0.0 AND importance <= 1.0),
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_memories_scope_created
                    ON memories(agent_id, tenant_id, user_id, created_at DESC, id DESC);

                CREATE TABLE IF NOT EXISTS persona_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
                    importance REAL NOT NULL DEFAULT 0.5
                        CHECK (importance >= 0.0 AND importance <= 1.0),
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_persona_memories_scope_created
                    ON persona_memories(agent_id, tenant_id, created_at DESC, id DESC);

                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    source TEXT NOT NULL,
                    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_turns_scope_created
                    ON conversation_turns(
                        agent_id, tenant_id, user_id, session_id, created_at DESC, id DESC
                    );
                """
            )

    def _quarantine_unscoped_table(self, table: str, required_columns: set[str]) -> None:
        row = self._connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        if row is None:
            return
        columns = {
            str(info[1])
            for info in self._connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if required_columns.issubset(columns):
            return
        destination = f"legacy_{table}_unscoped"
        suffix = 2
        while self._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (destination,),
        ).fetchone():
            destination = f"legacy_{table}_unscoped_{suffix}"
            suffix += 1
        self._connection.execute(f"ALTER TABLE {table} RENAME TO {destination}")

    @staticmethod
    def _require_memory_scope(scope: MemoryScope) -> None:
        if not isinstance(scope, MemoryScope):
            raise TypeError("an explicit MemoryScope is required")

    @staticmethod
    def _require_agent_scope(scope: AgentScope) -> None:
        if not isinstance(scope, AgentScope):
            raise TypeError("an explicit AgentScope is required")

    @staticmethod
    def _require_conversation_scope(scope: ConversationScope) -> None:
        if not isinstance(scope, ConversationScope):
            raise TypeError("an explicit ConversationScope is required")

    @staticmethod
    def _validate_memory_fields(kind: str, content: str, importance: float) -> tuple[str, str]:
        kind = kind.strip()
        content = content.strip()
        if not kind:
            raise ValueError("memory kind must not be empty")
        if not content:
            raise ValueError("memory content must not be empty")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("memory importance must be between 0 and 1")
        return kind, content

    def add_memory(
        self,
        scope: MemoryScope,
        kind: str,
        content: str,
        *,
        importance: float = 0.5,
        metadata: dict[str, str] | None = None,
    ) -> Memory:
        self._require_memory_scope(scope)
        kind, content = self._validate_memory_fields(kind, content, importance)
        created_at = utc_now()
        metadata = dict(metadata or {})
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO memories(
                    agent_id, tenant_id, user_id, kind, content,
                    importance, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scope.agent_id,
                    scope.tenant_id,
                    scope.user_id,
                    kind,
                    content,
                    importance,
                    json.dumps(metadata, ensure_ascii=False),
                    created_at,
                ),
            )
            memory_id = int(cursor.lastrowid)
        return Memory(
            id=memory_id,
            kind=kind,
            content=content,
            importance=importance,
            created_at=created_at,
            metadata=metadata,
            agent_id=scope.agent_id,
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
        )

    def add_persona_memory(
        self,
        scope: AgentScope,
        kind: str,
        content: str,
        *,
        importance: float = 0.5,
        metadata: dict[str, str] | None = None,
    ) -> Memory:
        """Store agent/tenant knowledge separately from private user memory."""

        self._require_agent_scope(scope)
        kind, content = self._validate_memory_fields(kind, content, importance)
        created_at = utc_now()
        metadata = dict(metadata or {})
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO persona_memories(
                    agent_id, tenant_id, kind, content,
                    importance, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scope.agent_id,
                    scope.tenant_id,
                    kind,
                    content,
                    importance,
                    json.dumps(metadata, ensure_ascii=False),
                    created_at,
                ),
            )
            memory_id = int(cursor.lastrowid)
        return Memory(
            id=memory_id,
            kind=kind,
            content=content,
            importance=importance,
            created_at=created_at,
            metadata=metadata,
            agent_id=scope.agent_id,
            tenant_id=scope.tenant_id,
        )

    def search(self, scope: MemoryScope, query: str, *, limit: int = 5) -> list[Memory]:
        """Search only private memories inside the exact caller scope."""

        self._require_memory_scope(scope)
        return self._search_table(
            "memories",
            (
                ("agent_id", scope.agent_id),
                ("tenant_id", scope.tenant_id),
                ("user_id", scope.user_id),
            ),
            query,
            limit,
        )

    def search_persona(self, scope: AgentScope, query: str, *, limit: int = 5) -> list[Memory]:
        """Search only agent/tenant persona knowledge, never private memories."""

        self._require_agent_scope(scope)
        return self._search_table(
            "persona_memories",
            (("agent_id", scope.agent_id), ("tenant_id", scope.tenant_id)),
            query,
            limit,
        )

    def _search_table(
        self,
        table: str,
        filters: tuple[tuple[str, str], ...],
        query: str,
        limit: int,
    ) -> list[Memory]:
        if limit < 1:
            return []
        terms = [term.lower() for term in _TOKEN_RE.findall(query) if len(term) >= 2]
        clauses = [f"{column} = ?" for column, _ in filters]
        params: list[Any] = [value for _, value in filters]
        if terms:
            term_clauses = []
            for term in terms:
                term_clauses.append("(lower(content) LIKE ? OR lower(kind) LIKE ?)")
                pattern = f"%{term}%"
                params.extend((pattern, pattern))
            clauses.append(f"({' OR '.join(term_clauses)})")
        params.append(limit)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT * FROM {table}
                WHERE {' AND '.join(clauses)}
                ORDER BY importance DESC, created_at DESC, id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [self._memory_from_row(row) for row in rows]

    def recent_turns(self, scope: ConversationScope, *, limit: int = 12) -> list[ChatMessage]:
        self._require_conversation_scope(scope)
        if limit < 1:
            return []
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT role, content, created_at
                FROM conversation_turns
                WHERE agent_id = ? AND tenant_id = ? AND user_id = ? AND session_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (scope.agent_id, scope.tenant_id, scope.user_id, scope.session_id, limit),
            ).fetchall()
        return [
            ChatMessage(role=row["role"], content=row["content"], created_at=row["created_at"])
            for row in reversed(rows)
        ]

    def record_turn(
        self,
        scope: ConversationScope,
        message: ChatMessage,
        *,
        source: str = "text",
    ) -> None:
        self._require_conversation_scope(scope)
        if message.role not in ("user", "assistant"):
            raise ValueError("only user and assistant turns can be persisted")
        if not source.strip():
            raise ValueError("source must not be empty")
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO conversation_turns(
                    agent_id, tenant_id, user_id, session_id,
                    role, source, content, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scope.agent_id,
                    scope.tenant_id,
                    scope.user_id,
                    scope.session_id,
                    message.role,
                    source,
                    message.content,
                    message.created_at,
                ),
            )

    @staticmethod
    def _memory_from_row(row: sqlite3.Row) -> Memory:
        try:
            metadata = json.loads(row["metadata_json"])
        except (TypeError, json.JSONDecodeError):
            metadata = {}
        if not isinstance(metadata, dict):
            metadata = {}
        keys = set(row.keys())
        return Memory(
            id=int(row["id"]),
            kind=str(row["kind"]),
            content=str(row["content"]),
            importance=float(row["importance"]),
            created_at=str(row["created_at"]),
            metadata={str(key): str(value) for key, value in metadata.items()},
            agent_id=str(row["agent_id"]),
            tenant_id=str(row["tenant_id"]),
            user_id=str(row["user_id"]) if "user_id" in keys else None,
        )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
