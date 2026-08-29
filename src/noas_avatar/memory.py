from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Protocol

from .capabilities import BackendCapabilities
from .models import (
    AgentScope,
    ChatMessage,
    ConversationScope,
    Memory,
    MemoryScope,
    utc_now,
)
from .outbox import OutboxOperation, OutboxOperationType, OutboxStatus


_TOKEN_RE = re.compile(r"[\w'-]+", re.UNICODE)


class MemoryBackend(Protocol):
    """Backend contract for SQLite, Hindsight, or another memory plugin."""

    def capabilities(self) -> BackendCapabilities: ...

    def add_memory(
        self,
        scope: MemoryScope,
        kind: str,
        content: str,
        *,
        importance: float = 0.5,
        metadata: dict[str, str] | None = None,
        provenance: str = "unknown",
        confidence: float = 1.0,
        expires_at: str | None = None,
    ) -> Memory: ...

    def add_persona_memory(
        self,
        scope: AgentScope,
        kind: str,
        content: str,
        *,
        importance: float = 0.5,
        metadata: dict[str, str] | None = None,
        provenance: str = "persona_curated",
        confidence: float = 1.0,
        expires_at: str | None = None,
    ) -> Memory: ...

    def search(self, scope: MemoryScope, query: str, *, limit: int = 5) -> list[Memory]: ...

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

    def export_scope(self, scope: MemoryScope) -> dict[str, object]: ...

    def delete_scope(self, scope: MemoryScope) -> OutboxOperation: ...

    def export_persona_scope(self, scope: AgentScope) -> dict[str, object]: ...

    def delete_persona_scope(self, scope: AgentScope) -> OutboxOperation: ...


class MemoryStore:
    """Durable SQLite backend with governance fields and storage-enforced scopes."""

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
        if self.path != ":memory:":
            self.journal_mode = str(
                self._connection.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            ).lower()
            self._connection.execute("PRAGMA synchronous = NORMAL")
        else:
            self.journal_mode = "memory"
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._lock, self._connection:
            self._quarantine_unscoped_table("memories", {"agent_id", "tenant_id", "user_id"})
            self._quarantine_unscoped_table(
                "conversation_turns",
                {"agent_id", "tenant_id", "user_id", "session_id"},
            )
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );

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
                    provenance TEXT NOT NULL DEFAULT 'unknown',
                    confidence REAL NOT NULL DEFAULT 1.0
                        CHECK (confidence >= 0.0 AND confidence <= 1.0),
                    expires_at TEXT,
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
                    provenance TEXT NOT NULL DEFAULT 'persona_curated',
                    confidence REAL NOT NULL DEFAULT 1.0
                        CHECK (confidence >= 0.0 AND confidence <= 1.0),
                    expires_at TEXT,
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
                    provenance TEXT NOT NULL DEFAULT 'conversation',
                    confidence REAL NOT NULL DEFAULT 1.0
                        CHECK (confidence >= 0.0 AND confidence <= 1.0),
                    expires_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_turns_scope_created
                    ON conversation_turns(
                        agent_id, tenant_id, user_id, session_id, created_at DESC, id DESC
                    );

                CREATE TABLE IF NOT EXISTS memory_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    operation_id TEXT NOT NULL UNIQUE,
                    operation_type TEXT NOT NULL
                        CHECK (operation_type IN ('retain', 'delete_scope')),
                    scope_kind TEXT NOT NULL CHECK (scope_kind IN ('private', 'persona')),
                    agent_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT,
                    session_id TEXT,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN (
                            'pending', 'processing', 'succeeded', 'failed',
                            'dead_letter', 'cancelled'
                        )),
                    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
                    next_attempt_at TEXT NOT NULL,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_outbox_ready
                    ON memory_outbox(status, next_attempt_at, created_at, id);
                CREATE INDEX IF NOT EXISTS idx_outbox_scope
                    ON memory_outbox(
                        scope_kind, agent_id, tenant_id, user_id, session_id, status
                    );
                """
            )
            # The 9f75a2f schema predates governance columns. These additive checks
            # make reopening that database safe without assigning old rows to anyone.
            self._ensure_column("memories", "provenance", "TEXT NOT NULL DEFAULT 'unknown'")
            self._ensure_column("memories", "confidence", "REAL NOT NULL DEFAULT 1.0")
            self._ensure_column("memories", "expires_at", "TEXT")
            self._ensure_column(
                "persona_memories", "provenance", "TEXT NOT NULL DEFAULT 'persona_curated'"
            )
            self._ensure_column("persona_memories", "confidence", "REAL NOT NULL DEFAULT 1.0")
            self._ensure_column("persona_memories", "expires_at", "TEXT")
            self._ensure_column(
                "conversation_turns", "provenance", "TEXT NOT NULL DEFAULT 'conversation'"
            )
            self._ensure_column("conversation_turns", "confidence", "REAL NOT NULL DEFAULT 1.0")
            self._ensure_column("conversation_turns", "expires_at", "TEXT")
            for version in (1, 2, 3):
                self._connection.execute(
                    "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (version, utc_now()),
                )

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        columns = {
            str(info[1])
            for info in self._connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            self._connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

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
    def _validate_memory_fields(
        kind: str,
        content: str,
        importance: float,
        provenance: str,
        confidence: float,
    ) -> tuple[str, str, str]:
        kind = kind.strip()
        content = content.strip()
        provenance = provenance.strip()
        if not kind:
            raise ValueError("memory kind must not be empty")
        if not content:
            raise ValueError("memory content must not be empty")
        if not provenance:
            raise ValueError("memory provenance must not be empty")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("memory importance must be between 0 and 1")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("memory confidence must be between 0 and 1")
        return kind, content, provenance

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            execution_mode="sync",
            write_ack="durable",
            read_consistency="immediate",
            stores_raw_text=True,
            supports_delete=True,
            supports_export=True,
            retention_semantics="none",
            failure_mode="raise",
            cost_model="local_free",
        )

    def add_memory(
        self,
        scope: MemoryScope,
        kind: str,
        content: str,
        *,
        importance: float = 0.5,
        metadata: dict[str, str] | None = None,
        provenance: str = "unknown",
        confidence: float = 1.0,
        expires_at: str | None = None,
    ) -> Memory:
        self._require_memory_scope(scope)
        kind, content, provenance = self._validate_memory_fields(
            kind, content, importance, provenance, confidence
        )
        created_at = utc_now()
        metadata = dict(metadata or {})
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO memories(
                    agent_id, tenant_id, user_id, kind, content,
                    importance, metadata_json, provenance, confidence, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scope.agent_id,
                    scope.tenant_id,
                    scope.user_id,
                    kind,
                    content,
                    importance,
                    json.dumps(metadata, ensure_ascii=False),
                    provenance,
                    confidence,
                    expires_at,
                    created_at,
                ),
            )
            memory_id = int(cursor.lastrowid)
            self._enqueue_outbox_locked(
                operation_type=OutboxOperationType.RETAIN,
                scope_kind="private",
                agent_id=scope.agent_id,
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                session_id=None,
                payload={
                    "memory_id": memory_id,
                    "kind": kind,
                    "content": content,
                    "importance": importance,
                    "metadata": metadata,
                    "provenance": provenance,
                    "confidence": confidence,
                    "expires_at": expires_at,
                },
            )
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
            provenance=provenance,
            confidence=confidence,
            expires_at=expires_at,
        )

    def add_persona_memory(
        self,
        scope: AgentScope,
        kind: str,
        content: str,
        *,
        importance: float = 0.5,
        metadata: dict[str, str] | None = None,
        provenance: str = "persona_curated",
        confidence: float = 1.0,
        expires_at: str | None = None,
    ) -> Memory:
        self._require_agent_scope(scope)
        kind, content, provenance = self._validate_memory_fields(
            kind, content, importance, provenance, confidence
        )
        created_at = utc_now()
        metadata = dict(metadata or {})
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO persona_memories(
                    agent_id, tenant_id, kind, content,
                    importance, metadata_json, provenance, confidence, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scope.agent_id,
                    scope.tenant_id,
                    kind,
                    content,
                    importance,
                    json.dumps(metadata, ensure_ascii=False),
                    provenance,
                    confidence,
                    expires_at,
                    created_at,
                ),
            )
            memory_id = int(cursor.lastrowid)
            self._enqueue_outbox_locked(
                operation_type=OutboxOperationType.RETAIN,
                scope_kind="persona",
                agent_id=scope.agent_id,
                tenant_id=scope.tenant_id,
                user_id=None,
                session_id=None,
                payload={
                    "memory_id": memory_id,
                    "kind": kind,
                    "content": content,
                    "importance": importance,
                    "metadata": metadata,
                    "provenance": provenance,
                    "confidence": confidence,
                    "expires_at": expires_at,
                },
            )
        return Memory(
            id=memory_id,
            kind=kind,
            content=content,
            importance=importance,
            created_at=created_at,
            metadata=metadata,
            agent_id=scope.agent_id,
            tenant_id=scope.tenant_id,
            provenance=provenance,
            confidence=confidence,
            expires_at=expires_at,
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
        clauses.append("(expires_at IS NULL OR expires_at > ?)")
        params.append(utc_now())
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
                ORDER BY importance DESC, confidence DESC, created_at DESC, id DESC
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
                  AND (expires_at IS NULL OR expires_at > ?)
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (
                    scope.agent_id,
                    scope.tenant_id,
                    scope.user_id,
                    scope.session_id,
                    utc_now(),
                    limit,
                ),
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
            cursor = self._connection.execute(
                """
                INSERT INTO conversation_turns(
                    agent_id, tenant_id, user_id, session_id,
                    role, source, content, provenance, confidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scope.agent_id,
                    scope.tenant_id,
                    scope.user_id,
                    scope.session_id,
                    message.role,
                    source,
                    message.content,
                    "conversation",
                    1.0,
                    message.created_at,
                ),
            )
            turn_id = int(cursor.lastrowid)
            self._enqueue_outbox_locked(
                operation_type=OutboxOperationType.RETAIN,
                scope_kind="private",
                agent_id=scope.agent_id,
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                session_id=scope.session_id,
                payload={
                    "turn_id": turn_id,
                    "role": message.role,
                    "content": message.content,
                    "source": source,
                    "provenance": "conversation",
                    "confidence": 1.0,
                    "created_at": message.created_at,
                },
            )

    def export_scope(self, scope: MemoryScope) -> dict[str, object]:
        """Export only one user's private records; outbox payloads are excluded."""

        self._require_memory_scope(scope)
        with self._lock:
            memory_rows = self._connection.execute(
                """
                SELECT * FROM memories
                WHERE agent_id = ? AND tenant_id = ? AND user_id = ?
                ORDER BY created_at ASC, id ASC
                """,
                (scope.agent_id, scope.tenant_id, scope.user_id),
            ).fetchall()
            turn_rows = self._connection.execute(
                """
                SELECT session_id, role, source, content, provenance,
                       confidence, expires_at, created_at
                FROM conversation_turns
                WHERE agent_id = ? AND tenant_id = ? AND user_id = ?
                ORDER BY created_at ASC, id ASC
                """,
                (scope.agent_id, scope.tenant_id, scope.user_id),
            ).fetchall()
        return {
            "scope": {
                "agent_id": scope.agent_id,
                "tenant_id": scope.tenant_id,
                "user_id": scope.user_id,
            },
            "memories": [asdict(self._memory_from_row(row)) for row in memory_rows],
            "conversation_turns": [dict(row) for row in turn_rows],
            "exported_at": utc_now(),
        }

    def export_persona_scope(self, scope: AgentScope) -> dict[str, object]:
        """Export only shared agent/tenant persona records."""

        self._require_agent_scope(scope)
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM persona_memories
                WHERE agent_id = ? AND tenant_id = ?
                ORDER BY created_at ASC, id ASC
                """,
                (scope.agent_id, scope.tenant_id),
            ).fetchall()
        return {
            "scope": {"agent_id": scope.agent_id, "tenant_id": scope.tenant_id},
            "persona_memories": [asdict(self._memory_from_row(row)) for row in rows],
            "exported_at": utc_now(),
        }

    def delete_scope(self, scope: MemoryScope) -> OutboxOperation:
        """Delete one user's local records and queue remote index reconciliation."""

        self._require_memory_scope(scope)
        now = utc_now()
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                self._scrub_retain_payloads_locked(
                    scope_kind="private",
                    agent_id=scope.agent_id,
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                )
                self._connection.execute(
                    "DELETE FROM memories WHERE agent_id = ? AND tenant_id = ? AND user_id = ?",
                    (scope.agent_id, scope.tenant_id, scope.user_id),
                )
                self._connection.execute(
                    "DELETE FROM conversation_turns WHERE agent_id = ? AND tenant_id = ? AND user_id = ?",
                    (scope.agent_id, scope.tenant_id, scope.user_id),
                )
                operation = self._existing_delete_scope_locked(
                    scope_kind="private",
                    agent_id=scope.agent_id,
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                )
                if operation is None:
                    operation = self._enqueue_outbox_locked(
                        operation_type=OutboxOperationType.DELETE_SCOPE,
                        scope_kind="private",
                        agent_id=scope.agent_id,
                        tenant_id=scope.tenant_id,
                        user_id=scope.user_id,
                        session_id=None,
                        payload={"reason": "scope_delete"},
                    )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return operation

    def delete_persona_scope(self, scope: AgentScope) -> OutboxOperation:
        """Delete shared agent/tenant persona data and queue index reconciliation."""

        self._require_agent_scope(scope)
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                self._scrub_retain_payloads_locked(
                    scope_kind="persona",
                    agent_id=scope.agent_id,
                    tenant_id=scope.tenant_id,
                )
                self._connection.execute(
                    "DELETE FROM persona_memories WHERE agent_id = ? AND tenant_id = ?",
                    (scope.agent_id, scope.tenant_id),
                )
                operation = self._existing_delete_scope_locked(
                    scope_kind="persona",
                    agent_id=scope.agent_id,
                    tenant_id=scope.tenant_id,
                )
                if operation is None:
                    operation = self._enqueue_outbox_locked(
                        operation_type=OutboxOperationType.DELETE_SCOPE,
                        scope_kind="persona",
                        agent_id=scope.agent_id,
                        tenant_id=scope.tenant_id,
                        user_id=None,
                        session_id=None,
                        payload={"reason": "scope_delete"},
                    )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return operation

    def _scrub_retain_payloads_locked(
        self,
        *,
        scope_kind: str,
        agent_id: str,
        tenant_id: str,
        user_id: str | None = None,
    ) -> None:
        now = utc_now()
        predicates = [
            "operation_type = 'retain'",
            "scope_kind = ?",
            "agent_id = ?",
            "tenant_id = ?",
        ]
        params: list[object] = [scope_kind, agent_id, tenant_id]
        if user_id is None:
            predicates.append("user_id IS NULL")
        else:
            predicates.append("user_id = ?")
            params.append(user_id)
        self._connection.execute(
            f"""
            UPDATE memory_outbox
            SET status = CASE
                    WHEN status IN ('pending', 'failed') THEN 'cancelled'
                    ELSE status
                END,
                payload_json = '{{}}',
                last_error = CASE
                    WHEN status IN ('pending', 'failed') THEN 'cancelled_by_scope_delete'
                    ELSE last_error
                END,
                updated_at = ?,
                completed_at = CASE
                    WHEN status IN ('pending', 'failed') THEN ?
                    ELSE completed_at
                END
            WHERE {' AND '.join(predicates)}
            """,
            [now, now, *params],
        )

    def _existing_delete_scope_locked(
        self,
        *,
        scope_kind: str,
        agent_id: str,
        tenant_id: str,
        user_id: str | None = None,
    ) -> OutboxOperation | None:
        predicates = [
            "operation_type = 'delete_scope'",
            "scope_kind = ?",
            "agent_id = ?",
            "tenant_id = ?",
            "status IN ('pending', 'processing')",
        ]
        params: list[object] = [scope_kind, agent_id, tenant_id]
        if user_id is None:
            predicates.append("user_id IS NULL")
        else:
            predicates.append("user_id = ?")
            params.append(user_id)
        row = self._connection.execute(
            f"SELECT * FROM memory_outbox WHERE {' AND '.join(predicates)} "
            "ORDER BY id DESC LIMIT 1",
            params,
        ).fetchone()
        return self._outbox_from_row(row) if row is not None else None

    def _enqueue_outbox_locked(
        self,
        *,
        operation_type: OutboxOperationType,
        scope_kind: str,
        agent_id: str,
        tenant_id: str,
        user_id: str | None,
        session_id: str | None,
        payload: dict[str, object],
    ) -> OutboxOperation:
        if scope_kind == "private" and not user_id:
            raise ValueError("private outbox operations require user_id")
        if scope_kind == "persona" and user_id is not None:
            raise ValueError("persona outbox operations cannot have user_id")
        now = utc_now()
        operation_id = uuid.uuid4().hex
        cursor = self._connection.execute(
            """
            INSERT INTO memory_outbox(
                operation_id, operation_type, scope_kind,
                agent_id, tenant_id, user_id, session_id,
                payload_json, status, attempts, next_attempt_at,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?, ?)
            """,
            (
                operation_id,
                operation_type.value,
                scope_kind,
                agent_id,
                tenant_id,
                user_id,
                session_id,
                json.dumps(payload, ensure_ascii=False),
                now,
                now,
                now,
            ),
        )
        return OutboxOperation(
            id=int(cursor.lastrowid),
            operation_id=operation_id,
            operation_type=operation_type,
            scope_kind=scope_kind,
            agent_id=agent_id,
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=session_id,
            payload=payload,
            status=OutboxStatus.PENDING,
            attempts=0,
            next_attempt_at=now,
            created_at=now,
            updated_at=now,
        )

    def list_outbox(self, *, status: OutboxStatus | None = None) -> list[OutboxOperation]:
        with self._lock:
            if status is None:
                rows = self._connection.execute(
                    "SELECT * FROM memory_outbox ORDER BY id ASC"
                ).fetchall()
            else:
                rows = self._connection.execute(
                    "SELECT * FROM memory_outbox WHERE status = ? ORDER BY id ASC",
                    (status.value,),
                ).fetchall()
        return [self._outbox_from_row(row) for row in rows]

    def get_outbox(self, operation_id: str) -> OutboxOperation | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM memory_outbox WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
        return self._outbox_from_row(row) if row is not None else None

    def claim_outbox(self, *, limit: int = 10) -> list[OutboxOperation]:
        if limit < 1:
            return []
        now = utc_now()
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                rows = self._connection.execute(
                    """
                    SELECT operation.* FROM memory_outbox AS operation
                    WHERE (
                        operation.status = 'pending'
                        OR (operation.status = 'failed' AND operation.next_attempt_at <= ?)
                    )
                    AND NOT (
                        operation.operation_type = 'delete_scope'
                        AND EXISTS (
                            SELECT 1 FROM memory_outbox AS retain
                            WHERE retain.operation_type = 'retain'
                              AND retain.status = 'processing'
                              AND retain.scope_kind = operation.scope_kind
                              AND retain.agent_id = operation.agent_id
                              AND retain.tenant_id = operation.tenant_id
                              AND retain.user_id IS operation.user_id
                              AND retain.id < operation.id
                        )
                    )
                    ORDER BY operation.created_at ASC, operation.id ASC
                    LIMIT ?
                    """,
                    (now, limit),
                ).fetchall()
                for row in rows:
                    self._connection.execute(
                        """
                        UPDATE memory_outbox
                        SET status = 'processing', attempts = attempts + 1, updated_at = ?
                        WHERE operation_id = ? AND status IN ('pending', 'failed')
                        """,
                        (now, row["operation_id"]),
                    )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return [
            replace(
                self._outbox_from_row(row),
                status=OutboxStatus.PROCESSING,
                attempts=int(row["attempts"]) + 1,
                updated_at=now,
            )
            for row in rows
        ]

    def mark_outbox_succeeded(self, operation_id: str) -> None:
        now = utc_now()
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                UPDATE memory_outbox
                SET status = 'succeeded', updated_at = ?, completed_at = ?, last_error = NULL
                WHERE operation_id = ? AND status = 'processing'
                """,
                (now, now, operation_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("outbox operation is not processing or does not exist")

    def mark_outbox_failed(
        self,
        operation_id: str,
        *,
        error_type: str,
        retry_delay_seconds: float,
        max_attempts: int,
    ) -> None:
        error_type = error_type.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,119}", error_type):
            raise ValueError("error_type must be a safe type label")
        if retry_delay_seconds < 0 or max_attempts < 1:
            raise ValueError("invalid retry policy")
        now = utc_now()
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT attempts, status FROM memory_outbox WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
            if row is None or row["status"] != OutboxStatus.PROCESSING.value:
                raise ValueError("outbox operation is not processing or does not exist")
            attempts = int(row["attempts"])
            dead_letter = attempts >= max_attempts
            status = OutboxStatus.DEAD_LETTER if dead_letter else OutboxStatus.FAILED
            next_attempt = now if dead_letter else _utc_after(retry_delay_seconds)
            self._connection.execute(
                """
                UPDATE memory_outbox
                SET status = ?, next_attempt_at = ?, last_error = ?,
                    updated_at = ?, completed_at = ?
                WHERE operation_id = ? AND status = 'processing'
                """,
                (
                    status.value,
                    next_attempt,
                    error_type,
                    now,
                    now if dead_letter else None,
                    operation_id,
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
        return Memory(
            id=int(row["id"]),
            kind=str(row["kind"]),
            content=str(row["content"]),
            importance=float(row["importance"]),
            created_at=str(row["created_at"]),
            metadata={str(key): str(value) for key, value in metadata.items()},
            agent_id=str(row["agent_id"]),
            tenant_id=str(row["tenant_id"]),
            user_id=str(row["user_id"]) if "user_id" in row.keys() else None,
            provenance=str(row["provenance"]) if "provenance" in row.keys() else "unknown",
            confidence=float(row["confidence"]) if "confidence" in row.keys() else 1.0,
            expires_at=str(row["expires_at"]) if "expires_at" in row.keys() and row["expires_at"] else None,
        )

    @staticmethod
    def _outbox_from_row(row: sqlite3.Row) -> OutboxOperation:
        try:
            payload = json.loads(row["payload_json"])
        except (TypeError, json.JSONDecodeError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        return OutboxOperation(
            id=int(row["id"]),
            operation_id=str(row["operation_id"]),
            operation_type=OutboxOperationType(str(row["operation_type"])),
            scope_kind=str(row["scope_kind"]),
            agent_id=str(row["agent_id"]),
            tenant_id=str(row["tenant_id"]),
            user_id=str(row["user_id"]) if row["user_id"] is not None else None,
            session_id=str(row["session_id"]) if row["session_id"] is not None else None,
            payload=payload,
            status=OutboxStatus(str(row["status"])),
            attempts=int(row["attempts"]),
            next_attempt_at=str(row["next_attempt_at"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            last_error=str(row["last_error"]) if row["last_error"] is not None else None,
            completed_at=str(row["completed_at"]) if row["completed_at"] is not None else None,
        )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _utc_after(seconds: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(timespec="seconds")
