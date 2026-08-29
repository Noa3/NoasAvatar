from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from noas_avatar import (
    AgentInput,
    AgentScope,
    AvatarAgent,
    BackendCapabilities,
    ChatMessage,
    ConversationScope,
    MemoryScope,
    MemoryStore,
    OutboxProcessor,
    OutboxStatus,
    Persona,
    RuleBasedProvider,
)
from noas_avatar.providers import OpenAICompatibleProvider, ProviderError


class CapturingProvider:
    def __init__(self, response: str = "ok") -> None:
        self.response = response
        self.calls: list[list[ChatMessage]] = []

    def complete(self, messages: list[ChatMessage]) -> str:
        self.calls.append(messages)
        return self.response


class FailingProvider:
    def complete(self, messages: list[ChatMessage]) -> str:
        raise ProviderError("test provider failure")


class RecordingSink:
    def __init__(self, *, fail_once: bool = False) -> None:
        self.fail_once = fail_once
        self.retained: list[str] = []
        self.deleted: list[str] = []

    def retain(self, operation) -> None:
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("simulated sink failure")
        self.retained.append(str(operation.payload["content"]))

    def delete_scope(self, operation) -> None:
        self.deleted.append(
            f"{operation.agent_id}:{operation.tenant_id}:{operation.user_id or 'persona'}"
        )


class CompletionHandler(BaseHTTPRequestHandler):
    received_path = ""
    received_payload: dict[str, object] = {}

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        type(self).received_path = self.path
        length = int(self.headers["Content-Length"])
        type(self).received_payload = json.loads(self.rfile.read(length))
        body = json.dumps(
            {"choices": [{"message": {"content": "local response"}}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_: object) -> None:
        return


class MemoryStoreTests(unittest.TestCase):
    def test_memory_and_turns_survive_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.sqlite3"
            alice = MemoryScope("agent-a", "tenant-a", "alice")
            session = ConversationScope("agent-a", "tenant-a", "alice", "session-a")
            with MemoryStore(path) as store:
                memory = store.add_memory(
                    alice,
                    "preference",
                    "The user prefers short answers",
                    importance=0.8,
                    provenance="user_explicit",
                    confidence=0.9,
                )
                store.record_turn(session, ChatMessage("user", "hello"))
                store.record_turn(session, ChatMessage("assistant", "hi"))
                self.assertEqual(store.search(alice, "short answers")[0].id, memory.id)
            with MemoryStore(path) as reopened:
                self.assertEqual(len(reopened.search(alice, "short")), 1)
                self.assertEqual(
                    [turn.role for turn in reopened.recent_turns(session)],
                    ["user", "assistant"],
                )

    def test_private_memory_and_turns_are_isolated_by_full_scope(self) -> None:
        alice = MemoryScope("agent-a", "tenant-a", "alice")
        bob = MemoryScope("agent-a", "tenant-a", "bob")
        alice_session = ConversationScope("agent-a", "tenant-a", "alice", "same-id")
        bob_session = ConversationScope("agent-a", "tenant-a", "bob", "same-id")
        other_tenant = MemoryScope("agent-a", "tenant-b", "bob")

        with MemoryStore(":memory:") as store:
            store.add_memory(alice, "private", "Alice private secret", importance=1.0)
            store.record_turn(alice_session, ChatMessage("user", "alice only"))
            store.record_turn(bob_session, ChatMessage("user", "bob only"))

            self.assertEqual(store.search(bob, "Alice private secret"), [])
            self.assertEqual(store.search(other_tenant, "Alice private secret"), [])
            self.assertEqual(
                [turn.content for turn in store.recent_turns(bob_session)], ["bob only"]
            )
            self.assertEqual(
                [turn.content for turn in store.recent_turns(alice_session)], ["alice only"]
            )

    def test_persona_knowledge_is_separate_and_agent_tenant_scoped(self) -> None:
        agent_scope = AgentScope("agent-a", "tenant-a")
        other_tenant = AgentScope("agent-a", "tenant-b")
        other_agent = AgentScope("agent-b", "tenant-a")
        with MemoryStore(":memory:") as store:
            store.add_persona_memory(agent_scope, "origin", "Noa is a local avatar")
            self.assertEqual(
                [m.content for m in store.search_persona(agent_scope, "local")],
                ["Noa is a local avatar"],
            )
            self.assertEqual(store.search_persona(other_tenant, "local"), [])
            self.assertEqual(store.search_persona(other_agent, "local"), [])

    def test_unscoped_legacy_tables_are_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.sqlite3"
            connection = sqlite3.connect(path)
            connection.executescript(
                """
                CREATE TABLE memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    importance REAL NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                INSERT INTO memories(kind, content, importance, metadata_json, created_at)
                VALUES ('private', 'legacy secret', 1.0, '{}', '2026-01-01T00:00:00+00:00');
                CREATE TABLE conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            connection.commit()
            connection.close()

            with MemoryStore(path) as store:
                bob = MemoryScope("agent-a", "tenant-a", "bob")
                self.assertEqual(store.search(bob, "legacy secret"), [])
                tables = {
                    row[0]
                    for row in store._connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                self.assertIn("legacy_memories_unscoped", tables)
                self.assertIn("legacy_conversation_turns_unscoped", tables)

    def test_scoped_legacy_schema_gets_governance_columns_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scoped-legacy.sqlite3"
            connection = sqlite3.connect(path)
            connection.executescript(
                """
                CREATE TABLE memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    importance REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                INSERT INTO memories(
                    agent_id, tenant_id, user_id, kind, content,
                    importance, metadata_json, created_at
                ) VALUES ('agent-a', 'tenant-a', 'alice', 'legacy', 'kept fact', 0.5, '{}',
                          '2026-01-01T00:00:00+00:00');
                CREATE TABLE persona_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    importance REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            connection.commit()
            connection.close()

            scope = MemoryScope("agent-a", "tenant-a", "alice")
            with MemoryStore(path) as store:
                memories = store.search(scope, "kept fact")
                self.assertEqual([memory.content for memory in memories], ["kept fact"])
                self.assertEqual(memories[0].provenance, "unknown")
                versions = {
                    row[0]
                    for row in store._connection.execute("SELECT version FROM schema_migrations")
                }
                self.assertEqual(versions, {1, 2, 3})

    def test_capabilities_are_typed_and_truthful_for_sqlite(self) -> None:
        with MemoryStore(":memory:") as store:
            capabilities = store.capabilities()
            self.assertIsInstance(capabilities, BackendCapabilities)
            self.assertEqual(capabilities.execution_mode, "sync")
            self.assertEqual(capabilities.write_ack, "durable")
            self.assertEqual(capabilities.read_consistency, "immediate")
            self.assertTrue(capabilities.stores_raw_text)
            self.assertTrue(capabilities.supports_delete)
            self.assertTrue(capabilities.supports_export)
            self.assertEqual(capabilities.retention_semantics, "none")
            self.assertEqual(capabilities.failure_mode, "raise")
            self.assertEqual(capabilities.cost_model, "local_free")

    def test_expired_memory_is_not_recalled_but_is_exportable(self) -> None:
        scope = MemoryScope("agent-a", "tenant-a", "alice")
        expired = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(timespec="seconds")
        with MemoryStore(":memory:") as store:
            store.add_memory(
                scope,
                "old",
                "expired private fact",
                provenance="imported",
                confidence=0.4,
                expires_at=expired,
            )
            self.assertEqual(store.search(scope, "expired private fact"), [])
            exported = store.export_scope(scope)
            self.assertEqual(exported["memories"][0]["provenance"], "imported")
            self.assertEqual(exported["memories"][0]["confidence"], 0.4)

    def test_export_is_exactly_scoped(self) -> None:
        alice = MemoryScope("agent-a", "tenant-a", "alice")
        bob = MemoryScope("agent-a", "tenant-a", "bob")
        with MemoryStore(":memory:") as store:
            store.add_memory(alice, "private", "alice export secret")
            store.add_memory(bob, "private", "bob export secret")
            store.record_turn(
                ConversationScope("agent-a", "tenant-a", "alice", "s"),
                ChatMessage("user", "alice turn"),
            )
            exported = store.export_scope(alice)
            self.assertEqual([m["content"] for m in exported["memories"]], ["alice export secret"])
            self.assertEqual(
                [turn["content"] for turn in exported["conversation_turns"]], ["alice turn"]
            )
            self.assertNotIn("bob export secret", json.dumps(exported))

    def test_persona_export_and_delete_are_scope_bound(self) -> None:
        persona = AgentScope("agent-a", "tenant-a")
        other = AgentScope("agent-a", "tenant-b")
        with MemoryStore(":memory:") as store:
            store.add_persona_memory(persona, "style", "shared persona fact")
            exported = store.export_persona_scope(persona)
            self.assertEqual(
                [memory["content"] for memory in exported["persona_memories"]],
                ["shared persona fact"],
            )
            self.assertEqual(store.export_persona_scope(other)["persona_memories"], [])
            operation = store.delete_persona_scope(persona)
            self.assertEqual(store.search_persona(persona, "shared persona fact"), [])
            self.assertEqual(operation.scope_kind, "persona")

    def test_delete_scope_cancels_unstarted_retain_and_queues_delete(self) -> None:
        alice = MemoryScope("agent-a", "tenant-a", "alice")
        session = ConversationScope("agent-a", "tenant-a", "alice", "s")
        with MemoryStore(":memory:") as store:
            store.add_memory(alice, "private", "delete me")
            store.record_turn(session, ChatMessage("user", "delete this turn"))
            delete_operation = store.delete_scope(alice)

            self.assertEqual(store.search(alice, "delete me"), [])
            self.assertEqual(store.recent_turns(session), [])
            self.assertEqual(delete_operation.operation_type.value, "delete_scope")
            self.assertEqual(delete_operation.status, OutboxStatus.PENDING)
            operations = store.list_outbox()
            self.assertEqual(
                [op.status for op in operations if op.operation_type.value == "retain"],
                [OutboxStatus.CANCELLED, OutboxStatus.CANCELLED],
            )
            self.assertEqual(store.export_scope(alice)["memories"], [])

    def test_delete_waits_for_earlier_processing_retain(self) -> None:
        scope = MemoryScope("agent-a", "tenant-a", "alice")
        with MemoryStore(":memory:") as store:
            store.add_memory(scope, "private", "in-flight")
            retain = store.claim_outbox(limit=1)[0]
            delete_operation = store.delete_scope(scope)
            self.assertEqual(store.claim_outbox(limit=10), [])
            store.mark_outbox_succeeded(retain.operation_id)
            self.assertEqual(store.claim_outbox(limit=10)[0].operation_id, delete_operation.operation_id)

    def test_delete_scrubs_payload_after_successful_indexing(self) -> None:
        scope = MemoryScope("agent-a", "tenant-a", "alice")
        with MemoryStore(":memory:") as store:
            store.add_memory(scope, "private", "sensitive indexed payload")
            retain = store.claim_outbox(limit=1)[0]
            store.mark_outbox_succeeded(retain.operation_id)
            store.delete_scope(scope)
            retained = [
                operation
                for operation in store.list_outbox()
                if operation.operation_type.value == "retain"
            ]
            self.assertEqual(retained[0].status, OutboxStatus.SUCCEEDED)
            self.assertEqual(retained[0].payload, {})

    def test_file_store_uses_wal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with MemoryStore(Path(directory) / "wal.sqlite3") as store:
                self.assertEqual(store.journal_mode, "wal")
                self.assertEqual(
                    str(store._connection.execute("PRAGMA journal_mode").fetchone()[0]).lower(),
                    "wal",
                )

    def test_outbox_claim_retry_and_dead_letter(self) -> None:
        scope = MemoryScope("agent-a", "tenant-a", "alice")
        with MemoryStore(":memory:") as store:
            memory = store.add_memory(scope, "private", "retry me")
            operation = store.claim_outbox(limit=1)[0]
            self.assertEqual(operation.operation_id, store.list_outbox()[0].operation_id)
            self.assertEqual(operation.attempts, 1)
            store.mark_outbox_failed(
                operation.operation_id,
                error_type="TimeoutError",
                retry_delay_seconds=0,
                max_attempts=2,
            )
            self.assertEqual(store.get_outbox(operation.operation_id).status, OutboxStatus.FAILED)
            retry = store.claim_outbox(limit=1)[0]
            self.assertEqual(retry.attempts, 2)
            store.mark_outbox_failed(
                retry.operation_id,
                error_type="TimeoutError",
                retry_delay_seconds=0,
                max_attempts=2,
            )
            final = store.get_outbox(operation.operation_id)
            self.assertIsNotNone(final)
            self.assertEqual(final.status, OutboxStatus.DEAD_LETTER)

    def test_delete_before_indexing_only_processes_delete_operation(self) -> None:
        scope = MemoryScope("agent-a", "tenant-a", "alice")
        with MemoryStore(":memory:") as store:
            store.add_memory(scope, "private", "must not reach index")
            store.delete_scope(scope)
            sink = RecordingSink()
            processed = OutboxProcessor(store, sink, retry_delay_seconds=0).drain_once()
            self.assertEqual(processed, 1)
            self.assertEqual(sink.retained, [])
            self.assertEqual(sink.deleted, ["agent-a:tenant-a:alice"])

    def test_outbox_processor_retries_without_persisting_exception_text(self) -> None:
        scope = MemoryScope("agent-a", "tenant-a", "alice")
        with MemoryStore(":memory:") as store:
            store.add_memory(scope, "private", "retry payload")
            sink = RecordingSink(fail_once=True)
            processor = OutboxProcessor(store, sink, retry_delay_seconds=0)
            self.assertEqual(processor.drain_once(), 1)
            failed = store.list_outbox(status=OutboxStatus.FAILED)
            self.assertEqual(len(failed), 1)
            self.assertEqual(failed[0].last_error, "RuntimeError")
            self.assertNotIn("retry payload", failed[0].last_error or "")
            self.assertEqual(processor.drain_once(), 1)
            self.assertEqual(store.list_outbox(status=OutboxStatus.SUCCEEDED)[0].status, OutboxStatus.SUCCEEDED)
            self.assertEqual(sink.retained, ["retry payload"])


class AvatarAgentTests(unittest.TestCase):
    def test_prompt_contains_only_authorized_memory_and_previous_turns(self) -> None:
        deployment = AgentScope("agent-a", "tenant-a")
        alice = ConversationScope("agent-a", "tenant-a", "alice", "alice-session")
        bob = ConversationScope("agent-a", "tenant-a", "bob", "bob-session")
        with MemoryStore(":memory:") as store:
            store.add_memory(
                MemoryScope("agent-a", "tenant-a", "alice"),
                "private",
                "Alice private secret",
                importance=1.0,
            )
            store.add_persona_memory(deployment, "style", "The avatar prefers concise replies")
            provider = CapturingProvider("Guten Tag")
            agent = AvatarAgent(Persona(name="Test-Noa"), store, provider, deployment)
            agent.respond(AgentInput("Hallo", scope=alice))
            reply = agent.respond(
                AgentInput("How should you answer with concise replies?", scope=bob)
            )

            self.assertEqual(reply.content, "Guten Tag")
            prompt = provider.calls[-1]
            self.assertIn("The avatar prefers concise replies", prompt[0].content)
            self.assertNotIn("Alice private secret", prompt[0].content)
            self.assertEqual([message.role for message in prompt[-1:]], ["user"])

    def test_cross_deployment_scope_is_rejected(self) -> None:
        with MemoryStore(":memory:") as store:
            agent = AvatarAgent(
                Persona(),
                store,
                CapturingProvider(),
                AgentScope("agent-a", "tenant-a"),
            )
            request = AgentInput(
                "hello",
                scope=ConversationScope("agent-b", "tenant-a", "alice", "session"),
            )
            with self.assertRaises(PermissionError):
                agent.respond(request)

    def test_explicit_memory_is_private_and_provider_failure_is_safe(self) -> None:
        scope = ConversationScope("agent-a", "tenant-a", "alice", "s")
        with MemoryStore(":memory:") as store:
            agent = AvatarAgent(
                Persona(), store, FailingProvider(), AgentScope("agent-a", "tenant-a")
            )
            with self.assertRaises(ProviderError):
                agent.respond(AgentInput("Merke dir: Ich mag klare Tests", scope=scope))
            self.assertEqual(store.search(scope, "klare Tests")[0].kind, "explicit")
            self.assertEqual([turn.role for turn in store.recent_turns(scope)], ["user"])

    def test_offline_provider_is_deterministic(self) -> None:
        scope = ConversationScope("agent-a", "tenant-a", "alice", "s")
        with MemoryStore(":memory:") as store:
            reply = AvatarAgent(
                Persona(), store, RuleBasedProvider(), AgentScope("agent-a", "tenant-a")
            ).respond(AgentInput("ping", scope=scope))
            self.assertIn("ping", reply.content)


class ProviderTests(unittest.TestCase):
    def test_openai_compatible_provider_posts_and_parses_completion(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), CompletionHandler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            provider = OpenAICompatibleProvider(
                f"http://127.0.0.1:{server.server_port}/v1",
                "test-model",
            )
            result = provider.complete([ChatMessage("user", "hello")])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertEqual(result, "local response")
        self.assertEqual(CompletionHandler.received_path, "/v1/chat/completions")
        self.assertEqual(CompletionHandler.received_payload["model"], "test-model")
        self.assertEqual(
            CompletionHandler.received_payload["messages"],
            [{"role": "user", "content": "hello"}],
        )


if __name__ == "__main__":
    unittest.main()
