from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from noas_avatar import (
    AgentInput,
    AgentScope,
    AvatarAgent,
    ConversationScope,
    MemoryStore,
    Persona,
)
from noas_avatar.models import ChatMessage, MemoryScope
from noas_avatar.providers import (
    OpenAICompatibleProvider,
    ProviderError,
    RuleBasedProvider,
)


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
                [turn.content for turn in store.recent_turns(bob_session)],
                ["bob only"],
            )
            self.assertEqual(
                [turn.content for turn in store.recent_turns(alice_session)],
                ["alice only"],
            )

    def test_persona_knowledge_is_separate_and_agent_tenant_scoped(self) -> None:
        agent_scope = AgentScope("agent-a", "tenant-a")
        same_agent_other_tenant = AgentScope("agent-a", "tenant-b")
        other_agent = AgentScope("agent-b", "tenant-a")
        with MemoryStore(":memory:") as store:
            store.add_persona_memory(agent_scope, "origin", "Noa is a local avatar")
            self.assertEqual(
                [m.content for m in store.search_persona(agent_scope, "local")],
                ["Noa is a local avatar"],
            )
            self.assertEqual(
                store.search(MemoryScope("agent-a", "tenant-b", "bob"), "local"),
                [],
            )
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
            reply = agent.respond(AgentInput("How should you answer with concise replies?", scope=bob))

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
            agent = AvatarAgent(Persona(), store, FailingProvider(), AgentScope("agent-a", "tenant-a"))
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
