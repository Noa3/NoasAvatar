from __future__ import annotations

import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread

from noas_avatar import AgentInput, AvatarAgent, MemoryStore, Persona
from noas_avatar.models import ChatMessage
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
            with MemoryStore(path) as store:
                memory = store.add_memory("preference", "The user prefers short answers", importance=0.8)
                store.record_turn("session-a", "user-a", ChatMessage("user", "hello"))
                store.record_turn("session-a", "user-a", ChatMessage("assistant", "hi"))
                self.assertEqual(store.search("short answers")[0].id, memory.id)
            with MemoryStore(path) as reopened:
                self.assertEqual(len(reopened.search("short")), 1)
                self.assertEqual([turn.role for turn in reopened.recent_turns("session-a")], ["user", "assistant"])


class AvatarAgentTests(unittest.TestCase):
    def test_prompt_contains_persona_memory_and_previous_turns(self) -> None:
        with MemoryStore(":memory:") as store:
            store.add_memory("preference", "The user prefers German replies", importance=0.9)
            provider = CapturingProvider("Guten Tag")
            agent = AvatarAgent(Persona(name="Test-Noa"), store, provider)
            agent.respond(AgentInput("Hallo", session_id="s"))
            reply = agent.respond(AgentInput("Wie soll ich German replies nutzen?", session_id="s"))

            self.assertEqual(reply.content, "Guten Tag")
            prompt = provider.calls[-1]
            self.assertEqual(prompt[0].role, "system")
            self.assertIn("Test-Noa", prompt[0].content)
            self.assertIn("prefers German replies", prompt[0].content)
            self.assertEqual([message.role for message in prompt[-3:]], ["user", "assistant", "user"])

    def test_explicit_memory_is_persisted_and_provider_failure_is_safe(self) -> None:
        with MemoryStore(":memory:") as store:
            agent = AvatarAgent(Persona(), store, FailingProvider())
            with self.assertRaises(ProviderError):
                agent.respond(AgentInput("Merke dir: Ich mag klare Tests", session_id="s"))
            self.assertEqual(store.search("klare Tests")[0].kind, "explicit")
            self.assertEqual([turn.role for turn in store.recent_turns("s")], ["user"])

    def test_offline_provider_is_deterministic(self) -> None:
        with MemoryStore(":memory:") as store:
            reply = AvatarAgent(Persona(), store, RuleBasedProvider()).respond(
                AgentInput("ping")
            )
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
