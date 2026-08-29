from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .models import ChatMessage


class ProviderError(RuntimeError):
    """An LLM provider could not produce a valid response."""


class LLMProvider(Protocol):
    def complete(self, messages: Sequence[ChatMessage]) -> str:
        """Generate one assistant response for the supplied chat context."""


@dataclass(slots=True)
class RuleBasedProvider:
    """Deterministic provider for local development and smoke tests."""

    prefix: str = "Offline-Noa"

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        user_message = next(
            (message.content for message in reversed(messages) if message.role == "user"),
            "",
        )
        if not user_message:
            raise ProviderError("no user message was supplied")
        return f"{self.prefix}: Ich habe dich gehört: {user_message}"


class OpenAICompatibleProvider:
    """Minimal dependency-free client for OpenAI-compatible chat endpoints."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        temperature: float = 0.7,
    ) -> None:
        parsed = urlparse(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("endpoint must be an absolute http(s) URL")
        if not model.strip():
            raise ValueError("model must not be empty")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.endpoint = endpoint.rstrip("/")
        if not self.endpoint.endswith("/chat/completions"):
            self.endpoint += "/chat/completions"
        self.model = model.strip()
        self.api_key = api_key.strip() if api_key else None
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        if not messages:
            raise ProviderError("at least one message is required")
        payload = {
            "model": self.model,
            "messages": [
                {"role": message.role, "content": message.content} for message in messages
            ],
            "temperature": self.temperature,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                raw_body = response.read()
        except HTTPError as exc:
            # Do not include the response body: providers may echo sensitive prompt data.
            raise ProviderError(f"provider returned HTTP {exc.code}") from exc
        except URLError as exc:
            raise ProviderError("provider could not be reached") from exc
        except TimeoutError as exc:
            raise ProviderError("provider request timed out") from exc

        try:
            body = json.loads(raw_body.decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("provider returned an invalid chat-completion response") from exc
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("provider returned empty assistant content")
        return content.strip()
