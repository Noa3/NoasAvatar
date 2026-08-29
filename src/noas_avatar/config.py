from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .models import Persona
from .providers import LLMProvider, OpenAICompatibleProvider, RuleBasedProvider


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Runtime configuration sourced from explicit arguments or environment variables."""

    memory_path: Path = Path("data/avatar.sqlite3")
    provider: str = "offline"
    endpoint: str = "http://localhost:1234/v1"
    model: str = "local-model"
    api_key: str | None = None
    persona: Persona = Persona()

    @classmethod
    def from_env(cls) -> "AgentConfig":
        provider = os.getenv("NOAS_AVATAR_PROVIDER", "offline").strip().lower()
        return cls(
            memory_path=Path(os.getenv("NOAS_AVATAR_MEMORY", "data/avatar.sqlite3")).expanduser(),
            provider=provider,
            endpoint=os.getenv("NOAS_AVATAR_ENDPOINT", "http://localhost:1234/v1"),
            model=os.getenv("NOAS_AVATAR_MODEL", "local-model"),
            api_key=os.getenv("NOAS_AVATAR_API_KEY"),
            persona=Persona(name=os.getenv("NOAS_AVATAR_NAME", "Noa")),
        )

    def create_provider(self) -> LLMProvider:
        if self.provider in {"offline", "rule-based", "rule_based"}:
            return RuleBasedProvider()
        if self.provider in {"openai", "openai-compatible", "openai_compatible"}:
            return OpenAICompatibleProvider(
                self.endpoint,
                self.model,
                api_key=self.api_key,
            )
        raise ValueError(f"unsupported provider: {self.provider}")
