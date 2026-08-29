from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, Mapping


MessageRole = Literal["system", "user", "assistant"]


def utc_now() -> str:
    """Return a stable, timezone-aware timestamp for persisted records."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class Persona:
    """The stable identity layer supplied to an LLM on every turn."""

    name: str = "Noa"
    description: str = "A curious, kind digital companion that learns carefully."
    traits: tuple[str, ...] = ("curious", "warm", "honest")
    values: tuple[str, ...] = ("respect user agency", "be transparent about uncertainty")

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("persona name must not be empty")
        if not self.description.strip():
            raise ValueError("persona description must not be empty")

    def system_prompt(self) -> str:
        traits = ", ".join(self.traits) or "none specified"
        values = "; ".join(self.values) or "none specified"
        return (
            f"You are {self.name}, an evolving software avatar.\n"
            f"Identity: {self.description}\n"
            f"Traits: {traits}\n"
            f"Values: {values}\n"
            "Respond naturally and concisely. Never claim to have sensed hardware, "
            "performed an action, or remembered something unless the runtime supplied "
            "that evidence. If context is missing, say so."
        )


@dataclass(frozen=True, slots=True)
class AgentScope:
    """Hard boundary shared by one agent deployment and one tenant."""

    agent_id: str
    tenant_id: str

    def __post_init__(self) -> None:
        if not self.agent_id.strip() or not self.tenant_id.strip():
            raise ValueError("agent_id and tenant_id must not be empty")


@dataclass(frozen=True, slots=True)
class MemoryScope(AgentScope):
    """Hard boundary for private long-term memory."""

    user_id: str

    def __post_init__(self) -> None:
        AgentScope.__post_init__(self)
        if not self.user_id.strip():
            raise ValueError("user_id must not be empty")


@dataclass(frozen=True, slots=True)
class ConversationScope(MemoryScope):
    """Hard boundary for a single user's conversation session."""

    session_id: str

    def __post_init__(self) -> None:
        MemoryScope.__post_init__(self)
        if not self.session_id.strip():
            raise ValueError("session_id must not be empty")


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: MessageRole
    content: str
    created_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant"):
            raise ValueError(f"unsupported message role: {self.role}")
        if not self.content.strip():
            raise ValueError("message content must not be empty")


@dataclass(frozen=True, slots=True)
class AgentInput:
    content: str
    scope: ConversationScope
    source: str = "text"

    def __post_init__(self) -> None:
        if not isinstance(self.scope, ConversationScope):
            raise TypeError("AgentInput requires an explicit ConversationScope")
        if not self.content.strip():
            raise ValueError("input content must not be empty")
        if len(self.content) > 16_000:
            raise ValueError("input content exceeds the 16,000 character limit")
        if not self.source.strip():
            raise ValueError("source must not be empty")

    @property
    def session_id(self) -> str:
        return self.scope.session_id

    @property
    def user_id(self) -> str:
        return self.scope.user_id


@dataclass(frozen=True, slots=True)
class Memory:
    id: int
    kind: str
    content: str
    importance: float
    created_at: str
    metadata: Mapping[str, str] = field(default_factory=dict)
    agent_id: str = ""
    tenant_id: str = ""
    user_id: str | None = None
    provenance: str = "unknown"
    confidence: float = 1.0
    expires_at: str | None = None


@dataclass(frozen=True, slots=True)
class AgentReply:
    content: str
    scope: ConversationScope
    source: str
    memories_used: tuple[int, ...] = ()

    @property
    def session_id(self) -> str:
        return self.scope.session_id

    @property
    def user_id(self) -> str:
        return self.scope.user_id
