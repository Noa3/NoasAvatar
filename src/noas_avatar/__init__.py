"""Core runtime for Noa's provider-agnostic avatar agent."""

from .capabilities import BackendCapabilities
from .memory import MemoryBackend, MemoryStore
from .models import (
    AgentInput,
    AgentReply,
    AgentScope,
    ChatMessage,
    ConversationScope,
    Memory,
    MemoryScope,
    Persona,
)
from .outbox import (
    MemoryIndexSink,
    OutboxOperation,
    OutboxOperationType,
    OutboxProcessor,
    OutboxStatus,
)
from .providers import LLMProvider, OpenAICompatibleProvider, ProviderError, RuleBasedProvider
from .runtime import AvatarAgent

__all__ = [
    "AgentInput",
    "AgentReply",
    "AgentScope",
    "AvatarAgent",
    "BackendCapabilities",
    "ChatMessage",
    "ConversationScope",
    "LLMProvider",
    "Memory",
    "MemoryBackend",
    "MemoryIndexSink",
    "MemoryScope",
    "MemoryStore",
    "OpenAICompatibleProvider",
    "OutboxOperation",
    "OutboxOperationType",
    "OutboxProcessor",
    "OutboxStatus",
    "Persona",
    "ProviderError",
    "RuleBasedProvider",
]
