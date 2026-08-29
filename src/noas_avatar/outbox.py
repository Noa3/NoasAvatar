from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Mapping, Protocol

if TYPE_CHECKING:
    from .memory import MemoryStore


class OutboxOperationType(str, Enum):
    RETAIN = "retain"
    DELETE_SCOPE = "delete_scope"


class OutboxStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DEAD_LETTER = "dead_letter"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class OutboxOperation:
    """One durable, retryable operation for an optional memory index."""

    id: int
    operation_id: str
    operation_type: OutboxOperationType
    scope_kind: str
    agent_id: str
    tenant_id: str
    user_id: str | None
    session_id: str | None
    payload: Mapping[str, object]
    status: OutboxStatus
    attempts: int
    next_attempt_at: str
    created_at: str
    updated_at: str
    last_error: str | None = None
    completed_at: str | None = None


class MemoryIndexSink(Protocol):
    """Adapter contract for Hindsight or another derived memory index."""

    def retain(self, operation: OutboxOperation) -> None: ...

    def delete_scope(self, operation: OutboxOperation) -> None: ...


@dataclass(slots=True)
class OutboxProcessor:
    """Process queued index operations with bounded execution and retry state."""

    store: MemoryStore
    sink: MemoryIndexSink
    timeout_seconds: float = 30.0
    max_attempts: int = 5
    retry_delay_seconds: float = 5.0

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if self.retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds must not be negative")

    def drain_once(self, *, limit: int = 10) -> int:
        operations = self.store.claim_outbox(limit=limit)
        for operation in operations:
            try:
                self._run_with_timeout(operation)
            except Exception as exc:
                # Never persist exception text: providers may echo prompt content.
                self.store.mark_outbox_failed(
                    operation.operation_id,
                    error_type=type(exc).__name__,
                    retry_delay_seconds=self.retry_delay_seconds,
                    max_attempts=self.max_attempts,
                )
            else:
                self.store.mark_outbox_succeeded(operation.operation_id)
        return len(operations)

    def _run_with_timeout(self, operation: OutboxOperation) -> None:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memory-index")
        future = executor.submit(self._run, operation)
        try:
            future.result(timeout=self.timeout_seconds)
        except FutureTimeoutError:
            future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            raise TimeoutError("memory index operation timed out")
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)

    def _run(self, operation: OutboxOperation) -> None:
        if operation.operation_type is OutboxOperationType.RETAIN:
            self.sink.retain(operation)
        elif operation.operation_type is OutboxOperationType.DELETE_SCOPE:
            self.sink.delete_scope(operation)
        else:  # Defensive in case a future enum value reaches an old worker.
            raise ValueError(f"unsupported outbox operation: {operation.operation_type}")
