from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ExecutionMode = Literal["sync", "async"]
WriteAck = Literal["durable", "accepted"]
ReadConsistency = Literal["immediate", "eventual"]
RetentionSemantics = Literal["none", "ttl", "immutable"]
FailureMode = Literal["raise", "retry", "best_effort", "dead_letter"]
CostModel = Literal["local_free", "local_compute", "per_request", "unknown"]


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """Truthful operational contract for a memory backend or index."""

    execution_mode: ExecutionMode
    write_ack: WriteAck
    read_consistency: ReadConsistency
    stores_raw_text: bool
    supports_delete: bool
    supports_export: bool
    retention_semantics: RetentionSemantics
    failure_mode: FailureMode
    cost_model: CostModel

    def __post_init__(self) -> None:
        if self.execution_mode not in {"sync", "async"}:
            raise ValueError("execution_mode must be sync or async")
        if self.write_ack not in {"durable", "accepted"}:
            raise ValueError("write_ack must be durable or accepted")
        if self.read_consistency not in {"immediate", "eventual"}:
            raise ValueError("read_consistency must be immediate or eventual")
        if self.retention_semantics not in {"none", "ttl", "immutable"}:
            raise ValueError("unsupported retention_semantics")
        if self.failure_mode not in {"raise", "retry", "best_effort", "dead_letter"}:
            raise ValueError("unsupported failure_mode")
        if self.cost_model not in {"local_free", "local_compute", "per_request", "unknown"}:
            raise ValueError("unsupported cost_model")
