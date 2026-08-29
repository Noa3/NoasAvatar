# Memory Backends and Provider Plugins

## Recommendation

Hindsight is a viable **optional memory backend**, not a replacement for the agent runtime. The current SQLite backend remains the local zero-dependency default; a backend protocol (`MemoryBackend`) now keeps Hindsight, another self-hosted service, or a future in-process vector store behind the same boundary.

The LLM provider and memory backend are independent plugin points:

```text
AvatarAgent -> LLMProvider      -> local OpenAI-compatible server / hosted API
           -> MemoryBackend     -> SQLite / Hindsight / another local backend
```

This prevents a memory choice from forcing a model vendor and keeps offline operation testable.

## Hindsight fit

The official Hindsight documentation describes isolated memory banks, separate memory operations (`retain`, `recall`, `reflect`), a self-hosted API, and local development with an embedded PostgreSQL/pg0 database. It also documents local model/provider options such as Ollama, LM Studio, llama.cpp, and OpenAI-compatible endpoints. Production deployments should use a managed or self-hosted PostgreSQL 14+ setup with a supported vector extension rather than treating the embedded development database as a production database.

Useful references:

- [Hindsight repository](https://github.com/vectorize-io/hindsight)
- [Installation](https://hindsight.vectorize.io/developer/installation)
- [Memory banks](https://hindsight.vectorize.io/developer/api/memory-banks)
- [Per-user multi-tenant guidance](https://hindsight.vectorize.io/blog/2026/08/04/per-user-multi-tenant-agent-memory)

For this project, the intended mapping is:

- private user memory: a hard-boundary bank derived from trusted `agent_id`, `tenant_id`, and `user_id`
- shared persona knowledge: a separate bank derived from trusted `agent_id` and `tenant_id`
- optional project/channel subdivisions: tags inside an already authorized bank

The bank identifier must be constructed by the authenticated application boundary, never accepted from a client request. Hindsight tags are useful organization filters, but they are not the tenant security wall; a forgotten tag or untagged-memory default must not be able to cross a privacy boundary. If several banks are allowed for one answer, the application should recall from each explicitly authorized bank and merge the results itself.

The Hindsight local API has no authentication by default according to its installation guidance. A local-only bind, firewall rule, or authenticated reverse proxy is therefore required before exposing it beyond the host.

## Implementation boundary

Do not add a Hindsight HTTP client until its exact API version, request/response contract, bank naming, authentication, timeout, and failure semantics are pinned in a provider-specific adapter test. The adapter must:

1. derive bank IDs from a trusted `MemoryScope`/`AgentScope`,
2. never allow arbitrary bank IDs from `AgentInput`,
3. preserve source/backend metadata in returned memories,
4. fail closed on timeout, authentication, or malformed responses,
5. pass store-as-A/read-as-B and same-session/different-user isolation tests,
6. keep local SQLite available as a deterministic fallback only when the product explicitly permits fallback and labels it.

A remote memory backend must not silently become a second unscoped data path.

## Capability contract

Every backend advertises a typed `BackendCapabilities` value before the runtime uses it:

| Field | SQLite default | Meaning |
|---|---|---|
| `execution_mode` | `sync` | whether calls are synchronous or require an async worker |
| `write_ack` | `durable` | `durable` means the backend has committed the write; `accepted` means only that it accepted work |
| `read_consistency` | `immediate` | whether a successful write is immediately readable or only eventually visible |
| `stores_raw_text` | `true` | whether the backend retains the original text verbatim |
| `supports_delete` / `supports_export` | `true` / `true` | whether governance operations are implemented, not merely documented |
| `retention_semantics` | `none` | `ttl` and `immutable` have explicit backend-specific meanings; SQLite expiry is a visibility filter until deletion is requested |
| `failure_mode` | `raise` | indexing failures are isolated in the outbox; the audit write still reports success |
| `cost_model` | `local_free` | local compute, per-request billing, or unknown cost must be explicit |

Hindsight should report `execution_mode=async`, `write_ack=accepted`, `read_consistency=eventual`, and `stores_raw_text=false` unless the pinned API/version proves different behavior. `retain` can extract facts rather than preserving the original text, so it must never replace the SQLite audit source.

## SQLite outbox contract

SQLite writes the raw memory/turn and its index operation in one transaction. The `memory_outbox` row contains:

- a unique `operation_id` used as the downstream idempotency key;
- exact agent/tenant/user/session scope fields;
- `retain` or `delete_scope` operation type;
- retry attempt, next-attempt, status, and dead-letter state;
- raw payload only until the scope is deleted or the operation is otherwise governed.

`OutboxProcessor` claims operations atomically, runs them with a bounded timeout, retries safe type-labelled failures, and never stores exception text that could contain prompt data. Scope deletion removes local records, scrubs all retain payloads (including `succeeded` operations), cancels unstarted retains, and queues a delete operation. A delete operation waits behind an older in-flight retain for the same scope so the remote index cannot be repopulated after deletion.

This is a queue/reconciliation foundation, not a production Hindsight adapter yet. The adapter still needs an exact API contract, authenticated local deployment boundary, operation-id idempotency, and an end-to-end test against a real local Hindsight instance.
