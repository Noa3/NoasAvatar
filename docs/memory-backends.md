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
