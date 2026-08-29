# Current Runtime Boundary

## Goal

Provide one deterministic, testable turn-processing core that can later be embedded in a desktop avatar, a voice loop, or platform adapters.

```text
Input adapter -> AgentInput -> AvatarAgent -> LLMProvider
                                  |             |
                                  v             v
                              MemoryStore   AgentReply
                                  |
                               SQLite
```

## Components

### `AgentInput`

Every adapter supplies text plus a `session_id`, logical `user_id`, and a `source` label. The source label is metadata; it is not permission to access hardware or external services.

### `AvatarAgent`

For each input, the runtime:

1. Recognizes only explicit memory requests (`remember`, `Merke dir`, name, and preference forms).
2. Retrieves relevant explicit memories using explainable keyword matching.
3. Retrieves bounded recent turns for the same session.
4. `AvatarAgent` builds a system prompt containing the persona, authorized agent/tenant knowledge, and private user memory.
5. Calls exactly one `LLMProvider`.
6. Persists the user turn before the provider call and the assistant turn only after a valid response.

`MemoryStore` requires an explicit `MemoryScope` for private memory and a `ConversationScope` for turns. Both include the agent and tenant; private memory additionally includes the user, and turns additionally include the session. Agent/tenant persona knowledge is stored in a separate table and queried separately. A request cannot switch an `AvatarAgent` to another deployment scope.

Provider failures therefore retain the user request for diagnosis but never create a fabricated assistant turn.

### `MemoryStore`

SQLite is the first persistence backend because it is local, transactional, dependency-free, and easy to export or replace behind the class boundary. The schema separates short-term conversation turns from explicit long-term memories. Keyword retrieval is intentionally modest; embeddings and summarization should be introduced only with a retention/deletion design.

### `LLMProvider`

The protocol prevents the core from depending on one model vendor. `RuleBasedProvider` makes local development and CI deterministic. `OpenAICompatibleProvider` is a minimal HTTP adapter for local servers and compatible hosted APIs. It validates the endpoint, enforces a timeout, rejects malformed/empty responses, and does not expose response bodies in provider errors.

## Deliberate non-goals of this slice

- No autonomous task loop. A scheduler needs cancellation, budgets, rate limits, and approval policy.
- No microphone, speech synthesis, webcam, mouse, or keyboard access. Those are permissioned observation/action adapters, not implicit agent powers.
- No 2D/3D renderer. The core should emit typed state/expression events once the frontend contract is agreed.
- No platform automation or credential handling.
- No self-modifying code. Personality evolution must be represented as auditable data and policy-controlled updates.

## Integration rules for future work

- Keep adapters outside `AvatarAgent`; adapters translate events and render replies.
- Never represent an observation as fact unless the adapter supplies timestamped evidence.
- Keep provider calls cancellable and bounded before adding streaming or autonomy.
- Give users inspect, export, and delete controls for durable memory.
- Use separate identities for local sessions and external platform accounts.
