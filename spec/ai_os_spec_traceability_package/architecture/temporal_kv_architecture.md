# Temporal Data and KV Cache Architecture

## Decision

KV cache is not a ring buffer. It is a temporal memory subsystem.

## Concepts

| Concept | Meaning |
|---|---|
| Logical token position | Token index in the sequence timeline. |
| RoPE position | Position used for rotary embedding. Usually equal to logical position initially, but kept separate for future sink/window modes. |
| Physical KV location | Block id + slot where K/V data currently lives. |
| KV block | Fixed-token block, initially 16 tokens. |
| Generation id | Prevents stale block references after session reset. |
| Pinned tokens | BOS/system/sink tokens that must not be evicted. |

## Initial policy

- Use fixed 16-token KV blocks.
- Maintain per-sequence block table.
- Keep block metadata: sequence id, generation id, logical span, physical offset, dtype, state.
- MVP behavior at context-full: stop generation.
- Later behavior: sink + rolling window with explicit policy.

## Test obligations

- Fill exactly to context limit.
- Fill one token over context limit.
- Assert sink blocks remain pinned.
- Assert logical/RoPE/physical positions remain coherent.
- Assert stale generation references are rejected.
