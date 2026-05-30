# ADR-0004-PAGED-KV-CACHE: KV cache is paged/block-based from day one

Status: Draft / Researched

## Context

This decision is promoted from the uploaded research reports and prior critique of the original fixed-address, framebuffer-first plan.

## Decision

The KV cache shall use fixed-token blocks, initially 16 tokens per block, with a per-sequence block table. Logical token position, RoPE position, and physical KV location shall be separate concepts.

## Rationale

The research reports consistently favor a small, testable, serial-first spine with boot-discovered memory, safe GGUF validation, host-testable logic, and measured optimization.

## Consequences

- Simpler MVP.
- Stronger testability.
- Fewer simultaneous failure domains.
- Clearer gates before larger features.

## Linked requirements

REQ-KV-001, REQ-KV-002, REQ-KV-003

## Linked risks

See `risk_register.csv`.
