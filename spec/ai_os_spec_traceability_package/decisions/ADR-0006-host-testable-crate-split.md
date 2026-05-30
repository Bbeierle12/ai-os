# ADR-0006-HOST-TESTABLE-CRATE-SPLIT: Parser, tokenizer, math, model, and KV are host-testable crates

Status: Draft / Researched

## Context

This decision is promoted from the uploaded research reports and prior critique of the original fixed-address, framebuffer-first plan.

## Decision

The workspace shall separate host-testable crates from the hardware-touching kernel crate. Proposed crates: aios-gguf, aios-tokenizer, aios-tensor, aios-model, aios-kv, aios-kernel.

## Rationale

The research reports consistently favor a small, testable, serial-first spine with boot-discovered memory, safe GGUF validation, host-testable logic, and measured optimization.

## Consequences

- Simpler MVP.
- Stronger testability.
- Fewer simultaneous failure domains.
- Clearer gates before larger features.

## Linked requirements

REQ-RUST-001, REQ-TEST-001, REQ-TEST-002

## Linked risks

See `risk_register.csv`.
