# ADR-0008-GGUF-CHECKED-ARITHMETIC-FAIL-CLOSED: GGUF parser uses checked arithmetic and fails closed

Status: Draft / Researched

## Context

This decision is promoted from the uploaded research reports and prior critique of the original fixed-address, framebuffer-first plan.

## Decision

All GGUF size, offset, count, and dimension calculations shall use checked arithmetic. Any invalidity shall produce a precise diagnostic and abort model loading without partial initialization.

## Rationale

The research reports consistently favor a small, testable, serial-first spine with boot-discovered memory, safe GGUF validation, host-testable logic, and measured optimization.

## Consequences

- Simpler MVP.
- Stronger testability.
- Fewer simultaneous failure domains.
- Clearer gates before larger features.

## Linked requirements

REQ-GGUF-002, REQ-SEC-002, REQ-TEST-006

## Linked risks

See `risk_register.csv`.
