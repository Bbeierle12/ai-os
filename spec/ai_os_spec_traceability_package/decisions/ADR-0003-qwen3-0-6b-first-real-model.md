# ADR-0003-QWEN3-0-6B-FIRST-REAL-MODEL: Qwen3-0.6B is the first real model target

Status: Draft / Researched

## Context

This decision is promoted from the uploaded research reports and prior critique of the original fixed-address, framebuffer-first plan.

## Decision

The first real target model shall be Qwen3-0.6B GGUF after a tiny synthetic 2-layer fixture is working.

## Rationale

The research reports consistently favor a small, testable, serial-first spine with boot-discovered memory, safe GGUF validation, host-testable logic, and measured optimization.

## Consequences

- Simpler MVP.
- Stronger testability.
- Fewer simultaneous failure domains.
- Clearer gates before larger features.

## Linked requirements

REQ-MODEL-001, REQ-INF-002, REQ-TEST-005

## Linked risks

See `risk_register.csv`.
