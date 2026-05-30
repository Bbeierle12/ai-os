# ADR-0001-MVP-ONE-TOKEN-SERIAL-QEMU: MVP is QEMU + serial + one deterministic token

Status: Draft / Researched

## Context

This decision is promoted from the uploaded research reports and prior critique of the original fixed-address, framebuffer-first plan.

## Decision

The MVP shall be QEMU-only and serial-only. It shall boot via Limine, load a tiny GGUF fixture first and Qwen3-0.6B later, run one deterministic greedy/argmax token, and print token id plus detokenized piece over serial.

## Rationale

The research reports consistently favor a small, testable, serial-first spine with boot-discovered memory, safe GGUF validation, host-testable logic, and measured optimization.

## Consequences

- Simpler MVP.
- Stronger testability.
- Fewer simultaneous failure domains.
- Clearer gates before larger features.

## Linked requirements

REQ-PROD-001, REQ-DEV-001, REQ-INF-001

## Linked risks

See `risk_register.csv`.
