# ADR-0002-LIMINE-MODULE-MODEL-LOADING: Load model and prompt as Limine boot modules

Status: Draft / Researched

## Context

This decision is promoted from the uploaded research reports and prior critique of the original fixed-address, framebuffer-first plan.

## Decision

The model GGUF and prompt fixture shall be loaded as Limine modules in the MVP. The kernel shall copy module metadata into BootContext and validate module ranges before use.

## Rationale

The research reports consistently favor a small, testable, serial-first spine with boot-discovered memory, safe GGUF validation, host-testable logic, and measured optimization.

## Consequences

- Simpler MVP.
- Stronger testability.
- Fewer simultaneous failure domains.
- Clearer gates before larger features.

## Linked requirements

REQ-BOOT-001, REQ-BOOT-002, REQ-GGUF-001

## Linked risks

See `risk_register.csv`.
