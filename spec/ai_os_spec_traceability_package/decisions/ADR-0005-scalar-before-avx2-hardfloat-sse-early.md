# ADR-0005-SCALAR-BEFORE-AVX2-HARDFLOAT-SSE-EARLY: Scalar/reference inference before AVX2, but SSE enabled early

Status: Draft / Researched

## Context

This decision is promoted from the uploaded research reports and prior critique of the original fixed-address, framebuffer-first plan.

## Decision

The kernel shall enable SSE/SSE2 early before any floating-point inference code. AVX2/FMA shall not be globally enabled for MVP. Any AVX2 kernels shall be later, runtime-dispatched, and differentially tested against scalar/reference kernels.

## Rationale

The research reports consistently favor a small, testable, serial-first spine with boot-discovered memory, safe GGUF validation, host-testable logic, and measured optimization.

## Consequences

- Simpler MVP.
- Stronger testability.
- Fewer simultaneous failure domains.
- Clearer gates before larger features.

## Linked requirements

REQ-CPU-001, REQ-INF-003, REQ-SIMD-001

## Linked risks

See `risk_register.csv`.
