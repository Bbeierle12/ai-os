# ADR-0007-MODELS-FETCHED-BY-HASH: Real model files are fetched by hash, not committed

Status: Draft / Researched

## Context

This decision is promoted from the uploaded research reports and prior critique of the original fixed-address, framebuffer-first plan.

## Decision

Only a tiny toy GGUF fixture shall be committed. Real models shall be referenced through model manifests containing URL, SHA-256, length, license/provenance fields, and expected metadata.

## Rationale

The research reports consistently favor a small, testable, serial-first spine with boot-discovered memory, safe GGUF validation, host-testable logic, and measured optimization.

## Consequences

- Simpler MVP.
- Stronger testability.
- Fewer simultaneous failure domains.
- Clearer gates before larger features.

## Linked requirements

REQ-SC-001, REQ-CI-004, REQ-REL-002

## Linked risks

See `risk_register.csv`.
