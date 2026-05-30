# Risk Register

## RISK-001: SSE/FPU not enabled before float

- **Severity:** Critical
- **Impact:** QEMU #UD/triple-fault before inference
- **Linked requirement:** REQ-CPU-001
- **Mitigation:** Add early SSE marker and #UD test

## RISK-002: Fixed-address memory assumption

- **Severity:** Critical
- **Impact:** Page faults, corruption, hardware failure
- **Linked requirement:** REQ-MEM-001
- **Mitigation:** Discovery-first BootContext and allocator

## RISK-003: GGUF parser overflow or OOB view

- **Severity:** Critical
- **Impact:** Kernel memory corruption
- **Linked requirement:** REQ-GGUF-002
- **Mitigation:** Checked arithmetic + fuzzing

## RISK-004: Tokenizer mismatch

- **Severity:** Critical
- **Impact:** All inference comparisons invalid
- **Linked requirement:** REQ-TOK-001
- **Mitigation:** Golden tokenizer corpus

## RISK-005: KV position conflation

- **Severity:** Critical
- **Impact:** Silent context corruption
- **Linked requirement:** REQ-KV-002
- **Mitigation:** Separate logical/RoPE/physical fields

## RISK-006: MVP scope explosion

- **Severity:** High
- **Impact:** Debugging failure domains pile up
- **Linked requirement:** REQ-PROD-002
- **Mitigation:** Serial-only one-token MVP

## RISK-007: Inference math ordering bug

- **Severity:** Critical
- **Impact:** Plausible but wrong logits
- **Linked requirement:** REQ-INF-001
- **Mitigation:** Layer-by-layer oracle tests

## RISK-008: Premature AVX2 optimization

- **Severity:** Medium
- **Impact:** ABI/state bugs and little decode benefit
- **Linked requirement:** REQ-SIMD-001
- **Mitigation:** Scalar first; benchmark gate

## RISK-009: Monolithic kernel crate

- **Severity:** High
- **Impact:** Poor testability
- **Linked requirement:** REQ-RUST-001
- **Mitigation:** Workspace split

## RISK-010: Untrusted model artifact or release image

- **Severity:** High
- **Impact:** Supply-chain compromise
- **Linked requirement:** REQ-SC-001
- **Mitigation:** By-hash manifests + signing

## RISK-011: CI too weak or too heavy

- **Severity:** High
- **Impact:** Breakages missed or PRs blocked
- **Linked requirement:** REQ-TEST-001
- **Mitigation:** Toy fixture PR, large model nightly

## RISK-012: Unsafe code drift

- **Severity:** High
- **Impact:** Undefined behavior accumulates
- **Linked requirement:** REQ-SEC-001
- **Mitigation:** Unsafe inventory + review gate

## RISK-013: No early diagnostics

- **Severity:** High
- **Impact:** Black-screen debugging trap
- **Linked requirement:** REQ-OPS-001
- **Mitigation:** Serial markers + trace ring
