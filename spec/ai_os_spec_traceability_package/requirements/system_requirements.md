# System Requirements

This file is generated from the research reports and ADR queue. Each requirement also appears in `traceability_matrix.csv`.


## Product

### REQ-PROD-001

**Statement:** The MVP shall be QEMU-only, serial-only, and shall produce one deterministic greedy token end-to-end.

**Priority:** Critical

**Verification:** Test

**Linked decision:** ADR-0001

**Linked test:** TEST-QEMU-001

**Linked risk:** RISK-001

### REQ-PROD-002

**Statement:** v0.1 shall exclude framebuffer UI, keyboard/USB input, AVX2/FMA optimization, chat loop, SMP, filesystem, networking, and real-laptop support.

**Priority:** High

**Verification:** Inspection

**Linked decision:** ADR-0001

**Linked test:** TEST-DOC-001

**Linked risk:** RISK-006


## Boot

### REQ-BOOT-001

**Statement:** The kernel shall load model and prompt inputs as Limine modules for MVP.

**Priority:** Critical

**Verification:** QEMU test

**Linked decision:** ADR-0002

**Linked test:** TEST-QEMU-002

**Linked risk:** RISK-002

### REQ-BOOT-002

**Statement:** The kernel shall copy required boot facts into an owned BootContext before reclaiming bootloader memory.

**Priority:** Critical

**Verification:** QEMU test

**Linked decision:** ADR-0002

**Linked test:** TEST-QEMU-003

**Linked risk:** RISK-002


## Memory

### REQ-MEM-001

**Statement:** The frame allocator shall be initialized from discovered usable memory-map entries, not fixed physical addresses.

**Priority:** Critical

**Verification:** QEMU test + inspection

**Linked decision:** ADR-0002

**Linked test:** TEST-MEM-001

**Linked risk:** RISK-002

### REQ-MEM-002

**Statement:** The kernel shall enforce W^X: code RO+X, model RO+NX, heap/KV RW+NX, framebuffer/MMIO RW+NX with device-appropriate caching.

**Priority:** Critical

**Verification:** QEMU permission tests

**Linked decision:** ADR-0008

**Linked test:** TEST-MEM-002

**Linked risk:** RISK-003


## CPU/FPU

### REQ-CPU-001

**Statement:** The kernel shall enable SSE/SSE2 before any hard-float inference code executes.

**Priority:** Critical

**Verification:** QEMU #UD test

**Linked decision:** ADR-0005

**Linked test:** TEST-CPU-001

**Linked risk:** RISK-001


## SIMD

### REQ-SIMD-001

**Statement:** AVX2/FMA kernels shall be optional, runtime-dispatched, and differentially tested against scalar kernels.

**Priority:** High

**Verification:** Unit + benchmark

**Linked decision:** ADR-0005

**Linked test:** TEST-SIMD-001

**Linked risk:** RISK-008


## Rust

### REQ-RUST-001

**Statement:** Parser, tokenizer, scalar math, model forward pass, and KV bookkeeping shall be host-testable outside the kernel crate.

**Priority:** High

**Verification:** CI host tests

**Linked decision:** ADR-0006

**Linked test:** TEST-HOST-001

**Linked risk:** RISK-009


## GGUF

### REQ-GGUF-001

**Statement:** The GGUF parser shall support GGUF v3 little-endian for MVP and reject unsupported versions.

**Priority:** Critical

**Verification:** Unit + fuzz

**Linked decision:** ADR-0008

**Linked test:** TEST-GGUF-001

**Linked risk:** RISK-003

### REQ-GGUF-002

**Statement:** The GGUF parser shall use checked arithmetic for all counts, dimensions, offsets, and byte-size calculations.

**Priority:** Critical

**Verification:** Property + fuzz

**Linked decision:** ADR-0008

**Linked test:** TEST-GGUF-002

**Linked risk:** RISK-003

### REQ-GGUF-003

**Statement:** Tensor views shall be exposed only after validating offset, size, alignment, non-overlap, and file bounds.

**Priority:** Critical

**Verification:** Property + fuzz

**Linked decision:** ADR-0008

**Linked test:** TEST-GGUF-003

**Linked risk:** RISK-003


## Tokenizer

### REQ-TOK-001

**Statement:** Tokenizer output for the fixed corpus shall match the reference tokenizer exactly.

**Priority:** Critical

**Verification:** Golden tests

**Linked decision:** ADR-0003

**Linked test:** TEST-TOK-001

**Linked risk:** RISK-004


## Inference

### REQ-INF-001

**Statement:** The MVP shall implement the full scalar Qwen3-style forward path required for one-token greedy inference.

**Priority:** Critical

**Verification:** Golden tests

**Linked decision:** ADR-0001

**Linked test:** TEST-INF-001

**Linked risk:** RISK-007

### REQ-INF-002

**Statement:** The one-token output shall match the oracle argmax, and logits shall match within the accepted tolerance target.

**Priority:** Critical

**Verification:** Golden tests

**Linked decision:** ADR-0003

**Linked test:** TEST-INF-002

**Linked risk:** RISK-007


## Temporal/KV

### REQ-KV-001

**Statement:** The KV cache shall be block-based with per-sequence block tables, not a naive raw ring buffer.

**Priority:** Critical

**Verification:** Unit + QEMU tests

**Linked decision:** ADR-0004

**Linked test:** TEST-KV-001

**Linked risk:** RISK-005

### REQ-KV-002

**Statement:** Logical token position, RoPE position, and physical KV location shall be separate fields.

**Priority:** Critical

**Verification:** Property tests

**Linked decision:** ADR-0004

**Linked test:** TEST-KV-002

**Linked risk:** RISK-005


## Devices

### REQ-DEV-001

**Statement:** Serial output shall be the first supported diagnostic and user-output path.

**Priority:** Critical

**Verification:** QEMU test

**Linked decision:** ADR-0001

**Linked test:** TEST-QEMU-001

**Linked risk:** RISK-006


## Testing

### REQ-TEST-001

**Statement:** PR CI shall run formatting/linting, host tests, kernel build, QEMU boot smoke, and security/dependency checks.

**Priority:** Critical

**Verification:** CI workflow

**Linked decision:** ADR-0006

**Linked test:** TEST-CI-001

**Linked risk:** RISK-011

### REQ-TEST-002

**Statement:** The GGUF parser shall have fuzz targets for malformed headers, metadata, counts, offsets, and truncation.

**Priority:** Critical

**Verification:** Fuzz CI

**Linked decision:** ADR-0008

**Linked test:** TEST-FUZZ-001

**Linked risk:** RISK-003


## Security

### REQ-SEC-001

**Statement:** Every unsafe block shall include a safety contract stating preconditions, invariants, and caller obligations.

**Priority:** Critical

**Verification:** Code review

**Linked decision:** ADR-0006

**Linked test:** TEST-SEC-001

**Linked risk:** RISK-012

### REQ-SEC-002

**Statement:** Model-load validation failures shall fail closed with precise diagnostics and no partial initialization.

**Priority:** Critical

**Verification:** Unit + QEMU tests

**Linked decision:** ADR-0008

**Linked test:** TEST-SEC-002

**Linked risk:** RISK-003


## Supply chain

### REQ-SC-001

**Statement:** Real models shall be fetched by hash from manifests; multi-GB model files shall not be committed.

**Priority:** High

**Verification:** CI + inspection

**Linked decision:** ADR-0007

**Linked test:** TEST-SC-001

**Linked risk:** RISK-010


## Release

### REQ-REL-001

**Statement:** Release artifacts shall include checksums, SBOM, provenance, and signature verification instructions.

**Priority:** High

**Verification:** Release gate

**Linked decision:** ADR-0007

**Linked test:** TEST-REL-001

**Linked risk:** RISK-010


## Operations

### REQ-OPS-001

**Statement:** The kernel shall emit structured boot markers and preserve a ring buffer of last trace events for panic reports.

**Priority:** High

**Verification:** QEMU test

**Linked decision:** ADR-0001

**Linked test:** TEST-OPS-001

**Linked risk:** RISK-013
