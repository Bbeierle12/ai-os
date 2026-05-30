# Question Inventory

This file converts the research reports and prior conversation into atomic questions. The goal is reproducibility: a third party should be able to understand why each answer exists.

## Q-ID format

`Q-<DOMAIN>-<NNN>`

## Inventory

| Q-ID | Domain | Atomic question | Type | Risk | Status |
|---|---|---|---|---|---|
| Q-PROD-001 | Product | What is the smallest architecturally complete MVP? | Comparative | Critical | Answered |
| Q-PROD-002 | Product | What should be explicitly cut from v0.1? | Scope | High | Answered |
| Q-BOOT-001 | Boot | Which Limine requests are required for MVP? | Technical | Critical | Answered |
| Q-BOOT-002 | Boot | Which boot facts must be copied into `BootContext` before reclaiming memory? | Technical | Critical | Answered |
| Q-MEM-001 | Memory | What allocator should the MVP use? | Comparative | High | Answered |
| Q-MEM-002 | Memory | What mappings and permissions are required for W^X? | Security | Critical | Answered |
| Q-RUST-001 | Rust | Where is unsafe Rust unavoidable? | Technical | Critical | Answered |
| Q-RUST-002 | Rust | How should host-testable crates be separated from the kernel crate? | Architecture | High | Answered |
| Q-FPU-001 | CPU/FPU | Must SSE be enabled before scalar Rust floating-point code? | Technical | Critical | Answered |
| Q-FPU-002 | CPU/FPU | Should AVX2 be globally enabled or runtime-dispatched? | Technical | High | Answered |
| Q-GGUF-001 | GGUF | Which GGUF version and subset should MVP support? | Technical | Critical | Answered |
| Q-GGUF-002 | GGUF | What validation prevents GGUF size/offset overflow? | Security | Critical | Answered |
| Q-TOK-001 | Tokenizer | What tokenizer behavior must match the reference exactly? | Correctness | Critical | Answered |
| Q-INF-001 | Inference | What is the exact Qwen3-0.6B forward-pass order? | Correctness | Critical | Answered |
| Q-INF-002 | Inference | What is the logits tolerance against reference? | Verification | High | Answered |
| Q-KV-001 | Temporal/KV | Should KV cache be contiguous or paged/block-based? | Architecture | Critical | Answered |
| Q-KV-002 | Temporal/KV | What are the distinct position concepts? | Correctness | Critical | Answered |
| Q-DEV-001 | Devices | Should serial, framebuffer, or keyboard be first? | Scope | Critical | Answered |
| Q-TEST-001 | Testing | What tests are host, QEMU, hardware, nightly, and release-blocking? | Verification | Critical | Answered |
| Q-SEC-001 | Security | What are the primary assets and trust boundaries? | Security | Critical | Answered |
| Q-SC-001 | Supply chain | How should model files be stored or fetched? | Release | High | Answered |
| Q-CI-001 | CI/CD | What should PR, main, nightly, and release workflows run? | CI/CD | Critical | Answered |
| Q-OPS-001 | Operations | What are the first ten debug markers? | Diagnostics | High | Answered |
| Q-GOV-001 | Governance | What decisions require ADRs, prototypes, reviews, or benchmarks? | Governance | High | Answered |

## Highest priority questions

1. Q-PROD-001
2. Q-BOOT-001
3. Q-FPU-001
4. Q-GGUF-002
5. Q-TOK-001
6. Q-INF-001
7. Q-KV-001
8. Q-TEST-001
9. Q-SEC-001
10. Q-CI-001

## Research principle

Any implementation choice that answers one of these questions must be recorded as:
Question → answer card → ADR → requirement → verification artifact → risk link.
