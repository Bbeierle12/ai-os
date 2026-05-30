# Bare-Metal Rust AI OS: Specification Traceability Package

Generated: 2026-05-29

This package converts the uploaded research reports into a repo-ready traceability system for a bare-metal Rust OS that boots with Limine, loads a GGUF model, and runs deterministic Qwen-style LLM inference.

## Package purpose

The package is not the final engineering specification. It is the **specification control scaffold**: the place where research answers become decisions, decisions become requirements, requirements become architecture, and architecture becomes tests, risks, CI gates, and release artifacts.

## Core MVP decision

> QEMU + Limine + serial-only + model as boot module + tiny GGUF first + Qwen3-0.6B next + one deterministic greedy token + logits/argmax parity against a llama.cpp or Python oracle.

Framebuffer, keyboard, AVX2, real hardware, multi-turn chat, Q4_K/Q6_K, USB-HID, SMP, networking, filesystem, and release hardening are later stages.

## High-risk pillars

1. Boot-discovered reality, not fixed physical addresses.
2. SSE enabled before any floating-point code on x86-64 hard-float.
3. GGUF validation with checked arithmetic before tensor access.
4. Tokenizer parity before inference debugging.
5. Full scalar/reference inference before SIMD.
6. Paged/block KV cache from day one.
7. Serial diagnostics as the first source of truth.
8. Host-testable parser, tokenizer, math, and KV crates.
9. QEMU integration tests before real hardware.
10. Signed, checksummed, provenance-backed releases.

## Folder map

```text
research/       Question inventory, answer cards, evidence index, open questions.
decisions/      ADRs promoted from the research reports.
requirements/   Numbered requirements and traceability matrix.
architecture/   Architecture slices for runtime, model, temporal, and systems domains.
interfaces/     Interface contracts and unsafe boundary inventory.
verification/   Test architecture, oracle plan, QEMU plan, fuzz plan.
security/       Threat model, trust boundaries, unsafe Rust policy.
cicd/           CI/CD workflow gates.
release/        Release, supply-chain, SBOM, provenance, and signing policy.
operations/     Diagnostics, runbooks, health overlay, compatibility matrix.
governance/     ADR, review, security, and release process.
templates/      Reusable templates for requirements, ADRs, tests, risks, answer cards.
backlog/        Implementation backlog derived from decisions and requirements.
```

## How to use this package

1. Review `research/question_inventory.md`.
2. Promote or modify decisions in `decisions/`.
3. Review `requirements/system_requirements.md`.
4. Maintain `requirements/traceability_matrix.csv` as the golden thread.
5. Start writing implementation issues from `backlog/implementation_backlog.md`.
6. Treat `research/unresolved_questions.md` as the do-not-guess list.

## Source anchors used

Uploaded reports:
- Research Report.pdf
- Deep Research Blueprint for Complete Question Answering.pdf
- Original Pasted markdown plan

External anchors:
- Limine Rust protocol docs: https://docs.rs/limine-protocol
- GGUF spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- vLLM PagedAttention docs: https://docs.vllm.ai/en/latest/design/paged_attention/
- NIST SSDF SP 800-218: https://csrc.nist.gov/pubs/sp/800/218/final
- SLSA: https://slsa.dev/
- Cargo CI guide: https://doc.rust-lang.org/cargo/guide/continuous-integration.html
- cargo-fuzz book: https://rust-fuzz.github.io/book/cargo-fuzz.html
