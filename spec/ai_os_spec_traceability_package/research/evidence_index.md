# Evidence Index

## Uploaded reports

| Evidence ID | Source | Supports |
|---|---|---|
| E-REPORT-001 | Research Report.pdf, TL;DR | MVP: QEMU + Limine + one deterministic token + serial. |
| E-REPORT-002 | Research Report.pdf, Project Framing | Cut framebuffer, keyboard, AVX2, chat, SMP, filesystem from v0.1. |
| E-REPORT-003 | Research Report.pdf, Bootloader & Early Kernel | Required Limine requests and BootContext fields. |
| E-REPORT-004 | Research Report.pdf, Memory Architecture | Bitmap allocator, owner tags, W^X mappings, crash dumps. |
| E-REPORT-005 | Research Report.pdf, Rust no_std + Unsafe | Unsafe boundaries, host-testable crate split, Miri limits. |
| E-REPORT-006 | Research Report.pdf, GGUF & Model Loading | GGUF v3 subset, mandatory metadata, checked arithmetic. |
| E-REPORT-007 | Research Report.pdf, Tokenizer | Qwen byte-level BPE parity and UTF-8 handling. |
| E-REPORT-008 | Research Report.pdf, Inference Correctness | Qwen3-0.6B architecture and forward-pass order. |
| E-REPORT-009 | Research Report.pdf, KV Cache & Temporal Data | Paged KV blocks, 16-token blocks, sink-pinning, 112 KiB/token. |
| E-REPORT-010 | Research Report.pdf, SIMD & CPU Features | SSE required before float; AVX2 runtime dispatch later. |
| E-REPORT-011 | Research Report.pdf, Test Architecture | Host/QEMU/hardware split, QEMU debug-exit, toy fixture. |
| E-REPORT-012 | Research Report.pdf, Security | Model-file threat model, W^X, fail-closed parser, unsafe review. |
| E-REPORT-013 | Research Report.pdf, Supply Chain & Release | Cargo.lock, pinned toolchain, by-hash model manifests, SBOM, cosign, SLSA. |
| E-REPORT-014 | Research Report.pdf, CI/CD | PR/main/nightly/release workflow split. |
| E-BLUEPRINT-001 | Deep Research Blueprint | Atomic question inventory and answer-card method. |
| E-BLUEPRINT-002 | Deep Research Blueprint | Source reliability hierarchy and cross-verification method. |
| E-BLUEPRINT-003 | Deep Research Blueprint | Delivery checklist for complete answering. |

## External source anchors

| Evidence ID | Source | URL | Supports |
|---|---|---|---|
| E-WEB-001 | Limine Rust protocol docs | https://docs.rs/limine-protocol | Boot request/response architecture. |
| E-WEB-002 | GGUF spec | https://github.com/ggml-org/ggml/blob/master/docs/gguf.md | GGUF header, metadata, tensor data, model format. |
| E-WEB-003 | GGUF alignment docs | https://ggml-org-ggml.mintlify.app/formats/gguf | `general.alignment`, tensor info/data layout. |
| E-WEB-004 | vLLM PagedAttention docs | https://docs.vllm.ai/en/latest/design/paged_attention/ | KV cache split into fixed-token blocks. |
| E-WEB-005 | NIST SSDF SP 800-218 | https://csrc.nist.gov/pubs/sp/800/218/final | Secure software development lifecycle. |
| E-WEB-006 | SLSA | https://slsa.dev/ | Supply-chain integrity and provenance. |
| E-WEB-007 | Cargo CI guide | https://doc.rust-lang.org/cargo/guide/continuous-integration.html | Rust build/test CI baseline. |
| E-WEB-008 | cargo-fuzz book | https://rust-fuzz.github.io/book/cargo-fuzz.html | Fuzzing Rust parsers. |
