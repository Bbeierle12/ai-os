# Answer Cards

Each answer card follows the methodology from the research blueprint: exact question, normalized question, direct answer, evidence, confidence, uncertainties, and follow-ups.

---

## AC-PROD-001: MVP definition

**Exact question:** What is the smallest architecturally complete MVP?

**Normalized question:** What milestone proves boot, memory, model loading, tokenizer/math, and output without unnecessary device or UI risk?

**Answer:** The MVP should be QEMU-only and serial-only: boot via Limine, load model and prompt as boot modules, parse/validate a tiny GGUF first, then Qwen3-0.6B, execute one deterministic greedy forward pass, and print the top-1 token over serial. This proves the end-to-end spine while avoiding framebuffer, keyboard, USB, AVX2, real hardware, and chat-loop risk.

**Evidence:** Research Report.pdf TL;DR and Scope/MVP sections. External anchors: Limine docs, GGUF spec, Cargo CI guide.

**Confidence:** High.

**Unresolved uncertainties:** Exact tiny GGUF generation process and exact llama.cpp logit-dump workflow.

**Follow-ups:** Write ADR-0001 and toy fixture plan.

---

## AC-BOOT-001: Boot facts and Limine

**Answer:** MVP requires Memory Map, HHDM, Module, Executable Address, Stack Size, and serial output. Framebuffer may be requested but not required. Boot facts must be copied into an owned `BootContext`: HHDM offset, kernel physical/virtual base, memory map entries, module descriptors, framebuffer info if present, RSDP if present, and firmware type.

**Evidence:** Research Report.pdf bootloader section; Limine Rust protocol docs.

**Confidence:** High.

**Follow-ups:** ADR-0002 and `bootloader_interfaces.md`.

---

## AC-FPU-001: SSE before float

**Answer:** In the hard-float x86-64 path, scalar Rust float operations can use XMM/SSE registers, so the kernel must enable SSE before running float-heavy inference. “Scalar first” means no AVX2 optimization yet, not “no CPU floating-point state setup.”

**Evidence:** Research Report.pdf SIMD/CPU section.

**Confidence:** High.

**Follow-ups:** Add `REQ-CPU-001` and a QEMU `#UD` diagnostic test.

---

## AC-GGUF-001: GGUF validation

**Answer:** The parser must use checked arithmetic for counts, dimensions, element sizes, offsets, and byte lengths. It must validate version, endianness, metadata value types, `n_dims <= 4`, string lengths, tensor offset alignment, monotonic/non-overlapping tensor data, and `offset + nbytes <= file_len` before exposing tensor views.

**Evidence:** Research Report.pdf GGUF/security sections; GGUF spec.

**Confidence:** High.

**Follow-ups:** Add fuzz targets and property tests.

---

## AC-KV-001: Paged KV cache

**Answer:** Use a paged/block-based KV cache from day one. Blocks should initially hold 16 tokens, with logical token position, RoPE position, and physical KV location represented separately. MVP may stop at context-full, but the data model should support sink-pinning and later rolling-window modes.

**Evidence:** Research Report.pdf KV section; vLLM PagedAttention docs.

**Confidence:** High.

**Follow-ups:** ADR-0004, `kv_cache_interfaces.md`, rollover tests.

---

## AC-SEC-001: Primary threat model

**Answer:** The model file is the primary untrusted input. Malformed GGUF metadata and tensor tables can trigger overflow, out-of-bounds views, or unsafe pointer misuse. The build/release pipeline is the second major boundary: tampered dependencies, unsigned images, and malicious model substitution must be addressed by pinned dependencies, by-hash model manifests, SBOM, signing, and provenance.

**Evidence:** Research Report.pdf security/supply-chain sections; NIST SSDF; SLSA.

**Confidence:** High.
