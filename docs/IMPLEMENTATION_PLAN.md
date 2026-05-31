# Implementation Start Plan

## Package Summary

1. The package is a specification control scaffold, not a finished engineering specification.
2. The MVP is QEMU + Limine + serial-only + model boot module + tiny GGUF first + one deterministic greedy token.
3. Framebuffer, keyboard, USB, AVX2/FMA, real hardware, multi-turn chat, filesystem, networking, and SMP are explicitly out of v0.1 scope.
4. Research answers are expected to flow into ADRs, requirements, tests, risks, CI gates, and release artifacts.
5. Boot-time facts must be discovered and copied into owned kernel state instead of assuming fixed physical addresses.
6. SSE/SSE2 must be enabled before hard-float inference code executes.
7. GGUF parsing is a high-risk boundary and must use checked arithmetic and fail-closed validation.
8. Tokenizer parity is required before inference-debugging results are meaningful.
9. KV cache state must be paged/block-based with logical token position, RoPE position, and physical KV location kept separate.
10. Host-testable parser, tokenizer, scalar math, model, and KV crates are required before kernel integration.

## First Five Implementation Tasks

1. Create the Rust workspace and pin the toolchain.
2. Preserve the specification package and add repository instructions.
3. Add a minimal `aios-gguf` header parser with fail-closed tests.
4. Add typed `aios-kv` block metadata primitives.
5. Add host tests for checked header validation and KV position separation.

## Traceability Table

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Workspace scaffold | REQ-RUST-001 | ADR-0006 | `cargo test` workspace discovery | Complete |
| `AGENTS.md` | REQ-PROD-002, REQ-RUST-001, REQ-SEC-001, REQ-SC-001, REQ-DEV-001 | ADR-0001, ADR-0006, ADR-0007 | Inspection | Complete |
| `aios-gguf` minimal header parser | REQ-GGUF-001, REQ-GGUF-002, REQ-SEC-002 | ADR-0008 | `cargo test -p aios-gguf` | Complete |
| `aios-kv` block metadata structs | REQ-KV-001, REQ-KV-002 | ADR-0004 | `cargo test -p aios-kv` | Complete |
| Host tests for checked arithmetic / bounds behavior | REQ-GGUF-001, REQ-GGUF-002, REQ-RUST-001, REQ-KV-002 | ADR-0004, ADR-0006, ADR-0008 | `cargo test` | Complete |

## Second Slice: Host Parser Depth

This slice extends host-testable validation without starting bootloader, QEMU, tokenizer, inference, SIMD, filesystem, networking, or real-hardware work.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| GGUF checked reader and container summary | REQ-GGUF-001, REQ-GGUF-002, REQ-SEC-002 | ADR-0008 | `cargo test -p aios-gguf` | Complete |
| GGUF metadata walking with fail-closed unsupported type handling | REQ-GGUF-002, REQ-SEC-002 | ADR-0008 | `cargo test -p aios-gguf` | Complete |
| GGUF tensor-info validation without exposing tensor views | REQ-GGUF-002, REQ-GGUF-003, REQ-SEC-002 | ADR-0008 | `cargo test -p aios-gguf` | Complete |
| KV 16-token block index and offset helpers | REQ-KV-001, REQ-KV-002 | ADR-0004 | `cargo test -p aios-kv` | Complete |
| KV block table for logical-to-physical mapping | REQ-KV-001, REQ-KV-002, REQ-RUST-001 | ADR-0004, ADR-0006 | `cargo test -p aios-kv` | Complete |

## Third Slice: Tiny GGUF Fixture Path

This slice keeps fixture work generated in host tests only. It does not commit real model files or start tokenizer, inference, bootloader, QEMU, or model-download work.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Correct tensor data offset validation to use final tensor data start | REQ-GGUF-002, REQ-GGUF-003, REQ-SEC-002 | ADR-0008 | `cargo test -p aios-gguf` | Complete |
| Add generated tiny F32 GGUF fixture validation test | REQ-GGUF-001, REQ-GGUF-002, REQ-RUST-001 | ADR-0006, ADR-0008 | `cargo test -p aios-gguf` | Complete |

## Fourth Slice: Tensor Descriptor Summary

This slice reports validated tensor metadata without exposing tensor byte slices or model views. It remains host-only and does not start tokenizer, inference, bootloader, QEMU, or model-download work.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Add public tensor descriptor metadata to `GgufSummary` | REQ-GGUF-001, REQ-GGUF-003, REQ-RUST-001 | ADR-0006, ADR-0008 | `cargo test -p aios-gguf` | Complete |
| Validate tensor byte ranges and reject overlapping tensor data before reporting descriptors | REQ-GGUF-002, REQ-GGUF-003, REQ-SEC-002 | ADR-0008 | `cargo test -p aios-gguf` | Complete |

## Fifth Slice: Host Tensor Metadata Catalog

This slice adds a host-side tensor metadata catalog without exposing tensor buffers or starting model execution. It remains parser/tensor metadata work only.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Add `aios-tensor` dtype, shape, descriptor, and catalog metadata types | REQ-RUST-001, REQ-GGUF-003 | ADR-0006, ADR-0008 | `cargo test -p aios-tensor` | Complete |
| Convert validated GGUF tensor descriptors into host tensor descriptors without data buffers | REQ-GGUF-001, REQ-GGUF-003, REQ-RUST-001 | ADR-0006, ADR-0008 | `cargo test -p aios-gguf` | Complete |
| Validate host tensor metadata for shape, byte-size, and duplicate-name errors | REQ-GGUF-002, REQ-GGUF-003, REQ-SEC-002 | ADR-0008 | `cargo test -p aios-tensor` | Complete |

## Sixth Slice: Tensor Role Catalog

This slice adds conservative host-side tensor role classification. Unknown tensor names remain valid metadata and classify as `Unknown`; no model execution or tensor data access is introduced.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Add `TensorRole` and conservative classifier for GGUF-style and HF-style Qwen tensor names | REQ-RUST-001, REQ-GGUF-003 | ADR-0003, ADR-0006, ADR-0008 | `cargo test -p aios-tensor` | Complete |
| Attach roles to `TensorDescriptor` metadata and add catalog role filtering | REQ-RUST-001, REQ-GGUF-003 | ADR-0006, ADR-0008 | `cargo test -p aios-tensor` | Complete |

## Seventh Slice: Toy Model Manifest Skeleton

This slice checks that host-side tensor metadata has the required role coverage for a toy model. It does not implement tensor views, math, tokenization, inference, bootloader, QEMU, or model downloads.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Add `aios-model` toy manifest spec and validation result types | REQ-RUST-001, REQ-INF-001 | ADR-0003, ADR-0006 | `cargo test -p aios-model` | Complete |
| Validate required top-level and per-layer tensor roles from `TensorCatalog` metadata | REQ-RUST-001, REQ-GGUF-003, REQ-INF-001 | ADR-0003, ADR-0006, ADR-0008 | `cargo test -p aios-model` | Complete |
| Report precise missing-role diagnostics without touching tensor data buffers | REQ-RUST-001, REQ-SEC-002 | ADR-0006, ADR-0008 | `cargo test -p aios-model` | Complete |

## Eighth Slice: Per-Layer Grouped Role Coverage

This slice tightens `aios-model` manifest validation from global role counts to per-layer grouped coverage: each declared layer index must expose exactly one tensor for every per-layer transformer-block role. Model-global roles (token embedding, output norm, output projection) remain single-instance checks. Diagnostics name the offending layer and role, and tensors that reference a layer index outside the declared range fail closed. The layer index is classified once in `aios-tensor` and carried on `TensorDescriptor`, so `aios-model` consumes it instead of re-parsing names. It stays host-only tensor-metadata work and does not touch tensor data buffers or start tokenizer, inference math, SIMD, bootloader, QEMU, or model-download work.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Classify and carry the transformer-block layer index on `aios-tensor` `TensorDescriptor` metadata | REQ-RUST-001, REQ-GGUF-003 | ADR-0003, ADR-0006, ADR-0008 | `cargo test -p aios-tensor` | Complete |
| Tally per-layer role coverage from descriptor layer indices across declared layers | REQ-RUST-001, REQ-GGUF-003, REQ-INF-001 | ADR-0003, ADR-0006, ADR-0008 | `cargo test -p aios-model` | Complete |
| Report `MissingLayerRole` / `DuplicateLayerRole` diagnostics for the first underpopulated or overpopulated layer role | REQ-RUST-001, REQ-SEC-002, REQ-INF-001 | ADR-0003, ADR-0006, ADR-0008 | `cargo test -p aios-model` | Complete |
| Fail closed with `UnexpectedLayerIndex` when observed layer indices exceed the declared layer count | REQ-RUST-001, REQ-SEC-002, REQ-GGUF-003 | ADR-0006, ADR-0008 | `cargo test -p aios-model` | Complete |

## Ninth Slice: Scalar Reference Math Primitives

This slice adds the deterministic `f32` scalar reference math the one-token forward path needs (`rms_norm`, `matvec`, `rope`) to a new `aios-tensor::math` module. These are the reference against which any later SIMD path is validated; per ADR-0005 the scalar/reference path comes first. All inputs are validated up front and fail closed with a precise `MathError`. RoPE uses the documented GPT-NeoX / half-split convention with `theta_base` parameterized; the convention must still be reconciled against the Qwen3 / llama.cpp oracle before forward-path parity is trusted. It stays host-only: no `unsafe`, no SIMD/FMA, no tensor-data-buffer or model wiring, and no tokenizer, bootloader, QEMU, or model-download work.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Add scalar `rms_norm` over `(input, weight, eps)` with empty/length-mismatch diagnostics | REQ-RUST-001, REQ-INF-001 | ADR-0005, ADR-0006 | `cargo test -p aios-tensor` | Complete |
| Add row-major `matvec` with checked `rows * cols` and shape/length diagnostics | REQ-RUST-001, REQ-INF-001 | ADR-0005, ADR-0006 | `cargo test -p aios-tensor` | Complete |
| Add in-place NeoX half-split `rope` with even-dimension validation; flag oracle reconciliation | REQ-RUST-001, REQ-INF-001 | ADR-0005, ADR-0006 | `cargo test -p aios-tensor` | Complete |

## Tenth Slice: GGUF Metadata Capture (Track A / A1)

This slice makes `aios-gguf` capture metadata key/value pairs instead of discarding them, so model hyperparameters and tokenizer data become readable. It adds a `GgufValue` type, a `GgufMetadata` map with fail-closed typed accessors (`get_u32`/`get_f32`/`get_string`/`get_string_array`), and support for the `ARRAY` value type (nested arrays rejected). It stays host-only metadata work: no tensor-data-buffer access, and no tokenizer/inference/bootloader/QEMU/model-download work. First phase of the host-inference-brain plan (`~/.claude/plans/2026-05-30-ai-os-host-inference-brain.md`).

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Capture typed metadata values (scalars, string, array) into `GgufSummary.metadata` | REQ-GGUF-001, REQ-GGUF-002, REQ-RUST-001 | ADR-0006, ADR-0008 | `cargo test -p aios-gguf` | Complete |
| Support `ARRAY` metadata (vocab/merges shape) and reject nested arrays fail-closed | REQ-GGUF-002, REQ-SEC-002 | ADR-0008 | `cargo test -p aios-gguf` | Complete |
| Add fail-closed typed accessors with missing/type-mismatch diagnostics | REQ-RUST-001, REQ-SEC-002 | ADR-0006, ADR-0008 | `cargo test -p aios-gguf` | Complete |

## Eleventh Slice: Activation + Normalization Math (Track A / A3)

This slice completes the scalar math the forward path needs beyond `rms_norm`/`matvec`/`rope`: numerically stable `softmax`, `silu`/`swiglu` (SwiGLU MLP activation), `qk_norm` (per-head RMSNorm for Qwen3 QK normalization), and `f16_to_f32`/`dequant_f16` half-precision conversion. All deterministic scalar `f32`, fail-closed via `MathError`. Host-only; no SIMD, no tensor-data-buffer or model wiring.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Add numerically stable `softmax` (max-subtract) | REQ-RUST-001, REQ-INF-001 | ADR-0005, ADR-0006 | `cargo test -p aios-tensor` | Complete |
| Add `silu` + `swiglu` activation with length validation | REQ-RUST-001, REQ-INF-001 | ADR-0005, ADR-0006 | `cargo test -p aios-tensor` | Complete |
| Add per-head `qk_norm` with divisibility/weight diagnostics | REQ-RUST-001, REQ-INF-001 | ADR-0005, ADR-0006 | `cargo test -p aios-tensor` | Complete |
| Add `f16_to_f32` + `dequant_f16` (zero/subnormal/normal/inf/NaN) | REQ-RUST-001, REQ-INF-001 | ADR-0005, ADR-0006 | `cargo test -p aios-tensor` | Complete |

## Twelfth Slice: Tiny 2-Layer Toy GGUF Fixture (Track A / A2)

This slice adds a feature-gated `aios_gguf::fixture` module (compiled under `#[cfg(test)]` or the `fixture` feature) with a `GgufFixtureWriter` byte-builder and a locked `two_layer_toy_gguf()` model: full per-layer role set for 2 layers + 3 model-global tensors + `qwen3.*` hyperparameter metadata, all F32. Resolves UQ-001 (fixture generation under our control). The toy weight-layout convention (`dimensions = [in, out]`, data `[out][in]` row-major) is documented and self-consistent; reconciliation against real Qwen3 tensor ordering is deferred to A7. Downstream crates enable the `fixture` feature to drive forward-path tests from the same model.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Add feature-gated GGUF byte-builder (`GgufFixtureWriter`) | REQ-RUST-001, REQ-GGUF-001 | ADR-0006, ADR-0007 | `cargo test -p aios-gguf` | Complete |
| Add locked 2-layer toy model with full roles + hyperparameter metadata | REQ-RUST-001, REQ-GGUF-001, REQ-INF-001 | ADR-0003, ADR-0006, ADR-0007 | `cargo test -p aios-gguf` | Complete |
| Verify fixture parses, config extracts, and roles classify per layer | REQ-GGUF-002, REQ-RUST-001 | ADR-0006, ADR-0008 | `cargo test -p aios-gguf` | Complete |

## Thirteenth Slice: Scalar Forward Path (Track A / A5)

This slice assembles the host "brain" in a new `aios-model::forward` module: `ModelConfig::from_gguf` (reads `qwen3.*` metadata, derives vocab from the `token_embd` shape), `ModelWeights::from_gguf` (loads F32 tensors from validated byte ranges, fails closed on out-of-range/unsupported types), and `forward()` — a deterministic scalar prefill: embedding → ∀layer(RMSNorm → Q/K/V matvec → per-head QK-norm → NeoX RoPE → causal GQA attention → output proj + residual → RMSNorm → SwiGLU MLP + residual) → final RMSNorm → `output` logits, plus `argmax`. `aios-model` now depends on `aios-gguf`. Host-only; no `unsafe`, no SIMD, no paged KV arena (per-call local K/V). Convention parity with real Qwen3 is still A7.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Add `ModelConfig::from_gguf` reading hyperparameters + deriving vocab | REQ-INF-001, REQ-RUST-001, REQ-SEC-002 | ADR-0003, ADR-0006 | `cargo test -p aios-model` | Complete |
| Add `ModelWeights::from_gguf` loading F32 tensors fail-closed | REQ-INF-001, REQ-RUST-001, REQ-SEC-002 | ADR-0006, ADR-0008 | `cargo test -p aios-model` | Complete |
| Add scalar `forward` (RMSNorm/QK-norm/RoPE/GQA attn/SwiGLU) + `argmax` | REQ-INF-001, REQ-RUST-001 | ADR-0003, ADR-0005, ADR-0006 | `cargo test -p aios-model` | Complete |

## Fourteenth Slice: Toy Golden Logits — Host-Brain Milestone (Track A / A6)

This slice closes Track A: it verifies the full pipeline (toy GGUF bytes → parse → config + weights → scalar `forward` → logits → `argmax`) against a **separately written naive reference** implemented with plain index-loop math and no reuse of `aios-tensor` or `forward()`. Agreement within `1e-4` pins the forward-path *assembly* (dim arguments, residual wiring, GQA head grouping, RoPE position threading). It deliberately does **not** establish parity with real Qwen3 — the shared math convention (NeoX RoPE, attention scaling, toy weight layout) still awaits oracle reconciliation (A7, gated on UQ-002). Host-only; no `unsafe`, no SIMD, no boot/QEMU.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Add independent naive reference forward path in tests | REQ-INF-001, REQ-RUST-001 | ADR-0005, ADR-0006 | `cargo test -p aios-model` | Complete |
| Differentially verify library forward vs reference (logits + argmax) | REQ-INF-001, REQ-INF-002 | ADR-0003, ADR-0005 | `cargo test -p aios-model` | Complete |

### Track A core COMPLETE (A1–A6); A4 added below.

The host inference brain is implemented and self-consistently verified end to end. Deferred by scope decision (2026-05-30): all kernel/boot/QEMU/Stage-2..5 work. Resume from `~/.claude/plans/2026-05-30-ai-os-host-inference-brain.md` and the spec backlog.

## Fifteenth Slice: Byte-Level BPE Tokenizer (Track A / A4)

This slice implements `aios-tokenizer`: a byte-level BPE `Tokenizer` (ordered vocab + ranked merge table), greedy `encode`, `decode`/`decode_str`, `from_str_parts` (loads the GGUF `"left right"` merge format), and `id_of_token` (resolves special tokens by exact string). A golden corpus over a known synthetic vocab pins encode→id and decode round-trips, and an integration test loads vocab/merges from GGUF metadata arrays end-to-end (A1 ↔ A4). Deferred to A7 (real-tokenizer parity, gated on the Qwen3 oracle): GPT-2 byte→unicode remap, regex pre-tokenization, in-text special-token splitting. Host-only; no `unsafe`.

| Task | Requirement IDs | ADRs | Test target | Status |
|---|---|---|---|---|
| Add byte-level BPE `Tokenizer` with encode/decode and fail-closed errors | REQ-TOK-001, REQ-RUST-001, REQ-SEC-002 | ADR-0003, ADR-0006 | `cargo test -p aios-tokenizer` | Complete |
| Add golden corpus (encode→id, decode round-trip) over a known vocab | REQ-TOK-001, REQ-RUST-001 | ADR-0006 | `cargo test -p aios-tokenizer` | Complete |
| Load vocab/merges from GGUF metadata arrays end-to-end | REQ-TOK-001, REQ-GGUF-002, REQ-RUST-001 | ADR-0006, ADR-0008 | `cargo test -p aios-tokenizer` | Complete |

## A7 (RoPE/QK-norm + tokenizer oracle reconciliation): BLOCKED — not completable in this scope

A7 cannot be completed without resolving the do-not-guess unresolved questions: **UQ-002** (exact llama.cpp logits-export command) and **UQ-005** (Qwen3-0.6B by-hash hosting). Until a real oracle is supplied, the forward path's math convention (NeoX RoPE, attention scaling, toy weight layout) and the tokenizer's GPT-2-level details remain *self-consistently tested but not parity-verified*. Completing A7 requires the operator to provide the oracle reference; it is intentionally left open rather than guessed.
