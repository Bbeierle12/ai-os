# Unresolved Questions

These are not blockers for the traceability package, but they should block final engineering-spec acceptance until resolved.

## Prototype-required

| ID | Question | Why it matters | Proposed next step |
|---|---|---|---|
| UQ-001 | How exactly will the tiny 2-layer GGUF fixture be generated? | CI and golden tests depend on it. | Build fixture generator spike. |
| UQ-002 | What exact llama.cpp command/export path will provide logits for parity? | The correctness oracle must be reproducible. | Prototype host reference workflow. |
| UQ-003 | What Rust nightly date and target JSON are stable for this design? | Toolchain behavior affects SSE/soft-float and no_std setup. | Pin and test candidate toolchain. |
| UQ-004 | What exact Limine crate/version/API will be used? | API changes can invalidate boot contract code. | Pin Limine and write boot skeleton spike. |
| UQ-005 | What model hosting/cache will provide Qwen3-0.6B by SHA? | CI cannot rely on large unstable downloads. | Define model manifest and cache policy. |
| UQ-006 | Which quant type is first for real Qwen3: F16, Q8_0, or both? | Weight format determines parser, tensor views, and math. | Check available model artifacts and fixture feasibility. |
| UQ-007 | Does hard-float kernel + early SSE work in the chosen QEMU command? | All inference depends on it. | QEMU #UD smoke test and SSE marker. |

## Later-stage open questions

| ID | Question | Stage |
|---|---|---|
| UQ-101 | When should framebuffer console be implemented? | Stage 4 |
| UQ-102 | What real laptop will be the first hardware target? | Stage 4 |
| UQ-103 | What xHCI/USB-HID implementation path is realistic? | Stage 4 |
| UQ-104 | Which SIMD kernels are worth writing after measuring bandwidth? | Stage 3 |
| UQ-105 | Should KV cache quantization use Q8/FP8 and when? | Stage 2+ |
