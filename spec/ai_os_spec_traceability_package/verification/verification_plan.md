# Verification Plan

## Verification methods

- Test
- Analysis
- Inspection
- Demonstration
- Fuzzing
- Model checking / formal proof where practical
- Benchmark

## Test layers

| Layer | Purpose | Examples |
|---|---|---|
| Host unit tests | Pure logic | GGUF header parser, tokenizer, RMSNorm, RoPE, KV table. |
| Host property tests | Invariants | Non-overlap, bounds, allocator ownership, logical position continuity. |
| Fuzz tests | Hostile inputs | Malformed GGUF and tokenizer bytes. |
| Miri tests | UB checks for host-testable unsafe code | Parser view construction and pointer wrappers. |
| QEMU integration tests | Real kernel behavior | Boot markers, SSE enable, page faults, W^X, model module load. |
| Golden reference tests | Inference correctness | Toy fixture logits, argmax parity, tokenizer corpus. |
| Hardware tests | Later real-machine behavior | Framebuffer, USB-HID, timing, memory map quirks. |
| Benchmark tests | Performance and regressions | Decode tokens/sec, prefill latency, memory bandwidth estimate. |

## MVP release-blocking tests

1. Host tests pass.
2. GGUF parser fuzz smoke passes.
3. Kernel image builds.
4. QEMU boot prints required markers.
5. SSE enablement marker appears before inference.
6. Toy GGUF one-token argmax matches golden.
7. W^X assertions pass.
8. No release without checksums, SBOM, provenance, and signature.
