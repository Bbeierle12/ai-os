# Governance Policy

## ADR required when

- Changing boot protocol.
- Changing crate/workspace boundaries.
- Changing GGUF supported subset.
- Changing KV cache position model.
- Choosing hard-float vs soft-float.
- Enabling AVX2 globally or changing SIMD dispatch policy.
- Changing release/signing/provenance model.
- Adding filesystem, networking, USB-HID, SMP, or real-hardware support.

## Prototype required when

- Toolchain/target JSON behavior is uncertain.
- New model family is added.
- New quant format is added.
- SIMD kernel is added.
- Paged KV policy changes.
- Real hardware target is introduced.

## Review required when

- Unsafe code changes.
- GGUF parser changes.
- Page table/memory permission code changes.
- CI/release signing changes.
- Dependency policy changes.

## Benchmark required when

- Optimization claims speedup.
- SIMD code is introduced.
- Allocator strategy changes.
- KV block size changes.
