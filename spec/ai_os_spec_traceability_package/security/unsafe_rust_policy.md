# Unsafe Rust Policy

## Rule

Every unsafe block must include a `// SAFETY:` comment explaining:

- Preconditions.
- Invariant being preserved.
- Why pointer/register/MMIO access is sound.
- Caller obligations.
- Test or inspection evidence.

## Unsafe inventory categories

| Category | Examples | Review level |
|---|---|---|
| Boot pointers | Limine response access | Required |
| MMIO/Port I/O | UART, framebuffer, control registers | Required |
| Page tables | Mapping/unmapping frames | Required |
| GGUF views | Raw bytes to typed tensor slices | Required + fuzz |
| SIMD intrinsics | SSE/AVX kernels | Required + differential tests |
| Allocator | GlobalAlloc, frame allocator | Required + property tests |

## Prohibited patterns

- `unwrap()` on untrusted model/tokenizer data.
- Raw pointer math without checked bounds.
- Exposing tensor slices before validation.
- Global AVX2 target features in MVP.
- Silent fallback on parser corruption.
