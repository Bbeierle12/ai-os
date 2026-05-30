# Threat Model

## Scope

MVP is offline and QEMU-first. The primary untrusted input is the model file. The second major trust boundary is the build/release pipeline.

## Assets

| Asset | Why it matters |
|---|---|
| Kernel image | Integrity of system code. |
| Model GGUF | Parsed into kernel memory, can be malicious/corrupt. |
| Tensor catalog | Drives memory views and math. |
| Page tables | Enforce W^X and RO model memory. |
| KV cache | Large writable memory region. |
| Build pipeline | Produces release images. |
| Signing identity | Verifies artifacts. |
| User machine | Must not be corrupted/bricked. |

## Trust boundaries

```text
Bootloader -> Kernel
GGUF model bytes -> Parser
Prompt bytes -> Tokenizer
Unsafe Rust -> Safe abstractions
CI runner -> Release artifact
Model manifest -> Downloaded model file
```

## Primary threats and mitigations

| Threat | Mitigation |
|---|---|
| Malformed GGUF causes size overflow | Checked arithmetic, bounded counts, fuzzing. |
| Tensor view points outside model blob | Validate offset + nbytes <= file length. |
| Model memory modified after validation | Map RO+NX. |
| Heap/KV executable data | Enforce RW+NX. |
| Unsafe pointer misuse | Safety contracts, review gate, Miri where possible. |
| Tampered dependencies | Cargo.lock, dependency scan, pinned actions. |
| Model substitution | By-hash model manifests. |
| Forged release artifact | Checksums, signatures, provenance. |
| CI secret leakage | Prefer OIDC/keyless signing; no long-lived keys in repo. |

## Fail-closed policy

On any parser or module validation failure:
1. Print precise diagnostic.
2. Do not partially initialize model.
3. Do not expose tensor views.
4. Halt or return to diagnostic shell when available.
