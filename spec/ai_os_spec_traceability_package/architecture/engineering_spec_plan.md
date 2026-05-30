# Engineering Specification Plan

## Purpose

This document defines how the traceability package becomes the full engineering specification.

## Expansion order

1. Product intent and CONOPS.
2. Ontology and glossary.
3. Requirements.
4. Runtime architecture.
5. Interface contracts.
6. Temporal/KV cache architecture.
7. Model/GGUF architecture.
8. Inference correctness architecture.
9. Security/threat model.
10. Verification/test architecture.
11. CI/CD and supply-chain gates.
12. Release/update policy.
13. Operations/runbooks.
14. Risk and decision review.

## Engineering-spec definition of done

The spec is implementation-ready when:

- Every requirement has a verification method.
- Every unsafe boundary has a written safety contract.
- Every subsystem has owned entities, interfaces, invariants, and failure modes.
- Every critical parser/inference path has a host-testable unit or property test.
- Every QEMU-level behavior has a structured serial marker.
- Every release artifact has checksum, SBOM, provenance, and signature policy.
- Every unresolved question is either answered, explicitly deferred, or converted into a prototype task.

## Stage gates

| Stage | Goal | Gate |
|---|---|---|
| Stage 0 | QEMU bring-up | Ten boot markers, SSE enabled, BootContext copied, memory map summarized. |
| Stage 1 | One token | Toy logits within tolerance and Qwen3-0.6B argmax parity target. |
| Stage 2 | Paged KV + chat loop | Rollover tests pass, sink-pinning represented, serial chat works. |
| Stage 3 | Optimize only if measured | AVX2 only if bandwidth/benchmark evidence supports it. |
| Stage 4 | Real hardware + display/input | After stages 0–2 are green in QEMU. |
| Stage 5 | Hardening/release | Fuzzing, W^X, SBOM, signing, provenance gates pass. |
