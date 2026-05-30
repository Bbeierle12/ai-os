# Repository Instructions

Future Codex runs must treat `spec/` as the source of truth for project scope and traceability.

Before making changes:

- Read `spec/README.md` and `spec/00_index.md`.
- For implementation work, inspect the relevant requirement IDs in `spec/ai_os_spec_traceability_package/requirements/system_requirements.md`.
- Check the linked ADRs in `spec/ai_os_spec_traceability_package/decisions/`.

MVP boundaries:

- The MVP is QEMU + Limine + serial-only + model/prompt as boot modules + tiny GGUF fixture first + Qwen3-0.6B later + one deterministic greedy token + serial output + reference parity.
- Keep all work traceable to requirement IDs and ADRs.
- Prefer small reviewable changes.
- Never add large model files to the repo.
- Never implement framebuffer, keyboard, AVX2/FMA, filesystem, networking, SMP, or real hardware support unless a later task explicitly requests it.
- Preserve serial-first diagnostics.

Code and test expectations:

- Keep parser, tokenizer, math, model, and KV logic host-testable outside the kernel crate.
- Require tests for new logic.
- Document every unsafe block with a `// SAFETY:` comment that states preconditions and invariants.
- Avoid `unwrap()` on untrusted model, tokenizer, or boot-module data.
- Fail closed on malformed model/tokenizer data with precise errors.
