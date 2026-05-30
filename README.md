# Bare-Metal Rust AI OS

This repository is initialized from the specification traceability package in `spec/`.

The first implementation target is intentionally narrow:

- QEMU-only
- Limine boot path later
- serial-only diagnostics and output
- model and prompt supplied as boot modules later
- tiny GGUF fixture before Qwen3-0.6B
- one deterministic greedy token
- host-testable parser, tokenizer, tensor, model, and KV crates

Do not expand scope into framebuffer UI, keyboard input, USB/xHCI, AVX2/FMA optimization, filesystem, networking, SMP, multi-turn chat, real-laptop support, or large model downloads unless a later tracked task explicitly changes the requirements.

## Layout

```text
crates/aios-gguf       GGUF parser and validation logic
crates/aios-tokenizer  Tokenizer logic
crates/aios-tensor     Tensor shape, dtype, quant metadata, scalar math helpers
crates/aios-model      Model architecture and forward-pass orchestration
crates/aios-kv         Paged/block KV cache bookkeeping
crates/aios-kernel     Bare-metal kernel crate, currently stubbed
fixtures/              Small test fixtures only
tools/                 Host-side support tools
spec/                  Preserved traceability package
```

## Current Verification

```bash
cargo fmt
cargo test
```
