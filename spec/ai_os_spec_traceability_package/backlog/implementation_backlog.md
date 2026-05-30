# Implementation Backlog

## Stage 0: Bring-up

- Create workspace.
- Pin Rust toolchain.
- Pin Limine dependency.
- Build minimal Limine kernel.
- Add UART serial logger.
- Add early panic handler.
- Enable SSE/SSE2.
- Copy BootContext.
- Parse memory map.
- Implement bitmap frame allocator.
- Add frame-owner histogram.
- Locate model/prompt modules.
- Add GGUF header parser and validation skeleton.
- Add QEMU boot smoke test.

## Stage 1: One-token scalar inference

- Generate tiny 2-layer GGUF fixture.
- Add tokenizer golden corpus.
- Add tensor-role catalog.
- Implement scalar RMSNorm.
- Implement scalar RoPE.
- Implement scalar matvec.
- Implement QK-norm before RoPE.
- Implement GQA attention.
- Implement SwiGLU.
- Implement tied embedding logits.
- Add argmax sampler.
- Add toy fixture golden logits.
- Add QEMU one-token test.

## Stage 2: Paged KV and serial chat

- Implement TokenTimeline.
- Implement KvBlockArena.
- Implement block table.
- Add generation IDs.
- Add context-full stop policy.
- Add sink-pinning representation.
- Add rollover tests.
- Add serial input line mode.
- Add raw completion mode.
- Add ChatML hardcoded template.

## Stage 3: Measured optimization

- Add benchmark harness.
- Estimate bandwidth ceiling.
- Add Q8_0 optimized path.
- Add Q4_K/Q6_K support if needed.
- Add AVX2 only behind runtime dispatch and benchmark gate.

## Stage 4: Real hardware and UI

- Add framebuffer console.
- Add framebuffer panic screen.
- Add hardware compatibility matrix.
- Add keyboard abstraction.
- Prototype xHCI/USB-HID later.

## Stage 5: Hardening and release

- Add extended fuzzing.
- Add W^X tests.
- Add SBOM generation.
- Add by-hash model manifest.
- Add checksums.
- Add cosign/SLSA or equivalent release signing/provenance.
- Add release verification docs.
