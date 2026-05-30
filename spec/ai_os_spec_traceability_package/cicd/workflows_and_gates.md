# CI/CD Workflows and Gates

## Pull request workflow

Blocking:
- `cargo fmt --check`
- `cargo clippy`
- Host unit tests.
- Host property tests.
- GGUF fuzz smoke.
- Kernel image build.
- QEMU boot smoke.
- QEMU one-token toy fixture.
- Dependency/security scan.

Advisory:
- Benchmark trend check.
- Full Qwen3-0.6B parity if cache/model available.

## Main workflow

- All PR checks.
- Longer parser/tokenizer fuzz smoke.
- Golden tokenizer corpus.
- QEMU W^X tests.
- Artifact upload: kernel image, serial logs, test reports.

## Nightly workflow

- Extended fuzzing.
- Qwen3-0.6B fetched by hash.
- Logit/argmax parity test.
- Decode tokens/sec benchmark.
- Memory stress tests.

## Release workflow

Blocking:
- Clean build from tag.
- QEMU release smoke.
- Full release-blocking test suite.
- Generate checksums.
- Generate SBOM.
- Generate provenance.
- Sign artifacts.
- Verify signatures/provenance.
- Publish release notes.
