# Release and Supply Chain Policy

## Dependency policy

- Commit `Cargo.lock`.
- Pin Rust toolchain in `rust-toolchain.toml`.
- Pin Limine version/commit.
- Pin GitHub Actions by SHA where practical.
- Scan dependencies for vulnerabilities and license issues.

## Model policy

- Real models are not committed.
- Real models are listed in manifests.
- Manifest fields: name, URL, SHA-256, expected byte length, license/provenance, expected architecture, expected quant type.
- CI verifies hash before use.

## Release artifact policy

Every release must include:

- Kernel ELF.
- Bootable image.
- Checksums.
- SBOM.
- Provenance.
- Signature.
- Release notes.
- Verified model manifest.
- QEMU release test log.

## Trust rule

A release is not considered valid unless checksum, SBOM, provenance, and signature verification instructions are present.
