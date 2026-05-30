# Runtime Architecture Skeleton

## Runtime domains

```text
Machine
Boot
Memory
Device
Model
Temporal
Inference
Execution
Observation
```

## Key invariants

- No physical address or memory region is invented.
- Limine/boot facts are copied into `BootContext`.
- Frame allocation uses discovered usable memory.
- Model bytes are untrusted until GGUF validation succeeds.
- Model mappings are read-only and non-executable after validation.
- Heap and KV cache are writable but non-executable.
- Serial diagnostics are available before framebuffer or keyboard.
- SSE is enabled before floating-point inference.
- Scalar inference is the correctness reference.
- KV cache uses block metadata and generation IDs.

## Boot sequence draft

```text
entry
base revision check
early serial init
enable SSE/SSE2
copy BootContext
install GDT/IDT/fault handlers
initialize frame allocator from memory map
initialize minimal heap if needed
find model/prompt modules
validate GGUF
map model RO+NX
initialize tensor catalog
run one-token scalar inference
print argmax/token over serial
halt or debug-exit
```
