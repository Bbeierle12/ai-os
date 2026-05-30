# QEMU Test Plan

## Required serial markers

```text
[boot] entry
[boot] base_revision ok
[boot] sse enabled
[boot] hhdm=...
[boot] memmap N entries, M MiB usable
[boot] frame_alloc ok
[boot] module model found
[boot] gguf parsed
[boot] one_token begin
[ok] one_token argmax=...
```

## QEMU tests

| Test ID | Purpose | Expected result |
|---|---|---|
| TEST-QEMU-001 | Boot smoke | Serial markers through `[boot] entry`. |
| TEST-QEMU-002 | Module load | Model and prompt modules found. |
| TEST-QEMU-003 | BootContext copy | Boot facts dumped after allocator init. |
| TEST-CPU-001 | SSE enablement | Marker before any inference float code. |
| TEST-MEM-002 | W^X model page | Deliberate write faults cleanly. |
| TEST-FAULT-001 | Forced page fault | Handler reports CR2/error code. |
| TEST-FAULT-002 | Forced invalid opcode | Handler reports RIP and exits cleanly. |
| TEST-INF-001 | One-token toy fixture | Argmax matches golden. |
