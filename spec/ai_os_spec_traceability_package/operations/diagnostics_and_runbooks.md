# Diagnostics and Runbooks

## First ten boot markers

```text
[boot] entry
[boot] base_revision ok
[boot] sse enabled
[boot] hhdm=...
[boot] memmap N entries, M MiB usable
[boot] frame_alloc ok
[boot] heap init ok or heap skipped
[boot] module model found
[boot] gguf parsed
[boot] one_token begin
```

## Panic/fault report contents

- Fault kind.
- RIP and symbol base if available.
- CR2 and page-fault error code for #PF.
- Register snapshot.
- Last N trace events.
- Boot phase.
- Current model hash/name if loaded.
- Current token/logical position if inference started.
- Frame owner histogram if memory initialized.

## Runbook: black screen

1. Check serial output.
2. If serial silent, suspect pre-serial boot, stack, entry, or catastrophic CPU/FPU setup.
3. If serial stops before `[boot] sse enabled`, inspect FPU/SSE setup.
4. If serial stops after memory map, inspect allocator/mapping.
5. If serial stops after model module, inspect GGUF parser validation.
6. Attach QEMU command, serial log, and commit hash to issue.

## Runbook: #UD

Likely causes:
- SSE not enabled before float.
- AVX instruction executed without AVX state/feature.
- Wrong target features.

Required data:
- RIP.
- Instruction bytes if available.
- CPU feature dump.
- Whether marker `[boot] sse enabled` appeared.

## Runbook: bad logits

1. Verify tokenizer ids.
2. Verify tensor role mapping.
3. Compare embedding output.
4. Compare RMSNorm.
5. Compare QK-norm before RoPE.
6. Compare RoPE q/k.
7. Compare attention output.
8. Compare MLP output.
9. Compare final norm/logits.
