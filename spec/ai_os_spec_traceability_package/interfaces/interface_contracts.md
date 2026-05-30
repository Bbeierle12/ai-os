# Interface Contracts

## Contract template

```text
Name:
Purpose:
Inputs:
Outputs:
Ownership:
Lifetime:
Preconditions:
Postconditions:
Errors:
Unsafe boundary:
Tests:
```

## BootContext

**Purpose:** Owns copied boot facts.

**Inputs:** Limine responses.

**Outputs:** HHDM offset, memory map, kernel address, modules, framebuffer descriptor, firmware/RSDP if present.

**Preconditions:** Required Limine responses are present.

**Postconditions:** No later subsystem needs to dereference bootloader-owned structures.

**Tests:** QEMU boot context dump and null-response tests.

## FrameAllocator

**Purpose:** Allocates physical frames from discovered usable memory.

**Preconditions:** Boot memory map copied; reserved regions excluded.

**Postconditions:** No frame has two owners.

**Tests:** Host property tests for synthetic maps; QEMU frame-owner dump.

## GgufParser

**Purpose:** Validates GGUF and exposes typed metadata/tensor catalog.

**Preconditions:** Model module range is known and byte slice length is trusted.

**Postconditions:** Tensor views are within file bounds and aligned.

**Unsafe boundary:** Any conversion from raw bytes to typed views must occur after validation.

**Tests:** Unit, property, fuzz, malformed corpus.

## Tokenizer

**Purpose:** Converts UTF-8/byte input into model token ids and decodes token pieces for output.

**Preconditions:** Tokenizer metadata loaded and validated.

**Postconditions:** Fixed corpus token ids match reference.

**Tests:** Golden tokenizer corpus.

## KvBlockArena

**Purpose:** Manages physical KV blocks.

**Preconditions:** Memory arena allocated; architecture KV shape known.

**Postconditions:** Logical positions map to valid block ids or explicit evicted/missing state.

**Tests:** Block table property tests, rollover tests.

## KernelBackend

**Purpose:** Selects scalar or optional SIMD kernels.

**Preconditions:** CPU feature and OS SIMD state are known.

**Postconditions:** SIMD results match scalar within tolerance.

**Tests:** Differential kernel tests.
