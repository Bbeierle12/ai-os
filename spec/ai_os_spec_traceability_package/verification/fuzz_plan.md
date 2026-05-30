# Fuzz Plan

## First fuzz target: GGUF parser

Inputs:
- Random bytes.
- Truncated headers.
- Huge counts.
- Invalid metadata types.
- Oversized strings.
- Invalid dimensions.
- Overflowing tensor size calculations.
- Bad alignments.
- Overlapping tensor offsets.

Invariant:
- Parser never panics.
- Parser never exposes tensor views unless all validation passes.
- Parser returns precise errors.

## Second fuzz target: tokenizer

Inputs:
- Arbitrary bytes.
- Invalid UTF-8.
- Special-token-like substrings.
- Very long strings.
- Empty strings.

Invariant:
- No panic.
- Invalid display UTF-8 is handled safely.
- Special-token parsing is controlled by explicit mode.
