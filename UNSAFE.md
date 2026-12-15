# `reliability-engine` Unsafe Residue Ledger

The `reliability-engine` library target (`src/lib.rs`) carries
`#![forbid(unsafe_code)]` and contains **zero** `unsafe` code. The benchmark
targets (`benches/decode.rs`, `benches/compare/`) also contain zero `unsafe`
code.

The sole `unsafe` residue in this repository lives in the isolated
counting-allocator test harness used to prove steady-state zero-allocation
guarantees (`RULES.md` `A4`, `K1`). Every `unsafe` method carries per-item
`#[allow(unsafe_code)]` and an adjacent `SINCE–THUS` safety proof:

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: counting `GlobalAlloc` implementation (`alloc`, `dealloc`, `alloc_zeroed`, `realloc`) | Trait-mandated `GlobalAlloc` test-only allocation counter proving zero steady-state heap allocations for OSD, binary/q-ary Chase, binary/q-ary GMD, and serial batch decoding. Delegates unchanged layouts and pointers directly to `std::alloc::System` with per-item `SINCE–THUS` proofs. |

`MIRI` is empty for the library target because `src/` owns zero `unsafe`.
