# AGENTS.md — `reliability-engine`

Crate-local authority for `reliability-engine` (Layer 3 soft-decision decoding
engines: binary & q-ary Chase, binary & q-ary GMD, and binary OSD). Shared
ecosystem rules live in root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`.

## Toolchain, Dependencies & Remote Commands (`U1`, `U5`, `U7`)

- Package: `reliability-engine` (`0.1.0`, MSRV `1.93`, edition `2024`, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, MIT license `U6`).
- SemVer caret dependency floors (`U4`): `fgf = "4.5.0"` (`alloc`), `gfm = "2.2.3"` (`alloc`), `softmetric = "0.1.0"`, `linear-code = "0.2.0"` (`matrix`), optional `rayon` (`parallel`). Dev-only: `wchannel` (`tag = "v0.2.0"`, `U8`), `criterion = "0.8"` (`not(wasm)`). Never add `rand` at runtime or copyleft linkage.
- Remote execution (`U1`, `B2`): run all builds/tests/benchmarks on compute nodes via `just`:
  - `just doctor` — verify toolchain and optional binaries.
  - `just test [ARGS]` / `just test tiers` — run `--all-features` tests or iterate `SIMD_BACKEND={v4,v3,v2,v1,scalar}`.
  - `just validate` — run `lint`, `doc`, `features`, `examples`, and `coverage` (`>= 95%` lines `U7`). Individual checks also support `cross`, `api`, `package`, `publish-dry`.
  - `just bench [ARGS]` / `just bench-compare [ARGS]` — Criterion suites (run under target CPU lock and `ETALE_CORE` pin).

## Feature Matrix

`default = ["std", "simd"]`

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | Yes | Forwards `std` to `fgf`, `gfm`, `softmetric`, `linear-code` |
| `simd` | Yes | Implies `std`; forwards `simd` to lower crates |
| `simd512` | No | Implies `simd`; forwards `simd512` to lower crates |
| `parallel` | No | Implies `std`, enables `dep:rayon` and `osd::Decoder::decode_batch_par_into` |
| `internals` | No | Visibility-only unstable verification/oracle helpers (`K5`) |

## Closed Public Module Set (`A1`, `A2`)

No duplicate root re-exports; `src/lib.rs` and facades own canonical paths:

| Module | Canonical Owned Surface |
| --- | --- |
| `reliability_engine::error` | `Error`, `DecodeError<E>` (both `#[non_exhaustive]`) |
| `reliability_engine::search` | `TrialDisposition`, `Termination`, `Score`, `Limits` |
| `reliability_engine::chase` | `BinaryDecoder`, `BinaryWorkspace`, `BinaryConfig`, `Pattern`, `PrefixStep`, `QaryDecoder`, `QaryWorkspace`, `QaryConfig`, `Report` |
| `reliability_engine::gmd` | `Decoder`, `BinaryWorkspace`, `QaryWorkspace`, `Config`, `Schedule`, `Decision`, `Report` |
| `reliability_engine::osd` | `Decoder` (`from_generator`, `from_parity_check`, `from_code`, `decode_into`, `decode_bits_into`, `decode_batch_into`, *(parallel)* `decode_batch_par_into`), `Config`, `Workspace<L>`, `Report` |
| `reliability_engine::internals` | *(feature `internals`)* `OsdRoute`, `MrbSnapshot`, `osd_decode_with_route`, `osd_decode_unpruned`, `osd_inspect_mrb`, `osd_decode_bits_ple_oracle`, `exhaustive_ml_binary`, `dyadic_sum_f32` |

## Error Classification (`A3`) & Error Table

| Class | Conditions | Mechanism |
| --- | --- | --- |
| `E1` | Sealed `Llr` types (`i8`, `i16`, `f32`), `UniqueDecoder` / `Code<Field = Gf1>` bounds | Compile-time trait bounds |
| `E3` | Wrong `observation`/`out`/`channels`/`workspaces`/`results` lengths; `order > k`; `positions > n`; `retained_symbols < 2` or `> \|F\|`; invalid `min_distance`; `max_erasures > n`; `Forney` paired with `Consecutive` or non-positive/non-finite `threshold`; incompatible workspace geometry/capacity | Contextual `#[track_caller]` panic before mutating outputs |
| `E4` | Overflowing geometry, fallible `try_reserve_exact` failure, code prep failure, infeasible `±INFINITY` support, empty candidate set, trial budget exhaustion, or fatal inner error | `Result<_, error::Error>` or `Result<_, error::DecodeError<E>>` |
| Normal | Endpoints `n == 0`, `k == 0`, `k == n`; dependent/redundant rows; `NonZeroUsize` distance certificates | Valid decoder or `Ok(Report)` |

| Type / Variant | Meaning |
| --- | --- |
| `Error::GeometryOverflow { rows, cols }` | Workspace dimensions or `u64` integer score bound overflows representable capacity |
| `Error::ReserveFailed { bytes }` | `try_reserve_exact` allocation failed |
| `Error::Code(CodeError)` | Lower `linear-code` / `gfm` preparation error |
| `Error::EmptySupport { coordinate }` | Hard `±INFINITY` known-bit constraints admit no codeword (`osd`) |
| `Error::NoCandidate` | Completed bounded search found no support-consistent / Forney-certified codeword (`chase`, `gmd`) |
| `Error::BudgetExhausted { attempted }` | Reached `Limits::max_trials` before search completion or ML certification |
| `DecodeError::Engine(Error)` | Engine-level search, support, budget, or workspace error (`chase`, `gmd`) |
| `DecodeError::Inner(E)` | Wrapped decoder workspace failure or `TrialDisposition::Fatal` decode error |

## Domain Invariants (`U1–U8`, `K1–K5`, `A1–A4`)

- **MRB check-side matroid duality (`osd`):** Active codes (`0 < k < n`) store an independent row basis on the smaller-rank side (`k <= n - k` generator-side, `n - k < k` parity-check-side). Generator-side runs `gfm::dense::Ple<Gf256Aes>` in descending `(known, |llr|)` order; check-side runs `Ple<Gf256Aes>` in reversed order so the dual non-pivot basis yields the exact same `(mrb_cols, lrp_cols, P)` partition without heap allocation during `decode_into`.
- **Exact `u64` / `DyadicSum` discrepancy arithmetic (`K4`):** Internal scoring and pruning never use rounded `f64` or FMA arithmetic. Integer LLRs (`i8`, `i16`) score in exact `u64` representation units; `f32` and q-ary log-likelihoods accumulate in exact 384-bit `DyadicSum` (units of `2^-149`). `Score` intentionally omits `PartialOrd` because distinct exact `f32` sums can round to equal `f64` values.
- **Transactional output contract:** On any `Err` (including `EmptySupport`, `NoCandidate`, `BudgetExhausted`, and fatal inner errors), caller `out` buffers remain untouched; in `decode_batch_into` / `decode_batch_par_into`, failed frames leave their output slice unmodified and record the error in `results[i]`.
- **Zero post-warmup allocations (`A4`):** After `Decoder::workspace` / `binary_workspace` / `qary_workspace` preparation, steady-state `osd`, `chase`, `gmd`, and serial batch decoding allocate zero heap bytes (proven in `tests/zero_alloc.rs`, whose `GlobalAlloc` counter holds the crate's sole `#[allow(unsafe_code)]` per `K1` and `UNSAFE.md`).
- **Kernels & `internals` (`K1–K5`):** `src/lib.rs` enforces `#![forbid(unsafe_code)]`; SIMD dispatch and kernels reside strictly in lower crates (`K2`); `internals` is visibility-only (`K5`). Privacy (`U2–U3`) and benchmark hygiene (`B1–B5`) forbid hostnames, internal workspace metadata, local planning notes, or timing prose outside `BENCHMARKS.md`.
