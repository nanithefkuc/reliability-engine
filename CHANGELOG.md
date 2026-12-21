# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- `reliability_engine::metric`: added `ingest_partial` with small-`k` insertion
  top-`k` selection (`select_top_small`), partial prefix partitioning
  (`partition_and_sort_prefix`), lazy full-order completion (`ensure_full_order`),
  and chunked `u64` / `u8` mismatch scanning (`visit_mismatches`) in `score_candidate`
  and `certifies_ml`.
- `reliability_engine::chase`: updated `BinaryDecoder` to ingest only the
  needed least-reliable positions, drive `AllSubsets` patterns with bitmask
  trailing-zero Gray schedules when `p <= 63`, and copy precomputed hard `Gf1`
  vectors directly from cache. See [BENCHMARKS.md](BENCHMARKS.md) for updated
  locked measurements.
- `reliability_engine::osd` (`#4`): added an error-bounded `f64` pre-filter
  (live-byte/nibble LUT when leaf budgets warrant it, direct `f64` bit-scan
  otherwise) ahead of exact `f32` `DyadicSum` leaf scoring and pruning,
  restricted integer and `f64` LUT builds to live bytes/nibbles (`h.div_ceil(8)`
  / `h.div_ceil(4)`), shrank DFS `StackFrame` cost tracking, and replaced linear
  lower-bound scans in `lower_bound_ge_best` and `certifies_ml_osd` with `O(1)`
  prefix-sum bounds (`DyadicSum::sub_exact` and non-generic `O(e)` bottom-`d`
  rank intersection helpers with exact fallback). Retained
  `gfm::dense::Ple<Gf256Aes>` (`unit_char2` fast-path) over
  `gfm::bits::Ple::redecompose` pending upstream `nanithefkuc/gfm#74`.
- `reliability_engine::chase` & `reliability_engine::gmd` (`#5`): added
  single-pass partial top-`p` ingest (`QaryObsCache::ingest_partial_prefix`)
  with deferred full coordinate sorting (`ensure_full_order`) for q-ary Chase
  and GMD, and added duplicate-candidate rescoring skips matching the current
  incumbent (or prior failed-Forney word) in `QaryDecoder` and the shared GMD
  decoding loop. See [BENCHMARKS.md](BENCHMARKS.md) for paired native
  measurements.

## [0.1.0] - Unreleased

### Added

- Initial `reliability-engine` Layer-3 crate for reliability-ordered soft-decision
  decoding (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`,
  `#![warn(missing_docs)]`, MSRV `1.93`, edition `2024`).
- Feature matrix: `default = ["std", "simd"]`, `std`, `simd`, `simd512`,
  `parallel` (Rayon batch OSD decoding), and visibility-only `internals`.
- `reliability_engine::error`: `#[non_exhaustive]` `Error` and `DecodeError<E>`
  covering geometry overflow, fallible workspace reservation, lower code errors,
  hard-support infeasibility, empty candidate sets, trial-budget exhaustion, and
  wrapped inner-decoder fatal errors.
- `reliability_engine::search`: shared `TrialDisposition`, `Termination`,
  exact reporting `Score`, and `Limits` (`max_trials`, `min_distance`).
- `reliability_engine::chase`: reusable-workspace `BinaryDecoder` (Gray-code
  `AllSubsets` Chase-II and `Prefixes` schedules `All`/`Even`/`Odd`) and
  `QaryDecoder` (mixed-radix top-symbol odometer) wrapping any
  `linear_code::decode::UniqueDecoder`.
- `reliability_engine::gmd`: binary and q-ary Generalized Minimum Distance
  `Decoder` supporting `Schedule::{ParityMatched, Consecutive}` and
  `Decision::{Likelihood, Forney}` with exact dyadic Forney certification.
- `reliability_engine::osd`: binary Ordered Statistics Decoding `Decoder`
  (`from_generator`, `from_parity_check`, `from_code`) with smaller-rank
  generator/check-side matroid-dual MRB elimination over `gfm::dense::Ple`,
  hard `±INFINITY` support enforcement, LUT-accelerated iterative
  branch-and-bound reprocessing, exact `u64` / 384-bit `DyadicSum` scoring,
  unpacked and LSB-first packed entry points, and batch decoding
  (`decode_batch_into`, `parallel`-gated `decode_batch_par_into`).
- `reliability_engine::internals`: feature-gated route selection, unpruned
  search, MRB snapshot inspection, bit-domain `gfm::bits::Ple` oracle,
  exhaustive binary ML reference, and `dyadic_sum_f32` verification helpers.
