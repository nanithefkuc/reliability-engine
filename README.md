> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# reliability-engine — Reliability-Ordered Soft-Decision Decoding Engines

Soft-decision reliability-ordered decoding engines for finite-field linear codes:
Chase decoding, Generalized Minimum Distance (GMD) decoding, and binary
Ordered Statistics Decoding (OSD).

`reliability-engine` consumes channel likelihood representations from
[`softmetric`](https://crates.io/crates/softmetric), code and hard-decoder
capability contracts from [`linear-code`](https://crates.io/crates/linear-code),
matrix elimination from [`gfm`](https://crates.io/crates/gfm), and finite-field
arithmetic from [`fgf`](https://crates.io/crates/fgf).

The crate root builds under `#![no_std]` with `alloc`, enforces
`#![forbid(unsafe_code)]`, and enables `#![warn(missing_docs)]`.

## Installation

The minimum supported Rust version is `1.93` (edition `2024`).

```toml
[dependencies]
reliability-engine = "=0.1.0"
fgf = "=4.5.0"
gfm = "=2.2.3"
linear-code = "=0.2.0"
softmetric = "=0.1.0"
```

Setting `default-features = false` selects the `#![no_std]` + `alloc` build.

### Features

`default = ["std", "simd"]`

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | Yes | Enables `std` across `fgf`, `gfm`, `softmetric`, and `linear-code` for runtime CPU detection |
| `simd` | Yes | Implies `std`; enables runtime-dispatched SIMD kernels in dependencies |
| `simd512` | No | Implies `simd`; forwards AVX-512 opt-in to dependencies |
| `parallel` | No | Implies `std`; enables Rayon-backed `osd::Decoder::decode_batch_par_into` |
| `internals` | No | Visibility-only unstable OSD route inspection and oracle verification helpers |

## Modules

Every stable item has one canonical export path across a closed 5-module surface:

| Module | Contents |
| --- | --- |
| `reliability_engine::error` | `Error`, `DecodeError<E>` (`#[non_exhaustive]`) |
| `reliability_engine::search` | `TrialDisposition`, `Termination`, `Score`, `Limits` |
| `reliability_engine::chase` | `BinaryDecoder`, `BinaryWorkspace`, `BinaryConfig`, `Pattern`, `PrefixStep`, `QaryDecoder`, `QaryWorkspace`, `QaryConfig`, `Report` |
| `reliability_engine::gmd` | `Decoder`, `BinaryWorkspace`, `QaryWorkspace`, `Config`, `Schedule`, `Decision`, `Report` |
| `reliability_engine::osd` | `Decoder`, `Config`, `Workspace<L>`, `Report` (with reusable MRB elimination, branch-and-bound pruning, and batch entry points) |
| `reliability_engine::internals` | *(feature `internals`)* `OsdRoute`, `MrbSnapshot`, `osd_decode_with_route`, `osd_decode_unpruned`, `osd_inspect_mrb`, `osd_decode_bits_ple_oracle`, `exhaustive_ml_binary`, `dyadic_sum_f32` |

## Quick Start

```rust
use fgf::Elem;
use gfm::bits::BitMatrix;
use linear_code::code::Gf1;
use reliability_engine::osd::{Config, Decoder};
use reliability_engine::search::{Limits, Score};

// (3, 1) binary repetition code with minimum distance 3.
let mut generator = BitMatrix::zeros(1, 3).unwrap();
generator.set(0, 0, true);
generator.set(0, 1, true);
generator.set(0, 2, true);

let limits = Limits::unbounded().with_min_distance(core::num::NonZeroUsize::new(3).unwrap());
let decoder = Decoder::from_generator(generator, Config::new(1).with_limits(limits)).unwrap();
let mut workspace = decoder.workspace::<i8>().unwrap();

let observation = [10i8, -2, 8];
let mut decoded = [Elem::<Gf1>::ZERO; 3];
let report = decoder
    .decode_into(&observation, &mut decoded, &mut workspace)
    .unwrap();

assert_eq!(decoded, [Elem::<Gf1>::ZERO; 3]);
assert_eq!(report.score, Score::Integer(2));
assert!(report.certified_ml);
```

## Benchmarks

See [`BENCHMARKS.md`](BENCHMARKS.md) for benchmark surfaces, competitor
comparisons, and measurement methodology.

## License

MIT; see [`LICENSE`](LICENSE).
