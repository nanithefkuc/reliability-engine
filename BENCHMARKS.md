# Benchmarks

## How to Read These Results
- Host order: `Intel Core i7-12700K (Golden Cove) / Intel Core i5-1135G7 (Willow Cove)` (`-` means not measured).
- Direction: lower `ns/op` is better.
- Geometry & accounting: single-frame operations report per-call median latency using pre-allocated caller workspaces and buffers outside timed iterations; `batch64` processes `64` concatenated `BCH(63, 45)` frames (`4,032` coded bits per call).

## Hosts & Provenance
| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | `v3_gfni_crypto` | Linux 7.2.6 x86_64 | rustc 1.100.1 | `0.1.0` |
| Intel Core i5-1135G7 | Willow Cove | `v4` | Linux 7.2.7 x86_64 | rustc 1.100.1 | `0.1.0` |

## Competitor Comparison
### Binary OSD on `BCH(63, 45)` (`osd::Decoder` vs `rbposd 0.4.0`)
| Order | `reliability-engine (f32)` (`ns/op`) | `reliability-engine (i8)` (`ns/op`) | `rbposd 0.4.0 (f32)` (`ns/op`) |
| ---: | ---: | ---: | ---: |
| 0 | `5233 / 10045` | `5165 / 9854` | `9092 / 18162` |
| 1 | `5552 / 10566` | `5297 / 10071` | `16802 / 27384` |
| 2 | `5596 / 10529` | `5281 / 10058` | `40844 / 67339` |

### Binary Chase-II on `BCH(255, 231)` (`chase::BinaryDecoder` vs `syndrome 0.6.1`)
| Least-Reliable Positions (`p`) | `reliability-engine (f32)` (`ns/op`) | `reliability-engine (i8)` (`ns/op`) | `syndrome 0.6.1 (f32)` (`ns/op`) |
| ---: | ---: | ---: | ---: |
| 4 | `20520 / 36048` | `19288 / 34003` | `16430 / 29016` |
| 6 | `67235 / 118730` | `65463 / 115330` | `58441 / 102060` |

## Binary OSD Single-Frame API (`osd::Decoder::decode_into`)
| Code | Dominance | Order | `i8` (`ns/op`) | `i16` (`ns/op`) | `f32` (`ns/op`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `RM(1, 5) (32, 6, 16)` | Generator | 0 | `1225 / 2364` | `1194 / 2454` | `1314 / 2670` |
| `RM(1, 5) (32, 6, 16)` | Generator | 1 | `1340 / 2625` | `1488 / 2905` | `1435 / 2798` |
| `RM(1, 5) (32, 6, 16)` | Generator | 2 | `1385 / 2747` | `1545 / 3019` | `1515 / 2996` |
| `BCH(63, 45)` | Parity-check | 0 | `5259 / 9835` | `-` | `5423 / 10482` |
| `BCH(63, 45)` | Parity-check | 1 | `5810 / 10828` | `-` | `6482 / 12397` |
| `BCH(63, 45)` | Parity-check | 2 | `7445 / 13955` | `-` | `9502 / 19858` |

## Binary Chase-II & GMD Single-Frame API (`BCH(31, 21)`, `d = 5`)
| Engine | Configuration | Precision | Latency (`ns/op`) |
| --- | --- | --- | ---: |
| Chase-II | `p = 4` | `i8` | `1108 / 1893` |
| Chase-II | `p = 4` | `f32` | `1163 / 2122` |
| Chase-II | `p = 6` | `i8` | `3252 / 5480` |
| Chase-II | `p = 6` | `f32` | `3491 / 6523` |
| GMD | `Likelihood` | `f32` | `465 / 914` |
| GMD | `Forney` | `f32` | `541 / 1024` |

## Q-ary Chase & GMD Single-Frame API (`p = 2, eta = 3`; `GMD d = 5`)
| Code | Chase (`ns/op`) | GMD Likelihood (`ns/op`) | GMD Forney (`ns/op`) |
| --- | ---: | ---: | ---: |
| `RS(7, 3) over GF(8)` | `1552 / 3092` | `638 / 1208` | `546 / 1065` |
| `RS(15, 11) over GF(16)` | `12580 / 25171` | `4412 / 7912` | `3942 / 6973` |

## 64-Frame Batch OSD Under Single-Core Affinity (`BCH(63, 45)`, `i8`, Order `2`)
| Dispatch Mode | Latency (`ns/op`) |
| --- | ---: |
| `serial` | `432880 / 813150` |
| `parallel (1 thread)` | `436120 / 827750` |
| `parallel (2 threads)` | `436300 / 830910` |
| `parallel (4 threads)` | `436730 / 831060` |
| `parallel (8 threads)` | `437070 / 839580` |

## Unstable Cells
None. Across all 3 independent rounds on both hosts, maximum 3-round median spread was `6.23%` in `benches/decode` and `7.43%` in `benches/compare`.

## Caveats & Measurement Details
- Benchmarks ran sequentially on each host under an exclusive CPU lock, single isolated physical core affinity, and disabled ASLR (`setarch -R`). Each row reports the median across 3 independent Criterion rounds (`--warm-up-time 1 --measurement-time 2 --sample-size 30`).
- Competitor parity verification (`cargo test --manifest-path benches/compare/Cargo.toml`: `competitor_parity_gate_passes`) passed on BiAWGN common-random-number frames generated via `wchannel 0.2.0`, confirming output matching against `rbposd 0.4.0` (`ChannelModel::BitFlipProbabilities` + `LegacyCombinationSweep`) and `syndrome 0.6.1` (`BchCode::new(3)` Chase-II).
- No direct permissive Rust competitor crate was found for q-ary Chase/GMD decoding.
- `batch64` parallel (`rayon`) rows executed inside a single pinned physical core to preserve L3 and NUMA isolation, measuring pool dispatch overhead rather than multi-core speedup.
- Runtime dispatch resolved natively to `v3_gfni_crypto` (AVX2 + GFNI/VAES/VPCLMULQDQ) on Intel Core i7-12700K and `v4` (AVX-512F/BW/VL/DQ/VBMI/VBMI2/VNNI/BITALG/VPOPCNTDQ + GFNI/VAES/VPCLMULQDQ) on Intel Core i5-1135G7.
