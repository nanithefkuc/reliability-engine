# Benchmarks

## How to Read These Results
- Host order: `Intel Core i7-12700K (Golden Cove) / Intel Core i5-1135G7 (Willow Cove)` (`-` means not measured).
- Direction: lower `ns/op` is better.
- Geometry & accounting: single-frame operations report per-call median latency using pre-allocated caller workspaces and buffers outside timed iterations; `batch64` processes `64` concatenated `BCH(63, 45)` frames (`4,032` coded bits per call).

## Hosts & Provenance
| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | `v3_gfni_crypto` | Linux 7.2.6 x86_64 | rustc 1.100.1 | `v0` (`#4`, `#5`, unreleased) |
| Intel Core i5-1135G7 | Willow Cove | `v4` | Linux 7.2.7 x86_64 | rustc 1.100.1 | `v0` (`#4`, `#5`, unreleased) |

## Competitor Comparison
### Binary OSD on `BCH(63, 45)` (`osd::Decoder` vs `rbposd 0.4.0`)
| Order | `reliability-engine (f32)` (`ns/op`) | `reliability-engine (i8)` (`ns/op`) | `rbposd 0.4.0 (f32)` (`ns/op`) |
| ---: | ---: | ---: | ---: |
| 0 | `5292 / 10120` | `5197 / 10232` | `8587 / 18669` |
| 1 | `5767 / 10901` | `5302 / 10374` | `14527† / 27047‡` |
| 2 | `5723 / 10920` | `5315 / 10435` | `37834 / 65604` |

### Binary Chase-II on `BCH(255, 231)` (`chase::BinaryDecoder` vs `syndrome 0.6.1`)
| Least-Reliable Positions (`p`) | `reliability-engine (f32)` (`ns/op`) | `reliability-engine (i8)` (`ns/op`) | `syndrome 0.6.1 (f32)` (`ns/op`) |
| ---: | ---: | ---: | ---: |
| 4 | `14757 / 26087` | `15493 / 26288` | `16991 / 28665` |
| 6 | `54858 / 99886` | `58384 / 100720` | `56406 / 100780` |

## Binary OSD Single-Frame API (`osd::Decoder::decode_into`)
| Code | Dominance | Order | `i8` (`ns/op`) | `i16` (`ns/op`) | `f32` (`ns/op`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `RM(1, 5) (32, 6, 16)` | Generator | 0 | `1272 / 2402` | `1282 / 2407` | `1307 / 2522` |
| `RM(1, 5) (32, 6, 16)` | Generator | 1 | `1400 / 2617` | `1520 / 2803` | `1435 / 2793` |
| `RM(1, 5) (32, 6, 16)` | Generator | 2 | `1431 / 2706` | `1561 / 2906` | `1507 / 2906` |
| `BCH(63, 45)` | Parity-check | 0 | `5157 / 9989` | `-` | `5335 / 10320` |
| `BCH(63, 45)` | Parity-check | 1 | `5653 / 11046` | `-` | `6358 / 12161` |
| `BCH(63, 45)` | Parity-check | 2 | `7074 / 13857` | `-` | `9154 / 20540` |

## Binary Chase-II & GMD Single-Frame API (`BCH(31, 21)`, `d = 5`)
| Engine | Configuration | Precision | Latency (`ns/op`) |
| --- | --- | --- | ---: |
| Chase-II | `p = 4` | `i8` | `513 / 1000` |
| Chase-II | `p = 4` | `f32` | `539 / 1061` |
| Chase-II | `p = 6` | `i8` | `1733 / 3460` |
| Chase-II | `p = 6` | `f32` | `2002 / 3961` |
| GMD | `Likelihood` | `f32` | `380 / 777` |
| GMD | `Forney` | `f32` | `458 / 907` |

## Q-ary Chase & GMD Single-Frame API (`p = 2, eta = 3`; `GMD d = 5`)
| Code | Chase (`ns/op`) | GMD Likelihood (`ns/op`) | GMD Forney (`ns/op`) |
| --- | ---: | ---: | ---: |
| `RS(7, 3) over GF(8)` | `1464 / 2837` | `630 / 1167` | `534 / 971` |
| `RS(15, 11) over GF(16)` | `12434 / 24902` | `4389 / 7952` | `3884 / 6847` |

## 64-Frame Batch OSD Under Single-Core Affinity (`BCH(63, 45)`, `i8`, Order `2`)
| Dispatch Mode | Latency (`ns/op`) |
| --- | ---: |
| `serial` | `414290 / 814440§` |
| `parallel (1 thread)` | `426640 / 937530` |
| `parallel (2 threads)` | `433650 / 940720` |
| `parallel (4 threads)` | `433470 / 945060` |
| `parallel (8 threads)` | `438250 / 950850` |

## Unstable Cells
| Table | Cell | Host | Round Medians (`ns/op`) | Spread | Note |
| --- | --- | --- | --- | ---: | --- |
| Competitor Comparison | `Binary OSD on BCH(63, 45) (Order 1, rbposd 0.4.0 f32)`† | Intel Core i7-12700K | `14120, 15613, 14527` | `10.28%` | Slightly exceeds 10% threshold on round 2; table reports locked 3-round median `14527`. |
| Competitor Comparison | `Binary OSD on BCH(63, 45) (Order 1, rbposd 0.4.0 f32)`‡ | Intel Core i5-1135G7 | `27047, 26406, 29215` | `10.39%` | Slightly exceeds 10% threshold on round 3; table reports locked 3-round median `27047`. |
| 64-Frame Batch OSD | `serial`§ | Intel Core i5-1135G7 | `799400, 950700, 814440` | `18.58%` | Single-round outlier on round 2; table reports locked 3-round median `814440`. |

All binary Chase-II and GMD rows across both hosts had `<= 2.36%` 3-round spread (`<= 2.36%` on `BCH(255, 231)` on Intel Core i7-12700K and `<= 0.29%` on Intel Core i5-1135G7).

## Caveats & Measurement Details
- Benchmarks ran sequentially on each host under an exclusive CPU lock, single isolated physical core affinity, and disabled ASLR (`setarch -R`). Each row reports the median across 3 independent Criterion rounds (`--warm-up-time 1 --measurement-time 2 --sample-size 30`).
- In the same-session paired `benches/compare` run on Intel Core i7-12700K, all `BCH(255, 231)` Chase-II rows—including the unchanged `syndrome 0.6.1 (f32)` control (`+12.09%` at `p = 4` and `+6.56%` at `p = 6`)—shifted upward together relative to the unmodified `v0` binary (`src/chase/binary.rs` was not modified); on Intel Core i5-1135G7, the corresponding rows stayed flat or slightly lower (`-0.43%` to `-4.17%`).
- Competitor parity verification (`cargo test --manifest-path benches/compare/Cargo.toml`: `competitor_parity_gate_passes`) passed on BiAWGN common-random-number frames generated via `wchannel 0.2.0`, confirming output matching against `rbposd 0.4.0` (`ChannelModel::BitFlipProbabilities` + `LegacyCombinationSweep`) and `syndrome 0.6.1` (`BchCode::new(3)` Chase-II).
- No direct permissive Rust competitor crate was found for q-ary Chase/GMD decoding.
- `batch64` parallel (`rayon`) rows executed inside a single pinned physical core to preserve L3 and NUMA isolation, measuring pool dispatch overhead rather than multi-core speedup.
- Runtime dispatch resolved natively to `v3_gfni_crypto` (AVX2 + GFNI/VAES/VPCLMULQDQ) on Intel Core i7-12700K and `v4` (AVX-512F/BW/VL/DQ/VBMI/VBMI2/VNNI/BITALG/VPOPCNTDQ + GFNI/VAES/VPCLMULQDQ) on Intel Core i5-1135G7.
