# Benchmarks

## How to Read These Results
- Host order: `Intel Core i7-12700K (Golden Cove) / Intel Core i5-1135G7 (Willow Cove)` (`-` means not measured).
- Direction: lower `ns/op` is better.
- Geometry & accounting: single-frame operations report per-call median latency using pre-allocated caller workspaces and buffers outside timed iterations; `batch64` processes `64` concatenated `BCH(63, 45)` frames (`4,032` coded bits per call).

## Hosts & Provenance
| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | `v3_gfni_crypto` | Linux 7.2.6 x86_64 | rustc 1.100.1 | `v0` (unreleased) |
| Intel Core i5-1135G7 | Willow Cove | `v4` | Linux 7.2.7 x86_64 | rustc 1.100.1 | `v0` (unreleased) |

## Competitor Comparison
### Binary OSD on `BCH(63, 45)` (`osd::Decoder` vs `rbposd 0.4.0`)
| Order | `reliability-engine (f32)` (`ns/op`) | `reliability-engine (i8)` (`ns/op`) | `rbposd 0.4.0 (f32)` (`ns/op`) |
| ---: | ---: | ---: | ---: |
| 0 | `5753 / 11612` | `5380 / 11244†` | `9050 / 18138` |
| 1 | `6208 / 10877` | `5505 / 10666` | `17596 / 28487` |
| 2 | `6148 / 11117` | `5493 / 10701` | `41200 / 67420` |

### Binary Chase-II on `BCH(255, 231)` (`chase::BinaryDecoder` vs `syndrome 0.6.1`)
| Least-Reliable Positions (`p`) | `reliability-engine (f32)` (`ns/op`) | `reliability-engine (i8)` (`ns/op`) | `syndrome 0.6.1 (f32)` (`ns/op`) |
| ---: | ---: | ---: | ---: |
| 4 | `13463 / 26179` | `13571 / 26363` | `15070 / 29599` |
| 6 | `51588 / 100390` | `51701 / 101330` | `52807 / 102710` |

## Binary OSD Single-Frame API (`osd::Decoder::decode_into`)
| Code | Dominance | Order | `i8` (`ns/op`) | `i16` (`ns/op`) | `f32` (`ns/op`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `RM(1, 5) (32, 6, 16)` | Generator | 0 | `1323 / 2434` | `1278 / 2514` | `1303 / 2561` |
| `RM(1, 5) (32, 6, 16)` | Generator | 1 | `1427 / 2694` | `1531 / 2947` | `1438 / 2795` |
| `RM(1, 5) (32, 6, 16)` | Generator | 2 | `1474 / 2781` | `1564 / 3045` | `1519 / 2931` |
| `BCH(63, 45)` | Parity-check | 0 | `5463 / 13794` | `-` | `5332 / 13771` |
| `BCH(63, 45)` | Parity-check | 1 | `6413‡ / 15335` | `-` | `8161 / 16714` |
| `BCH(63, 45)` | Parity-check | 2 | `8897 / 17973` | `-` | `12869 / 23677` |

## Binary Chase-II & GMD Single-Frame API (`BCH(31, 21)`, `d = 5`)
| Engine | Configuration | Precision | Latency (`ns/op`) |
| --- | --- | --- | ---: |
| Chase-II | `p = 4` | `i8` | `517 / 1004` |
| Chase-II | `p = 4` | `f32` | `532 / 1038` |
| Chase-II | `p = 6` | `i8` | `1744 / 3410` |
| Chase-II | `p = 6` | `f32` | `1973 / 3949` |
| GMD | `Likelihood` | `f32` | `367 / 758` |
| GMD | `Forney` | `f32` | `446 / 897` |

## Q-ary Chase & GMD Single-Frame API (`p = 2, eta = 3`; `GMD d = 5`)
| Code | Chase (`ns/op`) | GMD Likelihood (`ns/op`) | GMD Forney (`ns/op`) |
| --- | ---: | ---: | ---: |
| `RS(7, 3) over GF(8)` | `1575 / 3066` | `648 / 1184` | `569 / 1025` |
| `RS(15, 11) over GF(16)` | `12616 / 25174` | `4376 / 7924` | `3966 / 6996` |

## 64-Frame Batch OSD Under Single-Core Affinity (`BCH(63, 45)`, `i8`, Order `2`)
| Dispatch Mode | Latency (`ns/op`) |
| --- | ---: |
| `serial` | `508920 / 1056000` |
| `parallel (1 thread)` | `527760 / 1099100` |
| `parallel (2 threads)` | `532270 / 1079800` |
| `parallel (4 threads)` | `535350 / 1080900` |
| `parallel (8 threads)` | `537050 / 1104000` |

## Unstable Cells
| Table | Cell | Host | Round Medians (`ns/op`) | Spread | Note |
| --- | --- | --- | --- | ---: | --- |
| Competitor Comparison | `Binary OSD on BCH(63, 45) (Order 0, reliability-engine i8)`† | Intel Core i5-1135G7 | `11244, 21155, 10372` | `103.96%` | Single-round outlier on round 2; table reports locked 3-round median `11244`. |
| Binary OSD Single-Frame API | `BCH(63, 45) (Parity-check, Order 1, i8)`‡ | Intel Core i7-12700K | `6191, 6816, 6413` | `10.10%` | Slightly exceeds 10% threshold on round 2; table reports locked 3-round median `6413`. |

All binary Chase-II and GMD rows across both hosts had `<= 5.62%` 3-round spread (`<= 0.65%` on `BCH(255, 231)`).

## Caveats & Measurement Details
- Benchmarks ran sequentially on each host under an exclusive CPU lock, single isolated physical core affinity, and disabled ASLR (`setarch -R`). Each row reports the median across 3 independent Criterion rounds (`--warm-up-time 1 --measurement-time 2 --sample-size 30`).
- Competitor parity verification (`cargo test --manifest-path benches/compare/Cargo.toml`: `competitor_parity_gate_passes`) passed on BiAWGN common-random-number frames generated via `wchannel 0.2.0`, confirming output matching against `rbposd 0.4.0` (`ChannelModel::BitFlipProbabilities` + `LegacyCombinationSweep`) and `syndrome 0.6.1` (`BchCode::new(3)` Chase-II).
- No direct permissive Rust competitor crate was found for q-ary Chase/GMD decoding.
- `batch64` parallel (`rayon`) rows executed inside a single pinned physical core to preserve L3 and NUMA isolation, measuring pool dispatch overhead rather than multi-core speedup.
- Runtime dispatch resolved natively to `v3_gfni_crypto` (AVX2 + GFNI/VAES/VPCLMULQDQ) on Intel Core i7-12700K and `v4` (AVX-512F/BW/VL/DQ/VBMI/VBMI2/VNNI/BITALG/VPOPCNTDQ + GFNI/VAES/VPCLMULQDQ) on Intel Core i5-1135G7.
