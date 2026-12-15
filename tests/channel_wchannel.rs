#![allow(dead_code)]
mod common;

use common::{BinaryBoundedDecoder, FixtureError};
use core::num::NonZeroUsize;
use fgf::Elem;
use fgf::ops::bits::bytes_for;
use gfm::bits::BitMatrix;
use linear_code::code::{Code, Dimension, Encoder, Gf1, Membership};
use linear_code::matrix::{BinaryCode, word_to_packed_into};
use reliability_engine::chase::{BinaryConfig, BinaryDecoder};
use reliability_engine::error::{DecodeError, Error};
use reliability_engine::gmd::{Config as GmdConfig, Decoder as GmdDecoder, Schedule};
use reliability_engine::osd::{Config as OsdConfig, Decoder as OsdDecoder};
use reliability_engine::search::{Limits, TrialDisposition};
use softmetric::channel::{awgn_llr_into, bec_llr, bsc_llr};
use softmetric::ops::hard_into;
use softmetric::quantize::{I8_SCALE, I16_SCALE, UniformQuantizer};
use wchannel::InitialState;
use wchannel::binary::{BitChannel, BitLink, Bits, ErasureUnit};
use wchannel::observation::BiAwgn;
use wchannel::rng::{FrameAddress, Seed};

#[cfg(feature = "internals")]
use reliability_engine::internals::exhaustive_ml_binary;

fn classify_fixture(err: &FixtureError) -> TrialDisposition {
    match err {
        FixtureError::Undecodable => TrialDisposition::Miss,
        FixtureError::AllocationFailed => TrialDisposition::Fatal,
    }
}

fn ehamming8_4_generator() -> BitMatrix {
    let mut g = BitMatrix::zeros(4, 8).expect("4x8");
    let p = [[1u8, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    for (r, row) in p.iter().enumerate() {
        g.set(r, r, true);
        let mut w = 1u8;
        for (c, &bit) in row.iter().enumerate() {
            if bit != 0 {
                g.set(r, 4 + c, true);
                w += 1;
            }
        }
        if w % 2 == 1 {
            g.set(r, 7, true);
        }
    }
    g
}

fn rm1_4_generator() -> BitMatrix {
    let mut g = BitMatrix::zeros(5, 16).expect("5x16");
    for c in 0..16usize {
        g.set(0, c, true);
        for bit in 0..4usize {
            if (c >> bit) & 1 != 0 {
                g.set(bit + 1, c, true);
            }
        }
    }
    g
}

fn golay24_12_generator() -> BitMatrix {
    const S: [usize; 6] = [0, 1, 3, 4, 5, 9];
    let mut g = BitMatrix::zeros(12, 24).expect("12x24");
    for r in 0..12 {
        g.set(r, r, true);
    }
    for r in 0..11 {
        for &offset in &S {
            g.set(r, 12 + (r + offset) % 11, true);
        }
        g.set(r, 23, true);
    }
    for c in 0..11 {
        g.set(11, 12 + c, true);
    }
    g
}

fn msg_from_index(idx: usize, k: usize) -> Vec<Elem<Gf1>> {
    (0..k)
        .map(|b| {
            if (idx >> b) & 1 != 0 {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            }
        })
        .collect()
}

fn word_to_unpacked_bits(word: &[Elem<Gf1>], out: &mut [u8]) {
    for (dst, &sym) in out.iter_mut().zip(word) {
        *dst = u8::from(!sym.is_zero());
    }
}

#[test]
fn crn_repeatability_biawgn_and_bitchannel() {
    let g = ehamming8_4_generator();
    let code = BinaryCode::from_generator(g.clone()).expect("code");
    let info = code.default_information_set();
    let enc = code.systematic(&info).expect("sys");
    let mut enc_ws = enc.encoder_workspace().expect("enc ws");
    let bounded = BinaryBoundedDecoder::from_generator(g.clone());

    let d4 = NonZeroUsize::new(4).expect("nz");
    let lim4 = Limits::unbounded().with_min_distance(d4);
    let osd2 = OsdDecoder::from_generator(g, OsdConfig::new(2).with_limits(lim4)).expect("osd2");
    let chase = BinaryDecoder::new(
        &bounded,
        BinaryConfig::chase_ii(3).with_limits(lim4),
        classify_fixture,
    );
    let sched4 = Schedule::ParityMatched {
        min_distance: d4,
        include_zero: true,
    };
    let gmd = GmdDecoder::new(&bounded, GmdConfig::new(sched4), classify_fixture);

    type SweepRow = (Vec<Elem<Gf1>>, u64, Vec<Elem<Gf1>>, Vec<Elem<Gf1>>);
    let seed = Seed::new(0xE7A1_E001);
    let mut run_sweep = || -> Vec<SweepRow> {
        let mut ws_osd = osd2.workspace::<f32>().expect("ws osd");
        let mut ws_chase = chase.workspace::<f32>().expect("ws chase");
        let mut ws_gmd = gmd.binary_workspace::<f32>().expect("ws gmd");
        let mut tx = [Elem::<Gf1>::ZERO; 8];
        let mut tx_bits = [0u8; 8];
        let mut rx = [0.0f32; 8];
        let mut llrs = [0.0f32; 8];
        let mut results = Vec::with_capacity(32);

        for frame in 0..32u64 {
            let msg = msg_from_index(usize::try_from(frame).expect("fits"), 4);
            enc.encode_into(&msg, &mut tx, &mut enc_ws).expect("encode");
            word_to_unpacked_bits(&tx, &mut tx_bits);

            let key = seed.frame(FrameAddress { link: 1, frame });
            let mut biawgn = BiAwgn::from_eb_n0_db(key, 2.0, 0.5).expect("biawgn");
            biawgn
                .apply_into(Bits::unpacked(&tx_bits), &mut rx)
                .expect("apply");
            awgn_llr_into(&rx, biawgn.variance(), &mut llrs);

            let mut out_o = [Elem::<Gf1>::ZERO; 8];
            let rep_o = osd2
                .decode_into(&llrs, &mut out_o, &mut ws_osd)
                .expect("osd ok");
            let mut out_c = [Elem::<Gf1>::ZERO; 8];
            let _ = chase.decode_into(&llrs, &mut out_c, &mut ws_chase);
            let mut out_g = [Elem::<Gf1>::ZERO; 8];
            let _ = gmd.decode_binary_into(&llrs, &mut out_g, &mut ws_gmd);

            results.push((
                out_o.to_vec(),
                rep_o.score.as_f64().to_bits(),
                out_c.to_vec(),
                out_g.to_vec(),
            ));
        }
        results
    };

    let first = run_sweep();
    let second = run_sweep();
    assert_eq!(first, second);

    // Discrete wchannel::binary::BitChannel + Bits::lsb + softmetric::{bsc_llr, bec_llr}.
    type DiscreteRow = (Vec<u8>, Vec<bool>, Vec<Elem<Gf1>>);
    let model = BitChannel::memoryless(0.03, 0.12).expect("valid bit channel");
    let mut run_discrete = || -> Vec<DiscreteRow> {
        let mut link = BitLink::new(
            model.clone(),
            seed.stream(9),
            InitialState::Zero,
            ErasureUnit::Bit,
        )
        .expect("bit link");
        let mut ws_osd = osd2.workspace::<f32>().expect("ws osd");
        let mut tx = [Elem::<Gf1>::ZERO; 8];
        let mut tx_packed = [0u8; bytes_for(8)];
        let mut rx_packed = [0u8; bytes_for(8)];
        let mut erased = [false; 8];
        let mut llrs = [0.0f32; 8];
        let mut out_records = Vec::with_capacity(24);

        for frame in 0..24usize {
            let msg = msg_from_index(frame, 4);
            enc.encode_into(&msg, &mut tx, &mut enc_ws).expect("encode");
            word_to_packed_into(&tx, &mut tx_packed);
            let _counts = link
                .apply_into(Bits::lsb(&tx_packed, 8), &mut rx_packed, &mut erased)
                .expect("bit channel");
            for (i, (slot, &is_erased)) in llrs.iter_mut().zip(&erased).enumerate() {
                *slot = if is_erased {
                    bec_llr(None)
                } else {
                    let rx_one = (rx_packed[i / 8] >> (i % 8)) & 1 != 0;
                    bsc_llr(rx_one, 0.03)
                };
            }
            let mut decoded = [Elem::<Gf1>::ZERO; 8];
            let _ = osd2
                .decode_into(&llrs, &mut decoded, &mut ws_osd)
                .expect("osd ok");
            out_records.push((rx_packed.to_vec(), erased.to_vec(), decoded.to_vec()));
        }
        out_records
    };

    assert_eq!(run_discrete(), run_discrete());
}

#[derive(Default)]
struct SweepStats {
    fer_hard: usize,
    fer_osd0: usize,
    fer_osd1: usize,
    fer_osd2: usize,
    fer_osd5: usize,
    fer_gmd: usize,
    fer_chase: usize,
    #[cfg(feature = "internals")]
    fer_ml: usize,
}

fn simulate_rm1_4(eb_n0_db: f64, frames: usize, seed: Seed) -> SweepStats {
    let g = rm1_4_generator();
    let code = BinaryCode::from_generator(g.clone()).expect("code");
    assert_eq!(code.length(), 16);
    assert_eq!(code.dimension(), 5);
    let mut code_ws = code.membership_workspace().expect("code ws");
    let enc = code
        .systematic(&code.default_information_set())
        .expect("systematic");
    let mut enc_ws = enc.encoder_workspace().expect("enc ws");
    let bounded = BinaryBoundedDecoder::from_generator(g.clone());
    assert_eq!(bounded.min_distance(), 8);

    let d8 = NonZeroUsize::new(8).expect("nz");
    let lim8 = Limits::unbounded().with_min_distance(d8);
    let osd0 = OsdDecoder::from_generator(g.clone(), OsdConfig::new(0)).expect("osd0");
    let osd1 = OsdDecoder::from_generator(g.clone(), OsdConfig::new(1)).expect("osd1");
    let osd2 = OsdDecoder::from_generator(g.clone(), OsdConfig::new(2)).expect("osd2");
    let cfg5 = OsdConfig::new(5).with_limits(lim8);
    let osd5 = OsdDecoder::from_generator(g.clone(), cfg5).expect("osd5");

    let gmd_sched = Schedule::ParityMatched {
        min_distance: d8,
        include_zero: true,
    };
    let gmd = GmdDecoder::new(&bounded, GmdConfig::new(gmd_sched), classify_fixture);
    let chase = BinaryDecoder::new(
        &bounded,
        BinaryConfig::chase_ii(4).with_limits(lim8),
        classify_fixture,
    );

    let mut ws0 = osd0.workspace::<f32>().expect("ws0");
    let mut ws1 = osd1.workspace::<f32>().expect("ws1");
    let mut ws2 = osd2.workspace::<f32>().expect("ws2");
    let mut ws5 = osd5.workspace::<f32>().expect("ws5");
    let mut ws_gmd = gmd.binary_workspace::<f32>().expect("ws gmd");
    let mut ws_chase = chase.workspace::<f32>().expect("ws chase");

    let mut tx = [Elem::<Gf1>::ZERO; 16];
    let mut tx_bits = [0u8; 16];
    let mut rx = [0.0f32; 16];
    let mut llrs = [0.0f32; 16];
    let mut hard_bits = [0u8; 16];
    let mut out0 = [Elem::<Gf1>::ZERO; 16];
    let mut out1 = [Elem::<Gf1>::ZERO; 16];
    let mut out2 = [Elem::<Gf1>::ZERO; 16];
    let mut out5 = [Elem::<Gf1>::ZERO; 16];
    let mut out_g = [Elem::<Gf1>::ZERO; 16];
    let mut out_c = [Elem::<Gf1>::ZERO; 16];
    #[cfg(feature = "internals")]
    let mut out_ml = [Elem::<Gf1>::ZERO; 16];

    let mut stats = SweepStats::default();
    let rate = 5.0 / 16.0;

    for frame in 0..frames {
        let msg = msg_from_index(frame, 5);
        enc.encode_into(&msg, &mut tx, &mut enc_ws).expect("encode");
        word_to_unpacked_bits(&tx, &mut tx_bits);

        let key = seed.frame(FrameAddress {
            link: 2,
            frame: u64::try_from(frame).expect("fits u64"),
        });
        let mut ch = BiAwgn::from_eb_n0_db(key, eb_n0_db, rate).expect("biawgn");
        ch.apply_into(Bits::unpacked(&tx_bits), &mut rx)
            .expect("apply");
        awgn_llr_into(&rx, ch.variance(), &mut llrs);

        hard_into(&llrs, &mut hard_bits);
        if hard_bits != tx_bits {
            stats.fer_hard += 1;
        }

        let r0 = osd0.decode_into(&llrs, &mut out0, &mut ws0).expect("osd0");
        let r1 = osd1.decode_into(&llrs, &mut out1, &mut ws1).expect("osd1");
        let r2 = osd2.decode_into(&llrs, &mut out2, &mut ws2).expect("osd2");
        let r5 = osd5.decode_into(&llrs, &mut out5, &mut ws5).expect("osd5");
        assert!(code.contains(&out0, &mut code_ws).expect("cw0"));
        assert!(code.contains(&out1, &mut code_ws).expect("cw1"));
        assert!(code.contains(&out2, &mut code_ws).expect("cw2"));
        assert!(code.contains(&out5, &mut code_ws).expect("cw5"));
        assert!(r0.score.as_f64() >= r1.score.as_f64());
        assert!(r1.score.as_f64() >= r2.score.as_f64());
        assert!(r2.score.as_f64() >= r5.score.as_f64());

        if out0 != tx {
            stats.fer_osd0 += 1;
        }
        if out1 != tx {
            stats.fer_osd1 += 1;
        }
        if out2 != tx {
            stats.fer_osd2 += 1;
        }
        if out5 != tx {
            stats.fer_osd5 += 1;
        }

        #[cfg(feature = "internals")]
        {
            let (_, ml_score) = exhaustive_ml_binary(&g, &llrs, &mut out_ml).expect("ml");
            assert_eq!(r5.score.as_f64().to_bits(), ml_score.as_f64().to_bits());
            if out_ml != tx {
                stats.fer_ml += 1;
            }
        }

        match gmd.decode_binary_into(&llrs, &mut out_g, &mut ws_gmd) {
            Ok(rg) => {
                assert!(code.contains(&out_g, &mut code_ws).expect("cwg"));
                if rg.certified_ml {
                    assert_eq!(rg.score.as_f64().to_bits(), r5.score.as_f64().to_bits());
                }
                if out_g != tx {
                    stats.fer_gmd += 1;
                }
            }
            Err(DecodeError::Engine(Error::NoCandidate)) => stats.fer_gmd += 1,
            Err(other) => panic!("unexpected gmd error: {other:?}"),
        }

        match chase.decode_into(&llrs, &mut out_c, &mut ws_chase) {
            Ok(rc) => {
                assert!(code.contains(&out_c, &mut code_ws).expect("cwc"));
                if rc.certified_ml {
                    assert_eq!(rc.score.as_f64().to_bits(), r5.score.as_f64().to_bits());
                }
                if out_c != tx {
                    stats.fer_chase += 1;
                }
            }
            Err(DecodeError::Engine(Error::NoCandidate)) => stats.fer_chase += 1,
            Err(other) => panic!("unexpected chase error: {other:?}"),
        }
    }

    stats
}

#[test]
fn fer_monotonicity_across_osd_orders_and_engines_rm1_4() {
    let seed = Seed::new(0x524D_3134_0001);
    let low = simulate_rm1_4(1.5, 500, seed);
    let high = simulate_rm1_4(4.5, 400, seed);

    assert!(low.fer_hard > low.fer_osd0);
    assert!(low.fer_osd0 >= low.fer_osd1);
    assert!(low.fer_osd1 >= low.fer_osd2);
    assert!(low.fer_osd2 >= low.fer_osd5);
    assert!(low.fer_hard > low.fer_gmd);
    assert!(low.fer_hard > low.fer_chase);
    assert!(low.fer_gmd >= low.fer_osd5);
    assert!(low.fer_chase >= low.fer_osd5);

    #[cfg(feature = "internals")]
    {
        assert_eq!(low.fer_osd5, low.fer_ml);
        assert_eq!(high.fer_osd5, high.fer_ml);
    }

    // Higher Eb/N0 yields strictly lower frame errors across soft decoders.
    assert!(high.fer_osd2 < low.fer_osd2);
    assert!(high.fer_gmd < low.fer_gmd);
    assert!(high.fer_chase < low.fer_chase);
}

#[test]
fn ehamming_and_golay_quantized_i8_i16_sweep() {
    let seed = Seed::new(0x474F_4C41_5924);

    // 1. eHamming(8,4) with UniformQuantizer<i8> and UniformQuantizer<i16>.
    let g8 = ehamming8_4_generator();
    let code8 = BinaryCode::from_generator(g8.clone()).expect("code8");
    let enc8 = code8
        .systematic(&code8.default_information_set())
        .expect("sys8");
    let mut enc8_ws = enc8.encoder_workspace().expect("enc8 ws");
    let d4 = NonZeroUsize::new(4).expect("nz");
    let lim4 = Limits::unbounded().with_min_distance(d4);
    let osd0 = OsdDecoder::from_generator(g8.clone(), OsdConfig::new(0)).expect("osd0");
    let osd1 = OsdDecoder::from_generator(g8.clone(), OsdConfig::new(1)).expect("osd1");
    let osd2 = OsdDecoder::from_generator(g8.clone(), OsdConfig::new(2)).expect("osd2");
    let cfg4 = OsdConfig::new(4).with_limits(lim4);
    let osd4 = OsdDecoder::from_generator(g8.clone(), cfg4).expect("osd4");

    let q8 = UniformQuantizer::<i8>::new(I8_SCALE);
    let q16 = UniformQuantizer::<i16>::new(I16_SCALE);
    let mut ws0_i8 = osd0.workspace::<i8>().expect("ws0");
    let mut ws1_i8 = osd1.workspace::<i8>().expect("ws1");
    let mut ws2_i8 = osd2.workspace::<i8>().expect("ws2");
    let mut ws4_i8 = osd4.workspace::<i8>().expect("ws4");
    let mut ws4_i16 = osd4.workspace::<i16>().expect("ws4_16");

    let mut fer_hard = 0usize;
    let mut fer_o0 = 0usize;
    let mut fer_o1 = 0usize;
    let mut fer_o2 = 0usize;
    let mut fer_o4 = 0usize;

    let mut tx = [Elem::<Gf1>::ZERO; 8];
    let mut tx_bits = [0u8; 8];
    let mut rx = [0.0f32; 8];
    let mut llr_f32 = [0.0f32; 8];
    let mut llr_i8 = [0i8; 8];
    let mut llr_i16 = [0i16; 8];
    let mut hard = [0u8; 8];
    let mut out0 = [Elem::<Gf1>::ZERO; 8];
    let mut out1 = [Elem::<Gf1>::ZERO; 8];
    let mut out2 = [Elem::<Gf1>::ZERO; 8];
    let mut out4 = [Elem::<Gf1>::ZERO; 8];
    let mut out4_16 = [Elem::<Gf1>::ZERO; 8];
    #[cfg(feature = "internals")]
    let mut out_ml = [Elem::<Gf1>::ZERO; 8];

    for frame in 0..300usize {
        let msg = msg_from_index(frame, 4);
        enc8.encode_into(&msg, &mut tx, &mut enc8_ws).expect("enc");
        word_to_unpacked_bits(&tx, &mut tx_bits);
        let key = seed.frame(FrameAddress {
            link: 3,
            frame: u64::try_from(frame).expect("fits"),
        });
        let mut ch = BiAwgn::from_eb_n0_db(key, 1.5, 0.5).expect("biawgn");
        ch.apply_into(Bits::unpacked(&tx_bits), &mut rx)
            .expect("apply");
        awgn_llr_into(&rx, ch.variance(), &mut llr_f32);
        q8.quantize_into(&llr_f32, &mut llr_i8);
        q16.quantize_into(&llr_f32, &mut llr_i16);

        hard_into(&llr_i8, &mut hard);
        if hard != tx_bits {
            fer_hard += 1;
        }
        let r0 = osd0
            .decode_into(&llr_i8, &mut out0, &mut ws0_i8)
            .expect("o0");
        let r1 = osd1
            .decode_into(&llr_i8, &mut out1, &mut ws1_i8)
            .expect("o1");
        let r2 = osd2
            .decode_into(&llr_i8, &mut out2, &mut ws2_i8)
            .expect("o2");
        let r4 = osd4
            .decode_into(&llr_i8, &mut out4, &mut ws4_i8)
            .expect("o4");
        let r4_16 = osd4
            .decode_into(&llr_i16, &mut out4_16, &mut ws4_i16)
            .expect("o4_16");
        assert!(r4_16.certified_ml);

        assert!(r0.score.as_f64() >= r1.score.as_f64());
        assert!(r1.score.as_f64() >= r2.score.as_f64());
        assert!(r2.score.as_f64() >= r4.score.as_f64());

        if out0 != tx {
            fer_o0 += 1;
        }
        if out1 != tx {
            fer_o1 += 1;
        }
        if out2 != tx {
            fer_o2 += 1;
        }
        if out4 != tx {
            fer_o4 += 1;
        }

        #[cfg(feature = "internals")]
        {
            let (_, ml8) = exhaustive_ml_binary(&g8, &llr_i8, &mut out_ml).expect("ml8");
            assert_eq!(r4.score, ml8);
            let (_, ml16) = exhaustive_ml_binary(&g8, &llr_i16, &mut out_ml).expect("ml16");
            assert_eq!(r4_16.score, ml16);
        }
    }

    assert!(fer_hard > fer_o0);
    assert!(fer_o0 >= fer_o1);
    assert!(fer_o1 >= fer_o2);
    assert!(fer_o2 >= fer_o4);

    // 2. Golay(24, 12) (d = 8, k = 12) bounded decoder + OSD-0..2 over BiAwgn.
    let g24 = golay24_12_generator();
    let bounded24 = BinaryBoundedDecoder::from_generator(g24.clone());
    assert_eq!(bounded24.min_distance(), 8);
    let osd24_0 = OsdDecoder::from_generator(g24.clone(), OsdConfig::new(0)).expect("o0");
    let osd24_1 = OsdDecoder::from_generator(g24.clone(), OsdConfig::new(1)).expect("o1");
    let osd24_2 = OsdDecoder::from_generator(g24, OsdConfig::new(2)).expect("o2");
    let mut w24_0 = osd24_0.workspace::<f32>().expect("w0");
    let mut w24_1 = osd24_1.workspace::<f32>().expect("w1");
    let mut w24_2 = osd24_2.workspace::<f32>().expect("w2");

    let d8 = NonZeroUsize::new(8).expect("nz");
    let chase24 = BinaryDecoder::new(
        &bounded24,
        BinaryConfig::chase_ii(3).with_limits(Limits::unbounded().with_min_distance(d8)),
        classify_fixture,
    );
    let mut w24_c = chase24.workspace::<f32>().expect("wc");

    let tx24 = bounded24.codewords()[33].clone();
    let mut tx24_bits = [0u8; 24];
    word_to_unpacked_bits(&tx24, &mut tx24_bits);
    let mut rx24 = [0.0f32; 24];
    let mut llr24 = [0.0f32; 24];
    let mut h24 = [0u8; 24];
    let mut o24_0 = [Elem::<Gf1>::ZERO; 24];
    let mut o24_1 = [Elem::<Gf1>::ZERO; 24];
    let mut o24_2 = [Elem::<Gf1>::ZERO; 24];
    let mut o24_c = [Elem::<Gf1>::ZERO; 24];
    let mut g24_hard_err = 0usize;
    let mut g24_o2_err = 0usize;
    let mut g24_c_err = 0usize;

    for frame in 0..120u64 {
        let key = seed.frame(FrameAddress { link: 4, frame });
        let mut ch = BiAwgn::from_eb_n0_db(key, 2.5, 0.5).expect("biawgn");
        ch.apply_into(Bits::unpacked(&tx24_bits), &mut rx24)
            .expect("apply");
        awgn_llr_into(&rx24, ch.variance(), &mut llr24);
        hard_into(&llr24, &mut h24);
        if h24 != tx24_bits {
            g24_hard_err += 1;
        }
        let r0 = osd24_0
            .decode_into(&llr24, &mut o24_0, &mut w24_0)
            .expect("o0");
        let r1 = osd24_1
            .decode_into(&llr24, &mut o24_1, &mut w24_1)
            .expect("o1");
        let r2 = osd24_2
            .decode_into(&llr24, &mut o24_2, &mut w24_2)
            .expect("o2");
        assert!(r0.score.as_f64() >= r1.score.as_f64());
        assert!(r1.score.as_f64() >= r2.score.as_f64());
        if *tx24 != o24_2 {
            g24_o2_err += 1;
        }
        match chase24.decode_into(&llr24, &mut o24_c, &mut w24_c) {
            Ok(_) => {
                if *tx24 != o24_c {
                    g24_c_err += 1;
                }
            }
            Err(DecodeError::Engine(Error::NoCandidate)) => g24_c_err += 1,
            Err(other) => panic!("unexpected golay chase error: {other:?}"),
        }
    }
    assert!(g24_hard_err > g24_o2_err);
    assert!(g24_hard_err > g24_c_err);
}
