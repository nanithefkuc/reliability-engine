//! Consumer-fit check exercising `reliability-engine` binary OSD, Chase, and
//! GMD workflows over `linear-code`, `gfm`, `fgf`, and `softmetric` with reusable
//! workspaces and optional `parallel` batch decoding.

use core::fmt;
use core::num::NonZeroUsize;
use fgf::Elem;
use fgf::ops::bits::bytes_for;
use gfm::bits::BitMatrix;
use linear_code::code::{Code, Dimension, Encoder, Gf1, Membership, Symbol};
use linear_code::decode::UniqueDecoder;
use linear_code::matrix::{BinaryCode, packed_to_word};
use reliability_engine::chase::{BinaryConfig, BinaryDecoder, PrefixStep};
use reliability_engine::error::Error as EngineError;
use reliability_engine::gmd::{Config as GmdConfig, Decision, Decoder as GmdDecoder, Schedule};
use reliability_engine::osd::{Config as OsdConfig, Decoder as OsdDecoder};
use reliability_engine::search::{Limits, Score, Termination, TrialDisposition};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HardDecodeError {
    OutOfRadius,
}

impl fmt::Display for HardDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRadius => write!(f, "no codeword within bounded errors-and-erasures radius"),
        }
    }
}

impl core::error::Error for HardDecodeError {}

fn classify_hard_error(err: &HardDecodeError) -> TrialDisposition {
    match err {
        HardDecodeError::OutOfRadius => TrialDisposition::Miss,
    }
}

struct EHammingScratch {
    erased_mask: [bool; 8],
}

/// Custom bounded-distance (`2e + s < 4`) hard decoder over extended Hamming(8, 4).
struct EHammingBoundedDecoder {
    code: BinaryCode,
    codewords: Vec<[Elem<Gf1>; 8]>,
}

impl EHammingBoundedDecoder {
    fn new(generator: BitMatrix) -> Self {
        let code = BinaryCode::from_generator(generator).expect("valid eHamming(8, 4) matrix");
        assert_eq!(code.length(), 8);
        assert_eq!(code.dimension(), 4);
        let g = code.generator().expect("generator available");
        let mut codewords = Vec::with_capacity(16);
        for msg in 0..16usize {
            let mut cw = [Elem::<Gf1>::ZERO; 8];
            for row in 0..4usize {
                if (msg >> row) & 1 != 0 {
                    for (col, slot) in cw.iter_mut().enumerate() {
                        if g.get(row, col) {
                            *slot = if slot.is_zero() {
                                Elem::<Gf1>::ONE
                            } else {
                                Elem::<Gf1>::ZERO
                            };
                        }
                    }
                }
            }
            codewords.push(cw);
        }
        Self { code, codewords }
    }
}

impl UniqueDecoder for EHammingBoundedDecoder {
    type Code = BinaryCode;
    type Workspace = EHammingScratch;
    type Error = HardDecodeError;
    type Report = usize;

    fn code(&self) -> &Self::Code {
        &self.code
    }

    fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        Ok(EHammingScratch {
            erased_mask: [false; 8],
        })
    }

    fn decode_into(
        &self,
        received: &[Symbol<Self::Code>],
        erased: &[usize],
        out: &mut [Symbol<Self::Code>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        assert_eq!(received.len(), 8);
        assert_eq!(out.len(), 8);
        workspace.erased_mask.fill(false);
        for &idx in erased {
            assert!(idx < 8);
            assert!(!workspace.erased_mask[idx]);
            workspace.erased_mask[idx] = true;
        }
        let s = erased.len();
        if s >= 4 {
            return Err(HardDecodeError::OutOfRadius);
        }
        let radius = (3 - s) / 2;
        for cw in &self.codewords {
            let mut errors = 0usize;
            for (i, (&c, &r)) in cw.iter().zip(received).enumerate() {
                if !workspace.erased_mask[i] && c != r {
                    errors += 1;
                }
            }
            if errors <= radius {
                out.copy_from_slice(cw);
                return Ok(errors);
            }
        }
        Err(HardDecodeError::OutOfRadius)
    }
}

fn ehamming8_4_generator() -> BitMatrix {
    let mut g = BitMatrix::zeros(4, 8).expect("4x8 matrix fits");
    let p = [[1u8, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    for (r, p_row) in p.iter().enumerate() {
        g.set(r, r, true);
        let mut weight = 1u8;
        for (c, &bit) in p_row.iter().enumerate() {
            if bit == 1 {
                g.set(r, 4 + c, true);
                weight += 1;
            }
        }
        if weight % 2 == 1 {
            g.set(r, 7, true);
        }
    }
    g
}

fn run_osd_workflow(generator: BitMatrix) {
    let code = BinaryCode::from_generator(generator.clone()).expect("valid code");
    let encoder = code
        .systematic(&code.default_information_set())
        .expect("systematic encoder");
    let mut enc_ws = encoder.encoder_workspace().expect("encoder workspace");
    let mut code_ws = code.membership_workspace().expect("membership workspace");

    let msg_a = [
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
    ];
    let msg_b = [
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ONE,
    ];
    let mut cw_a = [Elem::<Gf1>::ZERO; 8];
    let mut cw_b = [Elem::<Gf1>::ZERO; 8];
    encoder
        .encode_into(&msg_a, &mut cw_a, &mut enc_ws)
        .expect("encode a");
    encoder
        .encode_into(&msg_b, &mut cw_b, &mut enc_ws)
        .expect("encode b");

    let d4 = NonZeroUsize::new(4).expect("nonzero distance");
    let limits = Limits::unbounded().with_min_distance(d4);
    let osd_cfg = OsdConfig::new(2).with_limits(limits);
    let dec = OsdDecoder::from_code(&code, osd_cfg).expect("osd decoder");
    let mut ws_i8 = dec.workspace::<i8>().expect("i8 workspace");

    // Inject two bit flips with small soft magnitudes relative to cw_a.
    let mut rx_i8 = [0i8; 8];
    for (slot, &sym) in rx_i8.iter_mut().zip(&cw_a) {
        *slot = if sym.is_zero() { 16 } else { -16 };
    }
    rx_i8[0] = -rx_i8[0] / 8;
    rx_i8[5] = -rx_i8[5] / 4;

    let mut out = [Elem::<Gf1>::ZERO; 8];
    let rep_a = dec
        .decode_into(&rx_i8, &mut out, &mut ws_i8)
        .expect("osd a");
    assert_eq!(out, cw_a);
    assert_eq!(rep_a.score, Score::Integer(6));
    assert_eq!(rep_a.termination, Termination::CertifiedMl);
    assert!(code.contains(&out, &mut code_ws).expect("membership"));

    // Reuse the same i8 workspace on a clean second observation using packed bit output.
    let mut clean_i8 = [0i8; 8];
    for (slot, &sym) in clean_i8.iter_mut().zip(&cw_b) {
        *slot = if sym.is_zero() { 20 } else { -20 };
    }
    let mut packed = [0u8; bytes_for(8)];
    let rep_b = dec
        .decode_bits_into(&clean_i8, &mut packed, &mut ws_i8)
        .expect("osd b");
    assert!(rep_b.score.is_zero());
    assert_eq!(rep_b.termination, Termination::CertifiedMl);
    assert_eq!(packed_to_word(&packed, 8), cw_b);

    // Batch decoding over f32 observations with reusable workspaces.
    let dec_gen = OsdDecoder::from_generator(generator, osd_cfg).expect("gen decoder");
    let mut batch_in = [0.0f32; 16];
    for (i, &sym) in cw_a.iter().enumerate() {
        batch_in[i] = if sym.is_zero() { 3.0 } else { -3.0 };
    }
    batch_in[1] = -batch_in[1] / 6.0;
    for (i, &sym) in cw_b.iter().enumerate() {
        batch_in[8 + i] = if sym.is_zero() { 3.0 } else { -3.0 };
    }
    batch_in[8 + 2] = -batch_in[8 + 2] / 6.0;
    batch_in[8 + 7] = -batch_in[8 + 7] / 3.0;

    let mut batch_ws = [
        dec_gen.workspace::<f32>().expect("ws0"),
        dec_gen.workspace::<f32>().expect("ws1"),
    ];
    let mut batch_out = [Elem::<Gf1>::ZERO; 16];
    let mut batch_res = [Err(EngineError::NoCandidate), Err(EngineError::NoCandidate)];
    dec_gen.decode_batch_into(&batch_in, &mut batch_ws, &mut batch_out, &mut batch_res);
    assert!(batch_res.iter().all(Result::is_ok));
    assert_eq!(&batch_out[..8], &cw_a);
    assert_eq!(&batch_out[8..], &cw_b);

    #[cfg(feature = "parallel")]
    {
        let mut par_out = [Elem::<Gf1>::ZERO; 16];
        let mut par_res = [Err(EngineError::NoCandidate), Err(EngineError::NoCandidate)];
        dec_gen.decode_batch_par_into(&batch_in, &mut batch_ws, &mut par_out, &mut par_res);
        assert_eq!(par_res, batch_res);
        assert_eq!(par_out, batch_out);
    }
}

fn run_chase_and_gmd_workflow(generator: BitMatrix) {
    let hard = EHammingBoundedDecoder::new(generator);
    let d4 = NonZeroUsize::new(4).expect("nonzero distance");
    let limits = Limits::unbounded().with_min_distance(d4);

    // Binary Chase-II with reusable workspace across clean and 2-error frames.
    let chase = BinaryDecoder::new(
        &hard,
        BinaryConfig::chase_ii(3).with_limits(limits),
        classify_hard_error,
    );
    let mut chase_ws = chase.workspace::<i8>().expect("chase workspace");
    let mut out = [Elem::<Gf1>::ZERO; 8];

    let obs_clean = [12i8; 8];
    let rep_clean = chase
        .decode_into(&obs_clean, &mut out, &mut chase_ws)
        .expect("clean");
    assert_eq!(out, [Elem::<Gf1>::ZERO; 8]);
    assert!(rep_clean.score.is_zero());
    assert_eq!(rep_clean.termination, Termination::CertifiedMl);

    let obs_two_err = [-1i8, -2, 20, 20, 20, 20, 20, 20];
    let rep_two = chase
        .decode_into(&obs_two_err, &mut out, &mut chase_ws)
        .expect("two err");
    assert_eq!(out, [Elem::<Gf1>::ZERO; 8]);
    assert_eq!(rep_two.score, Score::Integer(3));
    assert_eq!(rep_two.termination, Termination::CertifiedMl);

    // Prefix Chase without min_distance terminates with SearchComplete.
    let prefix_chase = BinaryDecoder::new(
        &hard,
        BinaryConfig::prefixes(3, PrefixStep::Odd),
        classify_hard_error,
    );
    let rep_pref = prefix_chase
        .decode_into(&obs_two_err, &mut out, &mut chase_ws)
        .expect("prefix");
    assert_eq!(out, [Elem::<Gf1>::ZERO; 8]);
    assert_eq!(rep_pref.termination, Termination::SearchComplete);

    // GMD Likelihood vs Forney reusing one BinaryWorkspace.
    let sched = Schedule::ParityMatched {
        min_distance: d4,
        include_zero: true,
    };
    let gmd_lik = GmdDecoder::new(&hard, GmdConfig::new(sched), classify_hard_error);
    let mut gmd_ws = gmd_lik.binary_workspace::<f32>().expect("gmd workspace");
    let obs_f32 = [-0.25f32, -0.5, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0];
    let rep_lik = gmd_lik
        .decode_binary_into(&obs_f32, &mut out, &mut gmd_ws)
        .expect("lik");
    assert_eq!(out, [Elem::<Gf1>::ZERO; 8]);
    assert_eq!(rep_lik.score.as_f64().to_bits(), 0.75f64.to_bits());
    assert_eq!(rep_lik.termination, Termination::CertifiedMl);

    let gmd_forney = GmdDecoder::new(
        &hard,
        GmdConfig::new(sched).with_decision(Decision::Forney { threshold: 1.5 }),
        classify_hard_error,
    );
    let rep_forney = gmd_forney
        .decode_binary_into(&obs_f32, &mut out, &mut gmd_ws)
        .expect("forney");
    assert_eq!(out, [Elem::<Gf1>::ZERO; 8]);
    assert_eq!(rep_forney.termination, Termination::CertifiedForney);
}

fn main() {
    let generator = ehamming8_4_generator();
    run_osd_workflow(generator.clone());
    run_chase_and_gmd_workflow(generator);
}
