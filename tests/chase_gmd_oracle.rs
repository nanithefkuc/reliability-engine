#![allow(dead_code)]
mod common;

use common::{BinaryBoundedDecoder, FixtureError, Gf8, Rs7_3Gf8};
use core::any::TypeId;
use core::cmp::Ordering;
use core::num::NonZeroUsize;
use fgf::{Elem, FieldElem};
use gfm::bits::BitMatrix;
use linear_code::code::Gf1;
use reliability_engine::chase::{
    BinaryConfig, BinaryDecoder, Pattern, PrefixStep, QaryConfig, QaryDecoder,
};
use reliability_engine::error::{DecodeError, Error};
use reliability_engine::gmd::{Config as GmdConfig, Decision, Decoder as GmdDecoder, Schedule};
use reliability_engine::search::{Limits, Score, Termination, TrialDisposition};
use softmetric::llr::Llr;
use softmetric::ops::hard_into;
use softmetric::qary::{QarySlab, QaryView};

fn classify_fixture(err: &FixtureError) -> TrialDisposition {
    match err {
        FixtureError::Undecodable => TrialDisposition::Miss,
        FixtureError::AllocationFailed => TrialDisposition::Fatal,
    }
}

fn golay24_12_generator() -> BitMatrix {
    // Extended binary Golay (24, 12, 8): G = [I_12 | B] where B is bordered QR_11.
    // QR_11 U {0} = {0, 1, 3, 4, 5, 9}; circulant shift (c - r) mod 11 in S.
    const S: [usize; 6] = [0, 1, 3, 4, 5, 9];
    let mut g = BitMatrix::zeros(12, 24).expect("12x24 matrix fits");
    for r in 0..12 {
        g.set(r, r, true);
    }
    for r in 0..11 {
        for &offset in &S {
            let c = (r + offset) % 11;
            g.set(r, 12 + c, true);
        }
        g.set(r, 23, true);
    }
    for c in 0..11 {
        g.set(11, 12 + c, true);
    }
    g
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct ExactDyadic {
    limbs: [u64; 6],
}

impl ExactDyadic {
    fn add_limb(&mut self, idx: usize, val: u64) {
        if val == 0 {
            return;
        }
        let (sum, mut carry) = self.limbs[idx].overflowing_add(val);
        self.limbs[idx] = sum;
        let mut i = idx + 1;
        while carry && i < 6 {
            let (s, c) = self.limbs[i].overflowing_add(1);
            self.limbs[i] = s;
            carry = c;
            i += 1;
        }
        assert!(!carry, "ExactDyadic overflowed");
    }

    fn add_f32(&mut self, x: f32) {
        if x == 0.0 {
            return;
        }
        assert!(x.is_finite() && x > 0.0);
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xff) as usize;
        let frac = bits & 0x7f_ffff;
        let (m, shift) = if exp == 0 {
            (u64::from(frac), 0usize)
        } else {
            (u64::from((1u32 << 23) | frac), exp - 1)
        };
        let word = shift / 64;
        let bit = shift % 64;
        self.add_limb(word, m << bit);
        if bit > 0 {
            self.add_limb(word + 1, m >> (64 - bit));
        }
    }

    fn cmp_exact(&self, other: &Self) -> Ordering {
        for idx in (0..6).rev() {
            match self.limbs[idx].cmp(&other.limbs[idx]) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    fn to_f64(self) -> f64 {
        let Some(top) = (0..6).rev().find(|&i| self.limbs[i] != 0) else {
            return 0.0;
        };
        let lz = self.limbs[top].leading_zeros() as usize;
        let msb_pos = top * 64 + 63 - lz;
        let (val64, lower_nonzero) = if top == 0 {
            (self.limbs[0] << lz, false)
        } else if lz == 0 {
            let any_low = self.limbs[0..top].iter().any(|&w| w != 0);
            (self.limbs[top], any_low)
        } else {
            let hi = self.limbs[top] << lz;
            let lo = self.limbs[top - 1] >> (64 - lz);
            let rem_mask = (1u64 << (64 - lz)) - 1;
            let rem_top = (self.limbs[top - 1] & rem_mask) != 0;
            let rem_rest = top >= 2 && self.limbs[0..top - 1].iter().any(|&w| w != 0);
            (hi | lo, rem_top || rem_rest)
        };
        let sig = val64 >> 11;
        let guard = ((val64 >> 10) & 1) != 0;
        let low_nonzero = (val64 & ((1u64 << 10) - 1)) != 0 || lower_nonzero;
        let round_up = guard && (low_nonzero || (sig & 1) == 1);
        let mut final_sig = sig + u64::from(round_up);
        let mut exp = i32::try_from(msb_pos).expect("msb_pos fits i32") - 149;
        if final_sig == (1u64 << 53) {
            final_sig >>= 1;
            exp += 1;
        }
        let biased_exp = u64::try_from(exp + 1023).expect("fits normal f64");
        f64::from_bits((biased_exp << 52) | (final_sig & ((1u64 << 52) - 1)))
    }
}

fn binary_ml_oracle<L: Llr>(
    codewords: &[Vec<Elem<Gf1>>],
    obs: &[L],
) -> Option<(Vec<Elem<Gf1>>, Score)> {
    let n = obs.len();
    let mut hard = vec![0u8; n];
    hard_into(obs, &mut hard);
    let is_int = TypeId::of::<L>() != TypeId::of::<f32>();

    let mut best_word: Option<Vec<Elem<Gf1>>> = None;
    let mut best_int = u64::MAX;
    let mut best_dyadic = ExactDyadic::default();

    for cw in codewords {
        let mut supported = true;
        let mut int_sum = 0u64;
        let mut dyadic_sum = ExactDyadic::default();

        for (i, (&sym, &raw)) in cw.iter().zip(obs).enumerate() {
            let c = raw.canonicalize();
            let bit = u8::from(!sym.is_zero());
            if c.is_infinite() {
                if bit != hard[i] {
                    supported = false;
                    break;
                }
            } else if bit != hard[i] {
                let mag = c.magnitude().to_f32();
                if is_int {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    {
                        int_sum += mag as u64;
                    }
                } else {
                    dyadic_sum.add_f32(mag);
                }
            }
        }
        if !supported {
            continue;
        }

        if is_int {
            if best_word.is_none() || int_sum < best_int {
                best_int = int_sum;
                best_word = Some(cw.clone());
            }
        } else if best_word.is_none() || dyadic_sum.cmp_exact(&best_dyadic) == Ordering::Less {
            best_dyadic = dyadic_sum;
            best_word = Some(cw.clone());
        }
    }

    best_word.map(|w| {
        let score = if is_int {
            Score::Integer(best_int)
        } else {
            Score::Real(best_dyadic.to_f64())
        };
        (w, score)
    })
}

fn qary_ml_oracle(
    codewords: &[[Elem<Gf8>; 7]],
    view: QaryView<'_, Gf8>,
) -> Option<([Elem<Gf8>; 7], f64)> {
    let mut best: Option<([Elem<Gf8>; 7], ExactDyadic)> = None;
    for cw in codewords {
        let mut sum = ExactDyadic::default();
        let mut supported = true;
        for (i, &sym) in cw.iter().enumerate() {
            let ll = view.row(i).expect("row in bounds").log_likelihood(sym);
            if ll == f32::NEG_INFINITY {
                supported = false;
                break;
            }
            let penalty = if ll == 0.0 { 0.0 } else { -ll };
            sum.add_f32(penalty);
        }
        if !supported {
            continue;
        }
        let better = match &best {
            None => true,
            Some((_, prev)) => sum.cmp_exact(prev) == Ordering::Less,
        };
        if better {
            best = Some((*cw, sum));
        }
    }
    best.map(|(cw, s)| (cw, s.to_f64()))
}

fn assert_binary_known_ok<L: Llr>(word: &[Elem<Gf1>], obs: &[L]) {
    for (i, (&sym, &raw)) in word.iter().zip(obs).enumerate() {
        let c = raw.canonicalize();
        if c.is_infinite() {
            assert_eq!(!sym.is_zero(), c.is_negative(), "known bit {i} mismatch");
        }
    }
}

#[test]
fn binary_chase_ii_and_prefix_schedules_across_codes_and_llrs() {
    let rep3 = BinaryBoundedDecoder::repetition3();
    let ham7 = BinaryBoundedDecoder::hamming7_4();
    let eham8 = BinaryBoundedDecoder::extended_hamming8_4();
    let golay24 = BinaryBoundedDecoder::from_generator(golay24_12_generator());
    assert_eq!(golay24.min_distance(), 8);
    assert_eq!(golay24.codewords().len(), 4096);

    // 1. Repetition(3,1) over i8/i16/f32 with AllSubsets and PrefixStep::{All, Even, Odd}.
    for step in [PrefixStep::All, PrefixStep::Even, PrefixStep::Odd] {
        let cfg = BinaryConfig::prefixes(3, step);
        assert!(matches!(cfg.pattern, Pattern::Prefixes { .. }));
        let chase = BinaryDecoder::new(&rep3, cfg, classify_fixture);
        let mut ws = chase.workspace::<i8>().expect("ws");
        let mut out = [Elem::<Gf1>::ZERO; 3];
        let obs = [2i8, -5, -6];
        let rep = chase.decode_into(&obs, &mut out, &mut ws).expect("ok");
        assert_eq!(out, [Elem::<Gf1>::ONE; 3]);
        assert_eq!(rep.score, Score::Integer(2));
        assert_eq!(rep.termination, Termination::SearchComplete);
    }

    let rep_all_cfg = BinaryConfig {
        pattern: Pattern::AllSubsets { positions: 3 },
        limits: Limits::unbounded(),
    };
    let rep_all = BinaryDecoder::new(&rep3, rep_all_cfg, classify_fixture);
    let mut rep_ws_f32 = rep_all.workspace::<f32>().expect("ws f32");
    let mut rep_out = [Elem::<Gf1>::ZERO; 3];
    let rep_res = rep_all
        .decode_into(&[1.0f32, -2.0, -3.0], &mut rep_out, &mut rep_ws_f32)
        .expect("f32 chase ok");
    assert_eq!(rep_out, [Elem::<Gf1>::ONE; 3]);
    assert_eq!(rep_res.score, Score::Real(1.0));

    // 2. Hamming(7,4) over i16 with min_distance = 3 -> CertifiedMl matches ML oracle.
    let d3 = NonZeroUsize::new(3).expect("nonzero");
    let ham_cfg = BinaryConfig::chase_ii(3).with_limits(Limits::unbounded().with_min_distance(d3));
    let ham_chase = BinaryDecoder::new(&ham7, ham_cfg, classify_fixture);
    let mut ham_ws = ham_chase.workspace::<i16>().expect("ws");
    let ham_obs = [-20i16, 400, 30, 500, -15, 350, -10];
    let mut ham_out = [Elem::<Gf1>::ZERO; 7];
    let ham_rep = ham_chase
        .decode_into(&ham_obs, &mut ham_out, &mut ham_ws)
        .expect("hamming ok");
    assert_eq!(ham_rep.termination, Termination::SearchComplete);
    let (oracle_ham, oracle_ham_score) =
        binary_ml_oracle(ham7.codewords(), &ham_obs).expect("oracle");
    assert_eq!(ham_out.to_vec(), oracle_ham);
    assert_eq!(ham_rep.score, oracle_ham_score);

    let ham_obs_cert = [-10i16, 400, 300, 500, 350, 350, 400];
    let ham_rep_cert = ham_chase
        .decode_into(&ham_obs_cert, &mut ham_out, &mut ham_ws)
        .expect("hamming cert ok");
    assert!(ham_rep_cert.certified_ml);
    assert_eq!(ham_rep_cert.termination, Termination::CertifiedMl);
    assert_eq!(ham_out, [Elem::<Gf1>::ZERO; 7]);
    assert_eq!(ham_rep_cert.score, Score::Integer(10));

    // 3. eHamming(8,4) with +-INFINITY known bits:
    // known coordinates must never be perturbed and unsupported hits must be rejected.
    let d4 = NonZeroUsize::new(4).expect("nonzero");
    let inf_i8 = <i8 as Llr>::INFINITY;
    let eham_cfg = BinaryConfig::chase_ii(5).with_limits(Limits::unbounded().with_min_distance(d4));
    let eham_chase = BinaryDecoder::new(&eham8, eham_cfg, classify_fixture);
    let mut eham_ws = eham_chase.workspace::<i8>().expect("ws");

    // Known bits = 5 (only 3 finite coords -> active_positions == 3, even though positions == 5).
    // Valid codeword in eHamming(8,4): all-ones [1; 8].
    // Make 5 coords -inf and 3 finite coords favor 0.
    let obs_known = [-inf_i8, -inf_i8, -inf_i8, -inf_i8, -inf_i8, 2, 3, 4];
    let mut out8 = [Elem::<Gf1>::ZERO; 8];
    let rep8 = eham_chase
        .decode_into(&obs_known, &mut out8, &mut eham_ws)
        .expect("eham8 known ok");
    assert_eq!(rep8.active_positions, 3);
    assert_eq!(out8, [Elem::<Gf1>::ONE; 8]);
    assert_eq!(rep8.score, Score::Integer(9));
    for (&sym, &l) in out8.iter().zip(&obs_known) {
        if l == inf_i8 {
            assert_eq!(sym, Elem::<Gf1>::ZERO);
        } else if l == -inf_i8 {
            assert_eq!(sym, Elem::<Gf1>::ONE);
        }
    }
    let (oracle_e8, oracle_e8_score) =
        binary_ml_oracle(eham8.codewords(), &obs_known).expect("oracle");
    assert_eq!(out8.to_vec(), oracle_e8);
    assert_eq!(rep8.score, oracle_e8_score);

    // Contradictory known bits where inner bounded-distance hits violate known bits -> NoCandidate.
    // 6 known bits matching [0,0,0,0,0,1, ...] cannot form a codeword with weight <= 2, etc.:
    let obs_unsup = [inf_i8, inf_i8, inf_i8, inf_i8, inf_i8, -inf_i8, 1, 2];
    let sentinel8 = [Elem::<Gf1>::ONE; 8];
    let mut out_unsup = sentinel8;
    let err_unsup = eham_chase
        .decode_into(&obs_unsup, &mut out_unsup, &mut eham_ws)
        .expect_err("no supported codeword");
    assert_eq!(err_unsup, DecodeError::Engine(Error::NoCandidate));
    assert_eq!(out_unsup, sentinel8);

    // 4. Golay(24,12) (d = 8, f32) verifying CertifiedMl matches 4096-word oracle.
    let d8 = NonZeroUsize::new(8).expect("nonzero");
    let golay_cfg =
        BinaryConfig::chase_ii(4).with_limits(Limits::unbounded().with_min_distance(d8));
    let golay_chase = BinaryDecoder::new(&golay24, golay_cfg, classify_fixture);
    let mut golay_ws = golay_chase.workspace::<f32>().expect("ws");

    // Start from codeword 1 (row 0 of G) and inject 3 strong errors + 1 weak error.
    let mut golay_obs = [0.0f32; 24];
    for (i, slot) in golay_obs.iter_mut().enumerate() {
        let cw_bit = !golay24.codewords()[1][i].is_zero();
        *slot = if cw_bit { -4.0 } else { 4.0 };
    }
    // Flip 4 coordinates (two weak, two moderate) -> 4 errors > radius 3, Chase-II(4) recovers it.
    golay_obs[0] = 0.2;
    golay_obs[1] = -0.3;
    golay_obs[12] = 0.4;
    golay_obs[23] = 2.5;
    let mut golay_out = [Elem::<Gf1>::ZERO; 24];
    let golay_rep = golay_chase
        .decode_into(&golay_obs, &mut golay_out, &mut golay_ws)
        .expect("golay chase ok");
    assert_eq!(golay_rep.termination, Termination::CertifiedMl);
    assert!(golay_rep.certified_ml);
    let (oracle_g, oracle_g_score) =
        binary_ml_oracle(golay24.codewords(), &golay_obs).expect("oracle");
    assert_eq!(golay_out.to_vec(), oracle_g);
    assert_eq!(
        golay_rep.score.as_f64().to_bits(),
        oracle_g_score.as_f64().to_bits()
    );

    // 5. BudgetExhausted and Fatal disposition preserve output buffer.
    let lim_budget = Limits::unbounded().with_max_trials(NonZeroUsize::new(1).expect("nz"));
    let budget_cfg = BinaryConfig::chase_ii(4).with_limits(lim_budget);
    let budget_chase = BinaryDecoder::new(&golay24, budget_cfg, classify_fixture);
    let mut b_ws = budget_chase.workspace::<f32>().expect("ws");
    let mut unrecoverable_obs = [5.0f32; 24];
    for slot in unrecoverable_obs.iter_mut().take(4) {
        *slot = -5.0; // weight 4 from all-zero -> misses at 0 perturbations!
    }
    let sentinel24 = [Elem::<Gf1>::ONE; 24];
    let mut out24 = sentinel24;
    let err_b = budget_chase
        .decode_into(&unrecoverable_obs, &mut out24, &mut b_ws)
        .expect_err("budget exhausted");
    assert_eq!(
        err_b,
        DecodeError::Engine(Error::BudgetExhausted { attempted: 1 })
    );
    assert_eq!(out24, sentinel24);

    let mut fatal_dec = BinaryBoundedDecoder::repetition3();
    let fatal_chase = BinaryDecoder::new(&fatal_dec, BinaryConfig::chase_ii(1), classify_fixture);
    let mut f_ws = fatal_chase.workspace::<i8>().expect("ws");
    fatal_dec.fail_allocation = true;
    let fatal_chase2 = BinaryDecoder::new(&fatal_dec, BinaryConfig::chase_ii(1), classify_fixture);
    let mut out3 = [Elem::<Gf1>::ONE, Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE];
    let saved3 = out3;
    let err_f = fatal_chase2
        .decode_into(&[2i8, 3, 4], &mut out3, &mut f_ws)
        .expect_err("fatal error");
    assert_eq!(err_f, DecodeError::Inner(FixtureError::AllocationFailed));
    assert_eq!(out3, saved3);
}

#[test]
fn binary_gmd_schedules_likelihood_and_forney_counterexample() {
    let rep3 = BinaryBoundedDecoder::repetition3();
    let d3 = NonZeroUsize::new(3).expect("nonzero");
    let sched_pm3 = Schedule::ParityMatched {
        min_distance: d3,
        include_zero: false,
    };

    // Repetition-code Forney counterexample:
    // C = {000, 111}, d = 3, finite r = (100.0, -0.9, -0.8), theta = 1.0, W = 2.7.
    let obs_finite = [100.0f32, -0.9, -0.8];
    let gmd_forney = GmdDecoder::new(
        &rep3,
        GmdConfig::new(sched_pm3).with_decision(Decision::Forney { threshold: 1.0 }),
        classify_fixture,
    );
    let mut ws_rep = gmd_forney.binary_workspace::<f32>().expect("ws");
    let mut out3 = [Elem::<Gf1>::ZERO; 3];
    let rep_f = gmd_forney
        .decode_binary_into(&obs_finite, &mut out3, &mut ws_rep)
        .expect("Forney certifies 111 on clipped weights");
    assert_eq!(out3, [Elem::<Gf1>::ONE; 3]);
    assert_eq!(rep_f.winning_erasures, 0);
    assert_eq!(rep_f.termination, Termination::CertifiedForney);
    assert!(!rep_f.certified_ml);
    assert_eq!(rep_f.score, Score::Real(100.0));

    // Unclipped (large threshold = 100.0): 2 * 100.0 = 200 >= 101.7 rejects 111 at s = 0,
    // and s = 2 finds 000 with 2 * (0.9 + 0.8) = 3.4 < 101.7 -> CertifiedForney(000).
    let gmd_uncapped = GmdDecoder::new(
        &rep3,
        GmdConfig::new(sched_pm3).with_decision(Decision::Forney { threshold: 100.0 }),
        classify_fixture,
    );
    let rep_uncap = gmd_uncapped
        .decode_binary_into(&obs_finite, &mut out3, &mut ws_rep)
        .expect("uncapped Forney certifies 000");
    assert_eq!(out3, [Elem::<Gf1>::ZERO; 3]);
    assert_eq!(rep_uncap.winning_erasures, 2);
    assert_eq!(rep_uncap.termination, Termination::CertifiedForney);

    // Decision::Likelihood on finite (100.0, -0.9, -0.8) chooses true ML codeword 000.
    let gmd_lik = GmdDecoder::new(&rep3, GmdConfig::new(sched_pm3), classify_fixture);
    let rep_lik = gmd_lik
        .decode_binary_into(&obs_finite, &mut out3, &mut ws_rep)
        .expect("likelihood finds ML 000");
    assert_eq!(out3, [Elem::<Gf1>::ZERO; 3]);
    assert_eq!(rep_lik.termination, Termination::CertifiedMl);
    assert!(rep_lik.certified_ml);
    let (_, ml_score) = binary_ml_oracle(rep3.codewords(), &obs_finite).expect("oracle");
    assert_eq!(rep_lik.score, ml_score);

    // Known / INFINITY variant: (INFINITY, -0.9, -0.8) with theta = 1.0 (W = 2.7).
    // s = 0 yields 111 which violates known[0] -> unsupported;
    // s = 2 yields 000 which fails Forney (2 * 1.7 = 3.4 >= 2.7) -> NoCandidate (no fallback!).
    let obs_inf = [f32::INFINITY, -0.9, -0.8];
    let sentinel3 = [Elem::<Gf1>::ONE, Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE];
    out3 = sentinel3;
    let err_inf = gmd_forney
        .decode_binary_into(&obs_inf, &mut out3, &mut ws_rep)
        .expect_err("Forney fails without likelihood fallback");
    assert_eq!(err_inf, DecodeError::Engine(Error::NoCandidate));
    assert_eq!(out3, sentinel3);

    // Same obs_inf with theta = 2.0 (W = 2.0 + 0.9 + 0.8 = 3.7 > 3.4) passes Forney!
    let gmd_f2 = GmdDecoder::new(
        &rep3,
        GmdConfig::new(sched_pm3).with_decision(Decision::Forney { threshold: 2.0 }),
        classify_fixture,
    );
    let rep_f2 = gmd_f2
        .decode_binary_into(&obs_inf, &mut out3, &mut ws_rep)
        .expect("theta=2.0 satisfies Forney");
    assert_eq!(out3, [Elem::<Gf1>::ZERO; 3]);
    assert_eq!(rep_f2.termination, Termination::CertifiedForney);

    // Exact strict inequality boundary 2 * sum + (n - d) * theta < W:
    // For (1.0, -0.5, -0.5), theta = 1.0: W = 2.0, both 111 and 000 give LHS = 2.0 == W -> reject!
    out3 = sentinel3;
    let err_tie = gmd_forney
        .decode_binary_into(&[1.0f32, -0.5, -0.5], &mut out3, &mut ws_rep)
        .expect_err("equality 2.0 < 2.0 must not satisfy Forney");
    assert_eq!(err_tie, DecodeError::Engine(Error::NoCandidate));
    assert_eq!(out3, sentinel3);

    // (1.0, -0.49, -0.49), theta = 1.0: W = 1.98; 111 has 2.0 >= 1.98, 000 has 1.96 < 1.98!
    let rep_pass = gmd_forney
        .decode_binary_into(&[1.0f32, -0.49, -0.49], &mut out3, &mut ws_rep)
        .expect("000 satisfies strict Forney inequality");
    assert_eq!(out3, [Elem::<Gf1>::ZERO; 3]);
    assert_eq!(rep_pass.winning_erasures, 2);
    assert_eq!(rep_pass.termination, Termination::CertifiedForney);

    // Trivial hard-zero observation (100.0, 0.9, 0.8) also satisfies Forney at s = 0.
    let rep_hard = gmd_forney
        .decode_binary_into(&[100.0f32, 0.9, 0.8], &mut out3, &mut ws_rep)
        .expect("hard codeword satisfies Forney");
    assert_eq!(out3, [Elem::<Gf1>::ZERO; 3]);
    assert!(rep_hard.score.is_zero());
    assert_eq!(rep_hard.termination, Termination::CertifiedForney);

    // Non-zero (n - d) * theta term on eHamming(8, 4) (n = 8, d = 4 => (n - d) * theta = 4 * theta)
    // and integer i8 / i16 observations with ParityMatched(include_zero: true) and Consecutive.
    let eham8 = BinaryBoundedDecoder::extended_hamming8_4();
    let d4 = NonZeroUsize::new(4).expect("nonzero");
    let sched_e8 = Schedule::ParityMatched {
        min_distance: d4,
        include_zero: true,
    };
    let gmd_e8_forney = GmdDecoder::new(
        &eham8,
        GmdConfig::new(sched_e8).with_decision(Decision::Forney { threshold: 10.0 }),
        classify_fixture,
    );
    let mut ws_e8_i8 = gmd_e8_forney.binary_workspace::<i8>().expect("ws i8");
    let mut out8 = [Elem::<Gf1>::ZERO; 8];
    // 1 error of mag 5 on all-zero codeword: W = 7 * 10 + 5 = 75, LHS = 2*5 + 4*10 = 50 < 75!
    let rep_e8 = gmd_e8_forney
        .decode_binary_into(
            &[-5i8, 15, 20, 20, 20, 20, 20, 20],
            &mut out8,
            &mut ws_e8_i8,
        )
        .expect("eHamming Forney ok");
    assert_eq!(out8, [Elem::<Gf1>::ZERO; 8]);
    assert_eq!(rep_e8.termination, Termination::CertifiedForney);

    // When 2 errors have mag 10 each (clipped at 10) and rest >= 10:
    // W = 80, LHS = 2*(10+10) + 4*10 = 80 -> fails strict `<`!
    let sentinel8 = [Elem::<Gf1>::ONE; 8];
    out8 = sentinel8;
    let err_e8 = gmd_e8_forney
        .decode_binary_into(
            &[-10i8, -10, 20, 20, 20, 20, 20, 20],
            &mut out8,
            &mut ws_e8_i8,
        )
        .expect_err("exact boundary 80 < 80 rejects");
    assert_eq!(err_e8, DecodeError::Engine(Error::NoCandidate));
    assert_eq!(out8, sentinel8);

    // Golay(24, 12) Consecutive GMD with Likelihood + min_distance = 8 certifies ML.
    let golay24 = BinaryBoundedDecoder::from_generator(golay24_12_generator());
    let d8 = NonZeroUsize::new(8).expect("nonzero");
    let lim_d8 = Limits::unbounded().with_min_distance(d8);
    let gmd_cfg_g24 = GmdConfig::new(Schedule::Consecutive { max_erasures: 7 }).with_limits(lim_d8);
    let golay_gmd = GmdDecoder::new(&golay24, gmd_cfg_g24, classify_fixture);
    let mut ws_g24 = golay_gmd.binary_workspace::<i16>().expect("ws i16");
    let mut obs24 = [500i16; 24];
    obs24[0] = -10;
    obs24[1] = -20;
    obs24[2] = -30;
    obs24[3] = -40;
    let mut out24 = [Elem::<Gf1>::ONE; 24];
    let rep_g24 = golay_gmd
        .decode_binary_into(&obs24, &mut out24, &mut ws_g24)
        .expect("golay gmd ok");
    assert_eq!(out24, [Elem::<Gf1>::ZERO; 24]);
    assert_eq!(rep_g24.termination, Termination::CertifiedMl);
    assert!(rep_g24.certified_ml);
    let (oracle_g, oracle_g_score) = binary_ml_oracle(golay24.codewords(), &obs24).expect("ok");
    assert_eq!(out24.to_vec(), oracle_g);
    assert_eq!(rep_g24.score, oracle_g_score);
}

#[test]
fn qary_chase_and_gmd_against_rs7_3_gf8_oracle() {
    let rs = Rs7_3Gf8::new();
    let e = |idx: u128| Elem::<Gf8>::from_index(idx).expect("GF(8) index");
    let target = rs.codewords()[73];
    let d5 = NonZeroUsize::new(5).expect("nonzero");

    // Build QarySlab with:
    // - coord 0: singleton (`target[0]` at 0.0, all others -inf)
    // - coord 1: lowest-index tie (0.0 at index 0 and index 1 -> hard = 0, margin = 0.0)
    // - coords 2..7: perturbed away from `target` with different margins and some -inf symbols.
    let mut slab = QarySlab::<Gf8>::uniform(7).expect("slab");
    {
        let mut vm = slab.as_view_mut();
        vm.set_row_certain(0, target[0]);

        let mut tie_row = [-3.0f32; 8];
        let t1 = usize::try_from(target[1].to_index()).expect("fits");
        tie_row[0] = 0.0;
        tie_row[1] = 0.0;
        tie_row[t1] = -0.1;
        vm.set_row_log_likelihoods(1, &tie_row).expect("tie row");

        // Coords 2, 3 corrupted strongly/weakly; coords 4, 5, 6 favor `target` cleanly.
        let mut row2 = [-5.0f32; 8];
        let t2 = usize::try_from(target[2].to_index()).expect("fits");
        let alt2 = (t2 + 1) % 8;
        row2[alt2] = 0.0;
        row2[t2] = -0.25;
        row2[(t2 + 2) % 8] = f32::NEG_INFINITY;
        vm.set_row_log_likelihoods(2, &row2).expect("row2");

        let mut row3 = [-6.0f32; 8];
        let t3 = usize::try_from(target[3].to_index()).expect("fits");
        let alt3 = (t3 + 3) % 8;
        row3[alt3] = 0.0;
        row3[t3] = -0.4;
        vm.set_row_log_likelihoods(3, &row3).expect("row3");

        for (coord, &sym) in target.iter().enumerate().skip(4) {
            let mut row = [-8.0f32; 8];
            let tc = usize::try_from(sym.to_index()).expect("fits");
            row[tc] = 0.0;
            row[(tc + 1) % 8] = -4.0;
            vm.set_row_log_likelihoods(coord, &row).expect("row");
        }
    }

    let (oracle_cw, oracle_f64) = qary_ml_oracle(rs.codewords(), slab.as_view()).expect("oracle");

    // Q-ary Chase across retained_symbols = 2, 3, 8.
    let lim_d5 = Limits::unbounded().with_min_distance(d5);
    for retained in [2usize, 3, 8] {
        let eta = NonZeroUsize::new(retained).expect("nz");
        let cfg = QaryConfig::new(3, eta).with_limits(lim_d5);
        let qchase = QaryDecoder::new(&rs, cfg, classify_fixture);
        let mut qws = qchase.workspace().expect("ws");
        let mut out = [e(0); 7];
        let rep = qchase
            .decode_into(slab.as_view(), &mut out, &mut qws)
            .expect("qary chase ok");
        assert_eq!(out, oracle_cw, "retained={retained}");
        assert_eq!(rep.score.as_f64().to_bits(), oracle_f64.to_bits());
        assert_eq!(rep.termination, Termination::CertifiedMl);
        assert!(rep.certified_ml);
        assert_eq!(rep.active_positions, 3);
    }

    // Verify lowest-index max tie in QaryView picks index 0 and margin 0.0:
    // Construct a 1-coord perturbation where coord 0 is singleton=0, coords 2..7 certain=0,
    // coord 1 has 0.0 at index 0 and index 5, so hard=0 wins directly as all-zero codeword.
    let mut tie_slab = QarySlab::<Gf8>::certain(&[e(0); 7]).expect("certain");
    {
        let mut vm = tie_slab.as_view_mut();
        vm.set_row_log_likelihoods(1, &[0.0, -4.0, -4.0, -4.0, -4.0, 0.0, -4.0, -4.0])
            .expect("tie row");
    }
    let qchase_min = QaryDecoder::new(
        &rs,
        QaryConfig::new(2, NonZeroUsize::new(2).expect("nz")).with_limits(lim_d5),
        classify_fixture,
    );
    let mut qws_min = qchase_min.workspace().expect("ws");
    let mut out_tie = [e(1); 7];
    let rep_tie = qchase_min
        .decode_into(tie_slab.as_view(), &mut out_tie, &mut qws_min)
        .expect("tie ok");
    assert_eq!(out_tie, [e(0); 7]);
    assert!(rep_tie.score.is_zero());

    // Unsupported codeword rejection in Q-ary Chase:
    // Force coord 0..=4 singletons that match NO codeword -> NoCandidate, out untouched.
    let mut bad_slab =
        QarySlab::<Gf8>::certain(&[e(1), e(0), e(0), e(0), e(0), e(0), e(0)]).expect("bad certain");
    bad_slab
        .as_view_mut()
        .set_row_log_likelihoods(6, &[0.0, -0.5, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0])
        .expect("row6");
    let sentinel7 = [e(7); 7];
    let mut out_bad = sentinel7;
    let err_bad = qchase_min
        .decode_into(bad_slab.as_view(), &mut out_bad, &mut qws_min)
        .expect_err("impossible singleton combination");
    assert_eq!(err_bad, DecodeError::Engine(Error::NoCandidate));
    assert_eq!(out_bad, sentinel7);

    // Q-ary GMD: Likelihood vs Forney over Rs7_3Gf8 (n = 7, d = 5 => (n - d) * theta = 2 * theta).
    let sched_q5 = Schedule::ParityMatched {
        min_distance: d5,
        include_zero: false,
    };
    let gmd_lik = GmdDecoder::new(&rs, GmdConfig::new(sched_q5), classify_fixture);
    let mut gmd_qws = gmd_lik.qary_workspace().expect("qws");
    let mut out_gmd = [e(0); 7];
    let rep_gmd = gmd_lik
        .decode_qary_into(slab.as_view(), &mut out_gmd, &mut gmd_qws)
        .expect("qary gmd ok");
    assert_eq!(out_gmd, oracle_cw);
    assert_eq!(rep_gmd.score.as_f64().to_bits(), oracle_f64.to_bits());
    assert_eq!(rep_gmd.termination, Termination::CertifiedMl);

    // Q-ary GMD Forney:
    // With theta = 1.0: margins are [1.0(s), 0.0, 0.25, 0.4, 1.0, 1.0, 1.0], W = 4.65.
    // Disagrees with target at coords 1,2,3 (forney weights 0.0 + 0.25 + 0.4 = 0.65):
    // LHS = 2 * 0.65 + (7 - 5) * 1.0 = 3.3 < 4.65 -> CertifiedForney!
    let cfg_qf_ok = GmdConfig::new(sched_q5).with_decision(Decision::Forney { threshold: 1.0 });
    let gmd_forney_ok = GmdDecoder::new(&rs, cfg_qf_ok, classify_fixture);
    let rep_gf = gmd_forney_ok
        .decode_qary_into(slab.as_view(), &mut out_gmd, &mut gmd_qws)
        .expect("qary Forney ok");
    assert_eq!(out_gmd, target);
    assert_eq!(rep_gf.termination, Termination::CertifiedForney);
    assert!(!rep_gf.certified_ml);

    // Consecutive Q-ary GMD + Forney rejection when equality holds:
    // With theta = 0.2: margins are [0.2(s), 0.0, 0.2, 0.2, 0.2, 0.2, 0.2], W = 6 * 0.2.
    // Target disagrees at coords 1,2,3 (0.0 + 0.2 + 0.2 = 0.4) => LHS = 4*0.2 + 2*0.2 == W!
    let cfg_qf_fail = GmdConfig::new(sched_q5).with_decision(Decision::Forney { threshold: 0.2 });
    let gmd_forney_fail = GmdDecoder::new(&rs, cfg_qf_fail, classify_fixture);
    out_gmd = sentinel7;
    let err_gf = gmd_forney_fail
        .decode_qary_into(slab.as_view(), &mut out_gmd, &mut gmd_qws)
        .expect_err("Forney equality rejects");
    assert_eq!(err_gf, DecodeError::Engine(Error::NoCandidate));
    assert_eq!(out_gmd, sentinel7);

    let cfg_q_consec =
        GmdConfig::new(Schedule::Consecutive { max_erasures: 4 }).with_limits(lim_d5);
    let gmd_consec = GmdDecoder::new(&rs, cfg_q_consec, classify_fixture);
    let rep_gc = gmd_consec
        .decode_qary_into(slab.as_view(), &mut out_gmd, &mut gmd_qws)
        .expect("qary consecutive gmd ok");
    assert_eq!(out_gmd, oracle_cw);
    assert_eq!(rep_gc.termination, Termination::CertifiedMl);

    // Duplicate-candidate skip in GMD Likelihood (s = 0 and s = 1 return same uncertified incumbent)
    // and Forney (two erasure trials return same supported word that fails Forney).
    let mut dup_slab = QarySlab::<Gf8>::certain(&[e(0); 7]).expect("certain");
    {
        let mut vm = dup_slab.as_view_mut();
        for coord in 0..2 {
            vm.set_row_log_likelihoods(coord, &[-0.2, 0.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0])
                .expect("corrupt");
        }
        vm.set_row_log_likelihoods(2, &[0.0, 0.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0])
            .expect("weak");
    }
    let gmd_dup_lik = GmdDecoder::new(
        &rs,
        GmdConfig::new(Schedule::Consecutive { max_erasures: 2 }),
        classify_fixture,
    );
    let rep_dup_lik = gmd_dup_lik
        .decode_qary_into(dup_slab.as_view(), &mut out_gmd, &mut gmd_qws)
        .expect("dup lik ok");
    assert_eq!(out_gmd, [e(0); 7]);
    assert!(rep_dup_lik.decoder_hits >= 2);
    assert_eq!(rep_dup_lik.decoder_hits, rep_dup_lik.supported_candidates);
    assert_eq!(rep_dup_lik.winning_erasures, 0);

    let gmd_dup_fn = GmdDecoder::new(
        &rs,
        GmdConfig::new(sched_q5).with_decision(Decision::Forney { threshold: 0.2 }),
        classify_fixture,
    );
    out_gmd = sentinel7;
    let err_dup_fn = gmd_dup_fn
        .decode_qary_into(dup_slab.as_view(), &mut out_gmd, &mut gmd_qws)
        .expect_err("dup forney fails");
    assert_eq!(err_dup_fn, DecodeError::Engine(Error::NoCandidate));
    assert_eq!(out_gmd, sentinel7);
}
