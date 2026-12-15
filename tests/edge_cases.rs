#![allow(dead_code)]
mod common;

use common::{BinaryBoundedDecoder, FixtureError, Gf8, Rs7_3Gf8};
use core::error::Error as CoreError;
use core::num::NonZeroUsize;
use fgf::Elem;
use gfm::bits::BitMatrix;
use linear_code::code::{Code, Gf1, Symbol};
use linear_code::decode::UniqueDecoder;
use linear_code::error::CodeError;
use linear_code::matrix::BinaryCode;
use reliability_engine::chase::{
    BinaryConfig, BinaryDecoder, Pattern, PrefixStep, QaryConfig, QaryDecoder,
};
use reliability_engine::error::{DecodeError, Error};
use reliability_engine::gmd::{Config as GmdConfig, Decision, Decoder as GmdDecoder, Schedule};
use reliability_engine::osd::{Config as OsdConfig, Decoder as OsdDecoder};
use reliability_engine::search::{Limits, Score, Termination, TrialDisposition};
use softmetric::llr::Llr;
use softmetric::qary::QaryView;

fn classify_fixture(err: &FixtureError) -> TrialDisposition {
    match err {
        FixtureError::Undecodable => TrialDisposition::Miss,
        FixtureError::AllocationFailed => TrialDisposition::Fatal,
    }
}

#[derive(Clone, Copy, Debug)]
struct MockLenCode<F: fgf::Field> {
    len: usize,
    _field: core::marker::PhantomData<F>,
}

impl<F: fgf::Field> Code for MockLenCode<F> {
    type Field = F;

    fn length(&self) -> usize {
        self.len
    }
}

#[derive(Clone, Copy, Debug)]
struct MockLenDecoder<F: fgf::Field> {
    code: MockLenCode<F>,
}

impl<F: fgf::Field> MockLenDecoder<F> {
    fn new(len: usize) -> Self {
        Self {
            code: MockLenCode {
                len,
                _field: core::marker::PhantomData,
            },
        }
    }
}

impl<F: fgf::Field> UniqueDecoder for MockLenDecoder<F> {
    type Code = MockLenCode<F>;
    type Workspace = ();
    type Error = FixtureError;
    type Report = ();

    fn code(&self) -> &Self::Code {
        &self.code
    }

    fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        Ok(())
    }

    fn decode_into(
        &self,
        _received: &[Symbol<Self::Code>],
        _erased: &[usize],
        _out: &mut [Symbol<Self::Code>],
        _workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        Err(FixtureError::Undecodable)
    }
}

#[test]
fn error_decode_error_limits_score_and_termination_surface() {
    let e_geo = Error::GeometryOverflow { rows: 9, cols: 63 };
    let e_res = Error::ReserveFailed { bytes: 4096 };
    let e_code = Error::from(CodeError::NotInformationSet);
    let cap_err = BitMatrix::zeros(usize::MAX, 2).expect_err("overflow");
    let e_cap = Error::from(cap_err);
    let e_empty = Error::EmptySupport { coordinate: 3 };
    let e_none = Error::NoCandidate;
    let e_budget = Error::BudgetExhausted { attempted: 7 };

    assert!(e_geo.source().is_none());
    assert!(e_res.source().is_none());
    assert!(e_code.source().is_some());
    assert_eq!(
        e_cap,
        Error::Code(CodeError::Capacity {
            rows: usize::MAX,
            cols: 2,
        })
    );
    assert!(e_empty.source().is_none());
    assert!(e_none.source().is_none());
    assert!(e_budget.source().is_none());

    for err in [&e_geo, &e_res, &e_code] {
        assert!(!format!("{err}").is_empty());
        assert!(!format!("{err:?}").is_empty());
    }
    for err in [&e_cap, &e_empty, &e_none, &e_budget] {
        assert!(!format!("{err}").is_empty());
        assert!(!format!("{err:?}").is_empty());
    }

    let de_eng: DecodeError<FixtureError> = DecodeError::from(e_none.clone());
    let de_inner: DecodeError<FixtureError> = DecodeError::Inner(FixtureError::Undecodable);
    assert_eq!(de_eng, DecodeError::Engine(Error::NoCandidate));
    assert_ne!(de_eng, de_inner);
    assert!(de_eng.source().is_some());
    assert!(de_inner.source().is_some());
    assert!(format!("{de_inner}").contains("inner decoder error"));
    assert_eq!(de_eng.clone(), de_eng);

    let nz3 = NonZeroUsize::new(3).expect("nz");
    let nz5 = NonZeroUsize::new(5).expect("nz");
    let lim = Limits::unbounded()
        .with_max_trials(nz5)
        .with_min_distance(nz3);
    assert_eq!(Limits::default(), Limits::unbounded());
    assert_eq!(lim.max_trials, Some(nz5));
    assert_eq!(lim.min_distance, Some(nz3));

    let s_int_z = Score::Integer(0);
    let s_int_nz = Score::Integer(12);
    let s_real_pz = Score::Real(0.0);
    let s_real_nz = Score::Real(-0.0);
    let s_real_val = Score::Real(2.5);
    assert!(s_int_z.is_zero());
    assert!(!s_int_nz.is_zero());
    assert_eq!(s_int_nz.as_f64().to_bits(), 12.0f64.to_bits());
    assert!(s_real_pz.is_zero());
    assert!(s_real_nz.is_zero());
    assert!(!s_real_val.is_zero());
    assert_eq!(s_real_val.as_f64().to_bits(), 2.5f64.to_bits());
    assert!(matches!(s_int_nz, Score::Integer(12)));
    assert!(matches!(s_real_val, Score::Real(_)));

    assert_ne!(Termination::SearchComplete, Termination::CertifiedMl);
    assert_ne!(Termination::CertifiedMl, Termination::CertifiedForney);
    assert!(!format!("{:?}", Termination::CertifiedForney).is_empty());
}

#[test]
fn osd_endpoints_redundant_matrices_overflow_and_batch_edges() {
    // n == 0 across from_generator, from_parity_check, from_code, even with nonzero row counts.
    for dec0 in [
        OsdDecoder::from_generator(BitMatrix::zeros(0, 0).expect("0x0"), OsdConfig::new(0))
            .expect("g 0x0"),
        OsdDecoder::from_generator(BitMatrix::zeros(3, 0).expect("3x0"), OsdConfig::new(0))
            .expect("g 3x0"),
        OsdDecoder::from_parity_check(BitMatrix::zeros(0, 0).expect("0x0"), OsdConfig::new(0))
            .expect("h 0x0"),
        OsdDecoder::from_parity_check(BitMatrix::zeros(2, 0).expect("2x0"), OsdConfig::new(0))
            .expect("h 2x0"),
        OsdDecoder::from_code(
            &BinaryCode::from_generator(BitMatrix::zeros(0, 0).expect("0x0")).expect("c0"),
            OsdConfig::new(0),
        )
        .expect("code 0x0"),
    ] {
        assert_eq!(dec0.length(), 0);
        assert_eq!(dec0.dimension(), 0);
        assert_eq!(dec0.config(), OsdConfig::default());
        assert!(!format!("{dec0:?}").is_empty());
        let mut ws = dec0.workspace::<i8>().expect("ws0");
        assert!(!format!("{ws:?}").is_empty());
        let rep = dec0.decode_into(&[], &mut [], &mut ws).expect("decode0");
        assert!(rep.certified_ml);
        assert!(rep.score.is_zero());
    }

    // k == 0 (all-zero code, n = 5) from empty G, zero G, full-rank H, redundant H, and BinaryCode.
    let mut red_id5 = BitMatrix::zeros(6, 5).expect("6x5");
    for r in 0..5 {
        red_id5.set(r, r, true);
    }
    red_id5.set(5, 0, true);
    red_id5.set(5, 1, true);
    let code_zero =
        BinaryCode::from_generator(BitMatrix::zeros(0, 5).expect("0x5")).expect("zero code");
    let inf = <i8 as Llr>::INFINITY;

    for dec_z in [
        OsdDecoder::from_generator(BitMatrix::zeros(0, 5).expect("0x5"), OsdConfig::new(0))
            .expect("empty g"),
        OsdDecoder::from_generator(BitMatrix::zeros(3, 5).expect("3x5"), OsdConfig::new(0))
            .expect("zero rows g"),
        OsdDecoder::from_parity_check(BitMatrix::identity(5).expect("id5"), OsdConfig::new(0))
            .expect("id5 h"),
        OsdDecoder::from_parity_check(red_id5.clone(), OsdConfig::new(0)).expect("red h"),
        OsdDecoder::from_code(&code_zero, OsdConfig::new(0)).expect("code zero"),
    ] {
        assert_eq!(dec_z.length(), 5);
        assert_eq!(dec_z.dimension(), 0);
        let mut ws = dec_z.workspace::<i8>().expect("ws");
        let mut out = [Elem::<Gf1>::ONE; 5];
        let rep = dec_z
            .decode_into(&[4i8, -3, 2, -1, 5], &mut out, &mut ws)
            .expect("ok");
        assert_eq!(out, [Elem::<Gf1>::ZERO; 5]);
        assert_eq!(rep.score, Score::Integer(4));
        assert!(rep.certified_ml);

        let err = dec_z
            .decode_into(&[inf, -inf, 1, 2, 3], &mut out, &mut ws)
            .expect_err("known 1 in zero code");
        assert_eq!(err, Error::EmptySupport { coordinate: 1 });
    }

    // k == n (full space, n = 5) from identity G, redundant G, empty H, zero H, and BinaryCode.
    let code_full =
        BinaryCode::from_parity_check(BitMatrix::zeros(0, 5).expect("0x5")).expect("full code");
    for dec_f in [
        OsdDecoder::from_generator(BitMatrix::identity(5).expect("id5"), OsdConfig::new(5))
            .expect("id5 g"),
        OsdDecoder::from_generator(red_id5, OsdConfig::new(5)).expect("red g"),
        OsdDecoder::from_parity_check(BitMatrix::zeros(0, 5).expect("0x5"), OsdConfig::new(5))
            .expect("empty h"),
        OsdDecoder::from_parity_check(BitMatrix::zeros(3, 5).expect("3x5"), OsdConfig::new(5))
            .expect("zero h"),
        OsdDecoder::from_code(&code_full, OsdConfig::new(5)).expect("code full"),
    ] {
        assert_eq!(dec_f.length(), 5);
        assert_eq!(dec_f.dimension(), 5);
        let mut ws = dec_f.workspace::<i16>().expect("ws");
        let mut out = [Elem::<Gf1>::ZERO; 5];
        let rep = dec_f
            .decode_into(
                &[-10i16, 20, -30, 0, -<i16 as Llr>::INFINITY],
                &mut out,
                &mut ws,
            )
            .expect("ok");
        assert!(rep.score.is_zero());
        assert!(rep.certified_ml);
        assert_eq!(
            out,
            [
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ONE,
            ]
        );
    }

    // GeometryOverflow & ReserveFailed triggers without allocating giant buffers.
    let big_zero = BitMatrix::zeros(0, usize::MAX).expect("0 x MAX matrix metadata only");
    let dec_big_z = OsdDecoder::from_generator(big_zero, OsdConfig::new(0)).expect("big zero plan");
    assert_eq!(
        dec_big_z.workspace::<i8>().expect_err("i8 overflow"),
        Error::GeometryOverflow {
            rows: usize::MAX,
            cols: 63,
        }
    );
    assert_eq!(
        dec_big_z.workspace::<i16>().expect_err("i16 overflow"),
        Error::GeometryOverflow {
            rows: usize::MAX,
            cols: 16_383,
        }
    );
    assert_eq!(
        dec_big_z.workspace::<f32>().expect_err("f32 reserve fail"),
        Error::ReserveFailed { bytes: usize::MAX }
    );

    let big_full = BitMatrix::zeros(0, usize::MAX).expect("0 x MAX check metadata only");
    let cfg_big = OsdConfig::new(usize::MAX);
    let dec_big_f = OsdDecoder::from_parity_check(big_full, cfg_big).expect("big full plan");
    assert_eq!(
        dec_big_f.workspace::<i16>().expect_err("i16 overflow"),
        Error::GeometryOverflow {
            rows: usize::MAX,
            cols: 16_383,
        }
    );

    // Parallel empty / zero-length batch edge cases.
    #[cfg(feature = "parallel")]
    {
        let mut empty_ws: [reliability_engine::osd::Workspace<f32>; 0] = [];
        let mut empty_res = [];
        dec_big_z.decode_batch_par_into(&[], &mut empty_ws, &mut [], &mut empty_res);

        let empty_mat = BitMatrix::zeros(0, 0).expect("0x0");
        let dec0 = OsdDecoder::from_generator(empty_mat, OsdConfig::new(0)).expect("dec0");
        let mut ws0 = [dec0.workspace::<i8>().expect("ws")];
        let mut res0 = [Err(Error::NoCandidate)];
        dec0.decode_batch_par_into(&[], &mut ws0, &mut [], &mut res0);
        assert!(res0[0].is_ok());
    }
}

#[test]
fn chase_and_gmd_accessors_zero_len_overflow_and_max_trials_one() {
    // GeometryOverflow / ReserveFailed in Chase & GMD workspace builders.
    let mock_bin = MockLenDecoder::<Gf1>::new(usize::MAX);
    let chase_big = BinaryDecoder::new(&mock_bin, BinaryConfig::chase_ii(0), classify_fixture);
    assert_eq!(
        chase_big.workspace::<i8>().expect_err("overflow"),
        DecodeError::Engine(Error::GeometryOverflow {
            rows: usize::MAX,
            cols: 63,
        })
    );
    let gmd_big = GmdDecoder::new(
        &mock_bin,
        GmdConfig::new(Schedule::Consecutive { max_erasures: 0 }),
        classify_fixture,
    );
    assert_eq!(
        gmd_big.binary_workspace::<i16>().expect_err("overflow"),
        DecodeError::Engine(Error::GeometryOverflow {
            rows: usize::MAX,
            cols: 16_383,
        })
    );

    let mock_qary = MockLenDecoder::<Gf8>::new(usize::MAX / 2);
    let qchase_big = QaryDecoder::new(
        &mock_qary,
        QaryConfig::new(0, NonZeroUsize::new(2).expect("nz")),
        classify_fixture,
    );
    assert_eq!(
        qchase_big.workspace().expect_err("reserve fail"),
        DecodeError::Engine(Error::ReserveFailed {
            bytes: usize::MAX / 2,
        })
    );
    let qgmd_big = GmdDecoder::new(
        &mock_qary,
        GmdConfig::new(Schedule::Consecutive { max_erasures: 0 }),
        classify_fixture,
    );
    assert_eq!(
        qgmd_big.qary_workspace().expect_err("reserve fail"),
        DecodeError::Engine(Error::ReserveFailed {
            bytes: usize::MAX / 2,
        })
    );

    // n == 0 across Binary & Qary Chase and GMD + accessors + Debug + Clone/Copy.
    let zero_bin = MockLenDecoder::<Gf1>::new(0);
    let bcfg0 = BinaryConfig::prefixes(0, PrefixStep::All);
    assert_eq!(bcfg0.pattern.positions(), 0);
    let bchase0 = BinaryDecoder::new(&zero_bin, bcfg0, classify_fixture);
    assert_eq!(bchase0.code().length(), 0);
    assert_eq!(bchase0.decoder().code().length(), 0);
    assert_eq!(bchase0.config(), bcfg0);
    assert!(!format!("{bchase0:?}").is_empty());
    let mut bws0 = bchase0.workspace::<i8>().expect("ws");
    assert!(!format!("{bws0:?}").is_empty());
    let brep0 = bchase0.decode_into(&[], &mut [], &mut bws0).expect("n=0");
    assert_eq!(brep0.attempted_trials, 0);
    assert_eq!(brep0.termination, Termination::CertifiedMl);

    let gcfg0 = GmdConfig::new(Schedule::Consecutive { max_erasures: 0 });
    assert_eq!(gcfg0.decision, Decision::default());
    let bgmd0 = GmdDecoder::new(&zero_bin, gcfg0, classify_fixture);
    let bgmd0_copy = bgmd0;
    assert_eq!(bgmd0_copy.code().length(), 0);
    assert_eq!(bgmd0_copy.config(), &gcfg0);
    assert!(!format!("{bgmd0:?}").is_empty());
    let mut bgws0 = bgmd0.binary_workspace::<f32>().expect("ws");
    assert!(!format!("{bgws0:?}").is_empty());
    let bgrep0 = bgmd0
        .decode_binary_into(&[], &mut [], &mut bgws0)
        .expect("n=0");
    assert_eq!(bgrep0.attempted_trials, 0);
    assert!(bgrep0.score.is_zero());

    let zero_qary = MockLenDecoder::<Gf8>::new(0);
    let eta2 = NonZeroUsize::new(2).expect("nz");
    let qcfg0 = QaryConfig::new(0, eta2);
    let qchase0 = QaryDecoder::new(&zero_qary, qcfg0, classify_fixture);
    assert_eq!(qchase0.code().length(), 0);
    assert_eq!(qchase0.decoder().code().length(), 0);
    assert_eq!(qchase0.config(), qcfg0);
    assert!(!format!("{qchase0:?}").is_empty());
    let mut qws0 = qchase0.workspace().expect("qws");
    assert!(!format!("{qws0:?}").is_empty());
    let qview0 = QaryView::<Gf8>::from_normalized(&[]).expect("empty view");
    let qrep0 = qchase0
        .decode_into(qview0, &mut [], &mut qws0)
        .expect("qary n=0");
    assert_eq!(qrep0.attempted_trials, 0);
    assert!(qrep0.certified_ml);

    let qgmd0 = GmdDecoder::new(&zero_qary, gcfg0, classify_fixture);
    let mut qgws0 = qgmd0.qary_workspace().expect("qgws");
    assert!(!format!("{qgws0:?}").is_empty());
    let qgrep0 = qgmd0
        .decode_qary_into(qview0, &mut [], &mut qgws0)
        .expect("qary gmd n=0");
    assert_eq!(qgrep0.attempted_trials, 0);
    assert!(qgrep0.score.is_zero());

    // max_trials = 1 on w = 1 Chase & GMD when trial 0 misses (eHamming(8,4), 2 errors > radius 1).
    let eham8 = BinaryBoundedDecoder::extended_hamming8_4();
    let max1 = Limits::unbounded().with_max_trials(NonZeroUsize::new(1).expect("nz"));
    let chase_m1 = BinaryDecoder::new(
        &eham8,
        BinaryConfig::chase_ii(1).with_limits(max1),
        classify_fixture,
    );
    let mut ws_c1 = chase_m1.workspace::<i8>().expect("ws");
    let sentinel8 = [Elem::<Gf1>::ONE; 8];
    let mut out8 = sentinel8;
    let err_c1 = chase_m1
        .decode_into(&[-1i8, -2, 10, 10, 10, 10, 10, 10], &mut out8, &mut ws_c1)
        .expect_err("budget exhausted at trial 1");
    assert_eq!(
        err_c1,
        DecodeError::Engine(Error::BudgetExhausted { attempted: 1 })
    );
    assert_eq!(out8, sentinel8);

    let gmd_m1 = GmdDecoder::new(
        &eham8,
        GmdConfig::new(Schedule::Consecutive { max_erasures: 1 }).with_limits(max1),
        classify_fixture,
    );
    let mut ws_g1 = gmd_m1.binary_workspace::<i8>().expect("ws");
    let err_g1 = gmd_m1
        .decode_binary_into(&[-1i8, -2, 10, 10, 10, 10, 10, 10], &mut out8, &mut ws_g1)
        .expect_err("gmd budget exhausted at trial 1");
    assert_eq!(
        err_g1,
        DecodeError::Engine(Error::BudgetExhausted { attempted: 1 })
    );
    assert_eq!(out8, sentinel8);

    // Non-empty Binary & Qary Chase / GMD accessors and Pattern variants.
    let rs = Rs7_3Gf8::new();
    let q_nonempty = QaryDecoder::new(&rs, QaryConfig::new(2, eta2), classify_fixture);
    assert_eq!(q_nonempty.code().length(), 7);
    assert!(matches!(
        BinaryConfig::chase_ii(2).pattern,
        Pattern::AllSubsets { positions: 2 }
    ));
}

#[test]
#[should_panic(expected = "exceeds code dimension")]
fn osd_from_generator_order_panic() {
    let _ = OsdDecoder::from_generator(BitMatrix::zeros(0, 4).expect("0x4"), OsdConfig::new(1));
}

#[test]
#[should_panic(expected = "exceeds code dimension")]
fn osd_from_parity_check_order_panic() {
    let _ = OsdDecoder::from_parity_check(BitMatrix::identity(4).expect("id4"), OsdConfig::new(1));
}

#[test]
#[should_panic(expected = "exceeds code dimension")]
fn osd_from_code_order_panic() {
    let code = BinaryCode::from_generator(BitMatrix::zeros(0, 4).expect("0x4")).expect("c");
    let _ = OsdDecoder::from_code(&code, OsdConfig::new(1));
}

#[test]
#[should_panic(expected = "invalid for code length")]
fn osd_invalid_min_distance_panic() {
    let lim = Limits::unbounded().with_min_distance(NonZeroUsize::new(5).expect("nz"));
    let _ = OsdDecoder::from_generator(
        BitMatrix::identity(4).expect("id4"),
        OsdConfig::new(1).with_limits(lim),
    );
}

#[test]
#[should_panic(expected = "invalid for code length")]
fn osd_zero_len_min_distance_panic() {
    let lim = Limits::unbounded().with_min_distance(NonZeroUsize::new(1).expect("nz"));
    let _ = OsdDecoder::from_generator(
        BitMatrix::zeros(0, 0).expect("0x0"),
        OsdConfig::new(0).with_limits(lim),
    );
}

#[test]
#[should_panic(expected = "observation length")]
fn osd_decode_into_obs_len_panic() {
    let dec = OsdDecoder::from_generator(BitMatrix::identity(4).expect("id4"), OsdConfig::new(1))
        .expect("dec");
    let mut ws = dec.workspace::<i8>().expect("ws");
    let mut out = [Elem::<Gf1>::ZERO; 4];
    let _ = dec.decode_into(&[1i8; 3], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "output length")]
fn osd_decode_into_out_len_panic() {
    let dec = OsdDecoder::from_generator(BitMatrix::identity(4).expect("id4"), OsdConfig::new(1))
        .expect("dec");
    let mut ws = dec.workspace::<i8>().expect("ws");
    let mut out = [Elem::<Gf1>::ZERO; 3];
    let _ = dec.decode_into(&[1i8; 4], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "incompatible geometry")]
fn osd_decode_into_ws_geom_panic() {
    let dec4 = OsdDecoder::from_generator(BitMatrix::identity(4).expect("id4"), OsdConfig::new(1))
        .expect("dec4");
    let dec5 = OsdDecoder::from_generator(BitMatrix::identity(5).expect("id5"), OsdConfig::new(1))
        .expect("dec5");
    let mut ws4 = dec4.workspace::<i8>().expect("ws4");
    let mut out = [Elem::<Gf1>::ZERO; 5];
    let _ = dec5.decode_into(&[1i8; 5], &mut out, &mut ws4);
}

#[test]
#[should_panic(expected = "exceeds workspace order capacity")]
fn osd_decode_into_ws_order_panic() {
    let dec1 = OsdDecoder::from_generator(BitMatrix::identity(4).expect("id4"), OsdConfig::new(1))
        .expect("dec1");
    let dec3 = OsdDecoder::from_generator(BitMatrix::identity(4).expect("id4"), OsdConfig::new(3))
        .expect("dec3");
    let mut ws1 = dec1.workspace::<i8>().expect("ws1");
    let mut out = [Elem::<Gf1>::ZERO; 4];
    let _ = dec3.decode_into(&[1i8; 4], &mut out, &mut ws1);
}

#[test]
#[should_panic(expected = "is smaller than required")]
fn osd_decode_bits_into_short_out_panic() {
    let dec = OsdDecoder::from_generator(BitMatrix::identity(9).expect("id9"), OsdConfig::new(1))
        .expect("dec");
    let mut ws = dec.workspace::<i8>().expect("ws");
    let mut out = [0u8; 1];
    let _ = dec.decode_bits_into(&[1i8; 9], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "channels length")]
fn osd_batch_channels_len_panic() {
    let dec = OsdDecoder::from_generator(BitMatrix::identity(4).expect("id4"), OsdConfig::new(1))
        .expect("dec");
    let mut ws = [dec.workspace::<i8>().expect("ws")];
    let mut out = [Elem::<Gf1>::ZERO; 4];
    let mut res = [Err(Error::NoCandidate)];
    dec.decode_batch_into(&[1i8; 3], &mut ws, &mut out, &mut res);
}

#[test]
#[should_panic(expected = "output length")]
fn osd_batch_out_len_panic() {
    let dec = OsdDecoder::from_generator(BitMatrix::identity(4).expect("id4"), OsdConfig::new(1))
        .expect("dec");
    let mut ws = [dec.workspace::<i8>().expect("ws")];
    let mut out = [Elem::<Gf1>::ZERO; 3];
    let mut res = [Err(Error::NoCandidate)];
    dec.decode_batch_into(&[1i8; 4], &mut ws, &mut out, &mut res);
}

#[test]
#[should_panic(expected = "results length")]
fn osd_batch_results_len_panic() {
    let dec = OsdDecoder::from_generator(BitMatrix::identity(4).expect("id4"), OsdConfig::new(1))
        .expect("dec");
    let mut ws = [dec.workspace::<i8>().expect("ws")];
    let mut out = [Elem::<Gf1>::ZERO; 4];
    let mut res = [];
    dec.decode_batch_into(&[1i8; 4], &mut ws, &mut out, &mut res);
}

#[cfg(feature = "parallel")]
#[test]
#[should_panic(expected = "channels length")]
fn osd_batch_par_channels_len_panic() {
    let dec = OsdDecoder::from_generator(BitMatrix::identity(4).expect("id4"), OsdConfig::new(1))
        .expect("dec");
    let mut ws = [dec.workspace::<i8>().expect("ws")];
    let mut out = [Elem::<Gf1>::ZERO; 4];
    let mut res = [Err(Error::NoCandidate)];
    dec.decode_batch_par_into(&[1i8; 3], &mut ws, &mut out, &mut res);
}

#[test]
#[should_panic(expected = "exceeds code length")]
fn chase_binary_positions_panic() {
    let inner = BinaryBoundedDecoder::repetition3();
    let _ = BinaryDecoder::new(&inner, BinaryConfig::chase_ii(4), classify_fixture);
}

#[test]
#[should_panic(expected = "observation length")]
fn chase_binary_obs_len_panic() {
    let inner = BinaryBoundedDecoder::repetition3();
    let dec = BinaryDecoder::new(&inner, BinaryConfig::chase_ii(1), classify_fixture);
    let mut ws = dec.workspace::<i8>().expect("ws");
    let mut out = [Elem::<Gf1>::ZERO; 3];
    let _ = dec.decode_into(&[1i8; 2], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "output length")]
fn chase_binary_out_len_panic() {
    let inner = BinaryBoundedDecoder::repetition3();
    let dec = BinaryDecoder::new(&inner, BinaryConfig::chase_ii(1), classify_fixture);
    let mut ws = dec.workspace::<i8>().expect("ws");
    let mut out = [Elem::<Gf1>::ZERO; 2];
    let _ = dec.decode_into(&[1i8; 3], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "workspace code length")]
fn chase_binary_ws_len_panic() {
    let d3 = BinaryBoundedDecoder::repetition3();
    let d7 = BinaryBoundedDecoder::hamming7_4();
    let c3 = BinaryDecoder::new(&d3, BinaryConfig::chase_ii(1), classify_fixture);
    let c7 = BinaryDecoder::new(&d7, BinaryConfig::chase_ii(1), classify_fixture);
    let mut ws3 = c3.workspace::<i8>().expect("ws3");
    let mut out = [Elem::<Gf1>::ZERO; 7];
    let _ = c7.decode_into(&[1i8; 7], &mut out, &mut ws3);
}

#[test]
#[should_panic(expected = "workspace supports at most")]
fn chase_binary_ws_positions_panic() {
    let inner = BinaryBoundedDecoder::hamming7_4();
    let c1 = BinaryDecoder::new(&inner, BinaryConfig::chase_ii(1), classify_fixture);
    let c3 = BinaryDecoder::new(&inner, BinaryConfig::chase_ii(3), classify_fixture);
    let mut ws1 = c1.workspace::<i8>().expect("ws1");
    let mut out = [Elem::<Gf1>::ZERO; 7];
    let _ = c3.decode_into(&[1i8; 7], &mut out, &mut ws1);
}

#[test]
#[should_panic(expected = "retained_symbols must be >= 2")]
fn chase_qary_retained_one_panic() {
    let rs = Rs7_3Gf8::new();
    let cfg = QaryConfig::new(1, NonZeroUsize::new(1).expect("nz"));
    let _ = QaryDecoder::new(&rs, cfg, classify_fixture);
}

#[test]
#[should_panic(expected = "exceeds field order")]
fn chase_qary_retained_too_large_panic() {
    let rs = Rs7_3Gf8::new();
    let cfg = QaryConfig::new(1, NonZeroUsize::new(9).expect("nz"));
    let _ = QaryDecoder::new(&rs, cfg, classify_fixture);
}

#[test]
#[should_panic(expected = "exceeds code length")]
fn chase_qary_positions_panic() {
    let rs = Rs7_3Gf8::new();
    let cfg = QaryConfig::new(8, NonZeroUsize::new(2).expect("nz"));
    let _ = QaryDecoder::new(&rs, cfg, classify_fixture);
}

#[test]
#[should_panic(expected = "observation row count")]
fn chase_qary_obs_rows_panic() {
    let rs = Rs7_3Gf8::new();
    let dec = QaryDecoder::new(
        &rs,
        QaryConfig::new(1, NonZeroUsize::new(2).expect("nz")),
        classify_fixture,
    );
    let mut ws = dec.workspace().expect("ws");
    let view = QaryView::<Gf8>::from_normalized(&[0.0f32; 8]).expect("1 row");
    let mut out = [Elem::<Gf8>::ZERO; 7];
    let _ = dec.decode_into(view, &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "workspace code length")]
fn chase_qary_ws_len_panic() {
    let m3 = MockLenDecoder::<Gf8>::new(3);
    let m7 = MockLenDecoder::<Gf8>::new(7);
    let eta2 = NonZeroUsize::new(2).expect("nz");
    let c3 = QaryDecoder::new(&m3, QaryConfig::new(1, eta2), classify_fixture);
    let c7 = QaryDecoder::new(&m7, QaryConfig::new(1, eta2), classify_fixture);
    let mut ws3 = c3.workspace().expect("ws3");
    let view = QaryView::<Gf8>::from_normalized(&[0.0f32; 56]).expect("7 rows");
    let mut out = [Elem::<Gf8>::ZERO; 7];
    let _ = c7.decode_into(view, &mut out, &mut ws3);
}

#[test]
#[should_panic(expected = "positions, config requires")]
fn chase_qary_ws_positions_panic() {
    let rs = Rs7_3Gf8::new();
    let eta2 = NonZeroUsize::new(2).expect("nz");
    let c1 = QaryDecoder::new(&rs, QaryConfig::new(1, eta2), classify_fixture);
    let c3 = QaryDecoder::new(&rs, QaryConfig::new(3, eta2), classify_fixture);
    let mut ws1 = c1.workspace().expect("ws1");
    let view = QaryView::<Gf8>::from_normalized(&[0.0f32; 56]).expect("7 rows");
    let mut out = [Elem::<Gf8>::ZERO; 7];
    let _ = c3.decode_into(view, &mut out, &mut ws1);
}

#[test]
#[should_panic(expected = "retained symbols, config requires")]
fn chase_qary_ws_retained_panic() {
    let rs = Rs7_3Gf8::new();
    let c2 = QaryDecoder::new(
        &rs,
        QaryConfig::new(1, NonZeroUsize::new(2).expect("nz")),
        classify_fixture,
    );
    let c4 = QaryDecoder::new(
        &rs,
        QaryConfig::new(1, NonZeroUsize::new(4).expect("nz")),
        classify_fixture,
    );
    let mut ws2 = c2.workspace().expect("ws2");
    let view = QaryView::<Gf8>::from_normalized(&[0.0f32; 56]).expect("7 rows");
    let mut out = [Elem::<Gf8>::ZERO; 7];
    let _ = c4.decode_into(view, &mut out, &mut ws2);
}

#[test]
#[should_panic(expected = "length-0 code requires Schedule::Consecutive")]
fn gmd_zero_len_bad_schedule_panic() {
    let m0 = MockLenDecoder::<Gf1>::new(0);
    let cfg = GmdConfig::new(Schedule::Consecutive { max_erasures: 1 });
    let _ = GmdDecoder::new(&m0, cfg, classify_fixture);
}

#[test]
#[should_panic(expected = "length-0 code requires Decision::Likelihood")]
fn gmd_zero_len_forney_panic() {
    let m0 = MockLenDecoder::<Gf1>::new(0);
    let cfg = GmdConfig::new(Schedule::Consecutive { max_erasures: 0 })
        .with_decision(Decision::Forney { threshold: 1.0 });
    let _ = GmdDecoder::new(&m0, cfg, classify_fixture);
}

#[test]
#[should_panic(expected = "schedule min_distance")]
fn gmd_schedule_min_distance_too_large_panic() {
    let rep3 = BinaryBoundedDecoder::repetition3();
    let sched = Schedule::ParityMatched {
        min_distance: NonZeroUsize::new(4).expect("nz"),
        include_zero: false,
    };
    let _ = GmdDecoder::new(&rep3, GmdConfig::new(sched), classify_fixture);
}

#[test]
#[should_panic(expected = "contradicts schedule min_distance")]
fn gmd_limits_contradict_schedule_panic() {
    let rep3 = BinaryBoundedDecoder::repetition3();
    let sched = Schedule::ParityMatched {
        min_distance: NonZeroUsize::new(3).expect("nz"),
        include_zero: false,
    };
    let lim = Limits::unbounded().with_min_distance(NonZeroUsize::new(2).expect("nz"));
    let _ = GmdDecoder::new(
        &rep3,
        GmdConfig::new(sched).with_limits(lim),
        classify_fixture,
    );
}

#[test]
#[should_panic(expected = "exceeds code length")]
fn gmd_consecutive_too_large_panic() {
    let rep3 = BinaryBoundedDecoder::repetition3();
    let sched = Schedule::Consecutive { max_erasures: 4 };
    let _ = GmdDecoder::new(&rep3, GmdConfig::new(sched), classify_fixture);
}

#[test]
#[should_panic(expected = "must be finite and positive")]
fn gmd_forney_nonpositive_threshold_panic() {
    let rep3 = BinaryBoundedDecoder::repetition3();
    let sched = Schedule::ParityMatched {
        min_distance: NonZeroUsize::new(3).expect("nz"),
        include_zero: false,
    };
    let cfg = GmdConfig::new(sched).with_decision(Decision::Forney { threshold: 0.0 });
    let _ = GmdDecoder::new(&rep3, cfg, classify_fixture);
}

#[test]
#[should_panic(expected = "must be finite and positive")]
fn gmd_forney_infinite_threshold_panic() {
    let rep3 = BinaryBoundedDecoder::repetition3();
    let sched = Schedule::ParityMatched {
        min_distance: NonZeroUsize::new(3).expect("nz"),
        include_zero: false,
    };
    let cfg = GmdConfig::new(sched).with_decision(Decision::Forney {
        threshold: f32::INFINITY,
    });
    let _ = GmdDecoder::new(&rep3, cfg, classify_fixture);
}

#[test]
#[should_panic(expected = "requires Schedule::ParityMatched")]
fn gmd_forney_requires_parity_matched_panic() {
    let rep3 = BinaryBoundedDecoder::repetition3();
    let cfg = GmdConfig::new(Schedule::Consecutive { max_erasures: 2 })
        .with_decision(Decision::Forney { threshold: 1.0 });
    let _ = GmdDecoder::new(&rep3, cfg, classify_fixture);
}

#[test]
#[should_panic(expected = "workspace prepared for length")]
fn gmd_binary_ws_len_panic() {
    let rep3 = BinaryBoundedDecoder::repetition3();
    let ham7 = BinaryBoundedDecoder::hamming7_4();
    let g3 = GmdDecoder::new(
        &rep3,
        GmdConfig::new(Schedule::Consecutive { max_erasures: 1 }),
        classify_fixture,
    );
    let g7 = GmdDecoder::new(
        &ham7,
        GmdConfig::new(Schedule::Consecutive { max_erasures: 1 }),
        classify_fixture,
    );
    let mut ws3 = g3.binary_workspace::<i8>().expect("ws3");
    let mut out7 = [Elem::<Gf1>::ZERO; 7];
    let _ = g7.decode_binary_into(&[1i8; 7], &mut out7, &mut ws3);
}

#[test]
#[should_panic(expected = "workspace prepared for length")]
fn gmd_qary_ws_len_panic() {
    let m3 = MockLenDecoder::<Gf8>::new(3);
    let m7 = MockLenDecoder::<Gf8>::new(7);
    let g3 = GmdDecoder::new(
        &m3,
        GmdConfig::new(Schedule::Consecutive { max_erasures: 1 }),
        classify_fixture,
    );
    let g7 = GmdDecoder::new(
        &m7,
        GmdConfig::new(Schedule::Consecutive { max_erasures: 1 }),
        classify_fixture,
    );
    let mut ws3 = g3.qary_workspace().expect("ws3");
    let view7 = QaryView::<Gf8>::from_normalized(&[0.0f32; 56]).expect("7 rows");
    let mut out7 = [Elem::<Gf8>::ZERO; 7];
    let _ = g7.decode_qary_into(view7, &mut out7, &mut ws3);
}

#[test]
fn osd_zero_plan_f32_and_redundant_check_from_code() {
    // Plan::Zero (k == 0, n == 5) with f32 non-known negative LLRs and -INFINITY EmptySupport.
    let dec_zero =
        OsdDecoder::from_generator(BitMatrix::zeros(0, 5).expect("0x5"), OsdConfig::new(0))
            .expect("zero dec");
    let mut ws_zero = dec_zero.workspace::<f32>().expect("ws f32");
    let mut out_zero = [Elem::<Gf1>::ONE; 5];
    let rep_zero = dec_zero
        .decode_into(
            &[4.0f32, -3.5, 0.0, -1.25, 5.0],
            &mut out_zero,
            &mut ws_zero,
        )
        .expect("zero f32 ok");
    assert_eq!(out_zero, [Elem::<Gf1>::ZERO; 5]);
    assert!(rep_zero.certified_ml);
    assert_eq!(
        dec_zero.decode_into(
            &[1.0f32, -f32::INFINITY, 2.0, -0.5, 3.0],
            &mut out_zero,
            &mut ws_zero,
        ),
        Err(Error::EmptySupport { coordinate: 1 })
    );

    // OsdDecoder::from_code with h < k and redundant H matrix rows (h_mat.rows() > h).
    let mut red_h = BitMatrix::zeros(4, 7).expect("4x7");
    let p = [[1u8, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    for (r, p_row) in p.iter().enumerate() {
        for (c, &bit) in p_row.iter().enumerate() {
            if bit == 1 {
                red_h.set(c, r, true);
            }
        }
    }
    for c in 0..3 {
        red_h.set(c, 4 + c, true);
    }
    for c in 0..7 {
        red_h.set(3, c, red_h.get(0, c) ^ red_h.get(1, c));
    }
    let code_red_h = BinaryCode::from_parity_check(red_h).expect("hamming redundant H");
    assert_eq!(code_red_h.parity_check().expect("h").rows(), 4);
    let dec_red = OsdDecoder::from_code(&code_red_h, OsdConfig::new(1)).expect("from_code ok");
    let mut ws_red = dec_red.workspace::<i8>().expect("ws");
    let mut out7 = [Elem::<Gf1>::ZERO; 7];
    let rep7 = dec_red
        .decode_into(&[10i8, 10, 10, 10, 10, 10, -2], &mut out7, &mut ws_red)
        .expect("decode ok");
    assert_eq!(out7, [Elem::<Gf1>::ZERO; 7]);
    assert!(rep7.certified_ml);
}

#[test]
fn gmd_clone_fatal_workspace_and_inner_error() {
    let rep3_ok = BinaryBoundedDecoder::repetition3();
    let gcfg = GmdConfig::new(Schedule::Consecutive { max_erasures: 1 });
    let gmd_ok = GmdDecoder::new(&rep3_ok, gcfg, classify_fixture);
    let tag = String::from("tag");
    let gmd_cloneable = GmdDecoder::new(&rep3_ok, gcfg, move |err: &FixtureError| {
        let _ = &tag;
        classify_fixture(err)
    });
    let gmd_cloned = gmd_cloneable.clone();
    assert_eq!(gmd_cloned.code().length(), 3);
    assert_eq!(gmd_cloned.config(), &gcfg);

    let mut ws3 = gmd_ok.binary_workspace::<i8>().expect("ws3");

    let mut rep3_fatal = BinaryBoundedDecoder::repetition3();
    rep3_fatal.fail_allocation = true;
    let gmd_fatal = GmdDecoder::new(&rep3_fatal, gcfg, classify_fixture);
    assert_eq!(
        gmd_fatal
            .binary_workspace::<i8>()
            .expect_err("ws alloc fail"),
        DecodeError::Inner(FixtureError::AllocationFailed)
    );

    let mut out3 = [Elem::<Gf1>::ZERO; 3];
    let err = gmd_fatal
        .decode_binary_into(&[5i8, 5, 5], &mut out3, &mut ws3)
        .expect_err("fatal trial error");
    assert_eq!(err, DecodeError::Inner(FixtureError::AllocationFailed));

    // Exercise i16 and f32 binary GMD instantiations, including subnormal Forney threshold
    // and SearchComplete vs CertifiedMl across Llr types.
    let gcfg_forney_sub = GmdConfig::new(Schedule::ParityMatched {
        min_distance: NonZeroUsize::new(3).expect("nz"),
        include_zero: true,
    })
    .with_decision(Decision::Forney { threshold: 1.0e-40 });
    let gmd_i16 = GmdDecoder::new(&rep3_ok, gcfg_forney_sub, classify_fixture);
    let mut ws_i16 = gmd_i16.binary_workspace::<i16>().expect("ws i16");
    let rep_f_i16 = gmd_i16
        .decode_binary_into(&[10i16, 10, 10], &mut out3, &mut ws_i16)
        .expect("forney subnormal i16");
    assert_eq!(out3, [Elem::<Gf1>::ZERO; 3]);
    assert_eq!(rep_f_i16.termination, Termination::CertifiedForney);

    let mut ws_f32 = gmd_i16.binary_workspace::<f32>().expect("ws f32");
    let rep_f_f32 = gmd_i16
        .decode_binary_into(&[1.0e-40f32, 1.0, 1.0], &mut out3, &mut ws_f32)
        .expect("forney subnormal f32");
    assert_eq!(out3, [Elem::<Gf1>::ZERO; 3]);
    assert_eq!(rep_f_f32.termination, Termination::CertifiedForney);

    let err_f_f32 = gmd_fatal
        .decode_binary_into(&[5.0f32, 5.0, 5.0], &mut out3, &mut ws_f32)
        .expect_err("fatal f32");
    assert_eq!(
        err_f_f32,
        DecodeError::Inner(FixtureError::AllocationFailed)
    );
}

#[test]
#[should_panic(expected = "observation length")]
fn gmd_binary_obs_len_panic() {
    let rep3 = BinaryBoundedDecoder::repetition3();
    let gmd = GmdDecoder::new(
        &rep3,
        GmdConfig::new(Schedule::Consecutive { max_erasures: 1 }),
        classify_fixture,
    );
    let mut ws3 = gmd.binary_workspace::<i8>().expect("ws3");
    let mut out3 = [Elem::<Gf1>::ZERO; 3];
    let _ = gmd.decode_binary_into(&[1i8; 2], &mut out3, &mut ws3);
}

#[test]
#[should_panic(expected = "output length")]
fn gmd_binary_out_len_panic() {
    let rep3 = BinaryBoundedDecoder::repetition3();
    let gmd = GmdDecoder::new(
        &rep3,
        GmdConfig::new(Schedule::Consecutive { max_erasures: 1 }),
        classify_fixture,
    );
    let mut ws3 = gmd.binary_workspace::<i8>().expect("ws3");
    let mut out2 = [Elem::<Gf1>::ZERO; 2];
    let _ = gmd.decode_binary_into(&[1i8; 3], &mut out2, &mut ws3);
}

#[test]
fn chase_binary_prefixes_early_certification() {
    let eham8 = BinaryBoundedDecoder::extended_hamming8_4();
    let lim_d4 = Limits::unbounded().with_min_distance(NonZeroUsize::new(4).expect("nz"));
    let cfg_odd = BinaryConfig::prefixes(3, PrefixStep::Odd).with_limits(lim_d4);
    let cfg_all = BinaryConfig::prefixes(3, PrefixStep::All).with_limits(lim_d4);
    let dec_odd = BinaryDecoder::new(&eham8, cfg_odd, classify_fixture);
    let dec_all = BinaryDecoder::new(&eham8, cfg_all, classify_fixture);
    let mut ws_odd = dec_odd.workspace::<i8>().expect("ws odd");
    let mut ws_all = dec_all.workspace::<i8>().expect("ws all");
    let mut out8 = [Elem::<Gf1>::ONE; 8];

    // Trial 0 CertifiedMl.
    let rep0 = dec_odd
        .decode_into(&[20i8; 8], &mut out8, &mut ws_odd)
        .expect("trial 0 ML");
    assert_eq!(out8, [Elem::<Gf1>::ZERO; 8]);
    assert_eq!(rep0.termination, Termination::CertifiedMl);
    assert_eq!(rep0.attempted_trials, 1);

    // PrefixStep::Odd trial 1 CertifiedMl (weight-2 error coset leader misses trial 0).
    let rep1 = dec_odd
        .decode_into(
            &[-1i8, -2, 120, 120, 120, 120, 120, 120],
            &mut out8,
            &mut ws_odd,
        )
        .expect("PrefixStep::Odd trial 1 ML");
    assert_eq!(out8, [Elem::<Gf1>::ZERO; 8]);
    assert_eq!(rep1.termination, Termination::CertifiedMl);
    assert_eq!(rep1.attempted_trials, 2);
    assert_eq!(rep1.winning_perturbation, 1);

    // Stride loop CertifiedMl under PrefixStep::All: trial 0 misses {0,1}, trial 1 finds {0,1,2,7}
    // (uncertified), trial 2 misses {1,2}, trial 3 finds 0^8 and certifies ML.
    let rep_stride = dec_all
        .decode_into(
            &[-2i8, -3, 1, 120, 120, 120, 120, 120],
            &mut out8,
            &mut ws_all,
        )
        .expect("stride loop ML");
    assert_eq!(out8, [Elem::<Gf1>::ZERO; 8]);
    assert_eq!(rep_stride.termination, Termination::CertifiedMl);
    assert_eq!(rep_stride.attempted_trials, 4);
    assert_eq!(rep_stride.winning_perturbation, 3);
}

#[test]
fn chase_qary_exhaust_fatal_unsupported_and_e_ge_d() {
    let rs = Rs7_3Gf8::new();
    let eta3 = NonZeroUsize::new(3).expect("nz");
    let eta2 = NonZeroUsize::new(2).expect("nz");

    // Exhaust 3^2 = 9 combinations without min_distance to exercise counter rollback,
    // worse-score rejection, and SearchComplete termination.
    let q_exhaust = QaryDecoder::new(&rs, QaryConfig::new(2, eta3), classify_fixture);
    let mut ws_ex = q_exhaust.workspace().expect("ws_ex");
    let mut buf = [-2.0f32; 56];
    for r in 0..7usize {
        buf[r * 8] = 0.0;
    }
    buf[1] = -0.1;
    buf[2] = -0.2;
    buf[8 + 1] = -0.3;
    buf[8 + 2] = -0.4;
    let view_ex = QaryView::<Gf8>::from_normalized(&buf).expect("valid normalized view");
    let mut out_q = [Elem::<Gf8>::ONE; 7];
    let rep_ex = q_exhaust
        .decode_into(view_ex, &mut out_q, &mut ws_ex)
        .expect("exhaust 9 combos");
    assert_eq!(out_q, [Elem::<Gf8>::ZERO; 7]);
    assert_eq!(rep_ex.attempted_trials, 9);
    assert_eq!(rep_ex.termination, Termination::SearchComplete);

    // Inner Fatal disposition in q-ary Chase.
    let mut rs_fatal = Rs7_3Gf8::new();
    rs_fatal.fail_fatal = true;
    let q_fatal = QaryDecoder::new(&rs_fatal, QaryConfig::new(1, eta2), classify_fixture);
    assert_eq!(
        q_fatal
            .decode_into(view_ex, &mut out_q, &mut ws_ex)
            .expect_err("qary chase fatal"),
        DecodeError::Inner(FixtureError::AllocationFailed)
    );

    // Hard word differing at 5 coordinates from 0^7 so p=3 flips {0,1,2}->0 decode 0^7
    // with e == 5 >= min_distance (hits QaryObsCache::certifies_ml e >= d guard).
    let lim_d5 = Limits::unbounded().with_min_distance(NonZeroUsize::new(5).expect("nz"));
    let q_d5 = QaryDecoder::new(
        &rs,
        QaryConfig::new(3, eta2).with_limits(lim_d5),
        classify_fixture,
    );
    let mut ws_d5 = q_d5.workspace().expect("ws_d5");
    let mut buf_d5 = [-2.0f32; 56];
    for r in 0..5usize {
        let sym = r + 1;
        buf_d5[r * 8 + sym] = 0.0;
        buf_d5[r * 8] = -0.1 * ((r + 1) as f32);
    }
    buf_d5[5 * 8] = 0.0;
    buf_d5[6 * 8] = 0.0;
    let view_d5 = QaryView::<Gf8>::from_normalized(&buf_d5).expect("d5 view");
    let rep_d5 = q_d5
        .decode_into(view_d5, &mut out_q, &mut ws_d5)
        .expect("qary d5 search");
    assert_eq!(rep_d5.attempted_trials, 8);

    // Conflicting singleton constraint on coordinate 6 -> unsupported candidates => NoCandidate.
    let mut buf_bad = [-f32::INFINITY; 56];
    for r in 0..6usize {
        buf_bad[r * 8] = 0.0;
    }
    buf_bad[5] = -0.1;
    buf_bad[6 * 8 + 1] = 0.0;
    let view_bad = QaryView::<Gf8>::from_normalized(&buf_bad).expect("bad singleton view");
    assert_eq!(
        q_exhaust
            .decode_into(view_bad, &mut out_q, &mut ws_ex)
            .expect_err("singleton conflict -> NoCandidate"),
        DecodeError::Engine(Error::NoCandidate)
    );
}
