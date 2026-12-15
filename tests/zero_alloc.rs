#![allow(dead_code)]
mod common;

use common::{BinaryBoundedDecoder, FixtureError, Gf8, Rs7_3Gf8};
use core::num::NonZeroUsize;
use fgf::{Elem, FieldElem};
use gfm::bits::BitMatrix;
use linear_code::code::Gf1;
use reliability_engine::chase::{BinaryConfig, BinaryDecoder, PrefixStep, QaryConfig, QaryDecoder};
use reliability_engine::error::{DecodeError, Error};
use reliability_engine::gmd::{Config as GmdConfig, Decision, Decoder as GmdDecoder, Schedule};
use reliability_engine::osd::{Config as OsdConfig, Decoder as OsdDecoder};
use reliability_engine::search::{Limits, TrialDisposition};
use softmetric::llr::Llr;
use softmetric::qary::QarySlab;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::{Mutex, PoisonError};

struct CountingAllocator;

static MEASURE_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static THREAD_ALLOC_STATE: Cell<(bool, usize)> = const { Cell::new((false, 0)) };
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[inline]
fn record_alloc() {
    let _ = THREAD_ALLOC_STATE.try_with(|state| {
        let (active, count) = state.get();
        if active {
            state.set((true, count + 1));
        }
    });
}

// SAFETY:
// MEMORY VALIDITY / ALLOCATOR CONTRACT
// SINCE: Every `GlobalAlloc` method delegates directly to `std::alloc::System` with
// the exact caller-supplied `Layout`, pointer, and `new_size`, while `record_alloc`
// updates only a `const`-initialized thread-local `Cell` via `try_with` without allocating.
// THUS: Global allocator invariants (layout, alignment, zero-initialization, and
// pointer validity) are preserved without re-entrant allocation.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY:
        // MEMORY VALIDITY / ALIGNMENT
        // SINCE: `GlobalAlloc::alloc` callers guarantee non-zero `layout.size()` and valid
        // power-of-two `layout.align()`.
        // THUS: Forwarding `layout` to `System.alloc` satisfies its safety contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY / ALIGNMENT
        // SINCE: `GlobalAlloc::dealloc` callers pass a live pointer allocated by this
        // allocator with the exact matching `layout`.
        // THUS: Forwarding `(ptr, layout)` to `System.dealloc` satisfies its contract.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY:
        // MEMORY VALIDITY / ALIGNMENT
        // SINCE: `GlobalAlloc::alloc_zeroed` callers guarantee non-zero `layout.size()` and
        // valid power-of-two `layout.align()`.
        // THUS: Forwarding `layout` to `System.alloc_zeroed` satisfies its safety contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY:
        // MEMORY VALIDITY / ALIGNMENT
        // SINCE: `GlobalAlloc::realloc` callers pass a live pointer with matching `layout`
        // and non-zero `new_size`.
        // THUS: Forwarding `(ptr, layout, new_size)` to `System.realloc` satisfies its contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct MeasureGuard;

impl Drop for MeasureGuard {
    fn drop(&mut self) {
        let _ = THREAD_ALLOC_STATE.try_with(|state| {
            state.set((false, 0));
        });
    }
}

fn measure_zero_allocs(label: &str, f: impl FnOnce()) {
    let _lock = MEASURE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let _ = std::thread::current().id();
    THREAD_ALLOC_STATE.with(|state| state.set((true, 0)));
    let _guard = MeasureGuard;
    f();
    let allocs = THREAD_ALLOC_STATE.with(|state| state.get().1);
    drop(_guard);
    assert_eq!(allocs, 0, "{label} performed {allocs} heap allocations");
}

fn classify_fixture(err: &FixtureError) -> TrialDisposition {
    match err {
        FixtureError::Undecodable => TrialDisposition::Miss,
        FixtureError::AllocationFailed => TrialDisposition::Fatal,
    }
}

fn hamming7_4_generator() -> BitMatrix {
    let mut g = BitMatrix::zeros(4, 7).expect("4x7");
    let p = [[1u8, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    for (r, row) in p.iter().enumerate() {
        g.set(r, r, true);
        for (c, &bit) in row.iter().enumerate() {
            if bit != 0 {
                g.set(r, 4 + c, true);
            }
        }
    }
    g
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

fn hamming15_11_check() -> BitMatrix {
    let mut h = BitMatrix::zeros(4, 15).expect("4x15");
    for c in 0..15usize {
        for r in 0..4usize {
            if ((c + 1) >> r) & 1 != 0 {
                h.set(r, c, true);
            }
        }
    }
    h
}

fn wide_270_3_generator() -> BitMatrix {
    let mut g = BitMatrix::zeros(3, 270).expect("3x270");
    for r in 0..3usize {
        g.set(r, r, true);
        for c in 3..270usize {
            if ((c >> r) & 1) != 0 || (c + r).is_multiple_of(5) {
                g.set(r, c, true);
            }
        }
    }
    g
}

fn build_varied_i8_frames(n: usize) -> Vec<Vec<i8>> {
    let inf = <i8 as Llr>::INFINITY;
    let mut frames = Vec::with_capacity(6);
    frames.push(vec![8i8; n]);
    frames.push(vec![-8i8; n]);
    let mut perm1 = vec![10i8; n];
    perm1[0] = -1;
    perm1[n / 2] = -2;
    perm1[n - 1] = -3;
    frames.push(perm1);

    let mut perm2 = vec![-12i8; n];
    perm2[1] = 2;
    perm2[n - 2] = 4;
    frames.push(perm2);

    let mut known_ok = vec![6i8; n];
    known_ok[0] = inf;
    known_ok[1] = inf;
    frames.push(known_ok);

    let mut known_bad = vec![inf; n];
    known_bad[n - 1] = -inf;
    frames.push(known_bad);
    frames
}

fn build_varied_i16_frames(n: usize) -> Vec<Vec<i16>> {
    let inf = <i16 as Llr>::INFINITY;
    let mut frames = Vec::with_capacity(6);
    frames.push(vec![200i16; n]);
    frames.push(vec![-200i16; n]);
    let mut perm1 = vec![300i16; n];
    perm1[0] = -15;
    perm1[n / 2] = -25;
    perm1[n - 1] = -40;
    frames.push(perm1);

    let mut perm2 = vec![-250i16; n];
    perm2[2] = 10;
    perm2[n - 1] = 30;
    frames.push(perm2);

    let mut known_ok = vec![150i16; n];
    known_ok[0] = inf;
    frames.push(known_ok);

    let mut known_bad = vec![inf; n];
    known_bad[n - 1] = -inf;
    frames.push(known_bad);
    frames
}

fn build_varied_f32_frames(n: usize) -> Vec<Vec<f32>> {
    let mut frames = Vec::with_capacity(6);
    frames.push(vec![2.5f32; n]);
    frames.push(vec![-2.5f32; n]);
    let mut perm1 = vec![4.0f32; n];
    perm1[0] = -0.25;
    perm1[n / 2] = -0.5;
    perm1[n - 1] = -0.75;
    frames.push(perm1);

    let mut perm2 = vec![-3.5f32; n];
    perm2[1] = 0.2;
    perm2[n - 2] = 0.6;
    frames.push(perm2);

    let mut known_ok = vec![2.0f32; n];
    known_ok[0] = f32::INFINITY;
    frames.push(known_ok);

    let mut known_bad = vec![f32::INFINITY; n];
    known_bad[n - 1] = f32::NEG_INFINITY;
    frames.push(known_bad);
    frames
}

fn verify_osd_zero_alloc_for_type<L: Llr>(dec: &OsdDecoder, frames: &[Vec<L>], label: &str) {
    let n = dec.length();
    let mut ws = dec.workspace::<L>().expect("ws");
    let mut out = vec![Elem::<Gf1>::ZERO; n];
    let mut out_bits = vec![0u8; fgf::ops::bits::bytes_for(n)];

    // Batch setup (3 frames).
    let mut flat = Vec::with_capacity(3 * n);
    for frame in frames.iter().take(3) {
        flat.extend_from_slice(frame);
    }
    let mut batch_ws = [
        dec.workspace::<L>().expect("bws0"),
        dec.workspace::<L>().expect("bws1"),
        dec.workspace::<L>().expect("bws2"),
    ];
    let mut batch_out = vec![Elem::<Gf1>::ZERO; 3 * n];
    let mut batch_res = [
        Err(Error::NoCandidate),
        Err(Error::NoCandidate),
        Err(Error::NoCandidate),
    ];

    // Warmup single & batch frames.
    let _ = dec.decode_into(&frames[0], &mut out, &mut ws);
    let _ = dec.decode_bits_into(&frames[0], &mut out_bits, &mut ws);
    dec.decode_batch_into(&flat, &mut batch_ws, &mut batch_out, &mut batch_res);

    measure_zero_allocs(label, || {
        for frame in frames {
            let r1 = dec.decode_into(black_box(frame), &mut out, &mut ws);
            let _ = black_box(r1);
            let r2 = dec.decode_bits_into(black_box(frame), &mut out_bits, &mut ws);
            let _ = black_box(r2);
        }
        dec.decode_batch_into(
            black_box(&flat),
            &mut batch_ws,
            &mut batch_out,
            &mut batch_res,
        );
    });
}

#[test]
fn osd_steady_state_and_error_recovery_allocate_zero() {
    let generators = [
        (
            "ehamming8_4_gen",
            ehamming8_4_generator(),
            false,
            Some(4usize),
        ),
        ("rm1_4_gen", rm1_4_generator(), false, Some(8usize)),
        (
            "hamming7_4_chk",
            hamming7_4_generator(),
            false,
            Some(3usize),
        ),
        ("hamming15_11_chk", hamming15_11_check(), true, Some(3usize)),
    ];

    for (name, mat, is_check, min_d) in generators {
        let lim = min_d.map_or_else(Limits::unbounded, |d| {
            Limits::unbounded().with_min_distance(NonZeroUsize::new(d).expect("nz"))
        });
        for order in [0usize, 1, 2] {
            let cfg = OsdConfig::new(order).with_limits(lim);
            let dec = if is_check {
                OsdDecoder::from_parity_check(mat.clone(), cfg).expect("from_parity_check")
            } else {
                OsdDecoder::from_generator(mat.clone(), cfg).expect("from_generator")
            };
            let n = dec.length();
            verify_osd_zero_alloc_for_type(
                &dec,
                &build_varied_i8_frames(n),
                &format!("{name}/o{order}/i8"),
            );
            verify_osd_zero_alloc_for_type(
                &dec,
                &build_varied_i16_frames(n),
                &format!("{name}/o{order}/i16"),
            );
            verify_osd_zero_alloc_for_type(
                &dec,
                &build_varied_f32_frames(n),
                &format!("{name}/o{order}/f32"),
            );
        }
    }

    // Wide nibble-LUT path (n = 270, k = 3, h = 267 > 256) and BudgetExhausted recovery.
    let lim_budget = Limits::unbounded().with_max_trials(NonZeroUsize::new(1).expect("nz"));
    let dec_wide =
        OsdDecoder::from_generator(wide_270_3_generator(), OsdConfig::new(2)).expect("wide dec");
    verify_osd_zero_alloc_for_type(&dec_wide, &build_varied_i8_frames(270), "wide270/i8");
    verify_osd_zero_alloc_for_type(&dec_wide, &build_varied_i16_frames(270), "wide270/i16");
    verify_osd_zero_alloc_for_type(&dec_wide, &build_varied_f32_frames(270), "wide270/f32");

    let dec_budget = OsdDecoder::from_generator(
        hamming7_4_generator(),
        OsdConfig::new(2).with_limits(lim_budget),
    )
    .expect("budget dec");
    let mut ws_b = dec_budget.workspace::<i8>().expect("ws");
    let mut out_b = [Elem::<Gf1>::ZERO; 7];
    let budget_obs = [10i8, 10, 10, 1, -4, 4, -4];
    let _ = dec_budget.decode_into(&budget_obs, &mut out_b, &mut ws_b);
    measure_zero_allocs("osd_budget_exhausted", || {
        let err = dec_budget
            .decode_into(black_box(&budget_obs), &mut out_b, &mut ws_b)
            .expect_err("budget exhausted");
        assert!(matches!(err, Error::BudgetExhausted { attempted: 1 }));
    });
}

fn verify_chase_binary_zero_alloc<L: Llr>(
    inner: &BinaryBoundedDecoder,
    cfg: BinaryConfig,
    frames: &[Vec<L>],
    label: &str,
) {
    let n = frames[0].len();
    let dec = BinaryDecoder::new(inner, cfg, classify_fixture);
    let mut ws = dec.workspace::<L>().expect("ws");
    let mut out = vec![Elem::<Gf1>::ZERO; n];
    let _ = dec.decode_into(&frames[0], &mut out, &mut ws);

    measure_zero_allocs(label, || {
        for frame in frames {
            let res = dec.decode_into(black_box(frame), &mut out, &mut ws);
            let _ = black_box(res);
        }
    });
}

#[test]
fn chase_binary_and_qary_steady_state_allocate_zero() {
    let ham7 = BinaryBoundedDecoder::hamming7_4();
    let eham8 = BinaryBoundedDecoder::extended_hamming8_4();
    let d3 = NonZeroUsize::new(3).expect("nz");
    let d4 = NonZeroUsize::new(4).expect("nz");

    let ham_cfgs = [
        BinaryConfig::chase_ii(3).with_limits(Limits::unbounded().with_min_distance(d3)),
        BinaryConfig::prefixes(3, PrefixStep::All),
        BinaryConfig::prefixes(3, PrefixStep::Even),
        BinaryConfig::prefixes(3, PrefixStep::Odd),
    ];
    let i8_7 = build_varied_i8_frames(7);
    let i16_7 = build_varied_i16_frames(7);
    let f32_7 = build_varied_f32_frames(7);
    for (idx, cfg) in ham_cfgs.iter().enumerate() {
        verify_chase_binary_zero_alloc(&ham7, *cfg, &i8_7, &format!("c7_{idx}_i8"));
        verify_chase_binary_zero_alloc(&ham7, *cfg, &i16_7, &format!("c7_{idx}_i16"));
        verify_chase_binary_zero_alloc(&ham7, *cfg, &f32_7, &format!("c7_{idx}_f32"));
    }

    let e8_cfg = BinaryConfig::chase_ii(4).with_limits(Limits::unbounded().with_min_distance(d4));
    let mut e8_frames_i8 = build_varied_i8_frames(8);
    // Include guaranteed misses / NoCandidate (all-known impossible support).
    let inf = <i8 as Llr>::INFINITY;
    e8_frames_i8.push(vec![inf, inf, inf, inf, inf, -inf, 1, 2]);
    verify_chase_binary_zero_alloc(&eham8, e8_cfg, &e8_frames_i8, "c8_i8_no_cand");

    // Q-ary Chase over Rs7_3Gf8.
    let rs = Rs7_3Gf8::new();
    let e = |idx: u128| Elem::<Gf8>::from_index(idx).expect("GF8");
    let cw0 = rs.codewords()[0];
    let cw1 = rs.codewords()[50];
    let d5 = NonZeroUsize::new(5).expect("nz");

    let mut slab_hit = QarySlab::<Gf8>::certain(&cw1).expect("slab");
    {
        let mut vm = slab_hit.as_view_mut();
        let mut r1 = [-4.0f32; 8];
        let t1 = usize::try_from(cw1[1].to_index()).expect("fits");
        r1[(t1 + 1) % 8] = 0.0;
        r1[t1] = -0.3;
        vm.set_row_log_likelihoods(1, &r1).expect("r1");
        let mut r2 = [-5.0f32; 8];
        let t2 = usize::try_from(cw1[2].to_index()).expect("fits");
        r2[(t2 + 2) % 8] = 0.0;
        r2[t2] = -0.4;
        vm.set_row_log_likelihoods(2, &r2).expect("r2");
    }
    let mut slab_miss = QarySlab::<Gf8>::certain(&cw0).expect("slab miss");
    {
        let mut vm = slab_miss.as_view_mut();
        vm.set_row_certain(0, e(1));
        vm.set_row_log_likelihoods(6, &[0.0, -0.5, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0])
            .expect("r6");
    }
    let slab_exact = QarySlab::<Gf8>::certain(&cw0).expect("slab exact");

    for retained in [2usize, 4] {
        let cfg = QaryConfig::new(2, NonZeroUsize::new(retained).expect("nz"))
            .with_limits(Limits::unbounded().with_min_distance(d5));
        let qchase = QaryDecoder::new(&rs, cfg, classify_fixture);
        let mut qws = qchase.workspace().expect("qws");
        let mut out = [e(0); 7];
        let _ = qchase.decode_into(slab_exact.as_view(), &mut out, &mut qws);

        measure_zero_allocs(&format!("qary_chase_eta{retained}"), || {
            let r1 = qchase.decode_into(black_box(slab_exact.as_view()), &mut out, &mut qws);
            let r2 = qchase.decode_into(black_box(slab_hit.as_view()), &mut out, &mut qws);
            let r3 = qchase.decode_into(black_box(slab_miss.as_view()), &mut out, &mut qws);
            assert!(r1.is_ok());
            assert!(r2.is_ok());
            assert_eq!(
                r3.expect_err("no cand"),
                DecodeError::Engine(Error::NoCandidate)
            );
        });
    }
}

fn verify_gmd_binary_zero_alloc<L: Llr>(
    inner: &BinaryBoundedDecoder,
    cfg: GmdConfig,
    frames: &[Vec<L>],
    label: &str,
) {
    let n = frames[0].len();
    let dec = GmdDecoder::new(inner, cfg, classify_fixture);
    let mut ws = dec.binary_workspace::<L>().expect("ws");
    let mut out = vec![Elem::<Gf1>::ZERO; n];
    let _ = dec.decode_binary_into(&frames[0], &mut out, &mut ws);

    measure_zero_allocs(label, || {
        for frame in frames {
            let res = dec.decode_binary_into(black_box(frame), &mut out, &mut ws);
            let _ = black_box(res);
        }
    });
}

#[test]
fn gmd_binary_and_qary_steady_state_allocate_zero() {
    let ham7 = BinaryBoundedDecoder::hamming7_4();
    let eham8 = BinaryBoundedDecoder::extended_hamming8_4();
    let d3 = NonZeroUsize::new(3).expect("nz");
    let d4 = NonZeroUsize::new(4).expect("nz");

    let sched_pm3 = Schedule::ParityMatched {
        min_distance: d3,
        include_zero: false,
    };
    let sched_pm4 = Schedule::ParityMatched {
        min_distance: d4,
        include_zero: true,
    };
    let sched_con = Schedule::Consecutive { max_erasures: 3 };

    let gmd7_cfgs = [
        GmdConfig::new(sched_pm3),
        GmdConfig::new(sched_pm3).with_decision(Decision::Forney { threshold: 1.5 }),
        GmdConfig::new(sched_con).with_limits(Limits::unbounded().with_min_distance(d3)),
    ];
    let i8_7 = build_varied_i8_frames(7);
    let i16_7 = build_varied_i16_frames(7);
    let f32_7 = build_varied_f32_frames(7);
    for (idx, cfg) in gmd7_cfgs.iter().enumerate() {
        verify_gmd_binary_zero_alloc(&ham7, *cfg, &i8_7, &format!("g7_{idx}_i8"));
        verify_gmd_binary_zero_alloc(&ham7, *cfg, &i16_7, &format!("g7_{idx}_i16"));
        verify_gmd_binary_zero_alloc(&ham7, *cfg, &f32_7, &format!("g7_{idx}_f32"));
    }

    let mut e8_frames = build_varied_f32_frames(8);
    e8_frames.push(vec![
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.5,
        0.7,
    ]);
    verify_gmd_binary_zero_alloc(&eham8, GmdConfig::new(sched_pm4), &e8_frames, "g8_lik");
    verify_gmd_binary_zero_alloc(
        &eham8,
        GmdConfig::new(sched_pm4).with_decision(Decision::Forney { threshold: 1.0 }),
        &e8_frames,
        "g8_forney",
    );

    // Q-ary GMD steady state (Likelihood + Forney + NoCandidate).
    let rs = Rs7_3Gf8::new();
    let e = |idx: u128| Elem::<Gf8>::from_index(idx).expect("GF8");
    let cw = rs.codewords()[19];
    let d5 = NonZeroUsize::new(5).expect("nz");
    let sched_q = Schedule::ParityMatched {
        min_distance: d5,
        include_zero: false,
    };

    let mut slab_ok = QarySlab::<Gf8>::certain(&cw).expect("slab ok");
    {
        let mut vm = slab_ok.as_view_mut();
        let mut r1 = [-4.0f32; 8];
        let t1 = usize::try_from(cw[1].to_index()).expect("fits");
        r1[(t1 + 1) % 8] = 0.0;
        r1[t1] = -0.2;
        vm.set_row_log_likelihoods(1, &r1).expect("r1");
    }
    let slab_no_cand =
        QarySlab::<Gf8>::certain(&[e(1), e(0), e(0), e(0), e(0), e(0), e(0)]).expect("bad slab");

    for (label, dec) in [
        (
            "qgmd_lik",
            GmdDecoder::new(&rs, GmdConfig::new(sched_q), classify_fixture),
        ),
        (
            "qgmd_forney",
            GmdDecoder::new(
                &rs,
                GmdConfig::new(sched_q).with_decision(Decision::Forney { threshold: 1.0 }),
                classify_fixture,
            ),
        ),
    ] {
        let mut qws = dec.qary_workspace().expect("qws");
        let mut out = [e(0); 7];
        let _ = dec.decode_qary_into(slab_ok.as_view(), &mut out, &mut qws);

        measure_zero_allocs(label, || {
            let r_ok = dec.decode_qary_into(black_box(slab_ok.as_view()), &mut out, &mut qws);
            let r_err = dec.decode_qary_into(black_box(slab_no_cand.as_view()), &mut out, &mut qws);
            assert!(r_ok.is_ok());
            assert_eq!(
                r_err.expect_err("no cand"),
                DecodeError::Engine(Error::NoCandidate)
            );
        });
    }
}
