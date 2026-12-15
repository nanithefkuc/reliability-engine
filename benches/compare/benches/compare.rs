//! Criterion competitor comparison (`reliability-engine` vs `rbposd`) and
//! public-API self-baseline suite.

use core::num::NonZeroUsize;
use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fgf::Elem;
use linear_code::code::{Code, Gf1};
use linear_code::decode::UniqueDecoder;
use rayon::ThreadPoolBuilder;
use rbposd::{BpOsdDecoder, OsdVariant};
use reliability_engine::chase::{BinaryConfig, BinaryDecoder, QaryConfig, QaryDecoder};
use reliability_engine::error::Error;
use reliability_engine::gmd::{
    Config as GmdConfig, Decision, Decoder as GmdDecoder, Schedule as GmdSchedule,
};
use reliability_engine::osd::{
    Config as OsdConfig, Decoder as OsdDecoder, Report as OsdReport, Workspace as OsdWorkspace,
};
use reliability_engine::search::{Score, Termination};
use reliability_engine_compare::{
    Bch31_21, Gf16, RsD5, SOFT_OSD_SIGMA, SyndromeBchDecoder, bch63_45_code, build_rbposd_pcm,
    build_rbposd_soft_decoder, classify_miss, make_awgn_nonzero_frames, make_chase_bch255_frames,
    make_qary_frames, make_soft_osd_frames, rbposd_decode_error, rm1_5_code, verify_all,
};

const FRAME_COUNT: usize = 4;
const BATCH_FRAMES: usize = 64;

fn bench_osd_vs_rbposd(c: &mut Criterion) {
    let bch = bch63_45_code();
    let pcm = build_rbposd_pcm(&bch);
    let soft = make_soft_osd_frames(&bch, FRAME_COUNT, 0x4243_4836_5242_0001, SOFT_OSD_SIGMA);

    let mut out = vec![Elem::<Gf1>::ZERO; 63];

    for (order, variant, name) in [
        (0usize, OsdVariant::Osd0, "order_0"),
        (1usize, OsdVariant::LegacyCombinationSweep, "order_1"),
        (2usize, OsdVariant::LegacyCombinationSweep, "order_2"),
    ] {
        let mut group = c.benchmark_group(format!("bch63_45_osd_{name}"));
        group.throughput(Throughput::Elements(63));

        let dec_re = OsdDecoder::from_code(&bch, OsdConfig::new(order)).unwrap();
        let mut ws_f32 = dec_re.workspace::<f32>().unwrap();
        let mut idx_f32 = 0usize;
        group.bench_function("reliability_engine_f32", |b| {
            b.iter(|| {
                let llrs = &soft.llr_f32[idx_f32];
                idx_f32 = (idx_f32 + 1) % FRAME_COUNT;
                black_box(
                    dec_re
                        .decode_into(black_box(llrs), &mut out, &mut ws_f32)
                        .unwrap(),
                );
            });
        });

        let mut ws_i8 = dec_re.workspace::<i8>().unwrap();
        let mut idx_i8 = 0usize;
        group.bench_function("reliability_engine_i8", |b| {
            b.iter(|| {
                let llrs = &soft.llr_i8[idx_i8];
                idx_i8 = (idx_i8 + 1) % FRAME_COUNT;
                black_box(
                    dec_re
                        .decode_into(black_box(llrs), &mut out, &mut ws_i8)
                        .unwrap(),
                );
            });
        });

        let rbps: Vec<BpOsdDecoder> = (0..FRAME_COUNT)
            .map(|f| build_rbposd_soft_decoder(&pcm, &soft.llr_f32[f], variant, order))
            .collect();
        let mut idx_rbp = 0usize;
        group.bench_function("rbposd", |b| {
            b.iter(|| {
                let dec = &rbps[idx_rbp];
                let syn = &soft.syndromes[idx_rbp];
                idx_rbp = (idx_rbp + 1) % FRAME_COUNT;
                black_box(rbposd_decode_error(dec, black_box(syn)));
            });
        });

        group.finish();
    }
}

fn bench_chase2_vs_syndrome(c: &mut Criterion) {
    let syn_dec = SyndromeBchDecoder::new(3);
    let wk = make_chase_bch255_frames(&syn_dec, FRAME_COUNT, 0x4348_3235_3503, 0.56);
    let mut out_re = vec![Elem::<Gf1>::ZERO; 255];
    let mut out_syn = vec![0u8; 255];

    for pos in [4usize, 6] {
        let mut group = c.benchmark_group(format!("bch255_231_chase2_p{pos}"));
        group.throughput(Throughput::Elements(255));

        let chase = BinaryDecoder::new(&syn_dec, BinaryConfig::chase_ii(pos), classify_miss);
        let mut ws_f32 = chase.workspace::<f32>().unwrap();
        let mut idx_f32 = 0usize;
        group.bench_function("reliability_engine_f32", |b| {
            b.iter(|| {
                let llrs = &wk.llr_f32[idx_f32];
                idx_f32 = (idx_f32 + 1) % FRAME_COUNT;
                black_box(
                    chase
                        .decode_into(black_box(llrs), &mut out_re, &mut ws_f32)
                        .unwrap(),
                );
            });
        });

        let mut ws_i8 = chase.workspace::<i8>().unwrap();
        let mut idx_i8 = 0usize;
        group.bench_function("reliability_engine_i8", |b| {
            b.iter(|| {
                let llrs = &wk.llr_i8[idx_i8];
                idx_i8 = (idx_i8 + 1) % FRAME_COUNT;
                black_box(
                    chase
                        .decode_into(black_box(llrs), &mut out_re, &mut ws_i8)
                        .unwrap(),
                );
            });
        });

        let mut idx_syn = 0usize;
        group.bench_function("syndrome_f32", |b| {
            b.iter(|| {
                let llrs = &wk.llr_f32[idx_syn];
                idx_syn = (idx_syn + 1) % FRAME_COUNT;
                black_box(
                    syn_dec
                        .inner()
                        .decode_chase2(black_box(llrs), &mut out_syn, pos)
                        .unwrap(),
                );
            });
        });

        group.finish();
    }
}

fn bench_self_baselines(c: &mut Criterion) {
    // Generator-side OSD (RM(1, 5), order 2, f32 & i8)
    let rm = rm1_5_code();
    let (rm_f32, rm_i8, _) = make_awgn_nonzero_frames(&rm, FRAME_COUNT, 0x524D_3332_0001, 0.95);
    let dec_rm = OsdDecoder::from_code(&rm, OsdConfig::new(2)).unwrap();
    let mut ws_rm_f32 = dec_rm.workspace::<f32>().unwrap();
    let mut ws_rm_i8 = dec_rm.workspace::<i8>().unwrap();
    let mut out_rm = vec![Elem::<Gf1>::ZERO; 32];

    let mut group = c.benchmark_group("reliability_engine_self");
    group.throughput(Throughput::Elements(32));
    let mut i_rf = 0usize;
    group.bench_function("osd_gen_rm32_6_o2_f32", |b| {
        b.iter(|| {
            let obs = &rm_f32[i_rf];
            i_rf = (i_rf + 1) % FRAME_COUNT;
            black_box(
                dec_rm
                    .decode_into(black_box(obs), &mut out_rm, &mut ws_rm_f32)
                    .unwrap(),
            );
        });
    });
    let mut i_r8 = 0usize;
    group.bench_function("osd_gen_rm32_6_o2_i8", |b| {
        b.iter(|| {
            let obs = &rm_i8[i_r8];
            i_r8 = (i_r8 + 1) % FRAME_COUNT;
            black_box(
                dec_rm
                    .decode_into(black_box(obs), &mut out_rm, &mut ws_rm_i8)
                    .unwrap(),
            );
        });
    });

    // Binary Chase-II & GMD on BCH(31, 21)
    let bch31 = Bch31_21::new();
    let (cand_f32, _, _) = make_awgn_nonzero_frames(bch31.code(), 32, 0x474D_4433_0001, 0.58);
    let sched = GmdSchedule::ParityMatched {
        min_distance: NonZeroUsize::new(5).unwrap(),
        include_zero: false,
    };
    let gmd_fn = GmdDecoder::new(
        &bch31,
        GmdConfig::new(sched).with_decision(Decision::Forney { threshold: 2.0 }),
        classify_miss,
    );
    let gmd_ll = GmdDecoder::new(&bch31, GmdConfig::new(sched), classify_miss);
    let chase31 = BinaryDecoder::new(&bch31, BinaryConfig::chase_ii(6), classify_miss);
    let mut ws_fn = gmd_fn.binary_workspace::<f32>().unwrap();
    let mut ws_ll = gmd_ll.binary_workspace::<f32>().unwrap();
    let mut ws_ch = chase31.workspace::<f32>().unwrap();
    let mut out31 = vec![Elem::<Gf1>::ZERO; 31];
    let gmd_frames: Vec<Vec<f32>> = cand_f32
        .into_iter()
        .filter(|obs| {
            gmd_fn
                .decode_binary_into(obs, &mut out31, &mut ws_fn)
                .is_ok()
        })
        .take(FRAME_COUNT)
        .collect();
    assert!(!gmd_frames.is_empty());

    group.throughput(Throughput::Elements(31));
    let mut i_ch = 0usize;
    group.bench_function("chase_bch31_21_pos6_f32", |b| {
        b.iter(|| {
            let obs = &gmd_frames[i_ch];
            i_ch = (i_ch + 1) % gmd_frames.len();
            black_box(
                chase31
                    .decode_into(black_box(obs), &mut out31, &mut ws_ch)
                    .unwrap(),
            );
        });
    });
    let mut i_gl = 0usize;
    group.bench_function("gmd_bch31_21_likelihood_f32", |b| {
        b.iter(|| {
            let obs = &gmd_frames[i_gl];
            i_gl = (i_gl + 1) % gmd_frames.len();
            black_box(
                gmd_ll
                    .decode_binary_into(black_box(obs), &mut out31, &mut ws_ll)
                    .unwrap(),
            );
        });
    });
    let mut i_gf = 0usize;
    group.bench_function("gmd_bch31_21_forney_f32", |b| {
        b.iter(|| {
            let obs = &gmd_frames[i_gf];
            i_gf = (i_gf + 1) % gmd_frames.len();
            black_box(
                gmd_fn
                    .decode_binary_into(black_box(obs), &mut out31, &mut ws_fn)
                    .unwrap(),
            );
        });
    });

    // Q-ary Chase & GMD on GF(16) RS(15, 11)
    let rs16 = RsD5::<Gf16>::new(15);
    let (_, slabs16) = make_qary_frames(&rs16, FRAME_COUNT, 0x5141_5259_0010, 0.58);
    let qchase16 = QaryDecoder::new(
        &rs16,
        QaryConfig::new(2, NonZeroUsize::new(3).unwrap()),
        classify_miss,
    );
    let qgmd16 = GmdDecoder::new(&rs16, GmdConfig::new(sched), classify_miss);
    let mut ws_qc16 = qchase16.workspace().unwrap();
    let mut ws_qg16 = qgmd16.qary_workspace().unwrap();
    let mut out16 = vec![Elem::<Gf16>::ZERO; 15];

    group.throughput(Throughput::Elements(15));
    let mut i_qc = 0usize;
    group.bench_function("qary_chase_gf16_rs15_11", |b| {
        b.iter(|| {
            let view = slabs16[i_qc].as_view();
            i_qc = (i_qc + 1) % slabs16.len();
            black_box(
                qchase16
                    .decode_into(black_box(view), &mut out16, &mut ws_qc16)
                    .unwrap(),
            );
        });
    });
    let mut i_qg = 0usize;
    group.bench_function("qary_gmd_gf16_rs15_11", |b| {
        b.iter(|| {
            let view = slabs16[i_qg].as_view();
            i_qg = (i_qg + 1) % slabs16.len();
            black_box(
                qgmd16
                    .decode_qary_into(black_box(view), &mut out16, &mut ws_qg16)
                    .unwrap(),
            );
        });
    });
    group.finish();
}

fn bench_batch_scaling(c: &mut Criterion) {
    let bch = bch63_45_code();
    let n = bch.length();
    let (_, bch_i8, _) = make_awgn_nonzero_frames(&bch, FRAME_COUNT, 0x4243_4836_0001, 0.80);
    let dec = OsdDecoder::from_code(&bch, OsdConfig::new(2)).unwrap();

    let mut channels = Vec::with_capacity(BATCH_FRAMES * n);
    for f in 0..BATCH_FRAMES {
        channels.extend_from_slice(&bch_i8[f % FRAME_COUNT]);
    }
    let mut workspaces: Vec<OsdWorkspace<i8>> = (0..BATCH_FRAMES)
        .map(|_| dec.workspace::<i8>().unwrap())
        .collect();
    let mut out = vec![Elem::<Gf1>::ZERO; BATCH_FRAMES * n];
    let init_rep = OsdReport {
        attempted_trials: 0,
        supported_candidates: 0,
        score: Score::Integer(0),
        winning_weight: 0,
        termination: Termination::SearchComplete,
        certified_ml: false,
    };
    let mut results: Vec<Result<OsdReport, Error>> = vec![Ok(init_rep); BATCH_FRAMES];

    let mut group = c.benchmark_group("osd_batch64_bch63_45_i8_o2");
    group.throughput(Throughput::Elements((BATCH_FRAMES * n) as u64));

    group.bench_function("serial", |b| {
        b.iter(|| {
            dec.decode_batch_into(
                black_box(&channels),
                &mut workspaces,
                &mut out,
                &mut results,
            );
            black_box(&out);
        });
    });

    for threads in [1usize, 2, 4, 8] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        group.bench_with_input(BenchmarkId::new("parallel", threads), &threads, |b, _| {
            b.iter(|| {
                pool.install(|| {
                    dec.decode_batch_par_into(
                        black_box(&channels),
                        &mut workspaces,
                        &mut out,
                        &mut results,
                    );
                });
                black_box(&out);
            });
        });
    }
    group.finish();
}

fn verified_criterion() -> Criterion {
    let report = verify_all();
    assert_eq!(report.batch_frames_verified, BATCH_FRAMES);
    Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_millis(1500))
        .configure_from_args()
}

criterion_group! {
    name = benches;
    config = verified_criterion();
    targets =
        bench_osd_vs_rbposd,
        bench_chase2_vs_syndrome,
        bench_self_baselines,
        bench_batch_scaling
}
criterion_main!(benches);
