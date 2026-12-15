use core::num::NonZeroUsize;
use fgf::Elem;
use fgf::ops::bits::bytes_for;
use gfm::bits::BitMatrix;
use linear_code::code::{Gf1, Membership};
use linear_code::matrix::{BinaryCode, packed_to_word};
use reliability_engine::error::Error;
use reliability_engine::osd::{Config, Decoder};
use reliability_engine::search::{Limits, Score, Termination};
use softmetric::llr::Llr;

#[cfg(feature = "internals")]
use linear_code::code::{Code, Dimension};
#[cfg(feature = "internals")]
use reliability_engine::internals::{
    OsdRoute, dyadic_sum_f32, exhaustive_ml_binary, osd_decode_bits_ple_oracle,
    osd_decode_unpruned, osd_decode_with_route, osd_inspect_mrb,
};

fn hamming7_4_generator() -> BitMatrix {
    let mut g = BitMatrix::zeros(4, 7).expect("7x4 matrix fits");
    let p = [[1u8, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    for (r, p_row) in p.iter().enumerate() {
        g.set(r, r, true);
        for (c, &bit) in p_row.iter().enumerate() {
            if bit == 1 {
                g.set(r, 4 + c, true);
            }
        }
    }
    g
}

fn hamming7_4_check() -> BitMatrix {
    let mut h = BitMatrix::zeros(3, 7).expect("3x7 matrix fits");
    let p = [[1u8, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    for (r, p_row) in p.iter().enumerate() {
        for (c, &bit) in p_row.iter().enumerate() {
            if bit == 1 {
                h.set(c, r, true);
            }
        }
    }
    for c in 0..3 {
        h.set(c, 4 + c, true);
    }
    h
}

#[cfg(feature = "internals")]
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

#[cfg(feature = "internals")]
fn rm1_4_generator() -> BitMatrix {
    let mut g = BitMatrix::zeros(5, 16).expect("5x16 matrix fits");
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

#[cfg(feature = "internals")]
fn hamming15_11_check() -> BitMatrix {
    let mut h = BitMatrix::zeros(4, 15).expect("4x15 matrix fits");
    for c in 0..15usize {
        let col_val = c + 1;
        for r in 0..4usize {
            if (col_val >> r) & 1 != 0 {
                h.set(r, c, true);
            }
        }
    }
    h
}

#[cfg(feature = "internals")]
fn custom_nonsys_6_3_generator() -> BitMatrix {
    let rows = [[1u8, 1, 1, 0, 0, 0], [0, 1, 0, 1, 1, 0], [1, 0, 1, 1, 0, 1]];
    let mut g = BitMatrix::zeros(3, 6).expect("3x6 matrix fits");
    for (r, row) in rows.iter().enumerate() {
        for (c, &bit) in row.iter().enumerate() {
            if bit != 0 {
                g.set(r, c, true);
            }
        }
    }
    g
}

#[cfg(feature = "internals")]
fn rank_deficient_6_3_generator() -> BitMatrix {
    let base = custom_nonsys_6_3_generator();
    let mut g = BitMatrix::zeros(6, 6).expect("6x6 matrix fits");
    for r in 0..3 {
        for c in 0..6 {
            g.set(r, c, base.get(r, c));
        }
    }
    // Row 3 stays zero; row 4 = row 0 ^ row 1; row 5 = row 0 ^ row 2.
    for c in 0..6 {
        g.set(4, c, base.get(0, c) ^ base.get(1, c));
        g.set(5, c, base.get(0, c) ^ base.get(2, c));
    }
    g
}

#[cfg(feature = "internals")]
fn redundant_6_3_check() -> BitMatrix {
    let code = BinaryCode::from_generator(custom_nonsys_6_3_generator()).expect("valid code");
    let h_base = code.parity_check().expect("parity check succeeds");
    let mut h = BitMatrix::zeros(6, 6).expect("6x6 matrix fits");
    for r in 0..h_base.rows() {
        for c in 0..6 {
            h.set(r, c, h_base.get(r, c));
        }
    }
    // Row 3 stays zero; row 4 = row 0 ^ row 1; row 5 = row 1 ^ row 2.
    for c in 0..6 {
        h.set(4, c, h_base.get(0, c) ^ h_base.get(1, c));
        h.set(5, c, h_base.get(1, c) ^ h_base.get(2, c));
    }
    h
}

#[cfg(feature = "internals")]
fn wide_270_3_generator() -> BitMatrix {
    let n = 270usize;
    let k = 3usize;
    let mut g = BitMatrix::zeros(k, n).expect("3x270 matrix fits");
    for r in 0..k {
        g.set(r, r, true);
        for c in k..n {
            if ((c >> r) & 1) != 0 || (c + r).is_multiple_of(5) {
                g.set(r, c, true);
            }
        }
    }
    g
}

#[cfg(feature = "internals")]
fn assert_known_support<L: Llr>(word: &[Elem<Gf1>], obs: &[L]) {
    for (i, (&sym, &raw)) in word.iter().zip(obs).enumerate() {
        let c = raw.canonicalize();
        if c.is_infinite() {
            let expected_one = c.is_negative();
            assert_eq!(
                !sym.is_zero(),
                expected_one,
                "known bit violated at coordinate {i}"
            );
        }
    }
}

#[cfg(feature = "internals")]
fn verify_order_k_matches_oracle<L: Llr>(
    label: &str,
    gen_for_oracle: &BitMatrix,
    code: &BinaryCode,
    dec: &Decoder,
    observations: &[Vec<L>],
) {
    let n = code.length();
    let mut ws = dec.workspace::<L>().expect("workspace allocates");
    let mut code_ws = code.membership_workspace().expect("code ws allocates");
    let live = bytes_for(n);
    let sentinel_word = vec![Elem::<Gf1>::ONE; n];
    let sentinel_bits = vec![0xA5u8; live + 1];

    for (idx, obs) in observations.iter().enumerate() {
        let mut oracle_word = vec![Elem::<Gf1>::ZERO; n];
        let oracle_res = exhaustive_ml_binary(gen_for_oracle, obs, &mut oracle_word);

        let mut out_word = sentinel_word.clone();
        let mut out_bits = sentinel_bits.clone();
        let dec_res = dec.decode_into(obs, &mut out_word, &mut ws);
        let bits_res = dec.decode_bits_into(obs, &mut out_bits, &mut ws);

        match oracle_res {
            Err(Error::NoCandidate) => {
                assert!(
                    matches!(dec_res, Err(Error::EmptySupport { .. })),
                    "{label} obs {idx}: expected EmptySupport, got {dec_res:?}"
                );
                assert_eq!(out_word, sentinel_word);
                assert!(
                    matches!(bits_res, Err(Error::EmptySupport { .. })),
                    "{label} obs {idx}: expected bits EmptySupport, got {bits_res:?}"
                );
                assert_eq!(out_bits, sentinel_bits);
            }
            Err(other) => panic!("{label} obs {idx}: unexpected oracle error {other:?}"),
            Ok((_sup, oracle_score)) => {
                let Ok(rep) = dec_res else {
                    panic!("{label} obs {idx}: expected Ok, got {dec_res:?}");
                };
                let rep_bits = bits_res.expect("bits decode agrees");
                assert!(rep.certified_ml, "{label} obs {idx}: must certify ML");
                assert_eq!(rep.termination, Termination::CertifiedMl);
                assert_eq!(rep.score, oracle_score);
                assert_eq!(
                    rep.score.as_f64().to_bits(),
                    oracle_score.as_f64().to_bits(),
                );
                assert_eq!(rep_bits.score, rep.score);
                assert_eq!(rep_bits.winning_weight, rep.winning_weight);
                assert!(
                    code.contains(&out_word, &mut code_ws)
                        .expect("membership check succeeds"),
                    "{label} obs {idx}: decoded word not in code"
                );
                assert_known_support(&out_word, obs);
                assert_eq!(packed_to_word(&out_bits, n), out_word);
                assert_eq!(out_bits[live], 0xA5);
            }
        }
    }
}

#[cfg(feature = "internals")]
fn deterministic_patterns_i8(n: usize) -> Vec<Vec<i8>> {
    let inf = <i8 as Llr>::INFINITY;
    let mut out = vec![
        vec![0i8; n],
        vec![5i8; n],
        vec![-5i8; n],
        (0..n)
            .map(|i| if i % 2 == 0 { 7i8 } else { -7i8 })
            .collect(),
        // Noncanonical gap values: i8::MIN (-128), -100, 100 clamp to +-63, not +-127.
        (0..n)
            .map(|i| match i % 5 {
                0 => i8::MIN,
                1 => -100,
                2 => 100,
                3 => -64,
                _ => 64,
            })
            .collect(),
    ];

    // Pseudo-random LLR sweeps including ties and canonical boundary magnitudes.
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    for _ in 0..16 {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let raw = i8::try_from(((state >> 56) & 0x7F) as i16 - 63).expect("fits i8");
            v.push(raw);
        }
        out.push(v);
    }

    // Consistent known bits and contradictory known bits.
    let mut all_zero_known = vec![4i8; n];
    for slot in all_zero_known.iter_mut().take(n.min(4)) {
        *slot = inf;
    }
    out.push(all_zero_known);

    let mut mixed_known = vec![-3i8; n];
    if n >= 6 {
        mixed_known[0] = inf;
        mixed_known[1] = -inf;
        mixed_known[2] = inf;
        mixed_known[3] = -inf;
    }
    out.push(mixed_known);

    let mut all_known_contra = vec![inf; n];
    if n >= 1 {
        all_known_contra[n - 1] = -inf;
    }
    out.push(all_known_contra);

    // Noncanonical i8::MIN vs true INFINITY: i8::MIN is flippable.
    let mut min_vs_inf = vec![inf; n];
    if n >= 2 {
        min_vs_inf[n - 1] = i8::MIN;
    }
    out.push(min_vs_inf);

    out
}

#[cfg(feature = "internals")]
fn deterministic_patterns_i16(n: usize) -> Vec<Vec<i16>> {
    let inf = <i16 as Llr>::INFINITY;
    let mut out = vec![
        vec![0i16; n],
        vec![250i16; n],
        vec![-250i16; n],
        // Noncanonical gap values: i16::MIN (-32768), +-25000 clamp to +-16383.
        (0..n)
            .map(|i| match i % 4 {
                0 => i16::MIN,
                1 => 25_000,
                2 => -25_000,
                _ => 0,
            })
            .collect(),
    ];

    let mut state = 0xCAFE_BABE_1357_2468u64;
    for _ in 0..16 {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let raw = ((state >> 48) as i16).clamp(-16_383, 16_383);
            v.push(raw);
        }
        out.push(v);
    }

    let mut known_ok = vec![10i16; n];
    if n >= 3 {
        known_ok[0] = inf;
        known_ok[1] = inf;
        known_ok[2] = inf;
    }
    out.push(known_ok);

    let mut known_contra = vec![inf; n];
    if n >= 1 {
        known_contra[0] = -inf;
    }
    out.push(known_contra);

    let mut min_vs_inf = vec![inf; n];
    if n >= 1 {
        min_vs_inf[n - 1] = i16::MIN;
    }
    out.push(min_vs_inf);

    out
}

#[cfg(feature = "internals")]
fn deterministic_patterns_f32(n: usize) -> Vec<Vec<f32>> {
    let mut out = vec![
        vec![0.0f32; n],
        vec![-0.0f32; n],
        vec![2.5f32; n],
        vec![-2.5f32; n],
        // Noncanonical floats: NaN, -0.0, finite > Llr::MAX (clamped to 1e6), and subnormals.
        (0..n)
            .map(|i| match i % 6 {
                0 => f32::NAN,
                1 => -0.0f32,
                2 => <f32 as Llr>::MAX * 2.0,
                3 => -(<f32 as Llr>::MAX * 2.0),
                4 => f32::MAX,
                _ => f32::from_bits(1),
            })
            .collect(),
    ];

    let mut state = 0xDEAD_BEEF_9988_7766u64;
    for _ in 0..16 {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let mag = f32::from(((state >> 56) & 0x1F) as u16) * 0.25;
            let signed = if (state >> 55) & 1 != 0 { -mag } else { mag };
            v.push(signed);
        }
        out.push(v);
    }

    // Unclipped overflow `f32::MAX * 2.0` == +inf vs clamped `Llr::MAX * 2.0`.
    let mut clamped_not_inf = vec![f32::MAX * 2.0; n];
    if n >= 1 {
        clamped_not_inf[n - 1] = -f32::MAX;
    }
    out.push(clamped_not_inf);

    let mut unclipped_contra = vec![f32::MAX * 2.0; n];
    if n >= 1 {
        unclipped_contra[n - 1] = -f32::MAX * 2.0;
    }
    out.push(unclipped_contra);

    out
}

#[cfg(feature = "internals")]
#[test]
fn osd_order_k_matches_exhaustive_ml_across_codes_and_llrs() {
    let specs: Vec<(&str, BitMatrix, BitMatrix)> = vec![
        ("hamming7_4", hamming7_4_generator(), hamming7_4_check()),
        (
            "ehamming8_4",
            ehamming8_4_generator(),
            BinaryCode::from_generator(ehamming8_4_generator())
                .expect("code")
                .parity_check()
                .expect("parity"),
        ),
        (
            "rm1_4",
            rm1_4_generator(),
            BinaryCode::from_generator(rm1_4_generator())
                .expect("code")
                .parity_check()
                .expect("parity"),
        ),
        (
            "nonsys6_3",
            custom_nonsys_6_3_generator(),
            BinaryCode::from_generator(custom_nonsys_6_3_generator())
                .expect("code")
                .parity_check()
                .expect("parity"),
        ),
        (
            "rank_deficient_6_3",
            rank_deficient_6_3_generator(),
            redundant_6_3_check(),
        ),
    ];

    for (name, gen_mat, chk) in specs {
        let code = BinaryCode::from_generator(gen_mat.clone()).expect("valid code");
        let n = code.length();
        let k = code.dimension();
        let cfg = Config::new(k);
        let dec_g = Decoder::from_generator(gen_mat.clone(), cfg).expect("from_generator");
        let dec_h = Decoder::from_parity_check(chk, cfg).expect("from_parity_check");
        let dec_c = Decoder::from_code(&code, cfg).expect("from_code");

        let obs_i8 = deterministic_patterns_i8(n);
        let obs_i16 = deterministic_patterns_i16(n);
        let obs_f32 = deterministic_patterns_f32(n);

        for (tag, dec) in [("gen", &dec_g), ("chk", &dec_h), ("code", &dec_c)] {
            let full = format!("{name}/{tag}");
            verify_order_k_matches_oracle(&full, &gen_mat, &code, dec, &obs_i8);
            verify_order_k_matches_oracle(&full, &gen_mat, &code, dec, &obs_i16);
            verify_order_k_matches_oracle(&full, &gen_mat, &code, dec, &obs_f32);
        }
    }

    // Explicit clamped vs unclipped f32::MAX * 2 check on Hamming(7,4).
    let g7 = hamming7_4_generator();
    let dec = Decoder::from_generator(g7, Config::new(4)).expect("decoder");
    let mut ws = dec.workspace::<f32>().expect("ws");
    let mut out = [Elem::<Gf1>::ZERO; 7];

    // Clamped finite `-f32::MAX` (clamps to `-1e6`) can still be flipped to all-zero.
    let mut obs_clamped = [f32::MAX * 2.0; 7];
    obs_clamped[6] = -(<f32 as Llr>::MAX * 2.0);
    let rep_clamped = dec
        .decode_into(&obs_clamped, &mut out, &mut ws)
        .expect("finite clamped value is flippable");
    assert_eq!(out, [Elem::<Gf1>::ZERO; 7]);
    assert_eq!(rep_clamped.score, Score::Real(1.0e6));

    // Unclipped `-f32::MAX * 2.0` (`-inf`) is a hard bit-1 constraint -> EmptySupport.
    let mut obs_unclipped = [f32::MAX * 2.0; 7];
    obs_unclipped[6] = -f32::MAX * 2.0;
    let saved = out;
    let err = dec
        .decode_into(&obs_unclipped, &mut out, &mut ws)
        .expect_err("opposite infinity forces EmptySupport");
    assert_eq!(err, Error::EmptySupport { coordinate: 6 });
    assert_eq!(out, saved);
}

#[cfg(feature = "internals")]
#[test]
fn routes_produce_identical_mrb_and_codewords_across_ties() {
    let h15 = hamming15_11_check();
    let g15 = BinaryCode::from_parity_check(h15.clone())
        .expect("code")
        .generator()
        .expect("gen");
    let cases: Vec<(BitMatrix, BitMatrix, usize)> = vec![
        (custom_nonsys_6_3_generator(), redundant_6_3_check(), 2),
        (hamming7_4_generator(), hamming7_4_check(), 2),
        (
            ehamming8_4_generator(),
            BinaryCode::from_generator(ehamming8_4_generator())
                .expect("code")
                .parity_check()
                .expect("chk"),
            2,
        ),
        (g15, h15, 2),
        (
            rm1_4_generator(),
            BinaryCode::from_generator(rm1_4_generator())
                .expect("code")
                .parity_check()
                .expect("chk"),
            3,
        ),
    ];

    for (gen_mat, chk, order) in cases {
        let code_g = BinaryCode::from_generator(gen_mat.clone()).expect("code_g");
        let code_h = BinaryCode::from_parity_check(chk.clone()).expect("code_h");
        let n = code_g.length();
        let cfg = Config::new(order);

        let dec_g = Decoder::from_generator(gen_mat, cfg).expect("dec_g");
        let dec_h = Decoder::from_parity_check(chk, cfg).expect("dec_h");
        let dec_cg = Decoder::from_code(&code_g, cfg).expect("dec_cg");
        let dec_ch = Decoder::from_code(&code_h, cfg).expect("dec_ch");

        let mut ws_g = dec_g.workspace::<f32>().expect("ws_g");
        let mut ws_h = dec_h.workspace::<f32>().expect("ws_h");
        let mut ws_cg = dec_cg.workspace::<f32>().expect("ws_cg");
        let mut ws_ch = dec_ch.workspace::<f32>().expect("ws_ch");

        let mut tie_obs = vec![
            vec![0.0f32; n],
            vec![1.5f32; n],
            vec![-1.5f32; n],
            (0..n)
                .map(|i| if i % 2 == 0 { 3.0f32 } else { -3.0f32 })
                .collect(),
            (0..n)
                .map(|i| match i % 3 {
                    0 => 2.0f32,
                    1 => -2.0f32,
                    _ => 0.0f32,
                })
                .collect(),
        ];
        let mut with_inf = vec![2.0f32; n];
        with_inf[0] = f32::INFINITY;
        with_inf[n - 1] = -2.0f32;
        tie_obs.push(with_inf);

        let live = bytes_for(n);
        for obs in &tie_obs {
            let ref_snap = osd_inspect_mrb(&dec_g, obs, &mut ws_g, OsdRoute::Auto);
            let mut ref_bits = vec![0u8; live];
            let ref_res =
                osd_decode_with_route(&dec_g, obs, &mut ref_bits, &mut ws_g, OsdRoute::Auto);
            let ref_rep = ref_res.expect("decode succeeds");

            for route in [OsdRoute::Auto, OsdRoute::Generator, OsdRoute::Check] {
                for (dec, ws) in [
                    (&dec_g, &mut ws_g),
                    (&dec_h, &mut ws_h),
                    (&dec_cg, &mut ws_cg),
                    (&dec_ch, &mut ws_ch),
                ] {
                    let snap = osd_inspect_mrb(dec, obs, ws, route);
                    assert_eq!(snap, ref_snap, "MRB snapshot diverged for n={n}");

                    let mut bits = vec![0u8; live];
                    let res = osd_decode_with_route(dec, obs, &mut bits, ws, route);
                    let rep = res.expect("route decode succeeds");
                    assert_eq!(bits, ref_bits, "decoded bits diverged for n={n}");
                    assert_eq!(rep, ref_rep, "report diverged for n={n}");
                }
            }
        }
    }
}

#[cfg(feature = "internals")]
fn verify_pruned_unpruned_oracle<L: Llr>(
    basis: &BitMatrix,
    is_check: bool,
    dec: &Decoder,
    order: usize,
    observations: &[Vec<L>],
) {
    let n = dec.length();
    let live = bytes_for(n);
    let mut ws = dec.workspace::<L>().expect("ws");
    let limits = dec.config().limits;

    for obs in observations {
        for route in [OsdRoute::Auto, OsdRoute::Generator, OsdRoute::Check] {
            let mut bits_pruned = vec![0u8; live];
            let mut bits_unpruned = vec![0u8; live];
            let mut bits_oracle = vec![0u8; live];

            let res_p = osd_decode_with_route(dec, obs, &mut bits_pruned, &mut ws, route);
            let res_u = osd_decode_unpruned(dec, obs, &mut bits_unpruned, &mut ws, route);
            let res_o =
                osd_decode_bits_ple_oracle(basis, is_check, order, obs, &mut bits_oracle, limits);

            match (res_p, res_u, res_o) {
                (Ok(rp), Ok(ru), Ok(ro)) => {
                    assert_eq!(bits_pruned, bits_unpruned);
                    assert_eq!(bits_pruned, bits_oracle);
                    assert_eq!(rp.score, ru.score);
                    assert_eq!(rp.score, ro.score);
                    assert_eq!(rp.winning_weight, ru.winning_weight);
                    assert_eq!(rp.winning_weight, ro.winning_weight);
                    assert_eq!(rp.attempted_trials, ro.attempted_trials);
                    assert_eq!(rp.termination, ro.termination);
                    assert_eq!(rp.certified_ml, ro.certified_ml);
                }
                (Err(ep), Err(eu), Err(eo)) => {
                    assert_eq!(ep, eu);
                    assert_eq!(ep, eo);
                }
                other => panic!("mismatch across pruned/unpruned/oracle: {other:?}"),
            }
        }
    }
}

#[cfg(feature = "internals")]
#[test]
fn pruned_matches_unpruned_and_ple_oracle() {
    let g7 = hamming7_4_generator();
    let h15 = hamming15_11_check();
    let g16 = rm1_4_generator();
    let g270 = wide_270_3_generator();

    for &(basis, is_check, order, min_dist) in &[
        (&g7, false, 2usize, Some(3usize)),
        (&h15, true, 3usize, Some(3usize)),
        (&g16, false, 3usize, Some(8usize)),
        (&g270, false, 2usize, None),
    ] {
        let mut cfg = Config::new(order);
        if let Some(d) = min_dist {
            cfg = cfg.with_limits(
                Limits::unbounded().with_min_distance(NonZeroUsize::new(d).expect("nonzero")),
            );
        }
        let dec = if is_check {
            Decoder::from_parity_check(basis.clone(), cfg).expect("from_parity_check")
        } else {
            Decoder::from_generator(basis.clone(), cfg).expect("from_generator")
        };
        let n = dec.length();
        verify_pruned_unpruned_oracle(
            basis,
            is_check,
            &dec,
            order,
            &deterministic_patterns_i8(n)[..8],
        );
        verify_pruned_unpruned_oracle(
            basis,
            is_check,
            &dec,
            order,
            &deterministic_patterns_i16(n)[..8],
        );
        verify_pruned_unpruned_oracle(
            basis,
            is_check,
            &dec,
            order,
            &deterministic_patterns_f32(n)[..8],
        );
    }

    // Verify (15,11) order=11 check-side matches exhaustive ML (2048 codewords).
    let code15 = BinaryCode::from_parity_check(h15.clone()).expect("code15");
    let g15 = code15.generator().expect("gen");
    let dec15 = Decoder::from_parity_check(h15, Config::new(11)).expect("dec15");
    verify_order_k_matches_oracle(
        "hamming15_11_full",
        &g15,
        &code15,
        &dec15,
        &deterministic_patterns_i8(15)[..6],
    );
}

#[cfg(feature = "internals")]
#[test]
fn dyadic_sum_and_osd_f32_tie_breaking() {
    let tiny = f32::from_bits(0x2480_0000); // 2^-54
    assert_eq!(tiny.to_bits(), 2.0f32.powi(-54).to_bits());

    // Naive left-to-right f64 sum loses every 2^-54 term; dyadic_sum_f32 accumulates exactly.
    let vals = [1.0f32, tiny, tiny, tiny, tiny];
    let naive: f64 = vals.iter().map(|&v| f64::from(v)).sum();
    assert_eq!(naive.to_bits(), 1.0f64.to_bits());
    let exact = dyadic_sum_f32(&vals);
    assert_eq!(exact.to_bits(), (1.0 + 2.0f64.powi(-52)).to_bits());

    // Cancellation-free ordering in OSD f32:
    // Codewords of (4, 2) generated by [1,0,1,1] and [0,1,1,1]: {0000, 1011, 0111, 1100}.
    // Observation [-2.0, 1.0, 1.0, 2^-54]:
    // Order-0 selects 1011 with exact discrepancy 1.0 + 2^-54 (rounds to 1.0 in f64/f32).
    // Order-1 selects 1100 with exact discrepancy 1.0 < 1.0 + 2^-54.
    let mut g = BitMatrix::zeros(2, 4).expect("2x4");
    for &(r, c) in &[(0, 0), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)] {
        g.set(r, c, true);
    }
    let obs = [-2.0f32, 1.0, 1.0, tiny];
    let dec = Decoder::from_generator(g.clone(), Config::new(2)).expect("decoder");
    let mut ws = dec.workspace::<f32>().expect("ws");
    let mut out = [Elem::<Gf1>::ZERO; 4];
    let rep = dec.decode_into(&obs, &mut out, &mut ws).expect("decode ok");
    assert_eq!(
        out,
        [
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ZERO,
        ]
    );
    assert_eq!(rep.winning_weight, 1);
    assert_eq!(rep.score.as_f64().to_bits(), 1.0f64.to_bits());

    let mut oracle_out = [Elem::<Gf1>::ZERO; 4];
    let (_, oracle_score) = exhaustive_ml_binary(&g, &obs, &mut oracle_out).expect("oracle ok");
    assert_eq!(out, oracle_out);
    assert_eq!(
        rep.score.as_f64().to_bits(),
        oracle_score.as_f64().to_bits()
    );
}

#[test]
fn decode_bits_into_clears_padding_and_preserves_surplus_bytes() {
    let g7 = hamming7_4_generator();
    let code7 = BinaryCode::from_generator(g7).expect("code7");
    let min_d = NonZeroUsize::new(3).expect("nonzero");
    let limits = Limits::unbounded().with_min_distance(min_d);
    let dec7 = Decoder::from_code(&code7, Config::new(2).with_limits(limits)).expect("dec7");
    let mut ws7 = dec7.workspace::<i8>().expect("ws7");

    let live7 = bytes_for(7);
    assert_eq!(live7, 1);
    let mut out7 = [0xFFu8, 0xAA, 0x55];
    let obs_ones = [-10i8; 7];
    let rep = dec7
        .decode_bits_into(&obs_ones, &mut out7, &mut ws7)
        .expect("decode ok");
    assert_eq!(rep.score, Score::Integer(0));
    assert_eq!(rep.termination, Termination::CertifiedMl);
    assert_eq!(out7[0], 0x7F);
    assert_eq!(&out7[1..], &[0xAA, 0x55]);

    let word = packed_to_word(&out7, 7);
    let mut cws = code7.membership_workspace().expect("cws");
    assert!(code7.contains(&word, &mut cws).expect("contains"));

    // Error transactionality: EmptySupport leaves dirty buffer untouched.
    let saved = out7;
    let inf = <i8 as Llr>::INFINITY;
    let err = dec7
        .decode_bits_into(&[inf, inf, inf, inf, -inf, 5, 5], &mut out7, &mut ws7)
        .expect_err("contradictory known bits");
    assert_eq!(err, Error::EmptySupport { coordinate: 4 });
    assert_eq!(out7, saved);

    // n = 15 (partial second byte, bit 7 of byte 1 cleared, surplus byte untouched).
    let mut h15 = BitMatrix::zeros(4, 15).expect("4x15");
    for c in 0..15usize {
        for r in 0..4usize {
            if ((c + 1) >> r) & 1 != 0 {
                h15.set(r, c, true);
            }
        }
    }
    let dec15 = Decoder::from_parity_check(h15, Config::new(1)).expect("dec15");
    let mut ws15 = dec15.workspace::<i16>().expect("ws15");
    let mut out15 = [0xFFu8, 0xFF, 0xCC, 0x33];
    let _ = dec15
        .decode_bits_into(&[-20i16; 15], &mut out15, &mut ws15)
        .expect("all-ones is in Hamming(15,11)");
    assert_eq!(out15[0], 0xFF);
    assert_eq!(out15[1], 0x7F);
    assert_eq!(&out15[2..], &[0xCC, 0x33]);

    // n = 0 leaves all surplus bytes untouched.
    let dec0 = Decoder::from_generator(BitMatrix::zeros(0, 0).expect("0x0"), Config::new(0))
        .expect("dec0");
    let mut ws0 = dec0.workspace::<f32>().expect("ws0");
    let mut out0 = [0x99u8, 0x11];
    let rep0 = dec0
        .decode_bits_into(&[], &mut out0, &mut ws0)
        .expect("n=0 ok");
    assert!(rep0.score.is_zero());
    assert_eq!(out0, [0x99, 0x11]);
}

#[test]
fn decode_batch_into_handles_empty_zero_len_and_transactionality() {
    // Empty batch (workspaces.is_empty()).
    let dec = Decoder::from_generator(hamming7_4_generator(), Config::new(1)).expect("dec");
    let empty_ch: [i8; 0] = [];
    let mut empty_ws = [];
    let mut empty_out: [Elem<Gf1>; 0] = [];
    let mut empty_res = [];
    dec.decode_batch_into(&empty_ch, &mut empty_ws, &mut empty_out, &mut empty_res);

    // n == 0 batch.
    let dec0 = Decoder::from_generator(BitMatrix::zeros(0, 0).expect("0x0"), Config::new(0))
        .expect("dec0");
    let mut ws0 = [
        dec0.workspace::<f32>().expect("ws"),
        dec0.workspace::<f32>().expect("ws"),
    ];
    let mut res0 = [Err(Error::NoCandidate), Err(Error::NoCandidate)];
    dec0.decode_batch_into(&[], &mut ws0, &mut [], &mut res0);
    assert!(res0.iter().all(Result::is_ok));

    // Per-frame EmptySupport transactionality.
    let inf = <i8 as Llr>::INFINITY;
    let channels = [
        5i8, 5, 5, 5, 5, 5, 5, // frame 0: valid all-zero
        inf, inf, inf, inf, -inf, 5, 5, // frame 1: EmptySupport
        -5i8, -5, -5, -5, -5, -5, -5, // frame 2: valid all-one
    ];
    let mut workspaces = [
        dec.workspace::<i8>().expect("ws"),
        dec.workspace::<i8>().expect("ws"),
        dec.workspace::<i8>().expect("ws"),
    ];
    let mut out = [Elem::<Gf1>::ONE; 21];
    let sentinel = [
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
    ];
    out[7..14].copy_from_slice(&sentinel);
    let mut results = [
        Err(Error::NoCandidate),
        Err(Error::NoCandidate),
        Err(Error::NoCandidate),
    ];
    dec.decode_batch_into(&channels, &mut workspaces, &mut out, &mut results);
    assert!(results[0].is_ok());
    assert_eq!(results[1], Err(Error::EmptySupport { coordinate: 4 }));
    assert_eq!(&out[7..14], &sentinel);
    assert!(results[2].is_ok());
    assert_eq!(&out[0..7], &[Elem::<Gf1>::ZERO; 7]);
    assert_eq!(&out[14..21], &[Elem::<Gf1>::ONE; 7]);
}

#[cfg(feature = "parallel")]
#[test]
fn decode_batch_par_into_matches_sequential_and_preserves_errors() {
    let dec = Decoder::from_generator(hamming7_4_generator(), Config::new(2)).expect("dec");
    let mut empty_ws: [reliability_engine::osd::Workspace<f32>; 0] = [];
    let mut empty_res = [];
    dec.decode_batch_par_into(&[], &mut empty_ws, &mut [], &mut empty_res);

    let dec0 = Decoder::from_generator(BitMatrix::zeros(0, 0).expect("0x0"), Config::new(0))
        .expect("dec0");
    let mut ws0 = [
        dec0.workspace::<f32>().expect("ws"),
        dec0.workspace::<f32>().expect("ws"),
    ];
    let mut res0 = [Err(Error::NoCandidate), Err(Error::NoCandidate)];
    dec0.decode_batch_par_into(&[], &mut ws0, &mut [], &mut res0);
    assert!(res0.iter().all(Result::is_ok));

    let inf = <i8 as Llr>::INFINITY;
    let channels = [
        8i8, 8, 8, 8, -2, 8, 8, // frame 0: ok
        inf, inf, inf, inf, -inf, 5, 5, // frame 1: EmptySupport
        -8i8, -8, -8, -8, 1, -8, -8, // frame 2: ok
    ];
    let mut ws_seq = [
        dec.workspace::<i8>().expect("ws"),
        dec.workspace::<i8>().expect("ws"),
        dec.workspace::<i8>().expect("ws"),
    ];
    let mut ws_par = [
        dec.workspace::<i8>().expect("ws"),
        dec.workspace::<i8>().expect("ws"),
        dec.workspace::<i8>().expect("ws"),
    ];
    let sentinel = [Elem::<Gf1>::ONE; 7];
    let mut out_seq = [Elem::<Gf1>::ZERO; 21];
    out_seq[7..14].copy_from_slice(&sentinel);
    let mut out_par = out_seq;
    let mut res_seq = [
        Err(Error::NoCandidate),
        Err(Error::NoCandidate),
        Err(Error::NoCandidate),
    ];
    let mut res_par = res_seq.clone();

    dec.decode_batch_into(&channels, &mut ws_seq, &mut out_seq, &mut res_seq);
    dec.decode_batch_par_into(&channels, &mut ws_par, &mut out_par, &mut res_par);

    assert_eq!(res_par, res_seq);
    assert_eq!(out_par, out_seq);
    assert_eq!(res_par[1], Err(Error::EmptySupport { coordinate: 4 }));
    assert_eq!(&out_par[7..14], &sentinel);
}

#[test]
#[should_panic(expected = "incompatible geometry")]
fn batch_workspace_geometry_mismatch_panics() {
    let dec7 = Decoder::from_generator(hamming7_4_generator(), Config::new(1)).expect("dec7");
    let mut g_other = BitMatrix::zeros(1, 5).expect("1x5");
    g_other.set(0, 0, true);
    let dec5 = Decoder::from_generator(g_other, Config::new(1)).expect("dec5");
    let mut ws = [dec5.workspace::<i8>().expect("ws")];
    let mut out = [Elem::<Gf1>::ZERO; 7];
    let mut res = [Err(Error::NoCandidate)];
    dec7.decode_batch_into(&[1i8; 7], &mut ws, &mut out, &mut res);
}

#[test]
#[should_panic(expected = "exceeds workspace order capacity")]
fn batch_workspace_order_mismatch_panics() {
    let h7 = hamming7_4_check();
    let dec_o0 = Decoder::from_parity_check(h7, Config::new(0)).expect("dec_o0");
    let dec_o2 = Decoder::from_generator(hamming7_4_generator(), Config::new(2)).expect("dec_o2");
    let mut ws = [dec_o0.workspace::<i8>().expect("ws")];
    let mut out = [Elem::<Gf1>::ZERO; 7];
    let mut res = [Err(Error::NoCandidate)];
    dec_o2.decode_batch_into(&[1i8; 7], &mut ws, &mut out, &mut res);
}

#[cfg(feature = "parallel")]
#[test]
#[should_panic(expected = "exceeds workspace order capacity")]
fn batch_par_workspace_order_mismatch_panics() {
    let h7 = hamming7_4_check();
    let dec_o0 = Decoder::from_parity_check(h7, Config::new(0)).expect("dec_o0");
    let dec_o2 = Decoder::from_generator(hamming7_4_generator(), Config::new(2)).expect("dec_o2");
    let mut ws = [dec_o0.workspace::<i8>().expect("ws")];
    let mut out = [Elem::<Gf1>::ZERO; 7];
    let mut res = [Err(Error::NoCandidate)];
    dec_o2.decode_batch_par_into(&[1i8; 7], &mut ws, &mut out, &mut res);
}

#[cfg(feature = "parallel")]
#[test]
#[should_panic(expected = "incompatible geometry")]
fn batch_par_workspace_geometry_mismatch_panics() {
    let dec7 = Decoder::from_generator(hamming7_4_generator(), Config::new(1)).expect("dec7");
    let mut g_other = BitMatrix::zeros(1, 5).expect("1x5");
    g_other.set(0, 0, true);
    let dec5 = Decoder::from_generator(g_other, Config::new(1)).expect("dec5");
    let mut ws = [dec5.workspace::<i8>().expect("ws")];
    let mut out = [Elem::<Gf1>::ZERO; 7];
    let mut res = [Err(Error::NoCandidate)];
    dec7.decode_batch_par_into(&[1i8; 7], &mut ws, &mut out, &mut res);
}

#[cfg(feature = "internals")]
#[test]
fn ple_oracle_and_mrb_degenerate_and_prune_cases() {
    // Empty (n == 0): osd_inspect_mrb + osd_decode_bits_ple_oracle (empty and non-empty rows).
    let g0 = BitMatrix::zeros(0, 0).expect("0x0");
    let dec0 = Decoder::from_generator(g0.clone(), Config::new(0)).expect("dec0");
    let mut ws0 = dec0.workspace::<f32>().expect("ws0");
    let snap0 = osd_inspect_mrb(&dec0, &[], &mut ws0, OsdRoute::Auto);
    assert!(snap0.mrb_cols.is_empty());
    assert!(snap0.lrp_cols.is_empty());
    assert!(snap0.p_bits.is_empty());
    let g20 = BitMatrix::zeros(2, 0).expect("2x0");
    for (basis, is_check) in [(&g0, false), (&g0, true), (&g20, false)] {
        let rep = osd_decode_bits_ple_oracle::<f32>(
            basis,
            is_check,
            0,
            &[],
            &mut [],
            Limits::unbounded(),
        )
        .expect("empty oracle f32");
        assert!(rep.certified_ml);
        assert!(rep.score.is_zero());
        let rep_i =
            osd_decode_bits_ple_oracle::<i8>(basis, is_check, 0, &[], &mut [], Limits::unbounded())
                .expect("empty oracle i8");
        assert!(rep_i.certified_ml);
        assert!(rep_i.score.is_zero());
    }

    // Zero (k == 0, n == 5): non-known negative f32 LLRs + -INFINITY EmptySupport + PLE oracle.
    let g_zero = BitMatrix::zeros(0, 5).expect("0x5");
    let g_zero_rows = BitMatrix::zeros(3, 5).expect("3x5");
    let h_zero = BitMatrix::identity(5).expect("id5");
    let dec_z = Decoder::from_generator(g_zero.clone(), Config::new(0)).expect("dec_z");
    let mut ws_z = dec_z.workspace::<f32>().expect("ws_z");
    let obs_z = [4.0f32, -3.25, 0.0, -1.5, 2.0];
    let snap_z = osd_inspect_mrb(&dec_z, &obs_z, &mut ws_z, OsdRoute::Auto);
    assert!(snap_z.mrb_cols.is_empty());
    assert_eq!(snap_z.lrp_cols.len(), 5);
    let mut bits_dec = [0xAAu8; 1];
    let mut bits_orc = [0xAAu8; 1];
    let rd_z = osd_decode_with_route(&dec_z, &obs_z, &mut bits_dec, &mut ws_z, OsdRoute::Auto)
        .expect("zero f32");
    assert_eq!(bits_dec[0], 0);
    for (basis, is_check) in [(&g_zero, false), (&g_zero_rows, false), (&h_zero, true)] {
        let ro_z = osd_decode_bits_ple_oracle(
            basis,
            is_check,
            0,
            &obs_z,
            &mut bits_orc,
            Limits::unbounded(),
        )
        .expect("oracle zero f32");
        assert_eq!(bits_orc[0], 0);
        assert_eq!(rd_z.score, ro_z.score);
        assert!(ro_z.certified_ml);
    }
    let obs_z_inf = [1.0f32, -f32::INFINITY, 2.0, -0.5, 3.0];
    assert_eq!(
        osd_decode_with_route(&dec_z, &obs_z_inf, &mut bits_dec, &mut ws_z, OsdRoute::Auto),
        Err(Error::EmptySupport { coordinate: 1 })
    );
    assert_eq!(
        osd_decode_bits_ple_oracle(
            &g_zero,
            false,
            0,
            &obs_z_inf,
            &mut bits_orc,
            Limits::unbounded()
        ),
        Err(Error::EmptySupport { coordinate: 1 })
    );

    // Full (k == n == 4): osd_inspect_mrb + osd_decode_bits_ple_oracle on f32 and i8.
    let g_full = BitMatrix::identity(4).expect("id4");
    let h_full = BitMatrix::zeros(0, 4).expect("0x4");
    let dec_f = Decoder::from_generator(g_full.clone(), Config::new(4)).expect("dec_f");
    let mut ws_f_f32 = dec_f.workspace::<f32>().expect("ws_f_f32");
    let mut ws_f_i8 = dec_f.workspace::<i8>().expect("ws_f_i8");
    let obs_f_f32 = [-2.5f32, 3.0, -f32::INFINITY, 0.0];
    let obs_f_i8 = [-4i8, 3, -<i8 as Llr>::INFINITY, 5];
    let snap_f = osd_inspect_mrb(&dec_f, &obs_f_f32, &mut ws_f_f32, OsdRoute::Auto);
    assert_eq!(snap_f.mrb_cols.len(), 4);
    assert!(snap_f.lrp_cols.is_empty());
    let rd_ff = osd_decode_with_route(
        &dec_f,
        &obs_f_f32,
        &mut bits_dec,
        &mut ws_f_f32,
        OsdRoute::Auto,
    )
    .expect("full f32");
    for (basis, is_check) in [(&g_full, false), (&h_full, true)] {
        let ro_ff = osd_decode_bits_ple_oracle(
            basis,
            is_check,
            4,
            &obs_f_f32,
            &mut bits_orc,
            Limits::unbounded(),
        )
        .expect("oracle full f32");
        assert_eq!(bits_dec, bits_orc);
        assert_eq!(rd_ff.score, ro_ff.score);
        assert!(ro_ff.certified_ml);

        let rd_fi = osd_decode_with_route(
            &dec_f,
            &obs_f_i8,
            &mut bits_dec,
            &mut ws_f_i8,
            OsdRoute::Auto,
        )
        .expect("full i8");
        let ro_fi = osd_decode_bits_ple_oracle(
            basis,
            is_check,
            4,
            &obs_f_i8,
            &mut bits_orc,
            Limits::unbounded(),
        )
        .expect("oracle full i8");
        assert_eq!(bits_dec, bits_orc);
        assert_eq!(rd_fi.score, ro_fi.score);
    }

    // Wide h > 256 (270, 3): order-2 improvement with deliberate LLR ordering so w=2 leaves reach
    // both score_nibble_lut(pruned=true), DyadicSum early leaf break, and lower_bound_ge_best.
    let g270 = wide_270_3_generator();
    let mut cw12 = vec![0u8; 270];
    for (c, bit) in cw12.iter_mut().enumerate() {
        *bit = u8::from(g270.get(1, c) ^ g270.get(2, c));
    }
    let first_lrp_zero = (3..270usize)
        .find(|&c| cw12[c] == 0)
        .expect("lrp zero exists");
    let mut obs270_i8 = vec![0i8; 270];
    let mut obs270_f32 = vec![0.0f32; 270];
    obs270_i8[0] = 12;
    obs270_i8[1] = 11;
    obs270_i8[2] = 10;
    obs270_f32[0] = 12.0;
    obs270_f32[1] = 11.0;
    obs270_f32[2] = 10.0;
    for c in 3..270usize {
        let sign = if cw12[c] == 1 { -1 } else { 1 };
        let val = if c == first_lrp_zero { -2 } else { 2 * sign };
        obs270_i8[c] = val;
        obs270_f32[c] = f32::from(val);
    }
    let clean270_i8 = vec![20i8; 270];
    let dec270 = Decoder::from_generator(g270.clone(), Config::new(2)).expect("dec270");
    verify_pruned_unpruned_oracle(&g270, false, &dec270, 2, &[obs270_i8, clean270_i8]);
    verify_pruned_unpruned_oracle(&g270, false, &dec270, 2, &[obs270_f32]);

    // Active ple_oracle edge cases on Hamming(7, 4): EmptySupport, all MRB known (f == 0),
    // min_distance certification at order 0, and prefix_ge certification after w <= max_w.
    let g7 = hamming7_4_generator();
    let lim_d3 = Limits::unbounded().with_min_distance(NonZeroUsize::new(3).expect("nz"));
    let inf_i8 = <i8 as Llr>::INFINITY;
    let mut out7 = [0u8; 1];

    // Conflicting known LRP bit at coordinate 4 on all-zero MRB.
    let err_empty = osd_decode_bits_ple_oracle(
        &g7,
        false,
        1,
        &[inf_i8, inf_i8, inf_i8, inf_i8, -inf_i8, 5, 5],
        &mut out7,
        Limits::unbounded(),
    )
    .expect_err("order-0 EmptySupport in oracle");
    assert_eq!(err_empty, Error::EmptySupport { coordinate: 4 });

    // All 4 MRB coords known (f == 0): certifies ML immediately without search.
    let rep_f0 = osd_decode_bits_ple_oracle(
        &g7,
        false,
        2,
        &[inf_i8, inf_i8, inf_i8, inf_i8, 5, 5, 5],
        &mut out7,
        Limits::unbounded(),
    )
    .expect("f == 0 oracle");
    assert_eq!(rep_f0.termination, Termination::CertifiedMl);
    assert!(rep_f0.certified_ml);

    // Order-0 min_distance=3 certification.
    let rep_d3_o0 = osd_decode_bits_ple_oracle(
        &g7,
        false,
        0,
        &[20.0f32, 20.0, 20.0, 20.0, 20.0, 20.0, -1.0],
        &mut out7,
        lim_d3,
    )
    .expect("order-0 min_distance ML");
    assert_eq!(rep_d3_o0.termination, Termination::CertifiedMl);

    // Order-1 with f == 4 and strong top-2 MRB mags -> prefix_ge(2) triggers CertifiedMl.
    let rep_prefix_cert = osd_decode_bits_ple_oracle(
        &g7,
        false,
        1,
        &[100.0f32, 100.0, 1.0, 1.0, 100.0, 100.0, 100.0],
        &mut out7,
        Limits::unbounded(),
    )
    .expect("prefix_ge certification in oracle");
    assert_eq!(rep_prefix_cert.termination, Termination::CertifiedMl);
    assert!(rep_prefix_cert.certified_ml);

    check_ple_oracle_and_exhaustive_edges::<i8>();
    check_ple_oracle_and_exhaustive_edges::<i16>();
    check_ple_oracle_and_exhaustive_edges::<f32>();
}

#[cfg(feature = "internals")]
fn check_ple_oracle_and_exhaustive_edges<L: Llr + From<i8> + core::ops::Neg<Output = L>>() {
    let from_i8 = L::from;
    let g0 = BitMatrix::zeros(0, 0).expect("0x0");
    let g_zero = BitMatrix::zeros(0, 5).expect("0x5");
    let g_full = BitMatrix::identity(4).expect("id4");
    let g7 = hamming7_4_generator();
    let lim_d3 = Limits::unbounded().with_min_distance(NonZeroUsize::new(3).expect("nz"));

    // exhaustive_ml_binary degenerate n == 0, k == 0, and NoCandidate paths.
    let (cnt0, score0) = exhaustive_ml_binary::<L>(&g0, &[], &mut []).expect("exh 0x0");
    assert_eq!(cnt0, 1);
    assert!(score0.is_zero());
    let obs_zero: [L; 5] = [4, -3, 1, -2, 5].map(from_i8);
    let mut out_exh = [Elem::<Gf1>::ONE; 5];
    let (cnt_z, _) = exhaustive_ml_binary::<L>(&g_zero, &obs_zero, &mut out_exh).expect("exh zero");
    assert_eq!(cnt_z, 1);
    assert_eq!(out_exh, [Elem::<Gf1>::ZERO; 5]);
    let obs_zero_inf: [L; 5] = [from_i8(4), -L::INFINITY, from_i8(1), from_i8(2), from_i8(5)];
    assert_eq!(
        exhaustive_ml_binary::<L>(&g_zero, &obs_zero_inf, &mut out_exh).expect_err("exh inf"),
        Error::NoCandidate
    );

    // Degenerate PLE oracle paths across all Llr types.
    assert!(
        osd_decode_bits_ple_oracle::<L>(&g0, false, 0, &[], &mut [], Limits::unbounded())
            .expect("ple 0x0")
            .certified_ml
    );
    let mut bits1 = [0u8; 1];
    assert!(
        osd_decode_bits_ple_oracle::<L>(
            &g_zero,
            false,
            0,
            &obs_zero,
            &mut bits1,
            Limits::unbounded()
        )
        .expect("ple k==0")
        .certified_ml
    );
    assert_eq!(
        osd_decode_bits_ple_oracle::<L>(
            &g_zero,
            false,
            0,
            &obs_zero_inf,
            &mut bits1,
            Limits::unbounded(),
        ),
        Err(Error::EmptySupport { coordinate: 1 })
    );
    let obs_full = [-L::INFINITY, from_i8(3), from_i8(-2), from_i8(4)];
    assert!(
        osd_decode_bits_ple_oracle::<L>(
            &g_full,
            false,
            4,
            &obs_full,
            &mut bits1,
            Limits::unbounded()
        )
        .expect("ple k==n")
        .certified_ml
    );

    // Active PLE oracle branches across i8 / i16 / f32.
    assert_eq!(
        osd_decode_bits_ple_oracle::<L>(
            &g7,
            false,
            1,
            &[
                L::INFINITY,
                L::INFINITY,
                L::INFINITY,
                L::INFINITY,
                -L::INFINITY,
                from_i8(5),
                from_i8(5),
            ],
            &mut bits1,
            Limits::unbounded(),
        ),
        Err(Error::EmptySupport { coordinate: 4 })
    );
    assert!(
        osd_decode_bits_ple_oracle::<L>(
            &g7,
            false,
            2,
            &[
                L::INFINITY,
                L::INFINITY,
                L::INFINITY,
                L::INFINITY,
                from_i8(5),
                from_i8(5),
                from_i8(5),
            ],
            &mut bits1,
            Limits::unbounded(),
        )
        .expect("f==0")
        .certified_ml
    );
    assert!(
        osd_decode_bits_ple_oracle::<L>(
            &g7,
            false,
            0,
            &[20, 20, 20, 20, 20, 20, -1].map(from_i8),
            &mut bits1,
            lim_d3,
        )
        .expect("min_distance ML")
        .certified_ml
    );
    assert!(
        osd_decode_bits_ple_oracle::<L>(
            &g7,
            false,
            1,
            &[60, 60, 1, 1, 60, 60, 60].map(from_i8),
            &mut bits1,
            Limits::unbounded(),
        )
        .expect("prefix_ge ML")
        .certified_ml
    );
}
