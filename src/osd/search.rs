//! OSD order-0 support check, iterative branch-and-bound reprocessing,
//! exact integer/dyadic scoring, ML certificates, and the `gfm::bits::Ple` oracle.

use crate::alloc_util::try_vec_filled;
use crate::error::Error;
use crate::metric::{BinaryObsCache, DyadicSum, InternalCost, LlrKind};
use crate::osd::config::Config;
use crate::osd::mrb::sort_order_idx;
use crate::osd::workspace::{Report, StackFrame, Workspace};
use crate::search::{Limits, Score, Termination, check_trial_budget, validate_min_distance};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::ops::Add;
use fgf::Elem;
use gfm::bits::{BitMatrix, Ple as BitPle, PleScratch as BitPleScratch};
use linear_code::code::Gf1;
use softmetric::llr::Llr;

#[inline]
pub(crate) const fn zero_score(kind: LlrKind) -> Score {
    if kind.is_integer() {
        Score::Integer(0)
    } else {
        Score::Real(0.0)
    }
}

#[inline]
fn xor_row_slice(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= s;
    }
}

fn score_d_full<L: Llr>(ws: &Workspace<L>, d: &[u64]) -> InternalCost {
    if ws.kind.is_integer() {
        let mut sum = 0u64;
        for (word_idx, &word) in d.iter().enumerate() {
            let mut w = word;
            let base = word_idx * 64;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                sum += ws.lrp_mag_int[base + tz];
                w &= w - 1;
            }
        }
        InternalCost::Int(sum)
    } else {
        let mut sum = DyadicSum::ZERO;
        for (word_idx, &word) in d.iter().enumerate() {
            let mut w = word;
            let base = word_idx * 64;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                sum.add_f32(ws.lrp_mag_f32[base + tz]);
                w &= w - 1;
            }
        }
        InternalCost::Dyadic(sum)
    }
}

fn certifies_ml_osd<L: Llr>(
    ws: &mut Workspace<L>,
    best_score: InternalCost,
    min_distance: usize,
) -> bool {
    let lrp_discrep: usize = ws.d_best.iter().map(|w| w.count_ones() as usize).sum();
    let e = ws.best_flips.len() + lrp_discrep;
    if e >= min_distance {
        return false;
    }
    let needed = min_distance - e;

    if ws.stamp == u64::MAX {
        ws.discrep_stamp.fill(0);
        ws.stamp = 1;
    } else {
        ws.stamp += 1;
    }
    let stamp = ws.stamp;

    for &mrb_idx in &ws.best_flips {
        ws.discrep_stamp[ws.mrb_cols[mrb_idx]] = stamp;
    }
    for (word_idx, &word) in ws.d_best.iter().enumerate() {
        let mut w = word;
        let base = word_idx * 64;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            ws.discrep_stamp[ws.lrp_cols[base + tz]] = stamp;
            w &= w - 1;
        }
    }

    let mut taken = 0usize;
    if ws.kind.is_integer() {
        let mut lb = 0u64;
        for &coord in ws.order_idx.iter().rev() {
            if ws.discrep_stamp[coord] != stamp {
                if ws.known[coord] {
                    return true;
                }
                lb += ws.mag_int[coord];
                taken += 1;
                if taken == needed {
                    break;
                }
            }
        }
        if taken < needed {
            return false;
        }
        match best_score {
            InternalCost::Int(s) => s <= lb,
            InternalCost::Dyadic(_) => unreachable!("integer LLR uses Int cost"),
        }
    } else {
        let mut lb = DyadicSum::ZERO;
        for &coord in ws.order_idx.iter().rev() {
            if ws.discrep_stamp[coord] != stamp {
                if ws.known[coord] {
                    return true;
                }
                lb.add_f32(ws.mag_f32[coord]);
                taken += 1;
                if taken == needed {
                    break;
                }
            }
        }
        if taken < needed {
            return false;
        }
        match best_score {
            InternalCost::Dyadic(s) => s.cmp_exact(&lb) != Ordering::Greater,
            InternalCost::Int(_) => unreachable!("float LLR uses Dyadic cost"),
        }
    }
}

fn reconstruct_cand_bits<L: Llr>(ws: &mut Workspace<L>) {
    ws.cand_bits.copy_from_slice(&ws.hard);
    for &mrb_idx in &ws.best_flips {
        let coord = ws.mrb_cols[mrb_idx];
        ws.cand_bits[coord] ^= 1;
    }
    for (word_idx, &word) in ws.d_best.iter().enumerate() {
        let mut w = word;
        let base = word_idx * 64;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            let coord = ws.lrp_cols[base + tz];
            ws.cand_bits[coord] ^= 1;
            w &= w - 1;
        }
    }
}

fn build_byte_lut<T: Copy + Add<Output = T>>(
    h: usize,
    parity_words: usize,
    lrp_mag: &[u64],
    lut: &mut [T],
    zero: T,
    cast: impl Fn(u64) -> T,
) {
    let total_bytes = parity_words * 8;
    for byte_idx in 0..total_bytes {
        let table = &mut lut[byte_idx * 256..(byte_idx + 1) * 256];
        let bit_base = byte_idx * 8;
        if bit_base >= h {
            table.fill(zero);
        } else {
            table[0] = zero;
            for b in 0..8 {
                let m = if bit_base + b < h {
                    cast(lrp_mag[bit_base + b])
                } else {
                    zero
                };
                let stride = 1usize << b;
                for prev in 0..stride {
                    table[stride + prev] = table[prev] + m;
                }
            }
        }
    }
}

fn build_nibble_lut(h: usize, parity_words: usize, lrp_mag: &[u64], lut: &mut [u32]) {
    let total_nibbles = parity_words * 16;
    for nib_idx in 0..total_nibbles {
        let table = &mut lut[nib_idx * 16..(nib_idx + 1) * 16];
        let bit_base = nib_idx * 4;
        if bit_base >= h {
            table.fill(0);
        } else {
            table[0] = 0;
            for b in 0..4 {
                let m = if bit_base + b < h {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        lrp_mag[bit_base + b] as u32
                    }
                } else {
                    0
                };
                let stride = 1usize << b;
                for prev in 0..stride {
                    table[stride + prev] = table[prev] + m;
                }
            }
        }
    }
}

#[inline]
fn sum_bytes<T: Copy + Into<u64>>(word: u64, lut: &[T], base: usize) -> u64 {
    Into::<u64>::into(lut[base + (word & 0xff) as usize])
        + Into::<u64>::into(lut[base + 256 + ((word >> 8) & 0xff) as usize])
        + Into::<u64>::into(lut[base + 512 + ((word >> 16) & 0xff) as usize])
        + Into::<u64>::into(lut[base + 768 + ((word >> 24) & 0xff) as usize])
        + Into::<u64>::into(lut[base + 1024 + ((word >> 32) & 0xff) as usize])
        + Into::<u64>::into(lut[base + 1280 + ((word >> 40) & 0xff) as usize])
        + Into::<u64>::into(lut[base + 1536 + ((word >> 48) & 0xff) as usize])
        + Into::<u64>::into(lut[base + 1792 + ((word >> 56) & 0xff) as usize])
}

#[inline]
fn score_byte_lut<T: Copy + Into<u64>>(
    d_cur: &[u64],
    lut: &[T],
    leaf_cost: u64,
    best_score: u64,
    pruned: bool,
) -> Option<u64> {
    let mut cand = leaf_cost;
    for (w_idx, &word) in d_cur.iter().enumerate() {
        if word == 0 {
            continue;
        }
        cand += sum_bytes(word, lut, w_idx * (8 * 256));
        if pruned && cand >= best_score {
            return None;
        }
    }
    if cand < best_score { Some(cand) } else { None }
}

#[inline]
fn score_nibble_lut(
    d_cur: &[u64],
    lut: &[u32],
    leaf_cost: u64,
    best_score: u64,
    pruned: bool,
) -> Option<u64> {
    let mut cand = leaf_cost;
    for (w_idx, &word) in d_cur.iter().enumerate() {
        if word == 0 {
            continue;
        }
        let mut w = word;
        let mut base = w_idx * (16 * 16);
        for _ in 0..4 {
            let chunk = w & 0xffff;
            if chunk != 0 {
                let n0 = (chunk & 0xf) as usize;
                let n1 = ((chunk >> 4) & 0xf) as usize;
                let n2 = ((chunk >> 8) & 0xf) as usize;
                let n3 = ((chunk >> 12) & 0xf) as usize;
                cand += u64::from(lut[base + n0])
                    + u64::from(lut[base + 16 + n1])
                    + u64::from(lut[base + 32 + n2])
                    + u64::from(lut[base + 48 + n3]);
                if pruned && cand >= best_score {
                    return None;
                }
            }
            w >>= 16;
            base += 64;
        }
    }
    if cand < best_score { Some(cand) } else { None }
}

#[inline]
fn evaluate_leaf_improvement<L: Llr>(
    ws: &Workspace<L>,
    h: usize,
    leaf_cost: InternalCost,
    best_score: InternalCost,
    pruned: bool,
) -> Option<InternalCost> {
    if ws.kind.is_integer() {
        let leaf_u64 = match leaf_cost {
            InternalCost::Int(v) => v,
            InternalCost::Dyadic(_) => unreachable!(),
        };
        let best_u64 = match best_score {
            InternalCost::Int(v) => v,
            InternalCost::Dyadic(_) => unreachable!(),
        };
        let improved = if h > 256 {
            score_nibble_lut(&ws.d_cur, &ws.lut_u32, leaf_u64, best_u64, pruned)
        } else if matches!(ws.kind, LlrKind::I8) {
            score_byte_lut(&ws.d_cur, &ws.lut_u16, leaf_u64, best_u64, pruned)
        } else {
            score_byte_lut(&ws.d_cur, &ws.lut_u32, leaf_u64, best_u64, pruned)
        };
        improved.map(InternalCost::Int)
    } else {
        let mut cand = match leaf_cost {
            InternalCost::Dyadic(s) => s,
            InternalCost::Int(_) => unreachable!(),
        };
        let best_d = match best_score {
            InternalCost::Dyadic(s) => s,
            InternalCost::Int(_) => unreachable!(),
        };
        for (word_idx, &word) in ws.d_cur.iter().enumerate() {
            let mut w = word;
            let base = word_idx * 64;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                cand.add_f32(ws.lrp_mag_f32[base + tz]);
                if pruned && cand.cmp_exact(&best_d) != Ordering::Less {
                    return None;
                }
                w &= w - 1;
            }
        }
        if cand.cmp_exact(&best_d) == Ordering::Less {
            Some(InternalCost::Dyadic(cand))
        } else {
            None
        }
    }
}

#[inline]
fn add_mrb_cost<L: Llr>(cost: InternalCost, ws: &Workspace<L>, j: usize) -> InternalCost {
    match cost {
        InternalCost::Int(v) => InternalCost::Int(v + ws.a_int[j]),
        InternalCost::Dyadic(mut s) => {
            s.add_f32(ws.a_f32[j]);
            InternalCost::Dyadic(s)
        }
    }
}

#[inline]
fn lower_bound_ge_best<L: Llr>(
    cur_cost: InternalCost,
    ws: &Workspace<L>,
    next_j: usize,
    rem: usize,
    best_score: InternalCost,
) -> bool {
    match (cur_cost, best_score) {
        (InternalCost::Int(mut lb), InternalCost::Int(best)) => {
            for &m in &ws.a_int[next_j..next_j + rem] {
                lb += m;
            }
            lb >= best
        }
        (InternalCost::Dyadic(mut lb), InternalCost::Dyadic(best)) => {
            for &m in &ws.a_f32[next_j..next_j + rem] {
                lb.add_f32(m);
            }
            lb.cmp_exact(&best) != Ordering::Less
        }
        _ => unreachable!(),
    }
}

#[inline]
fn prefix_lb_ge_best<L: Llr>(ws: &Workspace<L>, w: usize, best_score: InternalCost) -> bool {
    match best_score {
        InternalCost::Int(best) => ws.prefix_lb_int[w] >= best,
        InternalCost::Dyadic(best) => ws.prefix_lb_dyadic[w].cmp_exact(&best) != Ordering::Less,
    }
}

pub(crate) fn search_active<L: Llr>(
    n: usize,
    k: usize,
    config: Config,
    pruned: bool,
    ws: &mut Workspace<L>,
) -> Result<Report, Error> {
    let h = n - k;
    let parity_words = ws.parity_words;
    let is_int = ws.kind.is_integer();

    ws.lrp_hard_packed.fill(0);
    for (b, &coord) in ws.lrp_cols.iter().enumerate() {
        if ws.hard[coord] != 0 {
            ws.lrp_hard_packed[b / 64] |= 1u64 << (b % 64);
        }
        ws.lrp_known[b] = ws.known[coord];
        if is_int {
            ws.lrp_mag_int[b] = ws.mag_int[coord];
        } else {
            ws.lrp_mag_f32[b] = ws.mag_f32[coord];
        }
    }

    ws.d0.copy_from_slice(&ws.lrp_hard_packed);
    for a in 0..k {
        let coord = ws.mrb_cols[a];
        if ws.hard[coord] != 0 {
            xor_row_slice(
                &mut ws.d0,
                &ws.p_rows[a * parity_words..(a + 1) * parity_words],
            );
        }
    }

    // Known-bit OSD theorem: any contradiction in known LRP positions makes support globally empty.
    for (b, &is_known) in ws.lrp_known.iter().enumerate() {
        if is_known && ((ws.d0[b / 64] >> (b % 64)) & 1) != 0 {
            return Err(Error::EmptySupport {
                coordinate: ws.lrp_cols[b],
            });
        }
    }

    check_trial_budget(0, config.limits.max_trials)?;
    let mut attempted = 1usize;
    let mut supported = 1usize;
    let mut best_score = score_d_full(ws, &ws.d0);
    ws.d_best.copy_from_slice(&ws.d0);
    ws.best_flips.clear();
    let mut termination = Termination::SearchComplete;
    let mut certified_ml = false;

    if let Some(min_dist) = config.limits.min_distance
        && certifies_ml_osd(ws, best_score, min_dist.get())
    {
        termination = Termination::CertifiedMl;
        certified_ml = true;
    }

    let known_mrb = ws.mrb_cols.partition_point(|&coord| ws.known[coord]);
    let f = k - known_mrb;
    if f == 0 {
        termination = Termination::CertifiedMl;
        certified_ml = true;
    }

    let max_w = config.order.min(f);
    if certified_ml || max_w == 0 {
        reconstruct_cand_bits(ws);
        return Ok(Report {
            attempted_trials: attempted,
            supported_candidates: supported,
            score: best_score.to_score(),
            winning_weight: ws.best_flips.len(),
            termination,
            certified_ml,
        });
    }

    // Entering w >= 1: build ascending finite MRB costs, prefix lower bounds, and fresh integer LUT.
    if is_int {
        ws.prefix_lb_int[0] = 0;
        for j in 0..f {
            let val = ws.mag_int[ws.mrb_cols[k - 1 - j]];
            ws.a_int[j] = val;
            ws.prefix_lb_int[j + 1] = ws.prefix_lb_int[j] + val;
        }
        if h > 256 {
            build_nibble_lut(h, parity_words, &ws.lrp_mag_int, &mut ws.lut_u32);
        } else if matches!(ws.kind, LlrKind::I8) {
            #[allow(clippy::cast_possible_truncation)]
            build_byte_lut(
                h,
                parity_words,
                &ws.lrp_mag_int,
                &mut ws.lut_u16,
                0u16,
                |v| v as u16,
            );
        } else {
            #[allow(clippy::cast_possible_truncation)]
            build_byte_lut(
                h,
                parity_words,
                &ws.lrp_mag_int,
                &mut ws.lut_u32,
                0u32,
                |v| v as u32,
            );
        }
    } else {
        ws.prefix_lb_dyadic[0] = DyadicSum::ZERO;
        for j in 0..f {
            let val = ws.mag_f32[ws.mrb_cols[k - 1 - j]];
            ws.a_f32[j] = val;
            let mut next_lb = ws.prefix_lb_dyadic[j];
            next_lb.add_f32(val);
            ws.prefix_lb_dyadic[j + 1] = next_lb;
        }
    }

    for w in 1..=max_w {
        if pruned && prefix_lb_ge_best(ws, w, best_score) {
            termination = Termination::CertifiedMl;
            certified_ml = true;
            break;
        }

        ws.d_cur.copy_from_slice(&ws.d0);
        ws.cur_flips.clear();
        ws.dfs_stack.clear();
        let mut cur_mrb_cost = InternalCost::zero(is_int);
        let mut next_j = 0usize;

        loop {
            let depth = ws.dfs_stack.len();
            let rem = w - depth;

            if rem > f - next_j
                || (pruned && lower_bound_ge_best(cur_mrb_cost, ws, next_j, rem, best_score))
            {
                let Some(frame) = ws.dfs_stack.pop() else {
                    break;
                };
                let pop_mrb_idx = k - 1 - frame.chosen_j;
                xor_row_slice(
                    &mut ws.d_cur,
                    &ws.p_rows[pop_mrb_idx * parity_words..(pop_mrb_idx + 1) * parity_words],
                );
                cur_mrb_cost = frame.saved_cost;
                ws.cur_flips.pop();
                next_j = frame.next_j;
                continue;
            }

            let j = next_j;
            let mrb_idx = k - 1 - j;
            if depth + 1 == w {
                check_trial_budget(attempted, config.limits.max_trials)?;
                attempted += 1;
                supported += 1;

                xor_row_slice(
                    &mut ws.d_cur,
                    &ws.p_rows[mrb_idx * parity_words..(mrb_idx + 1) * parity_words],
                );
                let leaf_cost = add_mrb_cost(cur_mrb_cost, ws, j);
                ws.cur_flips.push(mrb_idx);

                if let Some(cand_score) =
                    evaluate_leaf_improvement(ws, h, leaf_cost, best_score, pruned)
                {
                    best_score = cand_score;
                    ws.d_best.copy_from_slice(&ws.d_cur);
                    ws.best_flips.clear();
                    ws.best_flips.extend_from_slice(&ws.cur_flips);

                    if let Some(min_dist) = config.limits.min_distance
                        && certifies_ml_osd(ws, best_score, min_dist.get())
                    {
                        termination = Termination::CertifiedMl;
                        certified_ml = true;
                        break;
                    }
                }

                ws.cur_flips.pop();
                xor_row_slice(
                    &mut ws.d_cur,
                    &ws.p_rows[mrb_idx * parity_words..(mrb_idx + 1) * parity_words],
                );
                next_j = j + 1;
            } else {
                ws.dfs_stack.push(StackFrame {
                    next_j: j + 1,
                    chosen_j: j,
                    saved_cost: cur_mrb_cost,
                });
                xor_row_slice(
                    &mut ws.d_cur,
                    &ws.p_rows[mrb_idx * parity_words..(mrb_idx + 1) * parity_words],
                );
                cur_mrb_cost = add_mrb_cost(cur_mrb_cost, ws, j);
                ws.cur_flips.push(mrb_idx);
                next_j = j + 1;
            }
        }

        if certified_ml {
            break;
        }
    }

    if !certified_ml && pruned && (max_w == f || prefix_lb_ge_best(ws, max_w + 1, best_score)) {
        termination = Termination::CertifiedMl;
        certified_ml = true;
    }

    reconstruct_cand_bits(ws);
    Ok(Report {
        attempted_trials: attempted,
        supported_candidates: supported,
        score: best_score.to_score(),
        winning_weight: ws.best_flips.len(),
        termination,
        certified_ml,
    })
}

/// Independent reference OSD decoder built directly on [`gfm::bits::Ple`] and [`BinaryObsCache`].
#[allow(dead_code)]
#[track_caller]
pub(crate) fn decode_bits_ple_oracle<L: Llr>(
    basis: &BitMatrix,
    is_check: bool,
    order: usize,
    observation: &[L],
    out: &mut [u8],
    limits: Limits,
) -> Result<Report, Error> {
    let n = basis.cols();
    assert_eq!(
        observation.len(),
        n,
        "osd::decode_bits_ple_oracle: observation length {} does not match code length {n}",
        observation.len()
    );
    let live = fgf::ops::bits::bytes_for(n);
    assert!(
        out.len() >= live,
        "osd::decode_bits_ple_oracle: output length {} smaller than required {live} bytes",
        out.len()
    );
    validate_min_distance("osd::decode_bits_ple_oracle", limits.min_distance, n);

    let kind = LlrKind::of::<L>();
    if n == 0 {
        assert_eq!(
            order, 0,
            "osd::decode_bits_ple_oracle: order {order} exceeds dimension 0"
        );
        check_trial_budget(0, limits.max_trials)?;
        return Ok(Report {
            attempted_trials: 1,
            supported_candidates: 1,
            score: zero_score(kind),
            winning_weight: 0,
            termination: Termination::CertifiedMl,
            certified_ml: true,
        });
    }

    let k = if basis.rows() == 0 {
        if is_check { n } else { 0 }
    } else {
        let mut scratch = BitPleScratch::new();
        let ple = BitPle::decompose(basis.clone(), &mut scratch);
        if is_check { n - ple.rank() } else { ple.rank() }
    };
    assert!(
        order <= k,
        "osd::decode_bits_ple_oracle: order {order} exceeds code dimension {k}"
    );

    kind.check_length(n)?;
    let mut cache = BinaryObsCache::new::<L>(n)?;
    cache.ingest(observation);

    if k == 0 {
        for (i, (&is_known, &hard)) in cache.known.iter().zip(&cache.hard).enumerate() {
            if is_known && hard != 0 {
                return Err(Error::EmptySupport { coordinate: i });
            }
        }
        check_trial_budget(0, limits.max_trials)?;
        let zero_word = vec![Elem::<Gf1>::ZERO; n];
        let cost = cache
            .score_candidate(&zero_word)
            .expect("zero codeword supported");
        out[..live].fill(0);
        return Ok(Report {
            attempted_trials: 1,
            supported_candidates: 1,
            score: cost.to_score(),
            winning_weight: 0,
            termination: Termination::CertifiedMl,
            certified_ml: true,
        });
    }

    if k == n {
        check_trial_budget(0, limits.max_trials)?;
        out[..live].fill(0);
        for (i, &bit) in cache.hard.iter().enumerate() {
            if bit != 0 {
                out[i / 8] |= 1 << (i % 8);
            }
        }
        return Ok(Report {
            attempted_trials: 1,
            supported_candidates: 1,
            score: zero_score(kind),
            winning_weight: 0,
            termination: Termination::CertifiedMl,
            certified_ml: true,
        });
    }

    // Active 0 < k < n: build MRB directly with `gfm::bits::Ple`.
    let h = n - k;
    let mut order_idx = try_vec_filled(n, 0usize)?;
    sort_order_idx(
        kind,
        &cache.known,
        &cache.mag_int,
        &cache.mag_f32,
        &mut order_idx,
    );

    let mut mrb_cols = vec![0usize; k];
    let mut lrp_cols = vec![0usize; h];
    let mut p_mat = vec![0u8; k * h];

    let mut perm_mat = BitMatrix::zeros(basis.rows(), n)?;
    if !is_check {
        for r in 0..basis.rows() {
            for (c, &orig_col) in order_idx.iter().enumerate() {
                if basis.get(r, orig_col) {
                    perm_mat.set(r, c, true);
                }
            }
        }
        let mut scratch = BitPleScratch::new();
        let ple = BitPle::decompose(perm_mat, &mut scratch);
        let mut rref = BitMatrix::zeros(basis.rows(), n)?;
        ple.rref_into(&mut rref);
        let prof = ple.col_rank_profile();
        let mut is_piv = vec![false; n];
        for &c in prof {
            is_piv[c] = true;
        }
        let non_prof: Vec<usize> = (0..n).filter(|&c| !is_piv[c]).collect();
        for (a, &p_col) in prof.iter().enumerate() {
            mrb_cols[a] = order_idx[p_col];
        }
        for (b, &np_col) in non_prof.iter().enumerate() {
            lrp_cols[b] = order_idx[np_col];
        }
        for a in 0..k {
            for (b, &np_col) in non_prof.iter().enumerate() {
                p_mat[a * h + b] = u8::from(rref.get(a, np_col));
            }
        }
    } else {
        for r in 0..basis.rows() {
            for c in 0..n {
                if basis.get(r, order_idx[n - 1 - c]) {
                    perm_mat.set(r, c, true);
                }
            }
        }
        let mut scratch = BitPleScratch::new();
        let ple = BitPle::decompose(perm_mat, &mut scratch);
        let mut rref = BitMatrix::zeros(basis.rows(), n)?;
        ple.rref_into(&mut rref);
        let j_rev = ple.col_rank_profile();
        let mut is_piv = vec![false; n];
        for &c in j_rev {
            is_piv[c] = true;
        }
        let i_rev: Vec<usize> = (0..n).filter(|&c| !is_piv[c]).collect();
        for b in 0..h {
            lrp_cols[b] = order_idx[n - 1 - j_rev[h - 1 - b]];
        }
        for a in 0..k {
            mrb_cols[a] = order_idx[n - 1 - i_rev[k - 1 - a]];
        }
        for a in 0..k {
            let col = i_rev[k - 1 - a];
            for b in 0..h {
                p_mat[a * h + b] = u8::from(rref.get(h - 1 - b, col));
            }
        }
    }

    // Order-0 codeword in Elem<Gf1>
    let mut c0 = vec![Elem::<Gf1>::ZERO; n];
    for &coord in &mrb_cols {
        if cache.hard[coord] != 0 {
            c0[coord] = Elem::<Gf1>::ONE;
        }
    }
    for (b, &coord) in lrp_cols.iter().enumerate() {
        let mut acc = 0u8;
        for (a, &m_coord) in mrb_cols.iter().enumerate() {
            if cache.hard[m_coord] != 0 {
                acc ^= p_mat[a * h + b];
            }
        }
        if acc != 0 {
            c0[coord] = Elem::<Gf1>::ONE;
        }
    }

    for &coord in &lrp_cols {
        let bit = u8::from(!c0[coord].is_zero());
        if cache.known[coord] && bit != cache.hard[coord] {
            return Err(Error::EmptySupport { coordinate: coord });
        }
    }

    check_trial_budget(0, limits.max_trials)?;
    let mut attempted = 1usize;
    let mut supported = 1usize;
    let mut best_word = c0.clone();
    let mut best_score = cache
        .score_candidate(&best_word)
        .expect("order-0 codeword is supported");
    let mut winning_weight = 0usize;
    let mut termination = Termination::SearchComplete;
    let mut certified_ml = false;

    if let Some(d) = limits.min_distance
        && cache.certifies_ml(&best_word, best_score, d.get())
    {
        termination = Termination::CertifiedMl;
        certified_ml = true;
    }

    let known_mrb = mrb_cols.partition_point(|&c| cache.known[c]);
    let f = k - known_mrb;
    if f == 0 {
        termination = Termination::CertifiedMl;
        certified_ml = true;
    }

    let max_w = order.min(f);
    let is_int = kind.is_integer();
    if !certified_ml && max_w > 0 {
        let mut a_int = Vec::new();
        let mut a_f32 = Vec::new();
        let mut prefix_int = Vec::new();
        let mut prefix_dyadic = Vec::new();
        if is_int {
            a_int.resize(f, 0u64);
            prefix_int.resize(f + 1, 0u64);
            for j in 0..f {
                let v = cache.mag_int[mrb_cols[k - 1 - j]];
                a_int[j] = v;
                prefix_int[j + 1] = prefix_int[j] + v;
            }
        } else {
            a_f32.resize(f, 0.0f32);
            prefix_dyadic.resize(f + 1, DyadicSum::ZERO);
            for j in 0..f {
                let v = cache.mag_f32[mrb_cols[k - 1 - j]];
                a_f32[j] = v;
                let mut s = prefix_dyadic[j];
                s.add_f32(v);
                prefix_dyadic[j + 1] = s;
            }
        }

        let prefix_ge = |w: usize, best: InternalCost| -> bool {
            match best {
                InternalCost::Int(b) => prefix_int[w] >= b,
                InternalCost::Dyadic(b) => prefix_dyadic[w].cmp_exact(&b) != Ordering::Less,
            }
        };

        struct OracleCtx<'a> {
            cache: &'a BinaryObsCache,
            mrb_cols: &'a [usize],
            lrp_cols: &'a [usize],
            p_mat: &'a [u8],
            c0: &'a [Elem<Gf1>],
            a_int: &'a [u64],
            a_f32: &'a [f32],
            k: usize,
            h: usize,
            f: usize,
            limits: Limits,
            attempted: usize,
            supported: usize,
            best_word: Vec<Elem<Gf1>>,
            best_score: InternalCost,
            winning_weight: usize,
            certified_ml: bool,
            flips: Vec<usize>,
        }

        fn dfs_oracle(
            ctx: &mut OracleCtx<'_>,
            w: usize,
            start_j: usize,
            cur_cost: InternalCost,
        ) -> Result<(), Error> {
            let depth = ctx.flips.len();
            if depth == w {
                check_trial_budget(ctx.attempted, ctx.limits.max_trials)?;
                ctx.attempted += 1;
                ctx.supported += 1;

                let mut cand = ctx.c0.to_vec();
                for &mrb_idx in &ctx.flips {
                    let mc = ctx.mrb_cols[mrb_idx];
                    cand[mc] = if cand[mc].is_zero() {
                        Elem::<Gf1>::ONE
                    } else {
                        Elem::<Gf1>::ZERO
                    };
                    for (b, &lc) in ctx.lrp_cols.iter().enumerate() {
                        if ctx.p_mat[mrb_idx * ctx.h + b] != 0 {
                            cand[lc] = if cand[lc].is_zero() {
                                Elem::<Gf1>::ONE
                            } else {
                                Elem::<Gf1>::ZERO
                            };
                        }
                    }
                }
                let score = ctx
                    .cache
                    .score_candidate(&cand)
                    .expect("finite MRB flip preserves known LRP bits");
                if score.cmp_exact(&ctx.best_score) == Ordering::Less {
                    ctx.best_score = score;
                    ctx.best_word = cand;
                    ctx.winning_weight = w;
                    if let Some(d) = ctx.limits.min_distance
                        && ctx
                            .cache
                            .certifies_ml(&ctx.best_word, ctx.best_score, d.get())
                    {
                        ctx.certified_ml = true;
                    }
                }
                return Ok(());
            }

            let rem = w - depth;
            for j in start_j..ctx.f {
                if rem > ctx.f - j {
                    break;
                }
                let lb_ge = match (cur_cost, ctx.best_score) {
                    (InternalCost::Int(mut lb), InternalCost::Int(best)) => {
                        for &v in &ctx.a_int[j..j + rem] {
                            lb += v;
                        }
                        lb >= best
                    }
                    (InternalCost::Dyadic(mut lb), InternalCost::Dyadic(best)) => {
                        for &v in &ctx.a_f32[j..j + rem] {
                            lb.add_f32(v);
                        }
                        lb.cmp_exact(&best) != Ordering::Less
                    }
                    _ => unreachable!(),
                };
                if lb_ge {
                    break;
                }
                let mrb_idx = ctx.k - 1 - j;
                let next_cost = match cur_cost {
                    InternalCost::Int(v) => InternalCost::Int(v + ctx.a_int[j]),
                    InternalCost::Dyadic(mut s) => {
                        s.add_f32(ctx.a_f32[j]);
                        InternalCost::Dyadic(s)
                    }
                };
                ctx.flips.push(mrb_idx);
                dfs_oracle(ctx, w, j + 1, next_cost)?;
                ctx.flips.pop();
                if ctx.certified_ml {
                    return Ok(());
                }
            }
            Ok(())
        }

        let mut ctx = OracleCtx {
            cache: &cache,
            mrb_cols: &mrb_cols,
            lrp_cols: &lrp_cols,
            p_mat: &p_mat,
            c0: &c0,
            a_int: &a_int,
            a_f32: &a_f32,
            k,
            h,
            f,
            limits,
            attempted,
            supported,
            best_word,
            best_score,
            winning_weight,
            certified_ml,
            flips: Vec::with_capacity(max_w),
        };

        for w in 1..=max_w {
            if prefix_ge(w, ctx.best_score) {
                ctx.certified_ml = true;
                termination = Termination::CertifiedMl;
                break;
            }
            dfs_oracle(&mut ctx, w, 0, InternalCost::zero(is_int))?;
            if ctx.certified_ml {
                termination = Termination::CertifiedMl;
                break;
            }
        }

        attempted = ctx.attempted;
        supported = ctx.supported;
        best_word = ctx.best_word;
        best_score = ctx.best_score;
        winning_weight = ctx.winning_weight;
        certified_ml = ctx.certified_ml;

        if !certified_ml && (max_w == f || prefix_ge(max_w + 1, best_score)) {
            termination = Termination::CertifiedMl;
            certified_ml = true;
        }
    }

    out[..live].fill(0);
    for (i, &sym) in best_word.iter().enumerate() {
        if !sym.is_zero() {
            out[i / 8] |= 1 << (i % 8);
        }
    }

    Ok(Report {
        attempted_trials: attempted,
        supported_candidates: supported,
        score: best_score.to_score(),
        winning_weight,
        termination,
        certified_ml,
    })
}
