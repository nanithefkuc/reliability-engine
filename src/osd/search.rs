//! OSD order-0 support check, iterative branch-and-bound reprocessing,
//! exact integer/dyadic scoring, ML certificates, and the `gfm::bits::Ple` oracle.

use crate::alloc_util::try_vec_filled;
use crate::error::Error;
use crate::metric::{BinaryObsCache, DyadicSum, InternalCost, LlrKind, f64_sum_slack};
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

#[inline]
fn next_stamp(discrep_stamp: &mut [u64], stamp_counter: &mut u64) -> u64 {
    if *stamp_counter == u64::MAX {
        discrep_stamp.fill(0);
        *stamp_counter = 1;
    } else {
        *stamp_counter += 1;
    }
    *stamp_counter
}

#[inline]
fn dyadic_reject_thresh(best: &DyadicSum, slack: f64) -> f64 {
    let best_f64 = best.to_f64();
    if best_f64 == 0.0 {
        0.0
    } else {
        best_f64 * (1.0 + slack)
    }
}

#[inline]
fn leaf_dyadic_from_cur_flips<L: Llr>(ws: &Workspace<L>) -> DyadicSum {
    let mut sum = DyadicSum::ZERO;
    for &mrb_idx in &ws.cur_flips {
        sum.add_f32(ws.mag_f32[ws.mrb_cols[mrb_idx]]);
    }
    sum
}

struct OrderPrefixState<'a> {
    order_idx: &'a [usize],
    known: &'a [bool],
    ready: &'a mut bool,
    bottom_d_has_known: &'a mut bool,
    bottom_d_stamped: &'a mut bool,
    bottom_d_stamp: &'a mut u64,
    rev_rank: &'a mut [usize],
    discrep_stamp: &'a mut [u64],
    stamp: &'a mut u64,
    mrb_cols: &'a [usize],
    lrp_cols: &'a [usize],
    best_flips: &'a [usize],
    d_best: &'a [u64],
}

fn stamp_bottom_d(state: &mut OrderPrefixState<'_>, min_distance: usize) -> u64 {
    if !*state.bottom_d_stamped {
        let b_stamp = next_stamp(state.discrep_stamp, state.stamp);
        *state.bottom_d_stamp = b_stamp;
        for (rank, &coord) in state.order_idx.iter().rev().take(min_distance).enumerate() {
            state.discrep_stamp[coord] = b_stamp;
            state.rev_rank[coord] = rank;
        }
        *state.bottom_d_stamped = true;
    }
    *state.bottom_d_stamp
}

fn stamp_discrepancies(state: &mut OrderPrefixState<'_>) -> u64 {
    *state.bottom_d_stamped = false;
    let stamp = next_stamp(state.discrep_stamp, state.stamp);
    for &mrb_idx in state.best_flips {
        state.discrep_stamp[state.mrb_cols[mrb_idx]] = stamp;
    }
    for (word_idx, &word) in state.d_best.iter().enumerate() {
        let mut w = word;
        let base = word_idx * 64;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            state.discrep_stamp[state.lrp_cols[base + tz]] = stamp;
            w &= w - 1;
        }
    }
    stamp
}

fn certifies_ml_osd_int(
    state: &mut OrderPrefixState<'_>,
    mag_int: &[u64],
    order_prefix_int: &mut [u64],
    best_score: u64,
    e: usize,
    min_distance: usize,
) -> bool {
    let needed = min_distance - e;
    if !*state.ready {
        *state.ready = true;
        *state.bottom_d_has_known = false;
        order_prefix_int[0] = 0;
        for (idx, &coord) in state.order_idx.iter().rev().take(min_distance).enumerate() {
            if state.known[coord] {
                *state.bottom_d_has_known = true;
                break;
            }
            order_prefix_int[idx + 1] = order_prefix_int[idx] + mag_int[coord];
        }
    }
    if *state.bottom_d_has_known || best_score <= order_prefix_int[needed] {
        return true;
    }

    let b_stamp = stamp_bottom_d(state, min_distance);
    let mut hits = 0usize;
    let mut hits_needed = 0usize;
    let mut hit_sum = 0u64;
    for &mrb_idx in state.best_flips {
        let coord = state.mrb_cols[mrb_idx];
        if state.discrep_stamp[coord] == b_stamp {
            hits += 1;
            hits_needed += usize::from(state.rev_rank[coord] < needed);
            hit_sum += mag_int[coord];
        }
    }
    for (word_idx, &word) in state.d_best.iter().enumerate() {
        let mut w = word;
        let base = word_idx * 64;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            let coord = state.lrp_cols[base + tz];
            if state.discrep_stamp[coord] == b_stamp {
                hits += 1;
                hits_needed += usize::from(state.rev_rank[coord] < needed);
                hit_sum += mag_int[coord];
            }
            w &= w - 1;
        }
    }
    if hits_needed == 0 {
        return false;
    }
    let exact_or_upper = order_prefix_int[min_distance] - hit_sum;
    if hits == e {
        return best_score <= exact_or_upper;
    }
    if best_score > exact_or_upper {
        return false;
    }

    let stamp = stamp_discrepancies(state);
    let mut taken = 0usize;
    let mut lb = 0u64;
    for &coord in state.order_idx.iter().rev() {
        if state.discrep_stamp[coord] != stamp {
            if state.known[coord] {
                return true;
            }
            lb += mag_int[coord];
            taken += 1;
            if taken == needed {
                break;
            }
        }
    }
    taken >= needed && best_score <= lb
}

fn certifies_ml_osd_f32(
    state: &mut OrderPrefixState<'_>,
    mag_f32: &[f32],
    order_prefix_dyadic: &mut [DyadicSum],
    best_score: DyadicSum,
    e: usize,
    min_distance: usize,
) -> bool {
    let needed = min_distance - e;
    if !*state.ready {
        *state.ready = true;
        *state.bottom_d_has_known = false;
        order_prefix_dyadic[0] = DyadicSum::ZERO;
        for (idx, &coord) in state.order_idx.iter().rev().take(min_distance).enumerate() {
            if state.known[coord] {
                *state.bottom_d_has_known = true;
                break;
            }
            let mut next = order_prefix_dyadic[idx];
            next.add_f32(mag_f32[coord]);
            order_prefix_dyadic[idx + 1] = next;
        }
    }
    if *state.bottom_d_has_known
        || best_score.cmp_exact(&order_prefix_dyadic[needed]) != Ordering::Greater
    {
        return true;
    }

    let b_stamp = stamp_bottom_d(state, min_distance);
    let mut hits = 0usize;
    let mut hits_needed = 0usize;
    let mut hit_sum = DyadicSum::ZERO;
    for &mrb_idx in state.best_flips {
        let coord = state.mrb_cols[mrb_idx];
        if state.discrep_stamp[coord] == b_stamp {
            hits += 1;
            hits_needed += usize::from(state.rev_rank[coord] < needed);
            hit_sum.add_f32(mag_f32[coord]);
        }
    }
    for (word_idx, &word) in state.d_best.iter().enumerate() {
        let mut w = word;
        let base = word_idx * 64;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            let coord = state.lrp_cols[base + tz];
            if state.discrep_stamp[coord] == b_stamp {
                hits += 1;
                hits_needed += usize::from(state.rev_rank[coord] < needed);
                hit_sum.add_f32(mag_f32[coord]);
            }
            w &= w - 1;
        }
    }
    if hits_needed == 0 {
        return false;
    }
    let exact_or_upper = order_prefix_dyadic[min_distance].sub_exact(&hit_sum);
    let cmp = best_score.cmp_exact(&exact_or_upper);
    if hits == e {
        return cmp != Ordering::Greater;
    }
    if cmp == Ordering::Greater {
        return false;
    }

    let stamp = stamp_discrepancies(state);
    let mut taken = 0usize;
    let mut lb = DyadicSum::ZERO;
    for &coord in state.order_idx.iter().rev() {
        if state.discrep_stamp[coord] != stamp {
            if state.known[coord] {
                return true;
            }
            lb.add_f32(mag_f32[coord]);
            taken += 1;
            if taken == needed {
                break;
            }
        }
    }
    taken >= needed && best_score.cmp_exact(&lb) != Ordering::Greater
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
    let mut state = OrderPrefixState {
        order_idx: &ws.order_idx,
        known: &ws.known,
        ready: &mut ws.order_prefix_ready,
        bottom_d_has_known: &mut ws.bottom_d_has_known,
        bottom_d_stamped: &mut ws.bottom_d_stamped,
        bottom_d_stamp: &mut ws.bottom_d_stamp,
        rev_rank: &mut ws.rev_rank,
        discrep_stamp: &mut ws.discrep_stamp,
        stamp: &mut ws.stamp,
        mrb_cols: &ws.mrb_cols,
        lrp_cols: &ws.lrp_cols,
        best_flips: &ws.best_flips,
        d_best: &ws.d_best,
    };
    match best_score {
        InternalCost::Int(s) => certifies_ml_osd_int(
            &mut state,
            &ws.mag_int,
            &mut ws.order_prefix_int,
            s,
            e,
            min_distance,
        ),
        InternalCost::Dyadic(s) => certifies_ml_osd_f32(
            &mut state,
            &ws.mag_f32,
            &mut ws.order_prefix_dyadic,
            s,
            e,
            min_distance,
        ),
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
    lrp_mag: &[u64],
    lut: &mut [T],
    zero: T,
    cast: impl Fn(u64) -> T,
) {
    let live_bytes = h.div_ceil(8);
    for byte_idx in 0..live_bytes {
        let table = &mut lut[byte_idx * 256..(byte_idx + 1) * 256];
        let bit_base = byte_idx * 8;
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

fn build_nibble_lut(h: usize, lrp_mag: &[u64], lut: &mut [u32]) {
    let live_nibbles = h.div_ceil(4);
    for nib_idx in 0..live_nibbles {
        let table = &mut lut[nib_idx * 16..(nib_idx + 1) * 16];
        let bit_base = nib_idx * 4;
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

fn build_byte_lut_f64(h: usize, lrp_mag: &[f32], lut: &mut [f64]) {
    let live_bytes = h.div_ceil(8);
    for byte_idx in 0..live_bytes {
        let table = &mut lut[byte_idx * 256..(byte_idx + 1) * 256];
        let bit_base = byte_idx * 8;
        table[0] = 0.0;
        for b in 0..8 {
            let m = if bit_base + b < h {
                f64::from(lrp_mag[bit_base + b])
            } else {
                0.0
            };
            let stride = 1usize << b;
            for prev in 0..stride {
                table[stride + prev] = table[prev] + m;
            }
        }
    }
}

fn build_nibble_lut_f64(h: usize, lrp_mag: &[f32], lut: &mut [f64]) {
    let live_nibbles = h.div_ceil(4);
    for nib_idx in 0..live_nibbles {
        let table = &mut lut[nib_idx * 16..(nib_idx + 1) * 16];
        let bit_base = nib_idx * 4;
        table[0] = 0.0;
        for b in 0..4 {
            let m = if bit_base + b < h {
                f64::from(lrp_mag[bit_base + b])
            } else {
                0.0
            };
            let stride = 1usize << b;
            for prev in 0..stride {
                table[stride + prev] = table[prev] + m;
            }
        }
    }
}

#[inline]
fn passes_scan_f64(
    d_cur: &[u64],
    lrp_mag_f32: &[f32],
    leaf_cost_f64: f64,
    reject_thresh: f64,
    pruned: bool,
) -> bool {
    let mut cand = leaf_cost_f64;
    for (word_idx, &word) in d_cur.iter().enumerate() {
        let mut w = word;
        let base = word_idx * 64;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            cand += f64::from(lrp_mag_f32[base + tz]);
            if pruned && cand > reject_thresh {
                return false;
            }
            w &= w - 1;
        }
    }
    cand <= reject_thresh
}

#[inline]
fn passes_byte_lut_f64(
    d_cur: &[u64],
    lut: &[f64],
    leaf_cost_f64: f64,
    reject_thresh: f64,
    pruned: bool,
) -> bool {
    let mut cand = leaf_cost_f64;
    for (w_idx, &word) in d_cur.iter().enumerate() {
        if word == 0 {
            continue;
        }
        let base = w_idx * (8 * 256);
        cand += lut[base + (word & 0xff) as usize]
            + lut[base + 256 + ((word >> 8) & 0xff) as usize]
            + lut[base + 512 + ((word >> 16) & 0xff) as usize]
            + lut[base + 768 + ((word >> 24) & 0xff) as usize]
            + lut[base + 1024 + ((word >> 32) & 0xff) as usize]
            + lut[base + 1280 + ((word >> 40) & 0xff) as usize]
            + lut[base + 1536 + ((word >> 48) & 0xff) as usize]
            + lut[base + 1792 + ((word >> 56) & 0xff) as usize];
        if pruned && cand > reject_thresh {
            return false;
        }
    }
    cand <= reject_thresh
}

#[inline]
fn passes_nibble_lut_f64(
    d_cur: &[u64],
    lut: &[f64],
    leaf_cost_f64: f64,
    reject_thresh: f64,
    pruned: bool,
) -> bool {
    let mut cand = leaf_cost_f64;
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
                cand += lut[base + n0]
                    + lut[base + 16 + n1]
                    + lut[base + 32 + n2]
                    + lut[base + 48 + n3];
                if pruned && cand > reject_thresh {
                    return false;
                }
            }
            w >>= 16;
            base += 64;
        }
    }
    cand <= reject_thresh
}

#[inline]
fn evaluate_leaf_improvement<L: Llr>(
    ws: &Workspace<L>,
    h: usize,
    leaf_int: u64,
    leaf_f64: f64,
    best_score: InternalCost,
    pruned: bool,
) -> Option<InternalCost> {
    if ws.kind.is_integer() {
        let best_u64 = match best_score {
            InternalCost::Int(v) => v,
            InternalCost::Dyadic(_) => unreachable!(),
        };
        let improved = if h > 256 {
            score_nibble_lut(&ws.d_cur, &ws.lut_u32, leaf_int, best_u64, pruned)
        } else if matches!(ws.kind, LlrKind::I8) {
            score_byte_lut(&ws.d_cur, &ws.lut_u16, leaf_int, best_u64, pruned)
        } else {
            score_byte_lut(&ws.d_cur, &ws.lut_u32, leaf_int, best_u64, pruned)
        };
        improved.map(InternalCost::Int)
    } else {
        let may_improve = if !ws.use_lut_f64 {
            passes_scan_f64(
                &ws.d_cur,
                &ws.lrp_mag_f32,
                leaf_f64,
                ws.best_reject_thresh,
                pruned,
            )
        } else if h > 256 {
            passes_nibble_lut_f64(
                &ws.d_cur,
                &ws.lut_f64,
                leaf_f64,
                ws.best_reject_thresh,
                pruned,
            )
        } else {
            passes_byte_lut_f64(
                &ws.d_cur,
                &ws.lut_f64,
                leaf_f64,
                ws.best_reject_thresh,
                pruned,
            )
        };
        if !may_improve {
            return None;
        }

        let mut cand = leaf_dyadic_from_cur_flips(ws);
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
fn lower_bound_ge_best<L: Llr>(
    cur_int: u64,
    cur_f64: f64,
    ws: &Workspace<L>,
    next_j: usize,
    rem: usize,
    best_score: InternalCost,
) -> bool {
    match best_score {
        InternalCost::Int(best) => {
            cur_int + (ws.prefix_lb_int[next_j + rem] - ws.prefix_lb_int[next_j]) >= best
        }
        InternalCost::Dyadic(best) => {
            let pb = ws.prefix_lb_f64[next_j + rem];
            let pa = ws.prefix_lb_f64[next_j];
            let diff = cur_f64 + (pb - pa);
            let err = 3.0 * ws.f64_slack * (cur_f64 + pb);
            if diff - err > ws.best_reject_thresh {
                return true;
            }
            let mut lb = leaf_dyadic_from_cur_flips(ws);
            let tail = ws.prefix_lb_dyadic[next_j + rem].sub_exact(&ws.prefix_lb_dyadic[next_j]);
            lb.add_assign(&tail);
            lb.cmp_exact(&best) != Ordering::Less
        }
    }
}

#[inline]
fn prefix_lb_ge_best<L: Llr>(ws: &Workspace<L>, w: usize, best_score: InternalCost) -> bool {
    match best_score {
        InternalCost::Int(best) => ws.prefix_lb_int[w] >= best,
        InternalCost::Dyadic(best) => {
            if ws.prefix_lb_f64[w] > ws.best_reject_thresh {
                true
            } else {
                ws.prefix_lb_dyadic[w].cmp_exact(&best) != Ordering::Less
            }
        }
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

    ws.order_prefix_ready = false;
    ws.bottom_d_has_known = false;
    ws.bottom_d_stamped = false;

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

    // Entering w >= 1: build ascending finite MRB costs, prefix lower bounds, and fresh LUT.
    if is_int {
        ws.prefix_lb_int[0] = 0;
        for j in 0..f {
            let val = ws.mag_int[ws.mrb_cols[k - 1 - j]];
            ws.a_int[j] = val;
            ws.prefix_lb_int[j + 1] = ws.prefix_lb_int[j] + val;
        }
        if h > 256 {
            build_nibble_lut(h, &ws.lrp_mag_int, &mut ws.lut_u32);
        } else if matches!(ws.kind, LlrKind::I8) {
            #[allow(clippy::cast_possible_truncation)]
            build_byte_lut(h, &ws.lrp_mag_int, &mut ws.lut_u16, 0u16, |v| v as u16);
        } else {
            #[allow(clippy::cast_possible_truncation)]
            build_byte_lut(h, &ws.lrp_mag_int, &mut ws.lut_u32, 0u32, |v| v as u32);
        }
    } else {
        ws.prefix_lb_f64[0] = 0.0;
        ws.prefix_lb_dyadic[0] = DyadicSum::ZERO;
        for j in 0..f {
            let val = ws.mag_f32[ws.mrb_cols[k - 1 - j]];
            ws.a_f32[j] = val;
            ws.prefix_lb_f64[j + 1] = ws.prefix_lb_f64[j] + f64::from(val);
            let mut next_lb = ws.prefix_lb_dyadic[j];
            next_lb.add_f32(val);
            ws.prefix_lb_dyadic[j + 1] = next_lb;
        }
        // Skip constructing the `f64` LUT when the leaf budget is small;
        // direct `f64` bit-scan pre-filtering avoids table setup overhead.
        ws.use_lut_f64 = (max_w >= 2 && f >= 12) || f >= 32;
        let filter_roundings = if !ws.use_lut_f64 {
            h + max_w
        } else if h > 256 {
            build_nibble_lut_f64(h, &ws.lrp_mag_f32, &mut ws.lut_f64);
            3 + 16 * parity_words + max_w
        } else {
            build_byte_lut_f64(h, &ws.lrp_mag_f32, &mut ws.lut_f64);
            7 + 8 * parity_words + max_w
        };
        ws.f64_slack = f64_sum_slack(filter_roundings.max(f + max_w + 4));
        if let InternalCost::Dyadic(ref best_d) = best_score {
            ws.best_reject_thresh = dyadic_reject_thresh(best_d, ws.f64_slack);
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
        let mut cur_mrb_int = 0u64;
        let mut cur_mrb_f64 = 0.0f64;
        let mut next_j = 0usize;

        loop {
            let depth = ws.dfs_stack.len();
            let rem = w - depth;

            if rem > f - next_j
                || (pruned
                    && lower_bound_ge_best(cur_mrb_int, cur_mrb_f64, ws, next_j, rem, best_score))
            {
                let Some(frame) = ws.dfs_stack.pop() else {
                    break;
                };
                let pop_mrb_idx = k - 1 - frame.chosen_j;
                xor_row_slice(
                    &mut ws.d_cur,
                    &ws.p_rows[pop_mrb_idx * parity_words..(pop_mrb_idx + 1) * parity_words],
                );
                cur_mrb_int = frame.saved_int;
                cur_mrb_f64 = frame.saved_f64;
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
                let (leaf_int, leaf_f64) = if is_int {
                    (cur_mrb_int + ws.a_int[j], 0.0)
                } else {
                    (0, cur_mrb_f64 + f64::from(ws.a_f32[j]))
                };
                ws.cur_flips.push(mrb_idx);

                if let Some(cand_score) =
                    evaluate_leaf_improvement(ws, h, leaf_int, leaf_f64, best_score, pruned)
                {
                    best_score = cand_score;
                    if let InternalCost::Dyadic(ref best_d) = best_score {
                        ws.best_reject_thresh = dyadic_reject_thresh(best_d, ws.f64_slack);
                    }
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
                    saved_int: cur_mrb_int,
                    saved_f64: cur_mrb_f64,
                });
                xor_row_slice(
                    &mut ws.d_cur,
                    &ws.p_rows[mrb_idx * parity_words..(mrb_idx + 1) * parity_words],
                );
                if is_int {
                    cur_mrb_int += ws.a_int[j];
                } else {
                    cur_mrb_f64 += f64::from(ws.a_f32[j]);
                }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certifies_ml_osd_all_branches_int_and_f32() {
        // Synthetic n = 8, k = 3, h = 5 workspace with controlled order_idx, best_flips, and d_best.
        let mut ws_i8 = Workspace::<i8>::new(8, 3, 2, true).unwrap();
        ws_i8.mrb_cols.copy_from_slice(&[0, 1, 2]);
        ws_i8.lrp_cols.copy_from_slice(&[3, 4, 5, 6, 7]);
        ws_i8.known.fill(false);
        // Descending reliability: coords 0,1,2,3,4,5,6,7 => ascending: 7,6,5,4,3,2,1,0.
        ws_i8.order_idx.copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
        ws_i8.mag_int.copy_from_slice(&[10, 9, 8, 7, 5, 4, 3, 2]);

        // min_distance = 4 => bottom 4 are {7(2), 6(3), 5(4), 4(5)}, prefix = [0,2,5,9,14].
        // 1) hits_needed == 0 (e=2, needed=2; discrep at {5(rank 2), 4(rank 3)}).
        ws_i8.best_flips.clear();
        ws_i8.d_best[0] = (1u64 << 1) | (1u64 << 2); // lrp[1]=4, lrp[2]=5
        ws_i8.order_prefix_ready = false;
        ws_i8.bottom_d_stamped = false;
        assert!(!certifies_ml_osd(&mut ws_i8, InternalCost::Int(6), 4));

        // 2) hits == e (e=2, needed=2; discrep at {7(rank 0), 4(rank 3)}; exact lb = 3+4=7).
        ws_i8.d_best[0] = (1u64 << 1) | (1u64 << 4); // lrp[1]=4, lrp[4]=7
        assert!(certifies_ml_osd(&mut ws_i8, InternalCost::Int(7), 4));
        assert!(!certifies_ml_osd(&mut ws_i8, InternalCost::Int(8), 4));

        // 3) hits < e (e=2, needed=2; discrep at mrb[0]=0 (outside) and lrp[4]=7 (rank 0)).
        // upper = 14 - 2 = 12; exact lb = 3+4 = 7.
        ws_i8.best_flips.push(0); // coord 0 (outside bottom 4)
        ws_i8.d_best[0] = 1u64 << 4; // coord 7 (rank 0)
        assert!(!certifies_ml_osd(&mut ws_i8, InternalCost::Int(13), 4)); // upper-bound reject
        assert!(certifies_ml_osd(&mut ws_i8, InternalCost::Int(7), 4)); // fallback accept
        assert!(!certifies_ml_osd(&mut ws_i8, InternalCost::Int(8), 4)); // fallback reject

        // 4) f32 mirror covering DyadicSum best_flips/d_best, upper-bound reject, fallback accept/reject.
        let mut ws_f32 = Workspace::<f32>::new(8, 3, 2, true).unwrap();
        ws_f32.mrb_cols.copy_from_slice(&[0, 1, 2]);
        ws_f32.lrp_cols.copy_from_slice(&[3, 4, 5, 6, 7]);
        ws_f32.known.fill(false);
        ws_f32.order_idx.copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
        ws_f32
            .mag_f32
            .copy_from_slice(&[10.0, 9.0, 8.0, 7.0, 5.0, 4.0, 3.0, 2.0]);
        let dy = |v: f32| {
            let mut s = DyadicSum::ZERO;
            s.add_f32(v);
            InternalCost::Dyadic(s)
        };
        ws_f32.order_prefix_ready = false;
        ws_f32.bottom_d_stamped = false;
        ws_f32.best_flips.clear();
        ws_f32.d_best[0] = (1u64 << 1) | (1u64 << 2);
        assert!(!certifies_ml_osd(&mut ws_f32, dy(6.0), 4));

        ws_f32.best_flips.push(0); // coord 0 (outside bottom 4)
        ws_f32.d_best[0] = 1u64 << 4; // coord 7 (rank 0)
        assert!(!certifies_ml_osd(&mut ws_f32, dy(13.0), 4)); // upper-bound reject
        assert!(certifies_ml_osd(&mut ws_f32, dy(7.0), 4)); // fallback accept
        assert!(!certifies_ml_osd(&mut ws_f32, dy(8.0), 4)); // fallback reject

        // 5) f32 hits == e with MRB flip inside bottom 4.
        ws_f32.order_idx.copy_from_slice(&[3, 4, 5, 6, 0, 1, 2, 7]);
        ws_f32
            .mag_f32
            .copy_from_slice(&[5.0, 4.0, 3.0, 10.0, 9.0, 8.0, 7.0, 2.0]);
        ws_f32.order_prefix_ready = false;
        ws_f32.bottom_d_stamped = false;
        ws_f32.best_flips.clear();
        ws_f32.best_flips.push(2); // coord 2 (mag 3.0, rank 1)
        ws_f32.d_best[0] = 1u64 << 4; // coord 7 (mag 2.0, rank 0)
        // exact lb = 4.0 + 5.0 = 9.0
        assert!(certifies_ml_osd(&mut ws_f32, dy(9.0), 4));
        assert!(!certifies_ml_osd(&mut ws_f32, dy(10.0), 4));

        // 6) Fallback hits `known` coordinate at index >= min_distance (for both i8 and f32).
        ws_i8.order_idx.copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
        ws_i8.known.fill(false);
        ws_i8.known[3] = true; // index 3 is rank 4 (just outside bottom 4)
        ws_i8.order_prefix_ready = false;
        ws_i8.bottom_d_stamped = false;
        ws_i8.best_flips.clear();
        ws_i8.d_best[0] = (1u64 << 2) | (1u64 << 3) | (1u64 << 4); // 5,6,7 (3 inside bottom 4)
        // e = 3, needed = 1, bottom 4 = {7,6,5,4}, hit_sum = 9, exact lb = 5 (no known hit)
        assert!(certifies_ml_osd(&mut ws_i8, InternalCost::Int(5), 4));

        // 7) Fallback directly hitting known coordinate using known coord at rank 4 with 4 discrep:
        // Wait: e=3, needed=1 -> need hits<e and hits_needed>0:
        // e=3, discrep at {0(outside), 6(rank 1), 7(rank 0)}? That leaves rank 2 (finite).
        // With bottom_d_has_known = false, fallback checks known[coord] at rank >= min_distance.
        assert!(ws_i8.bottom_d_stamped);
        let mut ws_known = Workspace::<i8>::new(8, 3, 2, true).unwrap();
        ws_known.mrb_cols.copy_from_slice(&[0, 1, 2]);
        ws_known.lrp_cols.copy_from_slice(&[3, 4, 5, 6, 7]);
        ws_known
            .order_idx
            .copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
        ws_known.mag_int.copy_from_slice(&[10, 9, 8, 7, 5, 4, 3, 2]);
        ws_known.known[0] = true;
        ws_known.best_flips.push(1); // coord 1 (outside bottom 4)
        ws_known.d_best[0] = 1u64 << 4; // coord 7 (rank 0)
        assert!(!certifies_ml_osd(&mut ws_known, InternalCost::Int(100), 4));
    }

    #[test]
    fn f32_nibble_lut_early_exit_and_near_tie_exact_path() {
        // h = 260 > 256 exercises passes_nibble_lut_f64 mid-word early exit and exact fallback.
        let mut ws = Workspace::<f32>::new(264, 4, 2, true).unwrap();
        ws.mrb_cols.copy_from_slice(&[0, 1, 2, 3]);
        for b in 0..260 {
            ws.lrp_cols[b] = 4 + b;
            ws.lrp_mag_f32[b] = 1.0;
        }
        ws.mag_f32.fill(1.0);
        ws.use_lut_f64 = true;
        ws.f64_slack = f64_sum_slack(100);
        build_nibble_lut_f64(260, &ws.lrp_mag_f32, &mut ws.lut_f64);

        let mut best_d = DyadicSum::ZERO;
        best_d.add_f32(1.0);
        ws.best_reject_thresh = dyadic_reject_thresh(&best_d, ws.f64_slack);
        assert_eq!(dyadic_reject_thresh(&DyadicSum::ZERO, ws.f64_slack), 0.0);

        // First word has 4 set bits => score 4.0 > 1.0 => early exit inside nibble LUT.
        ws.d_cur.fill(0);
        ws.d_cur[0] = 0b1111;
        assert!(
            evaluate_leaf_improvement(&ws, 260, 0, 0.0, InternalCost::Dyadic(best_d), true)
                .is_none()
        );

        // Exact near-tie: 1.0 vs 1.0 + 2^-54 falls through LUT to exact DyadicSum.
        let tiny = 2.0f32.powi(-54);
        ws.lrp_mag_f32[0] = tiny;
        build_nibble_lut_f64(260, &ws.lrp_mag_f32, &mut ws.lut_f64);
        ws.cur_flips.push(0); // mrb_cols[0] has mag 1.0
        ws.d_cur.fill(0);
        ws.d_cur[0] = 1;
        let improved =
            evaluate_leaf_improvement(&ws, 260, 0, 1.0, InternalCost::Dyadic(best_d), true);
        assert!(improved.is_none());

        // Lower bound fast-prune vs exact sub_exact fallback.
        ws.cur_flips.clear();
        ws.prefix_lb_f64[0] = 0.0;
        ws.prefix_lb_f64[1] = 0.5;
        ws.prefix_lb_f64[2] = 1.0;
        ws.prefix_lb_dyadic[0] = DyadicSum::ZERO;
        let mut s1 = DyadicSum::ZERO;
        s1.add_f32(0.5);
        let mut s2 = s1;
        s2.add_f32(0.5);
        ws.prefix_lb_dyadic[1] = s1;
        ws.prefix_lb_dyadic[2] = s2;
        assert!(!lower_bound_ge_best(
            0,
            0.0,
            &ws,
            0,
            1,
            InternalCost::Dyadic(best_d)
        ));
        assert!(lower_bound_ge_best(
            0,
            0.0,
            &ws,
            0,
            2,
            InternalCost::Dyadic(best_d)
        ));
        assert!(prefix_lb_ge_best(&ws, 2, InternalCost::Dyadic(best_d)));
        assert!(!prefix_lb_ge_best(&ws, 1, InternalCost::Dyadic(best_d)));
    }

    #[test]
    fn ple_oracle_endpoints_cover_empty_zero_and_full_codes() {
        let mut out = [0u8; 1];

        // n == 0
        let empty = BitMatrix::zeros(0, 0).unwrap();
        let rep0 =
            decode_bits_ple_oracle::<i8>(&empty, false, 0, &[], &mut out, Limits::unbounded())
                .unwrap();
        assert_eq!(rep0.termination, Termination::CertifiedMl);
        assert!(rep0.certified_ml);

        // k == 0 (empty generator) ok + EmptySupport
        let zero_g = BitMatrix::zeros(0, 4).unwrap();
        let rep_z = decode_bits_ple_oracle(
            &zero_g,
            false,
            0,
            &[-3i8, 2, -1, 4],
            &mut out,
            Limits::unbounded(),
        )
        .unwrap();
        assert_eq!(rep_z.score, Score::Integer(4));
        assert_eq!(out[0], 0);
        assert_eq!(
            decode_bits_ple_oracle(
                &zero_g,
                false,
                0,
                &[5i8, -<i8 as Llr>::INFINITY, 1, 2],
                &mut out,
                Limits::unbounded(),
            )
            .unwrap_err(),
            Error::EmptySupport { coordinate: 1 }
        );

        // k == n (empty parity-check)
        let full_h = BitMatrix::zeros(0, 4).unwrap();
        let rep_f = decode_bits_ple_oracle(
            &full_h,
            true,
            4,
            &[-3i8, 4, -5, 6],
            &mut out,
            Limits::unbounded(),
        )
        .unwrap();
        assert_eq!(rep_f.score, Score::Integer(0));
        assert_eq!(out[0], 0b0101);
        assert!(rep_f.certified_ml);
    }
}
