//! Most Reliable Basis (MRB) ordering and allocation-free GF(2) elimination
//! via [`gfm::dense::Ple`] over `GF(2^8)` with exact check-side matroid duality.
//!
//! `gfm::dense::Ple<Gf256Aes>` (`unit_char2` fast-path) is intentionally retained
//! over `gfm::bits::Ple::redecompose`, which is slower across OSD matrix shapes
//! until upstream `nanithefkuc/gfm#74` lands.

use crate::alloc_util::{checked_mul, try_vec_filled};
use crate::error::Error;
use crate::metric::LlrKind;
use crate::osd::workspace::Workspace;
use alloc::vec;
use alloc::vec::Vec;
use fgf::{Elem, FiniteField, binary};
use gfm::bits::{BitMatrix, Ple as BitPle, PleScratch as BitPleScratch};
use gfm::dense::{Matrix, Ple};
use softmetric::llr::Llr;

pub(crate) type Gf256Aes = FiniteField<2, 8, binary::Polynomial<{ binary::AES }>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    Generator,
    Check,
}

/// Elimination route selector exposed for internal differential verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum OsdRoute {
    /// Automatically choose the smaller-rank side (`Generator` if `k <= n - k`, else `Check`).
    Auto,
    /// Force generator-side MRB elimination.
    Generator,
    /// Force parity-check-side duality MRB elimination.
    Check,
}

/// Snapshot of the computed Most Reliable Basis partition and parity matrix `P`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct MrbSnapshot {
    /// Coordinate indices assigned to the `k` MRB positions, ordered most-reliable first.
    pub mrb_cols: Vec<usize>,
    /// Coordinate indices assigned to the `n - k` LRP positions, ordered most-reliable first.
    pub lrp_cols: Vec<usize>,
    /// Row-major `k x (n - k)` systematic parity bits (`0 | 1`) in `mrb_cols` x `lrp_cols` order.
    pub p_bits: Vec<u8>,
}

/// Sort `order_idx` (`0..n`) descending by `(known, mag)` then ascending original index.
pub(crate) fn sort_order_idx(
    kind: LlrKind,
    known: &[bool],
    mag_int: &[u64],
    mag_f32: &[f32],
    order_idx: &mut [usize],
) {
    for (slot, i) in order_idx.iter_mut().zip(0..known.len()) {
        *slot = i;
    }
    if kind.is_integer() {
        order_idx.sort_unstable_by(|&a, &b| {
            known[b]
                .cmp(&known[a])
                .then_with(|| mag_int[b].cmp(&mag_int[a]))
                .then_with(|| a.cmp(&b))
        });
    } else {
        order_idx.sort_unstable_by(|&a, &b| {
            known[b]
                .cmp(&known[a])
                .then_with(|| mag_f32[b].total_cmp(&mag_f32[a]))
                .then_with(|| a.cmp(&b))
        });
    }
}

/// Ingest binary LLRs and sort coordinate indices descending by `(known, mag)` then ascending index.
pub(crate) fn ingest_observation<L: Llr>(observation: &[L], ws: &mut Workspace<L>) {
    debug_assert_eq!(ws.hard.len(), observation.len());
    softmetric::ops::hard_into(observation, &mut ws.hard);
    if ws.kind.is_integer() {
        for (i, &raw) in observation.iter().enumerate() {
            let c = raw.canonicalize();
            let is_inf = c.is_infinite();
            ws.known[i] = is_inf;
            ws.mag_int[i] = if is_inf {
                0
            } else {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    c.magnitude().to_f32() as u64
                }
            };
        }
    } else {
        for (i, &raw) in observation.iter().enumerate() {
            let c = raw.canonicalize();
            let is_inf = c.is_infinite();
            ws.known[i] = is_inf;
            ws.mag_f32[i] = if is_inf { 0.0 } else { c.magnitude().to_f32() };
        }
    }
    sort_order_idx(
        ws.kind,
        &ws.known,
        &ws.mag_int,
        &ws.mag_f32,
        &mut ws.order_idx,
    );
}

struct MrbTarget<'a> {
    order_idx: &'a [usize],
    is_pivot: &'a mut [bool],
    non_prof: &'a mut Vec<usize>,
    mrb_cols: &'a mut [usize],
    lrp_cols: &'a mut [usize],
    p_rows: &'a mut [u64],
    parity_words: usize,
}

fn eliminate_mrb_into(
    side: Side,
    basis: &[u8],
    n: usize,
    k: usize,
    ple: &mut Ple<Gf256Aes>,
    rref: &mut Matrix<Gf256Aes>,
    target: &mut MrbTarget<'_>,
) {
    let h = n - k;
    let order_idx = target.order_idx;
    let parity_words = target.parity_words;

    match side {
        Side::Generator => {
            ple.redecompose(|view| {
                for r in 0..k {
                    let row_off = r * n;
                    for (c, &orig_col) in order_idx.iter().enumerate() {
                        if basis[row_off + orig_col] != 0 {
                            view.set(r, c, Elem::<Gf256Aes>::ONE);
                        }
                    }
                }
            });
            debug_assert_eq!(ple.rank(), k);
            ple.rref_into(rref);
            let prof = ple.col_rank_profile();
            debug_assert_eq!(prof.len(), k);

            target.is_pivot.fill(false);
            for &col in prof {
                target.is_pivot[col] = true;
            }
            target.non_prof.clear();
            for (c, &piv) in target.is_pivot.iter().enumerate() {
                if !piv {
                    target.non_prof.push(c);
                }
            }
            debug_assert_eq!(target.non_prof.len(), h);

            for (a, &p_col) in prof.iter().enumerate() {
                debug_assert!(rref.get(a, p_col).is_one());
                target.mrb_cols[a] = order_idx[p_col];
            }
            for (b, &np_col) in target.non_prof.iter().enumerate() {
                target.lrp_cols[b] = order_idx[np_col];
            }

            target.p_rows.fill(0);
            for a in 0..k {
                let row_slice = &mut target.p_rows[a * parity_words..(a + 1) * parity_words];
                for (b, &np_col) in target.non_prof.iter().enumerate() {
                    if rref.get(a, np_col).is_one() {
                        row_slice[b / 64] |= 1u64 << (b % 64);
                    }
                }
            }
        }
        Side::Check => {
            ple.redecompose(|view| {
                for r in 0..h {
                    let row_off = r * n;
                    for (c, &orig_col) in order_idx.iter().rev().enumerate() {
                        if basis[row_off + orig_col] != 0 {
                            view.set(r, c, Elem::<Gf256Aes>::ONE);
                        }
                    }
                }
            });
            debug_assert_eq!(ple.rank(), h);
            ple.rref_into(rref);
            let j_rev = ple.col_rank_profile();
            debug_assert_eq!(j_rev.len(), h);

            target.is_pivot.fill(false);
            for &col in j_rev {
                target.is_pivot[col] = true;
            }
            target.non_prof.clear();
            for (c, &piv) in target.is_pivot.iter().enumerate() {
                if !piv {
                    target.non_prof.push(c);
                }
            }
            debug_assert_eq!(target.non_prof.len(), k);

            for (r, &j_col) in j_rev.iter().enumerate() {
                debug_assert!(rref.get(r, j_col).is_one());
            }
            for (slot, &j_col) in target.lrp_cols.iter_mut().zip(j_rev.iter().rev()) {
                *slot = order_idx[n - 1 - j_col];
            }
            for (slot, &i_col) in target.mrb_cols.iter_mut().zip(target.non_prof.iter().rev()) {
                *slot = order_idx[n - 1 - i_col];
            }

            target.p_rows.fill(0);
            for (a, &col) in target.non_prof.iter().rev().enumerate() {
                let row_slice = &mut target.p_rows[a * parity_words..(a + 1) * parity_words];
                for b in 0..h {
                    if rref.get(h - 1 - b, col).is_one() {
                        row_slice[b / 64] |= 1u64 << (b % 64);
                    }
                }
            }
        }
    }
}

fn derive_dual_basis(
    basis: &[u8],
    src_rows: usize,
    dst_rows: usize,
    n: usize,
) -> Result<Vec<u8>, Error> {
    let mut src_mat = BitMatrix::zeros(src_rows, n)?;
    for r in 0..src_rows {
        let row_off = r * n;
        for c in 0..n {
            if basis[row_off + c] != 0 {
                src_mat.set(r, c, true);
            }
        }
    }
    let mut scratch = BitPleScratch::new();
    let ple = BitPle::decompose(src_mat, &mut scratch);
    debug_assert_eq!(ple.rank(), src_rows);
    let mut kernel = BitMatrix::zeros(n, dst_rows)?;
    ple.right_kernel_into(&mut kernel);

    let mut dual = try_vec_filled(checked_mul(dst_rows, n)?, 0u8)?;
    for r in 0..dst_rows {
        let row_off = r * n;
        for c in 0..n {
            if kernel.get(c, r) {
                dual[row_off + c] = 1;
            }
        }
    }
    Ok(dual)
}

pub(crate) fn build_mrb<L: Llr>(
    plan_side: Side,
    basis: &[u8],
    n: usize,
    k: usize,
    route: OsdRoute,
    ws: &mut Workspace<L>,
) -> Result<(), Error> {
    let effective_side = match route {
        OsdRoute::Auto => plan_side,
        OsdRoute::Generator => Side::Generator,
        OsdRoute::Check => Side::Check,
    };

    let mut target = MrbTarget {
        order_idx: &ws.order_idx,
        is_pivot: &mut ws.is_pivot,
        non_prof: &mut ws.non_prof,
        mrb_cols: &mut ws.mrb_cols,
        lrp_cols: &mut ws.lrp_cols,
        p_rows: &mut ws.p_rows,
        parity_words: ws.parity_words,
    };

    if effective_side == plan_side {
        let ple = ws.ple.as_mut().expect("active workspace owns Ple");
        let rref = ws.rref.as_mut().expect("active workspace owns rref");
        eliminate_mrb_into(effective_side, basis, n, k, ple, rref, &mut target);
    } else {
        let src_rows = match plan_side {
            Side::Generator => k,
            Side::Check => n - k,
        };
        let dst_rows = n - src_rows;
        let dual = derive_dual_basis(basis, src_rows, dst_rows, n)?;
        let mat_ple = Matrix::<Gf256Aes>::zeros(dst_rows, n)?;
        let mut rref = Matrix::<Gf256Aes>::zeros(dst_rows, n)?;
        let mut ple = Ple::decompose(mat_ple);
        eliminate_mrb_into(
            effective_side,
            &dual,
            n,
            k,
            &mut ple,
            &mut rref,
            &mut target,
        );
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn snapshot_from_workspace<L: Llr>(
    ws: &Workspace<L>,
    n: usize,
    k: usize,
) -> MrbSnapshot {
    let h = n - k;
    let mut p_bits = vec![0u8; k * h];
    for a in 0..k {
        let src_row = &ws.p_rows[a * ws.parity_words..(a + 1) * ws.parity_words];
        let dst_row = &mut p_bits[a * h..(a + 1) * h];
        for (b, slot) in dst_row.iter_mut().enumerate() {
            *slot = u8::from(((src_row[b / 64] >> (b % 64)) & 1) != 0);
        }
    }
    MrbSnapshot {
        mrb_cols: ws.mrb_cols.clone(),
        lrp_cols: ws.lrp_cols.clone(),
        p_bits,
    }
}
