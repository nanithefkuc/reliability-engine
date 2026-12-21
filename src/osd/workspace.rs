//! Reusable OSD workspace and decoding outcome report.

use crate::alloc_util::{checked_mul, try_vec_capacity, try_vec_filled};
use crate::error::Error;
use crate::metric::{DyadicSum, LlrKind};
use crate::osd::mrb::Gf256Aes;
use crate::search::{Score, Termination};
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use gfm::dense::{Matrix, Ple};
use softmetric::llr::Llr;

/// Outcome summary produced by a successful OSD decoding call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    /// Total OSD test patterns attempted (Order-0 plus evaluated MRB flip leaves).
    pub attempted_trials: usize,
    /// Number of support-feasible candidates evaluated.
    pub supported_candidates: usize,
    /// Exact discrepancy score of the winning codeword.
    pub score: Score,
    /// Hamming weight `w` of the winning MRB flip pattern (`0` for Order-0).
    pub winning_weight: usize,
    /// Reason the reliability search terminated.
    pub termination: Termination,
    /// `true` iff the winning codeword was proven globally ML optimal under the hard support constraints.
    pub certified_ml: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StackFrame {
    pub(crate) next_j: usize,
    pub(crate) chosen_j: usize,
    pub(crate) saved_int: u64,
    pub(crate) saved_f64: f64,
}

/// Reusable scratch and preallocated MRB elimination state for [`super::Decoder`].
pub struct Workspace<L: Llr> {
    pub(crate) kind: LlrKind,
    pub(crate) length: usize,
    pub(crate) dimension: usize,
    pub(crate) max_order: usize,
    pub(crate) parity_words: usize,

    // Per-coordinate observation buffers (length `n`)
    pub(crate) hard: Vec<u8>,
    pub(crate) known: Vec<bool>,
    pub(crate) mag_int: Vec<u64>,
    pub(crate) mag_f32: Vec<f32>,
    pub(crate) order_idx: Vec<usize>,

    // Reusable dense GF(2^8) PLE elimination state (for `0 < k < n`)
    pub(crate) ple: Option<Ple<Gf256Aes>>,
    pub(crate) rref: Option<Matrix<Gf256Aes>>,
    pub(crate) is_pivot: Vec<bool>,
    pub(crate) non_prof: Vec<usize>,
    pub(crate) mrb_cols: Vec<usize>,
    pub(crate) lrp_cols: Vec<usize>,
    pub(crate) p_rows: Vec<u64>,

    // Search state
    pub(crate) lrp_hard_packed: Vec<u64>,
    pub(crate) lrp_known: Vec<bool>,
    pub(crate) lrp_mag_int: Vec<u64>,
    pub(crate) lrp_mag_f32: Vec<f32>,
    pub(crate) d0: Vec<u64>,
    pub(crate) d_cur: Vec<u64>,
    pub(crate) d_best: Vec<u64>,
    pub(crate) a_int: Vec<u64>,
    pub(crate) a_f32: Vec<f32>,
    pub(crate) prefix_lb_int: Vec<u64>,
    pub(crate) prefix_lb_f64: Vec<f64>,
    pub(crate) prefix_lb_dyadic: Vec<DyadicSum>,
    pub(crate) lut_u16: Vec<u16>,
    pub(crate) lut_u32: Vec<u32>,
    pub(crate) lut_f64: Vec<f64>,
    pub(crate) use_lut_f64: bool,
    pub(crate) f64_slack: f64,
    pub(crate) best_reject_thresh: f64,
    pub(crate) cur_flips: Vec<usize>,
    pub(crate) best_flips: Vec<usize>,
    pub(crate) dfs_stack: Vec<StackFrame>,
    pub(crate) order_prefix_int: Vec<u64>,
    pub(crate) order_prefix_dyadic: Vec<DyadicSum>,
    pub(crate) order_prefix_ready: bool,
    pub(crate) bottom_d_has_known: bool,
    pub(crate) bottom_d_stamped: bool,
    pub(crate) bottom_d_stamp: u64,
    pub(crate) rev_rank: Vec<usize>,
    pub(crate) discrep_stamp: Vec<u64>,
    pub(crate) stamp: u64,
    pub(crate) cand_bits: Vec<u8>,

    _marker: PhantomData<L>,
}

impl<L: Llr> fmt::Debug for Workspace<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Workspace")
            .field("length", &self.length)
            .field("dimension", &self.dimension)
            .field("max_order", &self.max_order)
            .finish_non_exhaustive()
    }
}

impl<L: Llr> Workspace<L> {
    pub(crate) fn new(
        length: usize,
        dimension: usize,
        max_order: usize,
        active: bool,
    ) -> Result<Self, Error> {
        let kind = LlrKind::of::<L>();
        kind.check_length(length)?;

        let h = length - dimension;
        let rows = if active { dimension.min(h) } else { 0 };
        let parity_words = if active { h.div_ceil(64) } else { 0 };

        let (ple, rref) = if active {
            let mat_ple = Matrix::<Gf256Aes>::zeros(rows, length)?;
            let mat_rref = Matrix::<Gf256Aes>::zeros(rows, length)?;
            (Some(Ple::decompose(mat_ple)), Some(mat_rref))
        } else {
            (None, None)
        };

        let is_int = kind.is_integer();
        let hard = try_vec_filled(length, 0u8)?;
        let known = try_vec_filled(length, false)?;
        let mag_int = if is_int {
            try_vec_filled(length, 0u64)?
        } else {
            Vec::new()
        };
        let mag_f32 = if !is_int {
            try_vec_filled(length, 0.0f32)?
        } else {
            Vec::new()
        };
        let order_idx = try_vec_filled(length, 0usize)?;

        let is_pivot = if active {
            try_vec_filled(length, false)?
        } else {
            Vec::new()
        };
        let non_prof = if active {
            try_vec_capacity(length - rows)?
        } else {
            Vec::new()
        };
        let mrb_cols = if active {
            try_vec_filled(dimension, 0usize)?
        } else {
            Vec::new()
        };
        let lrp_cols = if active {
            try_vec_filled(h, 0usize)?
        } else {
            Vec::new()
        };
        let p_rows = if active {
            try_vec_filled(checked_mul(dimension, parity_words)?, 0u64)?
        } else {
            Vec::new()
        };

        let lrp_hard_packed = if active {
            try_vec_filled(parity_words, 0u64)?
        } else {
            Vec::new()
        };
        let lrp_known = if active {
            try_vec_filled(h, false)?
        } else {
            Vec::new()
        };
        let lrp_mag_int = if active && is_int {
            try_vec_filled(h, 0u64)?
        } else {
            Vec::new()
        };
        let lrp_mag_f32 = if active && !is_int {
            try_vec_filled(h, 0.0f32)?
        } else {
            Vec::new()
        };
        let d0 = if active {
            try_vec_filled(parity_words, 0u64)?
        } else {
            Vec::new()
        };
        let d_cur = if active {
            try_vec_filled(parity_words, 0u64)?
        } else {
            Vec::new()
        };
        let d_best = if active {
            try_vec_filled(parity_words, 0u64)?
        } else {
            Vec::new()
        };

        let need_search = active && max_order > 0;
        let a_int = if need_search && is_int {
            try_vec_filled(dimension, 0u64)?
        } else {
            Vec::new()
        };
        let a_f32 = if need_search && !is_int {
            try_vec_filled(dimension, 0.0f32)?
        } else {
            Vec::new()
        };
        let prefix_lb_int = if need_search && is_int {
            try_vec_filled(dimension + 1, 0u64)?
        } else {
            Vec::new()
        };
        let prefix_lb_f64 = if need_search && !is_int {
            try_vec_filled(dimension + 1, 0.0f64)?
        } else {
            Vec::new()
        };
        let prefix_lb_dyadic = if need_search && !is_int {
            try_vec_filled(dimension + 1, DyadicSum::ZERO)?
        } else {
            Vec::new()
        };
        let lut_u16 = if need_search && matches!(kind, LlrKind::I8) && h <= 256 {
            try_vec_filled(checked_mul(parity_words, 8 * 256)?, 0u16)?
        } else {
            Vec::new()
        };
        let lut_u32 = if need_search && is_int {
            if h > 256 {
                try_vec_filled(checked_mul(parity_words, 16 * 16)?, 0u32)?
            } else if matches!(kind, LlrKind::I16) {
                try_vec_filled(checked_mul(parity_words, 8 * 256)?, 0u32)?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let lut_f64 = if need_search && !is_int {
            let per_word = if h > 256 { 16 * 16 } else { 8 * 256 };
            try_vec_filled(checked_mul(parity_words, per_word)?, 0.0f64)?
        } else {
            Vec::new()
        };
        let cur_flips = if need_search {
            try_vec_capacity(max_order)?
        } else {
            Vec::new()
        };
        let best_flips = if need_search {
            try_vec_capacity(max_order)?
        } else {
            Vec::new()
        };
        let dfs_stack = if need_search {
            try_vec_capacity(max_order)?
        } else {
            Vec::new()
        };
        let order_prefix_int = if active && is_int {
            try_vec_filled(length + 1, 0u64)?
        } else {
            Vec::new()
        };
        let order_prefix_dyadic = if active && !is_int {
            try_vec_filled(length + 1, DyadicSum::ZERO)?
        } else {
            Vec::new()
        };
        let rev_rank = if active {
            try_vec_filled(length, 0usize)?
        } else {
            Vec::new()
        };
        let discrep_stamp = if active {
            try_vec_filled(length, 0u64)?
        } else {
            Vec::new()
        };
        let cand_bits = try_vec_filled(length, 0u8)?;

        Ok(Self {
            kind,
            length,
            dimension,
            max_order,
            parity_words,
            hard,
            known,
            mag_int,
            mag_f32,
            order_idx,
            ple,
            rref,
            is_pivot,
            non_prof,
            mrb_cols,
            lrp_cols,
            p_rows,
            lrp_hard_packed,
            lrp_known,
            lrp_mag_int,
            lrp_mag_f32,
            d0,
            d_cur,
            d_best,
            a_int,
            a_f32,
            prefix_lb_int,
            prefix_lb_f64,
            prefix_lb_dyadic,
            lut_u16,
            lut_u32,
            lut_f64,
            use_lut_f64: false,
            f64_slack: 0.0,
            best_reject_thresh: 0.0,
            cur_flips,
            best_flips,
            dfs_stack,
            order_prefix_int,
            order_prefix_dyadic,
            order_prefix_ready: false,
            bottom_d_has_known: false,
            bottom_d_stamped: false,
            bottom_d_stamp: 0,
            rev_rank,
            discrep_stamp,
            stamp: 0,
            cand_bits,
            _marker: PhantomData,
        })
    }

    #[track_caller]
    pub(crate) fn assert_compatible(&self, length: usize, dimension: usize, order: usize) {
        assert_eq!(
            (self.length, self.dimension),
            (length, dimension),
            "osd::Workspace: incompatible geometry ({}, {}), expected ({length}, {dimension})",
            self.length,
            self.dimension
        );
        assert!(
            order <= self.max_order,
            "osd::Workspace: decoder order {order} exceeds workspace order capacity {}",
            self.max_order
        );
    }
}
