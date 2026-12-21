//! OSD decoder plan construction, geometry validation, and single-frame decoding.

use crate::alloc_util::{checked_mul, try_vec_filled};
use crate::error::Error;
use crate::metric::DyadicSum;
use crate::osd::config::Config;
use crate::osd::mrb::{
    MrbSnapshot, OsdRoute, Side, build_mrb, ingest_observation, snapshot_from_workspace,
};
use crate::osd::search::{search_active, zero_score};
use crate::osd::workspace::{Report, Workspace};
use crate::search::{Score, Termination, check_trial_budget, validate_min_distance};
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::mem::size_of;
use fgf::Elem;
use gfm::bits::{BitMatrix, Ple, PleScratch};
use linear_code::code::{Code, Dimension, Gf1};
use linear_code::matrix::BinaryCode;
use softmetric::llr::Llr;

#[derive(Debug, Clone)]
enum Plan {
    Empty,
    Zero {
        n: usize,
    },
    Full {
        n: usize,
    },
    Active {
        n: usize,
        k: usize,
        side: Side,
        basis: Box<[u8]>,
    },
}

/// Prepared binary Ordered Statistics Decoding (OSD) plan.
#[derive(Debug, Clone)]
pub struct Decoder {
    plan: Plan,
    config: Config,
}

#[track_caller]
fn assert_order(order: usize, k: usize, context: &str) {
    assert!(
        order <= k,
        "{context}: OSD order {order} exceeds code dimension {k}"
    );
}

fn validate_active_geometry(rows: usize, n: usize, k: usize) -> Result<(), Error> {
    let _ = checked_mul(rows, n)?;

    // Mirror `gfm::dense::Matrix::<Gf256Aes>::geometry(rows, n)` checks so workspace
    // allocation cannot overflow dense geometry.
    let map_bytes = checked_mul(rows, size_of::<usize>())?;
    if map_bytes > isize::MAX as usize {
        return Err(Error::GeometryOverflow { rows, cols: n });
    }
    let pitch = n
        .checked_add(31)
        .map(|v| (v / 32) * 32)
        .ok_or(Error::GeometryOverflow { rows, cols: n })?;
    if pitch > isize::MAX as usize {
        return Err(Error::GeometryOverflow { rows, cols: n });
    }
    let region_bytes = rows
        .checked_mul(pitch)
        .and_then(|v| v.checked_add(31))
        .ok_or(Error::GeometryOverflow { rows, cols: n })?;
    if isize::try_from(region_bytes).is_err() {
        return Err(Error::GeometryOverflow { rows, cols: n });
    }

    let parity_words = (n - k).div_ceil(64);
    let p_words = checked_mul(k, parity_words)?;
    let _ = checked_mul(p_words, size_of::<u64>())?;
    Ok(())
}

fn extract_rows(matrix: &BitMatrix, rows: usize, cols: usize) -> Result<Box<[u8]>, Error> {
    let mut flat = try_vec_filled(checked_mul(rows, cols)?, 0u8)?;
    for r in 0..rows {
        let off = r * cols;
        for c in 0..cols {
            if matrix.get(r, c) {
                flat[off + c] = 1;
            }
        }
    }
    Ok(flat.into_boxed_slice())
}

fn extract_transposed_kernel(
    kernel: &BitMatrix,
    rows: usize,
    cols: usize,
) -> Result<Box<[u8]>, Error> {
    let mut flat = try_vec_filled(checked_mul(rows, cols)?, 0u8)?;
    for r in 0..rows {
        let off = r * cols;
        for c in 0..cols {
            if kernel.get(c, r) {
                flat[off + c] = 1;
            }
        }
    }
    Ok(flat.into_boxed_slice())
}

impl Decoder {
    /// Construct an OSD decoder from a generator [`BitMatrix`], handling dependent,
    /// zero, full-space, and zero-length geometries.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if workspace/basis geometry overflows representable limits or fails allocation.
    ///
    /// # Panics
    ///
    /// Panics if `config.order` exceeds the code's exact dimension `k`, or if
    /// `config.limits.min_distance` is invalid for the code length.
    #[track_caller]
    pub fn from_generator(generator: BitMatrix, config: Config) -> Result<Self, Error> {
        let n = generator.cols();
        if n == 0 {
            assert_order(config.order, 0, "osd::Decoder::from_generator");
            validate_min_distance("osd::Decoder", config.limits.min_distance, 0);
            return Ok(Self {
                plan: Plan::Empty,
                config,
            });
        }
        if generator.rows() == 0 {
            assert_order(config.order, 0, "osd::Decoder::from_generator");
            validate_min_distance("osd::Decoder", config.limits.min_distance, n);
            return Ok(Self {
                plan: Plan::Zero { n },
                config,
            });
        }

        let mut scratch = PleScratch::new();
        let ple = Ple::decompose(generator, &mut scratch);
        let k = ple.rank();
        assert_order(config.order, k, "osd::Decoder::from_generator");
        validate_min_distance("osd::Decoder", config.limits.min_distance, n);

        if k == 0 {
            return Ok(Self {
                plan: Plan::Zero { n },
                config,
            });
        }
        if k == n {
            return Ok(Self {
                plan: Plan::Full { n },
                config,
            });
        }

        let h = n - k;
        if k <= h {
            validate_active_geometry(k, n, k)?;
            let mut echelon = BitMatrix::zeros(ple.rows(), n)?;
            ple.rref_into(&mut echelon);
            let basis = extract_rows(&echelon, k, n)?;
            Ok(Self {
                plan: Plan::Active {
                    n,
                    k,
                    side: Side::Generator,
                    basis,
                },
                config,
            })
        } else {
            validate_active_geometry(h, n, k)?;
            let mut kernel = BitMatrix::zeros(n, h)?;
            ple.right_kernel_into(&mut kernel);
            let basis = extract_transposed_kernel(&kernel, h, n)?;
            Ok(Self {
                plan: Plan::Active {
                    n,
                    k,
                    side: Side::Check,
                    basis,
                },
                config,
            })
        }
    }

    /// Construct an OSD decoder from a parity-check [`BitMatrix`], handling redundant,
    /// zero, full-space, and zero-length geometries.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if workspace/basis geometry overflows representable limits or fails allocation.
    ///
    /// # Panics
    ///
    /// Panics if `config.order` exceeds the code's exact dimension `k`, or if
    /// `config.limits.min_distance` is invalid for the code length.
    #[track_caller]
    pub fn from_parity_check(checks: BitMatrix, config: Config) -> Result<Self, Error> {
        let n = checks.cols();
        if n == 0 {
            assert_order(config.order, 0, "osd::Decoder::from_parity_check");
            validate_min_distance("osd::Decoder", config.limits.min_distance, 0);
            return Ok(Self {
                plan: Plan::Empty,
                config,
            });
        }
        if checks.rows() == 0 {
            assert_order(config.order, n, "osd::Decoder::from_parity_check");
            validate_min_distance("osd::Decoder", config.limits.min_distance, n);
            return Ok(Self {
                plan: Plan::Full { n },
                config,
            });
        }

        let mut scratch = PleScratch::new();
        let ple = Ple::decompose(checks, &mut scratch);
        let rank = ple.rank();
        let k = n - rank;
        assert_order(config.order, k, "osd::Decoder::from_parity_check");
        validate_min_distance("osd::Decoder", config.limits.min_distance, n);

        if k == 0 {
            return Ok(Self {
                plan: Plan::Zero { n },
                config,
            });
        }
        if k == n {
            return Ok(Self {
                plan: Plan::Full { n },
                config,
            });
        }

        let h = rank;
        if k <= h {
            validate_active_geometry(k, n, k)?;
            let mut kernel = BitMatrix::zeros(n, k)?;
            ple.right_kernel_into(&mut kernel);
            let basis = extract_transposed_kernel(&kernel, k, n)?;
            Ok(Self {
                plan: Plan::Active {
                    n,
                    k,
                    side: Side::Generator,
                    basis,
                },
                config,
            })
        } else {
            validate_active_geometry(h, n, k)?;
            let mut echelon = BitMatrix::zeros(ple.rows(), n)?;
            ple.rref_into(&mut echelon);
            let basis = extract_rows(&echelon, h, n)?;
            Ok(Self {
                plan: Plan::Active {
                    n,
                    k,
                    side: Side::Check,
                    basis,
                },
                config,
            })
        }
    }

    /// Construct an OSD decoder from a [`BinaryCode`], selecting the smaller-rank side.
    ///
    /// # Errors
    ///
    /// Propagates code presentation capacity errors and checked workspace geometry errors.
    ///
    /// # Panics
    ///
    /// Panics if `config.order` exceeds `code.dimension()`, or if
    /// `config.limits.min_distance` is invalid for `code.length()`.
    #[track_caller]
    pub fn from_code(code: &BinaryCode, config: Config) -> Result<Self, Error> {
        let n = code.length();
        let k = code.dimension();
        assert_order(config.order, k, "osd::Decoder::from_code");
        validate_min_distance("osd::Decoder", config.limits.min_distance, n);

        if n == 0 {
            return Ok(Self {
                plan: Plan::Empty,
                config,
            });
        }
        if k == 0 {
            return Ok(Self {
                plan: Plan::Zero { n },
                config,
            });
        }
        if k == n {
            return Ok(Self {
                plan: Plan::Full { n },
                config,
            });
        }

        let h = n - k;
        if k <= h {
            let g = code.generator()?;
            validate_active_geometry(k, n, k)?;
            let basis = if g.rows() == k {
                extract_rows(&g, k, n)?
            } else {
                let mut scratch = PleScratch::new();
                let ple = Ple::decompose(g, &mut scratch);
                debug_assert_eq!(ple.rank(), k);
                let mut echelon = BitMatrix::zeros(ple.rows(), n)?;
                ple.rref_into(&mut echelon);
                extract_rows(&echelon, k, n)?
            };
            Ok(Self {
                plan: Plan::Active {
                    n,
                    k,
                    side: Side::Generator,
                    basis,
                },
                config,
            })
        } else {
            let h_mat = code.parity_check()?;
            validate_active_geometry(h, n, k)?;
            let basis = if h_mat.rows() == h {
                extract_rows(&h_mat, h, n)?
            } else {
                let mut scratch = PleScratch::new();
                let ple = Ple::decompose(h_mat, &mut scratch);
                debug_assert_eq!(ple.rank(), h);
                let mut echelon = BitMatrix::zeros(ple.rows(), n)?;
                ple.rref_into(&mut echelon);
                extract_rows(&echelon, h, n)?
            };
            Ok(Self {
                plan: Plan::Active {
                    n,
                    k,
                    side: Side::Check,
                    basis,
                },
                config,
            })
        }
    }

    /// Codeword length `n`.
    #[inline]
    #[must_use]
    pub const fn length(&self) -> usize {
        match &self.plan {
            Plan::Empty => 0,
            Plan::Zero { n } | Plan::Full { n } | Plan::Active { n, .. } => *n,
        }
    }

    /// Code dimension `k`.
    #[inline]
    #[must_use]
    pub const fn dimension(&self) -> usize {
        match &self.plan {
            Plan::Empty | Plan::Zero { .. } => 0,
            Plan::Full { n } => *n,
            Plan::Active { k, .. } => *k,
        }
    }

    /// Configuration bound to this decoder.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> Config {
        self.config
    }

    /// Allocate a reusable workspace matching this decoder's geometry and LLR type `L`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] if the
    /// workspace geometry exceeds representable bounds or memory reservation fails.
    pub fn workspace<L: Llr>(&self) -> Result<Workspace<L>, Error> {
        let active = matches!(self.plan, Plan::Active { .. });
        Workspace::new(self.length(), self.dimension(), self.config.order, active)
    }

    #[track_caller]
    pub(crate) fn assert_workspace<L: Llr>(&self, workspace: &Workspace<L>) {
        workspace.assert_compatible(self.length(), self.dimension(), self.config.order);
    }

    fn decode_core<L: Llr>(
        &self,
        observation: &[L],
        workspace: &mut Workspace<L>,
        route: OsdRoute,
        pruned: bool,
    ) -> Result<Report, Error> {
        match &self.plan {
            Plan::Empty => {
                check_trial_budget(0, self.config.limits.max_trials)?;
                Ok(Report {
                    attempted_trials: 1,
                    supported_candidates: 1,
                    score: zero_score(workspace.kind),
                    winning_weight: 0,
                    termination: Termination::CertifiedMl,
                    certified_ml: true,
                })
            }
            Plan::Zero { .. } => {
                ingest_observation(observation, workspace);
                for (i, (&is_known, &hard)) in
                    workspace.known.iter().zip(&workspace.hard).enumerate()
                {
                    if is_known && hard != 0 {
                        return Err(Error::EmptySupport { coordinate: i });
                    }
                }
                check_trial_budget(0, self.config.limits.max_trials)?;
                let score = if workspace.kind.is_integer() {
                    let mut sum = 0u64;
                    for (&is_known, (&hard, &mag)) in workspace
                        .known
                        .iter()
                        .zip(workspace.hard.iter().zip(&workspace.mag_int))
                    {
                        if !is_known && hard != 0 {
                            sum += mag;
                        }
                    }
                    Score::Integer(sum)
                } else {
                    let mut sum = DyadicSum::ZERO;
                    for (&is_known, (&hard, &mag)) in workspace
                        .known
                        .iter()
                        .zip(workspace.hard.iter().zip(&workspace.mag_f32))
                    {
                        if !is_known && hard != 0 {
                            sum.add_f32(mag);
                        }
                    }
                    Score::Real(sum.to_f64())
                };
                workspace.cand_bits.fill(0);
                Ok(Report {
                    attempted_trials: 1,
                    supported_candidates: 1,
                    score,
                    winning_weight: 0,
                    termination: Termination::CertifiedMl,
                    certified_ml: true,
                })
            }
            Plan::Full { .. } => {
                ingest_observation(observation, workspace);
                check_trial_budget(0, self.config.limits.max_trials)?;
                workspace.cand_bits.copy_from_slice(&workspace.hard);
                Ok(Report {
                    attempted_trials: 1,
                    supported_candidates: 1,
                    score: zero_score(workspace.kind),
                    winning_weight: 0,
                    termination: Termination::CertifiedMl,
                    certified_ml: true,
                })
            }
            Plan::Active { n, k, side, basis } => {
                ingest_observation(observation, workspace);
                build_mrb(*side, basis, *n, *k, route, workspace)?;
                search_active(*n, *k, self.config, pruned, workspace)
            }
        }
    }

    /// Decode one binary LLR frame into typed `Elem<Gf1>` symbols.
    ///
    /// On [`Err`], `out` is left completely untouched.
    ///
    /// # Errors
    ///
    /// - [`Error::EmptySupport`] when hard known-bit constraints (`±INFINITY`) admit no codeword.
    /// - [`Error::BudgetExhausted`] when `config.limits.max_trials` is reached before search completion.
    ///
    /// # Panics
    ///
    /// Panics if `observation.len()` or `out.len()` differs from [`Self::length`], or
    /// if `workspace` has incompatible geometry or order capacity.
    #[track_caller]
    pub fn decode_into<L: Llr>(
        &self,
        observation: &[L],
        out: &mut [Elem<Gf1>],
        workspace: &mut Workspace<L>,
    ) -> Result<Report, Error> {
        let n = self.length();
        assert_eq!(
            observation.len(),
            n,
            "osd::Decoder::decode_into: observation length {} does not match code length {n}",
            observation.len()
        );
        assert_eq!(
            out.len(),
            n,
            "osd::Decoder::decode_into: output length {} does not match code length {n}",
            out.len()
        );
        self.assert_workspace(workspace);

        let report = self.decode_core(observation, workspace, OsdRoute::Auto, true)?;
        for (slot, &bit) in out.iter_mut().zip(&workspace.cand_bits) {
            *slot = if bit != 0 {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            };
        }
        Ok(report)
    }

    /// Decode one binary LLR frame into LSB-first bit-packed output bytes.
    ///
    /// Writes `fgf::ops::bits::bytes_for(self.length())` live bytes, clears padding
    /// bits past `length` in the final live byte, and leaves surplus trailing bytes
    /// untouched. On [`Err`], `out` is left completely untouched.
    ///
    /// # Errors
    ///
    /// - [`Error::EmptySupport`] when hard known-bit constraints (`±INFINITY`) admit no codeword.
    /// - [`Error::BudgetExhausted`] when `config.limits.max_trials` is reached before search completion.
    ///
    /// # Panics
    ///
    /// Panics if `observation.len()` differs from [`Self::length`], if `out.len()` is
    /// smaller than `fgf::ops::bits::bytes_for(self.length())`, or if `workspace`
    /// has incompatible geometry or order capacity.
    #[track_caller]
    pub fn decode_bits_into<L: Llr>(
        &self,
        observation: &[L],
        out: &mut [u8],
        workspace: &mut Workspace<L>,
    ) -> Result<Report, Error> {
        self.decode_bits_with_options(observation, out, workspace, OsdRoute::Auto, true)
    }

    /// Internal configurable packed-bit decode supporting explicit route selection and pruning control.
    #[allow(dead_code)]
    #[track_caller]
    pub(crate) fn decode_bits_with_options<L: Llr>(
        &self,
        observation: &[L],
        out: &mut [u8],
        workspace: &mut Workspace<L>,
        route: OsdRoute,
        pruned: bool,
    ) -> Result<Report, Error> {
        let n = self.length();
        assert_eq!(
            observation.len(),
            n,
            "osd::Decoder::decode_bits_into: observation length {} does not match code length {n}",
            observation.len()
        );
        let live = fgf::ops::bits::bytes_for(n);
        assert!(
            out.len() >= live,
            "osd::Decoder::decode_bits_into: output length {} is smaller than required {live} bytes for {n} bits",
            out.len()
        );
        self.assert_workspace(workspace);

        let report = self.decode_core(observation, workspace, route, pruned)?;
        out[..live].fill(0);
        for (i, &bit) in workspace.cand_bits.iter().enumerate() {
            if bit != 0 {
                out[i / 8] |= 1 << (i % 8);
            }
        }
        Ok(report)
    }

    /// Internal MRB inspection hook returning `(mrb_cols, lrp_cols, P)` for `observation`.
    #[allow(dead_code)]
    #[track_caller]
    pub(crate) fn inspect_mrb<L: Llr>(
        &self,
        observation: &[L],
        workspace: &mut Workspace<L>,
        route: OsdRoute,
    ) -> MrbSnapshot {
        let n = self.length();
        assert_eq!(
            observation.len(),
            n,
            "osd::Decoder::inspect_mrb: observation length {} does not match code length {n}",
            observation.len()
        );
        self.assert_workspace(workspace);

        match &self.plan {
            Plan::Empty => MrbSnapshot {
                mrb_cols: Vec::new(),
                lrp_cols: Vec::new(),
                p_bits: Vec::new(),
            },
            Plan::Zero { .. } => {
                ingest_observation(observation, workspace);
                MrbSnapshot {
                    mrb_cols: Vec::new(),
                    lrp_cols: workspace.order_idx.clone(),
                    p_bits: Vec::new(),
                }
            }
            Plan::Full { .. } => {
                ingest_observation(observation, workspace);
                MrbSnapshot {
                    mrb_cols: workspace.order_idx.clone(),
                    lrp_cols: Vec::new(),
                    p_bits: Vec::new(),
                }
            }
            Plan::Active { n, k, side, basis } => {
                ingest_observation(observation, workspace);
                build_mrb(*side, basis, *n, *k, route, workspace)
                    .expect("inspect_mrb MRB basis fits Gf256Aes geometry");
                snapshot_from_workspace(workspace, *n, *k)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::osd::decode_bits_ple_oracle;
    use crate::search::Limits;
    use alloc::vec;
    use core::num::NonZeroUsize;
    use linear_code::code::Membership;
    use linear_code::matrix::packed_to_word;

    fn hamming7_4_generator() -> BitMatrix {
        let mut g = BitMatrix::zeros(4, 7).unwrap();
        let p = [[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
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
        let mut h = BitMatrix::zeros(3, 7).unwrap();
        let p = [[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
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

    #[test]
    fn endpoints_and_dependent_presentations() {
        let empty =
            Decoder::from_generator(BitMatrix::zeros(0, 0).unwrap(), Config::new(0)).unwrap();
        assert_eq!(empty.length(), 0);
        assert_eq!(empty.dimension(), 0);
        let mut ws_empty = empty.workspace::<f32>().unwrap();
        let rep = empty.decode_into(&[], &mut [], &mut ws_empty).unwrap();
        assert_eq!(rep.attempted_trials, 1);
        assert!(rep.certified_ml);

        let zero_from_empty_g =
            Decoder::from_generator(BitMatrix::zeros(0, 4).unwrap(), Config::new(0)).unwrap();
        assert_eq!(zero_from_empty_g.length(), 4);
        assert_eq!(zero_from_empty_g.dimension(), 0);
        let mut ws_z = zero_from_empty_g.workspace::<i8>().unwrap();
        let mut out_z = [Elem::<Gf1>::ONE; 4];
        let rep_z = zero_from_empty_g
            .decode_into(&[-5i8, 3, -2, 10], &mut out_z, &mut ws_z)
            .unwrap();
        assert_eq!(out_z, [Elem::<Gf1>::ZERO; 4]);
        assert_eq!(rep_z.score, Score::Integer(7));
        assert!(rep_z.certified_ml);

        let sentinel_out = [Elem::<Gf1>::ONE; 4];
        let mut out_err = sentinel_out;
        let err = zero_from_empty_g
            .decode_into(
                &[5i8, -<i8 as Llr>::INFINITY, 2, 1],
                &mut out_err,
                &mut ws_z,
            )
            .unwrap_err();
        assert_eq!(err, Error::EmptySupport { coordinate: 1 });
        assert_eq!(out_err, sentinel_out);

        let full_from_empty_h =
            Decoder::from_parity_check(BitMatrix::zeros(0, 4).unwrap(), Config::new(4)).unwrap();
        assert_eq!(full_from_empty_h.length(), 4);
        assert_eq!(full_from_empty_h.dimension(), 4);
        let mut ws_f = full_from_empty_h.workspace::<i16>().unwrap();
        let mut out_f = [Elem::<Gf1>::ZERO; 4];
        let rep_f = full_from_empty_h
            .decode_into(
                &[-3i16, 4, -<i16 as Llr>::INFINITY, 0],
                &mut out_f,
                &mut ws_f,
            )
            .unwrap();
        assert_eq!(
            out_f,
            [
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ZERO
            ]
        );
        assert_eq!(rep_f.score, Score::Integer(0));
        assert!(rep_f.certified_ml);

        // Dependent generator (row 2 = row 0 + row 1) and redundant parity-check (row 2 = row 0 + row 1)
        let mut dep_g = BitMatrix::zeros(3, 5).unwrap();
        dep_g.set(0, 0, true);
        dep_g.set(0, 2, true);
        dep_g.set(1, 1, true);
        dep_g.set(1, 3, true);
        dep_g.set(2, 0, true);
        dep_g.set(2, 1, true);
        dep_g.set(2, 2, true);
        dep_g.set(2, 3, true);
        let dec_dep = Decoder::from_generator(dep_g, Config::new(2)).unwrap();
        assert_eq!(dec_dep.length(), 5);
        assert_eq!(dec_dep.dimension(), 2);

        let mut red_h = BitMatrix::zeros(3, 5).unwrap();
        red_h.set(0, 0, true);
        red_h.set(0, 2, true);
        red_h.set(1, 1, true);
        red_h.set(1, 3, true);
        red_h.set(2, 0, true);
        red_h.set(2, 1, true);
        red_h.set(2, 2, true);
        red_h.set(2, 3, true);
        let dec_red = Decoder::from_parity_check(red_h, Config::new(3)).unwrap();
        assert_eq!(dec_red.length(), 5);
        assert_eq!(dec_red.dimension(), 3);
    }

    #[test]
    fn generator_and_check_routes_agree_on_mrb_and_oracle() {
        let g = hamming7_4_generator();
        let h = hamming7_4_check();
        let dec_g = Decoder::from_generator(g.clone(), Config::new(2)).unwrap();
        let dec_h = Decoder::from_parity_check(h.clone(), Config::new(2)).unwrap();
        let code = BinaryCode::from_generator(g.clone()).unwrap();
        let dec_c = Decoder::from_code(&code, Config::new(2)).unwrap();

        let obs = [1.5f32, -0.25, 3.0, -2.5, 0.25, 0.75, -1.5];
        let mut ws_g = dec_g.workspace::<f32>().unwrap();
        let mut ws_h = dec_h.workspace::<f32>().unwrap();
        let mut ws_c = dec_c.workspace::<f32>().unwrap();

        let snap_gg = dec_g.inspect_mrb(&obs, &mut ws_g, OsdRoute::Generator);
        let snap_gc = dec_g.inspect_mrb(&obs, &mut ws_g, OsdRoute::Check);
        let snap_hg = dec_h.inspect_mrb(&obs, &mut ws_h, OsdRoute::Generator);
        let snap_hc = dec_h.inspect_mrb(&obs, &mut ws_h, OsdRoute::Check);
        let snap_auto = dec_c.inspect_mrb(&obs, &mut ws_c, OsdRoute::Auto);
        assert_eq!(snap_gg, snap_gc);
        assert_eq!(snap_gg, snap_hg);
        assert_eq!(snap_gg, snap_hc);
        assert_eq!(snap_gg, snap_auto);

        let mut bits_fast = [0u8; 1];
        let mut bits_unpruned = [0u8; 1];
        let mut bits_oracle = [0u8; 1];
        let rep_fast = dec_c
            .decode_bits_into(&obs, &mut bits_fast, &mut ws_c)
            .unwrap();
        let rep_unpruned = dec_c
            .decode_bits_with_options(
                &obs,
                &mut bits_unpruned,
                &mut ws_c,
                OsdRoute::Generator,
                false,
            )
            .unwrap();
        let rep_oracle =
            decode_bits_ple_oracle(&h, true, 2, &obs, &mut bits_oracle, Limits::unbounded())
                .unwrap();

        assert_eq!(bits_fast, bits_unpruned);
        assert_eq!(bits_fast, bits_oracle);
        assert_eq!(rep_fast.score, rep_unpruned.score);
        assert_eq!(rep_fast.score, rep_oracle.score);
        assert_eq!(rep_fast.winning_weight, rep_oracle.winning_weight);

        let cw = packed_to_word(&bits_fast, 7);
        let mut code_ws = code.membership_workspace().unwrap();
        assert!(code.contains(&cw, &mut code_ws).unwrap());
    }

    #[test]
    fn known_bits_order_zero_prefix_lb_and_budget() {
        let g = hamming7_4_generator();
        let dec0 = Decoder::from_generator(g.clone(), Config::new(0)).unwrap();
        let dec2 = Decoder::from_generator(
            g.clone(),
            Config::new(2)
                .with_limits(Limits::unbounded().with_min_distance(NonZeroUsize::new(3).unwrap())),
        )
        .unwrap();

        let mut ws2 = dec2.workspace::<i8>().unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 7];
        let rep2 = dec2
            .decode_into(&[10i8, 10, 10, 10, -1, 10, 10], &mut out, &mut ws2)
            .unwrap();
        assert_eq!(rep2.attempted_trials, 1);
        assert_eq!(rep2.termination, Termination::CertifiedMl);
        assert!(rep2.certified_ml);

        // Order-0 with f > 0 must not read stale `prefix_lb` from a prior run.
        let mut ws0 = dec0.workspace::<i8>().unwrap();
        let obs_o0 = [5i8, 5, 5, 5, -1, 5, 5];
        let rep0 = dec0.decode_into(&obs_o0, &mut out, &mut ws0).unwrap();
        assert_eq!(rep0.termination, Termination::SearchComplete);
        assert!(!rep0.certified_ml);

        // All MRB bits known (f == 0) certifies ML at Order-0.
        let inf = <i8 as Llr>::INFINITY;
        let obs_all_mrb_known = [inf, inf, inf, inf, -1, 5, 5];
        let rep_f0 = dec0
            .decode_into(&obs_all_mrb_known, &mut out, &mut ws0)
            .unwrap();
        assert_eq!(rep_f0.attempted_trials, 1);
        assert_eq!(rep_f0.termination, Termination::CertifiedMl);
        assert!(rep_f0.certified_ml);

        // Contradictory known bit returns EmptySupport leaving `out` untouched.
        let saved = out;
        let obs_bad = [inf, inf, inf, inf, -inf, 5, 5];
        let err = dec0.decode_into(&obs_bad, &mut out, &mut ws0).unwrap_err();
        assert_eq!(err, Error::EmptySupport { coordinate: 4 });
        assert_eq!(out, saved);

        // Budget exhaustion leaves `out` untouched.
        let dec_budget = Decoder::from_generator(
            g,
            Config::new(2)
                .with_limits(Limits::unbounded().with_max_trials(NonZeroUsize::new(1).unwrap())),
        )
        .unwrap();
        let mut ws_b = dec_budget.workspace::<i8>().unwrap();
        let err_b = dec_budget
            .decode_into(&[10i8, 10, 10, 1, -4, 4, -4], &mut out, &mut ws_b)
            .unwrap_err();
        assert_eq!(err_b, Error::BudgetExhausted { attempted: 1 });
        assert_eq!(out, saved);
    }

    #[test]
    fn wide_nibble_lut_matches_oracle() {
        // n = 270, k = 3 => h = 267 > 256 (triggers nibble LUT for i8 and i16).
        let n = 270;
        let k = 3;
        let mut g = BitMatrix::zeros(k, n).unwrap();
        for r in 0..k {
            for c in 0..n {
                if (c + r) % 3 == 0 || c == r {
                    g.set(r, c, true);
                }
            }
        }
        let dec = Decoder::from_generator(g.clone(), Config::new(2)).unwrap();
        let mut ws_i8 = dec.workspace::<i8>().unwrap();
        let mut ws_i16 = dec.workspace::<i16>().unwrap();

        let mut obs_i8 = vec![7i8; n];
        obs_i8[0] = -2;
        obs_i8[1] = -3;
        obs_i8[260] = -6;
        let mut obs_i16 = vec![100i16; n];
        obs_i16[0] = -20;
        obs_i16[1] = -30;
        obs_i16[260] = -60;

        let mut out_i8 = vec![0u8; fgf::ops::bits::bytes_for(n)];
        let mut oracle_i8 = vec![0u8; fgf::ops::bits::bytes_for(n)];
        let rep_i8 = dec
            .decode_bits_into(&obs_i8, &mut out_i8, &mut ws_i8)
            .unwrap();
        let rep_oracle_i8 =
            decode_bits_ple_oracle(&g, false, 2, &obs_i8, &mut oracle_i8, Limits::unbounded())
                .unwrap();
        assert_eq!(out_i8, oracle_i8);
        assert_eq!(rep_i8.score, rep_oracle_i8.score);

        let mut out_i16 = vec![0u8; fgf::ops::bits::bytes_for(n)];
        let mut oracle_i16 = vec![0u8; fgf::ops::bits::bytes_for(n)];
        let rep_i16 = dec
            .decode_bits_into(&obs_i16, &mut out_i16, &mut ws_i16)
            .unwrap();
        let rep_oracle_i16 =
            decode_bits_ple_oracle(&g, false, 2, &obs_i16, &mut oracle_i16, Limits::unbounded())
                .unwrap();
        assert_eq!(out_i16, oracle_i16);
        assert_eq!(rep_i16.score, rep_oracle_i16.score);

        // Also exercise wide f32 nibble LUT pre-filter (`h > 256`).
        let mut ws_f32 = dec.workspace::<f32>().unwrap();
        let mut obs_f32 = vec![1.5f32; n];
        obs_f32[0] = -0.25;
        obs_f32[1] = -0.5;
        obs_f32[260] = -1.0;
        let mut out_f32 = vec![0u8; fgf::ops::bits::bytes_for(n)];
        let mut oracle_f32 = vec![0u8; fgf::ops::bits::bytes_for(n)];
        let rep_f32 = dec
            .decode_bits_into(&obs_f32, &mut out_f32, &mut ws_f32)
            .unwrap();
        let rep_oracle_f32 =
            decode_bits_ple_oracle(&g, false, 2, &obs_f32, &mut oracle_f32, Limits::unbounded())
                .unwrap();
        assert_eq!(out_f32, oracle_f32);
        assert_eq!(rep_f32.score, rep_oracle_f32.score);
    }

    #[test]
    fn certifies_ml_osd_prefix_and_fallback_branches() {
        // Construct a (10, 4) systematic code with min_distance = 4 and varied magnitudes
        // to exercise fast_accept, e == 0 reject, hits_needed == 0 reject, hits == e,
        // hits < e upper-bound reject, and the rare exact fallback for both int and f32.
        let mut g = BitMatrix::zeros(4, 10).unwrap();
        let p = [
            [1, 1, 1, 0, 0, 0],
            [1, 0, 0, 1, 1, 0],
            [0, 1, 0, 1, 0, 1],
            [0, 0, 1, 0, 1, 1],
        ];
        for (r, row) in p.iter().enumerate() {
            g.set(r, r, true);
            for (c, &bit) in row.iter().enumerate() {
                if bit == 1 {
                    g.set(r, 4 + c, true);
                }
            }
        }
        let d4 = NonZeroUsize::new(4).unwrap();
        let dec = Decoder::from_generator(
            g.clone(),
            Config::new(2).with_limits(Limits::unbounded().with_min_distance(d4)),
        )
        .unwrap();

        let int_cases: [[i8; 10]; 5] = [
            // e == 0 fast reject (actually e==0 certifies since score=0 <= prefix[4])
            [10, 10, 10, 10, 10, 10, 10, 10, 10, 10],
            // hits == e exact reject / accept
            [10, 10, 10, 10, -2, -3, 1, 1, 20, 20],
            // hits_needed == 0 reject (discrepancy is high reliability, bottom needed all clean)
            [-5, 20, 20, 20, 20, 20, 1, 2, 3, 4],
            // hits < e (1 discrepancy inside bottom 4, 1 outside) with best <= upper bound -> fallback!
            [-5, 20, 20, 20, 20, 20, -4, 4, 5, 6],
            // bottom_d_has_known (many infinities)
            [
                <i8 as Llr>::INFINITY,
                <i8 as Llr>::INFINITY,
                <i8 as Llr>::INFINITY,
                <i8 as Llr>::INFINITY,
                <i8 as Llr>::INFINITY,
                <i8 as Llr>::INFINITY,
                <i8 as Llr>::INFINITY,
                -1,
                2,
                3,
            ],
        ];
        let mut ws_i8 = dec.workspace::<i8>().unwrap();
        let mut out_bits = [0u8; 2];
        let mut oracle_bits = [0u8; 2];
        for obs in &int_cases {
            let rp = dec
                .decode_bits_into(obs, &mut out_bits, &mut ws_i8)
                .unwrap();
            let ro = decode_bits_ple_oracle(
                &g,
                false,
                2,
                obs,
                &mut oracle_bits,
                Limits::unbounded().with_min_distance(d4),
            )
            .unwrap();
            assert_eq!(out_bits, oracle_bits);
            assert_eq!(rp, ro);
        }

        // f32 counterparts including exact sub-ULP near-tie and fallback.
        let mut ws_f32 = dec.workspace::<f32>().unwrap();
        let tiny = 2.0f32.powi(-54);
        let f32_cases: [[f32; 10]; 5] = [
            [-5.0, 20.0, 20.0, 20.0, 20.0, 20.0, -4.0, 4.0, 5.0, 6.0],
            [-5.0, 20.0, 20.0, 20.0, 20.0, 20.0, 1.0, 2.0, 3.0, 4.0],
            [10.0, 10.0, 10.0, 10.0, -2.0, -3.0, 1.0, 1.0, 20.0, 20.0],
            [-2.0, 1.0, 1.0, 1.0, tiny, tiny, 1.0, 1.0, 1.0, 1.0],
            [
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                -1.0,
                2.0,
                3.0,
            ],
        ];
        for obs in &f32_cases {
            let rp = dec
                .decode_bits_into(obs, &mut out_bits, &mut ws_f32)
                .unwrap();
            let ro = decode_bits_ple_oracle(
                &g,
                false,
                2,
                obs,
                &mut oracle_bits,
                Limits::unbounded().with_min_distance(d4),
            )
            .unwrap();
            assert_eq!(out_bits, oracle_bits);
            assert_eq!(rp, ro);
        }
    }

    #[test]
    fn batch_decode_preserves_err_outputs() {
        let dec = Decoder::from_generator(hamming7_4_generator(), Config::new(1)).unwrap();
        let mut workspaces = vec![
            dec.workspace::<i8>().unwrap(),
            dec.workspace::<i8>().unwrap(),
            dec.workspace::<i8>().unwrap(),
        ];
        let inf = <i8 as Llr>::INFINITY;
        let channels = [
            5i8, 5, 5, 5, 5, 5, 5, // frame 0: ok (all zero)
            inf, inf, inf, inf, -inf, 5, 5, // frame 1: EmptySupport
            -5i8, -5, -5, -5, -5, -5, -5, // frame 2: ok (all one)
        ];
        let mut out = [Elem::<Gf1>::ONE; 21];
        let sentinel = [Elem::<Gf1>::ZERO; 7];
        out[7..14].copy_from_slice(&sentinel);
        let mut results = vec![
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

        #[cfg(feature = "parallel")]
        {
            let mut out_par = [Elem::<Gf1>::ONE; 21];
            out_par[7..14].copy_from_slice(&sentinel);
            let mut results_par = vec![
                Err(Error::NoCandidate),
                Err(Error::NoCandidate),
                Err(Error::NoCandidate),
            ];
            dec.decode_batch_par_into(&channels, &mut workspaces, &mut out_par, &mut results_par);
            assert_eq!(results_par, results);
            assert_eq!(out_par, out);
        }
    }

    #[test]
    #[should_panic(expected = "exceeds code dimension")]
    fn invalid_order_panics() {
        let _ = Decoder::from_generator(hamming7_4_generator(), Config::new(5));
    }
}
