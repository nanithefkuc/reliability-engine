//! Exact integer & dyadic likelihood metrics, support checks, Forney criterion,
//! and minimum-distance global ML certificates.

use crate::alloc_util::try_vec_filled;
use crate::error::Error;
use crate::search::Score;
use alloc::vec::Vec;
use core::any::TypeId;
use core::cmp::Ordering;
use fgf::{Elem, Field, FieldElem};
use softmetric::llr::Llr;
use softmetric::ops::select_top_indices;
use softmetric::qary::QaryView;

/// Sealed dispatch tag identifying the concrete `L: Llr` representation without
/// modifying `softmetric 0.1.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LlrKind {
    I8,
    I16,
    F32,
}

impl LlrKind {
    #[inline]
    pub(crate) fn of<L: Llr>() -> Self {
        let tid = TypeId::of::<L>();
        if tid == TypeId::of::<i8>() {
            Self::I8
        } else if tid == TypeId::of::<i16>() {
            Self::I16
        } else if tid == TypeId::of::<f32>() {
            Self::F32
        } else {
            unreachable!("softmetric::llr::Llr is sealed to i8, i16, f32")
        }
    }

    #[inline]
    pub(crate) const fn max_mag_u64(self) -> Option<u64> {
        match self {
            Self::I8 => Some(63),
            Self::I16 => Some(16_383),
            Self::F32 => None,
        }
    }

    #[inline]
    pub(crate) const fn is_integer(self) -> bool {
        matches!(self, Self::I8 | Self::I16)
    }

    /// Checked bound ensuring any `n`-coordinate integer discrepancy fits in `u64`.
    pub(crate) fn check_length(self, n: usize) -> Result<(), Error> {
        if let Some(max_mag) = self.max_mag_u64() {
            let n64 = u64::try_from(n).map_err(|_| Error::GeometryOverflow {
                rows: n,
                cols: max_mag as usize,
            })?;
            n64.checked_mul(max_mag).ok_or(Error::GeometryOverflow {
                rows: n,
                cols: max_mag as usize,
            })?;
        }
        Ok(())
    }
}

/// Exact 384-bit nonnegative dyadic sum in units of `2^-149`.
///
/// Every nonnegative finite `f32` value is an exact integer multiple of `2^-149`:
/// normal binary32 values have `(2^23 + frac) * 2^(exp - 1)` in `[0, 2^277)`,
/// and subnormals have `frac < 2^23`. Six little-endian `u64` limbs accommodate
/// arbitrary finite `f32` sums up to `2^107` summands with zero rounding error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct DyadicSum {
    limbs: [u64; 6],
}

impl DyadicSum {
    pub(crate) const ZERO: Self = Self { limbs: [0; 6] };

    #[inline]
    fn add_limb_at(&mut self, idx: usize, val: u64) {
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
        debug_assert!(!carry, "DyadicSum overflowed 384 bits");
    }

    /// Add one finite nonnegative `f32` value exactly.
    #[inline]
    pub(crate) fn add_f32(&mut self, x: f32) {
        if x == 0.0 {
            return;
        }
        debug_assert!(x.is_finite() && x > 0.0);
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
        self.add_limb_at(word, m << bit);
        if bit > 0 {
            self.add_limb_at(word + 1, m >> (64 - bit));
        }
    }

    /// Add `count * x` exactly for a nonnegative finite `f32` `x`.
    #[inline]
    pub(crate) fn add_scaled_f32(&mut self, count: usize, x: f32) {
        if count == 0 || x == 0.0 {
            return;
        }
        debug_assert!(x.is_finite() && x > 0.0);
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xff) as usize;
        let frac = bits & 0x7f_ffff;
        let (m, shift) = if exp == 0 {
            (u64::from(frac), 0usize)
        } else {
            (u64::from((1u32 << 23) | frac), exp - 1)
        };
        let prod = u128::from(count as u64) * u128::from(m);
        let p0 = prod as u64;
        let p1 = (prod >> 64) as u64;
        let word = shift / 64;
        let bit = shift % 64;
        self.add_limb_at(word, p0 << bit);
        if bit > 0 {
            self.add_limb_at(word + 1, p0 >> (64 - bit));
        }
        self.add_limb_at(word + 1, p1 << bit);
        if bit > 0 {
            self.add_limb_at(word + 2, p1 >> (64 - bit));
        }
    }

    /// Add another `DyadicSum` into `self`.
    #[inline]
    pub(crate) fn add_assign(&mut self, rhs: &Self) {
        let mut carry = 0u128;
        for (dst, &src) in self.limbs.iter_mut().zip(&rhs.limbs) {
            let sum = u128::from(*dst) + u128::from(src) + carry;
            *dst = sum as u64;
            carry = sum >> 64;
        }
        debug_assert_eq!(carry, 0, "DyadicSum::add_assign overflowed 384 bits");
    }

    /// Multiply by 2 (`self << 1`) in place.
    #[inline]
    pub(crate) fn double_in_place(&mut self) {
        let mut carry = 0u64;
        for slot in &mut self.limbs {
            let next_carry = *slot >> 63;
            *slot = (*slot << 1) | carry;
            carry = next_carry;
        }
        debug_assert_eq!(carry, 0, "DyadicSum::double_in_place overflowed 384 bits");
    }

    /// Exact comparison from MSB limb down to LSB limb.
    #[inline]
    #[must_use]
    pub(crate) fn cmp_exact(&self, other: &Self) -> Ordering {
        for idx in (0..6).rev() {
            match self.limbs[idx].cmp(&other.limbs[idx]) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    /// Convert to `f64` using exact IEEE-754 round-to-nearest, ties-to-even.
    #[must_use]
    pub(crate) fn to_f64(self) -> f64 {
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
        let mut exp = i32::try_from(msb_pos).expect("msb_pos <= 383") - 149;
        if final_sig == (1u64 << 53) {
            final_sig >>= 1;
            exp += 1;
        }
        let biased_exp = u64::try_from(exp + 1023).expect("sum always fits normal f64 range");
        f64::from_bits((biased_exp << 52) | (final_sig & ((1u64 << 52) - 1)))
    }
}

/// Unified exact internal discrepancy cost (`u64` for `i8`/`i16`, `DyadicSum` for `f32`/q-ary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InternalCost {
    Int(u64),
    Dyadic(DyadicSum),
}

impl InternalCost {
    #[inline]
    pub(crate) const fn zero(is_integer: bool) -> Self {
        if is_integer {
            Self::Int(0)
        } else {
            Self::Dyadic(DyadicSum::ZERO)
        }
    }

    #[inline]
    pub(crate) fn cmp_exact(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a.cmp(b),
            (Self::Dyadic(a), Self::Dyadic(b)) => a.cmp_exact(b),
            _ => unreachable!("cost variants match fixed representation"),
        }
    }

    #[inline]
    pub(crate) fn to_score(self) -> Score {
        match self {
            Self::Int(v) => Score::Integer(v),
            Self::Dyadic(d) => Score::Real(d.to_f64()),
        }
    }
}

/// Reusable preprocessing buffers for binary Chase and GMD observations.
pub(crate) struct BinaryObsCache {
    pub(crate) kind: LlrKind,
    pub(crate) len: usize,
    pub(crate) hard: Vec<u8>,
    pub(crate) known: Vec<bool>,
    pub(crate) mag_int: Vec<u64>,
    pub(crate) mag_f32: Vec<f32>,
    /// Indices of all coordinates sorted ascending by `(known, mag, index)`.
    pub(crate) asc_order: Vec<usize>,
    /// Number of non-known (`!known[i]`) coordinates (prefix of `asc_order`).
    pub(crate) erasable_count: usize,
    /// Temporary `Forney` weights `min(r_i, theta)`.
    pub(crate) forney_w: Vec<f32>,
}

impl BinaryObsCache {
    pub(crate) fn new<L: Llr>(len: usize) -> Result<Self, Error> {
        let kind = LlrKind::of::<L>();
        kind.check_length(len)?;
        Ok(Self {
            kind,
            len,
            hard: try_vec_filled(len, 0u8)?,
            known: try_vec_filled(len, false)?,
            mag_int: if kind.is_integer() {
                try_vec_filled(len, 0u64)?
            } else {
                Vec::new()
            },
            mag_f32: if !kind.is_integer() {
                try_vec_filled(len, 0.0f32)?
            } else {
                Vec::new()
            },
            asc_order: try_vec_filled(len, 0usize)?,
            erasable_count: 0,
            forney_w: try_vec_filled(len, 0.0f32)?,
        })
    }

    pub(crate) fn ingest<L: Llr>(&mut self, observation: &[L]) {
        debug_assert_eq!(observation.len(), self.len);
        softmetric::ops::hard_into(observation, &mut self.hard);
        if self.kind.is_integer() {
            for (i, &raw) in observation.iter().enumerate() {
                let c = raw.canonicalize();
                let is_inf = c.is_infinite();
                self.known[i] = is_inf;
                self.mag_int[i] = if is_inf {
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
                self.known[i] = is_inf;
                self.mag_f32[i] = if is_inf { 0.0 } else { c.magnitude().to_f32() };
            }
        }

        for (slot, i) in self.asc_order.iter_mut().zip(0..self.len) {
            *slot = i;
        }
        if self.kind.is_integer() {
            let known = &self.known;
            let mag = &self.mag_int;
            self.asc_order.sort_unstable_by(|&a, &b| {
                known[a]
                    .cmp(&known[b])
                    .then_with(|| mag[a].cmp(&mag[b]))
                    .then_with(|| a.cmp(&b))
            });
        } else {
            let known = &self.known;
            let mag = &self.mag_f32;
            self.asc_order.sort_unstable_by(|&a, &b| {
                known[a]
                    .cmp(&known[b])
                    .then_with(|| mag[a].total_cmp(&mag[b]))
                    .then_with(|| a.cmp(&b))
            });
        }
        self.erasable_count = self.asc_order.partition_point(|&i| !self.known[i]);
    }

    /// Evaluate support and exact discrepancy of a binary candidate word against the original observation.
    #[must_use]
    pub(crate) fn score_candidate<F: Field>(&self, candidate: &[Elem<F>]) -> Option<InternalCost> {
        debug_assert_eq!(candidate.len(), self.len);
        for (i, &sym) in candidate.iter().enumerate() {
            let bit = u8::from(!sym.is_zero());
            if self.known[i] && bit != self.hard[i] {
                return None;
            }
        }
        if self.kind.is_integer() {
            let mut sum = 0u64;
            for (i, &sym) in candidate.iter().enumerate() {
                let bit = u8::from(!sym.is_zero());
                if !self.known[i] && bit != self.hard[i] {
                    sum += self.mag_int[i];
                }
            }
            Some(InternalCost::Int(sum))
        } else {
            let mut sum = DyadicSum::ZERO;
            for (i, &sym) in candidate.iter().enumerate() {
                let bit = u8::from(!sym.is_zero());
                if !self.known[i] && bit != self.hard[i] {
                    sum.add_f32(self.mag_f32[i]);
                }
            }
            Some(InternalCost::Dyadic(sum))
        }
    }

    /// Check the distance-based global ML certificate for a supported binary candidate.
    #[must_use]
    pub(crate) fn certifies_ml<F: Field>(
        &self,
        candidate: &[Elem<F>],
        score: InternalCost,
        min_distance: usize,
    ) -> bool {
        let mut e = 0usize;
        for (i, &sym) in candidate.iter().enumerate() {
            let bit = u8::from(!sym.is_zero());
            if bit != self.hard[i] {
                e += 1;
            }
        }
        if e >= min_distance {
            return false;
        }
        let needed = min_distance - e;
        let mut taken = 0usize;
        if self.kind.is_integer() {
            let mut lb = 0u64;
            for &coord in &self.asc_order {
                let bit = u8::from(!candidate[coord].is_zero());
                if bit == self.hard[coord] {
                    if self.known[coord] {
                        return true;
                    }
                    lb += self.mag_int[coord];
                    taken += 1;
                    if taken == needed {
                        break;
                    }
                }
            }
            if taken < needed {
                return false;
            }
            match score {
                InternalCost::Int(s) => s <= lb,
                InternalCost::Dyadic(_) => unreachable!(),
            }
        } else {
            let mut lb = DyadicSum::ZERO;
            for &coord in &self.asc_order {
                let bit = u8::from(!candidate[coord].is_zero());
                if bit == self.hard[coord] {
                    if self.known[coord] {
                        return true;
                    }
                    lb.add_f32(self.mag_f32[coord]);
                    taken += 1;
                    if taken == needed {
                        break;
                    }
                }
            }
            if taken < needed {
                return false;
            }
            match score {
                InternalCost::Dyadic(s) => s.cmp_exact(&lb) != Ordering::Greater,
                InternalCost::Int(_) => unreachable!(),
            }
        }
    }

    /// Precompute Forney clipped weights `W = sum_i min(r_i, theta)` and `(n - d) * theta`.
    pub(crate) fn prepare_forney(
        &mut self,
        threshold: f32,
        min_distance: usize,
    ) -> (DyadicSum, DyadicSum) {
        let mut total_w = DyadicSum::ZERO;
        if self.kind.is_integer() {
            for (i, &m) in self.mag_int.iter().enumerate() {
                let w = if self.known[i] {
                    threshold
                } else {
                    #[allow(clippy::cast_precision_loss)]
                    let r = m as f32;
                    r.min(threshold)
                };
                self.forney_w[i] = w;
                total_w.add_f32(w);
            }
        } else {
            for (i, &r) in self.mag_f32.iter().enumerate() {
                let w = if self.known[i] {
                    threshold
                } else {
                    r.min(threshold)
                };
                self.forney_w[i] = w;
                total_w.add_f32(w);
            }
        }
        let mut base_lhs = DyadicSum::ZERO;
        base_lhs.add_scaled_f32(self.len - min_distance, threshold);
        (base_lhs, total_w)
    }

    /// Evaluate exact division-free Forney criterion for an ALREADY-SUPPORTED candidate.
    #[must_use]
    pub(crate) fn check_forney<F: Field>(
        &self,
        candidate: &[Elem<F>],
        base_lhs: &DyadicSum,
        total_w: &DyadicSum,
    ) -> bool {
        let mut b = DyadicSum::ZERO;
        for (i, &sym) in candidate.iter().enumerate() {
            let bit = u8::from(!sym.is_zero());
            if bit != self.hard[i] {
                b.add_f32(self.forney_w[i]);
            }
        }
        b.double_in_place();
        b.add_assign(base_lhs);
        b.cmp_exact(total_w) == Ordering::Less
    }
}

/// Reusable preprocessing buffers for q-ary Chase and GMD observations.
pub(crate) struct QaryObsCache<F: Field> {
    pub(crate) len: usize,
    pub(crate) order: usize,
    pub(crate) hard: Vec<Elem<F>>,
    pub(crate) singleton: Vec<bool>,
    pub(crate) margin: Vec<f32>,
    pub(crate) asc_order: Vec<usize>,
    pub(crate) erasable_count: usize,
    pub(crate) top_indices: Vec<usize>,
    pub(crate) top_scratch: Vec<usize>,
    pub(crate) forney_w: Vec<f32>,
}

impl<F: Field> QaryObsCache<F> {
    pub(crate) fn new(len: usize) -> Result<Self, Error> {
        let order = usize::try_from(F::ORDER).map_err(|_| Error::GeometryOverflow {
            rows: len,
            cols: usize::MAX,
        })?;
        Ok(Self {
            len,
            order,
            hard: try_vec_filled(len, Elem::<F>::ZERO)?,
            singleton: try_vec_filled(len, false)?,
            margin: try_vec_filled(len, 0.0f32)?,
            asc_order: try_vec_filled(len, 0usize)?,
            erasable_count: 0,
            top_indices: try_vec_filled(order, 0usize)?,
            top_scratch: try_vec_filled(order, 0usize)?,
            forney_w: try_vec_filled(len, 0.0f32)?,
        })
    }

    pub(crate) fn ingest(&mut self, view: QaryView<'_, F>) {
        debug_assert_eq!(view.rows(), self.len);
        debug_assert_eq!(view.order(), self.order);
        view.hard_into(&mut self.hard);
        for i in 0..self.len {
            let row = view.row(i).expect("validated row index").as_slice();
            let k = self.order.min(2);
            let kept =
                select_top_indices(row, k, &mut self.top_indices[..k], &mut self.top_scratch);
            debug_assert!(kept >= 1);
            if kept < 2 {
                self.singleton[i] = true;
                self.margin[i] = 0.0;
            } else {
                self.singleton[i] = false;
                let neg_ll = -row[self.top_indices[1]];
                self.margin[i] = if neg_ll == 0.0 { 0.0 } else { neg_ll };
            }
            self.asc_order[i] = i;
        }
        let singleton = &self.singleton;
        let margin = &self.margin;
        self.asc_order.sort_unstable_by(|&a, &b| {
            singleton[a]
                .cmp(&singleton[b])
                .then_with(|| margin[a].total_cmp(&margin[b]))
                .then_with(|| a.cmp(&b))
        });
        self.erasable_count = self.asc_order.partition_point(|&i| !self.singleton[i]);
    }

    /// Evaluate support and exact q-ary discrepancy `sum_i -l_i(c_i)`.
    #[must_use]
    pub(crate) fn score_candidate(
        &self,
        view: QaryView<'_, F>,
        candidate: &[Elem<F>],
    ) -> Option<DyadicSum> {
        debug_assert_eq!(candidate.len(), self.len);
        let mut sum = DyadicSum::ZERO;
        for (i, &sym) in candidate.iter().enumerate() {
            let row = view.row(i).expect("validated row");
            let ll = row.log_likelihood(sym);
            if ll == f32::NEG_INFINITY {
                return None;
            }
            let penalty = if ll == 0.0 { 0.0 } else { -ll };
            sum.add_f32(penalty);
        }
        Some(sum)
    }

    #[must_use]
    pub(crate) fn certifies_ml(
        &self,
        candidate: &[Elem<F>],
        score: &DyadicSum,
        min_distance: usize,
    ) -> bool {
        let mut e = 0usize;
        for (i, &sym) in candidate.iter().enumerate() {
            if sym != self.hard[i] {
                e += 1;
            }
        }
        if e >= min_distance {
            return false;
        }
        let needed = min_distance - e;
        let mut taken = 0usize;
        let mut lb = DyadicSum::ZERO;
        for &coord in &self.asc_order {
            if candidate[coord] == self.hard[coord] {
                if self.singleton[coord] {
                    return true;
                }
                lb.add_f32(self.margin[coord]);
                taken += 1;
                if taken == needed {
                    break;
                }
            }
        }
        if taken < needed {
            return false;
        }
        score.cmp_exact(&lb) != Ordering::Greater
    }

    pub(crate) fn prepare_forney(
        &mut self,
        threshold: f32,
        min_distance: usize,
    ) -> (DyadicSum, DyadicSum) {
        let mut total_w = DyadicSum::ZERO;
        for i in 0..self.len {
            let w = if self.singleton[i] {
                threshold
            } else {
                self.margin[i].min(threshold)
            };
            self.forney_w[i] = w;
            total_w.add_f32(w);
        }
        let mut base_lhs = DyadicSum::ZERO;
        base_lhs.add_scaled_f32(self.len - min_distance, threshold);
        (base_lhs, total_w)
    }

    #[must_use]
    pub(crate) fn check_forney(
        &self,
        candidate: &[Elem<F>],
        base_lhs: &DyadicSum,
        total_w: &DyadicSum,
    ) -> bool {
        let mut b = DyadicSum::ZERO;
        for (i, &sym) in candidate.iter().enumerate() {
            if sym != self.hard[i] {
                b.add_f32(self.forney_w[i]);
            }
        }
        b.double_in_place();
        b.add_assign(base_lhs);
        b.cmp_exact(total_w) == Ordering::Less
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dyadic_sum_two_term_1_plus_2_neg54_is_exact() {
        let mut a = DyadicSum::ZERO;
        a.add_f32(1.0);
        let tiny = 2.0f32.powi(-54);
        a.add_f32(tiny);

        let mut b = DyadicSum::ZERO;
        b.add_f32(1.0);

        assert_eq!(a.cmp_exact(&b), Ordering::Greater);
        // Rounds to 1.0 in f64 while remaining strictly > 1.0 internally!
        assert_eq!(a.to_f64(), 1.0);
        assert_eq!(b.to_f64(), 1.0);
    }

    #[test]
    fn dyadic_sum_edges_subnormal_carry_and_rounding() {
        let sub_min = f32::from_bits(1);
        let sub_max = f32::from_bits(0x007f_ffff);
        let norm_min = f32::MIN_POSITIVE;
        let max_fin = f32::MAX;

        let mut d = DyadicSum::ZERO;
        d.add_f32(-0.0);
        assert_eq!(d, DyadicSum::ZERO);
        assert_eq!(d.to_f64(), 0.0);

        d.add_f32(sub_min);
        assert_eq!(d.to_f64(), f64::from(sub_min));

        let mut s = DyadicSum::ZERO;
        s.add_f32(sub_max);
        s.add_f32(sub_min);
        assert_eq!(s.to_f64(), f64::from(norm_min));

        // Limb-boundary carry & scaled multi-limb add.
        let mut c = DyadicSum::ZERO;
        c.add_scaled_f32(1_000_000, max_fin);
        let expected = 1_000_000.0f64 * f64::from(max_fin);
        assert_eq!(c.to_f64(), expected);

        // Halfway ties-to-even check: 1 + 2^-53 -> 1.0 (even LSB); (1 + 2^-52) + 2^-53 -> 1 + 2^-51
        let mut tie_even = DyadicSum::ZERO;
        tie_even.add_f32(1.0);
        tie_even.add_f32(2.0f32.powi(-53));
        assert_eq!(tie_even.to_f64(), 1.0);

        let mut tie_odd = DyadicSum::ZERO;
        tie_odd.add_f32(1.0);
        tie_odd.add_f32(2.0f32.powi(-52));
        tie_odd.add_f32(2.0f32.powi(-53));
        assert_eq!(tie_odd.to_f64(), 1.0 + 2.0f64.powi(-51));
    }

    #[test]
    fn llr_kind_checks_and_integer_overflow_guard() {
        assert_eq!(LlrKind::of::<i8>(), LlrKind::I8);
        assert_eq!(LlrKind::of::<i16>(), LlrKind::I16);
        assert_eq!(LlrKind::of::<f32>(), LlrKind::F32);
        assert!(LlrKind::I16.check_length(1_000_000).is_ok());
        assert_eq!(
            LlrKind::I16.check_length(usize::MAX),
            Err(Error::GeometryOverflow {
                rows: usize::MAX,
                cols: 16_383
            })
        );
    }
}
