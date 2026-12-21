//! Exact integer & dyadic likelihood metrics, support checks, Forney criterion,
//! and minimum-distance global ML certificates.

use crate::alloc_util::try_vec_filled;
use crate::error::Error;
use crate::search::Score;
use alloc::vec::Vec;
use core::any::TypeId;
use core::cmp::Ordering;
use fgf::{Elem, Field, FieldElem};
use linear_code::code::Gf1;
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

    /// Exact subtraction `self - rhs` assuming `self >= rhs`.
    #[inline]
    #[must_use]
    pub(crate) fn sub_exact(&self, rhs: &Self) -> Self {
        let mut out = [0u64; 6];
        let mut borrow = 0u64;
        for i in 0..6 {
            let (d1, b1) = self.limbs[i].overflowing_sub(rhs.limbs[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out[i] = d2;
            borrow = u64::from(b1) + u64::from(b2);
        }
        debug_assert_eq!(borrow, 0, "DyadicSum::sub_exact underflowed");
        Self { limbs: out }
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
    pub(crate) hard_elem: Vec<Elem<Gf1>>,
    pub(crate) known: Vec<bool>,
    pub(crate) has_known: bool,
    pub(crate) mag_int: Vec<u64>,
    pub(crate) mag_f32: Vec<f32>,
    /// Indices of all coordinates sorted ascending by `(known, mag, index)`.
    pub(crate) asc_order: Vec<usize>,
    /// Number of non-known (`!known[i]`) coordinates (prefix of `asc_order`).
    pub(crate) erasable_count: usize,
    order_ready: bool,
    /// Temporary `Forney` weights `min(r_i, theta)`.
    pub(crate) forney_w: Vec<f32>,
}

#[inline]
fn select_top_small(
    has_known: bool,
    known: &[bool],
    keys: impl Iterator<Item = u64>,
    select_k: usize,
    selected_out: &mut [usize],
) -> usize {
    debug_assert!((1..=16).contains(&select_k));
    let mut best = [(u64::MAX, usize::MAX); 16];
    let mut count = 0usize;
    let mut worst_key = u64::MAX;

    for (i, key) in keys.enumerate() {
        if has_known && known[i] {
            continue;
        }
        if key < worst_key {
            let limit = if count < select_k {
                let cur = count;
                count += 1;
                cur
            } else {
                select_k - 1
            };
            let mut pos = limit;
            while pos > 0 && best[pos - 1].0 > key {
                best[pos] = best[pos - 1];
                pos -= 1;
            }
            best[pos] = (key, i);
            if count == select_k {
                worst_key = best[select_k - 1].0;
            }
        }
    }

    for (dst, &(_, idx)) in selected_out[..count].iter_mut().zip(&best[..count]) {
        *dst = idx;
    }
    count
}

#[inline]
fn partition_and_sort_prefix(
    slice: &mut [usize],
    p_eff: usize,
    mut cmp: impl FnMut(&usize, &usize) -> Ordering,
) {
    if p_eff < slice.len() {
        slice.select_nth_unstable_by(p_eff - 1, &mut cmp);
    }
    slice[..p_eff].sort_unstable_by(cmp);
}

impl BinaryObsCache {
    pub(crate) fn new<L: Llr>(len: usize) -> Result<Self, Error> {
        let kind = LlrKind::of::<L>();
        kind.check_length(len)?;
        Ok(Self {
            kind,
            len,
            hard: try_vec_filled(len, 0u8)?,
            hard_elem: try_vec_filled(len, Elem::<Gf1>::ZERO)?,
            known: try_vec_filled(len, false)?,
            has_known: false,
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
            order_ready: true,
            forney_w: try_vec_filled(len, 0.0f32)?,
        })
    }

    fn ingest_fields<L: Llr>(&mut self, observation: &[L]) {
        debug_assert_eq!(observation.len(), self.len);
        softmetric::ops::hard_into(observation, &mut self.hard);
        for (dst, &bit) in self.hard_elem.iter_mut().zip(&self.hard) {
            *dst = Elem::<Gf1>::from_raw(bit);
        }

        let mut inf_count = 0usize;
        if self.kind.is_integer() {
            for (i, &raw) in observation.iter().enumerate() {
                let c = raw.to_f32();
                let is_inf = c.is_infinite();
                self.known[i] = is_inf;
                inf_count += usize::from(is_inf);
                self.mag_int[i] = if is_inf {
                    0
                } else {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    {
                        c.abs() as u64
                    }
                };
            }
        } else {
            for (i, &raw) in observation.iter().enumerate() {
                let c = raw.to_f32();
                let is_inf = c.is_infinite();
                self.known[i] = is_inf;
                inf_count += usize::from(is_inf);
                self.mag_f32[i] = if is_inf {
                    0.0
                } else {
                    let mag = c.abs();
                    debug_assert!(mag.is_finite() && !mag.is_sign_negative());
                    mag
                };
            }
        }
        self.has_known = inf_count != 0;
        self.erasable_count = self.len - inf_count;
    }

    pub(crate) fn ingest<L: Llr>(&mut self, observation: &[L]) {
        self.ingest_fields(observation);
        self.order_ready = false;
        self.ensure_full_order();
    }

    /// Populate observation fields and select up to `select_k` least-reliable
    /// non-known coordinates in ascending `(mag, index)` order without sorting
    /// the full coordinate array.
    pub(crate) fn ingest_partial<L: Llr>(
        &mut self,
        observation: &[L],
        select_k: usize,
        selected_out: &mut [usize],
    ) -> usize {
        debug_assert!(selected_out.len() >= select_k);
        self.ingest_fields(observation);
        self.order_ready = false;

        let p_eff = select_k.min(self.erasable_count);
        if p_eff == 0 {
            return 0;
        }

        if select_k <= 16 {
            return if self.kind.is_integer() {
                select_top_small(
                    self.has_known,
                    &self.known,
                    self.mag_int.iter().copied(),
                    select_k,
                    selected_out,
                )
            } else {
                select_top_small(
                    self.has_known,
                    &self.known,
                    self.mag_f32.iter().map(|&m| {
                        debug_assert!(m.is_finite() && !m.is_sign_negative());
                        u64::from(m.to_bits())
                    }),
                    select_k,
                    selected_out,
                )
            };
        }

        let erasable = if !self.has_known {
            for (slot, i) in self.asc_order.iter_mut().zip(0..self.len) {
                *slot = i;
            }
            self.len
        } else {
            let mut count = 0usize;
            for (i, &is_known) in self.known.iter().enumerate() {
                if !is_known {
                    self.asc_order[count] = i;
                    count += 1;
                }
            }
            count
        };
        debug_assert_eq!(erasable, self.erasable_count);

        if self.kind.is_integer() {
            let mag = &self.mag_int;
            partition_and_sort_prefix(&mut self.asc_order[..erasable], p_eff, |&a, &b| {
                mag[a].cmp(&mag[b]).then_with(|| a.cmp(&b))
            });
        } else {
            let mag = &self.mag_f32;
            partition_and_sort_prefix(&mut self.asc_order[..erasable], p_eff, |&a, &b| {
                mag[a].total_cmp(&mag[b]).then_with(|| a.cmp(&b))
            });
        }
        selected_out[..p_eff].copy_from_slice(&self.asc_order[..p_eff]);
        p_eff
    }

    /// Ensure `asc_order` holds all coordinates sorted ascending by `(known, mag, index)`.
    pub(crate) fn ensure_full_order(&mut self) {
        if self.order_ready {
            return;
        }
        for (slot, i) in self.asc_order.iter_mut().zip(0..self.len) {
            *slot = i;
        }
        if !self.has_known {
            if self.kind.is_integer() {
                let mag = &self.mag_int;
                self.asc_order
                    .sort_unstable_by(|&a, &b| mag[a].cmp(&mag[b]).then_with(|| a.cmp(&b)));
            } else {
                let mag = &self.mag_f32;
                self.asc_order
                    .sort_unstable_by(|&a, &b| mag[a].total_cmp(&mag[b]).then_with(|| a.cmp(&b)));
            }
            debug_assert_eq!(self.erasable_count, self.len);
        } else {
            let known = &self.known;
            if self.kind.is_integer() {
                let mag = &self.mag_int;
                self.asc_order.sort_unstable_by(|&a, &b| {
                    known[a]
                        .cmp(&known[b])
                        .then_with(|| mag[a].cmp(&mag[b]))
                        .then_with(|| a.cmp(&b))
                });
            } else {
                let mag = &self.mag_f32;
                self.asc_order.sort_unstable_by(|&a, &b| {
                    known[a]
                        .cmp(&known[b])
                        .then_with(|| mag[a].total_cmp(&mag[b]))
                        .then_with(|| a.cmp(&b))
                });
            }
            debug_assert_eq!(
                self.erasable_count,
                self.asc_order.partition_point(|&i| !self.known[i])
            );
        }
        self.order_ready = true;
    }

    #[inline]
    fn visit_mismatches(&self, candidate: &[Elem<Gf1>], mut on_diff: impl FnMut(usize)) -> bool {
        let (cand_chunks, cand_tail) = candidate.as_chunks::<16>();
        let (hard_chunks, hard_tail) = self.hard_elem.as_chunks::<16>();
        let mut base = 0usize;
        for (cand_chunk, hard_chunk) in cand_chunks.iter().zip(hard_chunks) {
            if cand_chunk != hard_chunk {
                for (lane, (&c, &h)) in cand_chunk.iter().zip(hard_chunk).enumerate() {
                    if c != h {
                        let idx = base + lane;
                        if self.has_known && self.known[idx] {
                            return false;
                        }
                        on_diff(idx);
                    }
                }
            }
            base += 16;
        }
        for (lane, (&c, &h)) in cand_tail.iter().zip(hard_tail).enumerate() {
            if c != h {
                let idx = base + lane;
                if self.has_known && self.known[idx] {
                    return false;
                }
                on_diff(idx);
            }
        }
        true
    }

    /// Evaluate support and exact discrepancy of a binary candidate word against the original observation.
    #[must_use]
    pub(crate) fn score_candidate(&self, candidate: &[Elem<Gf1>]) -> Option<InternalCost> {
        const {
            assert!(core::mem::size_of::<Elem<Gf1>>() == 1);
        }
        debug_assert_eq!(candidate.len(), self.len);
        debug_assert_eq!(self.hard_elem.len(), self.len);

        if self.kind.is_integer() {
            let mut sum = 0u64;
            if self.visit_mismatches(candidate, |idx| sum += self.mag_int[idx]) {
                Some(InternalCost::Int(sum))
            } else {
                None
            }
        } else {
            let mut sum = DyadicSum::ZERO;
            if self.visit_mismatches(candidate, |idx| sum.add_f32(self.mag_f32[idx])) {
                Some(InternalCost::Dyadic(sum))
            } else {
                None
            }
        }
    }

    /// Check the distance-based global ML certificate for a supported binary candidate.
    #[must_use]
    pub(crate) fn certifies_ml(
        &self,
        candidate: &[Elem<Gf1>],
        score: InternalCost,
        min_distance: usize,
    ) -> bool {
        debug_assert!(self.order_ready);
        debug_assert_eq!(candidate.len(), self.len);
        debug_assert_eq!(self.hard_elem.len(), self.len);

        let mut e = 0usize;
        let (cand_chunks, cand_tail) = candidate.as_chunks::<16>();
        let (hard_chunks, hard_tail) = self.hard_elem.as_chunks::<16>();
        for (cand_chunk, hard_chunk) in cand_chunks.iter().zip(hard_chunks) {
            if cand_chunk != hard_chunk {
                for (&c, &h) in cand_chunk.iter().zip(hard_chunk) {
                    e += usize::from(c != h);
                }
            }
        }
        for (&c, &h) in cand_tail.iter().zip(hard_tail) {
            e += usize::from(c != h);
        }

        if e >= min_distance {
            return false;
        }
        let needed = min_distance - e;
        let mut taken = 0usize;
        if self.kind.is_integer() {
            let mut lb = 0u64;
            for &coord in &self.asc_order {
                if candidate[coord] == self.hard_elem[coord] {
                    if self.has_known && self.known[coord] {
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
                if candidate[coord] == self.hard_elem[coord] {
                    if self.has_known && self.known[coord] {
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
        debug_assert!(self.order_ready);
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

/// Conservative IEEE-754 binary64 relative error slack for nonnegative `f32`
/// recursive or LUT sums with at most `max_roundings` rounding steps (`<= 2^30`).
#[inline]
pub(crate) fn f64_sum_slack(max_roundings: usize) -> f64 {
    debug_assert!(max_roundings <= (1usize << 30));
    const STEP: f64 = f64::from_bits(0x3CC0_0000_0000_0000); // 2^-51 = 4 * u
    #[allow(clippy::cast_precision_loss)]
    {
        (max_roundings.saturating_add(1) as f64) * STEP
    }
}

/// Reusable preprocessing buffers for q-ary Chase and GMD observations.
pub(crate) struct QaryObsCache<F: Field> {
    pub(crate) len: usize,
    pub(crate) order: usize,
    pub(crate) hard: Vec<Elem<F>>,
    pub(crate) singleton: Vec<bool>,
    pub(crate) has_singleton: bool,
    pub(crate) margin: Vec<f32>,
    pub(crate) asc_order: Vec<usize>,
    pub(crate) erasable_count: usize,
    order_ready: bool,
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
            has_singleton: false,
            margin: try_vec_filled(len, 0.0f32)?,
            asc_order: try_vec_filled(len, 0usize)?,
            erasable_count: 0,
            order_ready: true,
            top_indices: try_vec_filled(order, 0usize)?,
            top_scratch: try_vec_filled(order, 0usize)?,
            forney_w: try_vec_filled(len, 0.0f32)?,
        })
    }

    fn ingest_fields(&mut self, view: QaryView<'_, F>) {
        debug_assert_eq!(view.rows(), self.len);
        debug_assert_eq!(view.order(), self.order);
        view.hard_into(&mut self.hard);
        let mut singleton_count = 0usize;
        let k = self.order.min(2);
        for i in 0..self.len {
            let row = view.row(i).expect("validated row index").as_slice();
            let kept =
                select_top_indices(row, k, &mut self.top_indices[..k], &mut self.top_scratch);
            debug_assert!(kept >= 1);
            if kept < 2 {
                self.singleton[i] = true;
                self.margin[i] = 0.0;
                singleton_count += 1;
            } else {
                self.singleton[i] = false;
                let neg_ll = -row[self.top_indices[1]];
                self.margin[i] = if neg_ll == 0.0 { 0.0 } else { neg_ll };
            }
        }
        self.has_singleton = singleton_count != 0;
        self.erasable_count = self.len - singleton_count;
    }

    #[allow(dead_code)]
    pub(crate) fn ingest(&mut self, view: QaryView<'_, F>) {
        self.ingest_fields(view);
        self.order_ready = false;
        self.ensure_full_order();
    }

    /// Populate observation fields and place up to `select_k` least-reliable
    /// non-singleton coordinates in ascending `(margin, index)` order at the
    /// front of `self.asc_order`, deferring full sorting until required.
    pub(crate) fn ingest_partial_prefix(
        &mut self,
        view: QaryView<'_, F>,
        select_k: usize,
    ) -> usize {
        self.ingest_fields(view);
        self.order_ready = false;

        let p_eff = select_k.min(self.erasable_count);
        if p_eff == 0 {
            return 0;
        }

        if select_k <= 16 {
            let count = select_top_small(
                self.has_singleton,
                &self.singleton,
                self.margin.iter().map(|&m| {
                    debug_assert!(m.is_finite() && !m.is_sign_negative());
                    u64::from(m.to_bits())
                }),
                select_k,
                &mut self.asc_order,
            );
            debug_assert_eq!(count, p_eff);
            return count;
        }

        let erasable = if !self.has_singleton {
            for (slot, i) in self.asc_order.iter_mut().zip(0..self.len) {
                *slot = i;
            }
            self.len
        } else {
            let mut count = 0usize;
            for (i, &is_sing) in self.singleton.iter().enumerate() {
                if !is_sing {
                    self.asc_order[count] = i;
                    count += 1;
                }
            }
            count
        };
        debug_assert_eq!(erasable, self.erasable_count);

        let margin = &self.margin;
        partition_and_sort_prefix(&mut self.asc_order[..erasable], p_eff, |&a, &b| {
            margin[a].total_cmp(&margin[b]).then_with(|| a.cmp(&b))
        });
        p_eff
    }

    /// Ensure `asc_order` holds all coordinates sorted ascending by
    /// `(singleton, margin, index)`.
    pub(crate) fn ensure_full_order(&mut self) {
        if self.order_ready {
            return;
        }
        for (slot, i) in self.asc_order.iter_mut().zip(0..self.len) {
            *slot = i;
        }
        let margin = &self.margin;
        if !self.has_singleton {
            self.asc_order
                .sort_unstable_by(|&a, &b| margin[a].total_cmp(&margin[b]).then_with(|| a.cmp(&b)));
            debug_assert_eq!(self.erasable_count, self.len);
        } else {
            let singleton = &self.singleton;
            self.asc_order.sort_unstable_by(|&a, &b| {
                singleton[a]
                    .cmp(&singleton[b])
                    .then_with(|| margin[a].total_cmp(&margin[b]))
                    .then_with(|| a.cmp(&b))
            });
            debug_assert_eq!(
                self.erasable_count,
                self.asc_order.partition_point(|&i| !self.singleton[i])
            );
        }
        self.order_ready = true;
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
        debug_assert!(self.order_ready);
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

    fn verify_partial_matches_ingest<L: Llr>(obs: &[L], ks: &[usize]) {
        let n = obs.len();
        let mut full = BinaryObsCache::new::<L>(n).unwrap();
        full.ingest(obs);
        assert!(full.order_ready);

        let mut part = BinaryObsCache::new::<L>(n).unwrap();
        for &k in ks {
            let mut selected = alloc::vec![usize::MAX; k];
            let p_eff = part.ingest_partial(obs, k, &mut selected);
            assert_eq!(p_eff, k.min(full.erasable_count));
            assert!(!part.order_ready);
            assert_eq!(part.hard, full.hard);
            assert_eq!(part.hard_elem, full.hard_elem);
            assert_eq!(part.known, full.known);
            assert_eq!(part.has_known, full.has_known);
            assert_eq!(part.erasable_count, full.erasable_count);
            assert_eq!(&selected[..p_eff], &full.asc_order[..p_eff]);

            part.ensure_full_order();
            assert!(part.order_ready);
            assert_eq!(part.asc_order, full.asc_order);

            // Second call hits the order_ready fast-return path.
            part.ensure_full_order();
            assert_eq!(part.asc_order, full.asc_order);
        }
    }

    #[test]
    fn ingest_partial_matches_ingest_for_zero_small_and_large_k() {
        let ks = [0, 1, 4, 16, 17, 24, 40, 48];

        // i8 without knowns: ties, signs, and noncanonical i8::MIN.
        let obs_i8_fin: [i8; 40] = core::array::from_fn(|i| match i % 7 {
            0 => i8::MIN,
            1 => -5,
            2 => 5,
            3 => 0,
            4 => -1,
            5 => 1,
            _ => i8::try_from(i % 20).unwrap() - 10,
        });
        verify_partial_matches_ingest(&obs_i8_fin, &ks);

        // i8 with knowns (both partial knowns and all-known).
        let inf_i8 = <i8 as Llr>::INFINITY;
        let mut obs_i8_known = obs_i8_fin;
        obs_i8_known[0] = inf_i8;
        obs_i8_known[7] = -inf_i8;
        obs_i8_known[19] = inf_i8;
        obs_i8_known[35] = -inf_i8;
        verify_partial_matches_ingest(&obs_i8_known, &ks);

        let mut obs_i8_few_erasable = [inf_i8; 40];
        obs_i8_few_erasable[3] = 2;
        obs_i8_few_erasable[18] = -2;
        obs_i8_few_erasable[39] = 1;
        verify_partial_matches_ingest(&obs_i8_few_erasable, &ks);
        verify_partial_matches_ingest(&[-inf_i8; 40], &ks);

        // i16 with and without knowns.
        let inf_i16 = <i16 as Llr>::INFINITY;
        let mut obs_i16: [i16; 40] = core::array::from_fn(|i| match i % 5 {
            0 => i16::MIN,
            1 => -300,
            2 => 300,
            3 => 0,
            _ => i16::try_from((i * 17) % 1000).unwrap() - 500,
        });
        verify_partial_matches_ingest(&obs_i16, &ks);
        obs_i16[2] = inf_i16;
        obs_i16[33] = -inf_i16;
        verify_partial_matches_ingest(&obs_i16, &ks);

        // f32 without and with knowns, including -0.0, +0.0, NaN, subnormals, clamped finite.
        let sub_min = f32::from_bits(1);
        let sub_two = f32::from_bits(2);
        let mut obs_f32: [f32; 40] = core::array::from_fn(|i| match i % 8 {
            0 => -0.0,
            1 => 0.0,
            2 => f32::NAN,
            3 => sub_min,
            4 => -sub_min,
            5 => sub_two,
            6 => -(<f32 as Llr>::MAX * 2.0),
            _ => {
                let mag = 0.25 * f32::from(u8::try_from(i % 9).unwrap());
                if i % 2 == 0 { mag } else { -mag }
            }
        });
        verify_partial_matches_ingest(&obs_f32, &ks);

        obs_f32[1] = f32::INFINITY;
        obs_f32[16] = f32::NEG_INFINITY;
        obs_f32[38] = f32::INFINITY;
        verify_partial_matches_ingest(&obs_f32, &ks);

        // Empty cache edge case.
        verify_partial_matches_ingest::<f32>(&[], &[0, 4, 20]);
    }

    #[test]
    fn score_candidate_and_certifies_ml_cover_chunks_tail_and_known() {
        let n = 37usize;
        let inf_i16 = <i16 as Llr>::INFINITY;

        // Integer i16 without knowns.
        let obs_fin: alloc::vec::Vec<i16> = (0..n)
            .map(|i| i16::try_from((i % 7) + 1).unwrap() * if i % 2 == 0 { 10 } else { -10 })
            .collect();
        let mut cache = BinaryObsCache::new::<i16>(n).unwrap();
        let mut sel = alloc::vec![0usize; 6];
        let _ = cache.ingest_partial(&obs_fin, 6, &mut sel);
        cache.ensure_full_order();

        let hard_word = cache.hard_elem.clone();
        assert_eq!(
            cache.score_candidate(&hard_word),
            Some(InternalCost::Int(0))
        );
        assert!(cache.certifies_ml(&hard_word, InternalCost::Int(0), 5));

        let mut cand = hard_word.clone();
        cand[3] = Elem::<Gf1>::from_raw(cand[3].to_raw() ^ 1);
        cand[20] = Elem::<Gf1>::from_raw(cand[20].to_raw() ^ 1);
        cand[35] = Elem::<Gf1>::from_raw(cand[35].to_raw() ^ 1);
        let expected_int = cache.mag_int[3] + cache.mag_int[20] + cache.mag_int[35];
        let score = cache.score_candidate(&cand).unwrap();
        assert_eq!(score, InternalCost::Int(expected_int));
        assert!(!cache.certifies_ml(&cand, score, 3));
        assert!(!cache.certifies_ml(&cand, score, 4));
        assert!(!cache.certifies_ml(&cand, score, 10));
        assert!(cache.certifies_ml(&cand, score, 12));

        // Integer i16 with knowns in chunk 0, chunk 1, and tail.
        let mut obs_known = obs_fin;
        obs_known[2] = inf_i16;
        obs_known[18] = -inf_i16;
        obs_known[34] = inf_i16;
        let _ = cache.ingest_partial(&obs_known, 4, &mut sel);
        cache.ensure_full_order();

        let mut cand_ok = cache.hard_elem.clone();
        cand_ok[5] = Elem::<Gf1>::from_raw(cand_ok[5].to_raw() ^ 1);
        cand_ok[36] = Elem::<Gf1>::from_raw(cand_ok[36].to_raw() ^ 1);
        let ok_score = cache.score_candidate(&cand_ok).unwrap();
        assert_eq!(
            ok_score,
            InternalCost::Int(cache.mag_int[5] + cache.mag_int[36])
        );
        assert!(!cache.certifies_ml(&cand_ok, ok_score, 3));
        assert!(cache.certifies_ml(&cand_ok, ok_score, 12));
        // Hits known coordinate in asc_order when checking ML certificate.
        assert!(cache.certifies_ml(&cand_ok, ok_score, 36));

        let mut bad_chunk = cache.hard_elem.clone();
        bad_chunk[2] = Elem::<Gf1>::from_raw(bad_chunk[2].to_raw() ^ 1);
        assert_eq!(cache.score_candidate(&bad_chunk), None);

        let mut bad_tail = cache.hard_elem.clone();
        bad_tail[34] = Elem::<Gf1>::from_raw(bad_tail[34].to_raw() ^ 1);
        assert_eq!(cache.score_candidate(&bad_tail), None);

        // Float f32 with knowns and mismatches in chunk and tail.
        let mut obs_f32: alloc::vec::Vec<f32> = (0..n)
            .map(|i| {
                let m = f32::from(u8::try_from((i % 5) + 1).unwrap()) * 0.5;
                if i % 2 == 0 { m } else { -m }
            })
            .collect();
        obs_f32[1] = f32::INFINITY;
        obs_f32[33] = f32::NEG_INFINITY;
        let mut fcache = BinaryObsCache::new::<f32>(n).unwrap();
        let _ = fcache.ingest_partial(&obs_f32, 4, &mut sel);
        fcache.ensure_full_order();

        let mut f_ok = fcache.hard_elem.clone();
        f_ok[4] = Elem::<Gf1>::from_raw(f_ok[4].to_raw() ^ 1);
        f_ok[36] = Elem::<Gf1>::from_raw(f_ok[36].to_raw() ^ 1);
        let f_score = fcache.score_candidate(&f_ok).unwrap();
        assert!(!fcache.certifies_ml(&f_ok, f_score, 3));
        assert!(fcache.certifies_ml(&f_ok, f_score, 10));
        assert!(fcache.certifies_ml(&f_ok, f_score, 36));

        let mut f_bad_chunk = fcache.hard_elem.clone();
        f_bad_chunk[1] = Elem::<Gf1>::from_raw(f_bad_chunk[1].to_raw() ^ 1);
        assert_eq!(fcache.score_candidate(&f_bad_chunk), None);

        let mut f_bad_tail = fcache.hard_elem.clone();
        f_bad_tail[33] = Elem::<Gf1>::from_raw(f_bad_tail[33].to_raw() ^ 1);
        assert_eq!(fcache.score_candidate(&f_bad_tail), None);
    }

    #[test]
    fn dyadic_sub_exact_and_f64_slack_and_qary_ingest_partial() {
        use fgf::FiniteField;
        use fgf::binary::Polynomial;
        use softmetric::qary::QarySlab;
        type Gf4 = FiniteField<2, 2, Polynomial<0x7>>;

        // Multi-limb borrow in sub_exact.
        let mut a = DyadicSum::ZERO;
        a.add_f32(2.0f32.powi(100));
        let mut b = DyadicSum::ZERO;
        b.add_f32(1.0);
        b.add_f32(2.0f32.powi(-54));
        let mut sum = a;
        sum.add_assign(&b);
        assert_eq!(sum.sub_exact(&b), a);
        assert_eq!(sum.sub_exact(&a), b);
        assert_eq!(a.sub_exact(&a), DyadicSum::ZERO);
        assert!(f64_sum_slack(0) > 0.0);
        assert!(f64_sum_slack(64) > f64_sum_slack(1));

        // QaryObsCache::ingest_partial_prefix matches ingest across k = 0, small, large,
        // with and without singletons, and ensure_full_order is idempotent.
        let n = 24usize;
        let mut slab_fin = QarySlab::<Gf4>::uniform(n).unwrap();
        for i in 0..n {
            let m = 0.25 * f32::from(u8::try_from((i * 5) % 9).unwrap());
            let mut row = [-m - 1.0, -m - 1.0, -m - 1.0, -m - 1.0];
            row[i % 4] = 0.0;
            row[(i + 1) % 4] = -m;
            slab_fin
                .as_view_mut()
                .set_row_log_likelihoods(i, &row)
                .unwrap();
        }
        let mut slab_sing = QarySlab::<Gf4>::uniform(n).unwrap();
        for i in 0..n {
            let m = 0.25 * f32::from(u8::try_from((i * 5) % 9).unwrap());
            let mut row = [-m - 1.0, -m - 1.0, -m - 1.0, -m - 1.0];
            row[i % 4] = 0.0;
            row[(i + 1) % 4] = -m;
            slab_sing
                .as_view_mut()
                .set_row_log_likelihoods(i, &row)
                .unwrap();
        }
        let e0 = Elem::<Gf4>::ZERO;
        slab_sing.as_view_mut().set_row_certain(0, e0);
        slab_sing.as_view_mut().set_row_certain(10, e0);
        slab_sing.as_view_mut().set_row_certain(23, e0);

        for slab in [&slab_fin, &slab_sing] {
            let view = slab.as_view();
            let mut full = QaryObsCache::<Gf4>::new(n).unwrap();
            full.ingest(view);
            assert!(full.order_ready);

            let mut part = QaryObsCache::<Gf4>::new(n).unwrap();
            for k in [0usize, 1, 4, 16, 17, 22, 24, 30] {
                let p_eff = part.ingest_partial_prefix(view, k);
                assert_eq!(p_eff, k.min(full.erasable_count));
                assert!(!part.order_ready);
                assert_eq!(part.hard, full.hard);
                assert_eq!(part.singleton, full.singleton);
                assert_eq!(part.has_singleton, full.has_singleton);
                assert_eq!(part.erasable_count, full.erasable_count);
                assert_eq!(&part.asc_order[..p_eff], &full.asc_order[..p_eff]);

                part.ensure_full_order();
                assert!(part.order_ready);
                assert_eq!(part.asc_order, full.asc_order);
                // Second call hits order_ready fast return.
                part.ensure_full_order();
                assert_eq!(part.asc_order, full.asc_order);
            }
        }
    }
}
