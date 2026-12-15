//! Shared search bounds, inner-decoder disposition, scores, and termination outcomes.

use core::num::NonZeroUsize;

/// Classification of an error returned by a wrapped hard decoder trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrialDisposition {
    /// Ordinary undecodable test pattern or insufficient erasure trial; continue searching.
    Miss,
    /// Fatal structural, numerical, or allocation failure; abort search immediately.
    Fatal,
}

/// Reason a reliability-ordered decoding run finished successfully.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Termination {
    /// Exhausted the configured search space without triggering an early optimality certificate.
    SearchComplete,
    /// Proven globally maximum-likelihood optimal under the code's support constraints.
    CertifiedMl,
    /// Certified unique under Forney's clipped generalized-distance criterion (`d_G < d`).
    CertifiedForney,
}

/// Exact reported likelihood discrepancy of a winning codeword.
///
/// Internal search decisions and optimality comparisons use exact integer or
/// exact dyadic sums directly rather than rounded `f64` comparisons; `Score`
/// intentionally does not implement `PartialOrd` because two distinct exact
/// `f32` sums may round to the same `f64` value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Score {
    /// Exact integer discrepancy in fixed-point LLR representation units (`i8`, `i16`).
    Integer(u64),
    /// Exact dyadic discrepancy rounded to nearest-even `f64` (`f32`, q-ary).
    Real(f64),
}

impl Score {
    /// Convert the reported score to `f64`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub const fn as_f64(&self) -> f64 {
        match *self {
            Self::Integer(v) => v as f64,
            Self::Real(v) => v,
        }
    }

    /// Returns `true` iff the discrepancy is exact zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        match *self {
            Self::Integer(v) => v == 0,
            Self::Real(v) => v == 0.0,
        }
    }
}

/// Shared trial-budget and distance-certificate bounds for reliability search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Limits {
    /// Optional cap on attempted trials before returning [`crate::error::Error::BudgetExhausted`].
    pub max_trials: Option<NonZeroUsize>,
    /// Optional proven lower bound `1 <= d <= n` on the code's minimum Hamming distance.
    pub min_distance: Option<NonZeroUsize>,
}

impl Limits {
    /// Construct unbounded limits with no trial cap and no minimum-distance certificate.
    #[inline]
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_trials: None,
            min_distance: None,
        }
    }

    /// Set a hard trial cap `max_trials`.
    #[inline]
    #[must_use]
    pub const fn with_max_trials(mut self, max_trials: NonZeroUsize) -> Self {
        self.max_trials = Some(max_trials);
        self
    }

    /// Supply a proven lower bound `min_distance` (`1 <= d <= n`) on code minimum distance.
    #[inline]
    #[must_use]
    pub const fn with_min_distance(mut self, min_distance: NonZeroUsize) -> Self {
        self.min_distance = Some(min_distance);
        self
    }
}

/// Validate `min_distance` against code length `n`:
/// - `n == 0` requires `None`
/// - `n > 0` requires `1 <= d <= n`
#[track_caller]
pub(crate) fn validate_min_distance(
    context: &str,
    min_distance: Option<NonZeroUsize>,
    length: usize,
) {
    if let Some(d) = min_distance {
        assert!(
            length > 0 && d.get() <= length,
            "{context}: min_distance {} invalid for code length {length}",
            d.get()
        );
    }
}

/// Validate and check the trial budget right before attempting the next trial.
#[inline]
pub(crate) fn check_trial_budget(
    attempted: usize,
    max_trials: Option<NonZeroUsize>,
) -> Result<(), crate::error::Error> {
    let cap = max_trials.map_or(usize::MAX, NonZeroUsize::get);
    if attempted >= cap {
        return Err(crate::error::Error::BudgetExhausted { attempted });
    }
    Ok(())
}
