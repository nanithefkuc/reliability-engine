//! Configuration types and duplicate-free erasure-count schedules for GMD decoding.

use crate::search::Limits;
use core::num::NonZeroUsize;

/// Sequence of erasure counts attempted across GMD hard-decoder trials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    /// Standard GMD erasure-count schedule matched to the parity of `min_distance - 1`.
    ///
    /// For odd `d`, emits `0, 2, 4, ...` up to `cap = (d - 1).min(erasable)`.
    /// For even `d`, optionally emits `0` when `include_zero` is `true`, then
    /// `1, 3, 5, ...` up to `cap`. In both parities, if `cap` was not already
    /// emitted by the nominal progression, `cap` is appended once at the end.
    ParityMatched {
        /// Proven lower bound `1 <= d <= n` on the code's minimum Hamming distance.
        min_distance: NonZeroUsize,
        /// When `min_distance` is even, include an initial `0`-erasure trial before `1, 3, ...`.
        include_zero: bool,
    },
    /// Consecutive erasure-count schedule `0, 1, ..., min(max_erasures, erasable)`.
    Consecutive {
        /// Upper bound on erased coordinates per trial (`0 <= max_erasures <= n`).
        max_erasures: usize,
    },
}

/// Candidate acceptance and early-termination criterion for GMD decoding.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Decision {
    /// Select the supported codeword with minimum exact likelihood discrepancy.
    ///
    /// Stops early with [`crate::search::Termination::CertifiedMl`] when a
    /// distance-based optimality certificate holds.
    #[default]
    Likelihood,
    /// Accept the first supported codeword satisfying Forney's clipped
    /// generalized-distance uniqueness criterion (`d_G < d`).
    ///
    /// Requires [`Schedule::ParityMatched`] and a finite positive `threshold`.
    Forney {
        /// Positive finite reliability clipping threshold `theta`.
        threshold: f32,
    },
}

/// Complete GMD decoder configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// Erasure-count trial schedule.
    pub schedule: Schedule,
    /// Candidate acceptance and termination rule.
    pub decision: Decision,
    /// Trial budget and optional minimum-distance certificate bounds.
    pub limits: Limits,
}

impl Config {
    /// Construct a GMD configuration with the given [`Schedule`],
    /// [`Decision::Likelihood`], and [`Limits::unbounded`].
    #[inline]
    #[must_use]
    pub const fn new(schedule: Schedule) -> Self {
        Self {
            schedule,
            decision: Decision::Likelihood,
            limits: Limits::unbounded(),
        }
    }

    /// Override the candidate [`Decision`] rule.
    #[inline]
    #[must_use]
    pub const fn with_decision(mut self, decision: Decision) -> Self {
        self.decision = decision;
        self
    }

    /// Override the search [`Limits`].
    #[inline]
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

/// Duplicate-free iterator emitting the erasure counts for a GMD run.
#[derive(Debug, Clone, Copy)]
pub(super) struct ErasureSchedule {
    cap: usize,
    next: Option<usize>,
    step: usize,
    include_zero_pending: bool,
    last_emitted: Option<usize>,
    cap_fallback_pending: bool,
}

impl ErasureSchedule {
    pub(super) fn new(schedule: Schedule, erasable_count: usize) -> Self {
        match schedule {
            Schedule::ParityMatched {
                min_distance,
                include_zero,
            } => {
                let d = min_distance.get();
                let cap = (d - 1).min(erasable_count);
                if d.is_multiple_of(2) {
                    Self {
                        cap,
                        next: Some(1),
                        step: 2,
                        include_zero_pending: include_zero,
                        last_emitted: None,
                        cap_fallback_pending: true,
                    }
                } else {
                    Self {
                        cap,
                        next: Some(0),
                        step: 2,
                        include_zero_pending: false,
                        last_emitted: None,
                        cap_fallback_pending: true,
                    }
                }
            }
            Schedule::Consecutive { max_erasures } => Self {
                cap: max_erasures.min(erasable_count),
                next: Some(0),
                step: 1,
                include_zero_pending: false,
                last_emitted: None,
                cap_fallback_pending: false,
            },
        }
    }
}

impl Iterator for ErasureSchedule {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.include_zero_pending {
            self.include_zero_pending = false;
            self.last_emitted = Some(0);
            return Some(0);
        }
        match self.next {
            Some(cur) if cur <= self.cap => {
                self.next = cur.checked_add(self.step);
                self.last_emitted = Some(cur);
                return Some(cur);
            }
            _ => {
                self.next = None;
            }
        }
        if self.cap_fallback_pending {
            self.cap_fallback_pending = false;
            if self.last_emitted != Some(self.cap) {
                self.last_emitted = Some(self.cap);
                return Some(self.cap);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn nz(v: usize) -> NonZeroUsize {
        NonZeroUsize::new(v).expect("non-zero")
    }

    fn pm(d: usize, include_zero: bool, erasable: usize) -> Vec<usize> {
        ErasureSchedule::new(
            Schedule::ParityMatched {
                min_distance: nz(d),
                include_zero,
            },
            erasable,
        )
        .collect()
    }

    fn consec(max_erasures: usize, erasable: usize) -> Vec<usize> {
        ErasureSchedule::new(Schedule::Consecutive { max_erasures }, erasable).collect()
    }

    #[test]
    fn parity_matched_preserves_cap_without_duplicates() {
        assert_eq!(pm(1, false, 0), vec![0]);
        assert_eq!(pm(1, true, 5), vec![0]);

        assert_eq!(pm(2, false, 0), vec![0]);
        assert_eq!(pm(2, false, 1), vec![1]);
        assert_eq!(pm(2, false, 4), vec![1]);

        assert_eq!(pm(2, true, 0), vec![0]);
        assert_eq!(pm(2, true, 3), vec![0, 1]);

        assert_eq!(pm(4, false, 2), vec![1, 2]);
        assert_eq!(pm(4, false, 5), vec![1, 3]);

        assert_eq!(pm(4, true, 0), vec![0]);
        assert_eq!(pm(4, true, 2), vec![0, 1, 2]);

        assert_eq!(pm(5, false, 0), vec![0]);
        assert_eq!(pm(5, false, 3), vec![0, 2, 3]);
        assert_eq!(pm(5, false, 6), vec![0, 2, 4]);
    }

    #[test]
    fn consecutive_schedule_and_config_builders() {
        assert_eq!(consec(0, 4), vec![0]);
        assert_eq!(consec(3, 2), vec![0, 1, 2]);
        assert_eq!(consec(3, 5), vec![0, 1, 2, 3]);

        let sched = Schedule::Consecutive { max_erasures: 2 };
        let limits = Limits::unbounded().with_max_trials(nz(4));
        let cfg = Config::new(sched)
            .with_decision(Decision::Forney { threshold: 1.5 })
            .with_limits(limits);
        assert_eq!(cfg.schedule, sched);
        assert_eq!(cfg.decision, Decision::Forney { threshold: 1.5 });
        assert_eq!(cfg.limits, limits);
        assert_eq!(Decision::default(), Decision::Likelihood);
    }
}
