//! Configuration types for binary and q-ary Chase soft-decision decoders.

use crate::search::Limits;
use core::num::NonZeroUsize;

/// Prefix-weight schedule over the least-reliable coordinates in binary Chase decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixStep {
    /// Test prefixes of length `0, 1, 2, ..., p_eff`.
    All,
    /// Test even-length prefixes `0, 2, 4, ...` up to `p_eff`.
    Even,
    /// Test prefix `0` followed by odd-length prefixes `1, 3, 5, ...` up to `p_eff`.
    Odd,
}

/// Perturbation pattern over the least-reliable erasable coordinates in binary Chase decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pattern {
    /// Exhaust all `2^p_eff` bit subsets over up to `positions` least-reliable coordinates
    /// in binary-reflected Gray-code order.
    AllSubsets {
        /// Maximum number of least-reliable non-frozen coordinates to perturb.
        positions: usize,
    },
    /// Test increasing prefixes of the least-reliable coordinates according to `step`.
    Prefixes {
        /// Maximum number of least-reliable non-frozen coordinates to perturb.
        positions: usize,
        /// Step schedule for selecting prefix lengths.
        step: PrefixStep,
    },
}

impl Pattern {
    /// Returns the configured maximum number of least-reliable coordinates to perturb.
    #[inline]
    #[must_use]
    pub const fn positions(&self) -> usize {
        match *self {
            Self::AllSubsets { positions } | Self::Prefixes { positions, .. } => positions,
        }
    }
}

/// Configuration for [`crate::chase::BinaryDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryConfig {
    /// Perturbation pattern over the least-reliable erasable coordinates.
    pub pattern: Pattern,
    /// Shared trial-budget and minimum-distance optimality bounds.
    pub limits: Limits,
}

impl BinaryConfig {
    /// Configure Chase-II decoding over all subsets of up to `positions`
    /// least-reliable non-frozen coordinates, with unbounded [`Limits`].
    #[inline]
    #[must_use]
    pub const fn chase_ii(positions: usize) -> Self {
        Self {
            pattern: Pattern::AllSubsets { positions },
            limits: Limits::unbounded(),
        }
    }

    /// Configure prefix-flipping Chase decoding over up to `positions`
    /// least-reliable non-frozen coordinates using `step`, with unbounded [`Limits`].
    #[inline]
    #[must_use]
    pub const fn prefixes(positions: usize, step: PrefixStep) -> Self {
        Self {
            pattern: Pattern::Prefixes { positions, step },
            limits: Limits::unbounded(),
        }
    }

    /// Replace the search [`Limits`] on this configuration.
    #[inline]
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

/// Configuration for [`crate::chase::QaryDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QaryConfig {
    /// Maximum number of least-reliable non-singleton coordinates to perturb.
    pub positions: usize,
    /// Maximum number of top-ranked symbols retained per perturbed coordinate (`>= 2`).
    pub retained_symbols: NonZeroUsize,
    /// Shared trial-budget and minimum-distance optimality bounds.
    pub limits: Limits,
}

impl QaryConfig {
    /// Configure q-ary Chase decoding over up to `positions` least-reliable
    /// non-singleton coordinates, retaining up to `retained_symbols` candidates
    /// per coordinate, with unbounded [`Limits`].
    #[inline]
    #[must_use]
    pub const fn new(positions: usize, retained_symbols: NonZeroUsize) -> Self {
        Self {
            positions,
            retained_symbols,
            limits: Limits::unbounded(),
        }
    }

    /// Replace the search [`Limits`] on this configuration.
    #[inline]
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_constructors_and_limits() {
        let limits = Limits::unbounded()
            .with_max_trials(NonZeroUsize::new(16).unwrap())
            .with_min_distance(NonZeroUsize::new(3).unwrap());

        let c2 = BinaryConfig::chase_ii(5).with_limits(limits);
        assert_eq!(c2.pattern, Pattern::AllSubsets { positions: 5 });
        assert_eq!(c2.pattern.positions(), 5);
        assert_eq!(c2.limits, limits);

        let cp = BinaryConfig::prefixes(7, PrefixStep::Odd);
        assert_eq!(
            cp.pattern,
            Pattern::Prefixes {
                positions: 7,
                step: PrefixStep::Odd,
            }
        );
        assert_eq!(cp.pattern.positions(), 7);
        assert_eq!(cp.limits, Limits::unbounded());

        let eta = NonZeroUsize::new(4).unwrap();
        let qc = QaryConfig::new(3, eta).with_limits(limits);
        assert_eq!(qc.positions, 3);
        assert_eq!(qc.retained_symbols, eta);
        assert_eq!(qc.limits, limits);
    }
}
