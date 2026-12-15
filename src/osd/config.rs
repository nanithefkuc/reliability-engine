//! Configuration for binary Ordered Statistics Decoding (OSD).

use crate::search::Limits;

/// Configuration for [`super::Decoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Config {
    /// Maximum number of finite MRB bit flips searched (`0 <= order <= k`).
    pub order: usize,
    /// Trial-budget and minimum-distance certificate bounds.
    pub limits: Limits,
}

impl Config {
    /// Construct an unbounded OSD configuration at reprocessing `order`.
    #[inline]
    #[must_use]
    pub const fn new(order: usize) -> Self {
        Self {
            order,
            limits: Limits::unbounded(),
        }
    }

    /// Attach trial-budget and minimum-distance bounds to this configuration.
    #[inline]
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}
