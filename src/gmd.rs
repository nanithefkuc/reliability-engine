//! Binary and q-ary Generalized Minimum Distance (GMD) soft-decision decoding.
//!
//! [`Decoder`] wraps any [`linear_code::decode::UniqueDecoder`] and runs a
//! reliability-ordered sequence of bounded-distance errors-and-erasures trials
//! over the least-reliable coordinates:
//!
//! - [`Schedule::ParityMatched`] erases coordinates matching the parity of
//!   `min_distance - 1` (with an optional `0`-erasure trial for even distance)
//!   and always preserves the capped maximum erasure count `min(d - 1, erasable)`.
//! - [`Schedule::Consecutive`] erases `0, 1, ..., min(max_erasures, erasable)`
//!   coordinates.
//! - [`Decision::Likelihood`] selects the supported codeword with minimum exact
//!   discrepancy and stops early when a proven minimum-distance certificate
//!   holds.
//! - [`Decision::Forney`] applies Forney's clipped generalized-distance criterion
//!   (`d_G < d`) after verifying full coordinate support, returning immediately
//!   when certified.

mod binary;
mod config;
mod qary;

pub use binary::{BinaryWorkspace, Decoder, Report};
pub use config::{Config, Decision, Schedule};
pub use qary::QaryWorkspace;
