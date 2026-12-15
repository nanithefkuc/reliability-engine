//! Binary and q-ary Chase soft-decision decoding over bounded-distance decoders.
//!
//! This module adapts any [`linear_code::decode::UniqueDecoder`] into a
//! soft-decision decoder by generating reliability-ordered test perturbations
//! over the least-reliable erasable coordinates, evaluating the wrapped hard
//! decoder, and selecting the supported codeword with minimum exact likelihood
//! discrepancy against the original observation.
//!
//! - [`BinaryDecoder`], [`BinaryWorkspace`], [`BinaryConfig`], [`Pattern`], and
//!   [`PrefixStep`] implement binary Chase decoding over [`linear_code::code::Gf1`].
//! - [`QaryDecoder`], [`QaryWorkspace`], and [`QaryConfig`] implement q-ary
//!   Chase decoding over any finite field using a mixed-radix odometer over the
//!   highest-likelihood retained symbols per selected coordinate.
//! - [`Report`] summarizes trial counts, exact winning discrepancy, winning
//!   perturbation weight, and termination outcome.

mod binary;
mod config;
mod qary;

pub use binary::{BinaryDecoder, BinaryWorkspace, Report};
pub use config::{BinaryConfig, Pattern, PrefixStep, QaryConfig};
pub use qary::{QaryDecoder, QaryWorkspace};
