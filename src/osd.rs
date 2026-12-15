//! Binary Ordered Statistics Decoding (OSD).
//!
//! This module provides [`Decoder`], [`Config`], [`Workspace`], and [`Report`]
//! for binary linear codes over [`linear_code::code::Gf1`].
//!
//! For a code of length `n` and dimension `k` (`0 < k < n`), [`Decoder`] stores
//! an independent row basis on the smaller-rank side (`k <= n - k` generator
//! side, `n - k < k` parity-check duality side), reuses a preallocated
//! [`gfm::dense::Ple`] elimination buffer over `GF(2^8)` to construct the
//! Most Reliable Basis (MRB) per observation without heap allocation, enforces
//! exact hard support constraints (`±INFINITY`), and runs iterative
//! branch-and-bound reprocessing up to [`Config::order`] using exact integer or
//! dyadic discrepancy scoring.

mod batch;
mod config;
mod mrb;
mod plan;
mod search;
mod workspace;

pub use config::Config;
pub use plan::Decoder;
pub use workspace::{Report, Workspace};

#[allow(unused_imports)]
pub(crate) use mrb::{MrbSnapshot, OsdRoute};
#[allow(unused_imports)]
pub(crate) use search::decode_bits_ple_oracle;
