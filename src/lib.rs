//! Reliability-ordered soft-decision decoding engines over linear codes.
//!
//! `reliability-engine` solves reliability-ordered candidate generation and
//! selection over finite-field linear codes using likelihood inputs from
//! `softmetric` and structural code/matrix contracts from `linear-code` and
//! `gfm`:
//!
//! - [`error`] — concrete engine error [`error::Error`] and generic wrapper [`error::DecodeError`].
//! - [`search`] — shared search bounds, trial error disposition, exact reporting scores, and termination outcomes.
//! - [`chase`] — binary and q-ary Chase decoding over any [`linear_code::decode::UniqueDecoder`].
//! - [`gmd`] — binary and q-ary Generalized Minimum Distance (GMD) decoding with likelihood and certified Forney decision rules.
//! - [`osd`] — binary Ordered Statistics Decoding (OSD) with reusable allocation-free MRB elimination and branch-and-bound pruning.

#![cfg_attr(docsrs, feature(doc_cfg))]
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

mod alloc_util;
mod metric;

pub mod chase;
pub mod error;
pub mod gmd;
#[cfg(feature = "internals")]
#[cfg_attr(docsrs, doc(cfg(feature = "internals")))]
pub mod internals;
pub mod osd;
pub mod search;
