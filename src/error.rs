//! Concrete engine errors and generic inner-decoder error propagation.

use core::fmt;

/// Error returned by `reliability-engine` preparation or decoding operations.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A checked workspace geometry or score bound exceeds representable capacity.
    GeometryOverflow {
        /// Primary dimension or coordinate count.
        rows: usize,
        /// Secondary dimension or per-coordinate bound.
        cols: usize,
    },
    /// Fallible workspace reservation failed.
    ReserveFailed {
        /// Byte count requested for allocation.
        bytes: usize,
    },
    /// Lower code or matrix preparation failed.
    Code(linear_code::error::CodeError),
    /// Hard known-symbol constraints are globally inconsistent with the code.
    EmptySupport {
        /// Coordinate index where the hard support contradiction was observed.
        coordinate: usize,
    },
    /// The completed bounded search produced no acceptable supported candidate.
    NoCandidate,
    /// The search stopped at its configured or representable trial budget before completion.
    BudgetExhausted {
        /// Number of hard-decoder or OSD trials attempted before stopping.
        attempted: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GeometryOverflow { rows, cols } => {
                write!(
                    f,
                    "decoder geometry {rows}x{cols} overflows usize/u64 capacity"
                )
            }
            Self::ReserveFailed { bytes } => {
                write!(f, "failed to reserve {bytes} bytes for decoder workspace")
            }
            Self::Code(err) => write!(f, "code preparation error: {err}"),
            Self::EmptySupport { coordinate } => {
                write!(
                    f,
                    "hard support constraints are infeasible at coordinate {coordinate}"
                )
            }
            Self::NoCandidate => {
                write!(
                    f,
                    "reliability search produced no acceptable supported candidate"
                )
            }
            Self::BudgetExhausted { attempted } => {
                write!(
                    f,
                    "trial budget exhausted after {attempted} attempted trials"
                )
            }
        }
    }
}

impl core::error::Error for Error {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Code(err) => Some(err),
            _ => None,
        }
    }
}

impl From<linear_code::error::CodeError> for Error {
    #[inline]
    fn from(err: linear_code::error::CodeError) -> Self {
        Self::Code(err)
    }
}

impl From<gfm::CapacityError> for Error {
    #[inline]
    fn from(err: gfm::CapacityError) -> Self {
        Self::Code(linear_code::error::CodeError::from(err))
    }
}

/// Combined outcome error for generic decoders wrapping a [`linear_code::decode::UniqueDecoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError<E> {
    /// Engine-level search, support, budget, or workspace error.
    Engine(Error),
    /// Workspace preparation error or fatal error returned by the wrapped hard decoder.
    Inner(E),
}

impl<E: fmt::Display> fmt::Display for DecodeError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine(err) => write!(f, "{err}"),
            Self::Inner(err) => write!(f, "inner decoder error: {err}"),
        }
    }
}

impl<E: core::error::Error + 'static> core::error::Error for DecodeError<E> {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Engine(err) => Some(err),
            Self::Inner(err) => Some(err),
        }
    }
}

impl<E> From<Error> for DecodeError<E> {
    #[inline]
    fn from(err: Error) -> Self {
        Self::Engine(err)
    }
}
