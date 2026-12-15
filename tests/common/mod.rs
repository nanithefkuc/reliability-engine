//! Shared compatible bounded-distance decoder test fixtures built directly
//! on `fgf 4.5.0`, `gfm 2.2.3`, and `linear-code 0.2.0`.
#![allow(dead_code)]

use fgf::binary::Polynomial;
use fgf::{Elem, FieldElem, FiniteField};
use gfm::bits::BitMatrix;
use linear_code::code::{Code, Dimension, Gf1, Symbol};
use linear_code::decode::UniqueDecoder;
use linear_code::matrix::BinaryCode;

pub type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FixtureError {
    Undecodable,
    AllocationFailed,
}

impl core::fmt::Display for FixtureError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Undecodable => write!(f, "no codeword within bounded-distance radius"),
            Self::AllocationFailed => write!(f, "simulated fatal allocation failure"),
        }
    }
}

impl core::error::Error for FixtureError {}

/// Binary linear code with an exact bounded-distance `(2e + s < d)` errors-and-erasures
/// decoder verified against the full codebook (ideal for Hamming(7,4), eHamming(8,4),
/// Golay(24,12), and small repetition / arbitrary linear codes in Chase & GMD tests).
#[derive(Clone, Debug)]
pub struct BinaryBoundedDecoder {
    code: BinaryCode,
    codewords: Vec<Vec<Elem<Gf1>>>,
    min_distance: usize,
    pub fail_allocation: bool,
}

impl BinaryBoundedDecoder {
    pub fn from_generator(generator: BitMatrix) -> Self {
        let code = BinaryCode::from_generator(generator).unwrap();
        let n = code.length();
        let k = code.dimension();
        assert!(k <= 12, "fixture codebook size bounded to k <= 12");
        let gen_mat = code.generator().unwrap();
        let count = 1usize << k;
        let mut codewords = Vec::with_capacity(count);
        let mut min_distance = usize::MAX;
        for m in 0..count {
            let mut cw = vec![Elem::<Gf1>::ZERO; n];
            for row in 0..k {
                if (m >> row) & 1 != 0 {
                    for (col, slot) in cw.iter_mut().enumerate().take(n) {
                        if gen_mat.get(row, col) {
                            *slot = if slot.is_zero() {
                                Elem::<Gf1>::ONE
                            } else {
                                Elem::<Gf1>::ZERO
                            };
                        }
                    }
                }
            }
            if m > 0 {
                let w = cw.iter().filter(|s| !s.is_zero()).count();
                min_distance = min_distance.min(w);
            }
            codewords.push(cw);
        }
        if k == 0 {
            min_distance = usize::MAX;
        }
        Self {
            code,
            codewords,
            min_distance,
            fail_allocation: false,
        }
    }

    pub fn repetition3() -> Self {
        let mut g = BitMatrix::zeros(1, 3).unwrap();
        g.set(0, 0, true);
        g.set(0, 1, true);
        g.set(0, 2, true);
        Self::from_generator(g)
    }

    pub fn hamming7_4() -> Self {
        let mut g = BitMatrix::zeros(4, 7).unwrap();
        // Systematic I_4 | P where P rows are [1,1,0], [1,0,1], [0,1,1], [1,1,1]
        let p = [[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
        for (r, p_row) in p.iter().enumerate() {
            g.set(r, r, true);
            for (c, &bit) in p_row.iter().enumerate() {
                if bit == 1 {
                    g.set(r, 4 + c, true);
                }
            }
        }
        Self::from_generator(g)
    }

    pub fn extended_hamming8_4() -> Self {
        let mut g = BitMatrix::zeros(4, 8).unwrap();
        let p = [[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
        for (r, p_row) in p.iter().enumerate() {
            g.set(r, r, true);
            let mut w = 1;
            for (c, &bit) in p_row.iter().enumerate() {
                if bit == 1 {
                    g.set(r, 4 + c, true);
                    w += 1;
                }
            }
            if w % 2 == 1 {
                g.set(r, 7, true);
            }
        }
        Self::from_generator(g)
    }

    pub fn min_distance(&self) -> usize {
        self.min_distance
    }

    pub fn codewords(&self) -> &[Vec<Elem<Gf1>>] {
        &self.codewords
    }
}

#[derive(Debug, Default)]
pub struct BoundedWorkspace {
    erased_mask: Vec<bool>,
}

impl UniqueDecoder for BinaryBoundedDecoder {
    type Code = BinaryCode;
    type Workspace = BoundedWorkspace;
    type Error = FixtureError;
    type Report = usize;

    fn code(&self) -> &Self::Code {
        &self.code
    }

    fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        if self.fail_allocation {
            return Err(FixtureError::AllocationFailed);
        }
        Ok(BoundedWorkspace {
            erased_mask: vec![false; self.code.length()],
        })
    }

    fn decode_into(
        &self,
        received: &[Symbol<Self::Code>],
        erased: &[usize],
        out: &mut [Symbol<Self::Code>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        let n = self.code.length();
        assert_eq!(received.len(), n);
        assert_eq!(out.len(), n);
        assert_eq!(workspace.erased_mask.len(), n);
        if self.fail_allocation {
            return Err(FixtureError::AllocationFailed);
        }
        workspace.erased_mask.fill(false);
        for &idx in erased {
            assert!(idx < n);
            assert!(!workspace.erased_mask[idx]);
            workspace.erased_mask[idx] = true;
        }
        let s = erased.len();
        if s >= self.min_distance {
            return Err(FixtureError::Undecodable);
        }
        let radius = (self.min_distance - 1 - s) / 2;
        for cw in &self.codewords {
            let mut errors = 0usize;
            for i in 0..n {
                if !workspace.erased_mask[i] && cw[i] != received[i] {
                    errors += 1;
                }
            }
            if errors <= radius {
                out.copy_from_slice(cw);
                return Ok(errors);
            }
        }
        Err(FixtureError::Undecodable)
    }
}

/// Small Reed-Solomon RS(7, 3) over GF(8) (`d = 5`, 512 codewords) implementing
/// `Code`, `Dimension`, `Membership`, `Syndrome`, and exact bounded-distance `UniqueDecoder`.
#[derive(Clone, Debug)]
pub struct Rs7_3Gf8 {
    points: [Elem<Gf8>; 7],
    codewords: Vec<[Elem<Gf8>; 7]>,
    pub fail_fatal: bool,
}

impl Rs7_3Gf8 {
    pub fn new() -> Self {
        let mut points = [Elem::<Gf8>::ZERO; 7];
        for (i, slot) in points.iter_mut().enumerate() {
            *slot = Elem::<Gf8>::from_index((i + 1) as u128).unwrap();
        }
        let mut codewords = Vec::with_capacity(512);
        for c0 in 0..8u128 {
            let a0 = Elem::<Gf8>::from_index(c0).unwrap();
            for c1 in 0..8u128 {
                let a1 = Elem::<Gf8>::from_index(c1).unwrap();
                for c2 in 0..8u128 {
                    let a2 = Elem::<Gf8>::from_index(c2).unwrap();
                    let mut cw = [Elem::<Gf8>::ZERO; 7];
                    for (j, &x) in points.iter().enumerate() {
                        cw[j] = a0 + a1 * x + a2 * x * x;
                    }
                    codewords.push(cw);
                }
            }
        }
        Self {
            points,
            codewords,
            fail_fatal: false,
        }
    }

    pub fn codewords(&self) -> &[[Elem<Gf8>; 7]] {
        &self.codewords
    }
}

impl Code for Rs7_3Gf8 {
    type Field = Gf8;
    fn length(&self) -> usize {
        7
    }
}

impl Dimension for Rs7_3Gf8 {
    fn dimension(&self) -> usize {
        3
    }
}

impl UniqueDecoder for Rs7_3Gf8 {
    type Code = Self;
    type Workspace = BoundedWorkspace;
    type Error = FixtureError;
    type Report = usize;

    fn code(&self) -> &Self::Code {
        self
    }

    fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        if self.fail_fatal {
            return Err(FixtureError::AllocationFailed);
        }
        Ok(BoundedWorkspace {
            erased_mask: vec![false; 7],
        })
    }

    fn decode_into(
        &self,
        received: &[Symbol<Self::Code>],
        erased: &[usize],
        out: &mut [Symbol<Self::Code>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        assert_eq!(received.len(), 7);
        assert_eq!(out.len(), 7);
        assert_eq!(workspace.erased_mask.len(), 7);
        if self.fail_fatal {
            return Err(FixtureError::AllocationFailed);
        }
        workspace.erased_mask.fill(false);
        for &idx in erased {
            assert!(idx < 7);
            assert!(!workspace.erased_mask[idx]);
            workspace.erased_mask[idx] = true;
        }
        let s = erased.len();
        if s >= 5 {
            return Err(FixtureError::Undecodable);
        }
        let radius = (4 - s) / 2;
        for cw in &self.codewords {
            let mut errors = 0usize;
            for i in 0..7 {
                if !workspace.erased_mask[i] && cw[i] != received[i] {
                    errors += 1;
                }
            }
            if errors <= radius {
                out.copy_from_slice(cw);
                return Ok(errors);
            }
        }
        Err(FixtureError::Undecodable)
    }
}
