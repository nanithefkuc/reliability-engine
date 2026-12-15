//! Public-API Criterion benchmarks for `reliability-engine`:
//! - Binary OSD across both generator-side (`k <= n - k`) and parity-check-side
//!   (`k > n - k`) codes over `i8`, `i16`, and `f32` at orders `0, 1, 2`.
//! - Binary Chase-II (`positions = 4, 6`) and Binary GMD (`Likelihood` vs `Forney`)
//!   over a syndrome-LUT bounded-distance BCH `(31, 21)` decoder.
//! - Q-ary Chase and Q-ary GMD over `GF(8)` (`RS(7, 3)`) and `GF(16)` (`RS(15, 11)`).
//! - Batch OSD scaling (`64` frames): `decode_batch_into` vs `parallel`-gated
//!   `decode_batch_par_into`.

use core::fmt;
use core::num::NonZeroUsize;
use std::hint::black_box;

#[cfg(feature = "parallel")]
use criterion::BenchmarkId;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fgf::binary::{BinaryField, Polynomial};
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField};
use gfm::bits::BitMatrix;
use gfm::dense::Matrix;
use linear_code::code::{Code, Dimension, Encoder, Gf1, Membership};
use linear_code::decode::UniqueDecoder;
use linear_code::matrix::{BinaryCode, DenseCode};
#[cfg(feature = "parallel")]
use rayon::ThreadPoolBuilder;
use reliability_engine::chase::{BinaryConfig, BinaryDecoder, QaryConfig, QaryDecoder};
use reliability_engine::error::Error;
use reliability_engine::gmd::{
    Config as GmdConfig, Decision, Decoder as GmdDecoder, Schedule as GmdSchedule,
};
use reliability_engine::osd::{
    Config as OsdConfig, Decoder as OsdDecoder, Report as OsdReport, Workspace as OsdWorkspace,
};
use reliability_engine::search::{Score, Termination, TrialDisposition};
use softmetric::channel::awgn_llr_into;
use softmetric::llr::Llr;
use softmetric::qary::QarySlab;
use softmetric::quantize::UniformQuantizer;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{FrameAddress, Seed};

type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;
type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;
type Gf32 = FiniteField<2, 5, Polynomial<0x25>>;
type Gf64 = FiniteField<2, 6, Polynomial<0x43>>;

const FRAMES: usize = 4;
const BATCH_FRAMES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HardDecodeError {
    Undecodable,
}

impl fmt::Display for HardDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Undecodable => write!(f, "no codeword within bounded-distance radius"),
        }
    }
}

impl core::error::Error for HardDecodeError {}

fn classify_miss(_err: &HardDecodeError) -> TrialDisposition {
    TrialDisposition::Miss
}

/// First-order Reed-Muller code `RM(1, 5)`: `(n = 32, k = 6, d = 16)` (`k <= n - k`,
/// generator-side dominated OSD).
fn rm1_5_code() -> BinaryCode {
    let mut g = BitMatrix::zeros(6, 32).unwrap();
    for c in 0..32 {
        g.set(0, c, true);
        for b in 0..5 {
            if ((c >> b) & 1) != 0 {
                g.set(1 + b, c, true);
            }
        }
    }
    let code = BinaryCode::from_generator(g).unwrap();
    assert_eq!(code.length(), 32);
    assert_eq!(code.dimension(), 6);
    code
}

/// Narrow-sense binary BCH `(63, 45)` (`d >= 7`, `n - k = 18 < k`, parity-check-side
/// dominated OSD).
fn bch63_45_code() -> BinaryCode {
    let alpha = Elem::<Gf64>::from_raw(2);
    assert!(alpha.pow(63).is_one());
    assert!(!alpha.pow(21).is_one());
    assert!(!alpha.pow(9).is_one());

    let mut h = BitMatrix::zeros(18, 63).unwrap();
    for (block, &exp) in [1u128, 3, 5].iter().enumerate() {
        let beta = alpha.pow(exp);
        let mut cur = Elem::<Gf64>::ONE;
        for col in 0..63 {
            let bits = cur.to_raw();
            for bit in 0..6 {
                if ((bits >> bit) & 1) != 0 {
                    h.set(block * 6 + bit, col, true);
                }
            }
            cur *= beta;
        }
    }
    let code = BinaryCode::from_parity_check(h).unwrap();
    assert_eq!(code.length(), 63);
    assert_eq!(code.dimension(), 45);
    code
}

/// Syndrome-LUT bounded-distance errors-and-erasures decoder for binary BCH `(31, 21)`
/// (`d_min = 5`, `2e + s < 5`).
#[derive(Clone, Debug)]
struct Bch31_21 {
    code: BinaryCode,
    cols: [u16; 31],
    lut_mask: [u32; 1024],
    lut_weight: [u8; 1024],
}

impl Bch31_21 {
    fn new() -> Self {
        let alpha = Elem::<Gf32>::from_raw(2);
        assert!(alpha.pow(31).is_one());

        let mut h = BitMatrix::zeros(10, 31).unwrap();
        let mut cols = [0u16; 31];
        let a1 = alpha;
        let a3 = alpha.pow(3);
        let mut p1 = Elem::<Gf32>::ONE;
        let mut p3 = Elem::<Gf32>::ONE;
        for (col, slot) in cols.iter_mut().enumerate() {
            let b1 = u16::from(p1.to_raw());
            let b3 = u16::from(p3.to_raw());
            let packed = b1 | (b3 << 5);
            *slot = packed;
            for r in 0..10 {
                if ((packed >> r) & 1) != 0 {
                    h.set(r, col, true);
                }
            }
            p1 *= a1;
            p3 *= a3;
        }
        let code = BinaryCode::from_parity_check(h).unwrap();
        assert_eq!(code.length(), 31);
        assert_eq!(code.dimension(), 21);

        let mut lut_mask = [0u32; 1024];
        let mut lut_weight = [u8::MAX; 1024];
        lut_weight[0] = 0;
        for (i, &c_i) in cols.iter().enumerate() {
            let syn = usize::from(c_i);
            assert_eq!(lut_weight[syn], u8::MAX);
            lut_weight[syn] = 1;
            lut_mask[syn] = 1u32 << i;
        }
        for i in 0..31 {
            for j in (i + 1)..31 {
                let syn = usize::from(cols[i] ^ cols[j]);
                assert_eq!(lut_weight[syn], u8::MAX);
                lut_weight[syn] = 2;
                lut_mask[syn] = (1u32 << i) | (1u32 << j);
            }
        }

        Self {
            code,
            cols,
            lut_mask,
            lut_weight,
        }
    }
}

impl UniqueDecoder for Bch31_21 {
    type Code = BinaryCode;
    type Workspace = ();
    type Error = HardDecodeError;
    type Report = usize;

    fn code(&self) -> &Self::Code {
        &self.code
    }

    fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        Ok(())
    }

    fn decode_into(
        &self,
        received: &[Elem<Gf1>],
        erased: &[usize],
        out: &mut [Elem<Gf1>],
        _workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        assert_eq!(received.len(), 31);
        assert_eq!(out.len(), 31);
        let s = erased.len();
        let mut erased_mask = 0u32;
        for &idx in erased {
            assert!(idx < 31);
            let bit = 1u32 << idx;
            assert_eq!(erased_mask & bit, 0);
            erased_mask |= bit;
        }
        if s >= 5 {
            return Err(HardDecodeError::Undecodable);
        }

        let mut base_syn = 0u16;
        for (i, &sym) in received.iter().enumerate() {
            if ((erased_mask >> i) & 1) == 0 && !sym.is_zero() {
                base_syn ^= self.cols[i];
            }
        }

        let radius = u8::try_from((4 - s) / 2).unwrap();
        let combos = 1usize << s;
        for assign in 0..combos {
            let mut syn = base_syn;
            for (bit_pos, &coord) in erased.iter().enumerate() {
                if ((assign >> bit_pos) & 1) != 0 {
                    syn ^= self.cols[coord];
                }
            }
            let syn_idx = usize::from(syn);
            let w = self.lut_weight[syn_idx];
            if w <= radius {
                let err_mask = self.lut_mask[syn_idx];
                if (err_mask & erased_mask) == 0 {
                    out.copy_from_slice(received);
                    for (bit_pos, &coord) in erased.iter().enumerate() {
                        out[coord] = if ((assign >> bit_pos) & 1) != 0 {
                            Elem::<Gf1>::ONE
                        } else {
                            Elem::<Gf1>::ZERO
                        };
                    }
                    let mut m = err_mask;
                    while m != 0 {
                        let pos = m.trailing_zeros() as usize;
                        out[pos] = if out[pos].is_zero() {
                            Elem::<Gf1>::ONE
                        } else {
                            Elem::<Gf1>::ZERO
                        };
                        m &= m - 1;
                    }
                    return Ok(usize::from(w));
                }
            }
        }
        Err(HardDecodeError::Undecodable)
    }
}

#[derive(Debug)]
struct RsWorkspace<F: Field> {
    erased_mask: Vec<bool>,
    buf: Vec<Elem<F>>,
}

/// Exact allocation-free bounded-distance (`2e + s < 5`) Reed-Solomon decoder
/// over any binary extension field `F` with `|F| > n` (`d_min = 5`, `k = n - 4`).
#[derive(Clone, Debug)]
struct RsD5<F: BinaryField> {
    len: usize,
    points: Vec<Elem<F>>,
    pows: Vec<[Elem<F>; 4]>,
}

impl<F: BinaryField> RsD5<F> {
    fn new(len: usize) -> Self {
        assert!((5..=15).contains(&len));
        assert!(u128::try_from(len).unwrap() < F::ORDER);
        let mut points = Vec::with_capacity(len);
        let mut pows = Vec::with_capacity(len);
        for i in 1..=len {
            let x = Elem::<F>::from_index(u128::try_from(i).unwrap()).unwrap();
            let x2 = x * x;
            let x3 = x2 * x;
            let x4 = x3 * x;
            points.push(x);
            pows.push([x, x2, x3, x4]);
        }
        Self { len, points, pows }
    }

    fn find_point(&self, x: Elem<F>) -> Option<usize> {
        self.points.iter().position(|&pt| pt == x)
    }
}

impl<F: BinaryField> Code for RsD5<F> {
    type Field = F;

    fn length(&self) -> usize {
        self.len
    }
}

impl<F: BinaryField> Dimension for RsD5<F> {
    fn dimension(&self) -> usize {
        self.len - 4
    }
}

impl<F: BinaryField> UniqueDecoder for RsD5<F> {
    type Code = Self;
    type Workspace = RsWorkspace<F>;
    type Error = HardDecodeError;
    type Report = usize;

    fn code(&self) -> &Self::Code {
        self
    }

    fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        Ok(RsWorkspace {
            erased_mask: vec![false; self.len],
            buf: vec![Elem::<F>::ZERO; self.len],
        })
    }

    fn decode_into(
        &self,
        received: &[Elem<F>],
        erased: &[usize],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        let n = self.len;
        assert_eq!(received.len(), n);
        assert_eq!(out.len(), n);
        assert_eq!(workspace.erased_mask.len(), n);
        assert_eq!(workspace.buf.len(), n);

        workspace.erased_mask.fill(false);
        for &idx in erased {
            assert!(idx < n);
            assert!(!workspace.erased_mask[idx]);
            workspace.erased_mask[idx] = true;
        }
        let s = erased.len();
        if s >= 5 {
            return Err(HardDecodeError::Undecodable);
        }

        workspace.buf.copy_from_slice(received);
        for &idx in erased {
            workspace.buf[idx] = Elem::<F>::ZERO;
        }

        let mut syn = [Elem::<F>::ZERO; 4];
        for (j, &v) in workspace.buf.iter().enumerate() {
            if !v.is_zero() {
                let pj = &self.pows[j];
                syn[0] += v * pj[0];
                syn[1] += v * pj[1];
                syn[2] += v * pj[2];
                syn[3] += v * pj[3];
            }
        }
        let [s1, s2, s3, s4] = syn;

        match s {
            0 => {
                if s1.is_zero() && s2.is_zero() && s3.is_zero() && s4.is_zero() {
                    out.copy_from_slice(&workspace.buf);
                    return Ok(0);
                }
                if !s1.is_zero() {
                    let x = s2 / s1;
                    if s3 == s2 * x
                        && s4 == s3 * x
                        && let Some(j) = self.find_point(x)
                    {
                        workspace.buf[j] += s1 / x;
                        out.copy_from_slice(&workspace.buf);
                        return Ok(1);
                    }
                }
                let det = s1 * s3 + s2 * s2;
                if det.is_zero() {
                    return Err(HardDecodeError::Undecodable);
                }
                let sigma1 = (s1 * s4 + s2 * s3) / det;
                let sigma2 = (s3 * s3 + s2 * s4) / det;
                let mut roots = [0usize; 2];
                let mut root_count = 0usize;
                for (j, &x) in self.points.iter().enumerate() {
                    if (x * x + sigma1 * x + sigma2).is_zero() {
                        if root_count == 2 {
                            return Err(HardDecodeError::Undecodable);
                        }
                        roots[root_count] = j;
                        root_count += 1;
                    }
                }
                if root_count != 2 {
                    return Err(HardDecodeError::Undecodable);
                }
                let [j1, j2] = roots;
                let x1 = self.points[j1];
                let x2 = self.points[j2];
                let y2 = (s2 + s1 * x1) / (x2 * (x1 + x2));
                let y1 = (s1 + y2 * x2) / x1;
                if y1 * self.pows[j1][2] + y2 * self.pows[j2][2] != s3
                    || y1 * self.pows[j1][3] + y2 * self.pows[j2][3] != s4
                {
                    return Err(HardDecodeError::Undecodable);
                }
                workspace.buf[j1] += y1;
                workspace.buf[j2] += y2;
                out.copy_from_slice(&workspace.buf);
                Ok(2)
            }
            1 => {
                let u0 = erased[0];
                let x0 = self.points[u0];
                let t1 = s2 + x0 * s1;
                let t2 = s3 + x0 * s2;
                let t3 = s4 + x0 * s3;
                if t1.is_zero() && t2.is_zero() && t3.is_zero() {
                    workspace.buf[u0] = s1 / x0;
                    out.copy_from_slice(&workspace.buf);
                    return Ok(0);
                }
                if !t1.is_zero()
                    && t1 * t3 == t2 * t2
                    && let Some(v) = self.find_point(t2 / t1)
                    && !workspace.erased_mask[v]
                {
                    let xv = self.points[v];
                    let yv = t1 / (xv * (xv + x0));
                    workspace.buf[v] += yv;
                    workspace.buf[u0] = (s1 + yv * xv) / x0;
                    out.copy_from_slice(&workspace.buf);
                    return Ok(1);
                }
                Err(HardDecodeError::Undecodable)
            }
            2 => {
                let u0 = erased[0];
                let u1 = erased[1];
                let x0 = self.points[u0];
                let x1 = self.points[u1];
                let p1 = x0 + x1;
                let p2 = x0 * x1;
                let t1 = s3 + p1 * s2 + p2 * s1;
                let t2 = s4 + p1 * s3 + p2 * s2;

                let (errors, rem_s1, rem_s2, v_opt, yv) = if t1.is_zero() && t2.is_zero() {
                    (0usize, s1, s2, None, Elem::<F>::ZERO)
                } else if !t1.is_zero()
                    && let Some(v) = self.find_point(t2 / t1)
                    && !workspace.erased_mask[v]
                {
                    let xv = self.points[v];
                    let yv = t1 / (xv * (xv + x0) * (xv + x1));
                    workspace.buf[v] += yv;
                    (1usize, s1 + yv * xv, s2 + yv * xv * xv, Some(v), yv)
                } else {
                    return Err(HardDecodeError::Undecodable);
                };

                let y1 = (rem_s2 + rem_s1 * x0) / (x1 * (x0 + x1));
                let y0 = (rem_s1 + y1 * x1) / x0;
                let (e3, e4) = match v_opt {
                    Some(v) => (yv * self.pows[v][2], yv * self.pows[v][3]),
                    None => (Elem::<F>::ZERO, Elem::<F>::ZERO),
                };
                if y0 * self.pows[u0][2] + y1 * self.pows[u1][2] + e3 != s3
                    || y0 * self.pows[u0][3] + y1 * self.pows[u1][3] + e4 != s4
                {
                    return Err(HardDecodeError::Undecodable);
                }
                workspace.buf[u0] = y0;
                workspace.buf[u1] = y1;
                out.copy_from_slice(&workspace.buf);
                Ok(errors)
            }
            3 | 4 => {
                let mut mat = [[Elem::<F>::ZERO; 5]; 4];
                for (r, row) in mat.iter_mut().enumerate().take(s) {
                    for (m, &coord) in erased.iter().enumerate() {
                        row[m] = self.pows[coord][r];
                    }
                    row[s] = syn[r];
                }
                for r in 0..s {
                    let piv = (r..s)
                        .find(|&cand| !mat[cand][r].is_zero())
                        .ok_or(HardDecodeError::Undecodable)?;
                    mat.swap(r, piv);
                    let inv = mat[r][r].inv();
                    for cell in mat[r].iter_mut().take(s + 1).skip(r) {
                        *cell *= inv;
                    }
                    for row in 0..s {
                        if row != r && !mat[row][r].is_zero() {
                            let factor = mat[row][r];
                            for c in r..=s {
                                let sub = factor * mat[r][c];
                                mat[row][c] += sub;
                            }
                        }
                    }
                }
                if s == 3 {
                    let mut c4 = Elem::<F>::ZERO;
                    for (m, &coord) in erased.iter().enumerate() {
                        c4 += mat[m][s] * self.pows[coord][3];
                    }
                    if c4 != s4 {
                        return Err(HardDecodeError::Undecodable);
                    }
                }
                for (m, &coord) in erased.iter().enumerate() {
                    workspace.buf[coord] = mat[m][s];
                }
                out.copy_from_slice(&workspace.buf);
                Ok(0)
            }
            _ => Err(HardDecodeError::Undecodable),
        }
    }
}

fn encode_binary_nonzero(code: &BinaryCode, seed: u64) -> Vec<u8> {
    let info = code.default_information_set();
    let enc = code.systematic(&info).unwrap();
    let mut enc_ws = enc.encoder_workspace().unwrap();
    let k = code.dimension();
    let n = code.length();
    let msg: Vec<Elem<Gf1>> = (0..k)
        .map(|i| {
            if ((seed.wrapping_add(i as u64).wrapping_mul(0x9E37_79B9) >> 5) & 1) != 0 {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            }
        })
        .collect();
    let mut cw = vec![Elem::<Gf1>::ZERO; n];
    enc.encode_into(&msg, &mut cw, &mut enc_ws).unwrap();
    cw.into_iter().map(|s| u8::from(!s.is_zero())).collect()
}

type FrameBatch = (Vec<Vec<f32>>, Vec<Vec<i8>>, Vec<Vec<i16>>);

fn make_binary_nonzero_frames(
    code: &BinaryCode,
    count: usize,
    seed: u64,
    sigma: f32,
) -> FrameBatch {
    let cw_bits = encode_binary_nonzero(code, seed);
    let n = code.length();
    let mut mem_ws = code.membership_workspace().unwrap();
    let master = Seed::new(seed);
    let q8 = UniformQuantizer::<i8>::default();
    let q16 = UniformQuantizer::<i16>::default();

    let mut f32_frames = Vec::with_capacity(count);
    let mut i8_frames = Vec::with_capacity(count);
    let mut i16_frames = Vec::with_capacity(count);
    let mut hard_word = vec![Elem::<Gf1>::ZERO; n];

    let mut frame_idx = 0u64;
    while f32_frames.len() < count {
        let mut ch = BiAwgn::new(
            master.frame(FrameAddress {
                link: 0,
                frame: frame_idx,
            }),
            sigma,
        )
        .unwrap();
        frame_idx += 1;
        let rx = ch.apply(Bits::unpacked(&cw_bits)).unwrap();
        let mut llr_f32 = vec![0.0f32; n];
        awgn_llr_into(&rx, ch.variance(), &mut llr_f32);
        for (dst, &v) in hard_word.iter_mut().zip(&llr_f32) {
            *dst = if v < 0.0 {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            };
        }
        if code.contains(&hard_word, &mut mem_ws).unwrap() {
            continue;
        }
        let mut llr_i8 = vec![0i8; n];
        let mut llr_i16 = vec![0i16; n];
        q8.quantize_into(&llr_f32, &mut llr_i8);
        q16.quantize_into(&llr_f32, &mut llr_i16);
        f32_frames.push(llr_f32);
        i8_frames.push(llr_i8);
        i16_frames.push(llr_i16);
    }

    (f32_frames, i8_frames, i16_frames)
}

fn make_qary_codeword<F: BinaryField + FieldBuffer>(rs: &RsD5<F>) -> Vec<Elem<F>> {
    let mut h = Matrix::<F>::zeros(4, rs.len).unwrap();
    for r in 0..4 {
        for (j, pows_j) in rs.pows.iter().enumerate().take(rs.len) {
            h.set(r, j, pows_j[r]);
        }
    }
    let dense = DenseCode::from_parity_check(h).unwrap();
    let info = dense.default_information_set();
    let enc = dense.systematic(&info).unwrap();
    let mut ws = enc.encoder_workspace().unwrap();
    let msg: Vec<Elem<F>> = (0..dense.dimension())
        .map(|i| {
            let idx = u128::try_from((i * 3 + 1) % usize::try_from(F::ORDER).unwrap()).unwrap();
            Elem::<F>::from_index(idx).unwrap()
        })
        .collect();
    let mut cw = vec![Elem::<F>::ZERO; rs.len];
    enc.encode_into(&msg, &mut cw, &mut ws).unwrap();
    cw
}

fn make_qary_frames<F: BinaryField + FieldBuffer>(
    rs: &RsD5<F>,
    count: usize,
    seed: u64,
    sigma: f32,
) -> (Vec<Elem<F>>, Vec<QarySlab<F>>) {
    let cw = make_qary_codeword(rs);
    let deg = F::DEGREE as usize;
    let order = usize::try_from(F::ORDER).unwrap();
    let mut cw_bits = Vec::with_capacity(rs.len * deg);
    for &sym in &cw {
        let raw = usize::try_from(sym.to_index()).unwrap();
        for b in 0..deg {
            cw_bits.push(u8::from(((raw >> b) & 1) != 0));
        }
    }

    let gmd_forney = GmdDecoder::new(
        rs,
        GmdConfig::new(GmdSchedule::ParityMatched {
            min_distance: NonZeroUsize::new(5).unwrap(),
            include_zero: false,
        })
        .with_decision(Decision::Forney { threshold: 2.0 }),
        classify_miss,
    );
    let mut gmd_ws = gmd_forney.qary_workspace().unwrap();
    let mut out = vec![Elem::<F>::ZERO; rs.len];

    let master = Seed::new(seed);
    let mut slabs = Vec::with_capacity(count);
    let mut hard = vec![Elem::<F>::ZERO; rs.len];
    let mut frame_idx = 0u64;
    while slabs.len() < count {
        let mut ch = BiAwgn::new(
            master.frame(FrameAddress {
                link: 1,
                frame: frame_idx,
            }),
            sigma,
        )
        .unwrap();
        frame_idx += 1;
        let rx = ch.apply(Bits::unpacked(&cw_bits)).unwrap();
        let mut bit_llrs = vec![0.0f32; cw_bits.len()];
        awgn_llr_into(&rx, ch.variance(), &mut bit_llrs);

        let mut raw_ll = vec![0.0f32; rs.len * order];
        for var in 0..rs.len {
            let var_llrs = &bit_llrs[var * deg..(var + 1) * deg];
            let row = &mut raw_ll[var * order..(var + 1) * order];
            for (sym_idx, slot) in row.iter_mut().enumerate() {
                *slot = var_llrs
                    .iter()
                    .enumerate()
                    .filter(|&(b, _)| ((sym_idx >> b) & 1) != 0)
                    .map(|(_, &llr)| -llr)
                    .sum();
            }
        }
        let slab = QarySlab::<F>::from_log_likelihoods(&raw_ll).unwrap();
        slab.hard_into(&mut hard);
        if hard == cw {
            continue;
        }
        if gmd_forney
            .decode_qary_into(slab.as_view(), &mut out, &mut gmd_ws)
            .is_ok()
            && out == cw
        {
            slabs.push(slab);
        }
    }
    (cw, slabs)
}

fn bench_osd_side<L: Llr>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    label: &str,
    code: &BinaryCode,
    frames: &[Vec<L>],
) {
    let n = code.length();
    let mut out = vec![Elem::<Gf1>::ZERO; n];
    for order in [0usize, 1, 2] {
        let dec = OsdDecoder::from_code(code, OsdConfig::new(order)).unwrap();
        let mut ws: OsdWorkspace<L> = dec.workspace::<L>().unwrap();
        let rep = dec.decode_into(&frames[0], &mut out, &mut ws).unwrap();
        assert!(rep.supported_candidates >= 1);
        let mut idx = 0usize;
        group.bench_function(format!("{label}/order_{order}"), |b| {
            b.iter(|| {
                let obs = &frames[idx];
                idx = (idx + 1) % frames.len();
                black_box(dec.decode_into(black_box(obs), &mut out, &mut ws).unwrap());
            });
        });
    }
}

fn bench_osd(c: &mut Criterion) {
    let rm = rm1_5_code();
    let (rm_f32, rm_i8, rm_i16) = make_binary_nonzero_frames(&rm, FRAMES, 0x524D_3332_0001, 0.95);
    let mut g_rm = c.benchmark_group("osd_gen_rm32_6");
    g_rm.throughput(Throughput::Elements(32));
    bench_osd_side(&mut g_rm, "i8", &rm, &rm_i8);
    bench_osd_side(&mut g_rm, "i16", &rm, &rm_i16);
    bench_osd_side(&mut g_rm, "f32", &rm, &rm_f32);
    g_rm.finish();

    let bch = bch63_45_code();
    let (bch_f32, bch_i8, _) = make_binary_nonzero_frames(&bch, FRAMES, 0x4243_4836_0001, 0.80);
    let mut g_bch = c.benchmark_group("osd_chk_bch63_45");
    g_bch.throughput(Throughput::Elements(63));
    bench_osd_side(&mut g_bch, "i8", &bch, &bch_i8);
    bench_osd_side(&mut g_bch, "f32", &bch, &bch_f32);
    g_bch.finish();
}

fn bench_binary_chase_and_gmd(c: &mut Criterion) {
    let bch = Bch31_21::new();
    let (f32_frames, i8_frames, _) =
        make_binary_nonzero_frames(bch.code(), FRAMES, 0x4348_4153_0001, 0.72);
    let mut out = vec![Elem::<Gf1>::ZERO; 31];

    let mut g_chase = c.benchmark_group("binary_chase_bch31_21");
    g_chase.throughput(Throughput::Elements(31));
    for pos in [4usize, 6] {
        let dec = BinaryDecoder::new(&bch, BinaryConfig::chase_ii(pos), classify_miss);
        let mut ws_f32 = dec.workspace::<f32>().unwrap();
        let _ = dec
            .decode_into(&f32_frames[0], &mut out, &mut ws_f32)
            .unwrap();
        let mut idx = 0usize;
        g_chase.bench_function(format!("f32/pos_{pos}"), |bencher| {
            bencher.iter(|| {
                let obs = &f32_frames[idx];
                idx = (idx + 1) % f32_frames.len();
                black_box(
                    dec.decode_into(black_box(obs), &mut out, &mut ws_f32)
                        .unwrap(),
                );
            });
        });

        let mut ws_i8 = dec.workspace::<i8>().unwrap();
        let _ = dec
            .decode_into(&i8_frames[0], &mut out, &mut ws_i8)
            .unwrap();
        let mut idx_i8 = 0usize;
        g_chase.bench_function(format!("i8/pos_{pos}"), |bencher| {
            bencher.iter(|| {
                let obs = &i8_frames[idx_i8];
                idx_i8 = (idx_i8 + 1) % i8_frames.len();
                black_box(
                    dec.decode_into(black_box(obs), &mut out, &mut ws_i8)
                        .unwrap(),
                );
            });
        });
    }
    g_chase.finish();

    // Filter frames where GMD Forney certifies cleanly at threshold 2.0.
    let min_d = NonZeroUsize::new(5).unwrap();
    let sched = GmdSchedule::ParityMatched {
        min_distance: min_d,
        include_zero: false,
    };
    let gmd_ll = GmdDecoder::new(&bch, GmdConfig::new(sched), classify_miss);
    let gmd_forney = GmdDecoder::new(
        &bch,
        GmdConfig::new(sched).with_decision(Decision::Forney { threshold: 2.0 }),
        classify_miss,
    );
    let (cand_f32, _, _) = make_binary_nonzero_frames(bch.code(), 32, 0x474D_4433_0001, 0.58);
    let mut ws_forney = gmd_forney.binary_workspace::<f32>().unwrap();
    let gmd_frames: Vec<Vec<f32>> = cand_f32
        .into_iter()
        .filter(|obs| {
            gmd_forney
                .decode_binary_into(obs, &mut out, &mut ws_forney)
                .is_ok()
        })
        .take(FRAMES)
        .collect();
    assert!(!gmd_frames.is_empty());

    let mut ws_ll = gmd_ll.binary_workspace::<f32>().unwrap();
    let mut g_gmd = c.benchmark_group("binary_gmd_bch31_21");
    g_gmd.throughput(Throughput::Elements(31));

    let mut idx_ll = 0usize;
    g_gmd.bench_function("f32/likelihood", |bencher| {
        bencher.iter(|| {
            let obs = &gmd_frames[idx_ll];
            idx_ll = (idx_ll + 1) % gmd_frames.len();
            black_box(
                gmd_ll
                    .decode_binary_into(black_box(obs), &mut out, &mut ws_ll)
                    .unwrap(),
            );
        });
    });

    let mut idx_fn = 0usize;
    g_gmd.bench_function("f32/forney", |bencher| {
        bencher.iter(|| {
            let obs = &gmd_frames[idx_fn];
            idx_fn = (idx_fn + 1) % gmd_frames.len();
            black_box(
                gmd_forney
                    .decode_binary_into(black_box(obs), &mut out, &mut ws_forney)
                    .unwrap(),
            );
        });
    });
    g_gmd.finish();
}

fn bench_qary_field<F: BinaryField + FieldBuffer>(c: &mut Criterion, name: &str, len: usize) {
    let rs = RsD5::<F>::new(len);
    let seed = 0x5141_5259_0001 + u64::try_from(len).unwrap();
    let (cw, slabs) = make_qary_frames(&rs, FRAMES, seed, 0.58);
    let mut out = vec![Elem::<F>::ZERO; len];

    let chase = QaryDecoder::new(
        &rs,
        QaryConfig::new(2, NonZeroUsize::new(3).unwrap()),
        classify_miss,
    );
    let mut chase_ws = chase.workspace().unwrap();
    let _ = chase
        .decode_into(slabs[0].as_view(), &mut out, &mut chase_ws)
        .unwrap();

    let sched = GmdSchedule::ParityMatched {
        min_distance: NonZeroUsize::new(5).unwrap(),
        include_zero: false,
    };
    let gmd_ll = GmdDecoder::new(&rs, GmdConfig::new(sched), classify_miss);
    let gmd_fn = GmdDecoder::new(
        &rs,
        GmdConfig::new(sched).with_decision(Decision::Forney { threshold: 2.0 }),
        classify_miss,
    );
    let mut gmd_ll_ws = gmd_ll.qary_workspace().unwrap();
    let mut gmd_fn_ws = gmd_fn.qary_workspace().unwrap();
    let _ = gmd_ll
        .decode_qary_into(slabs[0].as_view(), &mut out, &mut gmd_ll_ws)
        .unwrap();
    assert_eq!(out, cw);
    let _ = gmd_fn
        .decode_qary_into(slabs[0].as_view(), &mut out, &mut gmd_fn_ws)
        .unwrap();

    let mut group = c.benchmark_group(format!("qary_{name}"));
    group.throughput(Throughput::Elements(len as u64));

    let mut i_c = 0usize;
    group.bench_function("chase", |b| {
        b.iter(|| {
            let view = slabs[i_c].as_view();
            i_c = (i_c + 1) % slabs.len();
            black_box(
                chase
                    .decode_into(black_box(view), &mut out, &mut chase_ws)
                    .unwrap(),
            );
        });
    });

    let mut i_gl = 0usize;
    group.bench_function("gmd_likelihood", |b| {
        b.iter(|| {
            let view = slabs[i_gl].as_view();
            i_gl = (i_gl + 1) % slabs.len();
            black_box(
                gmd_ll
                    .decode_qary_into(black_box(view), &mut out, &mut gmd_ll_ws)
                    .unwrap(),
            );
        });
    });

    let mut i_gf = 0usize;
    group.bench_function("gmd_forney", |b| {
        b.iter(|| {
            let view = slabs[i_gf].as_view();
            i_gf = (i_gf + 1) % slabs.len();
            black_box(
                gmd_fn
                    .decode_qary_into(black_box(view), &mut out, &mut gmd_fn_ws)
                    .unwrap(),
            );
        });
    });
    group.finish();
}

fn bench_qary_chase_and_gmd(c: &mut Criterion) {
    bench_qary_field::<Gf8>(c, "gf8_rs7_3", 7);
    bench_qary_field::<Gf16>(c, "gf16_rs15_11", 15);
}

fn bench_batch_osd_scaling(c: &mut Criterion) {
    let bch = bch63_45_code();
    let n = bch.length();
    let (_, i8_frames, _) = make_binary_nonzero_frames(&bch, FRAMES, 0x4241_5443_0001, 0.80);

    let dec = OsdDecoder::from_code(&bch, OsdConfig::new(2)).unwrap();
    let mut channels = Vec::with_capacity(BATCH_FRAMES * n);
    for frame in 0..BATCH_FRAMES {
        channels.extend_from_slice(&i8_frames[frame % FRAMES]);
    }
    let mut workspaces: Vec<OsdWorkspace<i8>> = (0..BATCH_FRAMES)
        .map(|_| dec.workspace::<i8>().unwrap())
        .collect();
    let mut out = vec![Elem::<Gf1>::ZERO; BATCH_FRAMES * n];
    let init_report = OsdReport {
        attempted_trials: 0,
        supported_candidates: 0,
        score: Score::Integer(0),
        winning_weight: 0,
        termination: Termination::SearchComplete,
        certified_ml: false,
    };
    let mut results: Vec<Result<OsdReport, Error>> = vec![Ok(init_report); BATCH_FRAMES];

    let mut group = c.benchmark_group("osd_batch64_bch63_45_i8_o2");
    group.throughput(Throughput::Elements((BATCH_FRAMES * n) as u64));

    group.bench_function("serial", |b| {
        b.iter(|| {
            dec.decode_batch_into(
                black_box(&channels),
                &mut workspaces,
                &mut out,
                &mut results,
            );
            black_box(&out);
        });
    });

    #[cfg(feature = "parallel")]
    for threads in [1usize, 2, 4, 8] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        group.bench_with_input(BenchmarkId::new("parallel", threads), &threads, |b, _| {
            b.iter(|| {
                pool.install(|| {
                    dec.decode_batch_par_into(
                        black_box(&channels),
                        &mut workspaces,
                        &mut out,
                        &mut results,
                    );
                });
                black_box(&out);
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_osd,
    bench_binary_chase_and_gmd,
    bench_qary_chase_and_gmd,
    bench_batch_osd_scaling
);
criterion_main!(benches);
