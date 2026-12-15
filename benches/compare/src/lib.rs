//! Standalone permissive-competitor comparison harness and verification gate
//! for `reliability-engine`.

#![forbid(unsafe_code)]

use core::fmt;
use core::num::NonZeroUsize;

use fgf::binary::{BinaryField, Polynomial};
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField};
use gfm::bits::BitMatrix;
use gfm::dense::Matrix;
use linear_code::code::{Code, Dimension, Encoder, Gf1, Membership, Syndrome as CodeSyndrome};
use linear_code::decode::UniqueDecoder;
use linear_code::matrix::{BinaryCode, DenseCode};
use rbposd::{
    BpOsdDecoder, BpVariant, ChannelModel, DecoderConfig, OsdVariant, ParityCheckMatrix, Schedule,
    Syndrome as RbpSyndrome,
};
use reliability_engine::chase::{BinaryConfig, BinaryDecoder, QaryConfig, QaryDecoder};
use reliability_engine::error::Error;
use reliability_engine::gmd::{
    Config as GmdConfig, Decision, Decoder as GmdDecoder, Schedule as GmdSchedule,
};
use reliability_engine::osd::{
    Config as OsdConfig, Decoder as OsdDecoder, Report as OsdReport, Workspace as OsdWorkspace,
};
use reliability_engine::search::{Score, Termination, TrialDisposition};
use softmetric::channel::{awgn_llr_into, bsc_llr_into};
use softmetric::qary::QarySlab;
use softmetric::quantize::UniformQuantizer;
use syndrome::BchCode as SyndromeBchCodeInner;
use wchannel::binary::{Bits, Bsc};
use wchannel::observation::BiAwgn;
use wchannel::rng::{FrameAddress, Seed};

pub type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;
pub type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;
pub type Gf32 = FiniteField<2, 5, Polynomial<0x25>>;
pub type Gf64 = FiniteField<2, 6, Polynomial<0x43>>;

pub const BSC_CROSSOVER: f64 = 0.03;
pub const SOFT_OSD_SIGMA: f32 = 0.55;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardDecodeError {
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

pub fn classify_miss(_err: &HardDecodeError) -> TrialDisposition {
    TrialDisposition::Miss
}

/// First-order Reed-Muller code `RM(1, 5)`: `(32, 6)` (`d = 16`, `k <= n - k`).
pub fn rm1_5_code() -> BinaryCode {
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

/// Narrow-sense binary BCH `(63, 45)` (`d >= 7`, `n - k = 18 < k`).
pub fn bch63_45_code() -> BinaryCode {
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

/// Syndrome-LUT bounded-distance decoder for binary BCH `(31, 21)` (`d = 5`).
#[derive(Clone, Debug)]
pub struct Bch31_21 {
    code: BinaryCode,
    cols: [u16; 31],
    lut_mask: [u32; 1024],
    lut_weight: [u8; 1024],
}

impl Bch31_21 {
    pub fn new() -> Self {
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

impl Default for Bch31_21 {
    fn default() -> Self {
        Self::new()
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
pub struct RsWorkspace<F: Field> {
    erased_mask: Vec<bool>,
    buf: Vec<Elem<F>>,
}

#[derive(Clone, Debug)]
pub struct RsD5<F: BinaryField> {
    len: usize,
    points: Vec<Elem<F>>,
    pows: Vec<[Elem<F>; 4]>,
}

impl<F: BinaryField> RsD5<F> {
    pub fn new(len: usize) -> Self {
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

pub fn encode_binary_nonzero(code: &BinaryCode, seed: u64) -> Vec<Elem<Gf1>> {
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
    cw
}

pub type AwgnFrameTriple = (Vec<Vec<f32>>, Vec<Vec<i8>>, Vec<Vec<i16>>);

pub fn make_awgn_nonzero_frames(
    code: &BinaryCode,
    count: usize,
    seed: u64,
    sigma: f32,
) -> AwgnFrameTriple {
    let cw = encode_binary_nonzero(code, seed);
    let cw_bits: Vec<u8> = cw.iter().map(|s| u8::from(!s.is_zero())).collect();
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

pub struct BscWorkload {
    pub tx_codeword: Vec<Elem<Gf1>>,
    pub received_bits: Vec<Vec<u8>>,
    pub llr_f32: Vec<Vec<f32>>,
    pub llr_i8: Vec<Vec<i8>>,
    pub syndromes: Vec<RbpSyndrome>,
}

/// Generates `count` deterministic `wchannel::binary::Bsc` frames with `1..=max_flips`
/// bit errors and strictly nonzero parity-check syndrome (`syndrome.weight() > 0`).
pub fn make_bsc_nonzero_frames(
    code: &BinaryCode,
    count: usize,
    seed: u64,
    crossover: f64,
    max_flips: usize,
) -> BscWorkload {
    let tx_codeword = encode_binary_nonzero(code, seed);
    let tx_bits: Vec<u8> = tx_codeword.iter().map(|s| u8::from(!s.is_zero())).collect();
    let n = code.length();
    let m = code.check_count();
    let mut syn_ws = code.syndrome_workspace().unwrap();
    let mut syn_elems = vec![Elem::<Gf1>::ZERO; m];
    let mut rx_elems = vec![Elem::<Gf1>::ZERO; n];

    let master = Seed::new(seed);
    let q8 = UniformQuantizer::<i8>::default();

    let mut received_bits = Vec::with_capacity(count);
    let mut llr_f32 = Vec::with_capacity(count);
    let mut llr_i8 = Vec::with_capacity(count);
    let mut syndromes = Vec::with_capacity(count);

    let mut frame_idx = 0u64;
    while syndromes.len() < count {
        let mut bsc = Bsc::new(
            master.frame(FrameAddress {
                link: 2,
                frame: frame_idx,
            }),
            crossover,
        )
        .unwrap();
        frame_idx += 1;
        let rx = bsc.apply(Bits::unpacked(&tx_bits)).unwrap();
        let flips: usize = rx.iter().zip(&tx_bits).filter(|(a, b)| a != b).count();
        if flips == 0 || flips > max_flips {
            continue;
        }
        for (dst, &b) in rx_elems.iter_mut().zip(&rx) {
            *dst = if b == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            };
        }
        code.syndrome_into(&rx_elems, &mut syn_elems, &mut syn_ws)
            .unwrap();
        let syn_bits: Vec<u8> = syn_elems.iter().map(|s| u8::from(!s.is_zero())).collect();
        let weight: usize = syn_bits.iter().map(|&b| usize::from(b)).sum();
        if weight == 0 {
            continue;
        }

        let mut f32_buf = vec![0.0f32; n];
        bsc_llr_into(&rx, crossover as f32, &mut f32_buf);
        let mut i8_buf = vec![0i8; n];
        q8.quantize_into(&f32_buf, &mut i8_buf);

        let syn = build_rbposd_syndrome(syn_bits);
        assert!(syn.weight() > 0);
        received_bits.push(rx);
        llr_f32.push(f32_buf);
        llr_i8.push(i8_buf);
        syndromes.push(syn);
    }

    BscWorkload {
        tx_codeword,
        received_bits,
        llr_f32,
        llr_i8,
        syndromes,
    }
}

pub fn make_qary_codeword<F: BinaryField + FieldBuffer>(rs: &RsD5<F>) -> Vec<Elem<F>> {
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

pub fn make_qary_frames<F: BinaryField + FieldBuffer>(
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

/// Construct `rbposd::ParityCheckMatrix` from row support lists.
pub fn build_rbposd_pcm(code: &BinaryCode) -> ParityCheckMatrix {
    let h = code.parity_check().unwrap();
    let num_checks = h.rows();
    let num_bits = h.cols();
    let rows: Vec<Vec<usize>> = (0..num_checks)
        .map(|r| (0..num_bits).filter(|&c| h.get(r, c)).collect())
        .collect();
    ParityCheckMatrix::from_sparse_rows(num_checks, num_bits, rows).unwrap()
}

/// Construct `rbposd::Syndrome` from binary syndrome bits (`0 | 1`).
pub fn build_rbposd_syndrome(bits: Vec<u8>) -> RbpSyndrome {
    let bools: Vec<bool> = bits.into_iter().map(|b| (b & 1) != 0).collect();
    RbpSyndrome::from(bools)
}

/// Construct a pure-OSD (`max_bp_iterations: 0`) `rbposd::BpOsdDecoder`.
pub fn build_rbposd_decoder(
    pcm: &ParityCheckMatrix,
    error_rate: f64,
    osd_variant: OsdVariant,
    osd_order: usize,
) -> BpOsdDecoder {
    let channel = ChannelModel::Bsc { error_rate };
    let config = DecoderConfig {
        max_bp_iterations: 0,
        early_stop: false,
        bp_variant: BpVariant::MinimumSum,
        schedule: Schedule::Parallel,
        osd_variant,
        osd_order,
    };
    BpOsdDecoder::new(pcm.clone(), channel, config).unwrap()
}

/// Construct `rbposd::BpOsdDecoder` with per-bit soft bit-flip probabilities
/// derived from `|LLR|` (`p_i = 1 / (1 + exp(|LLR_i|))`), giving `rbposd` identical
/// per-bit reliability ordering to `reliability-engine`.
pub fn build_rbposd_soft_decoder(
    pcm: &ParityCheckMatrix,
    llr_f32: &[f32],
    osd_variant: OsdVariant,
    osd_order: usize,
) -> BpOsdDecoder {
    let probs: Vec<f64> = llr_f32
        .iter()
        .map(|&l| 1.0 / (1.0 + f64::from(l.abs()).clamp(1.0e-3, 18.0).exp()))
        .collect();
    let channel = ChannelModel::BitFlipProbabilities(probs);
    let config = DecoderConfig {
        max_bp_iterations: 0,
        early_stop: false,
        bp_variant: BpVariant::MinimumSum,
        schedule: Schedule::Parallel,
        osd_variant,
        osd_order,
    };
    BpOsdDecoder::new(pcm.clone(), channel, config).unwrap()
}

pub struct SoftOsdWorkload {
    pub tx_codeword: Vec<Elem<Gf1>>,
    pub hard_bits: Vec<Vec<u8>>,
    pub llr_f32: Vec<Vec<f32>>,
    pub llr_i8: Vec<Vec<i8>>,
    pub syndromes: Vec<RbpSyndrome>,
    pub bit_probs: Vec<Vec<f64>>,
}

/// Generates `count` deterministic BI-AWGN `sigma` frames with nonzero syndrome
/// for apples-to-apples soft OSD comparison (`reliability-engine` vs `rbposd`).
pub fn make_soft_osd_frames(
    code: &BinaryCode,
    count: usize,
    seed: u64,
    sigma: f32,
) -> SoftOsdWorkload {
    let tx_codeword = encode_binary_nonzero(code, seed);
    let cw_bits: Vec<u8> = tx_codeword.iter().map(|s| u8::from(!s.is_zero())).collect();
    let n = code.length();
    let m = code.check_count();
    let mut syn_ws = code.syndrome_workspace().unwrap();
    let mut syn_elems = vec![Elem::<Gf1>::ZERO; m];
    let mut hard_elems = vec![Elem::<Gf1>::ZERO; n];

    let master = Seed::new(seed);
    let q8 = UniformQuantizer::<i8>::default();
    let mut hard_bits = Vec::with_capacity(count);
    let mut llr_f32 = Vec::with_capacity(count);
    let mut llr_i8 = Vec::with_capacity(count);
    let mut syndromes = Vec::with_capacity(count);
    let mut bit_probs = Vec::with_capacity(count);

    let mut frame_idx = 0u64;
    while syndromes.len() < count {
        let mut ch = BiAwgn::new(
            master.frame(FrameAddress {
                link: 3,
                frame: frame_idx,
            }),
            sigma,
        )
        .unwrap();
        frame_idx += 1;
        let rx = ch.apply(Bits::unpacked(&cw_bits)).unwrap();
        let mut f32_buf = vec![0.0f32; n];
        awgn_llr_into(&rx, ch.variance(), &mut f32_buf);
        let hbits: Vec<u8> = f32_buf.iter().map(|&v| u8::from(v < 0.0)).collect();
        for (dst, &b) in hard_elems.iter_mut().zip(&hbits) {
            *dst = if b == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            };
        }
        code.syndrome_into(&hard_elems, &mut syn_elems, &mut syn_ws)
            .unwrap();
        let syn_bools: Vec<bool> = syn_elems.iter().map(|s| !s.is_zero()).collect();
        let syn = RbpSyndrome::from(syn_bools);
        if syn.weight() == 0 {
            continue;
        }
        let mut i8_buf = vec![0i8; n];
        q8.quantize_into(&f32_buf, &mut i8_buf);
        let probs: Vec<f64> = f32_buf
            .iter()
            .map(|&l| 1.0 / (1.0 + f64::from(l.abs()).clamp(1.0e-3, 18.0).exp()))
            .collect();
        hard_bits.push(hbits);
        llr_f32.push(f32_buf);
        llr_i8.push(i8_buf);
        syndromes.push(syn);
        bit_probs.push(probs);
    }

    SoftOsdWorkload {
        tx_codeword,
        hard_bits,
        llr_f32,
        llr_i8,
        syndromes,
        bit_probs,
    }
}

/// Binary `Code` descriptor for `syndrome::BchCode` (`n = 255, k = 231, t = 3`).
#[derive(Clone, Copy, Debug)]
pub struct SyndromeBchCode {
    len: usize,
}

impl Code for SyndromeBchCode {
    type Field = Gf1;

    fn length(&self) -> usize {
        self.len
    }
}

/// [`UniqueDecoder`] adapter wrapping `syndrome::BchCode` (`(255, 231, t = 3)`)
/// so both `reliability-engine::chase::BinaryDecoder` and
/// `syndrome::BchCode::decode_chase2` invoke the identical bounded-distance solver.
pub struct SyndromeBchDecoder {
    code: SyndromeBchCode,
    bch: SyndromeBchCodeInner,
}

impl SyndromeBchDecoder {
    pub fn new(t: usize) -> Self {
        let bch = SyndromeBchCodeInner::new(t).unwrap();
        let len = bch.n();
        Self {
            code: SyndromeBchCode { len },
            bch,
        }
    }

    pub fn inner(&self) -> &SyndromeBchCodeInner {
        &self.bch
    }
}

impl UniqueDecoder for SyndromeBchDecoder {
    type Code = SyndromeBchCode;
    type Workspace = Vec<u8>;
    type Error = HardDecodeError;
    type Report = usize;

    fn code(&self) -> &Self::Code {
        &self.code
    }

    fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        Ok(vec![0u8; self.code.len])
    }

    fn decode_into(
        &self,
        received: &[Elem<Gf1>],
        erased: &[usize],
        out: &mut [Elem<Gf1>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        assert_eq!(received.len(), self.code.len);
        assert_eq!(out.len(), self.code.len);
        assert_eq!(workspace.len(), self.code.len);
        if !erased.is_empty() {
            return Err(HardDecodeError::Undecodable);
        }
        for (dst, &s) in workspace.iter_mut().zip(received) {
            *dst = u8::from(!s.is_zero());
        }
        let corrected = self
            .bch
            .decode(workspace)
            .map_err(|_| HardDecodeError::Undecodable)?;
        for (dst, &b) in out.iter_mut().zip(workspace.iter()) {
            *dst = if (b & 1) == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            };
        }
        Ok(corrected)
    }
}

pub struct ChaseBch255Workload {
    pub tx_codeword: Vec<Elem<Gf1>>,
    pub tx_bits: Vec<u8>,
    pub llr_f32: Vec<Vec<f32>>,
    pub llr_i8: Vec<Vec<i8>>,
}

/// Generates `count` deterministic BI-AWGN `BCH(255, 231, t=3)` frames where
/// hard algebraic decoding fails (`> 3` channel errors) while Chase-II (`p = 4`)
/// recovers the exact codeword.
pub fn make_chase_bch255_frames(
    dec: &SyndromeBchDecoder,
    count: usize,
    seed: u64,
    sigma: f32,
) -> ChaseBch255Workload {
    let bch = dec.inner();
    let k = bch.k();
    let n = bch.n();
    let info: Vec<u8> = (0..k)
        .map(|i| u8::from(((seed.wrapping_add(i as u64).wrapping_mul(0x9E37_79B9) >> 5) & 1) != 0))
        .collect();
    let mut tx_bits = vec![0u8; n];
    bch.encode(&info, &mut tx_bits).unwrap();
    let tx_codeword: Vec<Elem<Gf1>> = tx_bits
        .iter()
        .map(|&b| {
            if b == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            }
        })
        .collect();

    let master = Seed::new(seed);
    let q8 = UniformQuantizer::<i8>::default();
    let mut llr_f32 = Vec::with_capacity(count);
    let mut llr_i8 = Vec::with_capacity(count);
    let mut trial = vec![0u8; n];
    let mut out_check = vec![0u8; n];

    let mut frame_idx = 0u64;
    while llr_f32.len() < count {
        let mut ch = BiAwgn::new(
            master.frame(FrameAddress {
                link: 4,
                frame: frame_idx,
            }),
            sigma,
        )
        .unwrap();
        frame_idx += 1;
        let rx = ch.apply(Bits::unpacked(&tx_bits)).unwrap();
        let mut f32_buf = vec![0.0f32; n];
        awgn_llr_into(&rx, ch.variance(), &mut f32_buf);
        for (dst, &v) in trial.iter_mut().zip(&f32_buf) {
            *dst = u8::from(v < 0.0);
        }
        if bch.decode(&mut trial).is_ok() && trial == tx_bits {
            continue;
        }
        if bch.decode_chase2(&f32_buf, &mut out_check, 4).is_err() || out_check != tx_bits {
            continue;
        }
        let mut i8_buf = vec![0i8; n];
        q8.quantize_into(&f32_buf, &mut i8_buf);
        llr_f32.push(f32_buf);
        llr_i8.push(i8_buf);
    }

    ChaseBch255Workload {
        tx_codeword,
        tx_bits,
        llr_f32,
        llr_i8,
    }
}

/// Decode one nonzero-weight syndrome with `rbposd`, returning the estimated error vector.
pub fn rbposd_decode_error(decoder: &BpOsdDecoder, syndrome: &RbpSyndrome) -> Vec<u8> {
    let res = decoder.decode(syndrome).unwrap();
    res.correction
        .as_slice()
        .iter()
        .map(|&b| u8::from(b))
        .collect()
}

pub fn apply_error_to_codeword(received_bits: &[u8], error_bits: &[u8]) -> Vec<Elem<Gf1>> {
    received_bits
        .iter()
        .zip(error_bits)
        .map(|(&r, &e)| {
            if (r ^ (e & 1)) == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            }
        })
        .collect()
}

#[derive(Debug)]
pub struct VerificationReport {
    pub rm_frames_verified: usize,
    pub bch_frames_verified: usize,
    pub rbposd_frames_verified: usize,
    pub syndrome_chase_frames_verified: usize,
    pub batch_frames_verified: usize,
}

/// Startup correctness & competitor parity gate run prior to Criterion timing.
pub fn verify_all() -> VerificationReport {
    // 1. Generator-side OSD (`RM(1, 5)` `(32, 6)`): `from_generator` == `from_parity_check` == `from_code`.
    let rm = rm1_5_code();
    let rm_g = rm.generator().unwrap();
    let rm_h = rm.parity_check().unwrap();
    let (rm_f32, rm_i8, rm_i16) = make_awgn_nonzero_frames(&rm, 4, 0x524D_3332_0001, 0.95);

    let dec_rm_g = OsdDecoder::from_generator(rm_g, OsdConfig::new(2)).unwrap();
    let dec_rm_h = OsdDecoder::from_parity_check(rm_h, OsdConfig::new(2)).unwrap();
    let dec_rm_c = OsdDecoder::from_code(&rm, OsdConfig::new(2)).unwrap();

    let mut ws_rm_gf = dec_rm_g.workspace::<f32>().unwrap();
    let mut ws_rm_hf = dec_rm_h.workspace::<f32>().unwrap();
    let mut ws_rm_cf = dec_rm_c.workspace::<f32>().unwrap();
    let mut ws_rm_gi8 = dec_rm_g.workspace::<i8>().unwrap();
    let mut ws_rm_ci8 = dec_rm_c.workspace::<i8>().unwrap();
    let mut ws_rm_gi16 = dec_rm_g.workspace::<i16>().unwrap();
    let mut ws_rm_ci16 = dec_rm_c.workspace::<i16>().unwrap();
    let mut mem_rm = rm.membership_workspace().unwrap();

    let mut out_a = vec![Elem::<Gf1>::ZERO; 32];
    let mut out_b = vec![Elem::<Gf1>::ZERO; 32];
    let mut out_c = vec![Elem::<Gf1>::ZERO; 32];

    for f in 0..4 {
        let ra = dec_rm_g
            .decode_into(&rm_f32[f], &mut out_a, &mut ws_rm_gf)
            .unwrap();
        let rb = dec_rm_h
            .decode_into(&rm_f32[f], &mut out_b, &mut ws_rm_hf)
            .unwrap();
        let rc = dec_rm_c
            .decode_into(&rm_f32[f], &mut out_c, &mut ws_rm_cf)
            .unwrap();
        assert_eq!(out_a, out_b);
        assert_eq!(out_a, out_c);
        assert_eq!(ra.score, rb.score);
        assert_eq!(ra.score, rc.score);
        assert!(rm.contains(&out_a, &mut mem_rm).unwrap());

        let r8a = dec_rm_g
            .decode_into(&rm_i8[f], &mut out_a, &mut ws_rm_gi8)
            .unwrap();
        let r8c = dec_rm_c
            .decode_into(&rm_i8[f], &mut out_c, &mut ws_rm_ci8)
            .unwrap();
        assert_eq!(out_a, out_c);
        assert_eq!(r8a.score, r8c.score);

        let r16a = dec_rm_g
            .decode_into(&rm_i16[f], &mut out_a, &mut ws_rm_gi16)
            .unwrap();
        let r16c = dec_rm_c
            .decode_into(&rm_i16[f], &mut out_c, &mut ws_rm_ci16)
            .unwrap();
        assert_eq!(out_a, out_c);
        assert_eq!(r16a.score, r16c.score);
    }

    // 2. Check-side OSD (`BCH(63, 45)`): `from_generator` == `from_parity_check` == `from_code`.
    let bch = bch63_45_code();
    let bch_g = bch.generator().unwrap();
    let bch_h = bch.parity_check().unwrap();
    let (bch_f32, bch_i8, _) = make_awgn_nonzero_frames(&bch, 4, 0x4243_4836_0001, 0.80);

    let dec_bch_g = OsdDecoder::from_generator(bch_g, OsdConfig::new(2)).unwrap();
    let dec_bch_h = OsdDecoder::from_parity_check(bch_h, OsdConfig::new(2)).unwrap();
    let dec_bch_c = OsdDecoder::from_code(&bch, OsdConfig::new(2)).unwrap();

    let mut ws_bgf = dec_bch_g.workspace::<f32>().unwrap();
    let mut ws_bhf = dec_bch_h.workspace::<f32>().unwrap();
    let mut ws_bcf = dec_bch_c.workspace::<f32>().unwrap();
    let mut ws_bci8 = dec_bch_c.workspace::<i8>().unwrap();
    let mut mem_bch = bch.membership_workspace().unwrap();

    let mut bout_a = vec![Elem::<Gf1>::ZERO; 63];
    let mut bout_b = vec![Elem::<Gf1>::ZERO; 63];
    let mut bout_c = vec![Elem::<Gf1>::ZERO; 63];

    for f in 0..4 {
        let ra = dec_bch_g
            .decode_into(&bch_f32[f], &mut bout_a, &mut ws_bgf)
            .unwrap();
        let rb = dec_bch_h
            .decode_into(&bch_f32[f], &mut bout_b, &mut ws_bhf)
            .unwrap();
        let rc = dec_bch_c
            .decode_into(&bch_f32[f], &mut bout_c, &mut ws_bcf)
            .unwrap();
        assert_eq!(bout_a, bout_b);
        assert_eq!(bout_a, bout_c);
        assert_eq!(ra.score, rb.score);
        assert_eq!(ra.score, rc.score);
        assert!(bch.contains(&bout_a, &mut mem_bch).unwrap());

        let _ = dec_bch_c
            .decode_into(&bch_i8[f], &mut bout_c, &mut ws_bci8)
            .unwrap();
        assert!(bch.contains(&bout_c, &mut mem_bch).unwrap());
    }

    // 3. Competitor parity against `rbposd 0.4.0` on soft BI-AWGN BCH `(63, 45)` frames.
    let pcm = build_rbposd_pcm(&bch);
    let soft_osd = make_soft_osd_frames(&bch, 4, 0x4243_4836_5242_0001, SOFT_OSD_SIGMA);

    let re_o2 = OsdDecoder::from_code(&bch, OsdConfig::new(2)).unwrap();
    let mut ws_re_o2 = re_o2.workspace::<f32>().unwrap();

    for f in 0..4 {
        re_o2
            .decode_into(&soft_osd.llr_f32[f], &mut bout_a, &mut ws_re_o2)
            .unwrap();
        let rbp_o2 = build_rbposd_soft_decoder(
            &pcm,
            &soft_osd.llr_f32[f],
            OsdVariant::LegacyCombinationSweep,
            2,
        );
        let rbp_err = rbposd_decode_error(&rbp_o2, &soft_osd.syndromes[f]);
        let rbp_cw = apply_error_to_codeword(&soft_osd.hard_bits[f], &rbp_err);
        assert_eq!(
            bout_a, soft_osd.tx_codeword,
            "reliability-engine soft OSD-2 failed frame {f}"
        );
        assert_eq!(
            rbp_cw, soft_osd.tx_codeword,
            "rbposd soft OSD-2 failed frame {f}"
        );
        assert_eq!(bout_a, rbp_cw);
    }

    // Order-0 parity on a nonzero-syndrome error at the strictly least-reliable coordinate (`62`).
    let mut lrp_rx_bits: Vec<u8> = soft_osd
        .tx_codeword
        .iter()
        .map(|s| u8::from(!s.is_zero()))
        .collect();
    lrp_rx_bits[62] ^= 1;
    let lrp_llrs: Vec<f32> = (0..63)
        .map(|i| {
            let mag = if i == 62 {
                0.25
            } else {
                2.0 + 0.05 * (i as f32)
            };
            if lrp_rx_bits[i] == 0 { mag } else { -mag }
        })
        .collect();
    let mut syn_ws = bch.syndrome_workspace().unwrap();
    let lrp_rx_elems: Vec<Elem<Gf1>> = lrp_rx_bits
        .iter()
        .map(|&b| {
            if b == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            }
        })
        .collect();
    let mut syn_elems = vec![Elem::<Gf1>::ZERO; bch.check_count()];
    bch.syndrome_into(&lrp_rx_elems, &mut syn_elems, &mut syn_ws)
        .unwrap();
    let lrp_syn = build_rbposd_syndrome(syn_elems.iter().map(|s| u8::from(!s.is_zero())).collect());
    assert!(lrp_syn.weight() > 0);

    let re_o0 = OsdDecoder::from_code(&bch, OsdConfig::new(0)).unwrap();
    let mut ws_re_o0 = re_o0.workspace::<f32>().unwrap();
    re_o0
        .decode_into(&lrp_llrs, &mut bout_a, &mut ws_re_o0)
        .unwrap();
    let rbp_o0 = build_rbposd_soft_decoder(&pcm, &lrp_llrs, OsdVariant::Osd0, 0);
    let rbp_err0 = rbposd_decode_error(&rbp_o0, &lrp_syn);
    let rbp_cw0 = apply_error_to_codeword(&lrp_rx_bits, &rbp_err0);
    assert_eq!(bout_a, soft_osd.tx_codeword);
    assert_eq!(rbp_cw0, soft_osd.tx_codeword);

    // 4. Batch serial vs parallel parity across 64 frames.
    let mut batch_in = Vec::with_capacity(64 * 63);
    for f in 0..64 {
        batch_in.extend_from_slice(&bch_i8[f % 4]);
    }
    let mut batch_ws: Vec<OsdWorkspace<i8>> = (0..64)
        .map(|_| dec_bch_c.workspace::<i8>().unwrap())
        .collect();
    let mut batch_serial = vec![Elem::<Gf1>::ZERO; 64 * 63];
    let mut batch_par = vec![Elem::<Gf1>::ZERO; 64 * 63];
    let init_rep = OsdReport {
        attempted_trials: 0,
        supported_candidates: 0,
        score: Score::Integer(0),
        winning_weight: 0,
        termination: Termination::SearchComplete,
        certified_ml: false,
    };
    let mut res_serial: Vec<Result<OsdReport, Error>> = vec![Ok(init_rep); 64];
    let mut res_par: Vec<Result<OsdReport, Error>> = vec![Ok(init_rep); 64];
    dec_bch_c.decode_batch_into(&batch_in, &mut batch_ws, &mut batch_serial, &mut res_serial);
    dec_bch_c.decode_batch_par_into(&batch_in, &mut batch_ws, &mut batch_par, &mut res_par);
    assert_eq!(batch_serial, batch_par);
    assert_eq!(res_serial, res_par);

    // 5. Competitor parity against `syndrome 0.6.1` Chase-II on `BCH(255, 231, t=3)`.
    let syn_dec = SyndromeBchDecoder::new(3);
    let chase255_wk = make_chase_bch255_frames(&syn_dec, 4, 0x4348_3235_3503, 0.56);
    let mut syn_out = vec![0u8; 255];
    let mut re_out255 = vec![Elem::<Gf1>::ZERO; 255];
    for pos in [4usize, 6] {
        let re_chase255 = BinaryDecoder::new(&syn_dec, BinaryConfig::chase_ii(pos), classify_miss);
        let mut ws255 = re_chase255.workspace::<f32>().unwrap();
        for f in 0..4 {
            re_chase255
                .decode_into(&chase255_wk.llr_f32[f], &mut re_out255, &mut ws255)
                .unwrap();
            syn_dec
                .inner()
                .decode_chase2(&chase255_wk.llr_f32[f], &mut syn_out, pos)
                .unwrap();
            assert_eq!(re_out255, chase255_wk.tx_codeword);
            assert_eq!(syn_out, chase255_wk.tx_bits);
        }
    }

    // 6. Binary Chase/GMD and Q-ary Chase/GMD self-baseline sanity.
    let bch31 = Bch31_21::new();
    let bsc31 = make_bsc_nonzero_frames(bch31.code(), 1, 0x4348_4153_0001, 0.05, 2);
    let chase31 = BinaryDecoder::new(&bch31, BinaryConfig::chase_ii(4), classify_miss);
    let mut ws_c31 = chase31.workspace::<f32>().unwrap();
    let mut out31 = vec![Elem::<Gf1>::ZERO; 31];
    chase31
        .decode_into(&bsc31.llr_f32[0], &mut out31, &mut ws_c31)
        .unwrap();
    assert_eq!(out31, bsc31.tx_codeword);

    let rs16 = RsD5::<Gf16>::new(15);
    let (cw16, slabs16) = make_qary_frames(&rs16, 1, 0x5141_5259_0010, 0.58);
    let gmd16 = GmdDecoder::new(
        &rs16,
        GmdConfig::new(GmdSchedule::ParityMatched {
            min_distance: NonZeroUsize::new(5).unwrap(),
            include_zero: false,
        }),
        classify_miss,
    );
    let mut ws_g16 = gmd16.qary_workspace().unwrap();
    let mut out16 = vec![Elem::<Gf16>::ZERO; 15];
    gmd16
        .decode_qary_into(slabs16[0].as_view(), &mut out16, &mut ws_g16)
        .unwrap();
    assert_eq!(out16, cw16);

    let qchase16 = QaryDecoder::new(
        &rs16,
        QaryConfig::new(2, NonZeroUsize::new(3).unwrap()),
        classify_miss,
    );
    let mut ws_qc16 = qchase16.workspace().unwrap();
    qchase16
        .decode_into(slabs16[0].as_view(), &mut out16, &mut ws_qc16)
        .unwrap();
    assert_eq!(out16, cw16);

    VerificationReport {
        rm_frames_verified: 4,
        bch_frames_verified: 4,
        rbposd_frames_verified: 5,
        syndrome_chase_frames_verified: 4,
        batch_frames_verified: 64,
    }
}

#[cfg(test)]
mod tests {
    use super::verify_all;

    #[test]
    fn competitor_parity_gate_passes() {
        let rep = verify_all();
        assert_eq!(rep.rm_frames_verified, 4);
        assert_eq!(rep.bch_frames_verified, 4);
        assert_eq!(rep.rbposd_frames_verified, 5);
        assert_eq!(rep.syndrome_chase_frames_verified, 4);
        assert_eq!(rep.batch_frames_verified, 64);
    }
}
