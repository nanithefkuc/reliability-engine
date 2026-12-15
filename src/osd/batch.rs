//! Sequential and optional parallel batch OSD decoding.

use crate::error::Error;
use crate::osd::plan::Decoder;
use crate::osd::workspace::{Report, Workspace};
use fgf::Elem;
use linear_code::code::Gf1;
use softmetric::llr::Llr;

#[track_caller]
fn validate_batch<L: Llr>(
    decoder: &Decoder,
    context: &str,
    channels: &[L],
    workspaces: &[Workspace<L>],
    out: &[Elem<Gf1>],
    results: &[Result<Report, Error>],
) {
    let n = decoder.length();
    let batch = workspaces.len();
    let expected_elems = batch
        .checked_mul(n)
        .unwrap_or_else(|| panic!("{context}: batch size {batch} * length {n} overflows usize"));

    assert_eq!(
        channels.len(),
        expected_elems,
        "{context}: channels length {} does not match batch * length ({batch} * {n} = {expected_elems})",
        channels.len()
    );
    assert_eq!(
        out.len(),
        expected_elems,
        "{context}: output length {} does not match batch * length ({batch} * {n} = {expected_elems})",
        out.len()
    );
    assert_eq!(
        results.len(),
        batch,
        "{context}: results length {} does not match workspaces length {batch}",
        results.len()
    );

    for ws in workspaces {
        decoder.assert_workspace(ws);
    }
}

impl Decoder {
    /// Decode a batch of contiguous `n`-element LLR frames sequentially.
    ///
    /// All slice lengths and workspace geometries are validated upfront before
    /// decoding any frame. On per-frame [`Err`], the corresponding `out` slice
    /// is left untouched and the error is recorded in `results[idx]`.
    ///
    /// # Panics
    ///
    /// Panics if `channels.len() != workspaces.len() * n`,
    /// `out.len() != workspaces.len() * n`, `results.len() != workspaces.len()`,
    /// or any workspace has incompatible geometry or order capacity.
    #[track_caller]
    pub fn decode_batch_into<L: Llr>(
        &self,
        channels: &[L],
        workspaces: &mut [Workspace<L>],
        out: &mut [Elem<Gf1>],
        results: &mut [Result<Report, Error>],
    ) {
        validate_batch(
            self,
            "osd::Decoder::decode_batch_into",
            channels,
            workspaces,
            out,
            results,
        );
        let n = self.length();
        if workspaces.is_empty() {
            return;
        }
        if n == 0 {
            for (ws, res) in workspaces.iter_mut().zip(results.iter_mut()) {
                *res = self.decode_into(&[], &mut [], ws);
            }
            return;
        }
        for ((obs, out_frame), (ws, res)) in channels
            .chunks_exact(n)
            .zip(out.chunks_exact_mut(n))
            .zip(workspaces.iter_mut().zip(results.iter_mut()))
        {
            *res = self.decode_into(obs, out_frame, ws);
        }
    }

    /// Decode a batch of contiguous `n`-element LLR frames in parallel via `rayon`.
    ///
    /// All slice lengths and workspace geometries are validated upfront before
    /// decoding any frame. On per-frame [`Err`], the corresponding `out` slice
    /// is left untouched and the error is recorded in `results[idx]`.
    ///
    /// # Panics
    ///
    /// Panics if `channels.len() != workspaces.len() * n`,
    /// `out.len() != workspaces.len() * n`, `results.len() != workspaces.len()`,
    /// or any workspace has incompatible geometry or order capacity.
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    #[track_caller]
    pub fn decode_batch_par_into<L: Llr>(
        &self,
        channels: &[L],
        workspaces: &mut [Workspace<L>],
        out: &mut [Elem<Gf1>],
        results: &mut [Result<Report, Error>],
    ) {
        use rayon::prelude::*;

        validate_batch(
            self,
            "osd::Decoder::decode_batch_par_into",
            channels,
            workspaces,
            out,
            results,
        );
        let n = self.length();
        if workspaces.is_empty() {
            return;
        }
        if n == 0 {
            workspaces
                .par_iter_mut()
                .zip(results.par_iter_mut())
                .for_each(|(ws, res)| {
                    *res = self.decode_into(&[], &mut [], ws);
                });
            return;
        }
        channels
            .par_chunks_exact(n)
            .zip(out.par_chunks_exact_mut(n))
            .zip(workspaces.par_iter_mut().zip(results.par_iter_mut()))
            .for_each(|((obs, out_frame), (ws, res))| {
                *res = self.decode_into(obs, out_frame, ws);
            });
    }
}
