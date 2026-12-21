//! Q-ary GMD workspace and decoding surface.

use super::binary::GmdContext;
use super::{Decoder, Report};
use crate::alloc_util::try_vec_filled;
use crate::error::DecodeError;
use crate::metric::{DyadicSum, InternalCost, QaryObsCache};
use crate::search::TrialDisposition;
use alloc::vec::Vec;
use core::fmt;
use fgf::{Elem, Field};
use linear_code::code::{Code, Symbol};
use linear_code::decode::UniqueDecoder;
use softmetric::qary::QaryView;

/// Caller-owned reusable workspace for q-ary GMD decoding.
pub struct QaryWorkspace<D: UniqueDecoder> {
    cache: QaryObsCache<<D::Code as Code>::Field>,
    cand_word: Vec<Symbol<D::Code>>,
    best_word: Vec<Symbol<D::Code>>,
    inner: D::Workspace,
}

impl<D: UniqueDecoder> fmt::Debug for QaryWorkspace<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QaryWorkspace")
            .field("len", &self.cache.len)
            .finish_non_exhaustive()
    }
}

struct QaryContext<'a, F: Field> {
    cache: &'a mut QaryObsCache<F>,
    view: QaryView<'a, F>,
}

impl<F: Field> GmdContext<F> for QaryContext<'_, F> {
    fn is_integer_cost(&self) -> bool {
        false
    }

    fn erasable_count(&self) -> usize {
        self.cache.erasable_count
    }

    fn asc_order(&self) -> &[usize] {
        &self.cache.asc_order
    }

    fn hard_word(&self) -> &[Elem<F>] {
        &self.cache.hard
    }

    fn prepare_forney(&mut self, threshold: f32, min_distance: usize) -> (DyadicSum, DyadicSum) {
        self.cache.prepare_forney(threshold, min_distance)
    }

    fn score_candidate(&self, candidate: &[Elem<F>]) -> Option<InternalCost> {
        self.cache
            .score_candidate(self.view, candidate)
            .map(InternalCost::Dyadic)
    }

    fn check_forney(
        &self,
        candidate: &[Elem<F>],
        base_lhs: &DyadicSum,
        total_w: &DyadicSum,
    ) -> bool {
        self.cache.check_forney(candidate, base_lhs, total_w)
    }

    fn ensure_full_order(&mut self) {
        self.cache.ensure_full_order();
    }

    fn certifies_ml(
        &self,
        candidate: &[Elem<F>],
        score: InternalCost,
        min_distance: usize,
    ) -> bool {
        match score {
            InternalCost::Dyadic(ref s) => self.cache.certifies_ml(candidate, s, min_distance),
            InternalCost::Int(_) => unreachable!("q-ary GMD always uses dyadic costs"),
        }
    }
}

impl<'d, D: UniqueDecoder, P> Decoder<'d, D, P> {
    /// Prepare a reusable q-ary workspace for this decoder's code length and
    /// ambient field.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Engine`] when workspace capacity overflows or cannot
    /// be reserved, or [`DecodeError::Inner`] when the wrapped decoder's workspace
    /// preparation fails.
    pub fn qary_workspace(&self) -> Result<QaryWorkspace<D>, DecodeError<D::Error>> {
        let n = self.decoder.code().length();
        let cache = QaryObsCache::new(n)?;
        let cand_word = try_vec_filled(n, Elem::<<D::Code as Code>::Field>::ZERO)?;
        let best_word = try_vec_filled(n, Elem::<<D::Code as Code>::Field>::ZERO)?;
        let inner = self
            .decoder
            .decode_workspace()
            .map_err(DecodeError::Inner)?;
        Ok(QaryWorkspace {
            cache,
            cand_word,
            best_word,
            inner,
        })
    }

    /// Decode a normalized q-ary log-likelihood [`QaryView`] `observation` into
    /// `out` using a prepared [`QaryWorkspace`].
    ///
    /// On error, `out` retains its prior contents.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Engine`] with [`crate::error::Error::BudgetExhausted`]
    /// if the trial budget is exhausted before completion,
    /// [`crate::error::Error::NoCandidate`] if no acceptable supported candidate is
    /// found, or [`DecodeError::Inner`] if the classifier marks an inner decoder
    /// failure as [`TrialDisposition::Fatal`].
    ///
    /// # Panics
    ///
    /// Panics if `observation.rows()`, `out.len()`, or the prepared workspace
    /// length differs from `self.code().length()`.
    #[track_caller]
    pub fn decode_qary_into(
        &self,
        observation: QaryView<'_, <D::Code as Code>::Field>,
        out: &mut [Symbol<D::Code>],
        workspace: &mut QaryWorkspace<D>,
    ) -> Result<Report, DecodeError<D::Error>>
    where
        P: Fn(&D::Error) -> TrialDisposition,
    {
        let n = self.decoder.code().length();
        assert_eq!(
            observation.rows(),
            n,
            "gmd::Decoder::decode_qary_into: observation rows {} != code length {n}",
            observation.rows()
        );
        assert_eq!(
            out.len(),
            n,
            "gmd::Decoder::decode_qary_into: output length {} != code length {n}",
            out.len()
        );
        assert_eq!(
            workspace.cache.len, n,
            "gmd::Decoder::decode_qary_into: workspace prepared for length {}, expected {n}",
            workspace.cache.len
        );
        if n > 0 {
            let max_s = match self.config.schedule {
                super::Schedule::ParityMatched { min_distance, .. } => min_distance.get() - 1,
                super::Schedule::Consecutive { max_erasures } => max_erasures,
            };
            let _ = workspace.cache.ingest_partial_prefix(observation, max_s);
        }
        let mut ctx = QaryContext {
            cache: &mut workspace.cache,
            view: observation,
        };
        self.decode_with_context(
            &mut ctx,
            &mut workspace.cand_word,
            &mut workspace.best_word,
            &mut workspace.inner,
            out,
        )
    }
}
