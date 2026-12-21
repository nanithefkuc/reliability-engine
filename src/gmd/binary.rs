//! GMD decoder struct, shared trial loop, report, and binary decoding surface.

use super::config::ErasureSchedule;
use super::{Config, Decision, Schedule};
use crate::alloc_util::try_vec_filled;
use crate::error::{DecodeError, Error};
use crate::metric::{BinaryObsCache, DyadicSum, InternalCost};
use crate::search::{
    Score, Termination, TrialDisposition, check_trial_budget, validate_min_distance,
};
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::marker::PhantomData;
use core::num::NonZeroUsize;
use fgf::{Elem, Field};
use linear_code::code::{Code, Gf1, Symbol};
use linear_code::decode::UniqueDecoder;
use softmetric::llr::Llr;

/// Summary report returned by a successful GMD decoding call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    /// Total hard-decoder trials attempted (including misses).
    pub attempted_trials: usize,
    /// Number of trials where the wrapped hard decoder returned `Ok`.
    pub decoder_hits: usize,
    /// Number of decoded candidates that satisfied all hard support constraints.
    pub supported_candidates: usize,
    /// Erasure count `s` of the trial that produced the winning codeword.
    pub winning_erasures: usize,
    /// Exact likelihood discrepancy [`Score`] of the winning codeword.
    pub score: Score,
    /// Reason the GMD decoding run terminated ([`Termination`]).
    pub termination: Termination,
    /// `true` iff global maximum-likelihood optimality was certified under the
    /// code's support constraints (`termination == Termination::CertifiedMl`).
    pub certified_ml: bool,
}

/// Caller-owned reusable workspace for binary GMD decoding.
pub struct BinaryWorkspace<D: UniqueDecoder, L> {
    cache: BinaryObsCache,
    hard_word: Vec<Elem<Gf1>>,
    cand_word: Vec<Elem<Gf1>>,
    best_word: Vec<Elem<Gf1>>,
    inner: D::Workspace,
    _llr: PhantomData<fn() -> L>,
}

impl<D: UniqueDecoder, L> fmt::Debug for BinaryWorkspace<D, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryWorkspace")
            .field("len", &self.cache.len)
            .finish_non_exhaustive()
    }
}

/// Internal observation-cache adapter shared by binary and q-ary GMD loops.
pub(super) trait GmdContext<F: Field> {
    fn is_integer_cost(&self) -> bool;
    fn erasable_count(&self) -> usize;
    fn asc_order(&self) -> &[usize];
    fn hard_word(&self) -> &[Elem<F>];
    fn prepare_forney(&mut self, threshold: f32, min_distance: usize) -> (DyadicSum, DyadicSum);
    fn score_candidate(&self, candidate: &[Elem<F>]) -> Option<InternalCost>;
    fn check_forney(
        &self,
        candidate: &[Elem<F>],
        base_lhs: &DyadicSum,
        total_w: &DyadicSum,
    ) -> bool;
    fn ensure_full_order(&mut self);
    fn certifies_ml(&self, candidate: &[Elem<F>], score: InternalCost, min_distance: usize)
    -> bool;
}

struct BinaryContext<'a> {
    cache: &'a mut BinaryObsCache,
    hard_word: &'a [Elem<Gf1>],
}

impl GmdContext<Gf1> for BinaryContext<'_> {
    fn is_integer_cost(&self) -> bool {
        self.cache.kind.is_integer()
    }

    fn erasable_count(&self) -> usize {
        self.cache.erasable_count
    }

    fn asc_order(&self) -> &[usize] {
        &self.cache.asc_order
    }

    fn hard_word(&self) -> &[Elem<Gf1>] {
        self.hard_word
    }

    fn prepare_forney(&mut self, threshold: f32, min_distance: usize) -> (DyadicSum, DyadicSum) {
        self.cache.prepare_forney(threshold, min_distance)
    }

    fn score_candidate(&self, candidate: &[Elem<Gf1>]) -> Option<InternalCost> {
        self.cache.score_candidate(candidate)
    }

    fn check_forney(
        &self,
        candidate: &[Elem<Gf1>],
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
        candidate: &[Elem<Gf1>],
        score: InternalCost,
        min_distance: usize,
    ) -> bool {
        self.cache.certifies_ml(candidate, score, min_distance)
    }
}

/// Generalized Minimum Distance (GMD) soft-decision decoding engine wrapping
/// a [`UniqueDecoder`].
pub struct Decoder<'d, D: UniqueDecoder, P> {
    pub(super) decoder: &'d D,
    pub(super) config: Config,
    pub(super) classifier: P,
}

impl<D: UniqueDecoder, P: Clone> Clone for Decoder<'_, D, P> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            decoder: self.decoder,
            config: self.config,
            classifier: self.classifier.clone(),
        }
    }
}

impl<D: UniqueDecoder, P: Copy> Copy for Decoder<'_, D, P> {}

impl<D: UniqueDecoder, P> fmt::Debug for Decoder<'_, D, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("length", &self.decoder.code().length())
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<'d, D: UniqueDecoder, P> Decoder<'d, D, P> {
    /// Construct a GMD decoder wrapping `decoder`, configured by [`Config`],
    /// using `classifier` to distinguish [`TrialDisposition::Miss`] from
    /// [`TrialDisposition::Fatal`] inner errors.
    ///
    /// # Panics
    ///
    /// Panics on inconsistent or out-of-range configuration relative to the
    /// code length `n = decoder.code().length()`:
    /// - For `n == 0`: requires `limits.min_distance == None`,
    ///   [`Schedule::Consecutive`] with `max_erasures == 0`, and [`Decision::Likelihood`].
    /// - For `n > 0`: requires `limits.min_distance` (when `Some`) in `1..=n`,
    ///   `Schedule::ParityMatched { min_distance, .. }` in `1..=n` (and equal to
    ///   `limits.min_distance` when both are provided),
    ///   `Schedule::Consecutive { max_erasures }` in `0..=n`, and for
    ///   `Decision::Forney { threshold }`, a finite positive `threshold` paired
    ///   with [`Schedule::ParityMatched`].
    #[track_caller]
    #[must_use]
    pub fn new(decoder: &'d D, config: Config, classifier: P) -> Self
    where
        P: Fn(&D::Error) -> TrialDisposition,
    {
        let n = decoder.code().length();
        validate_min_distance("gmd::Decoder", config.limits.min_distance, n);
        if n == 0 {
            assert!(
                matches!(config.schedule, Schedule::Consecutive { max_erasures: 0 }),
                "gmd::Decoder: length-0 code requires Schedule::Consecutive {{ max_erasures: 0 }}"
            );
            assert!(
                matches!(config.decision, Decision::Likelihood),
                "gmd::Decoder: length-0 code requires Decision::Likelihood"
            );
        } else {
            match config.schedule {
                Schedule::ParityMatched { min_distance, .. } => {
                    assert!(
                        min_distance.get() <= n,
                        "gmd::Decoder: schedule min_distance {} exceeds code length {n}",
                        min_distance.get()
                    );
                    if let Some(limits_d) = config.limits.min_distance {
                        assert_eq!(
                            limits_d,
                            min_distance,
                            "gmd::Decoder: limits.min_distance {} contradicts schedule min_distance {}",
                            limits_d.get(),
                            min_distance.get()
                        );
                    }
                }
                Schedule::Consecutive { max_erasures } => {
                    assert!(
                        max_erasures <= n,
                        "gmd::Decoder: max_erasures {max_erasures} exceeds code length {n}"
                    );
                }
            }
            if let Decision::Forney { threshold } = config.decision {
                assert!(
                    threshold.is_finite() && threshold > 0.0,
                    "gmd::Decoder: Forney threshold {threshold} must be finite and positive"
                );
                assert!(
                    matches!(config.schedule, Schedule::ParityMatched { .. }),
                    "gmd::Decoder: Decision::Forney requires Schedule::ParityMatched"
                );
            }
        }
        Self {
            decoder,
            config,
            classifier,
        }
    }

    /// Borrow the underlying linear code via [`UniqueDecoder::code`].
    #[inline]
    #[must_use]
    pub fn code(&self) -> &D::Code {
        self.decoder.code()
    }

    /// Borrow this decoder's [`Config`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &Config {
        &self.config
    }

    /// Prepare a reusable binary workspace for this decoder's code length and
    /// LLR scalar type `L`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Engine`] when workspace capacity overflows or cannot
    /// be reserved, or [`DecodeError::Inner`] when the wrapped decoder's workspace
    /// preparation fails.
    pub fn binary_workspace<L: Llr>(&self) -> Result<BinaryWorkspace<D, L>, DecodeError<D::Error>>
    where
        D::Code: Code<Field = Gf1>,
    {
        let n = self.decoder.code().length();
        let cache = BinaryObsCache::new::<L>(n)?;
        let hard_word = try_vec_filled(n, Elem::<Gf1>::ZERO)?;
        let cand_word = try_vec_filled(n, Elem::<Gf1>::ZERO)?;
        let best_word = try_vec_filled(n, Elem::<Gf1>::ZERO)?;
        let inner = self
            .decoder
            .decode_workspace()
            .map_err(DecodeError::Inner)?;
        Ok(BinaryWorkspace {
            cache,
            hard_word,
            cand_word,
            best_word,
            inner,
            _llr: PhantomData,
        })
    }

    /// Decode a binary [`Llr`] `observation` into `out` using a prepared
    /// [`BinaryWorkspace`].
    ///
    /// On error, `out` retains its prior contents.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Engine`] with [`Error::BudgetExhausted`] if the
    /// trial budget is exhausted before completion, [`Error::NoCandidate`] if
    /// no acceptable supported candidate is found, or [`DecodeError::Inner`] if
    /// the classifier marks an inner decoder failure as
    /// [`TrialDisposition::Fatal`].
    ///
    /// # Panics
    ///
    /// Panics if `observation.len()`, `out.len()`, or the prepared workspace
    /// length differs from `self.code().length()`.
    #[track_caller]
    pub fn decode_binary_into<L: Llr>(
        &self,
        observation: &[L],
        out: &mut [Symbol<D::Code>],
        workspace: &mut BinaryWorkspace<D, L>,
    ) -> Result<Report, DecodeError<D::Error>>
    where
        D::Code: Code<Field = Gf1>,
        P: Fn(&D::Error) -> TrialDisposition,
    {
        let n = self.decoder.code().length();
        assert_eq!(
            observation.len(),
            n,
            "gmd::Decoder::decode_binary_into: observation length {} != code length {n}",
            observation.len()
        );
        assert_eq!(
            out.len(),
            n,
            "gmd::Decoder::decode_binary_into: output length {} != code length {n}",
            out.len()
        );
        assert_eq!(
            workspace.cache.len, n,
            "gmd::Decoder::decode_binary_into: workspace prepared for length {}, expected {n}",
            workspace.cache.len
        );
        if n > 0 {
            workspace.cache.ingest(observation);
            for (dst, &bit) in workspace.hard_word.iter_mut().zip(&workspace.cache.hard) {
                *dst = if bit == 0 {
                    Elem::<Gf1>::ZERO
                } else {
                    Elem::<Gf1>::ONE
                };
            }
        }
        let mut ctx = BinaryContext {
            cache: &mut workspace.cache,
            hard_word: &workspace.hard_word,
        };
        self.decode_with_context(
            &mut ctx,
            &mut workspace.cand_word,
            &mut workspace.best_word,
            &mut workspace.inner,
            out,
        )
    }

    pub(super) fn decode_with_context<C>(
        &self,
        ctx: &mut C,
        cand_word: &mut [Symbol<D::Code>],
        best_word: &mut [Symbol<D::Code>],
        inner: &mut D::Workspace,
        out: &mut [Symbol<D::Code>],
    ) -> Result<Report, DecodeError<D::Error>>
    where
        P: Fn(&D::Error) -> TrialDisposition,
        C: GmdContext<<D::Code as Code>::Field>,
    {
        let n = self.decoder.code().length();
        if n == 0 {
            return Ok(Report {
                attempted_trials: 0,
                decoder_hits: 0,
                supported_candidates: 0,
                winning_erasures: 0,
                score: InternalCost::zero(ctx.is_integer_cost()).to_score(),
                termination: Termination::CertifiedMl,
                certified_ml: true,
            });
        }

        let cert_d = match self.config.schedule {
            Schedule::ParityMatched { min_distance, .. } => Some(min_distance.get()),
            Schedule::Consecutive { .. } => self.config.limits.min_distance.map(NonZeroUsize::get),
        };
        let forney = match self.config.decision {
            Decision::Likelihood => None,
            Decision::Forney { threshold } => {
                let d = cert_d.expect("Decision::Forney validated with Schedule::ParityMatched");
                Some(ctx.prepare_forney(threshold, d))
            }
        };

        let mut attempted_trials = 0usize;
        let mut decoder_hits = 0usize;
        let mut supported_candidates = 0usize;
        let mut best: Option<(InternalCost, usize)> = None;
        let mut has_prev_forney = false;

        let erasable = ctx.erasable_count();
        for s in ErasureSchedule::new(self.config.schedule, erasable) {
            check_trial_budget(attempted_trials, self.config.limits.max_trials)?;
            attempted_trials += 1;

            let erased = &ctx.asc_order()[..s];
            if let Err(err) = self
                .decoder
                .decode_into(ctx.hard_word(), erased, cand_word, inner)
            {
                match (self.classifier)(&err) {
                    TrialDisposition::Miss => continue,
                    TrialDisposition::Fatal => return Err(DecodeError::Inner(err)),
                }
            }
            decoder_hits += 1;

            if forney.is_some() {
                if has_prev_forney && cand_word == best_word {
                    supported_candidates += 1;
                    continue;
                }
            } else if best.is_some() && cand_word == best_word {
                supported_candidates += 1;
                continue;
            }

            let Some(cand_cost) = ctx.score_candidate(cand_word) else {
                continue;
            };
            supported_candidates += 1;

            if let Some((ref base_lhs, ref total_w)) = forney {
                if ctx.check_forney(cand_word, base_lhs, total_w) {
                    out.copy_from_slice(cand_word);
                    return Ok(Report {
                        attempted_trials,
                        decoder_hits,
                        supported_candidates,
                        winning_erasures: s,
                        score: cand_cost.to_score(),
                        termination: Termination::CertifiedForney,
                        certified_ml: false,
                    });
                }
                best_word.copy_from_slice(cand_word);
                has_prev_forney = true;
                continue;
            }

            let check_cert = match best {
                None => {
                    best = Some((cand_cost, s));
                    best_word.copy_from_slice(cand_word);
                    true
                }
                Some((best_cost, _)) => match cand_cost.cmp_exact(&best_cost) {
                    Ordering::Less => {
                        best = Some((cand_cost, s));
                        best_word.copy_from_slice(cand_word);
                        true
                    }
                    Ordering::Equal => true,
                    Ordering::Greater => false,
                },
            };

            if check_cert && let Some(d) = cert_d {
                ctx.ensure_full_order();
                if ctx.certifies_ml(cand_word, cand_cost, d) {
                    let (best_cost, winning_erasures) = best.expect("incumbent initialized");
                    out.copy_from_slice(best_word);
                    return Ok(Report {
                        attempted_trials,
                        decoder_hits,
                        supported_candidates,
                        winning_erasures,
                        score: best_cost.to_score(),
                        termination: Termination::CertifiedMl,
                        certified_ml: true,
                    });
                }
            }
        }

        if forney.is_some() {
            return Err(DecodeError::Engine(Error::NoCandidate));
        }

        let Some((best_cost, winning_erasures)) = best else {
            return Err(DecodeError::Engine(Error::NoCandidate));
        };
        out.copy_from_slice(best_word);
        Ok(Report {
            attempted_trials,
            decoder_hits,
            supported_candidates,
            winning_erasures,
            score: best_cost.to_score(),
            termination: Termination::SearchComplete,
            certified_ml: false,
        })
    }
}
