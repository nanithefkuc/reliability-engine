//! Binary Chase soft-decision decoder over [`Gf1`].

use crate::alloc_util::try_vec_filled;
use crate::chase::config::{BinaryConfig, Pattern, PrefixStep};
use crate::error::{DecodeError, Error};
use crate::metric::{BinaryObsCache, InternalCost, LlrKind};
use crate::search::{
    Score, Termination, TrialDisposition, check_trial_budget, validate_min_distance,
};
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::marker::PhantomData;
use fgf::Elem;
use linear_code::code::{Code, Gf1};
use linear_code::decode::UniqueDecoder;
use softmetric::llr::Llr;

/// Outcome summary returned by a successful Chase decoding call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    /// Total number of inner hard-decoder invocations attempted.
    pub attempted_trials: usize,
    /// Number of inner hard-decoder invocations that succeeded.
    pub decoder_hits: usize,
    /// Number of decoded codewords consistent with all hard-support constraints.
    pub supported_candidates: usize,
    /// Effective number of least-reliable non-frozen coordinates perturbed.
    pub active_positions: usize,
    /// Exact reported likelihood discrepancy of the winning codeword.
    pub score: Score,
    /// Hamming weight of the perturbation pattern that produced the winning codeword.
    pub winning_perturbation: usize,
    /// Reason the Chase search terminated.
    pub termination: Termination,
    /// Whether the winning codeword was certified globally maximum-likelihood optimal.
    pub certified_ml: bool,
}

/// Reusable scratch buffers for [`BinaryDecoder`].
pub struct BinaryWorkspace<D: UniqueDecoder, L> {
    code_len: usize,
    cache: BinaryObsCache,
    test_word: Vec<Elem<Gf1>>,
    cand_word: Vec<Elem<Gf1>>,
    best_word: Vec<Elem<Gf1>>,
    selected_coords: Vec<usize>,
    gray_bits: Vec<u8>,
    counter_bits: Vec<u8>,
    inner: D::Workspace,
    _llr: PhantomData<L>,
}

impl<D: UniqueDecoder, L> fmt::Debug for BinaryWorkspace<D, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryWorkspace")
            .field("code_len", &self.code_len)
            .field("max_positions", &self.selected_coords.len())
            .finish_non_exhaustive()
    }
}

/// Binary Chase soft-decision decoder wrapping any binary [`UniqueDecoder`].
pub struct BinaryDecoder<'d, D, P> {
    decoder: &'d D,
    config: BinaryConfig,
    classifier: P,
}

impl<D: fmt::Debug, P> fmt::Debug for BinaryDecoder<'_, D, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryDecoder")
            .field("decoder", &self.decoder)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<'d, D, P> BinaryDecoder<'d, D, P>
where
    D: UniqueDecoder,
    D::Code: Code<Field = Gf1>,
{
    /// Returns the underlying linear code.
    #[inline]
    #[must_use]
    pub fn code(&self) -> &'d D::Code {
        self.decoder.code()
    }

    /// Returns a reference to the wrapped hard decoder.
    #[inline]
    #[must_use]
    pub const fn decoder(&self) -> &'d D {
        self.decoder
    }

    /// Returns the binary Chase configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> BinaryConfig {
        self.config
    }

    /// Allocate reusable workspace buffers sized for this decoder and LLR type `L`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Engine`] if workspace geometry overflows or fallible
    /// allocation fails, or [`DecodeError::Inner`] if preparing the wrapped
    /// decoder's workspace fails.
    pub fn workspace<L: Llr>(&self) -> Result<BinaryWorkspace<D, L>, DecodeError<D::Error>> {
        let n = self.decoder.code().length();
        let max_positions = self.config.pattern.positions();
        let cache = BinaryObsCache::new::<L>(n)?;
        let test_word = try_vec_filled(n, Elem::<Gf1>::ZERO)?;
        let cand_word = try_vec_filled(n, Elem::<Gf1>::ZERO)?;
        let best_word = try_vec_filled(n, Elem::<Gf1>::ZERO)?;
        let selected_coords = try_vec_filled(max_positions, 0usize)?;
        let gray_bits = try_vec_filled(max_positions, 0u8)?;
        let counter_bits = try_vec_filled(max_positions, 0u8)?;
        let inner_res = self.decoder.decode_workspace();
        let inner = inner_res.map_err(DecodeError::Inner)?;
        Ok(BinaryWorkspace {
            code_len: n,
            cache,
            test_word,
            cand_word,
            best_word,
            selected_coords,
            gray_bits,
            counter_bits,
            inner,
            _llr: PhantomData,
        })
    }
}

impl<'d, D, P> BinaryDecoder<'d, D, P>
where
    D: UniqueDecoder,
    D::Code: Code<Field = Gf1>,
    P: Fn(&D::Error) -> TrialDisposition,
{
    /// Construct a binary Chase decoder wrapping `decoder`.
    ///
    /// # Panics
    ///
    /// Panics if `config.pattern.positions() > decoder.code().length()`, or if
    /// `config.limits.min_distance` is invalid for the code length.
    #[track_caller]
    #[must_use]
    pub fn new(decoder: &'d D, config: BinaryConfig, classifier: P) -> Self {
        let n = decoder.code().length();
        let positions = config.pattern.positions();
        assert!(
            positions <= n,
            "chase::BinaryDecoder: positions ({positions}) exceeds code length ({n})"
        );
        validate_min_distance("chase::BinaryDecoder", config.limits.min_distance, n);
        Self {
            decoder,
            config,
            classifier,
        }
    }

    /// Decode a binary LLR `observation` into `out` using `workspace`.
    ///
    /// On any error, `out` retains its prior contents.
    ///
    /// # Errors
    ///
    /// - [`DecodeError::Engine`] with [`Error::BudgetExhausted`] if the configured
    ///   trial budget is exhausted before completion or certification.
    /// - [`DecodeError::Engine`] with [`Error::NoCandidate`] if no trial produces a
    ///   codeword consistent with infinite-reliability constraints.
    /// - [`DecodeError::Inner`] if the wrapped decoder returns an error classified
    ///   as [`TrialDisposition::Fatal`].
    ///
    /// # Panics
    ///
    /// Panics if `observation.len() != n`, `out.len() != n`, `workspace` was
    /// prepared for a different code length, or `workspace` cannot hold the
    /// configured perturbation positions.
    #[track_caller]
    pub fn decode_into<L: Llr>(
        &self,
        observation: &[L],
        out: &mut [Elem<Gf1>],
        workspace: &mut BinaryWorkspace<D, L>,
    ) -> Result<Report, DecodeError<D::Error>> {
        let n = self.decoder.code().length();
        let positions = self.config.pattern.positions();
        assert_eq!(
            observation.len(),
            n,
            "chase::BinaryDecoder::decode_into: observation length ({}) != code length ({n})",
            observation.len()
        );
        assert_eq!(
            out.len(),
            n,
            "chase::BinaryDecoder::decode_into: output length ({}) != code length ({n})",
            out.len()
        );
        assert_eq!(
            workspace.code_len, n,
            "chase::BinaryDecoder::decode_into: workspace code length ({}) != code length ({n})",
            workspace.code_len
        );
        assert!(
            workspace.selected_coords.len() >= positions,
            "chase::BinaryDecoder::decode_into: workspace supports at most {} positions, config requires {positions}",
            workspace.selected_coords.len()
        );
        let expected_pos = workspace.selected_coords.len();
        debug_assert_eq!(workspace.cache.kind, LlrKind::of::<L>());
        debug_assert_eq!(workspace.gray_bits.len(), expected_pos);
        debug_assert_eq!(workspace.counter_bits.len(), expected_pos);

        if n == 0 {
            return Ok(Report {
                attempted_trials: 0,
                decoder_hits: 0,
                supported_candidates: 0,
                active_positions: 0,
                score: InternalCost::zero(LlrKind::of::<L>().is_integer()).to_score(),
                winning_perturbation: 0,
                termination: Termination::CertifiedMl,
                certified_ml: true,
            });
        }

        let p_eff =
            workspace
                .cache
                .ingest_partial(observation, positions, &mut workspace.selected_coords);
        workspace
            .test_word
            .copy_from_slice(&workspace.cache.hard_elem);

        let mut state = BinarySearchState::new(p_eff);

        match self.config.pattern {
            Pattern::AllSubsets { .. } => {
                if p_eff <= 63 {
                    if let Some(report) = state.run_trial(self, 0, workspace)? {
                        out.copy_from_slice(&workspace.best_word);
                        return Ok(report);
                    }
                    let mut gray_mask = 0u64;
                    for step in 1u64..(1u64 << p_eff) {
                        let idx = step.trailing_zeros() as usize;
                        gray_mask ^= 1u64 << idx;
                        let weight = gray_mask.count_ones() as usize;
                        flip_gf1(&mut workspace.test_word[workspace.selected_coords[idx]]);
                        if let Some(report) = state.run_trial(self, weight, workspace)? {
                            out.copy_from_slice(&workspace.best_word);
                            return Ok(report);
                        }
                    }
                } else {
                    workspace.gray_bits[..p_eff].fill(0);
                    workspace.counter_bits[..p_eff].fill(0);
                    let mut weight = 0usize;

                    loop {
                        if let Some(report) = state.run_trial(self, weight, workspace)? {
                            out.copy_from_slice(&workspace.best_word);
                            return Ok(report);
                        }

                        let mut flip_idx = None;
                        for (idx, bit) in workspace.counter_bits[..p_eff].iter_mut().enumerate() {
                            if *bit == 0 {
                                *bit = 1;
                                flip_idx = Some(idx);
                                break;
                            }
                            *bit = 0;
                        }
                        let Some(idx) = flip_idx else {
                            break;
                        };

                        let next_bit = workspace.gray_bits[idx] ^ 1;
                        workspace.gray_bits[idx] = next_bit;
                        if next_bit == 1 {
                            weight += 1;
                        } else {
                            weight -= 1;
                        }
                        flip_gf1(&mut workspace.test_word[workspace.selected_coords[idx]]);
                    }
                }
            }
            Pattern::Prefixes { step, .. } => {
                if let Some(report) = state.run_trial(self, 0, workspace)? {
                    out.copy_from_slice(&workspace.best_word);
                    return Ok(report);
                }

                let mut cursor = 0usize;
                if matches!(step, PrefixStep::Odd) && p_eff >= 1 {
                    flip_gf1(&mut workspace.test_word[workspace.selected_coords[0]]);
                    cursor = 1;
                    if let Some(report) = state.run_trial(self, cursor, workspace)? {
                        out.copy_from_slice(&workspace.best_word);
                        return Ok(report);
                    }
                }

                let stride = match step {
                    PrefixStep::All => 1,
                    PrefixStep::Even | PrefixStep::Odd => 2,
                };
                while p_eff - cursor >= stride {
                    for &coord in &workspace.selected_coords[cursor..cursor + stride] {
                        flip_gf1(&mut workspace.test_word[coord]);
                    }
                    cursor += stride;
                    if let Some(report) = state.run_trial(self, cursor, workspace)? {
                        out.copy_from_slice(&workspace.best_word);
                        return Ok(report);
                    }
                }
            }
        }

        let report = state.finish()?;
        out.copy_from_slice(&workspace.best_word);
        Ok(report)
    }
}

struct BinarySearchState {
    attempted_trials: usize,
    decoder_hits: usize,
    supported_candidates: usize,
    active_positions: usize,
    best_score: Option<InternalCost>,
    winning_perturbation: usize,
}

impl BinarySearchState {
    fn new(active_positions: usize) -> Self {
        Self {
            attempted_trials: 0,
            decoder_hits: 0,
            supported_candidates: 0,
            active_positions,
            best_score: None,
            winning_perturbation: 0,
        }
    }

    fn run_trial<D, L, P>(
        &mut self,
        chase: &BinaryDecoder<'_, D, P>,
        perturbation_weight: usize,
        workspace: &mut BinaryWorkspace<D, L>,
    ) -> Result<Option<Report>, DecodeError<D::Error>>
    where
        D: UniqueDecoder,
        D::Code: Code<Field = Gf1>,
        P: Fn(&D::Error) -> TrialDisposition,
    {
        check_trial_budget(self.attempted_trials, chase.config.limits.max_trials)?;
        self.attempted_trials += 1;

        if let Err(err) = chase.decoder.decode_into(
            &workspace.test_word,
            &[],
            &mut workspace.cand_word,
            &mut workspace.inner,
        ) {
            return match (chase.classifier)(&err) {
                TrialDisposition::Miss => Ok(None),
                TrialDisposition::Fatal => Err(DecodeError::Inner(err)),
            };
        }

        self.decoder_hits += 1;
        if self.best_score.is_some() && workspace.cand_word == workspace.best_word {
            self.supported_candidates += 1;
            return Ok(None);
        }

        let Some(score) = workspace.cache.score_candidate(&workspace.cand_word) else {
            return Ok(None);
        };
        self.supported_candidates += 1;

        let (is_better, is_tie_or_better) = match self.best_score {
            None => (true, true),
            Some(prev) => match score.cmp_exact(&prev) {
                Ordering::Less => (true, true),
                Ordering::Equal => (false, true),
                Ordering::Greater => (false, false),
            },
        };

        if is_better {
            self.best_score = Some(score);
            self.winning_perturbation = perturbation_weight;
            workspace.best_word.copy_from_slice(&workspace.cand_word);
        }

        if !is_tie_or_better {
            return Ok(None);
        }
        let Some(d) = chase.config.limits.min_distance else {
            return Ok(None);
        };
        workspace.cache.ensure_full_order();
        if !workspace
            .cache
            .certifies_ml(&workspace.cand_word, score, d.get())
        {
            return Ok(None);
        }

        Ok(Some(Report {
            attempted_trials: self.attempted_trials,
            decoder_hits: self.decoder_hits,
            supported_candidates: self.supported_candidates,
            active_positions: self.active_positions,
            score: self.best_score.expect("incumbent exists").to_score(),
            winning_perturbation: self.winning_perturbation,
            termination: Termination::CertifiedMl,
            certified_ml: true,
        }))
    }

    fn finish<E>(self) -> Result<Report, DecodeError<E>> {
        let Some(score) = self.best_score else {
            return Err(DecodeError::Engine(Error::NoCandidate));
        };
        Ok(Report {
            attempted_trials: self.attempted_trials,
            decoder_hits: self.decoder_hits,
            supported_candidates: self.supported_candidates,
            active_positions: self.active_positions,
            score: score.to_score(),
            winning_perturbation: self.winning_perturbation,
            termination: Termination::SearchComplete,
            certified_ml: false,
        })
    }
}

#[inline]
fn flip_gf1(sym: &mut Elem<Gf1>) {
    *sym = Elem::<Gf1>::from_raw(sym.to_raw() ^ 1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::Limits;
    use alloc::{format, vec};
    use core::cell::RefCell;
    use core::num::NonZeroUsize;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum MockErr {
        Undecodable,
        Fatal,
    }

    #[derive(Debug)]
    struct MockCode {
        len: usize,
    }

    impl Code for MockCode {
        type Field = Gf1;

        fn length(&self) -> usize {
            self.len
        }
    }

    #[derive(Debug)]
    struct MockRepDecoder {
        code: MockCode,
        radius: usize,
        fail_alloc: bool,
        fail_decode: bool,
        trials: RefCell<Vec<Vec<u8>>>,
    }

    impl MockRepDecoder {
        fn new(len: usize, radius: usize) -> Self {
            Self {
                code: MockCode { len },
                radius,
                fail_alloc: false,
                fail_decode: false,
                trials: RefCell::new(Vec::new()),
            }
        }
    }

    impl UniqueDecoder for MockRepDecoder {
        type Code = MockCode;
        type Workspace = usize;
        type Error = MockErr;
        type Report = ();

        fn code(&self) -> &Self::Code {
            &self.code
        }

        fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error> {
            if self.fail_alloc {
                return Err(MockErr::Fatal);
            }
            Ok(self.code.len)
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
            assert_eq!(*workspace, self.code.len);
            assert!(erased.is_empty());
            if self.fail_decode {
                return Err(MockErr::Fatal);
            }
            let mut bits = Vec::with_capacity(received.len());
            for s in received {
                bits.push(u8::from(!s.is_zero()));
            }
            self.trials.borrow_mut().push(bits);
            let ones = received.iter().filter(|s| !s.is_zero()).count();
            let zeros = self.code.len - ones;
            if ones <= self.radius {
                out.fill(Elem::<Gf1>::ZERO);
                Ok(())
            } else if zeros <= self.radius {
                out.fill(Elem::<Gf1>::ONE);
                Ok(())
            } else {
                Err(MockErr::Undecodable)
            }
        }
    }

    fn classify(err: &MockErr) -> TrialDisposition {
        match err {
            MockErr::Undecodable => TrialDisposition::Miss,
            MockErr::Fatal => TrialDisposition::Fatal,
        }
    }

    #[test]
    fn accessors_debug_and_workspace_error() {
        let mut inner = MockRepDecoder::new(3, 1);
        inner.fail_alloc = true;
        let cfg = BinaryConfig::chase_ii(2);
        {
            let chase = BinaryDecoder::new(&inner, cfg, classify);
            assert_eq!(chase.code().length(), 3);
            assert_eq!(chase.decoder().radius, 1);
            assert_eq!(chase.config(), cfg);
            assert!(!format!("{chase:?}").is_empty());
            assert_eq!(
                chase.workspace::<i8>().unwrap_err(),
                DecodeError::Inner(MockErr::Fatal)
            );
        }

        inner.fail_alloc = false;
        let chase = BinaryDecoder::new(&inner, cfg, classify);
        let ws = chase.workspace::<i8>().unwrap();
        assert!(!format!("{ws:?}").is_empty());
    }

    #[test]
    fn length_zero_returns_certified_ml_without_inner_trials() {
        let inner = MockRepDecoder::new(0, 0);
        let chase = BinaryDecoder::new(&inner, BinaryConfig::chase_ii(0), classify);

        let mut ws_i8 = chase.workspace::<i8>().unwrap();
        let rep_i8 = chase.decode_into(&[], &mut [], &mut ws_i8).unwrap();
        assert_eq!(rep_i8.attempted_trials, 0);
        assert_eq!(rep_i8.score, Score::Integer(0));
        assert_eq!(rep_i8.termination, Termination::CertifiedMl);
        assert!(rep_i8.certified_ml);

        let mut ws_f32 = chase.workspace::<f32>().unwrap();
        let rep_f32 = chase.decode_into(&[], &mut [], &mut ws_f32).unwrap();
        assert_eq!(rep_f32.score.as_f64().to_bits(), 0.0f64.to_bits());
        assert_eq!(rep_f32.termination, Termination::CertifiedMl);
        assert!(inner.trials.borrow().is_empty());
    }

    #[test]
    fn gray_code_all_subsets_and_certified_ml() {
        let inner = MockRepDecoder::new(5, 1);
        let d = NonZeroUsize::new(5).unwrap();
        let limits = Limits::unbounded().with_min_distance(d);
        let cfg = BinaryConfig::chase_ii(3).with_limits(limits);
        let chase = BinaryDecoder::new(&inner, cfg, classify);
        let mut ws = chase.workspace::<i8>().unwrap();

        let obs = [127i8, 127i8, -1i8, -2i8, -3i8];
        let mut out = [Elem::<Gf1>::ONE; 5];
        let report = chase.decode_into(&obs, &mut out, &mut ws).unwrap();

        assert_eq!(out, [Elem::<Gf1>::ZERO; 5]);
        assert_eq!(report.active_positions, 3);
        assert_eq!(report.attempted_trials, 3);
        assert_eq!(report.decoder_hits, 1);
        assert_eq!(report.supported_candidates, 1);
        assert_eq!(report.score, Score::Integer(6));
        assert_eq!(report.winning_perturbation, 2);
        assert_eq!(report.termination, Termination::CertifiedMl);
        assert!(report.certified_ml);
    }

    #[test]
    fn all_subsets_exhaustive_search_prefers_strictly_better_candidate() {
        // Radius 0 repetition of length 3: exhaust all 8 subsets of 3 positions.
        // Hard = [0, 1, 1]; all-1 costs 1 (coord 0), all-0 costs 2+3=5 -> all-1 wins!
        let inner = MockRepDecoder::new(3, 0);
        let chase = BinaryDecoder::new(&inner, BinaryConfig::chase_ii(3), classify);
        let mut ws = chase.workspace::<i8>().unwrap();

        let obs = [1i8, -2i8, -3i8];
        let mut out = [Elem::<Gf1>::ZERO; 3];
        let report = chase.decode_into(&obs, &mut out, &mut ws).unwrap();
        assert_eq!(out, [Elem::<Gf1>::ONE; 3]);
        assert_eq!(report.attempted_trials, 8);
        assert_eq!(report.decoder_hits, 2);
        assert_eq!(report.supported_candidates, 2);
        assert_eq!(report.score, Score::Integer(1));
        assert_eq!(report.winning_perturbation, 1);
        assert_eq!(report.termination, Termination::SearchComplete);
        assert!(!report.certified_ml);
    }

    #[test]
    fn prefixes_schedules_include_zero_first() {
        let inner = MockRepDecoder::new(4, 0);

        let cfg_all = BinaryConfig::prefixes(3, PrefixStep::All);
        let dec_all = BinaryDecoder::new(&inner, cfg_all, classify);
        let mut ws = dec_all.workspace::<i16>().unwrap();
        let obs = [10i16, 2i16, 3i16, 4i16];
        let mut out = [Elem::<Gf1>::ONE; 4];
        let rep_all = dec_all.decode_into(&obs, &mut out, &mut ws).unwrap();
        assert_eq!(rep_all.attempted_trials, 4);
        assert_eq!(
            *inner.trials.borrow(),
            vec![
                vec![0, 0, 0, 0],
                vec![0, 1, 0, 0],
                vec![0, 1, 1, 0],
                vec![0, 1, 1, 1],
            ]
        );

        inner.trials.borrow_mut().clear();
        let cfg_even = BinaryConfig::prefixes(4, PrefixStep::Even);
        let dec_even = BinaryDecoder::new(&inner, cfg_even, classify);
        let mut ws_even = dec_even.workspace::<i16>().unwrap();
        let rep_even = dec_even.decode_into(&obs, &mut out, &mut ws_even).unwrap();
        assert_eq!(rep_even.attempted_trials, 3);
        assert_eq!(
            *inner.trials.borrow(),
            vec![vec![0, 0, 0, 0], vec![0, 1, 1, 0], vec![1, 1, 1, 1]]
        );

        inner.trials.borrow_mut().clear();
        let cfg_odd = BinaryConfig::prefixes(4, PrefixStep::Odd);
        let dec_odd = BinaryDecoder::new(&inner, cfg_odd, classify);
        let mut ws_odd = dec_odd.workspace::<i16>().unwrap();
        let rep_odd = dec_odd.decode_into(&obs, &mut out, &mut ws_odd).unwrap();
        assert_eq!(rep_odd.attempted_trials, 3);
        assert_eq!(
            *inner.trials.borrow(),
            vec![vec![0, 0, 0, 0], vec![0, 1, 0, 0], vec![0, 1, 1, 1]]
        );
    }

    #[test]
    fn large_positions_above_64_bounded_by_budget() {
        let inner = MockRepDecoder::new(72, 0);
        let max_t = NonZeroUsize::new(5).unwrap();
        let limits = Limits::unbounded().with_max_trials(max_t);
        let cfg = BinaryConfig::chase_ii(70).with_limits(limits);
        let chase = BinaryDecoder::new(&inner, cfg, classify);
        let mut ws = chase.workspace::<i8>().unwrap();

        let mut obs = [5i8; 72];
        obs[0] = -1;
        let sentinel = [Elem::<Gf1>::ONE; 72];
        let mut out = sentinel;
        let err = chase.decode_into(&obs, &mut out, &mut ws).unwrap_err();
        let expected = DecodeError::Engine(Error::BudgetExhausted { attempted: 5 });
        assert_eq!(err, expected);
        assert_eq!(out, sentinel);
    }

    #[test]
    fn transactionality_on_no_candidate_and_fatal_and_unsupported() {
        let inner = MockRepDecoder::new(3, 1);
        let chase = BinaryDecoder::new(&inner, BinaryConfig::chase_ii(2), classify);
        let mut ws = chase.workspace::<i8>().unwrap();
        let obs = [127i8, -127i8, -127i8];
        let sentinel = [Elem::<Gf1>::ONE, Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE];
        let mut out = sentinel;
        let err = chase.decode_into(&obs, &mut out, &mut ws).unwrap_err();
        assert_eq!(err, DecodeError::Engine(Error::NoCandidate));
        assert_eq!(out, sentinel);

        let mut fatal_inner = MockRepDecoder::new(3, 1);
        fatal_inner.fail_decode = true;
        let fatal_chase = BinaryDecoder::new(&fatal_inner, BinaryConfig::chase_ii(1), classify);
        let mut fws = fatal_chase.workspace::<f32>().unwrap();
        let err = fatal_chase
            .decode_into(&[1.0f32, 2.0, 3.0], &mut out, &mut fws)
            .unwrap_err();
        assert_eq!(err, DecodeError::Inner(MockErr::Fatal));
        assert_eq!(out, sentinel);
    }

    #[test]
    #[should_panic(expected = "positions (4) exceeds code length (3)")]
    fn panics_when_positions_exceed_code_length() {
        let inner = MockRepDecoder::new(3, 1);
        let _ = BinaryDecoder::new(&inner, BinaryConfig::chase_ii(4), classify);
    }

    #[test]
    #[should_panic(expected = "workspace code length")]
    fn panics_on_incompatible_workspace_len() {
        let d3 = MockRepDecoder::new(3, 1);
        let d4 = MockRepDecoder::new(4, 1);
        let c3 = BinaryDecoder::new(&d3, BinaryConfig::chase_ii(1), classify);
        let c4 = BinaryDecoder::new(&d4, BinaryConfig::chase_ii(1), classify);
        let mut ws3 = c3.workspace::<i8>().unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 4];
        let _ = c4.decode_into(&[1i8; 4], &mut out, &mut ws3);
    }

    #[test]
    #[should_panic(expected = "workspace supports at most 1 positions")]
    fn panics_on_insufficient_workspace_positions() {
        let inner = MockRepDecoder::new(4, 1);
        let c1 = BinaryDecoder::new(&inner, BinaryConfig::chase_ii(1), classify);
        let c3 = BinaryDecoder::new(&inner, BinaryConfig::chase_ii(3), classify);
        let mut ws1 = c1.workspace::<i8>().unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 4];
        let _ = c3.decode_into(&[1i8; 4], &mut out, &mut ws1);
    }

    #[test]
    fn zero_positions_duplicate_hits_ties_and_large_positions() {
        // p = 0 (select_k == 0) with and without min_distance.
        let inner5 = MockRepDecoder::new(5, 1);
        let c0_unbounded = BinaryDecoder::new(&inner5, BinaryConfig::chase_ii(0), classify);
        let mut ws0 = c0_unbounded.workspace::<i8>().unwrap();
        let mut out5 = [Elem::<Gf1>::ONE; 5];
        let rep0 = c0_unbounded
            .decode_into(&[10i8, 10, 10, 10, -1], &mut out5, &mut ws0)
            .unwrap();
        assert_eq!(out5, [Elem::<Gf1>::ZERO; 5]);
        assert_eq!(rep0.attempted_trials, 1);
        assert_eq!(rep0.score, Score::Integer(1));
        assert_eq!(rep0.termination, Termination::SearchComplete);

        let d5 = NonZeroUsize::new(5).unwrap();
        let c0_ml = BinaryDecoder::new(
            &inner5,
            BinaryConfig::chase_ii(0).with_limits(Limits::unbounded().with_min_distance(d5)),
            classify,
        );
        let rep0_ml = c0_ml
            .decode_into(&[10i8, 10, 10, 10, -1], &mut out5, &mut ws0)
            .unwrap();
        assert_eq!(rep0_ml.termination, Termination::CertifiedMl);
        assert!(rep0_ml.certified_ml);

        // Duplicate cand_word == best_word fast-path (uncertified incumbent matched again).
        let c3_dup = BinaryDecoder::new(&inner5, BinaryConfig::chase_ii(3), classify);
        let mut ws3 = c3_dup.workspace::<i8>().unwrap();
        let rep_dup = c3_dup
            .decode_into(&[10i8, 10, 2, 3, -1], &mut out5, &mut ws3)
            .unwrap();
        assert_eq!(out5, [Elem::<Gf1>::ZERO; 5]);
        assert_eq!(rep_dup.attempted_trials, 8);
        assert_eq!(rep_dup.decoder_hits, rep_dup.supported_candidates);
        assert!(rep_dup.decoder_hits >= 2);
        assert_eq!(rep_dup.winning_perturbation, 0);
        assert_eq!(rep_dup.score, Score::Integer(1));

        // Tie score between distinct codewords (0^6 vs 1^6) where e == d fails ML certification.
        let inner6 = MockRepDecoder::new(6, 1);
        let d3 = NonZeroUsize::new(3).unwrap();
        let c6_tie = BinaryDecoder::new(
            &inner6,
            BinaryConfig::chase_ii(6).with_limits(Limits::unbounded().with_min_distance(d3)),
            classify,
        );
        let mut ws6 = c6_tie.workspace::<i8>().unwrap();
        let mut out6 = [Elem::<Gf1>::ONE; 6];
        let rep_tie = c6_tie
            .decode_into(&[2i8, 2, 2, -2, -2, -2], &mut out6, &mut ws6)
            .unwrap();
        assert_eq!(rep_tie.score, Score::Integer(6));
        assert_eq!(rep_tie.termination, Termination::SearchComplete);

        // Large positions (> 16, <= 63) exercising select_k > 16 and lazy ensure_full_order.
        let inner24 = MockRepDecoder::new(24, 1);
        let d24 = NonZeroUsize::new(24).unwrap();
        let max6 = NonZeroUsize::new(6).unwrap();
        let c20_all = BinaryDecoder::new(
            &inner24,
            BinaryConfig::chase_ii(20).with_limits(Limits::unbounded().with_max_trials(max6)),
            classify,
        );
        let mut ws20 = c20_all.workspace::<i8>().unwrap();
        let mut obs24 = [5i8; 24];
        obs24[0] = -1;
        let mut out24 = [Elem::<Gf1>::ONE; 24];
        let err20 = c20_all
            .decode_into(&obs24, &mut out24, &mut ws20)
            .unwrap_err();
        let expected20 = DecodeError::Engine(Error::BudgetExhausted { attempted: 6 });
        assert_eq!(err20, expected20);

        // Clear all errors via PrefixStep::All with positions > 16 and min_distance certification.
        let c20_pre = BinaryDecoder::new(
            &inner24,
            BinaryConfig::prefixes(20, PrefixStep::All)
                .with_limits(Limits::unbounded().with_min_distance(d24)),
            classify,
        );
        obs24[1] = -2;
        obs24[2] = -3;
        let rep20 = c20_pre.decode_into(&obs24, &mut out24, &mut ws20).unwrap();
        assert_eq!(out24, [Elem::<Gf1>::ZERO; 24]);
        assert_eq!(rep20.attempted_trials, 3);
        assert_eq!(rep20.winning_perturbation, 2);
        assert_eq!(rep20.termination, Termination::CertifiedMl);
        assert!(rep20.certified_ml);
    }
}
