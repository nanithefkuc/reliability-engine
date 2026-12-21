//! Q-ary Chase soft-decision decoder over finite-field linear codes.

use crate::alloc_util::{checked_mul, try_vec_filled};
use crate::chase::Report;
use crate::chase::config::QaryConfig;
use crate::error::{DecodeError, Error};
use crate::metric::{DyadicSum, QaryObsCache};
use crate::search::{
    Score, Termination, TrialDisposition, check_trial_budget, validate_min_distance,
};
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use fgf::{Elem, Field, FieldElem};
use linear_code::code::Code;
use linear_code::decode::UniqueDecoder;
use softmetric::ops::select_top_indices;
use softmetric::qary::QaryView;

/// Reusable scratch buffers for [`QaryDecoder`].
pub struct QaryWorkspace<D: UniqueDecoder> {
    code_len: usize,
    max_positions: usize,
    max_retained: usize,
    cache: QaryObsCache<<D::Code as Code>::Field>,
    test_word: Vec<Elem<<D::Code as Code>::Field>>,
    cand_word: Vec<Elem<<D::Code as Code>::Field>>,
    best_word: Vec<Elem<<D::Code as Code>::Field>>,
    selected_coords: Vec<usize>,
    radices: Vec<usize>,
    digits: Vec<usize>,
    alt_syms: Vec<Elem<<D::Code as Code>::Field>>,
    top_idx: Vec<usize>,
    inner: D::Workspace,
}

impl<D: UniqueDecoder> fmt::Debug for QaryWorkspace<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QaryWorkspace")
            .field("code_len", &self.code_len)
            .field("max_positions", &self.max_positions)
            .field("max_retained", &self.max_retained)
            .finish_non_exhaustive()
    }
}

/// Q-ary Chase soft-decision decoder wrapping any [`UniqueDecoder`].
pub struct QaryDecoder<'d, D, P> {
    decoder: &'d D,
    config: QaryConfig,
    classifier: P,
}

impl<D: fmt::Debug, P> fmt::Debug for QaryDecoder<'_, D, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QaryDecoder")
            .field("decoder", &self.decoder)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<'d, D, P> QaryDecoder<'d, D, P>
where
    D: UniqueDecoder,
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

    /// Returns the q-ary Chase configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> QaryConfig {
        self.config
    }

    /// Allocate reusable workspace buffers sized for this decoder and field order.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Engine`] if the field order or workspace geometry
    /// exceeds representable capacity or fallible allocation fails, or
    /// [`DecodeError::Inner`] if preparing the wrapped decoder's workspace fails.
    pub fn workspace(&self) -> Result<QaryWorkspace<D>, DecodeError<D::Error>> {
        let n = self.decoder.code().length();
        let max_positions = self.config.positions;
        let max_retained = self.config.retained_symbols.get();
        let cache = QaryObsCache::<<D::Code as Code>::Field>::new(n)?;
        let alt_len = checked_mul(max_positions, max_retained)?;
        let test_word = try_vec_filled(n, Elem::<<D::Code as Code>::Field>::ZERO)?;
        let cand_word = try_vec_filled(n, Elem::<<D::Code as Code>::Field>::ZERO)?;
        let best_word = try_vec_filled(n, Elem::<<D::Code as Code>::Field>::ZERO)?;
        let selected_coords = try_vec_filled(max_positions, 0usize)?;
        let radices = try_vec_filled(max_positions, 0usize)?;
        let digits = try_vec_filled(max_positions, 0usize)?;
        let alt_syms = try_vec_filled(alt_len, Elem::<<D::Code as Code>::Field>::ZERO)?;
        let top_idx = try_vec_filled(max_retained, 0usize)?;
        let inner_res = self.decoder.decode_workspace();
        let inner = inner_res.map_err(DecodeError::Inner)?;
        Ok(QaryWorkspace {
            code_len: n,
            max_positions,
            max_retained,
            cache,
            test_word,
            cand_word,
            best_word,
            selected_coords,
            radices,
            digits,
            alt_syms,
            top_idx,
            inner,
        })
    }
}

impl<'d, D, P> QaryDecoder<'d, D, P>
where
    D: UniqueDecoder,
    P: Fn(&D::Error) -> TrialDisposition,
{
    /// Construct a q-ary Chase decoder wrapping `decoder`.
    ///
    /// # Panics
    ///
    /// Panics if `config.retained_symbols.get() < 2`, if `retained_symbols` exceeds
    /// the field order, if `config.positions > decoder.code().length()`, or if
    /// `config.limits.min_distance` is invalid for the code length.
    #[track_caller]
    #[must_use]
    pub fn new(decoder: &'d D, config: QaryConfig, classifier: P) -> Self {
        let n = decoder.code().length();
        let eta = config.retained_symbols.get();
        assert!(
            eta >= 2,
            "chase::QaryDecoder: retained_symbols must be >= 2, got {eta}"
        );
        let eta_u128 = u128::try_from(eta).expect("usize fits u128");
        let order = <<D::Code as Code>::Field as Field>::ORDER;
        assert!(
            eta_u128 <= order,
            "chase::QaryDecoder: retained_symbols ({eta}) exceeds field order ({order})"
        );
        assert!(
            config.positions <= n,
            "chase::QaryDecoder: positions ({}) exceeds code length ({n})",
            config.positions
        );
        validate_min_distance("chase::QaryDecoder", config.limits.min_distance, n);
        Self {
            decoder,
            config,
            classifier,
        }
    }

    /// Decode a normalized q-ary log-likelihood `observation` into `out` using `workspace`.
    ///
    /// On any error, `out` retains its prior contents.
    ///
    /// # Errors
    ///
    /// - [`DecodeError::Engine`] with [`Error::BudgetExhausted`] if the configured
    ///   trial budget is exhausted before completion or certification.
    /// - [`DecodeError::Engine`] with [`Error::NoCandidate`] if no trial produces a
    ///   codeword consistent with impossible-symbol constraints (`-∞`).
    /// - [`DecodeError::Inner`] if the wrapped decoder returns an error classified
    ///   as [`TrialDisposition::Fatal`].
    ///
    /// # Panics
    ///
    /// Panics if `observation.rows() != n`, `out.len() != n`, `workspace` was
    /// prepared for a different code length, or `workspace` capacity is smaller
    /// than `config.positions` or `config.retained_symbols`.
    #[track_caller]
    pub fn decode_into(
        &self,
        observation: QaryView<'_, <D::Code as Code>::Field>,
        out: &mut [Elem<<D::Code as Code>::Field>],
        workspace: &mut QaryWorkspace<D>,
    ) -> Result<Report, DecodeError<D::Error>> {
        let n = self.decoder.code().length();
        let positions = self.config.positions;
        let eta = self.config.retained_symbols.get();
        assert_eq!(
            observation.rows(),
            n,
            "chase::QaryDecoder::decode_into: observation row count ({}) != code length ({n})",
            observation.rows()
        );
        assert_eq!(
            out.len(),
            n,
            "chase::QaryDecoder::decode_into: output length ({}) != code length ({n})",
            out.len()
        );
        assert_eq!(
            workspace.code_len, n,
            "chase::QaryDecoder::decode_into: workspace code length ({}) != code length ({n})",
            workspace.code_len
        );
        assert!(
            workspace.max_positions >= positions,
            "chase::QaryDecoder::decode_into: workspace supports {} positions, config requires {positions}",
            workspace.max_positions
        );
        assert!(
            workspace.max_retained >= eta,
            "chase::QaryDecoder::decode_into: workspace supports {} retained symbols, config requires {eta}",
            workspace.max_retained
        );
        debug_assert_eq!(observation.order(), workspace.cache.order);

        if n == 0 {
            return Ok(Report {
                attempted_trials: 0,
                decoder_hits: 0,
                supported_candidates: 0,
                active_positions: 0,
                score: Score::Real(0.0),
                winning_perturbation: 0,
                termination: Termination::CertifiedMl,
                certified_ml: true,
            });
        }

        let p_eff = workspace
            .cache
            .ingest_partial_prefix(observation, positions);
        workspace.selected_coords[..p_eff].copy_from_slice(&workspace.cache.asc_order[..p_eff]);
        workspace.test_word.copy_from_slice(&workspace.cache.hard);
        workspace.digits[..p_eff].fill(0);

        for (j, &coord) in workspace.selected_coords[..p_eff].iter().enumerate() {
            let row = observation.row(coord).expect("validated coordinate index");
            let written = select_top_indices(
                row.as_slice(),
                eta,
                &mut workspace.top_idx[..eta],
                &mut workspace.cache.top_scratch,
            );
            debug_assert!(written >= 2);
            workspace.radices[j] = written;
            let base = j * eta;
            for (m, &sym_idx) in workspace.top_idx[..written].iter().enumerate() {
                let idx = u128::try_from(sym_idx).expect("usize fits u128");
                let sym = Elem::<<D::Code as Code>::Field>::from_index(idx);
                workspace.alt_syms[base + m] =
                    sym.expect("validated symbol index fits field order");
            }
            debug_assert!(workspace.alt_syms[base] == workspace.cache.hard[coord]);
        }

        let mut state = QarySearchState::new(p_eff);
        let mut perturbation_weight = 0usize;

        loop {
            let maybe = state.run_trial(self, observation, perturbation_weight, workspace)?;
            if let Some(report) = maybe {
                out.copy_from_slice(&workspace.best_word);
                return Ok(report);
            }

            let mut advanced = false;
            for j in 0..p_eff {
                let next = workspace.digits[j] + 1;
                let coord = workspace.selected_coords[j];
                if next < workspace.radices[j] {
                    if workspace.digits[j] == 0 {
                        perturbation_weight += 1;
                    }
                    workspace.digits[j] = next;
                    workspace.test_word[coord] = workspace.alt_syms[j * eta + next];
                    advanced = true;
                    break;
                }
                if workspace.digits[j] > 0 {
                    perturbation_weight -= 1;
                }
                workspace.digits[j] = 0;
                workspace.test_word[coord] = workspace.alt_syms[j * eta];
            }
            if !advanced {
                break;
            }
        }

        let report = state.finish()?;
        out.copy_from_slice(&workspace.best_word);
        Ok(report)
    }
}

struct QarySearchState {
    attempted_trials: usize,
    decoder_hits: usize,
    supported_candidates: usize,
    active_positions: usize,
    best_score: Option<DyadicSum>,
    winning_perturbation: usize,
}

impl QarySearchState {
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

    fn run_trial<D, P>(
        &mut self,
        chase: &QaryDecoder<'_, D, P>,
        observation: QaryView<'_, <D::Code as Code>::Field>,
        perturbation_weight: usize,
        workspace: &mut QaryWorkspace<D>,
    ) -> Result<Option<Report>, DecodeError<D::Error>>
    where
        D: UniqueDecoder,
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

        let Some(score) = workspace
            .cache
            .score_candidate(observation, &workspace.cand_word)
        else {
            return Ok(None);
        };
        self.supported_candidates += 1;

        let (is_better, is_tie_or_better) = match self.best_score {
            None => (true, true),
            Some(ref prev) => match score.cmp_exact(prev) {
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
            .certifies_ml(&workspace.cand_word, &score, d.get())
        {
            return Ok(None);
        }

        Ok(Some(Report {
            attempted_trials: self.attempted_trials,
            decoder_hits: self.decoder_hits,
            supported_candidates: self.supported_candidates,
            active_positions: self.active_positions,
            score: Score::Real(self.best_score.expect("incumbent exists").to_f64()),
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
            score: Score::Real(score.to_f64()),
            winning_perturbation: self.winning_perturbation,
            termination: Termination::SearchComplete,
            certified_ml: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::Limits;
    use alloc::{format, vec};
    use core::cell::RefCell;
    use core::num::NonZeroUsize;
    use fgf::FiniteField;
    use fgf::binary::Polynomial;

    type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum MockErr {
        Undecodable,
        Fatal,
    }

    #[derive(Debug)]
    struct MockQaryCode {
        len: usize,
    }

    impl Code for MockQaryCode {
        type Field = Gf8;

        fn length(&self) -> usize {
            self.len
        }
    }

    #[derive(Debug)]
    struct MockQaryRepDecoder {
        code: MockQaryCode,
        radius: usize,
        fail_fatal: bool,
        trials: RefCell<Vec<Vec<Elem<Gf8>>>>,
    }

    impl MockQaryRepDecoder {
        fn new(len: usize, radius: usize) -> Self {
            Self {
                code: MockQaryCode { len },
                radius,
                fail_fatal: false,
                trials: RefCell::new(Vec::new()),
            }
        }
    }

    impl UniqueDecoder for MockQaryRepDecoder {
        type Code = MockQaryCode;
        type Workspace = usize;
        type Error = MockErr;
        type Report = ();

        fn code(&self) -> &Self::Code {
            &self.code
        }

        fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error> {
            if self.fail_fatal {
                return Err(MockErr::Fatal);
            }
            Ok(self.code.len)
        }

        fn decode_into(
            &self,
            received: &[Elem<Gf8>],
            erased: &[usize],
            out: &mut [Elem<Gf8>],
            workspace: &mut Self::Workspace,
        ) -> Result<Self::Report, Self::Error> {
            assert_eq!(received.len(), self.code.len);
            assert_eq!(out.len(), self.code.len);
            assert_eq!(*workspace, self.code.len);
            assert!(erased.is_empty());
            if self.fail_fatal {
                return Err(MockErr::Fatal);
            }
            let mut word = Vec::with_capacity(received.len());
            word.extend_from_slice(received);
            self.trials.borrow_mut().push(word);
            for s in 0..8u128 {
                let sym = Elem::<Gf8>::from_index(s).unwrap();
                let diff = received.iter().filter(|&&x| x != sym).count();
                if diff <= self.radius {
                    out.fill(sym);
                    return Ok(());
                }
            }
            Err(MockErr::Undecodable)
        }
    }

    fn classify(err: &MockErr) -> TrialDisposition {
        match err {
            MockErr::Undecodable => TrialDisposition::Miss,
            MockErr::Fatal => TrialDisposition::Fatal,
        }
    }

    fn elem(idx: u128) -> Elem<Gf8> {
        Elem::<Gf8>::from_index(idx).unwrap()
    }

    #[test]
    fn accessors_debug_and_workspace_error() {
        let mut inner = MockQaryRepDecoder::new(3, 1);
        inner.fail_fatal = true;
        let cfg = QaryConfig::new(2, NonZeroUsize::new(3).unwrap());
        {
            let chase = QaryDecoder::new(&inner, cfg, classify);
            assert_eq!(chase.code().length(), 3);
            assert_eq!(chase.decoder().radius, 1);
            assert_eq!(chase.config(), cfg);
            assert!(!format!("{chase:?}").is_empty());
            assert_eq!(
                chase.workspace().unwrap_err(),
                DecodeError::Inner(MockErr::Fatal)
            );
        }

        inner.fail_fatal = false;
        let chase = QaryDecoder::new(&inner, cfg, classify);
        let ws = chase.workspace().unwrap();
        assert!(!format!("{ws:?}").is_empty());
    }

    #[test]
    fn length_zero_returns_certified_ml_without_inner_trials() {
        let inner = MockQaryRepDecoder::new(0, 0);
        let cfg = QaryConfig::new(0, NonZeroUsize::new(2).unwrap());
        let chase = QaryDecoder::new(&inner, cfg, classify);
        let mut ws = chase.workspace().unwrap();
        let view = QaryView::<Gf8>::from_normalized(&[]).unwrap();
        let rep = chase.decode_into(view, &mut [], &mut ws).unwrap();
        assert_eq!(rep.attempted_trials, 0);
        assert_eq!(rep.score.as_f64().to_bits(), 0.0f64.to_bits());
        assert_eq!(rep.termination, Termination::CertifiedMl);
        assert!(rep.certified_ml);
        assert!(inner.trials.borrow().is_empty());
    }

    #[test]
    fn mixed_radix_odometer_order_and_winning_perturbation() {
        let inner = MockQaryRepDecoder::new(3, 0);
        let cfg = QaryConfig::new(3, NonZeroUsize::new(3).unwrap());
        let chase = QaryDecoder::new(&inner, cfg, classify);
        let mut ws = chase.workspace().unwrap();

        let mut slab = [f32::NEG_INFINITY; 24];
        slab[5] = 0.0;

        slab[8 + 1] = 0.0;
        slab[8 + 5] = -0.25;

        slab[16 + 2] = 0.0;
        slab[16 + 3] = -0.5;
        slab[16 + 5] = -1.0;

        let view = QaryView::<Gf8>::from_normalized(&slab).unwrap();
        let mut out = [elem(0); 3];
        let rep = chase.decode_into(view, &mut out, &mut ws).unwrap();

        assert_eq!(rep.active_positions, 2);
        assert_eq!(rep.attempted_trials, 6);
        assert_eq!(rep.decoder_hits, 1);
        assert_eq!(rep.supported_candidates, 1);
        assert_eq!(out, [elem(5); 3]);
        assert_eq!(rep.winning_perturbation, 2);
        assert_eq!(rep.score.as_f64().to_bits(), 1.25f64.to_bits());
        assert_eq!(rep.termination, Termination::SearchComplete);
        assert!(!rep.certified_ml);

        let expected_trials = vec![
            vec![elem(5), elem(1), elem(2)],
            vec![elem(5), elem(5), elem(2)],
            vec![elem(5), elem(1), elem(3)],
            vec![elem(5), elem(5), elem(3)],
            vec![elem(5), elem(1), elem(5)],
            vec![elem(5), elem(5), elem(5)],
        ];
        assert_eq!(*inner.trials.borrow(), expected_trials);
    }

    #[test]
    fn qary_budget_no_candidate_unsupported_and_certified_ml() {
        let inner = MockQaryRepDecoder::new(3, 1);
        let min_d = NonZeroUsize::new(3).unwrap();
        let limits = Limits::unbounded().with_min_distance(min_d);
        let eta2 = NonZeroUsize::new(2).unwrap();
        let cfg = QaryConfig::new(2, eta2).with_limits(limits);
        let chase = QaryDecoder::new(&inner, cfg, classify);
        let mut ws = chase.workspace().unwrap();

        let mut slab = [f32::NEG_INFINITY; 24];
        slab[4] = 0.0;
        slab[8 + 4] = 0.0;
        slab[8 + 1] = -3.0;
        slab[16 + 4] = 0.0;
        slab[16 + 2] = -2.0;

        let view = QaryView::<Gf8>::from_normalized(&slab).unwrap();
        let mut out = [elem(0); 3];
        let rep = chase.decode_into(view, &mut out, &mut ws).unwrap();
        assert_eq!(out, [elem(4); 3]);
        assert_eq!(rep.attempted_trials, 1);
        assert_eq!(rep.termination, Termination::CertifiedMl);
        assert!(rep.certified_ml);

        // Unsupported candidate (coord 0 singleton=4, coords 1,2 singletons=1 -> radius 1 decodes [1,1,1] violating coord 0!).
        let mut bad_slab = [f32::NEG_INFINITY; 24];
        bad_slab[4] = 0.0;
        bad_slab[8 + 1] = 0.0;
        bad_slab[16 + 1] = 0.0;
        let bad_view = QaryView::<Gf8>::from_normalized(&bad_slab).unwrap();
        let sentinel = [elem(7), elem(3), elem(1)];
        out = sentinel;
        let err = chase.decode_into(bad_view, &mut out, &mut ws).unwrap_err();
        assert_eq!(err, DecodeError::Engine(Error::NoCandidate));
        assert_eq!(out, sentinel);

        // Budget exhausted before solution (radius 0, 2 non-singleton coords, max_trials = 2).
        let exact_inner = MockQaryRepDecoder::new(3, 0);
        let max_t = NonZeroUsize::new(2).unwrap();
        let b_limits = Limits::unbounded().with_max_trials(max_t);
        let b_cfg = QaryConfig::new(2, eta2).with_limits(b_limits);
        let b_chase = QaryDecoder::new(&exact_inner, b_cfg, classify);
        let mut b_slab = [f32::NEG_INFINITY; 24];
        b_slab[5] = 0.0;
        b_slab[8 + 1] = 0.0;
        b_slab[8 + 5] = -0.2;
        b_slab[16 + 2] = 0.0;
        b_slab[16 + 5] = -0.5;
        let b_view = QaryView::<Gf8>::from_normalized(&b_slab).unwrap();
        let err = b_chase.decode_into(b_view, &mut out, &mut ws).unwrap_err();
        let expected = DecodeError::Engine(Error::BudgetExhausted { attempted: 2 });
        assert_eq!(err, expected);
        assert_eq!(out, sentinel);

        // Fatal inner error preserves `out`.
        let mut fatal_inner = MockQaryRepDecoder::new(3, 1);
        fatal_inner.fail_fatal = true;
        let fatal_chase = QaryDecoder::new(&fatal_inner, cfg, classify);
        let err = fatal_chase
            .decode_into(view, &mut out, &mut ws)
            .unwrap_err();
        assert_eq!(err, DecodeError::Inner(MockErr::Fatal));
        assert_eq!(out, sentinel);
    }

    #[test]
    #[should_panic(expected = "retained_symbols must be >= 2")]
    fn panics_when_retained_symbols_less_than_two() {
        let inner = MockQaryRepDecoder::new(3, 1);
        let cfg = QaryConfig::new(1, NonZeroUsize::new(1).unwrap());
        let _ = QaryDecoder::new(&inner, cfg, classify);
    }

    #[test]
    #[should_panic(expected = "exceeds field order")]
    fn panics_when_retained_symbols_exceeds_field_order() {
        let inner = MockQaryRepDecoder::new(3, 1);
        let cfg = QaryConfig::new(1, NonZeroUsize::new(9).unwrap());
        let _ = QaryDecoder::new(&inner, cfg, classify);
    }

    #[test]
    #[should_panic(expected = "exceeds code length")]
    fn panics_when_positions_exceed_code_length() {
        let inner = MockQaryRepDecoder::new(3, 1);
        let cfg = QaryConfig::new(4, NonZeroUsize::new(2).unwrap());
        let _ = QaryDecoder::new(&inner, cfg, classify);
    }

    #[test]
    #[should_panic(expected = "workspace supports 2 retained symbols")]
    fn panics_on_insufficient_workspace_retained() {
        let inner = MockQaryRepDecoder::new(3, 1);
        let cfg2 = QaryConfig::new(1, NonZeroUsize::new(2).unwrap());
        let cfg4 = QaryConfig::new(1, NonZeroUsize::new(4).unwrap());
        let c2 = QaryDecoder::new(&inner, cfg2, classify);
        let c4 = QaryDecoder::new(&inner, cfg4, classify);
        let mut ws2 = c2.workspace().unwrap();
        let mut slab = [f32::NEG_INFINITY; 24];
        slab[0] = 0.0;
        slab[8] = 0.0;
        slab[16] = 0.0;
        let view = QaryView::<Gf8>::from_normalized(&slab).unwrap();
        let mut out = [elem(0); 3];
        let _ = c4.decode_into(view, &mut out, &mut ws2);
    }

    #[test]
    fn duplicate_candidate_skip_and_large_positions() {
        // Radius 1 on length 5 repetition: multiple perturbations decode to the
        // same uncertified incumbent codeword (`[0; 5]`), hitting the duplicate skip.
        let inner = MockQaryRepDecoder::new(5, 1);
        let cfg = QaryConfig::new(3, NonZeroUsize::new(2).unwrap());
        let chase = QaryDecoder::new(&inner, cfg, classify);
        let mut ws = chase.workspace().unwrap();
        let mut slab = [-4.0f32; 40];
        for i in 0..5 {
            slab[i * 8] = 0.0;
        }
        slab[4 * 8] = -0.2;
        slab[4 * 8 + 1] = 0.0;
        slab[3 * 8 + 2] = -0.4;
        slab[2 * 8 + 3] = -0.6;
        let view = QaryView::<Gf8>::from_normalized(&slab).unwrap();
        let mut out = [elem(7); 5];
        let rep = chase.decode_into(view, &mut out, &mut ws).unwrap();
        assert_eq!(out, [elem(0); 5]);
        assert_eq!(rep.decoder_hits, rep.supported_candidates);
        assert!(rep.decoder_hits >= 2);
        assert_eq!(rep.winning_perturbation, 0);

        // Large positions (> 16) exercises partition_and_sort_prefix on QaryObsCache.
        let inner20 = MockQaryRepDecoder::new(20, 1);
        let cfg20 = QaryConfig::new(18, NonZeroUsize::new(2).unwrap())
            .with_limits(Limits::unbounded().with_max_trials(NonZeroUsize::new(3).unwrap()));
        let chase20 = QaryDecoder::new(&inner20, cfg20, classify);
        let mut ws20 = chase20.workspace().unwrap();
        let mut slab20 = [-3.0f32; 20 * 8];
        for i in 0..20 {
            slab20[i * 8] = 0.0;
            slab20[i * 8 + 1] = -0.1 * f32::from(u8::try_from(i + 1).unwrap());
        }
        // Corrupt 4 positions beyond radius 1 so budget runs out cleanly.
        for i in [0, 1, 2, 3] {
            slab20[i * 8] = -0.5;
            slab20[i * 8 + 2] = 0.0;
        }
        let view20 = QaryView::<Gf8>::from_normalized(&slab20).unwrap();
        let mut out20 = [elem(5); 20];
        let err = chase20
            .decode_into(view20, &mut out20, &mut ws20)
            .unwrap_err();
        assert_eq!(
            err,
            DecodeError::Engine(Error::BudgetExhausted { attempted: 3 })
        );
        assert_eq!(out20, [elem(5); 20]);
    }
}
