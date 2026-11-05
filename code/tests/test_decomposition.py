"""
Unit tests for decomposition.py — known-answer synthetic scenarios.

All tests use analytical ground truth so that failure unambiguously points
to a bug in the estimator (or a mismatch with the protocol definition).

Date: 2026-07-03
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.stats import spearmanr

# Suppress the provisional mapping warning from reference_distribution imports
# (not relevant to decomposition tests).
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    from python.paper_b.decomposition import (
        EMOTIONS,
        N_EMOTIONS,
        JSD_MAX_NATS,
        TranslatneseResult,
        PriorLeakageResult,
        ValidationResult,
        _bernoulli_entropy,
        _entropy,
        jsd,
        compute_total_divergence,
        compute_translationese_component,
        compute_prior_leakage_component,
        compute_ambiguity_A,
        compute_ambiguity_B,
        validate_ambiguity_proxy,
        compute_residual,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Shared synthetic distributions
# ─────────────────────────────────────────────────────────────────────────────

UNIFORM = np.ones(N_EMOTIONS, dtype=float) / N_EMOTIONS  # [1/6, ..., 1/6]

# English-biased reference: anger-heavy
# anger=1/3, remaining 5 split equally: (2/3)/5 = 2/15 each
_EN_REF = np.array([1/3, 2/15, 2/15, 2/15, 2/15, 2/15], dtype=float)
assert abs(_EN_REF.sum() - 1.0) < 1e-10, "EN_REF must sum to 1"

# v_ref direction when p_native = UNIFORM
# v_ref = _EN_REF - UNIFORM = [1/3-1/6, 2/15-1/6, ...] = [1/6, -1/30, ...(x5)]
_V_REF = _EN_REF - UNIFORM
assert abs(_V_REF.sum()) < 1e-10, "v_ref must sum to 0 (difference of prob dists)"


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────

def _make_prob(anger: float, disgust: float, fear: float,
               joy: float, sadness: float, surprise: float) -> np.ndarray:
    """Construct and validate a 6-emotion probability vector."""
    p = np.array([anger, disgust, fear, joy, sadness, surprise], dtype=float)
    assert abs(p.sum() - 1.0) < 1e-9, f"Distribution must sum to 1; got {p.sum()}"
    assert np.all(p >= 0), f"Distribution must be non-negative; got {p}"
    return p


# ─────────────────────────────────────────────────────────────────────────────
# JSD tests
# ─────────────────────────────────────────────────────────────────────────────

class TestJSD:
    def test_identical_distributions_give_zero(self):
        """JSD(p, p) == 0."""
        assert jsd(UNIFORM, UNIFORM) == pytest.approx(0.0, abs=1e-10)

    def test_symmetric(self):
        """JSD(p, q) == JSD(q, p)."""
        p = _make_prob(0.5, 0.1, 0.1, 0.1, 0.1, 0.1)
        q = _make_prob(0.1, 0.1, 0.1, 0.5, 0.1, 0.1)
        assert jsd(p, q) == pytest.approx(jsd(q, p), abs=1e-12)

    def test_bounded_above_by_log2(self):
        """JSD in nats is <= ln(2) ≈ 0.693."""
        # Orthogonal distributions (non-overlapping support) maximize JSD = ln(2).
        p = _make_prob(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        q = _make_prob(0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
        result = jsd(p, q)
        assert result <= JSD_MAX_NATS + 1e-10
        # For fully orthogonal point masses, JSD should equal ln(2).
        assert result == pytest.approx(np.log(2), abs=1e-10)

    def test_nonnegative(self):
        """JSD >= 0 always."""
        rng = np.random.default_rng(0)
        for _ in range(50):
            p = rng.dirichlet(np.ones(N_EMOTIONS))
            q = rng.dirichlet(np.ones(N_EMOTIONS))
            assert jsd(p, q) >= -1e-12

    def test_known_value_half_uniform(self):
        """JSD of uniform vs single-point mass has known closed form."""
        # p = uniform (1/6 each), q = one-hot on anger
        p = UNIFORM.copy()
        q = _make_prob(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        # Analytical: m = (p + q)/2 = [7/12, 1/12, 1/12, 1/12, 1/12, 1/12]
        # KL(p||m): sum_i p_i * log(p_i / m_i)
        m = 0.5 * (p + q)
        import scipy.special as sp
        kl_pm = float(np.sum(sp.rel_entr(p, m)))
        kl_qm = float(np.sum(sp.rel_entr(q, m)))
        expected = 0.5 * (kl_pm + kl_qm)
        assert jsd(p, q) == pytest.approx(expected, abs=1e-10)


# ─────────────────────────────────────────────────────────────────────────────
# (a) Translationese component
# ─────────────────────────────────────────────────────────────────────────────

class TestTranslatneseComponent:
    def test_identical_conditions_give_zero(self):
        """D_trans = 0 when cond1 == cond3 (LLM behaves identically)."""
        p = _make_prob(0.3, 0.1, 0.1, 0.2, 0.2, 0.1)
        result = compute_translationese_component(p, p)
        assert isinstance(result, TranslatneseResult)
        assert result.d_trans == pytest.approx(0.0, abs=1e-10)
        np.testing.assert_allclose(result.v_trans, np.zeros(N_EMOTIONS), atol=1e-12)

    def test_v_trans_is_difference(self):
        """v_trans = p_cond3 - p_cond1 (protocol §2.2)."""
        p1 = _make_prob(0.4, 0.1, 0.1, 0.2, 0.1, 0.1)
        p3 = _make_prob(0.2, 0.1, 0.1, 0.3, 0.2, 0.1)
        result = compute_translationese_component(p1, p3)
        np.testing.assert_allclose(result.v_trans, p3 - p1, atol=1e-12)

    def test_v_trans_sums_to_zero(self):
        """v_trans sums to 0 (difference of two probability distributions)."""
        p1 = _make_prob(0.4, 0.1, 0.1, 0.2, 0.1, 0.1)
        p3 = _make_prob(0.2, 0.1, 0.1, 0.3, 0.2, 0.1)
        result = compute_translationese_component(p1, p3)
        assert abs(result.v_trans.sum()) < 1e-10

    def test_d_trans_is_jsd(self):
        """D_trans = JSD(p_cond1, p_cond3)."""
        p1 = _make_prob(0.5, 0.1, 0.1, 0.1, 0.1, 0.1)
        p3 = _make_prob(0.2, 0.1, 0.1, 0.3, 0.2, 0.1)
        result = compute_translationese_component(p1, p3)
        assert result.d_trans == pytest.approx(jsd(p1, p3), abs=1e-12)


# ─────────────────────────────────────────────────────────────────────────────
# (b) Prior leakage component
# ─────────────────────────────────────────────────────────────────────────────

class TestPriorLeakageComponent:
    """
    Design (see decomposition.py §(b)):
        p_native = UNIFORM = [1/6]*6
        p_en_ref = _EN_REF = [1/3, 2/15, 2/15, 2/15, 2/15, 2/15]
        v_ref = _V_REF = [1/6, -1/30, -1/30, -1/30, -1/30, -1/30]
        |v_ref| = sqrt(1/36 + 5*(1/30)^2) = sqrt(1/36 + 5/900)
                = sqrt(25/900 + 5/900) = sqrt(30/900) = sqrt(1/30)
    """

    V_REF_NORM: float = float(np.linalg.norm(_V_REF))

    def _p_llm_orthogonal(self) -> np.ndarray:
        """p_llm such that v_total is orthogonal to v_ref.

        v_total = [0, a, -a, 0, 0, 0] with a = 1/12.
        Check: v_total · v_ref = 0*(1/6) + (1/12)*(-1/30) + (-1/12)*(-1/30) + 0+0+0 = 0 ✓
        p_llm = UNIFORM + [0, 1/12, -1/12, 0, 0, 0]
              = [1/6, 1/6+1/12, 1/6-1/12, 1/6, 1/6, 1/6]
              = [2/12, 3/12, 1/12, 2/12, 2/12, 2/12]
        sum = 12/12 = 1 ✓
        """
        v_total_perp = np.array([0.0, 1/12, -1/12, 0.0, 0.0, 0.0])
        p_llm = UNIFORM + v_total_perp
        assert abs(p_llm.sum() - 1.0) < 1e-12
        assert np.all(p_llm >= 0)
        return p_llm

    def test_zero_leakage_when_orthogonal(self):
        """D_prior = 0 when v_total is orthogonal to v_ref."""
        p_llm = self._p_llm_orthogonal()
        result = compute_prior_leakage_component(p_llm, UNIFORM, _EN_REF)
        assert isinstance(result, PriorLeakageResult)
        assert result.d_prior == pytest.approx(0.0, abs=1e-10)
        assert result.signed_proj == pytest.approx(0.0, abs=1e-10)

    def test_known_leakage_recovery_pure(self):
        """D_prior = |alpha| * |v_ref| when v_total = alpha * v_ref (pure leakage).

        Derivation:
            D_prior = |v_total · v_ref| / |v_ref|
                    = |alpha * |v_ref|^2| / |v_ref|
                    = |alpha| * |v_ref|
        """
        alpha = 0.1
        # v_total = alpha * v_ref — guaranteed to sum to 0 (v_ref sums to 0).
        v_total = alpha * _V_REF
        p_llm = UNIFORM + v_total  # sum = 1 + alpha*0 = 1 ✓
        assert abs(p_llm.sum() - 1.0) < 1e-12
        assert np.all(p_llm >= -1e-12), f"Negative prob: {p_llm}"

        result = compute_prior_leakage_component(p_llm, UNIFORM, _EN_REF)
        expected_d_prior = abs(alpha) * self.V_REF_NORM
        assert result.d_prior == pytest.approx(expected_d_prior, rel=1e-9)

    def test_known_leakage_recovery_with_orthogonal_noise(self):
        """D_prior = |alpha| * |v_ref| even with orthogonal noise added.

        The orthogonal noise [0, 1/12, -1/12, 0, 0, 0] does not affect
        the scalar projection onto v_ref.
        """
        alpha = 0.05
        noise_perp = np.array([0.0, 1/24, -1/24, 0.0, 0.0, 0.0])
        # Verify noise_perp ⊥ v_ref
        assert abs(np.dot(noise_perp, _V_REF)) < 1e-12

        v_total = alpha * _V_REF + noise_perp
        p_llm = UNIFORM + v_total
        assert abs(p_llm.sum() - 1.0) < 1e-12
        assert np.all(p_llm >= -1e-12)

        result = compute_prior_leakage_component(p_llm, UNIFORM, _EN_REF)
        expected_d_prior = abs(alpha) * self.V_REF_NORM
        assert result.d_prior == pytest.approx(expected_d_prior, rel=1e-8)

    def test_signed_proj_positive_when_toward_english(self):
        """signed_proj > 0 when LLM is pulled toward English distribution."""
        # v_total = 0.1 * v_ref → LLM moves toward EN reference → signed > 0
        v_total = 0.1 * _V_REF
        p_llm = UNIFORM + v_total
        result = compute_prior_leakage_component(p_llm, UNIFORM, _EN_REF)
        assert result.signed_proj > 0.0

    def test_signed_proj_negative_when_away_from_english(self):
        """signed_proj < 0 when LLM moves away from English distribution."""
        # v_total = -0.1 * v_ref → LLM moves away from EN reference
        v_total = -0.1 * _V_REF
        p_llm = UNIFORM + v_total
        # Check p_llm valid: UNIFORM + (-0.1)*[1/6, -1/30,...] = [1/6 - 1/60, ...]
        # 1/6 - 1/60 = 10/60 - 1/60 = 9/60 > 0 ✓
        assert np.all(p_llm >= -1e-12)
        result = compute_prior_leakage_component(p_llm, UNIFORM, _EN_REF)
        assert result.signed_proj < 0.0

    def test_v_total_stored_correctly(self):
        """result.v_total == p_llm - p_native."""
        p_llm = _EN_REF.copy()  # LLM exactly at EN reference
        result = compute_prior_leakage_component(p_llm, UNIFORM, _EN_REF)
        np.testing.assert_allclose(result.v_total, p_llm - UNIFORM, atol=1e-12)

    def test_llm_at_en_ref_gives_maximum_signed_proj(self):
        """When p_llm = p_en_ref, v_total = v_ref, so signed_proj = |v_ref|."""
        p_llm = _EN_REF.copy()
        result = compute_prior_leakage_component(p_llm, UNIFORM, _EN_REF)
        expected = self.V_REF_NORM  # |v_ref|^2 / |v_ref| = |v_ref|
        assert result.signed_proj == pytest.approx(expected, rel=1e-9)
        assert result.d_prior == pytest.approx(expected, rel=1e-9)


# ─────────────────────────────────────────────────────────────────────────────
# (c) True ambiguity — Case A
# ─────────────────────────────────────────────────────────────────────────────

class TestAmbiguityA:
    def test_full_agreement_gives_zero_entropy(self):
        """When all annotators vote the same, Bernoulli entropy = 0."""
        # 3 texts, 6 emotions, 4 annotators — all vote 1
        votes = np.ones((3, N_EMOTIONS, 4), dtype=float)
        result = compute_ambiguity_A(votes)
        assert result == pytest.approx(0.0, abs=1e-10)

        # All vote 0 — also full agreement
        votes_zero = np.zeros((3, N_EMOTIONS, 4), dtype=float)
        result_zero = compute_ambiguity_A(votes_zero)
        assert result_zero == pytest.approx(0.0, abs=1e-10)

    def test_maximum_disagreement_gives_log2(self):
        """50/50 split gives maximum Bernoulli entropy = ln(2)."""
        # 1 text, 1 emotion, 2 annotators: one votes 1, one votes 0.
        # p_e = 0.5 → H(0.5) = ln(2) in nats.
        votes = np.array([[[1.0], [0.0], [0.0], [0.0], [0.0], [0.0]],
                          [[0.0], [1.0], [0.0], [0.0], [0.0], [0.0]]],
                         dtype=float)
        # Shape: (2 texts, 6 emotions, 1 annotator each)
        # Actually I need shape (n_texts, n_emotions, n_annotators).
        # Let me use 1 text, 6 emotions, 2 annotators:
        votes = np.zeros((1, N_EMOTIONS, 2), dtype=float)
        votes[0, 0, 0] = 1.0  # annotator 0 voted anger
        votes[0, 0, 1] = 0.0  # annotator 1 did not vote anger
        # For anger: p = 0.5, H = ln(2). For others: p = 0, H = 0.
        # Mean over 6 emotions: ln(2) / 6
        result = compute_ambiguity_A(votes)
        expected = np.log(2) / N_EMOTIONS
        assert result == pytest.approx(expected, rel=1e-9)

    def test_max_disagreement_all_emotions(self):
        """When all emotions have 50/50 split, D_ambig_A = ln(2)."""
        # 1 text, 6 emotions, 2 annotators
        # Annotator 0: all 1s; Annotator 1: all 0s → p_e = 0.5 for all e
        votes = np.zeros((1, N_EMOTIONS, 2), dtype=float)
        votes[0, :, 0] = 1.0  # annotator 0 votes 1 for all emotions
        votes[0, :, 1] = 0.0  # annotator 1 votes 0 for all emotions
        # p_e = 0.5 for each emotion → H_e = ln(2) → mean = ln(2)
        result = compute_ambiguity_A(votes)
        assert result == pytest.approx(np.log(2), rel=1e-9)

    def test_known_three_annotator_case(self):
        """Known case: 2/3 annotators agree → p=2/3 → H = -(2/3 ln 2/3 + 1/3 ln 1/3)."""
        # 1 text, 1 emotion, 3 annotators: 2 vote 1, 1 votes 0
        votes = np.zeros((1, N_EMOTIONS, 3), dtype=float)
        votes[0, 0, 0] = 1.0
        votes[0, 0, 1] = 1.0
        votes[0, 0, 2] = 0.0
        # p_anger = 2/3; H_anger = -(2/3 * ln(2/3) + 1/3 * ln(1/3))
        # Other emotions: p = 0, H = 0
        p = 2.0 / 3.0
        expected_h_anger = -(p * np.log(p) + (1 - p) * np.log(1 - p))
        expected = expected_h_anger / N_EMOTIONS  # mean over 6 emotions
        result = compute_ambiguity_A(votes)
        assert result == pytest.approx(expected, rel=1e-9)

    def test_nan_annotators_are_excluded(self):
        """NaN votes are excluded from the per-annotator mean."""
        # 1 text, 1 emotion, 4 annotators: 2 vote 1, 1 votes 0, 1 is NaN
        votes = np.zeros((1, N_EMOTIONS, 4), dtype=float)
        votes[0, 0, 0] = 1.0
        votes[0, 0, 1] = 1.0
        votes[0, 0, 2] = 0.0
        votes[0, 0, 3] = np.nan  # missing
        # Effective: 2 vote 1, 1 votes 0 → p = 2/3 (same as above)
        p = 2.0 / 3.0
        expected_h = -(p * np.log(p) + (1 - p) * np.log(1 - p))
        expected = expected_h / N_EMOTIONS
        result = compute_ambiguity_A(votes)
        assert result == pytest.approx(expected, rel=1e-9)

    def test_shape_error(self):
        """Wrong shape raises ValueError."""
        with pytest.raises(ValueError, match="3D"):
            compute_ambiguity_A(np.zeros((3, N_EMOTIONS)))

    def test_wrong_emotion_count(self):
        """Wrong number of emotion dimensions raises ValueError."""
        with pytest.raises(ValueError, match="emotions"):
            compute_ambiguity_A(np.zeros((3, 5, 4)))


# ─────────────────────────────────────────────────────────────────────────────
# (c) True ambiguity — Case B
# ─────────────────────────────────────────────────────────────────────────────

class TestAmbiguityB:
    """Tests for compute_ambiguity_B = JSD(P_native, U).  [v1.4 definition]

    Old (v1.3): H(P_native) ∈ [0, ln(6)≈1.79].
    New (v1.4): JSD(P_native, U) ∈ [0, ln(2)≈0.693].
    Interpretation *inverted* from entropy: large = CLEAR, small = AMBIGUOUS.
    """

    def test_uniform_gives_zero(self):
        """JSD(U, U) = 0  (uniform native = maximally ambiguous → D_ambig = 0)."""
        result = compute_ambiguity_B(UNIFORM)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_point_mass_gives_max_jsd(self):
        """JSD(point_mass, U) is maximum possible D_ambig.

        For n=6: JSD([1,0,...], U) = 0.5*(ln(12/7) + ln(2) - ln(7)/6) ≈ 0.4539 nats.
        Note: this is NOT ln(2); supports overlap so JSD < ln(2).
        """
        p = _make_prob(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        result = compute_ambiguity_B(p)
        expected = 0.5 * (np.log(12 / 7) + np.log(2) - np.log(7) / 6)
        assert result == pytest.approx(expected, rel=1e-5)

    def test_nonnegative(self):
        """JSD(P_native, U) >= 0 always."""
        rng = np.random.default_rng(7)
        for _ in range(30):
            p = rng.dirichlet(np.ones(N_EMOTIONS))
            assert compute_ambiguity_B(p) >= -1e-12

    def test_known_two_state_case(self):
        """Known: p = [1/2, 1/2, 0, 0, 0, 0] → JSD(p, U) = 0.5*(ln(3/2) + (1/3)*ln(2)).

        m = (p + U) / 2 = [1/3, 1/3, 1/12, 1/12, 1/12, 1/12]
        KL(p||m) = ln(3/2)
        KL(U||m) = (1/3)*ln(2)
        JSD = 0.5*(ln(3/2) + (1/3)*ln(2)) ≈ 0.3183 nats.
        """
        p = _make_prob(0.5, 0.5, 0.0, 0.0, 0.0, 0.0)
        result = compute_ambiguity_B(p)
        expected = 0.5 * (np.log(1.5) + np.log(2) / 3)
        assert result == pytest.approx(expected, rel=1e-5)


# ─────────────────────────────────────────────────────────────────────────────
# Ambiguity proxy validation
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateAmbiguityProxy:
    def test_perfect_correlation_is_valid(self):
        """rho = 1 → is_valid = True."""
        a = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
        b = a.copy()  # identical → rho = 1
        result = validate_ambiguity_proxy(a, b)
        assert isinstance(result, ValidationResult)
        assert result.rho == pytest.approx(1.0, abs=1e-10)
        assert result.is_valid is True
        assert result.n_langs == 12

    def test_anti_correlated_is_not_valid(self):
        """rho = -1 → is_valid = False."""
        a = np.arange(1.0, 13.0)
        b = a[::-1].copy()
        result = validate_ambiguity_proxy(a, b)
        assert result.rho == pytest.approx(-1.0, abs=1e-10)
        assert result.is_valid is False

    def test_borderline_rho(self):
        """rho must be strictly > 0.6 for is_valid = True."""
        # Construct a pair with rho ≈ 0.6 (below threshold).
        # We use rho = 0.0 (orthogonal ranks) as a safe non-valid case.
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
        # Manually interleaved ranks to give rho ≈ 0.
        b = np.array([7.0, 1.0, 8.0, 2.0, 9.0, 3.0, 10.0, 4.0, 11.0, 5.0, 12.0, 6.0])
        result = validate_ambiguity_proxy(a, b)
        assert result.is_valid == (result.rho > 0.6)

    def test_too_few_languages_raises(self):
        """Need at least 3 languages."""
        with pytest.raises(ValueError, match="at least 3"):
            validate_ambiguity_proxy(np.array([1.0, 2.0]), np.array([1.0, 2.0]))

    def test_shape_mismatch_raises(self):
        """Mismatched lengths raise ValueError."""
        with pytest.raises(ValueError):
            validate_ambiguity_proxy(np.arange(5.0), np.arange(6.0))


# ─────────────────────────────────────────────────────────────────────────────
# Residual
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeResidual:
    """Tests for compute_residual().  [DEPRECATED v1.4 — retained for non-additivity demo.]

    compute_residual now emits DeprecationWarning.  Tests suppress the warning.
    """

    def test_zero_residual(self):
        """If d_total = d_trans + d_prior + d_ambig, residual = 0."""
        d_trans = 0.1
        d_prior = 0.05
        d_ambig = 0.03
        d_total = d_trans + d_prior + d_ambig
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            assert compute_residual(d_total, d_trans, d_prior, d_ambig) == pytest.approx(
                0.0, abs=1e-12
            )

    def test_positive_residual(self):
        """D_total > sum of 3 components → residual > 0."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            assert compute_residual(0.5, 0.1, 0.1, 0.1) == pytest.approx(0.2, abs=1e-12)

    def test_negative_residual_possible(self):
        """Residual can be negative due to JSD non-additivity.

        This is expected and confirms why additive decomposition is abandoned in v1.4.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result = compute_residual(0.1, 0.05, 0.05, 0.05)
            assert result == pytest.approx(-0.05, abs=1e-12)


# ─────────────────────────────────────────────────────────────────────────────
# Input validation
# ─────────────────────────────────────────────────────────────────────────────

class TestInputValidation:
    def test_wrong_shape_raises(self):
        p_bad = np.array([0.5, 0.5], dtype=float)
        with pytest.raises(ValueError, match="shape"):
            jsd(p_bad, UNIFORM)

    def test_negative_entry_raises(self):
        p_bad = np.array([-0.1, 0.2, 0.1, 0.3, 0.3, 0.2], dtype=float)
        with pytest.raises(ValueError):
            jsd(p_bad, UNIFORM)

    def test_not_summing_to_one_raises(self):
        p_bad = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.1], dtype=float)  # sum = 0.9
        with pytest.raises(ValueError, match="sum"):
            jsd(p_bad, UNIFORM)


# ─────────────────────────────────────────────────────────────────────────────
# Bernoulli entropy helper
# ─────────────────────────────────────────────────────────────────────────────

class TestBernoulliEntropy:
    def test_zero_prob(self):
        """H(0) = 0 (no uncertainty when prob = 0)."""
        assert _bernoulli_entropy(0.0) == pytest.approx(0.0, abs=1e-10)

    def test_one_prob(self):
        """H(1) = 0 (no uncertainty when prob = 1)."""
        assert _bernoulli_entropy(1.0) == pytest.approx(0.0, abs=1e-10)

    def test_half_prob(self):
        """H(0.5) = ln(2) (maximum uncertainty)."""
        assert _bernoulli_entropy(0.5) == pytest.approx(np.log(2), rel=1e-9)

    def test_nonnegative(self):
        """H(p) >= 0 for all p in [0, 1]."""
        for p in np.linspace(0.0, 1.0, 101):
            assert _bernoulli_entropy(p) >= -1e-12
