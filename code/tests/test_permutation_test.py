"""
Unit tests for permutation_test.py.

Scenarios tested:
1. T_obs = 0 when all v_total are orthogonal to v_ref.
2. T_obs = 1 when all v_total are exactly aligned with v_ref (same direction).
3. p-value < 0.05 for a strongly biased synthetic dataset (power check).
4. Type-I error rate ≈ alpha under H0 (random direction vectors).
5. Holm-Bonferroni: known examples and edge cases.

Date: 2026-07-03
"""

from __future__ import annotations

import numpy as np
import pytest

from python.paper_b.permutation_test import (
    PermTestResult,
    holm_bonferroni,
    random_unit_vectors,
    compute_test_statistic,
    cosine_similarity_signed,
    permutation_test_directional,
)

N_EMOTIONS = 6  # dimensionality of the emotion space


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _unit(v: np.ndarray) -> np.ndarray:
    """Return L2-normalized version of v."""
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("Cannot normalize zero vector.")
    return v / n


# ─────────────────────────────────────────────────────────────────────────────
# random_unit_vectors
# ─────────────────────────────────────────────────────────────────────────────

class TestRandomUnitVectors:
    def test_norm_is_one(self):
        """Every generated vector should have unit L2 norm."""
        rng = np.random.default_rng(42)
        vecs = random_unit_vectors(1000, N_EMOTIONS, rng)
        norms = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    def test_shape(self):
        """Output shape is (n_samples, dim)."""
        rng = np.random.default_rng(0)
        vecs = random_unit_vectors(50, 3, rng)
        assert vecs.shape == (50, 3)

    def test_mean_near_zero(self):
        """Mean of many random unit vectors should be near zero (uniformity)."""
        rng = np.random.default_rng(99)
        vecs = random_unit_vectors(10_000, N_EMOTIONS, rng)
        mean_abs = np.abs(vecs.mean(axis=0))
        # With 10k samples, each component mean should be < 0.05.
        assert np.all(mean_abs < 0.05), f"Mean too large: {mean_abs}"


# ─────────────────────────────────────────────────────────────────────────────
# cosine_similarity_signed
# ─────────────────────────────────────────────────────────────────────────────

class TestCosineSimilaritySigned:
    def test_parallel_vectors_give_plus_one(self):
        """cos(v, v) = 1."""
        v = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert cosine_similarity_signed(v, v) == pytest.approx(1.0, abs=1e-12)

    def test_antiparallel_gives_minus_one(self):
        """cos(v, -v) = -1."""
        v = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert cosine_similarity_signed(v, -v) == pytest.approx(-1.0, abs=1e-12)

    def test_orthogonal_gives_zero(self):
        """cos(e1, e2) = 0."""
        e1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        e2 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        assert cosine_similarity_signed(e1, e2) == pytest.approx(0.0, abs=1e-12)

    def test_zero_vector_gives_zero(self):
        """Zero vector → result is 0.0 (no exception)."""
        v = np.ones(N_EMOTIONS, dtype=float)
        zero = np.zeros(N_EMOTIONS, dtype=float)
        assert cosine_similarity_signed(v, zero) == 0.0
        assert cosine_similarity_signed(zero, v) == 0.0

    def test_scale_invariant(self):
        """cos(2v, 3v) = cos(v, v) = 1."""
        v = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])
        assert cosine_similarity_signed(2 * v, 3 * v) == pytest.approx(1.0, abs=1e-12)


# ─────────────────────────────────────────────────────────────────────────────
# compute_test_statistic
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeTestStatistic:
    def test_all_parallel_gives_one(self):
        """When all v_total point in the same direction as v_ref, T_obs = 1."""
        # v_total = v_ref for all pairs → cos = 1 for each.
        v = np.array([0.1, 0.2, 0.3, 0.1, 0.1, 0.2])
        n_pairs = 8
        v_total = np.tile(v, (n_pairs, 1))
        v_ref = np.tile(v, (n_pairs, 1))
        result = compute_test_statistic(v_total, v_ref)
        assert result == pytest.approx(1.0, abs=1e-12)

    def test_all_antiparallel_gives_minus_one(self):
        """When all v_total are antiparallel to v_ref, T_obs = -1."""
        v = np.array([0.1, 0.2, 0.3, 0.1, 0.1, 0.2])
        n_pairs = 5
        v_total = np.tile(-v, (n_pairs, 1))
        v_ref = np.tile(v, (n_pairs, 1))
        result = compute_test_statistic(v_total, v_ref)
        assert result == pytest.approx(-1.0, abs=1e-12)

    def test_all_orthogonal_gives_zero(self):
        """When all v_total are orthogonal to v_ref, T_obs = 0."""
        # v_total = e2, v_ref = e1 → cos = 0
        e1 = np.zeros(N_EMOTIONS)
        e1[0] = 1.0
        e2 = np.zeros(N_EMOTIONS)
        e2[1] = 1.0
        n_pairs = 10
        v_total = np.tile(e2, (n_pairs, 1))
        v_ref = np.tile(e1, (n_pairs, 1))
        result = compute_test_statistic(v_total, v_ref)
        assert result == pytest.approx(0.0, abs=1e-12)

    def test_mixed_signs_cancel(self):
        """Half parallel, half antiparallel → T_obs = 0."""
        v = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        v_total = np.vstack([np.tile(v, (5, 1)), np.tile(-v, (5, 1))])
        v_ref = np.tile(v, (10, 1))
        result = compute_test_statistic(v_total, v_ref)
        assert result == pytest.approx(0.0, abs=1e-12)

    def test_shape_mismatch_raises(self):
        """Mismatched shapes raise ValueError."""
        v_total = np.ones((5, N_EMOTIONS))
        v_ref = np.ones((6, N_EMOTIONS))
        with pytest.raises(ValueError):
            compute_test_statistic(v_total, v_ref)


# ─────────────────────────────────────────────────────────────────────────────
# permutation_test_directional
# ─────────────────────────────────────────────────────────────────────────────

class TestPermutationTestDirectional:
    def _make_biased_data(
        self,
        n_pairs: int,
        bias_strength: float,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Make v_total vectors with known bias toward v_ref.

        Each v_total = bias_strength * v_ref_unit + noise_perp.
        """
        rng = np.random.default_rng(seed)
        v_ref = rng.standard_normal((n_pairs, N_EMOTIONS))
        v_ref /= np.linalg.norm(v_ref, axis=1, keepdims=True)  # unit ref vectors

        # Noise orthogonal to v_ref: project noise onto null space of each v_ref row.
        raw_noise = rng.standard_normal((n_pairs, N_EMOTIONS)) * 0.2
        proj_onto_ref = np.sum(raw_noise * v_ref, axis=1, keepdims=True) * v_ref
        noise_perp = raw_noise - proj_onto_ref  # guaranteed ⊥ v_ref

        v_total = bias_strength * v_ref + noise_perp
        return v_total, v_ref

    def test_strong_bias_gives_low_pvalue(self):
        """Strong directional bias should be detected (p < 0.05)."""
        v_total, v_ref = self._make_biased_data(
            n_pairs=20, bias_strength=1.0, seed=42
        )
        result = permutation_test_directional(
            v_total, v_ref, n_permutations=2000, seed=42
        )
        assert isinstance(result, PermTestResult)
        assert result.t_obs > 0.5, f"T_obs expected > 0.5, got {result.t_obs}"
        assert result.p_value < 0.05, (
            f"Expected p < 0.05 for strongly biased data; got p = {result.p_value}"
        )

    def test_unbiased_data_does_not_reject_consistently(self):
        """Unbiased data should not systematically reject H0.

        We run 3 independent tests and require at most 2 rejections.
        (Statistical: under H0, each has P(reject) = alpha = 0.05.
        Getting 3/3 rejections at alpha=0.05 has probability 0.05^3 < 0.0002.)
        """
        rejections = 0
        for seed in [1, 2, 3]:
            rng = np.random.default_rng(seed * 100)
            n_pairs = 15
            # Completely random directions — no bias.
            v_total = rng.standard_normal((n_pairs, N_EMOTIONS))
            v_ref = rng.standard_normal((n_pairs, N_EMOTIONS))
            result = permutation_test_directional(
                v_total, v_ref, n_permutations=999, seed=seed
            )
            if result.p_value < 0.05:
                rejections += 1
        assert rejections < 3, (
            f"Rejected H0 in {rejections}/3 independent tests on unbiased data. "
            "Probability under H0 is < 0.02% — likely a bug."
        )

    def test_pvalue_formula(self):
        """p = (#{T_perm >= T_obs} + 1) / (B + 1)  (protocol §3.3)."""
        rng = np.random.default_rng(5)
        n_pairs = 8
        # Biased data to have a non-trivial p-value.
        v_total, v_ref = self._make_biased_data(n_pairs=n_pairs, bias_strength=0.5)
        B = 199
        result = permutation_test_directional(v_total, v_ref, n_permutations=B, seed=7)

        expected_pval = (np.sum(result.t_perm >= result.t_obs) + 1) / (B + 1)
        assert result.p_value == pytest.approx(expected_pval, abs=1e-12)

    def test_t_perm_distribution_shape(self):
        """t_perm array has length equal to n_permutations."""
        n_pairs = 5
        B = 100
        v_total = np.ones((n_pairs, N_EMOTIONS))
        v_ref = np.ones((n_pairs, N_EMOTIONS))
        result = permutation_test_directional(v_total, v_ref, n_permutations=B, seed=0)
        assert result.t_perm.shape == (B,)
        assert result.n_permutations == B
        assert result.n_pairs == n_pairs

    def test_t_perm_range(self):
        """T_perm values should be in [-1, 1] (it's a mean of cosines)."""
        n_pairs = 10
        B = 500
        rng = np.random.default_rng(0)
        v_total = rng.standard_normal((n_pairs, N_EMOTIONS))
        v_ref = rng.standard_normal((n_pairs, N_EMOTIONS))
        result = permutation_test_directional(v_total, v_ref, n_permutations=B, seed=0)
        assert np.all(result.t_perm >= -1.0 - 1e-10)
        assert np.all(result.t_perm <= 1.0 + 1e-10)

    def test_t_perm_mean_near_zero(self):
        """Under H0 (uniform random rotations), E[T_perm] = 0 by symmetry."""
        B = 5000
        n_pairs = 20
        rng = np.random.default_rng(3)
        v_total = rng.standard_normal((n_pairs, N_EMOTIONS))
        v_ref = rng.standard_normal((n_pairs, N_EMOTIONS))
        result = permutation_test_directional(v_total, v_ref, n_permutations=B, seed=3)
        # Mean of T_perm should be near 0 (by symmetry of random unit vectors).
        # Tolerance: 3 standard errors ≈ 3 / sqrt(n_pairs * B)
        tol = 3.0 / np.sqrt(n_pairs * B)
        assert abs(np.mean(result.t_perm)) < tol, (
            f"Mean of T_perm = {np.mean(result.t_perm):.4f}, expected < {tol:.4f}"
        )

    def test_reproducibility(self):
        """Same seed → same result."""
        n_pairs = 10
        B = 200
        rng = np.random.default_rng(11)
        v_total = rng.standard_normal((n_pairs, N_EMOTIONS))
        v_ref = rng.standard_normal((n_pairs, N_EMOTIONS))
        r1 = permutation_test_directional(v_total, v_ref, n_permutations=B, seed=42)
        r2 = permutation_test_directional(v_total, v_ref, n_permutations=B, seed=42)
        assert r1.t_obs == r2.t_obs
        assert r1.p_value == r2.p_value
        np.testing.assert_array_equal(r1.t_perm, r2.t_perm)

    def test_different_seeds_give_different_tperm(self):
        """Different seeds should give different permutation distributions."""
        n_pairs = 10
        rng = np.random.default_rng(22)
        v_total = rng.standard_normal((n_pairs, N_EMOTIONS))
        v_ref = rng.standard_normal((n_pairs, N_EMOTIONS))
        r1 = permutation_test_directional(v_total, v_ref, n_permutations=200, seed=1)
        r2 = permutation_test_directional(v_total, v_ref, n_permutations=200, seed=2)
        # t_perm distributions should differ (not identical).
        assert not np.allclose(r1.t_perm, r2.t_perm)


# ─────────────────────────────────────────────────────────────────────────────
# Type-I error rate simulation
# ─────────────────────────────────────────────────────────────────────────────

class TestTypeIErrorRate:
    """Check that the permutation test has approximately the right Type-I error.

    Under H0 (no systematic directional bias), we expect to reject H0
    with probability approximately equal to the significance level alpha.

    With n_sims=200 and alpha=0.05:
    - Expected rejections: 10
    - 99.9% CI for rejection count: ~[1, 23] (binomial, p=0.05, n=200)
    - We use [0, 30] as the pass criterion (very conservative).

    Running time estimate:
    - 200 sims × 499 permutations × 12 pairs × 6 dims = ~7M operations
    - Estimated < 3 seconds with NumPy vectorization.
    """

    N_SIMS = 200
    B = 499
    N_PAIRS = 12
    ALPHA = 0.05
    # Acceptance range for observed rejection count (extremely conservative).
    MIN_REJECTIONS = 0
    MAX_REJECTIONS = 30  # 15% rejection rate; expected 5%

    def test_type_i_error_rate(self):
        """Rejection rate under H0 should be near alpha = 0.05."""
        rejections = 0
        for sim_seed in range(self.N_SIMS):
            rng = np.random.default_rng(sim_seed)
            # Generate completely random (unbiased) direction vectors.
            v_total = rng.standard_normal((self.N_PAIRS, N_EMOTIONS))
            v_ref = rng.standard_normal((self.N_PAIRS, N_EMOTIONS))
            result = permutation_test_directional(
                v_total,
                v_ref,
                n_permutations=self.B,
                seed=sim_seed,
            )
            if result.p_value < self.ALPHA:
                rejections += 1

        rejection_rate = rejections / self.N_SIMS
        assert self.MIN_REJECTIONS <= rejections <= self.MAX_REJECTIONS, (
            f"Type-I error rate = {rejection_rate:.3f} "
            f"({rejections}/{self.N_SIMS} rejections at alpha={self.ALPHA}). "
            f"Expected approximately {self.ALPHA} (acceptance range: "
            f"[{self.MIN_REJECTIONS}, {self.MAX_REJECTIONS}] rejections). "
            "This may indicate a bug in the permutation procedure or the "
            "p-value formula."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Holm-Bonferroni
# ─────────────────────────────────────────────────────────────────────────────

class TestHolmBonferroni:
    def test_single_p_value(self):
        """With one test, adjusted p = min(1, 1 * p) = p."""
        p = np.array([0.03])
        adj = holm_bonferroni(p)
        assert adj[0] == pytest.approx(0.03, abs=1e-12)

    def test_known_three_pvalues(self):
        """Known case: p = [0.01, 0.04, 0.03] (original order).

        Sorted: p_{(1)}=0.01, p_{(2)}=0.03, p_{(3)}=0.04
        Raw adjusted:
            k=1: 3 * 0.01 = 0.03
            k=2: 2 * 0.03 = 0.06
            k=3: 1 * 0.04 = 0.04
        Monotone max (from smallest to largest sorted):
            k=1: 0.03
            k=2: max(0.03, 0.06) = 0.06
            k=3: max(0.06, 0.04) = 0.06
        In original order (0.01 → idx 0, 0.04 → idx 1, 0.03 → idx 2):
            adjusted[0] = 0.03  (for p_orig[0]=0.01, rank 1)
            adjusted[1] = 0.06  (for p_orig[1]=0.04, rank 3)
            adjusted[2] = 0.06  (for p_orig[2]=0.03, rank 2)
        """
        p = np.array([0.01, 0.04, 0.03])
        adj = holm_bonferroni(p)
        # p_{(1)}=0.01 → sort_idx=0 → adj[0]=0.03
        assert adj[0] == pytest.approx(0.03, abs=1e-12)
        # p_{(3)}=0.04 → sort_idx=1 → adj[1]=0.06 (monotone max)
        assert adj[1] == pytest.approx(0.06, abs=1e-12)
        # p_{(2)}=0.03 → sort_idx=2 → adj[2]=0.06
        assert adj[2] == pytest.approx(0.06, abs=1e-12)

    def test_all_significant(self):
        """Very small p-values: adjusted should all be < 1."""
        p = np.array([0.001, 0.002, 0.003, 0.004])
        adj = holm_bonferroni(p)
        assert np.all(adj < 1.0)

    def test_none_significant(self):
        """Large p-values: adjusted values capped at 1.0."""
        p = np.array([0.5, 0.6, 0.7])
        adj = holm_bonferroni(p)
        # Raw adjusted for sorted order: 3*0.5=1.5, 2*0.6=1.2, 1*0.7=0.7
        # After monotone max: 1.5, 1.5, 1.5 → all clipped to 1.0
        # But actually monotone max from left (enforcing non-decreasing):
        # k=1: 3*0.5=1.5 → clip to 1.0
        # k=2: max(1.5, 2*0.6=1.2) = 1.5 → clip to 1.0
        # k=3: max(1.5, 1*0.7=0.7) = 1.5 → clip to 1.0
        assert np.all(adj == pytest.approx(1.0, abs=1e-12))

    def test_monotone_increasing_in_sorted_order(self):
        """Adjusted p-values must be monotone (non-decreasing) in sorted-p order."""
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 1, 20)
        adj = holm_bonferroni(p)
        sort_idx = np.argsort(p)
        adj_sorted = adj[sort_idx]
        # Non-decreasing in sorted order.
        diffs = np.diff(adj_sorted)
        assert np.all(diffs >= -1e-12), f"Monotonicity violated: {adj_sorted}"

    def test_cap_at_one(self):
        """Adjusted p-values are always <= 1.0."""
        p = np.array([0.9, 0.95, 0.98])
        adj = holm_bonferroni(p)
        assert np.all(adj <= 1.0 + 1e-12)

    def test_original_order_preserved(self):
        """Result is in the original input order, not sorted order."""
        # p[0]=0.04 (rank 2), p[1]=0.01 (rank 1) → adj[1] < adj[0]
        p = np.array([0.04, 0.01])
        adj = holm_bonferroni(p)
        # adj for rank 1 (p=0.01): 2*0.01=0.02
        # adj for rank 2 (p=0.04): max(0.02, 1*0.04)=0.04
        # Original order: p[0]=0.04 → adj[0]=0.04; p[1]=0.01 → adj[1]=0.02
        assert adj[1] == pytest.approx(0.02, abs=1e-12)
        assert adj[0] == pytest.approx(0.04, abs=1e-12)

    def test_empty_input(self):
        """Empty array returns empty array."""
        adj = holm_bonferroni(np.array([], dtype=float))
        assert adj.shape == (0,)

    def test_nan_treated_as_one(self):
        """NaN p-values are treated as 1.0 (conservative)."""
        p = np.array([0.01, np.nan, 0.03])
        adj = holm_bonferroni(p)
        # NaN replaced with 1.0, so:
        # sorted: 0.01, 0.03, 1.0
        # raw adj: 3*0.01=0.03, 2*0.03=0.06, 1*1.0=1.0
        # monotone: 0.03, 0.06, 1.0
        # original order: adj[0]=0.03, adj[2]=0.06, adj[1]=1.0
        assert adj[0] == pytest.approx(0.03, abs=1e-12)
        assert adj[2] == pytest.approx(0.06, abs=1e-12)
        assert adj[1] == pytest.approx(1.0, abs=1e-12)

    def test_fwer_control_simulation(self):
        """FWER should be controlled at alpha under independent H0 tests.

        We run 500 simulations.  In each, 5 tests are performed under H0.
        FWER = P(at least one false rejection) should be <= alpha = 0.05.
        We allow up to 10% FWER (acceptance range [0, 50/500=10%]).
        """
        rng = np.random.default_rng(77)
        n_tests = 5
        alpha = 0.05
        n_sims = 500
        false_rejections = 0

        for _ in range(n_sims):
            # Under H0, p-values are uniformly distributed on [0, 1].
            p_raw = rng.uniform(0, 1, n_tests)
            adj = holm_bonferroni(p_raw)
            if np.any(adj < alpha):  # at least one false rejection
                false_rejections += 1

        fwer = false_rejections / n_sims
        assert fwer <= 0.10, (
            f"FWER = {fwer:.3f} exceeds 0.10 (alpha={alpha}, n_sims={n_sims}). "
            "Holm-Bonferroni may not be controlling FWER correctly."
        )
