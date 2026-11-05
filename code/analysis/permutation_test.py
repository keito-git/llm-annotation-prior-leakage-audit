"""
Directional permutation test for H1 (§3) and Holm-Bonferroni correction (§3.4).

Protocol: 実験プロトコル_v1.md §3

Test
----
H0: The direction of LLM divergence vectors v_total(l, m) is uniformly
    distributed on S^{N_EMOTIONS-1} with respect to v_ref(l).
    (No systematic pull toward the English reference direction.)

Test statistic (§3.2):
    T_obs = mean_{l,m} cos( v_total(l,m),  v_ref(l) )

Permutation (§3.3):
    Replace each v_total(l,m) with a random unit vector on S^5,
    recompute T_perm.  Repeat B = 10,000 times.
    p = (#{T_perm >= T_obs} + 1) / (B + 1)

Multiple-comparison correction (§3.4):
    Holm-Bonferroni on the following families of tests:
      1. Global (all languages × all models)     — 1 test
      2. Per-model (each model, all languages)   — M tests
      3. Resource-group (low- vs. high-resource) — 2 tests
      4. Per-emotion (each emotion dimension)    — 6 tests

Date: 2026-07-03
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PermTestResult:
    """Output of permutation_test_directional."""
    t_obs: float
    """Observed test statistic T_obs = mean cos(v_total, v_ref)."""
    p_value: float
    """Permutation p-value = (#{T_perm >= T_obs} + 1) / (B + 1)."""
    t_perm: np.ndarray = field(repr=False)
    """Permutation null distribution, shape (n_permutations,)."""
    n_pairs: int = 0
    """Number of (language, model) pairs used."""
    n_permutations: int = 0
    """Number of permutation repetitions (B)."""


# ─────────────────────────────────────────────────────────────────────────────
# Utility: random unit vectors on S^{dim-1}
# ─────────────────────────────────────────────────────────────────────────────

def random_unit_vectors(
    n_samples: int,
    dim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n_samples uniform random unit vectors on S^{dim-1}.

    Method: draw from N(0, I_{dim}) and L2-normalize each row.
    The surface measure on S^{dim-1} is the unique rotation-invariant
    measure, and this sampling method produces it exactly.

    Parameters
    ----------
    n_samples:
        Number of unit vectors to generate.
    dim:
        Dimensionality (6 for BRIGHTER 6-emotion space).
    rng:
        NumPy Generator (e.g. np.random.default_rng(42)).

    Returns
    -------
    np.ndarray of shape (n_samples, dim), each row is a unit vector.
    """
    raw = rng.standard_normal((n_samples, dim))
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    # Guard against (astronomically rare) zero vector.
    norms = np.where(norms < 1e-15, 1.0, norms)
    return raw / norms


# ─────────────────────────────────────────────────────────────────────────────
# Cosine similarity with zero-vector handling
# ─────────────────────────────────────────────────────────────────────────────

def cosine_similarity_signed(u: np.ndarray, v: np.ndarray) -> float:
    """Signed cosine similarity between two vectors.

    Returns 0.0 if either vector is the zero vector (rather than NaN).

    Parameters
    ----------
    u, v:
        1-D arrays of the same length.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    norm_u = float(np.linalg.norm(u))
    norm_v = float(np.linalg.norm(v))
    if norm_u < 1e-15 or norm_v < 1e-15:
        return 0.0
    return float(np.dot(u, v) / (norm_u * norm_v))


# ─────────────────────────────────────────────────────────────────────────────
# Test statistic
# ─────────────────────────────────────────────────────────────────────────────

def compute_test_statistic(
    v_total_array: np.ndarray,
    v_ref_array: np.ndarray,
) -> float:
    """T = mean_{l,m} cos( v_total(l,m), v_ref(l) )  (§3.2).

    Parameters
    ----------
    v_total_array:
        Divergence vectors for all (language, model) pairs.
        Shape (n_pairs, dim).  Each row = P_LLM - P_native for one pair.
    v_ref_array:
        Reference direction vectors for the corresponding pairs.
        Shape (n_pairs, dim).  Each row = P_EN_ref - P_native for the language.
        Multiple models for the same language share the same v_ref row.

    Returns
    -------
    float in [-1, 1].  Positive = systematic pull toward English direction.
    """
    v_total = np.asarray(v_total_array, dtype=float)
    v_ref = np.asarray(v_ref_array, dtype=float)
    if v_total.shape != v_ref.shape or v_total.ndim != 2:
        raise ValueError(
            f"v_total and v_ref must be 2D arrays of the same shape; "
            f"got {v_total.shape} and {v_ref.shape}"
        )
    n_pairs = v_total.shape[0]
    cos_vals = np.array(
        [cosine_similarity_signed(v_total[i], v_ref[i]) for i in range(n_pairs)]
    )
    return float(np.mean(cos_vals))


# ─────────────────────────────────────────────────────────────────────────────
# Main permutation test
# ─────────────────────────────────────────────────────────────────────────────

def permutation_test_directional(
    v_total_array: np.ndarray,
    v_ref_array: np.ndarray,
    n_permutations: int = 10_000,
    seed: int = 42,
) -> PermTestResult:
    """Directional permutation test for H1 (§3).

    H0: v_total(l, m) directions are uniformly distributed on S^{dim-1}
        with respect to v_ref(l).

    Permutation: Replace each v_total row with a random unit vector on S^5,
    compute T_perm.  Repeat n_permutations times.

    p-value = (#{T_perm >= T_obs} + 1) / (n_permutations + 1)

    Parameters
    ----------
    v_total_array:
        Shape (n_pairs, dim).  P_LLM - P_native for each (language, model).
    v_ref_array:
        Shape (n_pairs, dim).  P_EN_ref - P_native for each language.
        (Multiple model rows for the same language should repeat the same v_ref.)
    n_permutations:
        Number of random permutations (B in protocol, default 10,000).
    seed:
        RNG seed for reproducibility.  Must be one of the 5 protocol seeds
        {42, 123, 456, 789, 1024} for official runs.

    Returns
    -------
    PermTestResult

    Notes
    -----
    - The alternative hypothesis is *one-sided* (T_obs > 0 = English direction).
      The p-value is therefore also one-sided.
    - For the alternative directional permutation (label-shuffle), call this
      function with v_ref rows permuted: v_ref_shuffled = rng.permutation(v_ref_array).
    """
    v_total = np.asarray(v_total_array, dtype=float)
    v_ref = np.asarray(v_ref_array, dtype=float)
    if v_total.shape != v_ref.shape or v_total.ndim != 2:
        raise ValueError(
            f"v_total and v_ref must be 2D arrays of the same shape; "
            f"got {v_total.shape} and {v_ref.shape}"
        )
    n_pairs, dim = v_total.shape

    # Compute observed test statistic.
    t_obs = compute_test_statistic(v_total, v_ref)

    # Pre-compute unit vectors for v_ref (to speed up dot products in the loop).
    # shape (n_pairs, dim)
    v_ref_norms = np.linalg.norm(v_ref, axis=1, keepdims=True)
    # Replace near-zero norms with 1 to avoid division-by-zero.
    v_ref_norms_safe = np.where(v_ref_norms < 1e-15, 1.0, v_ref_norms)
    v_ref_unit = v_ref / v_ref_norms_safe  # shape (n_pairs, dim)
    # Zero-out rows where v_ref is the zero vector (these contribute 0 to mean).
    zero_ref_mask = (v_ref_norms.ravel() < 1e-15)
    v_ref_unit[zero_ref_mask] = 0.0

    rng = np.random.default_rng(seed)
    t_perm = np.empty(n_permutations, dtype=float)

    for b in range(n_permutations):
        # Draw random unit vectors on S^{dim-1}.
        rand_vecs = random_unit_vectors(n_pairs, dim, rng)  # shape (n_pairs, dim)
        # T_perm = mean of dot(rand_vec_i, v_ref_unit_i) for each pair.
        # (cosine of rand_vec with v_ref equals dot product with v_ref_unit.)
        dots = np.sum(rand_vecs * v_ref_unit, axis=1)  # shape (n_pairs,)
        t_perm[b] = float(np.mean(dots))

    # One-sided p-value (right tail).
    p_value = (float(np.sum(t_perm >= t_obs)) + 1.0) / (n_permutations + 1.0)

    return PermTestResult(
        t_obs=t_obs,
        p_value=p_value,
        t_perm=t_perm,
        n_pairs=n_pairs,
        n_permutations=n_permutations,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Holm-Bonferroni multiple-comparison correction – §3.4
# ─────────────────────────────────────────────────────────────────────────────

def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values.

    Procedure:
    1. Sort raw p-values in ascending order: p_{(1)} <= ... <= p_{(n)}.
    2. Raw adjusted value for rank k (1-indexed): (n - k + 1) * p_{(k)}.
    3. Enforce monotonicity via cumulative max from smallest to largest.
    4. Cap at 1.0.

    Parameters
    ----------
    p_values:
        1-D array of raw p-values.  May contain NaN (treated as 1.0).

    Returns
    -------
    np.ndarray of shape (n,): adjusted p-values in the ORIGINAL order
    (i.e. p_values[i] corresponds to adjusted[i]).

    Notes
    -----
    The Holm-Bonferroni method controls the familywise error rate (FWER) under
    arbitrary dependence among tests (unlike Bonferroni, it is uniformly more
    powerful because it uses sequential step-down thresholds).

    Example
    -------
    >>> holm_bonferroni(np.array([0.01, 0.04, 0.03]))
    # Input order: p[0]=0.01, p[1]=0.04, p[2]=0.03
    # Sorted:      p_{(1)}=0.01, p_{(2)}=0.03, p_{(3)}=0.04
    # Raw adj:     3*0.01=0.03,  2*0.03=0.06,  1*0.04=0.04
    # max.accumulate: 0.03, max(0.03,0.06)=0.06, max(0.06,0.04)=0.06
    # In original order: adj[0]=0.03, adj[1]=0.06, adj[2]=0.06
    array([0.03, 0.06, 0.06])
    """
    p = np.asarray(p_values, dtype=float).copy()
    if p.ndim != 1:
        raise ValueError(f"p_values must be 1-D; got shape {p.shape}")

    n = len(p)
    if n == 0:
        return np.empty(0, dtype=float)

    # Replace NaN with 1.0 (conservative: NaN tests are treated as non-significant).
    nan_mask = np.isnan(p)
    p[nan_mask] = 1.0

    # Sort ascending, remember original indices.
    sort_idx = np.argsort(p)
    p_sorted = p[sort_idx]

    # Compute raw adjusted values.
    ranks = np.arange(1, n + 1)           # 1, 2, ..., n
    multipliers = n - ranks + 1           # n, n-1, ..., 1
    raw_adj = multipliers * p_sorted

    # Enforce monotonicity: each adjusted value >= all previous adjusted values.
    # np.maximum.accumulate from left ensures adj_{(k)} >= adj_{(k-1)}.
    # (Forward cumulative maximum is the standard Holm step-down procedure.)
    adj_sorted = np.maximum.accumulate(raw_adj)

    # Cap at 1.0.
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)

    # Return in original order.
    adjusted = np.empty(n, dtype=float)
    adjusted[sort_idx] = adj_sorted
    return adjusted
