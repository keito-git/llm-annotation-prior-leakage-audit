"""
Shared emotion distribution utilities for IPM Special Issue A/B.

Functions:
  - jsd(p, q): Jensen-Shannon Divergence
  - kld(p, q): Kullback-Leibler Divergence (p || q)
  - tvd(p, q): Total Variation Distance
  - cosine_dist(p, q): 1 - cosine_similarity
  - safe_normalize(v): L1 normalization with zero-vector guard
  - set_all_seeds(seed): reproducibility helper

Design notes:
  - All distributions treated as 1D numpy float64 arrays summing to 1.
  - Epsilon added before log() to avoid log(0); documented in each function.
  - No GPU usage; CPU-only.

Date: 2026-07-03
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np
from scipy.spatial.distance import cosine as scipy_cosine


EMOTIONS_6 = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
EPSILON = 1e-12  # floor to avoid log(0); equivalent to Laplace smoothing alpha=1e-12


def set_all_seeds(seed: int) -> None:
    """Set random, numpy seeds for reproducibility (no torch in this module)."""
    random.seed(seed)
    np.random.seed(seed)


def safe_normalize(v: np.ndarray, eps: float = EPSILON) -> np.ndarray:
    """L1-normalize array v; return uniform if v is all-zero."""
    v = np.array(v, dtype=np.float64)
    total = v.sum()
    if total < eps:
        # Return uniform over non-nan positions (fallback)
        n = len(v)
        return np.ones(n, dtype=np.float64) / n
    return v / total


def jsd(p: np.ndarray, q: np.ndarray, eps: float = EPSILON) -> float:
    """
    Jensen-Shannon Divergence: JSD(p, q) = 0.5*KLD(p||m) + 0.5*KLD(q||m).

    - Symmetric and bounded in [0, log(2)] (nats). Here uses log base 2: [0, 1].
    - sqrt(JSD) is a proper metric (Jensen-Shannon distance).
    - Uses epsilon floor to handle zeros; both p and q are L1-normalized before computation.

    Args:
        p, q: distribution arrays (will be normalized internally)
        eps: small floor to avoid log(0)

    Returns:
        JSD value in [0, 1] (bits, log base 2)
    """
    p = safe_normalize(np.array(p, dtype=np.float64))
    q = safe_normalize(np.array(q, dtype=np.float64))
    m = 0.5 * (p + q)
    # KLD with epsilon floor
    p_safe = np.maximum(p, eps)
    q_safe = np.maximum(q, eps)
    m_safe = np.maximum(m, eps)
    kl_pm = np.sum(p_safe * np.log2(p_safe / m_safe))
    kl_qm = np.sum(q_safe * np.log2(q_safe / m_safe))
    val = 0.5 * kl_pm + 0.5 * kl_qm
    # Clamp to [0, 1] to handle floating-point imprecision
    return float(np.clip(val, 0.0, 1.0))


def kld(p: np.ndarray, q: np.ndarray, eps: float = EPSILON) -> float:
    """
    Kullback-Leibler Divergence: KLD(p || q) (asymmetric).

    Args:
        p, q: distribution arrays (will be normalized internally)
        eps: small floor for q to avoid division by zero

    Returns:
        KLD in bits [0, inf)
    """
    p = safe_normalize(np.array(p, dtype=np.float64))
    q = safe_normalize(np.array(q, dtype=np.float64))
    p_safe = np.maximum(p, eps)
    q_safe = np.maximum(q, eps)
    return float(np.sum(p_safe * np.log2(p_safe / q_safe)))


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    """
    Total Variation Distance: 0.5 * sum |p_i - q_i|.

    Bounded in [0, 1].
    """
    p = safe_normalize(np.array(p, dtype=np.float64))
    q = safe_normalize(np.array(q, dtype=np.float64))
    return float(0.5 * np.sum(np.abs(p - q)))


def cosine_dist(p: np.ndarray, q: np.ndarray, eps: float = EPSILON) -> float:
    """
    Cosine distance: 1 - cosine_similarity(p, q). Bounded in [0, 2].

    Both p and q are L1-normalized before computation for scale invariance.
    """
    p = safe_normalize(np.array(p, dtype=np.float64))
    q = safe_normalize(np.array(q, dtype=np.float64))
    if np.linalg.norm(p) < eps or np.linalg.norm(q) < eps:
        return 0.0
    return float(scipy_cosine(p, q))


def all_metrics(p: np.ndarray, q: np.ndarray) -> dict[str, float]:
    """Compute all registered divergence metrics between p and q."""
    return {
        "JSD":     jsd(p, q),
        "KLD_pq":  kld(p, q),     # KLD(native || projected)
        "KLD_qp":  kld(q, p),     # KLD(projected || native)
        "TVD":     tvd(p, q),
        "cosine":  cosine_dist(p, q),
    }


def bootstrap_jsd(
    brighter_soft: np.ndarray,      # shape (N_brighter, 6) - per-text soft labels
    xed_binary: np.ndarray,          # shape (N_xed, 6) - per-text binary labels
    n_bootstrap: int = 10_000,
    seeds: tuple[int, ...] = (42, 123, 456, 789, 1024),
) -> dict[str, float]:
    """
    Bootstrap 95% CI for corpus-level JSD(P_native, P_projected).

    Resamples both corpora independently with replacement, recomputes
    corpus-level distributions (column means), and computes JSD.

    Args:
        brighter_soft: per-text soft label distributions (Tier-1 or Tier-3)
        xed_binary: per-text binary label vectors from XED
        n_bootstrap: number of bootstrap samples per seed
        seeds: tuple of random seeds for 5-seed replication

    Returns:
        dict with mean, std, ci_lo (2.5%), ci_hi (97.5%), and per-seed stats
    """
    jsd_values: list[float] = []

    for seed in seeds:
        rng = np.random.RandomState(seed)
        seed_jsd: list[float] = []
        N_b = len(brighter_soft)
        N_x = len(xed_binary)

        for _ in range(n_bootstrap // len(seeds)):
            # Resample both corpora
            idx_b = rng.randint(0, N_b, size=N_b)
            idx_x = rng.randint(0, N_x, size=N_x)
            p = brighter_soft[idx_b].mean(axis=0)
            q = xed_binary[idx_x].mean(axis=0)
            seed_jsd.append(jsd(p, q))

        jsd_values.extend(seed_jsd)

    arr = np.array(jsd_values)
    return {
        "mean":  float(arr.mean()),
        "std":   float(arr.std()),
        "ci_lo": float(np.percentile(arr, 2.5)),
        "ci_hi": float(np.percentile(arr, 97.5)),
        "n_samples": len(arr),
    }


def per_text_jsd_vs_corpus(
    brighter_soft: np.ndarray,    # (N, 6) - per-text BRIGHTER soft labels
    xed_corpus_dist: np.ndarray,  # (6,) - XED corpus-level distribution
) -> np.ndarray:
    """
    Compute per-text JSD(p_native(t), P_XED) for Kruskal-Wallis test.

    Each BRIGHTER text t contributes one JSD value: how surprising is its
    individual annotator distribution relative to the XED corpus distribution.

    Args:
        brighter_soft: per-text soft label matrix
        xed_corpus_dist: XED corpus-level distribution (will be L1-normalized)

    Returns:
        1D array of per-text JSD values, shape (N,)
    """
    q = safe_normalize(xed_corpus_dist)
    result = np.array([jsd(p, q) for p in brighter_soft])
    return result
