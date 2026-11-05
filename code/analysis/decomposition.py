"""
Four diagnostic measures for LLM annotation divergence (Paper B).

Protocol: 実験プロトコル_v1.md §2

v1.4 design change: additive decomposition abandoned → four INDEPENDENT diagnostic measures.
JSD is nonlinear; exact additive partitioning is impossible (§2.5).

Measures
--------
D_total  – §2.1
    D_total(l, m) = JSD(P_LLM_direct(l,m), P_native(l))
    Overall divergence from native ground truth.

D_trans  – §2.2  (translationese)
    D_trans(l, m) = JSD(P_LLM_direct(l,m), P_LLM_translate(l,m))
    Implicit vs explicit translation difference.

D_prior  – §2.3  (prior leakage, signed_proj)
    v_total = P_LLM_direct - P_native
    v_ref   = P_EN_ref     - P_native
    signed_proj = (v_total · v_ref) / |v_ref|   (positive = toward English prior)
    D_prior = |signed_proj|

D_ambig  – §2.4  [v1.4 redefined]
    Case B (main): JSD(P_native(l), U)  where U = uniform [1/6]*6
        Range [0, ln(2)].  High = P_native is CERTAIN (far from uniform).
        Low  = P_native is AMBIGUOUS (close to uniform).
    Case A (Tier-1, annotation-level):
        mean_{t} mean_{e} Bernoulli_H(p_e(t))

Rationale for D_ambig redefinition (v1.4):
    Old: H(P_native) ∈ [0, ln(6)=1.79] — different scale from JSD.
    New: JSD(P_native, U) ∈ [0, ln(2)=0.693] — same scale as D_total, D_trans.
    Enables visual comparison in the same table without scale correction.
    Interpretation: large D_ambig → clear native distribution → D_total deviation
    is more attributable to the LLM than to native ambiguity.

NOTE: D_residual is DEPRECATED (v1.4).  compute_residual() is retained for
      non-additivity quantification in supplementary analysis only.

All distributions are 6-dimensional probability vectors:
    order = [anger, disgust, fear, joy, sadness, surprise]
All JSD values use natural log (nats); range [0, ln(2)].

Date: 2026-07-03 (v1.4 update same day)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special as sp_special
from scipy import stats as sp_stats

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# Canonical emotion order shared with BRIGHTER and all downstream code.
EMOTIONS: list[str] = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
N_EMOTIONS: int = len(EMOTIONS)

# Maximum possible JSD in nats (ln(2) when distributions are orthogonal).
JSD_MAX_NATS: float = float(np.log(2))


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TranslatneseResult:
    """Output of compute_translationese_component."""
    d_trans: float
    """JSD(P_cond1, P_cond3) in nats.  0 = LLM processes as explicit translation."""
    v_trans: np.ndarray
    """Direction vector P_cond3 - P_cond1, shape (N_EMOTIONS,).
    Represents 'what explicit translation adds over implicit processing'."""


@dataclass
class PriorLeakageResult:
    """Output of compute_prior_leakage_component."""
    d_prior: float
    """Magnitude of scalar projection: |v_total · v_ref| / |v_ref|.
    Larger = LLM error more aligned with English prior direction."""
    signed_proj: float
    """Signed projection: (v_total · v_ref) / |v_ref|.
    Positive = error points *toward* English distribution (prior leakage).
    Negative = error points *away from* English distribution."""
    v_total: np.ndarray
    """P_LLM_cond1 - P_native, shape (N_EMOTIONS,)."""
    v_ref: np.ndarray
    """P_EN_ref - P_native, shape (N_EMOTIONS,)."""


@dataclass
class ValidationResult:
    """Output of validate_ambiguity_proxy (Case A vs Case B Spearman check)."""
    rho: float
    """Spearman rank correlation between D_ambig_A and D_ambig_B."""
    p_value: float
    """Two-sided p-value of the correlation."""
    n_langs: int
    """Number of languages used (Tier-1 set with both A and B estimates)."""
    is_valid: bool
    """True if rho > 0.6 (threshold from protocol §2.4: Case B is valid proxy)."""


# ─────────────────────────────────────────────────────────────────────────────
# Input validation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _assert_distribution(p: np.ndarray, name: str = "p") -> None:
    """Raise ValueError if p is not a valid probability distribution.

    Checks:
    - shape is (N_EMOTIONS,)
    - all entries >= 0
    - sums to 1 (tolerance 1e-6)
    """
    p = np.asarray(p, dtype=float)
    if p.shape != (N_EMOTIONS,):
        raise ValueError(
            f"{name} must have shape ({N_EMOTIONS},) = {N_EMOTIONS} emotions; "
            f"got shape {p.shape}"
        )
    if np.any(p < -1e-9):
        raise ValueError(f"{name} contains negative entries: {p}")
    total = float(np.sum(p))
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"{name} does not sum to 1 (sum = {total:.8f}); "
            "pass an L1-normalized distribution"
        )


def _clip_distribution(p: np.ndarray) -> np.ndarray:
    """Clip tiny negatives (numerical noise) and renormalize."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, None)
    s = p.sum()
    if s <= 0.0:
        raise ValueError("Distribution sums to 0 after clipping.")
    return p / s


# ─────────────────────────────────────────────────────────────────────────────
# Core divergence utilities
# ─────────────────────────────────────────────────────────────────────────────

def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence between two probability distributions (nats).

    JSD(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m),  m = (p + q) / 2

    Parameters
    ----------
    p, q:
        Shape (N_EMOTIONS,) probability distributions summing to 1.
        Entries must be non-negative (tolerance 1e-9) and sum to 1 (tolerance 1e-6).

    Returns
    -------
    float in [0, ln(2)] (nats).  0 iff p == q.

    Notes
    -----
    scipy.special.rel_entr handles 0 * log(0/y) = 0 correctly.
    Strict input validation is applied first; tiny numerical noise (|entry| < 1e-9)
    is then clipped to zero before computing the divergence.
    """
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    _assert_distribution(p_arr, "p")
    _assert_distribution(q_arr, "q")
    p = _clip_distribution(p_arr)
    q = _clip_distribution(q_arr)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch: p={p.shape}, q={q.shape}")
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(sp_special.rel_entr(p, m)))  # KL(p || m)
    kl_qm = float(np.sum(sp_special.rel_entr(q, m)))  # KL(q || m)
    result = 0.5 * (kl_pm + kl_qm)
    # Numerical safety: clamp to [0, ln(2)]
    return float(np.clip(result, 0.0, JSD_MAX_NATS))


def _entropy(p: np.ndarray) -> float:
    """Shannon entropy H(p) in nats. Handles zeros via sp_special.entr."""
    p = np.asarray(p, dtype=float)
    return float(np.sum(sp_special.entr(p)))  # entr(x) = -x*log(x) for x > 0


def _bernoulli_entropy(prob: float) -> float:
    """Bernoulli entropy H(p) = -p*log(p) - (1-p)*log(1-p) in nats."""
    p = float(np.clip(prob, 0.0, 1.0))
    return float(sp_special.entr(p) + sp_special.entr(1.0 - p))


# ─────────────────────────────────────────────────────────────────────────────
# (a) Translationese component – §2.2
# ─────────────────────────────────────────────────────────────────────────────

def compute_translationese_component(
    p_cond1: np.ndarray,
    p_cond3: np.ndarray,
) -> TranslatneseResult:
    """Estimate translationese component D_trans.

    D_trans(l, m) = JSD(P_LLM_cond1(l,m), P_LLM_cond3(l,m))

    Interpretation (§2.2):
    - D_trans is *small* → LLM internally translates (cond1 ≈ cond3).
    - D_trans is *large* → LLM processes the target language directly.

    Parameters
    ----------
    p_cond1:
        Corpus-level distribution from Condition 1 (target-lang prompt, native text).
        Shape (N_EMOTIONS,), L1-normalized.
    p_cond3:
        Corpus-level distribution from Condition 3 (NLLB-translated → English prompt).
        Shape (N_EMOTIONS,), L1-normalized.

    Returns
    -------
    TranslatneseResult
    """
    _assert_distribution(p_cond1, "p_cond1")
    _assert_distribution(p_cond3, "p_cond3")

    d_trans = jsd(p_cond1, p_cond3)
    # Direction: what explicit translation adds over implicit processing.
    v_trans = np.asarray(p_cond3, dtype=float) - np.asarray(p_cond1, dtype=float)

    return TranslatneseResult(d_trans=d_trans, v_trans=v_trans)


# ─────────────────────────────────────────────────────────────────────────────
# (b) Prior leakage component – §2.3
# ─────────────────────────────────────────────────────────────────────────────

def compute_prior_leakage_component(
    p_llm_cond1: np.ndarray,
    p_native: np.ndarray,
    p_en_ref: np.ndarray,
) -> PriorLeakageResult:
    """Estimate prior leakage component D_prior via scalar projection.

    v_total = P_LLM_cond1 - P_native    (LLM annotation error vector)
    v_ref   = P_EN_ref    - P_native    (direction toward English prior)

    D_prior = |v_total · v_ref| / |v_ref|   (§2.3)

    Signed projection (positive = leakage toward English):
        signed_proj = (v_total · v_ref) / |v_ref|

    Parameters
    ----------
    p_llm_cond1:
        LLM corpus-level distribution from Condition 1.  Shape (N_EMOTIONS,).
    p_native:
        BRIGHTER native annotator corpus-level distribution for language l.
        Shape (N_EMOTIONS,).
    p_en_ref:
        English reference distribution (GoEmotions → 6-emotion, L1-normalized).
        Shape (N_EMOTIONS,).

    Returns
    -------
    PriorLeakageResult

    Notes
    -----
    If |v_ref| is very small (< 1e-10), the result is mathematically ill-defined
    (English and native distributions are nearly identical).  In this case
    d_prior and signed_proj are returned as 0.0 with a warning.
    """
    _assert_distribution(p_llm_cond1, "p_llm_cond1")
    _assert_distribution(p_native, "p_native")
    _assert_distribution(p_en_ref, "p_en_ref")

    p_llm = np.asarray(p_llm_cond1, dtype=float)
    p_nat = np.asarray(p_native, dtype=float)
    p_ref = np.asarray(p_en_ref, dtype=float)

    v_total = p_llm - p_nat   # error vector
    v_ref = p_ref - p_nat     # direction toward English prior

    ref_norm = float(np.linalg.norm(v_ref))

    if ref_norm < 1e-10:
        # English and native distributions are essentially identical;
        # projection is undefined.  Return zero with a warning.
        import warnings
        warnings.warn(
            "p_en_ref ≈ p_native (|v_ref| < 1e-10). "
            "Prior leakage projection is undefined; returning 0.0.",
            RuntimeWarning,
            stacklevel=2,
        )
        return PriorLeakageResult(
            d_prior=0.0,
            signed_proj=0.0,
            v_total=v_total,
            v_ref=v_ref,
        )

    # Scalar projection of v_total onto v_ref direction.
    signed_proj = float(np.dot(v_total, v_ref) / ref_norm)
    d_prior = abs(signed_proj)

    return PriorLeakageResult(
        d_prior=d_prior,
        signed_proj=signed_proj,
        v_total=v_total,
        v_ref=v_ref,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Total divergence – §2.1
# ─────────────────────────────────────────────────────────────────────────────

def compute_total_divergence(
    p_llm: np.ndarray,
    p_native: np.ndarray,
) -> float:
    """D_total(l, m) = JSD(P_LLM(l, m), P_native(l))  in nats.

    Parameters
    ----------
    p_llm:
        LLM corpus-level distribution.  Shape (N_EMOTIONS,).
    p_native:
        Native annotator corpus-level distribution.  Shape (N_EMOTIONS,).
    """
    _assert_distribution(p_llm, "p_llm")
    _assert_distribution(p_native, "p_native")
    return jsd(p_llm, p_native)


# ─────────────────────────────────────────────────────────────────────────────
# (c) True ambiguity – §2.4
# ─────────────────────────────────────────────────────────────────────────────

def compute_ambiguity_A(
    annotator_votes: np.ndarray,
) -> float:
    """Estimate true ambiguity component D_ambig_A (Case A, Tier-1 languages).

    For each text t and each emotion e, compute Bernoulli entropy of the
    fraction of annotators who voted positively:

        H_e(t) = -p_e * log(p_e) - (1-p_e) * log(1-p_e)

    D_ambig_A = mean over t of mean over e of H_e(t)

    Parameters
    ----------
    annotator_votes:
        Binary (0/1) annotation matrix, shape (n_texts, n_emotions, n_annotators).
        NaN entries are treated as missing and excluded from the mean.
        Rows correspond to texts, columns to emotions (EMOTIONS order),
        depth to individual annotators.

    Returns
    -------
    float  D_ambig_A in nats.  0 = full agreement;  ln(2) ≈ 0.693 = max disagreement.

    Notes
    -----
    For single-annotator languages, all votes are 0 or 1 and Bernoulli entropy = 0.
    Tier-2/3 languages should use compute_ambiguity_B instead.
    """
    votes = np.asarray(annotator_votes, dtype=float)
    if votes.ndim != 3:
        raise ValueError(
            f"annotator_votes must be 3D (n_texts, n_emotions, n_annotators); "
            f"got ndim={votes.ndim}"
        )
    n_texts, n_emotions, _ = votes.shape
    if n_emotions != N_EMOTIONS:
        raise ValueError(
            f"Expected {N_EMOTIONS} emotions (axis 1); got {n_emotions}"
        )

    # p_e(t): fraction of non-NaN annotators who labeled emotion e for text t.
    # Shape: (n_texts, n_emotions)
    with np.errstate(invalid="ignore"):  # suppress 0/0 warning for all-NaN slices
        p_per_text_emotion = np.nanmean(votes, axis=2)  # (n_texts, n_emotions)

    # Bernoulli entropy per (text, emotion).
    # vectorized: H(p) = entr(p) + entr(1-p) via scipy
    p_flat = p_per_text_emotion.ravel()
    h_flat = np.array([_bernoulli_entropy(p) for p in p_flat])
    h_matrix = h_flat.reshape(n_texts, n_emotions)

    # Mean over all valid (text, emotion) pairs.
    return float(np.nanmean(h_matrix))


def compute_ambiguity_B(p_native: np.ndarray) -> float:
    """Estimate D_ambig (Case B) = JSD(P_native, Uniform).  [v1.4 redefined]

    D_ambig_B(l) = JSD(P_native(l), U)
        where U = [1/N_EMOTIONS, ...] = uniform distribution over 6 emotions.

    Range: [0, ln(2)] ≈ [0, 0.693]  (same scale as D_total and D_trans)

    Interpretation:
        Large D_ambig_B  → P_native is FAR from uniform → CLEAR native distribution
        Small D_ambig_B  → P_native is CLOSE to uniform → AMBIGUOUS native distribution

    v1.4 change summary:
        Old: H(P_native) ∈ [0, ln(6)=1.79] — different scale from JSD-based measures.
        New: JSD(P_native, U) ∈ [0, ln(2)=0.693] — same scale as D_total and D_trans.
        Note: interpretation is INVERTED relative to entropy:
            entropy large ↔ JSD(P_native, U) small  (both indicate an ambiguous P_native).

    Parameters
    ----------
    p_native:
        BRIGHTER native corpus-level distribution for language l.
        Shape (N_EMOTIONS,), L1-normalized.

    Returns
    -------
    float  JSD(P_native, U) in nats.  Range [0, ln(2)].

    Notes
    -----
    Use validate_ambiguity_proxy() to confirm Case B is an adequate proxy for
    Case A on the 12 Tier-1 languages before extrapolating to Tier-2/3.
    """
    _assert_distribution(p_native, "p_native")
    uniform = np.ones(N_EMOTIONS, dtype=float) / N_EMOTIONS
    return jsd(np.asarray(p_native, dtype=float), uniform)


def validate_ambiguity_proxy(
    d_ambig_a_per_lang: np.ndarray,
    d_ambig_b_per_lang: np.ndarray,
) -> ValidationResult:
    """Validate Case B as a proxy for Case A via Spearman rank correlation.

    Run on the 12 Tier-1 languages that have individual annotator data.
    Protocol §2.4: rho > 0.6 → Case B extrapolation to Tier-2/3 is accepted;
    rho <= 0.6 → report limitation in Discussion; use Tier-1 results as primary.

    Parameters
    ----------
    d_ambig_a_per_lang:
        D_ambig_A values per language.  Shape (n_langs,).
    d_ambig_b_per_lang:
        D_ambig_B values for the same languages.  Shape (n_langs,).

    Returns
    -------
    ValidationResult
    """
    a = np.asarray(d_ambig_a_per_lang, dtype=float)
    b = np.asarray(d_ambig_b_per_lang, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Both inputs must be 1D arrays of the same length.")
    if len(a) < 3:
        raise ValueError(
            f"Need at least 3 languages for Spearman rho; got {len(a)}."
        )

    result = sp_stats.spearmanr(a, b)
    rho = float(result.statistic)
    p_val = float(result.pvalue)
    THRESHOLD = 0.6

    return ValidationResult(
        rho=rho,
        p_value=p_val,
        n_langs=len(a),
        is_valid=rho > THRESHOLD,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Residual – §2.5
# ─────────────────────────────────────────────────────────────────────────────

def compute_residual(
    d_total: float,
    d_trans: float,
    d_prior: float,
    d_ambig: float,
) -> float:
    """[DEPRECATED v1.4] Residual = D_total - D_trans - D_prior - D_ambig.

    DEPRECATED: D_residual is removed from the main analysis in protocol v1.4.
    Four measures (D_total, D_trans, D_prior, D_ambig) are treated as
    INDEPENDENT diagnostics; additive partitioning is abandoned because JSD
    is nonlinear (§2.5).

    This function is retained ONLY for supplementary non-additivity quantification
    (i.e., empirically demonstrating why additive decomposition fails).
    Do NOT include D_residual in the main results table.

    Parameters
    ----------
    d_total:
        D_total = JSD(P_LLM_direct, P_native) in nats.
    d_trans:
        D_trans = JSD(P_LLM_direct, P_LLM_translate) in nats.
    d_prior:
        D_prior = |signed_proj| (nats-equivalent scalar projection magnitude).
    d_ambig:
        D_ambig (nats) from compute_ambiguity_A or compute_ambiguity_B (v1.4: JSD-based).

    Returns
    -------
    float  D_total - D_trans - D_prior - D_ambig  (will be non-zero by design;
           confirms non-additivity).
    """
    import warnings
    warnings.warn(
        "compute_residual() is DEPRECATED in protocol v1.4. "
        "D_residual is excluded from the main analysis. "
        "Use only for supplementary non-additivity demonstration.",
        DeprecationWarning,
        stacklevel=2,
    )
    return float(d_total - d_trans - d_prior - d_ambig)
