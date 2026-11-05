"""
English reference distribution builder for Paper B.

Constructs P_EN_ref from GoEmotions raw annotations (with rater_id).

Protocol: 実験プロトコル_v1.md §1.2

Steps
-----
1. Load GoEmotions raw parquet (211k individual rater annotations).
2. Apply 27+1 → 6 emotion mapping (Ekman grouping, see GOEMOTIONS_TO_BRIGHTER).
3. For each (text, rater) row, compute a binary indicator for each BRIGHTER emotion:
       indicator_e = 1 if any GoEmotions label mapped to e was positive.
4. Group by text, compute per-text soft label:
       p_e(text) = fraction of raters with indicator_e = 1.
5. Average p_e(text) over all texts → corpus-level distribution.
6. L1-normalize → P_EN_ref  (shape (6,)).

Confirmed 2026-07-03: mapping uses Demszky et al. (2020) Ekman grouping.
No longer provisional.

Date: 2026-07-03
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from python.paper_b.decomposition import EMOTIONS, N_EMOTIONS

# [CONFIRMED 2026-07-03 by  (v1.2)]
# GoEmotions→BRIGHTER 6-emotion mapping uses Demszky et al. (2020) Ekman grouping.
# This matches Paper A's convention.  All provisional flags removed.
# 'desire' is excluded (None) — confirmed.
# P_EN_ref aggregation: Option A (text-level soft labels → corpus mean) — confirmed.

# ─────────────────────────────────────────────────────────────────────────────
# GoEmotions 27-emotion → BRIGHTER 6-emotion mapping
# ─────────────────────────────────────────────────────────────────────────────
# Source: Demszky et al. (2020) "GoEmotions: A Dataset of Fine-Grained Emotions"
#         Table 3 — Ekman 6 grouping.
#
# Value = BRIGHTER emotion name, or None = excluded (not mapped to any of the 6).
# 'neutral' is always excluded.
#
# CONFIRMED 2026-07-03 by  (v1.2): Ekman grouping, desire=excluded.
# ─────────────────────────────────────────────────────────────────────────────

GOEMOTIONS_TO_BRIGHTER: dict[str, str | None] = {
    # --- anger group ---
    "anger":        "anger",
    "annoyance":    "anger",
    "disapproval":  "anger",
    # --- disgust group ---
    "disgust":      "disgust",
    # --- fear group ---
    "fear":         "fear",
    "nervousness":  "fear",
    # --- joy group ---
    "admiration":   "joy",
    "amusement":    "joy",
    "approval":     "joy",
    "caring":       "joy",
    "excitement":   "joy",
    "gratitude":    "joy",
    "joy":          "joy",
    "love":         "joy",
    "optimism":     "joy",
    "pride":        "joy",
    "relief":       "joy",
    # --- sadness group ---
    "disappointment": "sadness",
    "embarrassment":  "sadness",
    "grief":          "sadness",
    "remorse":        "sadness",
    "sadness":        "sadness",
    # --- surprise group ---
    "confusion":    "surprise",
    "curiosity":    "surprise",
    "realization":  "surprise",
    "surprise":     "surprise",
    # --- excluded ---
    "neutral":      None,
}

# Sanity: all 28 GoEmotions labels (27 emotions + neutral) must be in the dict.
_EXPECTED_GO_LABELS: set[str] = {
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
}
# 'desire' is excluded: absent from Demszky et al. (2020) Table 3 Ekman grouping.
# [CONFIRMED 2026-07-03 by  (v1.2)] desire = None, matching Paper A convention.
GOEMOTIONS_TO_BRIGHTER["desire"] = None


# ─────────────────────────────────────────────────────────────────────────────
# Core builder
# ─────────────────────────────────────────────────────────────────────────────

def build_reference_distribution(
    raw_df: pd.DataFrame,
    emotion_mapping: dict[str, str | None] | None = None,
) -> np.ndarray:
    """Build P_EN_ref from GoEmotions raw annotation DataFrame.

    Parameters
    ----------
    raw_df:
        Raw GoEmotions DataFrame with one row per (text, rater) annotation.
        Expected columns: one binary (0/1) column per GoEmotions label
        (e.g. 'anger', 'joy', ...).
        The 'id' column is used as the text identifier (text grouping key).
        rater_id column is optional (each row is already one rater's annotation).
    emotion_mapping:
        Override the default GOEMOTIONS_TO_BRIGHTER mapping.  None = use default.
        Keys: GoEmotions label names.  Values: BRIGHTER emotion name, or None.

    Returns
    -------
    np.ndarray of shape (N_EMOTIONS,) — L1-normalized.
    Emotion order: EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"].

    Notes
    -----
    Aggregation procedure (Option A; confirmed 2026-07-03 by  v1.2):
      Step 1: For each (text, rater) row, compute binary indicator for each
              BRIGHTER emotion: 1 if any mapped GoEmotions label is 1.
      Step 2: Group by text; compute per-text soft label
              p_e(text) = mean of indicator_e across raters.
      Step 3: Corpus distribution = mean of p_e(text) across all texts.
      Step 4: L1-normalize.
    """
    if emotion_mapping is None:
        emotion_mapping = GOEMOTIONS_TO_BRIGHTER

    # Identify GoEmotions label columns present in raw_df.
    go_cols_in_df: list[str] = [
        col for col in emotion_mapping if col in raw_df.columns
    ]
    missing = set(emotion_mapping.keys()) - set(raw_df.columns)
    if missing:
        warnings.warn(
            f"The following GoEmotions labels are in the mapping but not in "
            f"raw_df.columns and will be skipped: {sorted(missing)}",
            UserWarning,
            stacklevel=2,
        )

    if not go_cols_in_df:
        raise ValueError(
            "No GoEmotions label columns found in raw_df.  "
            "Pass the raw GoEmotions DataFrame with binary emotion columns."
        )

    # Build per-row BRIGHTER indicators.
    # For each BRIGHTER emotion e, indicator_e = max over mapped GoEmotions labels.
    indicator_cols: dict[str, pd.Series] = {}
    for brighter_emo in EMOTIONS:
        go_sources = [
            col for col in go_cols_in_df
            if emotion_mapping.get(col) == brighter_emo
        ]
        if go_sources:
            # 1 if any mapped label is positive (binary OR).
            indicator_cols[brighter_emo] = (
                raw_df[go_sources].astype(float).max(axis=1)
            )
        else:
            warnings.warn(
                f"No GoEmotions labels map to BRIGHTER emotion '{brighter_emo}'; "
                f"this emotion will have P_EN_ref = 0 before normalization.",
                UserWarning,
                stacklevel=2,
            )
            indicator_cols[brighter_emo] = pd.Series(
                np.zeros(len(raw_df), dtype=float), index=raw_df.index
            )

    indicators_df = pd.DataFrame(indicator_cols, index=raw_df.index)

    # Group by text id → soft label per text = fraction of raters with indicator=1.
    if "id" not in raw_df.columns:
        warnings.warn(
            "'id' column not found in raw_df.  Treating each row as a separate text "
            "(no grouping by text). This gives rater-level averaging instead of "
            "text-level soft labels.",
            UserWarning,
            stacklevel=2,
        )
        per_text_soft = indicators_df
    else:
        text_ids = raw_df["id"].values
        indicators_df["_text_id"] = text_ids
        per_text_soft = indicators_df.groupby("_text_id")[EMOTIONS].mean()

    # Corpus-level distribution = mean over texts.
    corpus_dist = per_text_soft[EMOTIONS].mean().values.astype(float)

    # L1-normalize.
    total = corpus_dist.sum()
    if total <= 0.0:
        raise ValueError(
            "All BRIGHTER emotion indicators are zero in the raw data.  "
            "Check the emotion_mapping and raw_df columns."
        )
    p_en_ref = corpus_dist / total

    # Sanity check.
    assert p_en_ref.shape == (N_EMOTIONS,), f"Unexpected shape: {p_en_ref.shape}"
    assert abs(p_en_ref.sum() - 1.0) < 1e-6, f"Normalization error: sum={p_en_ref.sum()}"

    return p_en_ref


def load_and_build_reference_distribution(
    raw_parquet_path: str | Path,
    emotion_mapping: dict[str, str | None] | None = None,
) -> np.ndarray:
    """Load GoEmotions raw parquet and build P_EN_ref.

    Convenience wrapper around build_reference_distribution.

    Parameters
    ----------
    raw_parquet_path:
        Path to raw_train.parquet (GoEmotions raw config, 211k rows).
        Expected location: data/raw/GoEmotions/raw_train.parquet.
    emotion_mapping:
        Override the default GOEMOTIONS_TO_BRIGHTER mapping.

    Returns
    -------
    np.ndarray of shape (N_EMOTIONS,) — P_EN_ref, L1-normalized.
    """
    path = Path(raw_parquet_path)
    if not path.exists():
        raise FileNotFoundError(
            f"GoEmotions raw parquet not found: {path}\n"
            "Expected location: data/raw/GoEmotions/raw_train.parquet\n"
            "Run python/01_download_datasets.py to download datasets."
        )
    raw_df = pd.read_parquet(path)
    return build_reference_distribution(raw_df, emotion_mapping=emotion_mapping)
