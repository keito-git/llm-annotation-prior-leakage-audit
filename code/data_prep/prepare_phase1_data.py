"""
Phase 1 data preparation (CPU-only, run locally before GPU server inference).

Extends prepare_pilot_data.py to all 23 target languages.

Steps
-----
1. For each language: sample 200 inference texts (dev-first, then test if needed).
2. Compute P_native per language from ALL available texts (train+dev+test).
3. Reuse P_EN_ref from GoEmotions (already computed in pilot; recomputed here if absent).
4. Save to data/processed/phase1/ for rsync to GPU server.

Output
------
  data/processed/phase1/phase1_texts.json     — list of TextRecord dicts
  data/processed/phase1/p_native.json         — P_native per language (all 23)
  data/processed/phase1/p_en_ref.json         — P_EN_ref (6D, same as pilot)
  data/processed/phase1/lang_meta.json        — text counts and sample provenance

Parse-failure bias check inputs are embedded in lang_meta.json.

GPU: NOT required. CPU-only.
Date: 2026-07-03 (Phase 1, protocol v1.4)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    from python.paper_b.reference_distribution import (
        load_and_build_reference_distribution,
    )
from python.paper_b.decomposition import EMOTIONS, N_EMOTIONS

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__import__("os").environ.get("PROJECT_ROOT", "."))
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed" / "phase1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BRIGHTER_DIR = RAW_DIR / "BRIGHTER" / "emotion_categories"
GO_EMOTIONS_RAW = RAW_DIR / "GoEmotions" / "raw_train.parquet"

# ─────────────────────────────────────────────────────────────────────────────
# Language configuration
# ─────────────────────────────────────────────────────────────────────────────

# Ordered by resource tier (high → mid → low), then alphabetical within tier.
# Execution order on server: eng/hin/hau (sanity), then others in this order.
ALL_LANGS: list[str] = [
    # high-resource (7)
    "eng", "deu", "esp", "chn", "rus", "swe", "ptbr",
    # medium-resource (6)
    "hin", "mar", "ind", "afr", "ron", "ukr",
    # low-resource (10)
    "hau", "yor", "ibo", "kin", "swa", "xho", "zul", "jav", "sun", "tat",
]
assert len(ALL_LANGS) == 23

# NLLB-200 language codes for Cond-translate (NLLB tokenizer forced_bos_token_id)
LANG_TO_FLORES: dict[str, str] = {
    "eng": "eng_Latn",   # identity — no translation needed
    "deu": "deu_Latn",
    "esp": "spa_Latn",
    "chn": "zho_Hans",
    "rus": "rus_Cyrl",
    "swe": "swe_Latn",
    "ptbr": "por_Latn",
    "hin": "hin_Deva",
    "mar": "mar_Deva",
    "ind": "ind_Latn",
    "afr": "afr_Latn",
    "ron": "ron_Latn",
    "ukr": "ukr_Cyrl",
    "hau": "hau_Latn",
    "yor": "yor_Latn",
    "ibo": "ibo_Latn",
    "kin": "kin_Latn",
    "swa": "swh_Latn",
    "xho": "xho_Latn",
    "zul": "zul_Latn",
    "jav": "jav_Latn",
    "sun": "sun_Latn",
    "tat": "tat_Cyrl",
}

INFERENCE_SAMPLE_SIZE: int = 200  # texts per language for LLM inference
SAMPLE_SEED: int = 42


# ─────────────────────────────────────────────────────────────────────────────
# Core utilities
# ─────────────────────────────────────────────────────────────────────────────

def load_splits(lang: str) -> dict[str, pd.DataFrame]:
    """Load available dev/test/train parquet files for a language."""
    splits: dict[str, pd.DataFrame] = {}
    for split in ["dev", "test", "train"]:
        fp = BRIGHTER_DIR / f"{lang}_{split}.parquet"
        if fp.exists():
            splits[split] = pd.read_parquet(fp)
    return splits


def compute_p_native(frames: list[pd.DataFrame]) -> dict[str, float]:
    """Compute corpus-level emotion distribution from BRIGHTER binary labels.

    P_native(e) = count(text labeled e) / sum(count(all emotions))
    NaN labels (e.g., disgust for 'eng') are treated as 0.

    Returns L1-normalized dict {emotion: probability}.
    """
    combined = pd.concat(frames, ignore_index=True)
    counts: dict[str, float] = {}
    for e in EMOTIONS:
        if e in combined.columns:
            vals = combined[e].fillna(0).astype(float)
            counts[e] = float(vals.sum())
        else:
            counts[e] = 0.0
    total = sum(counts.values())
    if total <= 0.0:
        raise ValueError("All emotion counts are zero.")
    return {e: counts[e] / total for e in EMOTIONS}


def sample_inference_texts(
    splits: dict[str, pd.DataFrame],
    lang: str,
    n: int = INFERENCE_SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
) -> tuple[pd.DataFrame, str]:
    """Sample n texts for LLM inference.

    Priority: dev → dev+test → dev+test+train.
    Returns (sampled_df, provenance_string).
    """
    rng = np.random.default_rng(seed)

    # Build ordered pool: dev first, then test, then train
    pool_parts: list[pd.DataFrame] = []
    provenance_parts: list[str] = []
    for split in ["dev", "test", "train"]:
        if split in splits:
            pool_parts.append(splits[split])
            provenance_parts.append(f"{split}({len(splits[split])})")
    if not pool_parts:
        raise ValueError(f"No BRIGHTER data found for language: {lang}")

    pool = pd.concat(pool_parts, ignore_index=True)
    actual_n = min(n, len(pool))
    idx = rng.choice(len(pool), size=actual_n, replace=False)
    idx.sort()
    sampled = pool.iloc[idx].reset_index(drop=True)
    provenance = "+".join(provenance_parts)
    if actual_n < n:
        provenance += f" (ALL {actual_n} texts — fewer than {n} available)"
    return sampled, provenance


def make_text_records(df: pd.DataFrame, lang: str) -> list[dict]:
    """Convert sampled DataFrame to list of TextRecord dicts."""
    flores_lang = LANG_TO_FLORES[lang]
    records: list[dict] = []
    for i, row in df.iterrows():
        labels: dict[str, int] = {}
        for e in EMOTIONS:
            val = row.get(e, 0)
            labels[e] = int(val) if not (isinstance(val, float) and np.isnan(val)) else 0
        records.append({
            "text_id": f"{lang}_{i:04d}",
            "language": lang,
            "flores_lang": flores_lang,
            "original_text": str(row["text"]),
            "native_labels": labels,
        })
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("Phase 1 data preparation — 23 languages")
    print("=" * 60)

    all_text_records: list[dict] = []
    p_native_all: dict[str, dict[str, float]] = {}
    lang_meta: dict[str, dict] = {}

    for lang in ALL_LANGS:
        print(f"\n[{lang}] Loading BRIGHTER...")
        splits = load_splits(lang)
        if not splits:
            print(f"  WARNING: No data found for {lang}. Skipping.")
            continue

        n_per_split = {s: len(df) for s, df in splits.items()}
        total_all = sum(n_per_split.values())

        # P_native from ALL splits
        p_nat = compute_p_native(list(splits.values()))
        p_native_all[lang] = p_nat

        # Sample inference texts
        sampled, provenance = sample_inference_texts(splits, lang)
        records = make_text_records(sampled, lang)
        all_text_records.extend(records)

        lang_meta[lang] = {
            "n_texts_per_split": n_per_split,
            "n_texts_total": total_all,
            "n_inference_texts": len(sampled),
            "inference_sample_provenance": provenance,
            "flores_lang": LANG_TO_FLORES[lang],
            "p_native": p_nat,
        }

        print(f"  splits: {n_per_split}  →  inference sample: {len(sampled)}")
        print(f"  provenance: {provenance}")
        dist_str = " ".join(f"{e[:3]}={v:.3f}" for e, v in p_nat.items())
        print(f"  P_native: {dist_str}")

    # P_EN_ref
    print(f"\n[P_EN_ref] Building from GoEmotions...")
    p_en_ref_arr = load_and_build_reference_distribution(str(GO_EMOTIONS_RAW))
    p_en_ref = {e: float(p_en_ref_arr[i]) for i, e in enumerate(EMOTIONS)}

    # ── Consistency checks ──
    assert len(all_text_records) >= 23 * 100, (
        f"Expected >= {23*100} texts; got {len(all_text_records)}"
    )
    for lang, pn in p_native_all.items():
        total = sum(pn.values())
        assert abs(total - 1.0) < 1e-5, f"P_native not normalized for {lang}: sum={total}"

    # ── Save outputs ──
    texts_path = OUT_DIR / "phase1_texts.json"
    pnat_path = OUT_DIR / "p_native.json"
    pref_path = OUT_DIR / "p_en_ref.json"
    meta_path = OUT_DIR / "lang_meta.json"

    texts_path.write_text(json.dumps(all_text_records, ensure_ascii=False, indent=2))
    pnat_path.write_text(json.dumps(p_native_all, ensure_ascii=False, indent=2))
    pref_path.write_text(json.dumps(p_en_ref, ensure_ascii=False, indent=2))
    meta_path.write_text(json.dumps(lang_meta, ensure_ascii=False, indent=2))

    print("\n" + "=" * 60)
    print("Phase 1 data preparation DONE")
    print(f"  Total inference texts: {len(all_text_records)}")
    print(f"  Languages: {len(p_native_all)}")
    print(f"  P_EN_ref: {p_en_ref}")
    print(f"\nOutputs:")
    print(f"  {texts_path}")
    print(f"  {pnat_path}")
    print(f"  {pref_path}")
    print(f"  {meta_path}")


if __name__ == "__main__":
    main()
