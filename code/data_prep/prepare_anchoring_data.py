"""
H3 Anchoring experiment — data preparation (CPU-only, run locally).

Protocol: P7 / anchoring spec (v1.4/v1.5(B))

Prepares:
  1. Inference texts (200 per lang) sampled from BRIGHTER **test** split
     — entirely separate from phase1_texts.json (which used dev-first).
  2. Exemplar sets for each (lang, k, seed):
     - k = {0, 2, 4, 8, 16}
     - seeds = {42, 123, 456, 789, 1024}
     - Exemplar pool: train split (if available) or dev split (xho, zul).
     - Stratified by dominant emotion (argmax of binary labels).
  3. Per-language P_native from ALL splits (same as phase1).
  4. Overlap verification: no exemplar appears in inference set.

Output (local):
  data/processed/anchoring/anchoring_data.json  — full data for server

Rsync command printed at end.

GPU: NOT required. CPU-only.
Date: 2026-07-07 (H3 anchoring, protocol P7)
"""

from __future__ import annotations

import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__import__("os").environ.get("PROJECT_ROOT", "."))
BRIGHTER_DIR = BASE_DIR / "data" / "raw" / "BRIGHTER" / "emotion_categories"
OUT_DIR = BASE_DIR / "data" / "processed" / "anchoring"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants (protocol P7)
# ---------------------------------------------------------------------------

EMOTIONS: list[str] = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

# Languages: 4 highest-leakage low-resource + 2 high-resource controls
# Ranked by mean signed_proj across 7 models (from integrated analysis):
#   xho=0.351, ibo=0.316, zul=0.305, yor=0.290 (low-tier)
#   eng=0.185, deu=0.088 (high-tier controls)
ANCHOR_LANGS: list[str] = ["xho", "ibo", "zul", "yor", "eng", "deu"]

# For languages without a train split, use dev as the exemplar pool.
# Inference always comes from the test split (leak-free).
EXEMPLAR_POOL_SPLIT: dict[str, str] = {
    "xho": "dev",   # xho has no train split
    "ibo": "train",
    "zul": "dev",   # zul has no train split
    "yor": "train",
    "eng": "train",
    "deu": "train",
}

K_VALUES: list[int] = [0, 2, 4, 8, 16]
SEED_LIST: list[int] = [42, 123, 456, 789, 1024]
INFERENCE_N: int = 200
INFERENCE_SPLIT: str = "test"
INFERENCE_SAMPLE_SEED: int = 42  # fixed seed for sampling inference texts

LANG_NAMES: dict[str, str] = {
    "xho": "Xhosa", "ibo": "Igbo", "zul": "Zulu", "yor": "Yoruba",
    "eng": "English", "deu": "German",
}

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def load_split(lang: str, split: str) -> pd.DataFrame | None:
    """Load a BRIGHTER parquet split; return None if not found."""
    fp = BRIGHTER_DIR / f"{lang}_{split}.parquet"
    if not fp.exists():
        return None
    return pd.read_parquet(fp)


def _safe_float(val: object) -> float:
    """Convert a (possibly NaN) value to float, treating NaN as 0.0."""
    if isinstance(val, float) and np.isnan(val):
        return 0.0
    if val is None:
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def dominant_emotion(row: pd.Series) -> str:
    """Return dominant emotion label for a text row.

    Uses argmax of the 6 binary emotion columns.
    Ties broken by EMOTIONS order (alphabetical within ties).
    If all zero, defaults to 'joy' (rarest case — avoids empty class).
    """
    scores = {e: _safe_float(row.get(e, 0)) for e in EMOTIONS}
    max_val = max(scores.values())
    if max_val <= 0:
        return "joy"
    for e in EMOTIONS:
        if scores[e] == max_val:
            return e
    return "joy"


def compute_p_native(frames: list[pd.DataFrame]) -> dict[str, float]:
    """Corpus-level emotion distribution from ALL available BRIGHTER splits.

    P_native(e) = count(texts labeled e) / sum(all emotion counts)
    NaN → 0. Returns L1-normalized dict.
    """
    combined = pd.concat(frames, ignore_index=True)
    counts: dict[str, float] = {}
    for e in EMOTIONS:
        if e in combined.columns:
            counts[e] = float(combined[e].fillna(0).astype(float).sum())
        else:
            counts[e] = 0.0
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("All emotion counts are zero.")
    return {e: counts[e] / total for e in EMOTIONS}


def stratified_sample(
    pool_df: pd.DataFrame,
    k: int,
    seed: int,
) -> list[dict]:
    """Stratified sample of k exemplars from pool_df.

    Assigns each text a dominant_emotion, then samples proportionally across
    the 6 emotion classes.  If a class has fewer texts than required, we take
    all available and fill remaining slots round-robin from the largest class.

    Returns list of exemplar dicts:
      {text, dominant_emotion, labels: {e: 0/1, ...}}
    """
    if k == 0:
        return []

    rng = np.random.default_rng(seed)

    # Assign dominant emotion to each row
    pool = pool_df.copy()
    pool["_dominant"] = pool.apply(dominant_emotion, axis=1)

    # Ideal count per class
    n_classes = len(EMOTIONS)
    base_count = k // n_classes          # floor
    remainder = k % n_classes            # how many classes get +1

    # Sort emotions by class size (descending) so larger classes absorb extras
    class_sizes = {e: int((pool["_dominant"] == e).sum()) for e in EMOTIONS}
    sorted_emotions = sorted(EMOTIONS, key=lambda e: -class_sizes[e])

    # Assign per-emotion target counts
    targets: dict[str, int] = {}
    for i, e in enumerate(sorted_emotions):
        targets[e] = base_count + (1 if i < remainder else 0)

    # Sample from each emotion class
    selected_rows: list[pd.Series] = []
    shortfall = 0

    for e in sorted_emotions:
        class_df = pool[pool["_dominant"] == e]
        n_avail = len(class_df)
        n_want = targets[e]
        if n_avail >= n_want:
            chosen_idx = rng.choice(n_avail, size=n_want, replace=False)
            selected_rows.extend(class_df.iloc[chosen_idx].to_dict("records"))
        else:
            # Take all available; track shortfall
            selected_rows.extend(class_df.to_dict("records"))
            shortfall += n_want - n_avail

    # Fill shortfall from the largest class (anger, disgust, fear, joy, sadness, surprise)
    if shortfall > 0:
        largest_e = sorted_emotions[0]
        class_df = pool[pool["_dominant"] == largest_e]
        already_selected_ids = {r.get("id", "") for r in selected_rows}
        remaining = class_df[~class_df["id"].isin(already_selected_ids)]
        n_fill = min(shortfall, len(remaining))
        if n_fill > 0:
            fill_idx = rng.choice(len(remaining), size=n_fill, replace=False)
            selected_rows.extend(remaining.iloc[fill_idx].to_dict("records"))

    # Shuffle order
    rng.shuffle(selected_rows)

    # Convert to final dict format
    exemplars: list[dict] = []
    for row in selected_rows:
        labels = {e: int(_safe_float(row.get(e, 0))) for e in EMOTIONS}
        exemplars.append({
            "text": str(row["text"]),
            "dominant_emotion": str(row.get("_dominant", "joy")),
            "labels": labels,
        })

    return exemplars


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("H3 Anchoring data preparation — 6 languages")
    print(f"  ANCHOR_LANGS: {ANCHOR_LANGS}")
    print(f"  K_VALUES:     {K_VALUES}")
    print(f"  SEED_LIST:    {SEED_LIST}")
    print("=" * 60)

    anchoring_data: dict[str, dict] = {}
    p_native_all: dict[str, dict[str, float]] = {}

    for lang in ANCHOR_LANGS:
        lang_name = LANG_NAMES[lang]
        print(f"\n[{lang} / {lang_name}]")

        # ── Load all available splits ──────────────────────────────────────
        all_frames: list[pd.DataFrame] = []
        split_info: dict[str, int] = {}
        for split in ["train", "dev", "test"]:
            df = load_split(lang, split)
            if df is not None:
                all_frames.append(df)
                split_info[split] = len(df)
                print(f"  {split}: {len(df)} rows")
            else:
                split_info[split] = 0
                print(f"  {split}: NOT FOUND")

        if not all_frames:
            raise RuntimeError(f"No BRIGHTER data found for {lang}!")

        # ── P_native from ALL splits ───────────────────────────────────────
        p_nat = compute_p_native(all_frames)
        p_native_all[lang] = p_nat
        print(f"  P_native: {', '.join(f'{e}={v:.3f}' for e, v in p_nat.items())}")

        # ── Inference texts from TEST split ───────────────────────────────
        test_df = load_split(lang, INFERENCE_SPLIT)
        if test_df is None:
            raise RuntimeError(f"No test split for {lang}!")
        if len(test_df) < INFERENCE_N:
            raise RuntimeError(
                f"{lang} test split only has {len(test_df)} rows (need {INFERENCE_N})!"
            )

        rng_inf = np.random.default_rng(INFERENCE_SAMPLE_SEED)
        inf_idx = rng_inf.choice(len(test_df), size=INFERENCE_N, replace=False)
        inf_idx.sort()
        inf_df = test_df.iloc[inf_idx].reset_index(drop=True)

        inference_texts: list[dict] = []
        for i, row in inf_df.iterrows():
            labels = {
                e: (int(row[e]) if e in row and not (isinstance(row[e], float) and np.isnan(row[e])) else 0)
                for e in EMOTIONS
            }
            inference_texts.append({
                "text_id": f"anch_{lang}_{i:04d}",
                "language": lang,
                "text": str(row["text"]),
                "native_labels": labels,
            })
        print(f"  Inference texts (from test): {len(inference_texts)}")

        # ── Exemplar pool ──────────────────────────────────────────────────
        exemplar_split = EXEMPLAR_POOL_SPLIT[lang]
        pool_df = load_split(lang, exemplar_split)
        if pool_df is None:
            raise RuntimeError(f"No {exemplar_split} split for {lang} (needed for exemplar pool)!")
        print(f"  Exemplar pool ({exemplar_split}): {len(pool_df)} rows")

        # ── Verify NO overlap between exemplar pool and inference texts ────
        # BRIGHTER 'id' column is the primary key
        inf_ids: set[str] = set(inf_df["id"].astype(str)) if "id" in inf_df.columns else set()
        pool_ids: set[str] = set(pool_df["id"].astype(str)) if "id" in pool_df.columns else set()
        overlap = inf_ids & pool_ids
        if overlap:
            raise RuntimeError(
                f"LEAKAGE DETECTED: {len(overlap)} overlapping IDs between "
                f"inference ({INFERENCE_SPLIT}) and exemplar pool ({exemplar_split}) for {lang}!"
            )
        print(f"  Overlap check: PASS (inference={len(inf_ids)} ids, pool={len(pool_ids)} ids, overlap=0)")

        # ── Pre-compute exemplar sets for each (k, seed) ──────────────────
        exemplar_sets: dict[str, dict[str, list[dict]]] = {}
        for k in K_VALUES:
            k_key = f"k{k:02d}"
            exemplar_sets[k_key] = {}
            for seed in SEED_LIST:
                seed_key = f"seed{seed}"
                if k == 0:
                    exemplar_sets[k_key][seed_key] = []
                else:
                    exs = stratified_sample(pool_df, k, seed)
                    assert len(exs) <= k, \
                        f"Too many exemplars: got {len(exs)}, expected <= {k}"
                    exemplar_sets[k_key][seed_key] = exs

                if k > 0:
                    # Show emotion breakdown for k=16, seed=42 as sanity check
                    if k == 16 and seed == 42:
                        from collections import Counter
                        ctr = Counter(e["dominant_emotion"] for e in exemplar_sets[k_key][seed_key])
                        print(f"  k=16/seed=42 emotion dist: {dict(ctr)}")

        anchoring_data[lang] = {
            "lang": lang,
            "lang_name": lang_name,
            "exemplar_split": exemplar_split,
            "inference_split": INFERENCE_SPLIT,
            "split_info": split_info,
            "inference_texts": inference_texts,
            "exemplar_sets": exemplar_sets,
        }

    # ── Save anchoring_data.json ───────────────────────────────────────────
    out_path = OUT_DIR / "anchoring_data.json"
    out_path.write_text(json.dumps(anchoring_data, ensure_ascii=False, indent=2))
    print(f"\n[SAVED] anchoring_data.json → {out_path}")
    print(f"  Total languages: {len(anchoring_data)}")
    for lang, info in anchoring_data.items():
        print(f"  {lang}: {len(info['inference_texts'])} inference texts")

    # ── Save p_native_all.json ─────────────────────────────────────────────
    pnat_path = OUT_DIR / "p_native_anchoring.json"
    pnat_path.write_text(json.dumps(p_native_all, ensure_ascii=False, indent=2))
    print(f"[SAVED] p_native_anchoring.json → {pnat_path}")

    # ── Print rsync command ────────────────────────────────────────────────
    local_anchoring_dir = str(OUT_DIR)
    print("\n" + "=" * 60)
    print("Next step: rsync to server + run anchoring_inference.py")
    print("=" * 60)
    print(f"""
rsync commands:
  # (server sync command removed in the public copy)
    root@<SERVER>:/root/lowres_emotion/data/anchoring/

  # (server sync command removed in the public copy)
    root@<SERVER>:/root/lowres_emotion/scripts/

Server run:
  cd /root/lowres_emotion
  nohup python3 scripts/anchoring_inference.py \\
    --data_dir data/anchoring \\
    --results_dir results/anchoring \\
    > logs/anchoring_run.log 2>&1 &
""")


if __name__ == "__main__":
    main()
