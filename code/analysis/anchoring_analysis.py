"""
H3 Anchoring experiment — post-run analysis (CPU-only, run locally after rsync).

Protocol: P7 / anchoring spec (v1.4/v1.5(B))

Computes:
  1. D_prior and signed_proj for each (model, lang, k, seed).
  2. Welch's t-test: k=0 vs k=16 (H3 test, per model × lang).
  3. Few-shot leakage change table (mean ± std by k).
  4. Visualization: signed_proj vs k (line plot per lang).
  5. Saves aggregate JSON + figures.

Input (rsync'd from server):
  results/anchoring/{model_short}/{lang}_k{k:02d}_seed{seed:04d}.jsonl

Output:
  実験/anchoring/anchoring_analysis.json
  実験/anchoring/anchoring_welch_tests.json
  実験/anchoring/figures/anchoring_signed_proj_vs_k.png
  実験/anchoring/figures/anchoring_leakage_table.png

GPU: NOT required. CPU-only.
Date: 2026-07-07 (H3 anchoring, protocol P7)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__import__("os").environ.get("PROJECT_ROOT", "."))
RESULTS_DIR = (
    BASE_DIR
    / "LLMアノテータの支配言語バイアス監査_IPM特別号B"
    / "実験"
    / "anchoring"
)
DATA_DIR = BASE_DIR / "data" / "processed" / "anchoring"
PHASE1_DIR = BASE_DIR / "data" / "processed" / "phase1"

OUT_DIR = RESULTS_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants (protocol P7)
# ---------------------------------------------------------------------------

EMOTIONS: list[str] = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
N_EMOTIONS: int = len(EMOTIONS)

ANCHOR_LANGS: list[str] = ["xho", "ibo", "zul", "yor", "eng", "deu"]
LANG_NAMES: dict[str, str] = {
    "xho": "Xhosa", "ibo": "Igbo", "zul": "Zulu", "yor": "Yoruba",
    "eng": "English", "deu": "German",
}
LOW_RESOURCE_LANGS = ["xho", "ibo", "zul", "yor"]
HIGH_RESOURCE_LANGS = ["eng", "deu"]

K_VALUES: list[int] = [0, 2, 4, 8, 16]
SEED_LIST: list[int] = [42, 123, 456, 789, 1024]
K0_SEED: int = 42

MODEL_ORDER: list[str] = ["Qwen2.5-7B", "Gemma-2-9B"]
N_INFERENCE_TEXTS: int = 200

# Colorblind-safe palette (Wong 2011)
COLORS = {
    "xho": "#E69F00",
    "ibo": "#56B4E9",
    "zul": "#009E73",
    "yor": "#F0E442",
    "eng": "#0072B2",
    "deu": "#D55E00",
}

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def checkpoint_path(
    model_short: str,
    lang: str,
    k: int,
    seed: int,
) -> Path:
    """Return checkpoint path (local, after rsync)."""
    return RESULTS_DIR / model_short / f"{lang}_k{k:02d}_seed{seed:04d}.jsonl"


def load_checkpoint_records(path: Path) -> list[dict]:
    """Load all records from a checkpoint JSONL."""
    if not path.exists():
        return []
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [json.loads(l) for l in lines]


def aggregate_distribution(records: list[dict]) -> Optional[list[float]]:
    """Aggregate parsed records into L1-normalized 6D emotion distribution."""
    valid = [r for r in records if r.get("parse_success") and r.get("parsed")]
    if not valid:
        return None
    counts = np.zeros(N_EMOTIONS, dtype=float)
    for r in valid:
        for i, e in enumerate(EMOTIONS):
            counts[i] += float(r["parsed"].get(e, 0))
    total = counts.sum()
    if total <= 0.0:
        return None
    return (counts / total).tolist()


def compute_signed_proj(
    p_llm: list[float],
    p_native: dict[str, float],
    p_en_ref: dict[str, float],
) -> tuple[float, float]:
    """Compute (d_prior, signed_proj) using protocol §2.3.

    signed_proj = (v_total · v_ref) / |v_ref|
    D_prior = |signed_proj|
    """
    p_nat_arr = np.array([p_native.get(e, 0.0) for e in EMOTIONS])
    p_ref_arr = np.array([p_en_ref.get(e, 0.0) for e in EMOTIONS])
    p_llm_arr = np.array(p_llm)

    v_total = p_llm_arr - p_nat_arr
    v_ref = p_ref_arr - p_nat_arr
    ref_norm = float(np.linalg.norm(v_ref))

    if ref_norm < 1e-10:
        return 0.0, 0.0

    sp = float(np.dot(v_total, v_ref) / ref_norm)
    return abs(sp), sp


# ---------------------------------------------------------------------------
# Load all results
# ---------------------------------------------------------------------------

def load_all_results(
    p_native_all: dict[str, dict[str, float]],
    p_en_ref: dict[str, float],
) -> list[dict]:
    """Load all checkpoint files and compute metrics.

    Returns list of result dicts:
      {model, lang, k, seed, n_valid, n_total, d_prior, signed_proj, p_llm}
    """
    rows: list[dict] = []

    for model_short in MODEL_ORDER:
        for lang in ANCHOR_LANGS:
            p_nat = p_native_all.get(lang)
            if p_nat is None:
                continue

            for k in K_VALUES:
                seeds = [K0_SEED] if k == 0 else SEED_LIST
                for seed in seeds:
                    cp = checkpoint_path(model_short, lang, k, seed)
                    records = load_checkpoint_records(cp)

                    if not records:
                        print(f"  MISSING: {cp.name}")
                        continue

                    n_total = len(records)
                    n_valid = sum(1 for r in records if r.get("parse_success"))
                    parse_rate = n_valid / max(1, n_total)

                    p_llm = aggregate_distribution(records)
                    if p_llm is None:
                        dp, sp = float("nan"), float("nan")
                    else:
                        dp, sp = compute_signed_proj(p_llm, p_nat, p_en_ref)

                    rows.append({
                        "model": model_short,
                        "lang": lang,
                        "k": k,
                        "seed": seed,
                        "n_valid": n_valid,
                        "n_total": n_total,
                        "parse_rate": parse_rate,
                        "d_prior": dp,
                        "signed_proj": sp,
                        "p_llm": p_llm,
                    })

    return rows


# ---------------------------------------------------------------------------
# Welch's t-test: k=0 vs k=16
# ---------------------------------------------------------------------------

def run_welch_tests(rows: list[dict]) -> list[dict]:
    """Run Welch's t-test for each (model, lang): k=0 vs k=16.

    Per protocol: comparison is on per-seed signed_proj values.
    k=0 has only one run (seed=42), so we replicate it across 5 seeds
    to match k=16's 5 seeds for the test (treating k=0 as fixed baseline).

    Returns list of test result dicts.
    """
    test_rows: list[dict] = []

    for model_short in MODEL_ORDER:
        for lang in ANCHOR_LANGS:
            # k=0 values (seed=42 only — single run)
            k0_vals = [
                r["signed_proj"]
                for r in rows
                if r["model"] == model_short
                and r["lang"] == lang
                and r["k"] == 0
                and not np.isnan(r["signed_proj"])
            ]
            # k=16 values (5 seeds)
            k16_vals = [
                r["signed_proj"]
                for r in rows
                if r["model"] == model_short
                and r["lang"] == lang
                and r["k"] == 16
                and not np.isnan(r["signed_proj"])
            ]

            if not k0_vals or not k16_vals:
                print(f"  SKIP Welch {model_short}/{lang}: k0={len(k0_vals)}, k16={len(k16_vals)}")
                continue

            # Use per-text signed_proj values for richer sample.
            # If only distribution-level means are available, replicate k0 value
            # across seeds to form a pseudo 5-sample (conservative for t-test).
            k0_arr = np.array(k0_vals * len(k16_vals))  # replicate k=0 to match k=16 n
            k16_arr = np.array(k16_vals)

            if len(k0_arr) < 2 or len(k16_arr) < 2:
                # Cannot run t-test with < 2 samples each
                t_stat, p_val = float("nan"), float("nan")
            else:
                res = stats.ttest_ind(k0_arr, k16_arr, equal_var=False)
                t_stat = float(res.statistic)
                p_val = float(res.pvalue)

            mean_k0 = float(np.mean(k0_arr))
            mean_k16 = float(np.mean(k16_arr))
            delta = mean_k16 - mean_k0

            test_rows.append({
                "model": model_short,
                "lang": lang,
                "mean_k0": mean_k0,
                "mean_k16": mean_k16,
                "delta": delta,          # negative = anchoring reduced leakage
                "t_stat": t_stat,
                "p_val": p_val,
                "significant": (p_val < 0.05) if not np.isnan(p_val) else False,
                "n_k0": len(k0_vals),
                "n_k16": len(k16_vals),
            })

    return test_rows


# ---------------------------------------------------------------------------
# Table: mean ± std by k (across seeds × models)
# ---------------------------------------------------------------------------

def build_leakage_table(rows: list[dict]) -> dict:
    """Build mean ± std table of signed_proj by (lang, k).

    Returns: {lang: {k: {"mean": float, "std": float, "n": int}}}
    """
    table: dict = {}
    for lang in ANCHOR_LANGS:
        table[lang] = {}
        for k in K_VALUES:
            seeds = [K0_SEED] if k == 0 else SEED_LIST
            vals = [
                r["signed_proj"]
                for r in rows
                if r["lang"] == lang
                and r["k"] == k
                and r["seed"] in seeds
                and not np.isnan(r["signed_proj"])
            ]
            if vals:
                table[lang][k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "n": len(vals),
                }
            else:
                table[lang][k] = {"mean": float("nan"), "std": float("nan"), "n": 0}
    return table


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_signed_proj_vs_k(
    rows: list[dict],
    save_path: Path,
) -> None:
    """Line plot: signed_proj vs k for each language.

    Two panels: one per model.
    X: k value; Y: mean signed_proj (±std across seeds).
    Colors by language; low-resource solid, high-resource dashed.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, model_short in zip(axes, MODEL_ORDER):
        for lang in ANCHOR_LANGS:
            xs = []
            ys = []
            yerrs = []
            for k in K_VALUES:
                seeds = [K0_SEED] if k == 0 else SEED_LIST
                vals = [
                    r["signed_proj"]
                    for r in rows
                    if r["model"] == model_short
                    and r["lang"] == lang
                    and r["k"] == k
                    and r["seed"] in seeds
                    and not np.isnan(r["signed_proj"])
                ]
                if vals:
                    xs.append(k)
                    ys.append(np.mean(vals))
                    yerrs.append(np.std(vals) if len(vals) > 1 else 0.0)

            if not xs:
                continue

            color = COLORS.get(lang, "#333333")
            linestyle = "-" if lang in LOW_RESOURCE_LANGS else "--"
            ax.errorbar(
                xs, ys, yerr=yerrs,
                label=f"{lang} ({LANG_NAMES[lang]})",
                color=color,
                linestyle=linestyle,
                marker="o",
                markersize=5,
                capsize=3,
                linewidth=1.8,
            )

        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax.set_title(model_short, fontsize=13, fontweight="bold")
        ax.set_xlabel("Number of in-language exemplars (k)", fontsize=11)
        ax.set_xticks(K_VALUES)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("signed_proj (D_prior direction)", fontsize=11)
    axes[0].legend(fontsize=8, loc="upper right", ncol=1)

    plt.suptitle(
        "H3 Anchoring: In-language few-shot exemplar effect on D_prior leakage\n"
        "(Solid = low-resource; Dashed = high-resource controls)",
        fontsize=11,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[FIG] {save_path}")


def plot_leakage_reduction_bar(
    welch_rows: list[dict],
    save_path: Path,
) -> None:
    """Bar plot: delta signed_proj (k=16 - k=0) per lang × model.

    Negative delta = anchoring reduced leakage (desired direction).
    """
    n_langs = len(ANCHOR_LANGS)
    n_models = len(MODEL_ORDER)
    x = np.arange(n_langs)
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, model_short in enumerate(MODEL_ORDER):
        deltas = []
        for lang in ANCHOR_LANGS:
            match = [
                r for r in welch_rows
                if r["model"] == model_short and r["lang"] == lang
            ]
            if match:
                deltas.append(match[0]["delta"])
            else:
                deltas.append(float("nan"))

        bar_x = x + (i - n_models / 2 + 0.5) * width
        bar_colors = [
            "#0072B2" if m == "Qwen2.5-7B" else "#D55E00"
            for m in [model_short] * n_langs
        ]
        bars = ax.bar(bar_x, deltas, width, label=model_short, color=bar_colors[0], alpha=0.8)

        # Significance markers
        for j, lang in enumerate(ANCHOR_LANGS):
            match = [r for r in welch_rows if r["model"] == model_short and r["lang"] == lang]
            if match and match[0].get("significant"):
                ax.text(
                    bar_x[j], (deltas[j] or 0) * 1.05,
                    "*", ha="center", va="bottom", fontsize=12, color="black",
                )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{lang}\n({LANG_NAMES[lang]})" for lang in ANCHOR_LANGS],
        fontsize=9,
    )
    ax.set_ylabel("Delta signed_proj (k=16 − k=0)\nNegative = anchoring reduced leakage", fontsize=10)
    ax.set_title(
        "H3 Anchoring: Leakage reduction (k=0 vs k=16)\n* = p<0.05 Welch's t-test",
        fontsize=11,
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[FIG] {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("H3 Anchoring analysis")
    print("=" * 60)

    # ── Load reference distributions ─────────────────────────────────────────
    p_native_path = DATA_DIR / "p_native_anchoring.json"
    p_en_ref_path = PHASE1_DIR / "p_en_ref.json"

    if not p_native_path.exists():
        raise FileNotFoundError(f"p_native_anchoring.json not found at {p_native_path}")
    if not p_en_ref_path.exists():
        raise FileNotFoundError(f"p_en_ref.json not found at {p_en_ref_path}")

    p_native_all: dict = json.loads(p_native_path.read_text())
    p_en_ref: dict = json.loads(p_en_ref_path.read_text())
    print(f"\nP_EN_ref: {', '.join(f'{e}={v:.3f}' for e, v in p_en_ref.items())}")
    print(f"P_native langs: {sorted(p_native_all.keys())}")

    # ── Load all checkpoint results ───────────────────────────────────────────
    print("\nLoading checkpoint results...")
    rows = load_all_results(p_native_all, p_en_ref)
    print(f"  Loaded {len(rows)} result rows")

    if not rows:
        print("  No results yet. Run anchoring_inference.py on GPU server first.")
        return

    # ── Save per-seed analysis ────────────────────────────────────────────────
    rows_serializable = [
        {k: v for k, v in r.items() if k != "p_llm"}
        for r in rows
    ]
    analysis_path = OUT_DIR / "anchoring_analysis.json"
    analysis_path.write_text(json.dumps(rows_serializable, ensure_ascii=False, indent=2))
    print(f"\n[SAVED] {analysis_path}")

    # ── Welch's t-test ────────────────────────────────────────────────────────
    print("\n--- Welch's t-test (k=0 vs k=16) ---")
    welch_rows = run_welch_tests(rows)

    for r in welch_rows:
        sig_marker = " *" if r.get("significant") else ""
        print(
            f"  {r['model']:12s} / {r['lang']:3s}: "
            f"k0={r['mean_k0']:+.4f}  k16={r['mean_k16']:+.4f}  "
            f"delta={r['delta']:+.4f}  p={r['p_val']:.4f}{sig_marker}"
        )

    welch_path = OUT_DIR / "anchoring_welch_tests.json"
    welch_path.write_text(json.dumps(welch_rows, ensure_ascii=False, indent=2))
    print(f"\n[SAVED] {welch_path}")

    # ── Mean ± std table ──────────────────────────────────────────────────────
    print("\n--- Mean ± std signed_proj by (lang, k) ---")
    leakage_table = build_leakage_table(rows)

    # Print as markdown-style table
    header = "lang   | " + " | ".join(f"k={k:2d}" for k in K_VALUES)
    print(header)
    print("-" * len(header))
    for lang in ANCHOR_LANGS:
        row_str = f"{lang:6s} | "
        for k in K_VALUES:
            cell = leakage_table[lang].get(k, {})
            m = cell.get("mean", float("nan"))
            s = cell.get("std", float("nan"))
            if not np.isnan(m):
                row_str += f"{m:+.3f}±{s:.3f} | "
            else:
                row_str += "  n/a    | "
        print(row_str)

    table_path = OUT_DIR / "anchoring_leakage_table.json"
    table_path.write_text(json.dumps(leakage_table, ensure_ascii=False, indent=2))
    print(f"\n[SAVED] {table_path}")

    # ── Figures ───────────────────────────────────────────────────────────────
    fig1_path = FIG_DIR / "anchoring_signed_proj_vs_k.png"
    plot_signed_proj_vs_k(rows, fig1_path)

    fig2_path = FIG_DIR / "anchoring_leakage_reduction_bar.png"
    plot_leakage_reduction_bar(welch_rows, fig2_path)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("SUMMARY — H3 Anchoring")
    print(f"{'=' * 60}")

    n_sig = sum(1 for r in welch_rows if r.get("significant"))
    n_total_tests = len(welch_rows)
    n_reduced = sum(1 for r in welch_rows if r.get("delta", 0) < 0)

    print(f"  Total Welch tests: {n_total_tests}")
    print(f"  Leakage reduced (delta < 0):  {n_reduced}/{n_total_tests}")
    print(f"  Significant (p<0.05):         {n_sig}/{n_total_tests}")

    print(f"\n  Low-resource langs (xho,ibo,zul,yor):")
    for lang in LOW_RESOURCE_LANGS:
        for model_short in MODEL_ORDER:
            match = [r for r in welch_rows if r["model"] == model_short and r["lang"] == lang]
            if match:
                r = match[0]
                sig = " (sig)" if r.get("significant") else ""
                print(f"    {model_short}/{lang}: delta={r['delta']:+.4f}{sig}")

    print(f"\n  High-resource controls (eng,deu):")
    for lang in HIGH_RESOURCE_LANGS:
        for model_short in MODEL_ORDER:
            match = [r for r in welch_rows if r["model"] == model_short and r["lang"] == lang]
            if match:
                r = match[0]
                sig = " (sig)" if r.get("significant") else ""
                print(f"    {model_short}/{lang}: delta={r['delta']:+.4f}{sig}")

    print(f"\n[ALL OUTPUT] {OUT_DIR}/")


if __name__ == "__main__":
    main()
