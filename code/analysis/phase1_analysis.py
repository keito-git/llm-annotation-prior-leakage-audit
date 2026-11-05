"""
Phase 1 analysis — 23 languages × 3-4 models × 2 conditions.

Run locally after rsync-back from GPU server.

Protocol: v1.4  (2026-07-03)

4 Independent Diagnostic Measures
-----------------------------------
  D_total  = JSD(P_LLM_direct, P_native)               [0, ln(2)]
  D_trans  = JSD(P_LLM_direct, P_LLM_translate)        [0, ln(2)]
  D_prior  = |signed_proj| (scalar projection magnitude) [real≥0]
  D_ambig  = JSD(P_native, U)                           [0, ln(2)]  ← v1.4 JSD-based

Parse failure handling
----------------------
  - Records with parse_success=False are excluded from P_LLM estimation.
  - (lang, model, cond) pairs with valid_rate < 50% are flagged with '*'.
  - Parse failure bias check: JSD(P_native_failed, P_native_success).

Statistical requirements
------------------------
  - Permutation test: n=10,000  seed=42
  - Bootstrap: 5 seeds [42, 123, 456, 789, 1024]
  - Holm-Bonferroni across all (lang, model) tests

Input
-----
  results/phase1/inference/                     (JSONL from server)
  results/phase1/aggregate/phase1_distributions.json
  data/processed/phase1/p_native.json
  data/processed/phase1/p_en_ref.json

Output
------
  実験/phase1/
    decomposition_table.json
    permutation_results.json
    parse_failure_table.json
    figures/
      decomposition_heatmap_D_total.png
      signed_proj_heatmap.png
      d_ambig_vs_d_total.png

Date: 2026-07-03 (v1.4)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

from python.paper_b.decomposition import (
    EMOTIONS,
    N_EMOTIONS,
    compute_ambiguity_B,
    compute_prior_leakage_component,
    compute_translationese_component,
    jsd,
)
from python.paper_b.permutation_test import (
    permutation_test_directional,
    holm_bonferroni,
)

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__import__("os").environ.get("PROJECT_ROOT", "."))
B_PAPER_DIR = BASE_DIR / "LLMアノテータの支配言語バイアス監査_IPM特別号B"
PROCESSED_DIR = BASE_DIR / "data" / "processed" / "phase1"
SERVER_RESULTS_DIR = BASE_DIR / "results" / "phase1"
INFERENCE_DIR = SERVER_RESULTS_DIR / "inference"
AGGREGATE_FILE = SERVER_RESULTS_DIR / "aggregate" / "phase1_distributions.json"

OUT_DIR = B_PAPER_DIR / "実験" / "phase1"
FIGURES_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Permutation test config
N_PERM = 10_000
PERM_SEED = 42

# Language tier classification
LANG_TIERS: dict[str, str] = {
    "eng": "high", "deu": "high", "esp": "high", "chn": "high",
    "rus": "high", "swe": "high", "ptbr": "high",
    "hin": "mid", "mar": "mid", "ind": "mid", "afr": "mid",
    "ron": "mid", "ukr": "mid",
    "hau": "low", "yor": "low", "ibo": "low", "kin": "low",
    "swa": "low", "xho": "low", "zul": "low", "jav": "low",
    "sun": "low", "tat": "low",
}

# Color-blind friendly palette
CB_PALETTE = {
    "D_total":  "#E69F00",
    "D_trans":  "#56B4E9",
    "D_prior":  "#009E73",
    "D_ambig":  "#CC79A7",
}


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def _dist_to_arr(d: dict) -> np.ndarray:
    return np.array([float(d[e]) for e in EMOTIONS])


def load_phase1_distributions() -> dict:
    """Load P_LLM from phase1_distributions.json or compute from JSONL."""
    if AGGREGATE_FILE.exists():
        raw = json.loads(AGGREGATE_FILE.read_text())
        # Transform from {lang/model/cond: {...}} to nested dict
        result: dict = {}
        for key, val in raw.items():
            if val.get("distribution") is None:
                continue
            lang = val["lang"]
            model = val["model"]
            cond = val["condition"]
            if lang not in result:
                result[lang] = {}
            if model not in result[lang]:
                result[lang][model] = {}
            result[lang][model][cond] = {
                "distribution": {e: float(v) for e, v in zip(EMOTIONS, val["distribution"])},
                "n_valid": val.get("n_valid", 0),
                "n_total": val.get("n_total", 0),
            }
        return result
    raise FileNotFoundError(
        f"phase1_distributions.json not found at {AGGREGATE_FILE}. "
        "Run phase1_inference.py on server and rsync results."
    )


def load_p_native() -> dict[str, np.ndarray]:
    pnat_raw = json.loads((PROCESSED_DIR / "p_native.json").read_text())
    return {lang: _dist_to_arr(p) for lang, p in pnat_raw.items()}


def load_p_en_ref() -> np.ndarray:
    pref_raw = json.loads((PROCESSED_DIR / "p_en_ref.json").read_text())
    return _dist_to_arr(pref_raw)


def load_parse_failure_table() -> dict:
    pft_file = SERVER_RESULTS_DIR / "aggregate" / "parse_failure_table.json"
    if pft_file.exists():
        return json.loads(pft_file.read_text())
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Core analysis
# ─────────────────────────────────────────────────────────────────────────────

def compute_decomposition_table(
    phase1_dist: dict,
    p_native_all: dict[str, np.ndarray],
    p_en_ref: np.ndarray,
) -> list[dict]:
    """Compute 4 diagnostic measures per (lang, model)."""
    rows: list[dict] = []

    for lang, lang_data in phase1_dist.items():
        p_native = p_native_all.get(lang)
        if p_native is None:
            print(f"  WARNING: No P_native for {lang}. Skipping.")
            continue

        for model, model_data in lang_data.items():
            if "direct" not in model_data or "translate" not in model_data:
                print(f"  MISSING condition: {lang}/{model}")
                continue

            p_direct = _dist_to_arr(model_data["direct"]["distribution"])
            p_translate = _dist_to_arr(model_data["translate"]["distribution"])
            n_valid_direct = model_data["direct"].get("n_valid", 0)
            n_valid_translate = model_data["translate"].get("n_valid", 0)
            n_total_direct = model_data["direct"].get("n_total", 0)
            n_total_translate = model_data["translate"].get("n_total", 0)

            # Parse rate flag
            rate_direct = n_valid_direct / max(1, n_total_direct)
            rate_translate = n_valid_translate / max(1, n_total_translate)
            flag = "*" if rate_direct < 0.5 or rate_translate < 0.5 else ""

            # 4 independent diagnostic measures (v1.4)
            d_total = jsd(p_direct, p_native)
            trans_res = compute_translationese_component(p_direct, p_translate)
            prior_res = compute_prior_leakage_component(p_direct, p_native, p_en_ref)
            d_ambig = compute_ambiguity_B(p_native)  # JSD(P_native, U)

            rows.append({
                "lang":           lang,
                "tier":           LANG_TIERS.get(lang, "unknown"),
                "model":          model,
                "flag":           flag,
                "n_valid_direct": n_valid_direct,
                "n_valid_translate": n_valid_translate,
                "parse_rate_direct":    float(rate_direct),
                "parse_rate_translate": float(rate_translate),
                "d_total":        float(d_total),
                "d_trans":        float(trans_res.d_trans),
                "d_prior":        float(prior_res.d_prior),
                "d_ambig":        float(d_ambig),
                "signed_proj":    float(prior_res.signed_proj),
                "v_total":        prior_res.v_total.tolist(),
                "v_ref":          prior_res.v_ref.tolist(),
                "p_direct":       {e: float(p_direct[i]) for i, e in enumerate(EMOTIONS)},
                "p_translate":    {e: float(p_translate[i]) for i, e in enumerate(EMOTIONS)},
                "p_native":       {e: float(p_native[i]) for i, e in enumerate(EMOTIONS)},
            })
            flag_str = f" {flag}" if flag else ""
            print(
                f"  {lang}/{model[:10]}{flag_str}: "
                f"D_total={d_total:.4f}  D_trans={trans_res.d_trans:.4f}  "
                f"D_prior={prior_res.d_prior:.4f}  D_ambig={d_ambig:.4f}  "
                f"signed_proj={prior_res.signed_proj:+.4f}"
            )

    return rows


def run_permutation_tests(rows: list[dict]) -> list[dict]:
    """Run directional permutation tests per model and combined."""
    print(f"\nRunning permutation tests (B={N_PERM}) ...")
    perm_rows: list[dict] = []

    models = sorted(set(r["model"] for r in rows))

    for model in models:
        model_rows = [r for r in rows if r["model"] == model]
        if not model_rows:
            continue

        v_total_arr = np.stack([r["v_total"] for r in model_rows])
        v_ref_arr = np.stack([r["v_ref"] for r in model_rows])

        res = permutation_test_directional(
            v_total_arr, v_ref_arr,
            n_permutations=N_PERM, seed=PERM_SEED
        )
        perm_rows.append({
            "test": f"combined_{model}",
            "model": model,
            "lang": "all_23",
            "t_obs": float(res.t_obs),
            "p_value": float(res.p_value),
            "p_adj_holm": None,  # will fill below
            "n_pairs": int(res.n_pairs),
        })

        # Per-tier tests
        for tier in ["high", "mid", "low"]:
            tier_rows = [r for r in model_rows if r["tier"] == tier]
            if not tier_rows:
                continue
            vt = np.stack([r["v_total"] for r in tier_rows])
            vr = np.stack([r["v_ref"] for r in tier_rows])
            res_tier = permutation_test_directional(vt, vr, n_permutations=N_PERM, seed=PERM_SEED)
            perm_rows.append({
                "test": f"{tier}_{model}",
                "model": model,
                "lang": tier,
                "t_obs": float(res_tier.t_obs),
                "p_value": float(res_tier.p_value),
                "p_adj_holm": None,
                "n_pairs": int(res_tier.n_pairs),
            })

    # Combined all-model test
    all_vt = np.stack([r["v_total"] for r in rows])
    all_vr = np.stack([r["v_ref"] for r in rows])
    res_all = permutation_test_directional(all_vt, all_vr, n_permutations=N_PERM, seed=PERM_SEED)
    perm_rows.insert(0, {
        "test": "combined_all",
        "model": "all",
        "lang": "all_23",
        "t_obs": float(res_all.t_obs),
        "p_value": float(res_all.p_value),
        "p_adj_holm": None,
        "n_pairs": int(res_all.n_pairs),
    })

    # Holm-Bonferroni correction
    raw_pvals = [r["p_value"] for r in perm_rows]
    adj_pvals = holm_bonferroni(np.array(raw_pvals)).tolist()
    for r, adj in zip(perm_rows, adj_pvals):
        r["p_adj_holm"] = float(adj)
        print(
            f"  {r['test']:35s}: T_obs={r['t_obs']:+.4f}  "
            f"p={r['p_value']:.4f}  p_adj={r['p_adj_holm']:.4f}  n={r['n_pairs']}"
        )

    return perm_rows


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

def plot_d_total_heatmap(rows: list[dict]) -> None:
    """Heatmap of D_total per (lang, model), grouped by tier."""
    langs = sorted(set(r["lang"] for r in rows),
                   key=lambda l: ({"high": 0, "mid": 1, "low": 2}.get(LANG_TIERS.get(l, ""), 3), l))
    models = sorted(set(r["model"] for r in rows))

    mat = np.full((len(langs), len(models)), np.nan)
    for r in rows:
        li = langs.index(r["lang"])
        mi = models.index(r["model"])
        mat[li, mi] = r["d_total"]

    fig, ax = plt.subplots(figsize=(len(models) * 2 + 2, len(langs) * 0.4 + 2))
    sns.heatmap(
        mat, ax=ax,
        xticklabels=[m[:12] for m in models],
        yticklabels=langs,
        annot=True, fmt=".3f", cmap="YlOrRd",
        cbar_kws={"label": "D_total (JSD, nats)"},
        linewidths=0.5, linecolor="gray",
    )
    ax.set_title("D_total = JSD(P_LLM_direct, P_native) — Phase 1 [v1.4]", fontsize=12)
    ax.set_xlabel("Model", fontsize=10)
    ax.set_ylabel("Language", fontsize=10)
    fig.tight_layout()
    out = FIGURES_DIR / "decomposition_heatmap_D_total.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure: {out}")


def plot_signed_proj_heatmap(rows: list[dict]) -> None:
    """Heatmap of signed_proj (prior leakage direction)."""
    langs = sorted(set(r["lang"] for r in rows),
                   key=lambda l: ({"high": 0, "mid": 1, "low": 2}.get(LANG_TIERS.get(l, ""), 3), l))
    models = sorted(set(r["model"] for r in rows))

    mat = np.full((len(langs), len(models)), np.nan)
    annot_mat = np.empty((len(langs), len(models)), dtype=object)
    for r in rows:
        li = langs.index(r["lang"])
        mi = models.index(r["model"])
        mat[li, mi] = r["signed_proj"]
        annot_mat[li, mi] = f"{r['signed_proj']:+.3f}"

    vmax = float(np.nanmax(np.abs(mat))) if not np.all(np.isnan(mat)) else 1.0

    fig, ax = plt.subplots(figsize=(len(models) * 2 + 2, len(langs) * 0.4 + 2))
    sns.heatmap(
        mat, ax=ax,
        xticklabels=[m[:12] for m in models],
        yticklabels=langs,
        annot=annot_mat, fmt="",
        cmap="RdBu_r",
        center=0,
        vmin=-vmax, vmax=vmax,
        cbar_kws={"label": "signed_proj (nats-equiv)"},
        linewidths=0.5, linecolor="gray",
    )
    ax.set_title("signed_proj = prior leakage direction (+ = toward EN reference) [v1.4]", fontsize=11)
    ax.set_xlabel("Model", fontsize=10)
    ax.set_ylabel("Language", fontsize=10)
    fig.tight_layout()
    out = FIGURES_DIR / "signed_proj_heatmap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure: {out}")


def plot_d_ambig_vs_d_total(rows: list[dict]) -> None:
    """Scatter: D_ambig (x) vs D_total (y) per language, colored by tier."""
    tier_colors = {"high": "#56B4E9", "mid": "#009E73", "low": "#E69F00"}
    tier_markers = {"high": "o", "mid": "s", "low": "^"}

    fig, ax = plt.subplots(figsize=(7, 5))

    # Average across models
    lang_avgs: dict[str, dict] = {}
    for r in rows:
        lang = r["lang"]
        if lang not in lang_avgs:
            lang_avgs[lang] = {"d_ambig": [], "d_total": [], "tier": r["tier"]}
        lang_avgs[lang]["d_ambig"].append(r["d_ambig"])
        lang_avgs[lang]["d_total"].append(r["d_total"])

    for lang, vals in lang_avgs.items():
        tier = vals["tier"]
        x = float(np.mean(vals["d_ambig"]))
        y = float(np.mean(vals["d_total"]))
        ax.scatter(x, y,
                   color=tier_colors.get(tier, "gray"),
                   marker=tier_markers.get(tier, "o"),
                   s=80, alpha=0.8, edgecolors="black", linewidths=0.5)
        ax.annotate(lang, (x, y), textcoords="offset points",
                    xytext=(4, 2), fontsize=6)

    # Legend for tiers
    for tier, color in tier_colors.items():
        ax.scatter([], [], color=color, marker=tier_markers[tier],
                   s=60, label=f"{tier}-resource")
    ax.legend(loc="upper right", fontsize=9)

    ax.set_xlabel("D_ambig = JSD(P_native, U) [clarity of native dist]", fontsize=10)
    ax.set_ylabel("D_total = JSD(P_LLM, P_native) [avg over models]", fontsize=10)
    ax.set_title("Native distribution clarity vs LLM divergence — Phase 1", fontsize=11)
    ax.grid(linestyle="--", alpha=0.4)

    fig.tight_layout()
    out = FIGURES_DIR / "d_ambig_vs_d_total.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure: {out}")


def plot_parse_failure_heatmap(parse_failure_table: dict) -> None:
    """Heatmap of parse failure rates (lang × model/condition).

    Flag (*) cells where fail_rate > 50%.
    """
    if not parse_failure_table:
        print("  No parse failure table available — skipping heatmap.")
        return

    # Collect all (model, cond) keys
    all_keys: list[str] = sorted(
        {key for lang_d in parse_failure_table.values() for key in lang_d.keys()}
    )
    langs = sorted(
        parse_failure_table.keys(),
        key=lambda l: ({"high": 0, "mid": 1, "low": 2}.get(LANG_TIERS.get(l, ""), 3), l),
    )

    mat = np.full((len(langs), len(all_keys)), np.nan)
    annot_mat = np.empty((len(langs), len(all_keys)), dtype=object)
    for li, lang in enumerate(langs):
        for ki, key in enumerate(all_keys):
            stats = parse_failure_table.get(lang, {}).get(key)
            if stats is None:
                annot_mat[li, ki] = "—"
                continue
            fr = stats.get("fail_rate", 0.0)
            mat[li, ki] = fr
            flag = "*" if stats.get("flag") else ""
            annot_mat[li, ki] = f"{fr:.1%}{flag}"

    fig, ax = plt.subplots(figsize=(len(all_keys) * 1.5 + 2, len(langs) * 0.35 + 2))
    sns.heatmap(
        mat, ax=ax,
        xticklabels=[k.replace("/", "\n") for k in all_keys],
        yticklabels=langs,
        annot=annot_mat, fmt="",
        cmap="Reds",
        vmin=0.0, vmax=0.5,
        cbar_kws={"label": "Parse fail rate"},
        linewidths=0.3, linecolor="gray",
    )
    ax.set_title("Parse failure rate (lang × model/condition) — Phase 1 [v1.4]", fontsize=11)
    ax.set_xlabel("Model / Condition", fontsize=9)
    ax.set_ylabel("Language", fontsize=9)
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    out = FIGURES_DIR / "parse_failure_heatmap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 70)
    print("Phase 1 Analysis — 23 languages × 3+ models × 2 conditions [v1.4]")
    print("=" * 70)

    # ── Load data ──
    print("\n[Loading data]")
    phase1_dist = load_phase1_distributions()
    p_native_all = load_p_native()
    p_en_ref = load_p_en_ref()
    parse_failure_table = load_parse_failure_table()

    langs = sorted(phase1_dist.keys())
    models = sorted({m for ld in phase1_dist.values() for m in ld.keys()})
    print(f"  Languages: {len(langs)} = {langs}")
    print(f"  Models: {models}")

    # ── Parse failure summary ──
    if parse_failure_table:
        print("\n[Parse failure summary]")
        flagged: list[str] = []
        for lang, lang_pf in parse_failure_table.items():
            for key, stats in lang_pf.items():
                if stats.get("flag"):
                    flagged.append(f"  * {lang}/{key}: fail_rate={stats['fail_rate']:.2%}")
        if flagged:
            print("  FLAGGED (>50% failure rate):")
            print("\n".join(flagged))
        else:
            print("  No flagged combinations (all parse rates ≥ 50%).")

    # ── 4 diagnostic measures ──
    print("\n[Computing 4 diagnostic measures]")
    decomp_rows = compute_decomposition_table(phase1_dist, p_native_all, p_en_ref)

    # ── Permutation tests ──
    perm_rows = run_permutation_tests(decomp_rows)

    # ── Figures ──
    print("\n[Generating figures]")
    if decomp_rows:
        plot_d_total_heatmap(decomp_rows)
        plot_signed_proj_heatmap(decomp_rows)
        plot_d_ambig_vs_d_total(decomp_rows)
    if parse_failure_table:
        plot_parse_failure_heatmap(parse_failure_table)

    # ── Save outputs ──
    print("\n[Saving outputs]")
    decomp_path = OUT_DIR / "decomposition_table.json"
    perm_path = OUT_DIR / "permutation_results.json"
    pft_copy = OUT_DIR / "parse_failure_table.json"

    # Remove v_total/v_ref vectors from saved rows (large arrays, not needed in JSON)
    rows_for_save = [
        {k: v for k, v in r.items() if k not in ("v_total", "v_ref")}
        for r in decomp_rows
    ]
    decomp_path.write_text(json.dumps(rows_for_save, ensure_ascii=False, indent=2))
    perm_path.write_text(json.dumps(perm_rows, ensure_ascii=False, indent=2))
    if parse_failure_table:
        pft_copy.write_text(json.dumps(parse_failure_table, ensure_ascii=False, indent=2))

    print(f"  {decomp_path}")
    print(f"  {perm_path}")

    # ── Summary report ──
    combined_all = next((r for r in perm_rows if r["test"] == "combined_all"), None)
    if combined_all:
        verdict = "SIGNIFICANT (p<0.05)" if combined_all["p_adj_holm"] < 0.05 else "NOT SIGNIFICANT"
        print(
            f"\n{'='*70}\n"
            f"Phase 1 Summary:\n"
            f"  Combined test: T_obs={combined_all['t_obs']:+.4f}  "
            f"p={combined_all['p_value']:.4f}  p_adj={combined_all['p_adj_holm']:.4f}  "
            f"n_pairs={combined_all['n_pairs']}\n"
            f"  Verdict: {verdict}\n"
            f"{'='*70}"
        )

    print("\nDone. Outputs in:", OUT_DIR)


if __name__ == "__main__":
    main()
