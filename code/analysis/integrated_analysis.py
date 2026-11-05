"""
Phase 1+2+3 Integrated Analysis — 23 languages × up to 7 models × 2 conditions.

Protocol: v1.6  (2026-07-06)

Models in integrated analysis
------------------------------
  Phase 1: Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B, Aya-23-8B (bf16)
  Phase 2: Gemma-2-27B, Aya-23-35B (int8)
  Phase 3: Llama-3.1-70B (int8)

Analysis goals
--------------
  H2 (main):  tier-gradient (low significant / high not significant) persists
               across all models combined (directional permutation test)
  Scaling PRIMARY:    Gemma 9B→27B bf16 (no quantization confound)
  Scaling SUPPLEM.:   Llama 8B→70B (int8 confound noted — treat as indicative)
  Multi-lingual:      Aya-23 vs same-size non-multilingual-specialized (when available)
  Integrated: 4-diagnostic table for all 23 × N combinations

Statistical requirements
------------------------
  - Permutation test: n=10,000  seed=42
  - Holm-Bonferroni across all (lang, model) tests

Input
-----
  results/phase1/aggregate/phase1_distributions.json
  results/phase2/aggregate/phase2_distributions.json
  data/processed/phase1/p_native.json
  data/processed/phase1/p_en_ref.json
  LLMアノテータ…/実験/phase1/decomposition_table.json   (Phase 1 pre-computed)

Output
------
  LLMアノテータ…/実験/integrated/
    integrated_decomposition_table.json
    permutation_results_integrated.json
    scaling_comparison.json
    parse_failure_table_integrated.json
    figures/
      d_total_heatmap_7models.png
      signed_proj_heatmap_7models.png
      scaling_9b_vs_27b.png
      parse_failure_heatmap_integrated.png

Date: 2026-07-06 (v1.5)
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

P1_DIST_FILE = BASE_DIR / "results" / "phase1" / "aggregate" / "phase1_distributions.json"
P2_DIST_FILE = BASE_DIR / "results" / "phase2" / "aggregate" / "phase2_distributions.json"
P3_DIST_FILE = BASE_DIR / "results" / "phase3" / "aggregate" / "phase3_distributions.json"
P1_PFT_FILE  = BASE_DIR / "results" / "phase1" / "aggregate" / "parse_failure_table.json"
P2_PFT_FILE  = BASE_DIR / "results" / "phase2" / "aggregate" / "parse_failure_table.json"
P3_PFT_FILE  = BASE_DIR / "results" / "phase3" / "aggregate" / "parse_failure_table.json"

OUT_DIR     = B_PAPER_DIR / "実験" / "integrated"
FIGURES_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Permutation test config
N_PERM    = 10_000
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

# Model ordering for display (Phase 1–3, 7 models)
# Groups: ~7B band first (4 models), then ~27-35B band (2 models), then 70B (1 model)
MODEL_ORDER = [
    "Qwen2.5-7B", "Llama-3.1-8B", "Gemma-2-9B", "Aya-23-8B",   # ~8B band
    "Gemma-2-27B", "Aya-23-35B",                                  # ~27-35B band
    "Llama-3.1-70B",                                               # 70B
]

# Aya model names (for multi-lingual comparison)
AYA_MODELS = {"Aya-23-8B", "Aya-23-35B"}
# Quantized models (int8) — note for scaling confound warnings
INT8_MODELS = {"Aya-23-35B", "Llama-3.1-70B"}

# Color-blind friendly palette
CB_PALETTE = {
    "D_total": "#E69F00",
    "D_trans": "#56B4E9",
    "D_prior": "#009E73",
    "D_ambig": "#CC79A7",
}

TIER_COLORS  = {"high": "#56B4E9", "mid": "#009E73", "low": "#E69F00"}
TIER_MARKERS = {"high": "o", "mid": "s", "low": "^"}


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def _dist_to_arr(d: dict) -> np.ndarray:
    return np.array([float(d[e]) for e in EMOTIONS])


def _load_distributions_file(path: Path) -> dict:
    """Load a phase distributions JSON into nested {lang: {model: {cond: {...}}}}."""
    raw = json.loads(path.read_text())
    result: dict = {}
    for key, val in raw.items():
        if val.get("distribution") is None:
            continue
        lang  = val["lang"]
        model = val["model"]
        cond  = val["condition"]
        result.setdefault(lang, {}).setdefault(model, {})[cond] = {
            "distribution": {e: float(v) for e, v in zip(EMOTIONS, val["distribution"])},
            "n_valid": val.get("n_valid", 0),
            "n_total": val.get("n_total", 0),
        }
    return result


def load_all_distributions() -> dict:
    """Merge Phase 1, Phase 2, and Phase 3 distributions into one nested dict."""
    dist: dict = {}
    for path in [P1_DIST_FILE, P2_DIST_FILE, P3_DIST_FILE]:
        if not path.exists():
            print(f"  NOTE: {path.name} not found — skipping")
            continue
        for lang, lang_data in _load_distributions_file(path).items():
            dist.setdefault(lang, {}).update(lang_data)
    return dist


def load_p_native() -> dict[str, np.ndarray]:
    raw = json.loads((PROCESSED_DIR / "p_native.json").read_text())
    return {lang: _dist_to_arr(p) for lang, p in raw.items()}


def load_p_en_ref() -> np.ndarray:
    raw = json.loads((PROCESSED_DIR / "p_en_ref.json").read_text())
    return _dist_to_arr(raw)


def load_parse_failure_tables() -> dict:
    """Merge Phase 1, Phase 2, and Phase 3 parse failure tables."""
    merged: dict = {}
    for pft_file in [P1_PFT_FILE, P2_PFT_FILE, P3_PFT_FILE]:
        if not pft_file.exists():
            continue
        pft = json.loads(pft_file.read_text())
        for lang, lang_d in pft.items():
            merged.setdefault(lang, {}).update(lang_d)
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# Core analysis
# ─────────────────────────────────────────────────────────────────────────────

def compute_decomposition_table(
    all_dist: dict,
    p_native_all: dict[str, np.ndarray],
    p_en_ref: np.ndarray,
) -> list[dict]:
    """Compute 4 diagnostic measures for all (lang, model) pairs."""
    rows: list[dict] = []

    lang_order = sorted(
        all_dist.keys(),
        key=lambda l: ({"high": 0, "mid": 1, "low": 2}.get(LANG_TIERS.get(l, ""), 3), l),
    )

    for lang in lang_order:
        lang_data = all_dist[lang]
        p_native = p_native_all.get(lang)
        if p_native is None:
            print(f"  WARNING: No P_native for {lang}. Skipping.")
            continue

        for model in MODEL_ORDER:
            model_data = lang_data.get(model)
            if model_data is None:
                continue
            if "direct" not in model_data or "translate" not in model_data:
                print(f"  MISSING condition: {lang}/{model}")
                continue

            p_direct    = _dist_to_arr(model_data["direct"]["distribution"])
            p_translate = _dist_to_arr(model_data["translate"]["distribution"])
            n_valid_direct    = model_data["direct"].get("n_valid", 0)
            n_valid_translate = model_data["translate"].get("n_valid", 0)
            n_total_direct    = model_data["direct"].get("n_total", 0)
            n_total_translate = model_data["translate"].get("n_total", 0)

            rate_d = n_valid_direct    / max(1, n_total_direct)
            rate_t = n_valid_translate / max(1, n_total_translate)
            flag   = "*" if rate_d < 0.5 or rate_t < 0.5 else ""

            d_total   = jsd(p_direct, p_native)
            trans_res = compute_translationese_component(p_direct, p_translate)
            prior_res = compute_prior_leakage_component(p_direct, p_native, p_en_ref)
            d_ambig   = compute_ambiguity_B(p_native)

            rows.append({
                "lang":               lang,
                "tier":               LANG_TIERS.get(lang, "unknown"),
                "model":              model,
                "flag":               flag,
                "n_valid_direct":     n_valid_direct,
                "n_valid_translate":  n_valid_translate,
                "parse_rate_direct":  float(rate_d),
                "parse_rate_translate": float(rate_t),
                "d_total":            float(d_total),
                "d_trans":            float(trans_res.d_trans),
                "d_prior":            float(prior_res.d_prior),
                "d_ambig":            float(d_ambig),
                "signed_proj":        float(prior_res.signed_proj),
                "v_total":            prior_res.v_total.tolist(),
                "v_ref":              prior_res.v_ref.tolist(),
                "p_direct":           {e: float(p_direct[i]) for i, e in enumerate(EMOTIONS)},
                "p_translate":        {e: float(p_translate[i]) for i, e in enumerate(EMOTIONS)},
                "p_native":           {e: float(p_native[i]) for i, e in enumerate(EMOTIONS)},
            })
            flag_str = f" {flag}" if flag else ""
            print(
                f"  {lang}/{model[:12]}{flag_str}: "
                f"D_total={d_total:.4f}  D_trans={trans_res.d_trans:.4f}  "
                f"D_prior={prior_res.d_prior:.4f}  D_ambig={d_ambig:.4f}  "
                f"signed_proj={prior_res.signed_proj:+.4f}"
            )

    return rows


def run_permutation_tests(rows: list[dict]) -> list[dict]:
    """Directional permutation tests per model, tier, and combined."""
    print(f"\nRunning permutation tests (B={N_PERM}) ...")
    perm_rows: list[dict] = []

    models = [m for m in MODEL_ORDER if any(r["model"] == m for r in rows)]

    for model in models:
        model_rows = [r for r in rows if r["model"] == model]
        if not model_rows:
            continue
        vt = np.stack([r["v_total"] for r in model_rows])
        vr = np.stack([r["v_ref"]   for r in model_rows])
        res = permutation_test_directional(vt, vr, n_permutations=N_PERM, seed=PERM_SEED)
        perm_rows.append({
            "test": f"combined_{model}", "model": model, "lang": "all_23",
            "t_obs": float(res.t_obs), "p_value": float(res.p_value),
            "p_adj_holm": None, "n_pairs": int(res.n_pairs),
        })
        for tier in ["high", "mid", "low"]:
            tier_rows = [r for r in model_rows if r["tier"] == tier]
            if not tier_rows:
                continue
            vt2 = np.stack([r["v_total"] for r in tier_rows])
            vr2 = np.stack([r["v_ref"]   for r in tier_rows])
            res2 = permutation_test_directional(vt2, vr2, n_permutations=N_PERM, seed=PERM_SEED)
            perm_rows.append({
                "test": f"{tier}_{model}", "model": model, "lang": tier,
                "t_obs": float(res2.t_obs), "p_value": float(res2.p_value),
                "p_adj_holm": None, "n_pairs": int(res2.n_pairs),
            })

    # Combined all 4 models
    all_vt = np.stack([r["v_total"] for r in rows])
    all_vr = np.stack([r["v_ref"]   for r in rows])
    res_all = permutation_test_directional(all_vt, all_vr, n_permutations=N_PERM, seed=PERM_SEED)
    perm_rows.insert(0, {
        "test": "combined_all", "model": "all", "lang": "all_23",
        "t_obs": float(res_all.t_obs), "p_value": float(res_all.p_value),
        "p_adj_holm": None, "n_pairs": int(res_all.n_pairs),
    })

    # Holm-Bonferroni
    raw_pvals = [r["p_value"] for r in perm_rows]
    adj_pvals = holm_bonferroni(np.array(raw_pvals)).tolist()
    for r, adj in zip(perm_rows, adj_pvals):
        r["p_adj_holm"] = float(adj)
        sig = "*" if r["p_adj_holm"] < 0.05 else " "
        print(
            f"  [{sig}] {r['test']:40s}: T_obs={r['t_obs']:+.4f}  "
            f"p={r['p_value']:.4f}  p_adj={r['p_adj_holm']:.4f}  n={r['n_pairs']}"
        )

    return perm_rows


def compute_scaling_comparison(rows: list[dict]) -> list[dict]:
    """Compare Gemma-2-9B vs Gemma-2-27B per language on 4 metrics (PRIMARY: bf16 only)."""
    scaling_rows: list[dict] = []
    langs = sorted(set(r["lang"] for r in rows))
    for lang in langs:
        r9  = next((r for r in rows if r["lang"] == lang and r["model"] == "Gemma-2-9B"),  None)
        r27 = next((r for r in rows if r["lang"] == lang and r["model"] == "Gemma-2-27B"), None)
        if r9 is None or r27 is None:
            continue
        scaling_rows.append({
            "lang":  lang,
            "tier":  LANG_TIERS.get(lang, "unknown"),
            "d_total_9B":      r9["d_total"],
            "d_total_27B":     r27["d_total"],
            "d_total_delta":   r27["d_total"] - r9["d_total"],
            "d_prior_9B":      r9["d_prior"],
            "d_prior_27B":     r27["d_prior"],
            "d_prior_delta":   r27["d_prior"] - r9["d_prior"],
            "signed_proj_9B":  r9["signed_proj"],
            "signed_proj_27B": r27["signed_proj"],
            "signed_proj_delta": r27["signed_proj"] - r9["signed_proj"],
            "d_trans_9B":      r9["d_trans"],
            "d_trans_27B":     r27["d_trans"],
            "d_trans_delta":   r27["d_trans"] - r9["d_trans"],
        })
    return scaling_rows


def compute_llama_scaling_comparison(rows: list[dict]) -> list[dict]:
    """
    Compare Llama-3.1-8B vs Llama-3.1-70B per language on 4 metrics.
    Note: 8B=bf16 vs 70B=int8 — quantization confound must be noted.
    """
    scaling_rows: list[dict] = []
    langs = sorted(set(r["lang"] for r in rows))
    for lang in langs:
        r8b  = next((r for r in rows if r["lang"] == lang and r["model"] == "Llama-3.1-8B"),  None)
        r70b = next((r for r in rows if r["lang"] == lang and r["model"] == "Llama-3.1-70B"), None)
        if r8b is None or r70b is None:
            continue
        scaling_rows.append({
            "lang":  lang,
            "tier":  LANG_TIERS.get(lang, "unknown"),
            "note":  "quantization_confound: 8B=bf16, 70B=int8",
            "d_total_8B":       r8b["d_total"],
            "d_total_70B":      r70b["d_total"],
            "d_total_delta":    r70b["d_total"]  - r8b["d_total"],
            "d_prior_8B":       r8b["d_prior"],
            "d_prior_70B":      r70b["d_prior"],
            "d_prior_delta":    r70b["d_prior"]  - r8b["d_prior"],
            "signed_proj_8B":   r8b["signed_proj"],
            "signed_proj_70B":  r70b["signed_proj"],
            "signed_proj_delta": r70b["signed_proj"] - r8b["signed_proj"],
            "d_trans_8B":       r8b["d_trans"],
            "d_trans_70B":      r70b["d_trans"],
            "d_trans_delta":    r70b["d_trans"]  - r8b["d_trans"],
        })
    return scaling_rows


def compute_aya_scaling_comparison(rows: list[dict]) -> list[dict]:
    """Compare Aya-23-8B vs Aya-23-35B within the Aya family.
    Note: 8B=bf16 vs 35B=int8 — quantization confound (SUPPLEMENTARY).
    """
    scaling_rows: list[dict] = []
    langs = sorted(set(r["lang"] for r in rows))
    for lang in langs:
        r8b  = next((r for r in rows if r["lang"] == lang and r["model"] == "Aya-23-8B"),  None)
        r35b = next((r for r in rows if r["lang"] == lang and r["model"] == "Aya-23-35B"), None)
        if r8b is None or r35b is None:
            continue
        scaling_rows.append({
            "lang":  lang,
            "tier":  LANG_TIERS.get(lang, "unknown"),
            "note":  "quantization_confound: 8B=bf16, 35B=int8",
            "signed_proj_8B":    r8b["signed_proj"],
            "signed_proj_35B":   r35b["signed_proj"],
            "signed_proj_delta": r35b["signed_proj"] - r8b["signed_proj"],
            "d_prior_8B":        r8b["d_prior"],
            "d_prior_35B":       r35b["d_prior"],
            "d_prior_delta":     r35b["d_prior"]  - r8b["d_prior"],
            "d_total_8B":        r8b["d_total"],
            "d_total_35B":       r35b["d_total"],
            "d_total_delta":     r35b["d_total"]  - r8b["d_total"],
            "d_trans_8B":        r8b["d_trans"],
            "d_trans_35B":       r35b["d_trans"],
            "d_trans_delta":     r35b["d_trans"]  - r8b["d_trans"],
        })
    return scaling_rows


def compute_aya_multilingual_comparison(rows: list[dict]) -> dict:
    """
    Compare Aya-23 models vs same-size non-multilingual-specialized models.

    8B band: Aya-23-8B vs {Llama-3.1-8B, Qwen2.5-7B, Gemma-2-9B}
    30B band: Aya-23-35B vs {Gemma-2-27B}

    Returns dict with two keys: '8B_band' and '35B_band', each a list of per-lang rows.
    """
    bands: dict[str, list[dict]] = {"8B_band": [], "35B_band": []}
    langs = sorted(set(r["lang"] for r in rows))

    # 8B band
    comp_models_8b = ["Llama-3.1-8B", "Qwen2.5-7B", "Gemma-2-9B"]
    for lang in langs:
        aya_row = next((r for r in rows if r["lang"] == lang and r["model"] == "Aya-23-8B"), None)
        if aya_row is None:
            continue
        comp_rows = [r for r in rows if r["lang"] == lang and r["model"] in comp_models_8b]
        if not comp_rows:
            continue
        comp_avg_sp  = float(np.mean([r["signed_proj"] for r in comp_rows]))
        comp_avg_dp  = float(np.mean([r["d_prior"]     for r in comp_rows]))
        comp_avg_dt  = float(np.mean([r["d_total"]     for r in comp_rows]))
        row: dict = {
            "lang":          lang,
            "tier":          LANG_TIERS.get(lang, "unknown"),
            "comparison":    "Aya-23-8B vs avg(Llama-3.1-8B, Qwen2.5-7B, Gemma-2-9B)",
            "aya_signed_proj":  aya_row["signed_proj"],
            "comp_signed_proj": comp_avg_sp,
            "delta_signed_proj": aya_row["signed_proj"] - comp_avg_sp,
            "aya_d_prior":   aya_row["d_prior"],
            "comp_d_prior":  comp_avg_dp,
            "delta_d_prior": aya_row["d_prior"] - comp_avg_dp,
            "aya_d_total":   aya_row["d_total"],
            "comp_d_total":  comp_avg_dt,
            "delta_d_total": aya_row["d_total"] - comp_avg_dt,
        }
        # Per-model breakdown
        for m in comp_models_8b:
            mr = next((r for r in rows if r["lang"] == lang and r["model"] == m), None)
            if mr:
                row[f"{m}_signed_proj"] = mr["signed_proj"]
                row[f"{m}_d_prior"]     = mr["d_prior"]
        bands["8B_band"].append(row)

    # 35B band
    for lang in langs:
        aya_row = next((r for r in rows if r["lang"] == lang and r["model"] == "Aya-23-35B"), None)
        gemma_row = next((r for r in rows if r["lang"] == lang and r["model"] == "Gemma-2-27B"), None)
        if aya_row is None or gemma_row is None:
            continue
        bands["35B_band"].append({
            "lang":          lang,
            "tier":          LANG_TIERS.get(lang, "unknown"),
            "comparison":    "Aya-23-35B vs Gemma-2-27B",
            "aya_signed_proj":   aya_row["signed_proj"],
            "comp_signed_proj":  gemma_row["signed_proj"],
            "delta_signed_proj": aya_row["signed_proj"] - gemma_row["signed_proj"],
            "aya_d_prior":       aya_row["d_prior"],
            "comp_d_prior":      gemma_row["d_prior"],
            "delta_d_prior":     aya_row["d_prior"] - gemma_row["d_prior"],
            "aya_d_total":       aya_row["d_total"],
            "comp_d_total":      gemma_row["d_total"],
            "delta_d_total":     aya_row["d_total"] - gemma_row["d_total"],
        })

    return bands


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

def _lang_sort_key(l: str) -> tuple:
    return ({"high": 0, "mid": 1, "low": 2}.get(LANG_TIERS.get(l, ""), 3), l)


def plot_d_total_heatmap_7models(rows: list[dict]) -> None:
    langs   = sorted(set(r["lang"] for r in rows), key=_lang_sort_key)
    models  = [m for m in MODEL_ORDER if any(r["model"] == m for r in rows)]

    mat = np.full((len(langs), len(models)), np.nan)
    for r in rows:
        li = langs.index(r["lang"])
        mi = models.index(r["model"]) if r["model"] in models else -1
        if mi >= 0:
            mat[li, mi] = r["d_total"]

    fig, ax = plt.subplots(figsize=(len(models) * 2.2 + 2, len(langs) * 0.4 + 2))
    sns.heatmap(
        mat, ax=ax,
        xticklabels=[m[:14] for m in models],
        yticklabels=langs,
        annot=True, fmt=".3f", cmap="YlOrRd",
        cbar_kws={"label": "D_total (JSD, nats)"},
        linewidths=0.5, linecolor="gray",
    )
    # Tier separator lines
    tier_breaks = [sum(1 for l in langs if LANG_TIERS.get(l) == t) for t in ["high", "mid"]]
    ax.axhline(tier_breaks[0], color="blue", linewidth=1.5, linestyle="--")
    ax.axhline(tier_breaks[0] + tier_breaks[1], color="blue", linewidth=1.5, linestyle="--")
    ax.set_title("D_total = JSD(P_LLM_direct, P_native) — Phase 1+2 integrated [v1.5]", fontsize=12)
    ax.set_xlabel("Model", fontsize=10)
    ax.set_ylabel("Language (high / mid / low)", fontsize=10)
    fig.tight_layout()
    out = FIGURES_DIR / "d_total_heatmap_7models.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure: {out}")


def plot_signed_proj_heatmap_7models(rows: list[dict]) -> None:
    langs  = sorted(set(r["lang"] for r in rows), key=_lang_sort_key)
    models = [m for m in MODEL_ORDER if any(r["model"] == m for r in rows)]

    mat       = np.full((len(langs), len(models)), np.nan)
    annot_mat = np.empty((len(langs), len(models)), dtype=object)
    for r in rows:
        li = langs.index(r["lang"])
        mi = models.index(r["model"]) if r["model"] in models else -1
        if mi >= 0:
            mat[li, mi]       = r["signed_proj"]
            annot_mat[li, mi] = f"{r['signed_proj']:+.3f}"

    vmax = float(np.nanmax(np.abs(mat))) if not np.all(np.isnan(mat)) else 1.0

    fig, ax = plt.subplots(figsize=(len(models) * 2.2 + 2, len(langs) * 0.4 + 2))
    sns.heatmap(
        mat, ax=ax,
        xticklabels=[m[:14] for m in models],
        yticklabels=langs,
        annot=annot_mat, fmt="",
        cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax,
        cbar_kws={"label": "signed_proj (+ = toward EN ref)"},
        linewidths=0.5, linecolor="gray",
    )
    tier_breaks = [sum(1 for l in langs if LANG_TIERS.get(l) == t) for t in ["high", "mid"]]
    ax.axhline(tier_breaks[0], color="navy", linewidth=1.5, linestyle="--")
    ax.axhline(tier_breaks[0] + tier_breaks[1], color="navy", linewidth=1.5, linestyle="--")
    ax.set_title("signed_proj (prior leakage direction) — Phase 1+2 [v1.5]", fontsize=11)
    ax.set_xlabel("Model", fontsize=10)
    ax.set_ylabel("Language", fontsize=10)
    fig.tight_layout()
    out = FIGURES_DIR / "signed_proj_heatmap_7models.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure: {out}")


def plot_scaling_9b_vs_27b(scaling_rows: list[dict]) -> None:
    """Two-panel: D_prior delta and signed_proj delta for 9B→27B, colored by tier."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, metric, label in [
        (axes[0], "d_prior_delta",      "D_prior: 27B − 9B"),
        (axes[1], "signed_proj_delta",  "signed_proj: 27B − 9B"),
    ]:
        tiers  = [r["tier"] for r in scaling_rows]
        langs  = [r["lang"] for r in scaling_rows]
        values = [r[metric] for r in scaling_rows]

        x = np.arange(len(langs))
        colors = [TIER_COLORS.get(t, "gray") for t in tiers]

        ax.bar(x, values, color=colors, alpha=0.8, edgecolor="black", linewidth=0.4)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
        ax.set_xticks(x)
        ax.set_xticklabels(langs, rotation=90, fontsize=7)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(label, fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        # Tier legend
        for tier, color in TIER_COLORS.items():
            ax.bar([], [], color=color, alpha=0.8, label=f"{tier}-resource")
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Model size effect: Gemma-2-9B → Gemma-2-27B (+ = larger in 27B)", fontsize=12)
    fig.tight_layout()
    out = FIGURES_DIR / "scaling_9b_vs_27b.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure: {out}")


def plot_scaling_8b_vs_70b(llama_scaling_rows: list[dict]) -> None:
    """Two-panel: D_prior delta and signed_proj delta for 8B→70B Llama scaling."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, metric, label in [
        (axes[0], "d_prior_delta",      "D_prior: 70B − 8B"),
        (axes[1], "signed_proj_delta",  "signed_proj: 70B − 8B"),
    ]:
        tiers  = [r["tier"] for r in llama_scaling_rows]
        langs  = [r["lang"] for r in llama_scaling_rows]
        values = [r[metric] for r in llama_scaling_rows]

        x = np.arange(len(langs))
        colors = [TIER_COLORS.get(t, "gray") for t in tiers]

        ax.bar(x, values, color=colors, alpha=0.8, edgecolor="black", linewidth=0.4)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
        ax.set_xticks(x)
        ax.set_xticklabels(langs, rotation=90, fontsize=7)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(label, fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        for tier, color in TIER_COLORS.items():
            ax.bar([], [], color=color, alpha=0.8, label=f"{tier}-resource")
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Model size effect: Llama-3.1-8B → Llama-3.1-70B (+ = larger in 70B)\n"
        "SUPPLEMENTARY: 8B=bf16, 70B=int8 — quantization confound",
        fontsize=11,
    )
    fig.tight_layout()
    out = FIGURES_DIR / "scaling_8b_vs_70b_llama.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure: {out}")


def plot_aya_multilingual_comparison(aya_bands: dict) -> None:
    """
    Two-row figure: signed_proj delta (Aya minus comparison baseline) per language.
    Row 1: 8B band — Aya-23-8B vs avg(Llama-3.1-8B, Qwen2.5-7B, Gemma-2-9B)
    Row 2: 35B band — Aya-23-35B vs Gemma-2-27B
    Positive delta: Aya has MORE English prior leakage than baseline.
    """
    band_8b  = aya_bands.get("8B_band",  [])
    band_35b = aya_bands.get("35B_band", [])
    if not band_8b and not band_35b:
        print("  No Aya multi-lingual comparison data — skipping.")
        return

    n_rows = (1 if band_8b else 0) + (1 if band_35b else 0)
    fig, axes = plt.subplots(n_rows, 2, figsize=(15, 4 * n_rows))
    if n_rows == 1:
        axes = [axes]

    row_idx = 0
    for band, band_label, comp_label in [
        (band_8b,  "8B band", "avg(Llama-3.1-8B, Qwen2.5-7B, Gemma-2-9B)"),
        (band_35b, "35B band", "Gemma-2-27B"),
    ]:
        if not band:
            continue
        for col, metric, metric_label in [
            (0, "delta_signed_proj", "signed_proj: Aya − baseline"),
            (1, "delta_d_prior",     "D_prior: Aya − baseline"),
        ]:
            ax = axes[row_idx][col]
            langs  = [r["lang"] for r in band]
            values = [r[metric] for r in band]
            tiers  = [r["tier"] for r in band]
            x = np.arange(len(langs))
            colors = [TIER_COLORS.get(t, "gray") for t in tiers]
            ax.bar(x, values, color=colors, alpha=0.8, edgecolor="black", linewidth=0.4)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(langs, rotation=90, fontsize=7)
            ax.set_ylabel(metric_label, fontsize=9)
            ax.set_title(f"{band_label}: {metric_label}\nvs {comp_label}", fontsize=9)
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            for tier, color in TIER_COLORS.items():
                ax.bar([], [], color=color, alpha=0.8, label=f"{tier}-resource")
            ax.legend(loc="upper right", fontsize=7)
        row_idx += 1

    fig.suptitle(
        "Aya-23 multi-lingual specialization effect\n"
        "(positive = Aya shows MORE English prior leakage than non-multilingual baseline)",
        fontsize=11,
    )
    fig.tight_layout()
    out = FIGURES_DIR / "aya_multilingual_comparison.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure: {out}")


def plot_aya_scaling(aya_scaling_rows: list[dict]) -> None:
    """Aya-23-8B → Aya-23-35B scaling (SUPPLEMENTARY: 8B=bf16, 35B=int8)."""
    if not aya_scaling_rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, label in [
        (axes[0], "d_prior_delta",      "D_prior: 35B − 8B"),
        (axes[1], "signed_proj_delta",  "signed_proj: 35B − 8B"),
    ]:
        langs  = [r["lang"] for r in aya_scaling_rows]
        values = [r[metric] for r in aya_scaling_rows]
        tiers  = [r["tier"] for r in aya_scaling_rows]
        x = np.arange(len(langs))
        colors = [TIER_COLORS.get(t, "gray") for t in tiers]
        ax.bar(x, values, color=colors, alpha=0.8, edgecolor="black", linewidth=0.4)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
        ax.set_xticks(x)
        ax.set_xticklabels(langs, rotation=90, fontsize=7)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(label, fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        for tier, color in TIER_COLORS.items():
            ax.bar([], [], color=color, alpha=0.8, label=f"{tier}-resource")
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(
        "Aya-23 model size effect: 8B → 35B (+ = larger in 35B)\n"
        "SUPPLEMENTARY: 8B=bf16, 35B=int8 — quantization confound",
        fontsize=11,
    )
    fig.tight_layout()
    out = FIGURES_DIR / "scaling_aya_8b_vs_35b.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure: {out}")


def plot_parse_failure_heatmap(parse_failure_table: dict) -> None:
    if not parse_failure_table:
        print("  No parse failure table — skipping.")
        return

    all_keys = sorted(
        {key for lang_d in parse_failure_table.values() for key in lang_d.keys()},
        key=lambda k: (
            0 if "Qwen" in k else 1 if "Llama" in k else 2 if "9B" in k else 3,
            k
        ),
    )
    langs = sorted(parse_failure_table.keys(), key=_lang_sort_key)

    mat       = np.full((len(langs), len(all_keys)), np.nan)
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

    fig, ax = plt.subplots(figsize=(len(all_keys) * 1.2 + 2, len(langs) * 0.35 + 2))
    sns.heatmap(
        mat, ax=ax,
        xticklabels=[k.replace("/", "\n") for k in all_keys],
        yticklabels=langs,
        annot=annot_mat, fmt="",
        cmap="Reds", vmin=0.0, vmax=0.5,
        cbar_kws={"label": "Parse fail rate"},
        linewidths=0.3, linecolor="gray",
    )
    ax.set_title("Parse failure rate — Phase 1+2 integrated [v1.5]", fontsize=11)
    ax.set_xlabel("Model / Condition", fontsize=9)
    ax.set_ylabel("Language", fontsize=9)
    ax.tick_params(axis="x", labelsize=6)
    fig.tight_layout()
    out = FIGURES_DIR / "parse_failure_heatmap_integrated.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 70)
    print("Phase 1+2+3 Integrated Analysis — 23 langs × up to 7 models [v1.6]")
    print("=" * 70)

    # ── Load data ──
    print("\n[Loading data]")
    all_dist    = load_all_distributions()
    p_native_all = load_p_native()
    p_en_ref    = load_p_en_ref()
    pft         = load_parse_failure_tables()

    langs  = sorted(all_dist.keys())
    models_in_data = sorted({m for ld in all_dist.values() for m in ld.keys()})
    print(f"  Languages : {len(langs)} = {langs}")
    print(f"  Models    : {models_in_data}")

    # ── Parse failure summary ──
    print("\n[Parse failure summary]")
    flagged: list[str] = []
    for lang, lang_pf in pft.items():
        for key, stats in lang_pf.items():
            if stats.get("flag"):
                flagged.append(f"  * {lang}/{key}: fail_rate={stats['fail_rate']:.2%}")
    if flagged:
        print("  FLAGGED (>50%):")
        for f in flagged:
            print(f)
    else:
        print("  No flagged combinations.")

    # ── Decomposition table ──
    print("\n[Computing 4 diagnostic measures — all loaded models]")
    rows = compute_decomposition_table(all_dist, p_native_all, p_en_ref)

    # ── Tier summary ──
    print("\n[Tier-level summary]")
    for tier in ["high", "mid", "low"]:
        tr = [r for r in rows if r["tier"] == tier]
        if not tr:
            continue
        d_tot = np.array([r["d_total"] for r in tr])
        d_pri = np.array([r["d_prior"] for r in tr])
        sp    = np.array([r["signed_proj"] for r in tr])
        print(
            f"  {tier:4s} (n={len(tr):3d}): "
            f"D_total={d_tot.mean():.4f}±{d_tot.std():.4f}  "
            f"D_prior={d_pri.mean():.4f}  signed_proj={sp.mean():+.4f}"
        )

    # ── Permutation tests ──
    perm_rows = run_permutation_tests(rows)

    # ── Scaling comparison: Gemma (PRIMARY — bf16 only) ──
    mean_sp_delta: float = float("nan")
    mean_dp_delta: float = float("nan")
    print("\n[Scaling comparison: Gemma-2-9B vs Gemma-2-27B (PRIMARY: no quantization confound)]")
    scaling_rows = compute_scaling_comparison(rows)
    if scaling_rows:
        n_increase = sum(1 for r in scaling_rows if r["signed_proj_delta"] > 0)
        mean_sp_delta = float(np.mean([r["signed_proj_delta"] for r in scaling_rows]))
        mean_dp_delta = float(np.mean([r["d_prior_delta"]     for r in scaling_rows]))
        print(f"  signed_proj: 27B>9B in {n_increase}/{len(scaling_rows)} langs  mean delta={mean_sp_delta:+.4f}")
        print(f"  d_prior:     mean delta={mean_dp_delta:+.4f}")
        for tier in ["high", "mid", "low"]:
            tr = [r for r in scaling_rows if r["tier"] == tier]
            if not tr: continue
            sp_d = np.mean([r["signed_proj_delta"] for r in tr])
            dp_d = np.mean([r["d_prior_delta"]     for r in tr])
            print(f"    {tier:4s}: signed_proj_delta={sp_d:+.4f}  d_prior_delta={dp_d:+.4f}")
    else:
        print("  (no Gemma scaling data)")

    # ── Scaling comparison: Llama 8B vs 70B (SUPPLEMENTARY — int8 confound noted) ──
    print("\n[Scaling comparison: Llama-3.1-8B vs Llama-3.1-70B (SUPPLEMENTARY: 8B=bf16, 70B=int8)]")
    llama_scaling_rows = compute_llama_scaling_comparison(rows)
    if llama_scaling_rows:
        n_inc_l = sum(1 for r in llama_scaling_rows if r["signed_proj_delta"] > 0)
        mean_sp_l = float(np.mean([r["signed_proj_delta"] for r in llama_scaling_rows]))
        mean_dp_l = float(np.mean([r["d_prior_delta"]     for r in llama_scaling_rows]))
        print(f"  NOTE: quantization confound (8B=bf16 vs 70B=int8) — treat as indicative only")
        print(f"  signed_proj: 70B>8B in {n_inc_l}/{len(llama_scaling_rows)} langs  mean delta={mean_sp_l:+.4f}")
        print(f"  d_prior:     mean delta={mean_dp_l:+.4f}")
        for tier in ["high", "mid", "low"]:
            tr = [r for r in llama_scaling_rows if r["tier"] == tier]
            if not tr: continue
            sp_d = np.mean([r["signed_proj_delta"] for r in tr])
            dp_d = np.mean([r["d_prior_delta"]     for r in tr])
            print(f"    {tier:4s}: signed_proj_delta={sp_d:+.4f}  d_prior_delta={dp_d:+.4f}")
    else:
        print("  (no Llama-70B data available yet)")

    # ── Scaling comparison: Aya 8B vs 35B (SUPPLEMENTARY — int8 confound noted) ──
    print("\n[Scaling comparison: Aya-23-8B vs Aya-23-35B (SUPPLEMENTARY: 8B=bf16, 35B=int8)]")
    aya_scaling_rows = compute_aya_scaling_comparison(rows)
    if aya_scaling_rows:
        n_inc_a = sum(1 for r in aya_scaling_rows if r["signed_proj_delta"] > 0)
        mean_sp_a = float(np.mean([r["signed_proj_delta"] for r in aya_scaling_rows]))
        mean_dp_a = float(np.mean([r["d_prior_delta"]     for r in aya_scaling_rows]))
        print(f"  NOTE: quantization confound (8B=bf16 vs 35B=int8) — treat as indicative only")
        print(f"  signed_proj: 35B>8B in {n_inc_a}/{len(aya_scaling_rows)} langs  mean delta={mean_sp_a:+.4f}")
        print(f"  d_prior:     mean delta={mean_dp_a:+.4f}")
        for tier in ["high", "mid", "low"]:
            tr = [r for r in aya_scaling_rows if r["tier"] == tier]
            if not tr: continue
            sp_d = np.mean([r["signed_proj_delta"] for r in tr])
            dp_d = np.mean([r["d_prior_delta"]     for r in tr])
            print(f"    {tier:4s}: signed_proj_delta={sp_d:+.4f}  d_prior_delta={dp_d:+.4f}")
    else:
        print("  (no Aya-35B data available yet)")

    # ── Aya multi-lingual specialization effect ──
    print("\n[Aya multi-lingual specialization: Aya vs same-size baselines]")
    aya_bands = compute_aya_multilingual_comparison(rows)
    band_8b  = aya_bands.get("8B_band", [])
    band_35b = aya_bands.get("35B_band", [])
    if band_8b:
        avg_delta_sp_8b = float(np.mean([r["delta_signed_proj"] for r in band_8b]))
        avg_delta_dp_8b = float(np.mean([r["delta_d_prior"]     for r in band_8b]))
        n_aya_less_8b   = sum(1 for r in band_8b if r["delta_signed_proj"] < 0)
        print(f"  8B band (Aya-23-8B vs avg of Llama-3.1-8B/Qwen2.5-7B/Gemma-2-9B):")
        print(f"    mean delta signed_proj={avg_delta_sp_8b:+.4f}  (Aya LESS leaky: {n_aya_less_8b}/{len(band_8b)} langs)")
        print(f"    mean delta d_prior={avg_delta_dp_8b:+.4f}")
        for tier in ["high", "mid", "low"]:
            tr = [r for r in band_8b if r["tier"] == tier]
            if not tr: continue
            sp = np.mean([r["delta_signed_proj"] for r in tr])
            dp = np.mean([r["delta_d_prior"]     for r in tr])
            print(f"    {tier:4s}: delta_sp={sp:+.4f}  delta_dp={dp:+.4f}")
    if band_35b:
        avg_delta_sp_35b = float(np.mean([r["delta_signed_proj"] for r in band_35b]))
        avg_delta_dp_35b = float(np.mean([r["delta_d_prior"]     for r in band_35b]))
        n_aya_less_35b   = sum(1 for r in band_35b if r["delta_signed_proj"] < 0)
        print(f"  35B band (Aya-23-35B vs Gemma-2-27B):")
        print(f"    mean delta signed_proj={avg_delta_sp_35b:+.4f}  (Aya LESS leaky: {n_aya_less_35b}/{len(band_35b)} langs)")
        print(f"    mean delta d_prior={avg_delta_dp_35b:+.4f}")
        for tier in ["high", "mid", "low"]:
            tr = [r for r in band_35b if r["tier"] == tier]
            if not tr: continue
            sp = np.mean([r["delta_signed_proj"] for r in tr])
            dp = np.mean([r["delta_d_prior"]     for r in tr])
            print(f"    {tier:4s}: delta_sp={sp:+.4f}  delta_dp={dp:+.4f}")

    # ── Figures ──
    print("\n[Generating figures]")
    if rows:
        plot_d_total_heatmap_7models(rows)
        plot_signed_proj_heatmap_7models(rows)
    if scaling_rows:
        plot_scaling_9b_vs_27b(scaling_rows)
    if llama_scaling_rows:
        plot_scaling_8b_vs_70b(llama_scaling_rows)
    if aya_scaling_rows:
        plot_aya_scaling(aya_scaling_rows)
    if band_8b or band_35b:
        plot_aya_multilingual_comparison(aya_bands)
    if pft:
        plot_parse_failure_heatmap(pft)

    # ── Save outputs ──
    print("\n[Saving outputs]")
    rows_for_save = [
        {k: v for k, v in r.items() if k not in ("v_total", "v_ref")}
        for r in rows
    ]
    decomp_path         = OUT_DIR / "integrated_decomposition_table.json"
    perm_path           = OUT_DIR / "permutation_results_integrated.json"
    scaling_path        = OUT_DIR / "scaling_comparison_gemma.json"
    llama_scaling_path  = OUT_DIR / "scaling_comparison_llama.json"
    aya_scaling_path    = OUT_DIR / "scaling_comparison_aya.json"
    aya_multilingual_path = OUT_DIR / "aya_multilingual_comparison.json"
    pft_path            = OUT_DIR / "parse_failure_table_integrated.json"

    decomp_path.write_text(json.dumps(rows_for_save,         ensure_ascii=False, indent=2))
    perm_path.write_text(  json.dumps(perm_rows,              ensure_ascii=False, indent=2))
    if scaling_rows:
        scaling_path.write_text(json.dumps(scaling_rows,       ensure_ascii=False, indent=2))
    if llama_scaling_rows:
        llama_scaling_path.write_text(json.dumps(llama_scaling_rows, ensure_ascii=False, indent=2))
    if aya_scaling_rows:
        aya_scaling_path.write_text(json.dumps(aya_scaling_rows, ensure_ascii=False, indent=2))
    if aya_bands:
        aya_multilingual_path.write_text(json.dumps(aya_bands, ensure_ascii=False, indent=2))
    if pft:
        pft_path.write_text(json.dumps(pft, ensure_ascii=False, indent=2))

    print(f"  {decomp_path}")
    print(f"  {perm_path}")
    if scaling_rows: print(f"  {scaling_path}")
    if llama_scaling_rows: print(f"  {llama_scaling_path}")
    if aya_scaling_rows: print(f"  {aya_scaling_path}")
    if aya_bands: print(f"  {aya_multilingual_path}")

    # ── Final summary ──
    n_models_loaded = len(set(r["model"] for r in rows))
    combined_all = next((r for r in perm_rows if r["test"] == "combined_all"), None)
    if combined_all:
        verdict = "SIGNIFICANT" if combined_all["p_adj_holm"] < 0.05 else "NOT SIGNIFICANT"

        # Tier-gradient assessment: per-model breakdown
        # Note: perm_rows use "lang" field for tier identifier in tier-specific tests
        low_all_sig  = all(r["p_adj_holm"] < 0.05 for r in perm_rows if r["lang"] == "low")
        high_any_sig = any(r["p_adj_holm"] < 0.05 for r in perm_rows if r["lang"] == "high")
        high_sig_models = [
            r["model"] for r in perm_rows
            if r["lang"] == "high" and r["p_adj_holm"] < 0.05
        ]
        gradient_intact = low_all_sig and not high_any_sig

        # Llama scaling summary
        if llama_scaling_rows:
            ll_sp = float(np.mean([r["signed_proj_delta"] for r in llama_scaling_rows]))
            ll_dp = float(np.mean([r["d_prior_delta"]     for r in llama_scaling_rows]))
            ll_summary = f"signed_proj mean delta={ll_sp:+.4f}  d_prior mean delta={ll_dp:+.4f}"
        else:
            ll_summary = "(not available)"

        # Aya scaling summary
        if aya_scaling_rows:
            ay_sp = float(np.mean([r["signed_proj_delta"] for r in aya_scaling_rows]))
            ay_dp = float(np.mean([r["d_prior_delta"]     for r in aya_scaling_rows]))
            aya_scale_summary = f"signed_proj mean delta={ay_sp:+.4f}  d_prior mean delta={ay_dp:+.4f}"
        else:
            aya_scale_summary = "(not available)"

        # Aya multi-lingual summary
        if band_8b:
            avg8 = float(np.mean([r["delta_signed_proj"] for r in band_8b]))
            n8_less = sum(1 for r in band_8b if r["delta_signed_proj"] < 0)
            aya_ml_8b = (f"mean delta signed_proj={avg8:+.4f}  "
                         f"Aya LESS leaky in {n8_less}/{len(band_8b)} langs")
        else:
            aya_ml_8b = "(not available)"
        if band_35b:
            avg35 = float(np.mean([r["delta_signed_proj"] for r in band_35b]))
            n35_less = sum(1 for r in band_35b if r["delta_signed_proj"] < 0)
            aya_ml_35b = (f"mean delta signed_proj={avg35:+.4f}  "
                          f"Aya LESS leaky in {n35_less}/{len(band_35b)} langs")
        else:
            aya_ml_35b = "(not available)"

        # Aya tier-specific permutation
        aya_high = next((r for r in perm_rows if r["lang"] == "high" and r["model"] == "Aya-23-35B"), None)
        aya8_high = next((r for r in perm_rows if r["lang"] == "high" and r["model"] == "Aya-23-8B"), None)

        print(
            f"\n{'='*70}\n"
            f"INTEGRATED SUMMARY ({n_models_loaded} models loaded):\n"
            f"  Combined all models: T_obs={combined_all['t_obs']:+.4f}  "
            f"p={combined_all['p_value']:.4f}  p_adj={combined_all['p_adj_holm']:.4f}  "
            f"n_pairs={combined_all['n_pairs']}\n"
            f"  Verdict: {verdict}\n"
            f"  Tier-gradient (H2): low all-sig={low_all_sig}  high any-sig={high_any_sig}  "
            f"gradient_intact={gradient_intact}\n"
            f"    High-sig models: {high_sig_models if high_sig_models else 'none'}\n"
            f"  Scaling (Gemma PRIMARY 9B→27B): "
            f"signed_proj mean delta={mean_sp_delta:+.4f}  "
            f"d_prior mean delta={mean_dp_delta:+.4f}\n"
            f"  Scaling (Llama SUPPLEM. 8B→70B): {ll_summary}\n"
            f"  Scaling (Aya SUPPLEM. 8B→35B):   {aya_scale_summary}\n"
            f"  Aya multi-lingual (8B vs 3-family avg): {aya_ml_8b}\n"
            f"  Aya multi-lingual (35B vs Gemma-27B):   {aya_ml_35b}\n"
            f"  Aya-23-8B  high-tier sig: {aya8_high['p_adj_holm'] < 0.05 if aya8_high else 'N/A'}\n"
            f"  Aya-23-35B high-tier sig: {aya_high['p_adj_holm'] < 0.05 if aya_high else 'N/A'}\n"
            f"{'='*70}"
        )

    print("\nDone. Outputs in:", OUT_DIR)


if __name__ == "__main__":
    main()
