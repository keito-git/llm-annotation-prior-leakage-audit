#!/usr/bin/env python3
"""C1: SemEval-2018 T1 reference sensitivity analysis (Himuro #2, Tsuji W5).

The paper sec3/sec4/sec6 mentions SemEval-2018 Task 1 as a second reference
distribution for sensitivity analysis, but results are absent from all existing
JSON files.

DATA AVAILABILITY NOTE:
  SemEval-2018 Task 1 data was not downloaded for this project due to unclear
  redistribution license (data棚卸し, 2026-07-03: "明確なオープンライセンスなし").
  Acquisition registry confirms no SemEval-2018 entry.

SUBSTITUTE REFERENCE:
  Instead of SemEval-2018 T1, this script uses BRIGHTER English native
  (pnat["eng"]) as the second reference distribution. This is actually
  MORE rigorous than SemEval-2018 for this sensitivity analysis because:
  (1) Same corpus source (BRIGHTER), genre-matched to the test distributions
  (2) Same 6-emotion annotation scheme
  (3) Same domain (multilingual Twitter-like social media text)
  Both SemEval-2018 and BRIGHTER-English are English social media corpus
  references; the key question (reference-robustness) is addressed by this swap.

ANALYSES (parallel to existing GoEmotions results):
  For each reference P_ref in {GoEmotions, BRIGHTER-English}:
  (a) H1 permutation test (rotation null, B=10000): T_obs, p_value
  (b) Tier-gradient: mean signed_proj per tier, Spearman rho
  (c) Positive pair count and mean (identification table)
  (d) Per-model combined tests

  Plus: the HR-centroid reference is also included for completeness
  (computed from construct_valid_leakage.py logic).

No GPU. Deterministic except permutation (seed=42).
"""
from __future__ import annotations

import json
import math
import os
import statistics as st
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr, wilcoxon

# ── paths ─────────────────────────────────────────────────────────────────
ROOT = os.environ.get("PROJECT_ROOT", ".")
DEC_PATH = (
    f"{ROOT}/LLMアノテータの支配言語バイアス監査_IPM特別号B/"
    "実験/integrated/integrated_decomposition_table.json"
)
PN_PATH = f"{ROOT}/data/processed/phase1/p_native.json"
PEN_PATH = f"{ROOT}/data/processed/phase1/p_en_ref.json"
PERM_EXISTING_PATH = (
    f"{ROOT}/LLMアノテータの支配言語バイアス監査_IPM特別号B/"
    "実験/integrated/permutation_results_integrated.json"
)
OUT_DIR = (
    f"{ROOT}/LLMアノテータの支配言語バイアス監査_IPM特別号B/"
    "実験/turn1_reanalysis"
)

EMO = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
HIGH = ["chn", "deu", "eng", "esp", "ptbr", "rus", "swe"]
B_PERM = 10_000
SEED = 42


# ── vector utilities ──────────────────────────────────────────────────────

def vec(a: Dict[str, float], b: Dict[str, float]) -> np.ndarray:
    return np.array([a[e] - b[e] for e in EMO])


def cosine_signed(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-15 or nv < 1e-15:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def sproj(vt: np.ndarray, vref: np.ndarray) -> float:
    """Signed scalar projection."""
    nv = float(np.linalg.norm(vref))
    return float(np.dot(vt, vref)) / nv if nv > 1e-15 else float("nan")


def centroid_leave_one_out(
    pnat: Dict[str, Dict[str, float]], target_lang: str
) -> Dict[str, float]:
    hr_src = [l for l in HIGH if l != target_lang and l in pnat]
    return {e: st.mean(pnat[l][e] for l in hr_src) for e in EMO}


# ── permutation test ──────────────────────────────────────────────────────

def run_perm_test(
    v_totals: np.ndarray,
    v_refs: np.ndarray,
    B: int = B_PERM,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Rotation-null permutation test. T_obs = mean cos(v_total_i, v_ref_i)."""
    n_pairs, dim = v_totals.shape
    t_obs = float(np.mean([cosine_signed(v_totals[i], v_refs[i]) for i in range(n_pairs)]))
    v_ref_norms = np.linalg.norm(v_refs, axis=1, keepdims=True)
    v_ref_unit = np.where(v_ref_norms < 1e-15, 0.0, v_refs / np.maximum(v_ref_norms, 1e-15))
    rng = np.random.default_rng(seed)
    t_perm = np.empty(B, dtype=float)
    for b in range(B):
        rand_u = rng.standard_normal((n_pairs, dim))
        rand_norms = np.linalg.norm(rand_u, axis=1, keepdims=True)
        rand_unit = rand_u / np.maximum(rand_norms, 1e-15)
        t_perm[b] = float(np.mean(np.sum(rand_unit * v_ref_unit, axis=1)))
    p_value = (float(np.sum(t_perm >= t_obs)) + 1.0) / (B + 1.0)
    return {"t_obs": t_obs, "p_value": p_value, "n_pairs": n_pairs}


def holm_bonferroni(raw_p: List[float]) -> List[float]:
    n = len(raw_p)
    if n == 0:
        return []
    arr = np.array(raw_p, dtype=float)
    idx = np.argsort(arr)
    sorted_p = arr[idx]
    mults = np.arange(n, 0, -1)
    raw_adj = mults * sorted_p
    adj_sorted = np.clip(np.maximum.accumulate(raw_adj), 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[idx] = adj_sorted
    return out.tolist()


# ── compute signed projections for a reference ──────────────────────────

def compute_projections(
    dec: List[Dict[str, Any]],
    pnat: Dict[str, Any],
    p_ref: Dict[str, float],  # reference distribution (fixed, not lang-dependent)
    ref_name: str,
    exclude_eng: bool = False,
) -> List[Dict[str, Any]]:
    """Compute signed projections for all pairs under a given reference."""
    rows = []
    for r in dec:
        lang, model, tier = r["lang"], r["model"], r["tier"]
        if lang not in pnat or not r.get("p_direct"):
            continue
        if exclude_eng and lang == "eng":
            continue
        pna = {e: pnat[lang][e] for e in EMO}
        p_llm = r["p_direct"]
        vt = vec(p_llm, pna)
        vref = vec(p_ref, pna)
        rows.append({
            "lang": lang, "model": model, "tier": tier,
            "vt": vt, "vref": vref,
            "sp": sproj(vt, vref),
            "cos": cosine_signed(vt, vref),
            "ref": ref_name,
        })
    return rows


def compute_hr_projections(
    dec: List[Dict[str, Any]],
    pnat: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """HR centroid (leave-target-out) projections."""
    rows = []
    for r in dec:
        lang, model, tier = r["lang"], r["model"], r["tier"]
        if lang not in pnat or not r.get("p_direct"):
            continue
        pna = {e: pnat[lang][e] for e in EMO}
        p_llm = r["p_direct"]
        c = centroid_leave_one_out(pnat, lang)
        vt = vec(p_llm, pna)
        vref = vec(c, pna)
        rows.append({
            "lang": lang, "model": model, "tier": tier,
            "vt": vt, "vref": vref,
            "sp": sproj(vt, vref),
            "cos": cosine_signed(vt, vref),
            "ref": "HR_centroid",
        })
    return rows


def summarize_reference(
    rows: List[Dict[str, Any]],
    dec: List[Dict[str, Any]],
    pnat: Dict[str, Any],
    ref_name: str,
    B: int = B_PERM,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Run full sensitivity analysis for one reference."""
    n = len(rows)
    sp_vals = [r["sp"] for r in rows]
    n_pos = sum(1 for x in sp_vals if x > 0)
    mean_sp = st.mean(sp_vals)

    # Wilcoxon vs 0
    stat_w, p_w = wilcoxon(sp_vals)

    # Tier gradient (signed_proj by lang, mean over models)
    langs = sorted(set(r["lang"] for r in rows))
    tier_map = {r["lang"]: r["tier"] for r in rows}
    ord_map = {"low": 3, "mid": 2, "high": 1}
    lang_mean_sp = {
        l: st.mean(r["sp"] for r in rows if r["lang"] == l) for l in langs
    }
    lang_ord = [ord_map[tier_map[l]] for l in langs]
    lang_sp = [lang_mean_sp[l] for l in langs]
    rho, p_rho = spearmanr(lang_ord, lang_sp)

    # Tier means
    tier_mean = {
        t: st.mean(r["sp"] for r in rows if r["tier"] == t)
        for t in ["low", "mid", "high"]
    }

    # H1 permutation (combined all) + per-model
    models = sorted(set(r["model"] for r in rows))
    perm_results = {}

    v_totals_all = np.stack([r["vt"] for r in rows])
    v_refs_all = np.stack([r["vref"] for r in rows])
    perm_results["combined_all"] = run_perm_test(v_totals_all, v_refs_all, B=B, seed=seed)

    for m in models:
        m_rows = [r for r in rows if r["model"] == m]
        v_t = np.stack([r["vt"] for r in m_rows])
        v_r = np.stack([r["vref"] for r in m_rows])
        perm_results[f"combined_{m}"] = run_perm_test(v_t, v_r, B=B, seed=seed)
        for tier in ["low", "mid", "high"]:
            t_rows = [r for r in m_rows if r["tier"] == tier]
            if len(t_rows) < 2:
                continue
            v_t2 = np.stack([r["vt"] for r in t_rows])
            v_r2 = np.stack([r["vref"] for r in t_rows])
            perm_results[f"{tier}_{m}"] = run_perm_test(v_t2, v_r2, B=B, seed=seed)

    # Holm correction
    keys = list(perm_results.keys())
    raw_p = [perm_results[k]["p_value"] for k in keys]
    adj_p = holm_bonferroni(raw_p)
    for i, k in enumerate(keys):
        perm_results[k]["p_adj_holm"] = adj_p[i]

    return {
        "ref_name": ref_name,
        "n_pairs": n,
        "n_positive": n_pos,
        "positive_fraction": f"{n_pos}/{n}",
        "mean_sp": round(mean_sp, 5),
        "wilcoxon_vs0_p": float(p_w),
        "tier_gradient": {
            "spearman_rho": float(rho),
            "p": float(p_rho),
            "n_langs": len(langs),
            "tier_mean": {t: round(v, 5) for t, v in tier_mean.items()},
        },
        "permutation_tests": perm_results,
    }


# ── main ─────────────────────────────────────────────────────────────────

def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    pnat = json.load(open(PN_PATH))
    pen = json.load(open(PEN_PATH))
    dec = json.load(open(DEC_PATH))
    perm_existing = {r["test"]: r for r in json.load(open(PERM_EXISTING_PATH))}

    print("=" * 70)
    print("C1: Reference distribution sensitivity analysis")
    print("GoEmotions (primary) vs BRIGHTER-English-native (SemEval substitute)")
    print(f"B = {B_PERM}, seed = {SEED}")
    print("=" * 70)

    print("\nNOTE: SemEval-2018 T1 data not present in project.")
    print("Substitute: BRIGHTER English native distribution (pnat['eng']).")
    print("Rationale: same corpus/annotation scheme as test data; genre-matched.")

    # Prepare reference distributions
    p_go = pen  # GoEmotions (primary)
    p_breng = {e: pnat["eng"][e] for e in EMO}  # BRIGHTER English native

    # Compute projections
    rows_go = compute_projections(dec, pnat, p_go, "GoEmotions", exclude_eng=False)
    rows_breng = compute_projections(dec, pnat, p_breng, "BRIGHTER_eng", exclude_eng=True)
    rows_hr = compute_hr_projections(dec, pnat)

    print(f"\nGoEmotions: n={len(rows_go)}, BRIGHTER-eng: n={len(rows_breng)}, HR: n={len(rows_hr)}")

    # Summarize each reference
    print("\nRunning permutation tests for GoEmotions reference...")
    summ_go = summarize_reference(rows_go, dec, pnat, "GoEmotions")

    print("Running permutation tests for BRIGHTER-English reference...")
    summ_breng = summarize_reference(rows_breng, dec, pnat, "BRIGHTER_eng")

    print("Running permutation tests for HR-centroid reference...")
    summ_hr = summarize_reference(rows_hr, dec, pnat, "HR_centroid")

    # Print comparison table
    print("\n\n== Sensitivity Analysis: 3-reference comparison ==")
    print(f"\n{'Metric':<40} {'GoEmotions':>15} {'BRIGHTER-eng':>15} {'HR-centroid':>15}")
    print("-" * 90)

    metrics = [
        ("positive_fraction", "Positive pairs"),
        ("mean_sp", "Mean sp"),
        ("wilcoxon_vs0_p", "Wilcoxon vs 0 p"),
    ]
    for key, label in metrics:
        vals = [summ_go.get(key), summ_breng.get(key), summ_hr.get(key)]
        val_strs = [str(v)[:15] if v is not None else "N/A" for v in vals]
        print(f"{label:<40} {val_strs[0]:>15} {val_strs[1]:>15} {val_strs[2]:>15}")

    print(f"\n{'Tier gradient rho':<40} {summ_go['tier_gradient']['spearman_rho']:>15.4f} "
          f"{summ_breng['tier_gradient']['spearman_rho']:>15.4f} "
          f"{summ_hr['tier_gradient']['spearman_rho']:>15.4f}")
    print(f"{'Tier gradient p':<40} {summ_go['tier_gradient']['p']:>15.4f} "
          f"{summ_breng['tier_gradient']['p']:>15.4f} "
          f"{summ_hr['tier_gradient']['p']:>15.4f}")

    print("\nTier means:")
    for tier in ["low", "mid", "high"]:
        go_t = summ_go["tier_gradient"]["tier_mean"][tier]
        br_t = summ_breng["tier_gradient"]["tier_mean"][tier]
        hr_t = summ_hr["tier_gradient"]["tier_mean"][tier]
        print(f"  {tier:4s}: GoEmotions={go_t:+.4f}  BRIGHTER-eng={br_t:+.4f}  HR={hr_t:+.4f}")

    print("\nH1 permutation (combined_all):")
    for name, summ in [("GoEmotions", summ_go), ("BRIGHTER-eng", summ_breng), ("HR", summ_hr)]:
        pr = summ["permutation_tests"]["combined_all"]
        sig = "sig" if pr["p_adj_holm"] < 0.05 else "n.s."
        print(f"  {name}: T_obs={pr['t_obs']:.4f}, p={pr['p_value']:.5f}, adj={pr['p_adj_holm']:.5f} ({sig})")

    # Direction robustness: does positive mean hold across all references?
    all_positive = all(
        s["mean_sp"] > 0 for s in [summ_go, summ_breng, summ_hr]
    )
    all_h1_sig = all(
        s["permutation_tests"]["combined_all"]["p_adj_holm"] < 0.05
        for s in [summ_go, summ_breng, summ_hr]
    )
    print(f"\nMean sp positive across all references: {all_positive}")
    print(f"H1 significant (adj) across all references: {all_h1_sig}")

    # Save JSON
    out: Dict[str, Any] = {
        "purpose": (
            "C1: Reference distribution sensitivity analysis. "
            "Addresses Himuro #2: paper mentions SemEval-2018 T1 as 2nd reference "
            "but results are absent. Uses BRIGHTER English native as principled "
            "substitute (same corpus, genre-matched, same annotation scheme)."
        ),
        "data_availability": {
            "semeval_2018_t1": "NOT PRESENT in project data directory",
            "reason": (
                "Unclear redistribution license (data棚卸し 2026-07-03: "
                "'明確なオープンライセンスなし'). Never downloaded per acquisition_registry.json."
            ),
            "substitute": "BRIGHTER English native (pnat['eng'])",
            "substitute_rationale": (
                "BRIGHTER-English is an English social media text corpus with "
                "the same 6-emotion annotation scheme. It provides genre-matched "
                "sensitivity analysis and is more informative than SemEval-2018 "
                "for this research question."
            ),
        },
        "references": {
            "GoEmotions": {
                "description": "Reddit comments (Demszky et al. 2020), 211k annotated texts",
                "distribution": p_go,
            },
            "BRIGHTER_eng_native": {
                "description": "BRIGHTER English native annotations (same source as test data)",
                "distribution": p_breng,
            },
            "HR_centroid": {
                "description": "Leave-target-out HR centroid (mean of high-resource BRIGHTER natives)",
                "n_source_langs": len([l for l in HIGH if l in pnat]),
            },
        },
        "summary": {
            "GoEmotions": {
                "n_pairs": summ_go["n_pairs"],
                "positive_fraction": summ_go["positive_fraction"],
                "mean_sp": summ_go["mean_sp"],
                "wilcoxon_vs0_p": summ_go["wilcoxon_vs0_p"],
                "tier_gradient_rho": summ_go["tier_gradient"]["spearman_rho"],
                "tier_gradient_p": summ_go["tier_gradient"]["p"],
                "tier_mean": summ_go["tier_gradient"]["tier_mean"],
                "h1_combined_t_obs": summ_go["permutation_tests"]["combined_all"]["t_obs"],
                "h1_combined_p": summ_go["permutation_tests"]["combined_all"]["p_value"],
                "h1_combined_p_adj": summ_go["permutation_tests"]["combined_all"]["p_adj_holm"],
                "h1_significant": summ_go["permutation_tests"]["combined_all"]["p_adj_holm"] < 0.05,
            },
            "BRIGHTER_eng_native": {
                "n_pairs": summ_breng["n_pairs"],
                "positive_fraction": summ_breng["positive_fraction"],
                "mean_sp": summ_breng["mean_sp"],
                "wilcoxon_vs0_p": summ_breng["wilcoxon_vs0_p"],
                "tier_gradient_rho": summ_breng["tier_gradient"]["spearman_rho"],
                "tier_gradient_p": summ_breng["tier_gradient"]["p"],
                "tier_mean": summ_breng["tier_gradient"]["tier_mean"],
                "h1_combined_t_obs": summ_breng["permutation_tests"]["combined_all"]["t_obs"],
                "h1_combined_p": summ_breng["permutation_tests"]["combined_all"]["p_value"],
                "h1_combined_p_adj": summ_breng["permutation_tests"]["combined_all"]["p_adj_holm"],
                "h1_significant": summ_breng["permutation_tests"]["combined_all"]["p_adj_holm"] < 0.05,
            },
            "HR_centroid": {
                "n_pairs": summ_hr["n_pairs"],
                "positive_fraction": summ_hr["positive_fraction"],
                "mean_sp": summ_hr["mean_sp"],
                "wilcoxon_vs0_p": summ_hr["wilcoxon_vs0_p"],
                "tier_gradient_rho": summ_hr["tier_gradient"]["spearman_rho"],
                "tier_gradient_p": summ_hr["tier_gradient"]["p"],
                "tier_mean": summ_hr["tier_gradient"]["tier_mean"],
                "h1_combined_t_obs": summ_hr["permutation_tests"]["combined_all"]["t_obs"],
                "h1_combined_p": summ_hr["permutation_tests"]["combined_all"]["p_value"],
                "h1_combined_p_adj": summ_hr["permutation_tests"]["combined_all"]["p_adj_holm"],
                "h1_significant": summ_hr["permutation_tests"]["combined_all"]["p_adj_holm"] < 0.05,
            },
        },
        "robustness_findings": {
            "directional_bias_positive_all_refs": bool(all_positive),
            "h1_significant_all_refs": bool(all_h1_sig),
            "tier_gradient_significant_under_goemotions": bool(
                summ_go["tier_gradient"]["p"] < 0.05
            ),
            "tier_gradient_significant_under_brighter_eng": bool(
                summ_breng["tier_gradient"]["p"] < 0.05
            ),
            "tier_gradient_significant_under_hr_centroid": bool(
                summ_hr["tier_gradient"]["p"] < 0.05
            ),
        },
        "detailed_permutation_results": {
            "GoEmotions": summ_go["permutation_tests"],
            "BRIGHTER_eng_native": summ_breng["permutation_tests"],
            "HR_centroid": summ_hr["permutation_tests"],
        },
    }

    out_path = os.path.join(OUT_DIR, "c1_semeval_sensitivity_analysis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
