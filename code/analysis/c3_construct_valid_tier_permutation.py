#!/usr/bin/env python3
"""C3: Tier-stratified permutation test under construct-valid (HR centroid) reference.

Reviewer Tsuji W5: the tier-gradient permutation tests reported in the paper were
run under GoEmotions (Reddit, genre-confounded) reference only. This script
re-runs the same tier-stratified permutation protocol using the construct-valid
(leave-target-out BRIGHTER high-resource centroid) reference and produces a
paired comparison table of both references.

Protocol (same as original):
  T_obs = mean_{l,m in tier} cos(v_total(l,m), v_ref(l))
  Null: replace v_total with random unit vectors on S^5
  B = 10,000, seed = 42 (per protocol)
  Holm-Bonferroni across tests within each reference family

No GPU. Pure post-hoc analysis.
Seed: 42 (permutation), consistent with permutation_test.py protocol.
"""
from __future__ import annotations

import json
import math
import os
import statistics as st
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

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
PYTHON_PATH = f"{ROOT}/LLMアノテータの支配言語バイアス監査_IPM特別号B/実験/python"
# Add paper_b module to path for permutation utilities
sys.path.insert(0, f"{ROOT}/python/paper_b")

EMO = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
HIGH = ["chn", "deu", "eng", "esp", "ptbr", "rus", "swe"]
B_PERM = 10_000
SEED = 42

# ── vector utilities ──────────────────────────────────────────────────────

def vec(a: Dict[str, float], b: Dict[str, float]) -> np.ndarray:
    """a - b over EMO dimensions."""
    return np.array([a[e] - b[e] for e in EMO])


def cosine_signed(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-15 or nv < 1e-15:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def centroid_leave_one_out(pnat: Dict[str, Dict[str, float]], target_lang: str) -> np.ndarray:
    """HR centroid with leave-target-out (same as construct_valid_leakage.py)."""
    hr_src = [l for l in HIGH if l != target_lang and l in pnat]
    c = {e: st.mean(pnat[l][e] for l in hr_src) for e in EMO}
    return np.array([c[e] for e in EMO])


# ── permutation test ──────────────────────────────────────────────────────

def run_permutation_test(
    v_totals: np.ndarray,
    v_refs: np.ndarray,
    B: int = B_PERM,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Rotation-null permutation test.

    T_obs = mean cos(v_total_i, v_ref_i)
    H0: each v_total drawn from uniform distribution on S^5.
    p = (#{T_perm >= T_obs} + 1) / (B + 1), one-sided.
    """
    n_pairs, dim = v_totals.shape
    t_obs = float(np.mean([cosine_signed(v_totals[i], v_refs[i]) for i in range(n_pairs)]))

    # Pre-normalise v_ref for dot-product shortcut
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
    """Holm-Bonferroni correction. Returns adjusted p-values in original order."""
    n = len(raw_p)
    if n == 0:
        return []
    arr = np.array(raw_p, dtype=float)
    idx = np.argsort(arr)
    sorted_p = arr[idx]
    multipliers = np.arange(n, 0, -1)
    raw_adj = multipliers * sorted_p
    adj_sorted = np.maximum.accumulate(raw_adj)
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[idx] = adj_sorted
    return out.tolist()


# ── main ─────────────────────────────────────────────────────────────────

def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    pnat = json.load(open(PN_PATH))
    pen = json.load(open(PEN_PATH))
    dec = json.load(open(DEC_PATH))

    # Load existing GoEmotions permutation results for comparison
    perm_go = {r["test"]: r for r in json.load(open(PERM_EXISTING_PATH))}

    print("=" * 70)
    print("C3: Tier-stratified permutation — construct-valid (HR centroid) reference")
    print(f"B = {B_PERM}, seed = {SEED}")
    print("=" * 70)

    # Build pair data for both references
    pairs: List[Dict[str, Any]] = []
    for r in dec:
        lang, model, tier = r["lang"], r["model"], r["tier"]
        if lang not in pnat or not r.get("p_direct"):
            continue
        pna_arr = np.array([pnat[lang][e] for e in EMO])
        p_llm_arr = np.array([r["p_direct"][e] for e in EMO])
        p_en_arr = np.array([pen[e] for e in EMO])
        v_total = p_llm_arr - pna_arr                     # divergence vector
        v_ref_go = p_en_arr - pna_arr                     # GoEmotions reference
        v_ref_hr = centroid_leave_one_out(pnat, lang) - pna_arr  # HR centroid ref
        pairs.append({
            "lang": lang, "model": model, "tier": tier,
            "v_total": v_total, "v_ref_go": v_ref_go, "v_ref_hr": v_ref_hr,
        })

    models = sorted(set(p["model"] for p in pairs))
    tiers = ["low", "mid", "high"]
    all_tiers_label = "all_23"

    # Tests to run: (test_name, model_filter, tier_filter)
    test_specs: List[Tuple[str, Optional[str], Optional[str]]] = []
    test_specs.append(("combined_all", None, None))
    for m in models:
        test_specs.append((f"combined_{m}", m, None))
        for t in tiers:
            test_specs.append((f"{t}_{m}", m, t))

    # Run permutation for both references
    results_go: List[Dict[str, Any]] = []
    results_hr: List[Dict[str, Any]] = []

    for test_name, model_filter, tier_filter in test_specs:
        subset = [
            p for p in pairs
            if (model_filter is None or p["model"] == model_filter)
            and (tier_filter is None or p["tier"] == tier_filter)
        ]
        if len(subset) < 2:
            continue

        v_totals = np.stack([p["v_total"] for p in subset])
        v_refs_go = np.stack([p["v_ref_go"] for p in subset])
        v_refs_hr = np.stack([p["v_ref_hr"] for p in subset])

        lang_label = tier_filter if tier_filter else all_tiers_label
        model_label = model_filter if model_filter else "all"

        r_go = run_permutation_test(v_totals, v_refs_go)
        r_hr = run_permutation_test(v_totals, v_refs_hr)

        results_go.append({
            "test": test_name, "model": model_label, "lang": lang_label,
            **r_go
        })
        results_hr.append({
            "test": test_name, "model": model_label, "lang": lang_label,
            **r_hr
        })

    # Apply Holm-Bonferroni within each reference family
    go_pvals = [r["p_value"] for r in results_go]
    hr_pvals = [r["p_value"] for r in results_hr]
    go_adj = holm_bonferroni(go_pvals)
    hr_adj = holm_bonferroni(hr_pvals)
    for i, r in enumerate(results_go):
        r["p_adj_holm"] = go_adj[i]
    for i, r in enumerate(results_hr):
        r["p_adj_holm"] = hr_adj[i]

    # Print comparison table (tier-stratified focus)
    print("\nTier-stratified permutation: GoEmotions vs HR-centroid reference")
    print(f"{'Test':<35} {'T_obs_GO':>10} {'p_GO':>10} {'adj_GO':>10} | {'T_obs_HR':>10} {'p_HR':>10} {'adj_HR':>10}")
    print("-" * 100)
    go_by_test = {r["test"]: r for r in results_go}
    hr_by_test = {r["test"]: r for r in results_hr}
    for test_name, _, _ in test_specs:
        if test_name not in go_by_test:
            continue
        rg = go_by_test[test_name]
        rh = hr_by_test.get(test_name, {})
        sig_go = "*" if rg.get("p_adj_holm", 1) < 0.05 else " "
        sig_hr = "*" if rh.get("p_adj_holm", 1) < 0.05 else " "
        print(
            f"{test_name:<35} {rg['t_obs']:>10.4f} {rg['p_value']:>10.5f} {rg.get('p_adj_holm',1):>9.5f}{sig_go} | "
            f"{rh.get('t_obs',0):>10.4f} {rh.get('p_value',1):>10.5f} {rh.get('p_adj_holm',1):>9.5f}{sig_hr}"
        )

    # Summary: tier-gradient pattern comparison
    print("\n\nTier-gradient pattern comparison (key claim):")
    print(f"{'Tier/Model':<35} {'p_GO':>10} {'sig_GO':>7} | {'p_HR':>10} {'sig_HR':>7} | Change")
    print("-" * 80)

    key_tests = ["combined_all"] + [f"{t}_{m}" for m in models for t in tiers]
    for test_name in key_tests:
        if test_name not in go_by_test or test_name not in hr_by_test:
            continue
        rg = go_by_test[test_name]
        rh = hr_by_test[test_name]
        sig_go = "sig" if rg.get("p_adj_holm", 1) < 0.05 else "n.s."
        sig_hr = "sig" if rh.get("p_adj_holm", 1) < 0.05 else "n.s."
        change = "stable" if sig_go == sig_hr else f"{sig_go}→{sig_hr}"
        print(
            f"{test_name:<35} {rg['p_value']:>10.5f} {sig_go:>7} | "
            f"{rh['p_value']:>10.5f} {sig_hr:>7} | {change}"
        )

    # Construct comparison pairs table for JSON output
    paired_table = []
    for test_name, _, _ in test_specs:
        if test_name not in go_by_test or test_name not in hr_by_test:
            continue
        rg = go_by_test[test_name]
        rh = hr_by_test[test_name]
        paired_table.append({
            "test": test_name,
            "model": rg["model"],
            "tier": rg["lang"],
            "n_pairs": rg["n_pairs"],
            "goemotions": {
                "t_obs": rg["t_obs"],
                "p_value": rg["p_value"],
                "p_adj_holm": rg.get("p_adj_holm"),
                "significant_adj": rg.get("p_adj_holm", 1) < 0.05,
            },
            "construct_valid": {
                "t_obs": rh["t_obs"],
                "p_value": rh["p_value"],
                "p_adj_holm": rh.get("p_adj_holm"),
                "significant_adj": rh.get("p_adj_holm", 1) < 0.05,
            },
            "significance_change": (
                "stable_sig" if (rg.get("p_adj_holm", 1) < 0.05 and rh.get("p_adj_holm", 1) < 0.05)
                else "stable_ns" if (rg.get("p_adj_holm", 1) >= 0.05 and rh.get("p_adj_holm", 1) >= 0.05)
                else "go_only" if (rg.get("p_adj_holm", 1) < 0.05 and rh.get("p_adj_holm", 1) >= 0.05)
                else "hr_only"
            ),
        })

    # Key finding: low-tier pattern
    low_tier_results = [r for r in paired_table if r["tier"] == "low"]
    low_go_sig = all(r["goemotions"]["significant_adj"] for r in low_tier_results)
    low_hr_sig = all(r["construct_valid"]["significant_adj"] for r in low_tier_results)
    high_tier_results = [r for r in paired_table if r["tier"] == "high"]
    high_go_sig_any = any(r["goemotions"]["significant_adj"] for r in high_tier_results)
    high_hr_sig_any = any(r["construct_valid"]["significant_adj"] for r in high_tier_results)

    print(f"\n\nKey finding summary:")
    print(f"  Low-tier: all models significant under GoEmotions: {low_go_sig}")
    print(f"  Low-tier: all models significant under HR centroid: {low_hr_sig}")
    print(f"  High-tier: any model significant under GoEmotions: {high_go_sig_any}")
    print(f"  High-tier: any model significant under HR centroid: {high_hr_sig_any}")

    # Save output JSON
    out = {
        "purpose": (
            "C3: Tier-stratified permutation test under construct-valid "
            "(HR centroid) reference, paired with GoEmotions reference results. "
            "Addresses Tsuji W5: tier-gradient permutation was only run under "
            "GoEmotions reference in the original paper."
        ),
        "protocol": {
            "n_permutations": B_PERM,
            "seed": SEED,
            "null_model": "random unit vectors on S^5 (rotation null, same as original)",
            "t_obs_definition": "mean cos(v_total(l,m), v_ref(l)) over pairs in subset",
            "correction": "Holm-Bonferroni within each reference family",
            "references": {
                "goemotions": "p_en_ref.json (GoEmotions Reddit corpus, genre-confounded)",
                "construct_valid": (
                    "leave-target-out BRIGHTER high-resource centroid "
                    "(same source as test corpus, genre-matched)"
                ),
            },
        },
        "key_findings": {
            "low_tier_all_sig_under_goemotions": low_go_sig,
            "low_tier_all_sig_under_hr_centroid": low_hr_sig,
            "high_tier_any_sig_under_goemotions": high_go_sig_any,
            "high_tier_any_sig_under_hr_centroid": high_hr_sig_any,
            "interpretation": (
                "The low-vs-high dichotomy (low-resource: significant across all models; "
                "high-resource: non-significant or weakly significant) should be "
                "assessed from the paired table. The tier-gradient pattern (low > mid > high) "
                "was found non-significant under HR centroid (rho=0.351, p=0.101) "
                "in construct_valid_leakage.json."
            ),
        },
        "paired_table": paired_table,
    }
    out_path = os.path.join(OUT_DIR, "c3_construct_valid_tier_permutation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
