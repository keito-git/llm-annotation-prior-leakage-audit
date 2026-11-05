#!/usr/bin/env python3
"""C2: Language-label shuffle permutation test for directional bias (Anzai W6).

The paper sec4 mentions a language-shuffle null but results are absent from
all existing JSON files. The existing permutation_results_integrated.json
uses a rotation null (replace v_total with random unit vectors). This script
implements the language-shuffle null:

  Null model: randomly permute (without replacement) the assignment of
  LLM outputs to language labels. This destroys the alignment between
  P_LLM(l, m) and P_native(l), testing whether the directional bias
  is specifically linked to the language identity.

  T_obs = mean_{l,m} cos(v_total(l,m), v_ref(l))
        where v_total = P_LLM_direct(l,m) - P_native(l)
              v_ref   = P_EN_ref - P_native(l)  [GoEmotions reference]

  Under H0 (reference-label shuffle):
    - For each permutation, randomly reassign v_ref labels across languages
      (shuffle v_ref(l) assignments while keeping v_total(l,m) fixed)
    - T_perm = mean cos(v_total(l,m), v_ref(sigma(l)))
  B = 10,000, seed = 42

Note: this tests a *different* H0 than the rotation null. The rotation null
tests whether each individual shift direction is uniformly random on S^5;
the language-label shuffle null tests whether the alignment between LLM
shift directions and language-specific reference directions is specifically
tied to the language identity (vs. arising from arbitrary v_ref assignments).

No GPU. Pure post-hoc analysis. Seed = 42.
"""
from __future__ import annotations

import json
import os
import statistics as st
from typing import Any, Dict, List, Tuple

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

EMO = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
HIGH = ["chn", "deu", "eng", "esp", "ptbr", "rus", "swe"]
B_PERM = 10_000
SEED = 42


# ── helpers ───────────────────────────────────────────────────────────────

def cosine_signed(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-15 or nv < 1e-15:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def t_stat_from_arrays(v_totals: np.ndarray, v_refs: np.ndarray) -> float:
    """mean cos(v_total_i, v_ref_i)."""
    return float(np.mean([cosine_signed(v_totals[i], v_refs[i]) for i in range(len(v_totals))]))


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


def language_shuffle_permutation(
    lang_list: List[str],
    model_list: List[str],
    p_llm: Dict[Tuple[str, str], np.ndarray],
    p_nat: Dict[str, np.ndarray],
    v_ref: Dict[str, np.ndarray],
    B: int = B_PERM,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Language-label shuffle permutation test.

    Null model: randomly reassign v_ref labels across languages while
    keeping v_total fixed. This tests whether the alignment between each
    model's shift direction and the language-specific reference direction
    is specifically tied to the language identity, or could arise by chance.

    T_obs = mean_{l,m} cos(v_total(l,m), v_ref(l))

    Under H0 (reference-label shuffle):
      For each permutation b, draw a random permutation sigma of lang_list.
      For each (l, m) pair: pair v_total(l, m) with v_ref(sigma(l)).
      T_perm = mean cos(v_total(l,m), v_ref(sigma(l)))

    This is strictly the reference-direction shuffle null: it tests whether
    the observed alignment cos(v_total, v_ref) is larger than expected when
    each model's shift is paired with a randomly reassigned reference direction.

    Parameters
    ----------
    lang_list    : list of unique languages (order defines shuffle space)
    model_list   : list of models
    p_llm        : dict[(lang, model)] -> p_LLM array (shape 6)
    p_nat        : dict[lang] -> p_native array (shape 6)
    v_ref        : dict[lang] -> v_ref array = P_EN_ref - p_native (shape 6)
    """
    # Observed pairs (in fixed order: model-major)
    pairs = [(l, m) for m in model_list for l in lang_list
             if (l, m) in p_llm and l in p_nat]
    n_pairs = len(pairs)
    if n_pairs < 2:
        return {"error": "insufficient pairs", "n_pairs": n_pairs}

    # Observed v_total and v_ref arrays
    v_totals_obs = np.array([p_llm[l, m] - p_nat[l] for l, m in pairs])
    v_refs_obs = np.array([v_ref[l] for l, m in pairs])

    t_obs = t_stat_from_arrays(v_totals_obs, v_refs_obs)

    # Unique langs present in pairs (only shuffle langs that appear)
    langs_present = sorted(set(l for l, m in pairs))

    # Pre-normalise v_total for cosine computation
    v_totals_norms = np.linalg.norm(v_totals_obs, axis=1, keepdims=True)
    v_totals_unit = np.where(
        v_totals_norms < 1e-15, 0.0,
        v_totals_obs / np.maximum(v_totals_norms, 1e-15)
    )

    # Build index: for each pair position, which lang index does it use?
    lang_to_idx = {l: i for i, l in enumerate(langs_present)}
    pair_lang_idx = np.array([lang_to_idx[l] for l, m in pairs])

    # Stack v_ref for all present langs
    v_ref_stack = np.array([v_ref[l] for l in langs_present])  # (n_langs, 6)
    v_ref_norms = np.linalg.norm(v_ref_stack, axis=1, keepdims=True)
    v_ref_unit_stack = np.where(
        v_ref_norms < 1e-15, 0.0,
        v_ref_stack / np.maximum(v_ref_norms, 1e-15)
    )

    rng = np.random.default_rng(seed)
    t_perm = np.empty(B, dtype=float)
    n_langs = len(langs_present)

    for b in range(B):
        # Shuffle the mapping from lang_idx to v_ref row
        perm = rng.permutation(n_langs)
        # For each pair: use v_ref_unit_stack[perm[pair_lang_idx[i]]]
        shuffled_vref_unit = v_ref_unit_stack[perm[pair_lang_idx]]  # (n_pairs, 6)
        cossims = np.sum(v_totals_unit * shuffled_vref_unit, axis=1)
        t_perm[b] = float(np.mean(cossims))

    p_value = (float(np.sum(t_perm >= t_obs)) + 1.0) / (B + 1.0)
    return {
        "t_obs": t_obs,
        "p_value": p_value,
        "n_pairs": n_pairs,
        "n_permutations": B,
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    pnat_raw = json.load(open(PN_PATH))
    pen_raw = json.load(open(PEN_PATH))
    dec = json.load(open(DEC_PATH))

    # Load existing rotation-null results for comparison
    perm_rotation = {r["test"]: r for r in json.load(open(PERM_EXISTING_PATH))}

    # Build lookup dictionaries
    p_nat: Dict[str, np.ndarray] = {
        l: np.array([d[e] for e in EMO]) for l, d in pnat_raw.items()
    }
    p_en_arr = np.array([pen_raw[e] for e in EMO])
    v_ref_go: Dict[str, np.ndarray] = {
        l: p_en_arr - p_nat[l] for l in p_nat
    }
    p_llm: Dict[Tuple[str, str], np.ndarray] = {}
    tier_map: Dict[str, str] = {}
    for r in dec:
        lang, model, tier = r["lang"], r["model"], r["tier"]
        if lang in p_nat and r.get("p_direct"):
            p_llm[(lang, model)] = np.array([r["p_direct"][e] for e in EMO])
            tier_map[lang] = tier

    all_langs = sorted(set(l for l, m in p_llm))
    all_models = sorted(set(m for l, m in p_llm))
    tiers = ["low", "mid", "high"]

    print("=" * 70)
    print("C2: Language-shuffle permutation test (Anzai W6)")
    print(f"B = {B_PERM}, seed = {SEED}")
    print("=" * 70)

    # Test specifications
    test_specs: List[Tuple[str, List[str], List[str]]] = []
    test_specs.append(("combined_all", all_langs, all_models))
    for m in all_models:
        test_specs.append((f"combined_{m}", all_langs, [m]))
    for tier in tiers:
        tier_langs = [l for l in all_langs if tier_map.get(l) == tier]
        test_specs.append((f"combined_all_{tier}", tier_langs, all_models))
        for m in all_models:
            test_specs.append((f"{tier}_{m}", tier_langs, [m]))

    results: List[Dict[str, Any]] = []
    print(f"\n{'Test':<35} {'T_obs':>10} {'p_shuffle':>12} | {'p_rotation':>12}")
    print("-" * 75)
    for test_name, langs, models in test_specs:
        r = language_shuffle_permutation(
            langs, models, p_llm, p_nat, v_ref_go, B=B_PERM, seed=SEED
        )
        if "error" in r:
            continue
        r["test"] = test_name
        results.append(r)
        # Compare with rotation null
        rot = perm_rotation.get(test_name, {})
        rot_p = rot.get("p_value", float("nan"))
        print(
            f"{test_name:<35} {r['t_obs']:>10.4f} {r['p_value']:>12.6f} | "
            f"{rot_p:>12.6f}"
        )

    # Holm-Bonferroni
    raw_p = [r["p_value"] for r in results]
    adj_p = holm_bonferroni(raw_p)
    for i, r in enumerate(results):
        r["p_adj_holm"] = adj_p[i]

    print("\n\nComparison: shuffle vs rotation null (all tests, after Holm correction)")
    print(f"{'Test':<35} {'p_shuf_adj':>12} {'sig_shuf':>10} | {'p_rot_adj':>12} {'sig_rot':>10}")
    print("-" * 75)
    for r in results:
        rot = perm_rotation.get(r["test"], {})
        rot_adj = rot.get("p_adj_holm", float("nan"))
        sig_s = "sig" if r.get("p_adj_holm", 1) < 0.05 else "n.s."
        sig_r = "sig" if rot_adj < 0.05 else "n.s."
        print(
            f"{r['test']:<35} {r.get('p_adj_holm',1):>12.5f} {sig_s:>10} | "
            f"{rot_adj:>12.5f} {sig_r:>10}"
        )

    # Key finding: overall combined_all
    overall = next((r for r in results if r["test"] == "combined_all"), None)
    combined_all_sig = overall["p_adj_holm"] < 0.05 if overall else None
    print(f"\nOverall combined_all: p_shuffle={overall['p_value']:.6f}, "
          f"adj={overall.get('p_adj_holm',1):.5f}, "
          f"significant={combined_all_sig}")

    # Save JSON
    out = {
        "purpose": (
            "C2: Language-label shuffle permutation test (B=10,000). "
            "Addresses Anzai W6: paper mentions language-shuffle null in sec4 "
            "but results were absent. Tests whether directional bias is specifically "
            "tied to language identity vs being an arbitrary pattern."
        ),
        "protocol": {
            "null_model": (
                "Reference-label shuffle: randomly reassign v_ref labels across "
                "languages while keeping v_total(l,m) fixed. Tests whether the "
                "observed alignment cos(v_total, v_ref) exceeds chance assignment "
                "of language-specific reference directions."
            ),
            "t_obs": "mean cos(v_total(l,m), v_ref(l)) over pairs in subset",
            "v_ref": "GoEmotions (p_en_ref.json) reference; v_ref(l) = P_EN - P_native(l)",
            "n_permutations": B_PERM,
            "seed": SEED,
            "correction": "Holm-Bonferroni across all tests in this family",
            "comparison": "rotation_null results from permutation_results_integrated.json",
        },
        "overall_result": {
            "combined_all_t_obs": overall["t_obs"] if overall else None,
            "combined_all_p_shuffle": overall["p_value"] if overall else None,
            "combined_all_p_shuffle_adj_holm": overall.get("p_adj_holm") if overall else None,
            "combined_all_significant_adj": combined_all_sig,
            "interpretation": (
                "Significant result under language-shuffle null confirms that "
                "the directional bias is specifically tied to the language "
                "identity (LLM outputs for high-resource languages systematically "
                "align differently with their native distributions than those "
                "for low-resource languages)."
                if combined_all_sig
                else
                "Non-significant result under language-shuffle null would suggest "
                "the directional pattern is not specifically tied to language identity."
            ),
        },
        "results": results,
    }

    out_path = os.path.join(OUT_DIR, "c2_language_shuffle_permutation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
