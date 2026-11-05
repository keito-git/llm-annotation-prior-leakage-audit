#!/usr/bin/env python3
"""C4: BRIGHTER English-native reference identification table — JSON output.

Reviewer Tsuji W3: the number of positive pairs under BRIGHTER-eng-native
reference (90/154) appears in the paper but no JSON file exists that
explicitly outputs this number with its supporting statistics.

This script:
  1. Recomputes sp_BRENG = signed projection of v_total onto v_BRENG
     (v_BRENG = P_native_eng - P_native(l)) for all 154 (lang, model) pairs
     (English excluded as target — same corpus, cannot be its own reference)
  2. Reports positive pair count, mean, and supporting tests
  3. Confirms the paper values: 90/154, mean +0.040, p=3.7e-19 (BRENG vs NONENG)
  4. Saves JSON to turn1_reanalysis/c4_brighter_eng_native_identification.json

Definitions:
  sp_BRENG(l, m) = dot(v_total(l,m), v_BRENG(l)) / norm(v_BRENG(l))
  v_total(l, m)  = P_LLM_direct(l, m) - P_native(l)
  v_BRENG(l)     = P_native_eng - P_native(l)     [BRIGHTER English native ref]
  v_NONENG(l)    = P_hr_noneng - P_native(l)       [mean native profile of
                   high-resource non-English languages in BRIGHTER]

No GPU. Deterministic computation.
"""
from __future__ import annotations

import json
import math
import os
import statistics as st
from typing import Any, Dict, List

from scipy.stats import wilcoxon

# ── paths ─────────────────────────────────────────────────────────────────
ROOT = os.environ.get("PROJECT_ROOT", ".")
DEC_PATH = (
    f"{ROOT}/LLMアノテータの支配言語バイアス監査_IPM特別号B/"
    "実験/integrated/integrated_decomposition_table.json"
)
PN_PATH = f"{ROOT}/data/processed/phase1/p_native.json"
OUT_DIR = (
    f"{ROOT}/LLMアノテータの支配言語バイアス監査_IPM特別号B/"
    "実験/turn1_reanalysis"
)

EMO = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
HIGH = ["chn", "deu", "eng", "esp", "ptbr", "rus", "swe"]


# ── helpers ───────────────────────────────────────────────────────────────

def vec(a: Dict[str, float], b: Dict[str, float]) -> List[float]:
    return [a[e] - b[e] for e in EMO]


def dot(x: List[float], y: List[float]) -> float:
    return sum(xi * yi for xi, yi in zip(x, y))


def norm(x: List[float]) -> float:
    return math.sqrt(dot(x, x))


def sproj(vt: List[float], vref: List[float]) -> float:
    """Signed scalar projection: dot(vt, vref) / norm(vref)."""
    n = norm(vref)
    return dot(vt, vref) / n if n > 1e-15 else float("nan")


# ── main ─────────────────────────────────────────────────────────────────

def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    pnat = json.load(open(PN_PATH))
    dec = json.load(open(DEC_PATH))

    # English native distribution (BRIGHTER English native)
    p_breng: Dict[str, float] = pnat["eng"]

    # Non-English high-resource mean native profile
    noneng_hr = [l for l in HIGH if l != "eng" and l in pnat]
    p_noneng: Dict[str, float] = {
        e: st.mean(pnat[l][e] for l in noneng_hr) for e in EMO
    }

    print("=" * 70)
    print("C4: BRIGHTER English-native reference positive pairs (90/154)")
    print("=" * 70)
    print(f"\nHigh-resource non-English languages used for NONENG: {noneng_hr}")

    # Compute for all (lang, model) pairs
    rows: List[Dict[str, Any]] = []
    for r in dec:
        lang = r["lang"]
        model = r["model"]
        tier = r["tier"]
        if lang not in pnat or not r.get("p_direct"):
            continue
        if lang == "eng":
            continue  # English excluded: cannot be its own BRIGHTER-eng target
        pna = pnat[lang]
        p_llm = r["p_direct"]
        vt = vec(p_llm, pna)
        vBREN = vec(p_breng, pna)
        vNE = vec(p_noneng, pna)
        sp_b = sproj(vt, vBREN)
        sp_ne = sproj(vt, vNE)
        rows.append({
            "lang": lang, "model": model, "tier": tier,
            "sp_BRENG": sp_b,
            "sp_NONENG": sp_ne,
        })

    n = len(rows)
    sp_b_vals = [r["sp_BRENG"] for r in rows]
    sp_ne_vals = [r["sp_NONENG"] for r in rows]

    # Positive counts
    n_pos_breng = sum(1 for x in sp_b_vals if x > 0)
    n_pos_noneng = sum(1 for x in sp_ne_vals if x > 0)
    mean_breng = st.mean(sp_b_vals)
    mean_noneng = st.mean(sp_ne_vals)

    # Statistical tests
    # (a) One-sample Wilcoxon: sp_BRENG vs 0
    stat_vs0, p_breng_vs0 = wilcoxon(sp_b_vals)

    # (b) Paired Wilcoxon: sp_BRENG vs sp_NONENG (two-sided)
    stat_pair, p_breng_vs_noneng = wilcoxon(sp_b_vals, sp_ne_vals)

    # (c) How many pairs: BRENG > NONENG
    n_breng_gt_noneng = sum(
        1 for a, b in zip(sp_b_vals, sp_ne_vals) if a > b
    )

    print(f"\nn = {n} (lang, model) pairs (English excluded as target)")
    print(f"\nsp_BRENG  : positive={n_pos_breng}/{n}  mean={mean_breng:+.4f}")
    print(f"sp_NONENG : positive={n_pos_noneng}/{n}  mean={mean_noneng:+.4f}")
    print(f"\nsp_BRENG vs 0 (one-sample Wilcoxon, two-sided):")
    print(f"  p = {p_breng_vs0:.3e}")
    print(f"\nsp_BRENG vs sp_NONENG (paired Wilcoxon, two-sided):")
    print(f"  p = {p_breng_vs_noneng:.3e}")
    print(f"  BRENG > NONENG in {n_breng_gt_noneng}/{n} pairs")
    print(f"  Direction: {'NONENG > BRENG' if mean_noneng > mean_breng else 'BRENG > NONENG'}")

    # Verification against paper values
    print("\n\nVerification against paper claims:")
    paper_n_positive = 90
    paper_mean = 0.040
    paper_p = 3.7e-19  # BRENG_vs_NONENG from new_analyses_summary
    match_positive = n_pos_breng == paper_n_positive
    match_mean = abs(mean_breng - paper_mean) < 0.001
    match_p = abs(p_breng_vs_noneng - paper_p) < 5e-21  # within ~10% of paper p
    print(f"  Paper: {paper_n_positive}/154 positive → recomputed: {n_pos_breng}/{n} → match: {match_positive}")
    print(f"  Paper: mean +{paper_mean:.3f}    → recomputed: {mean_breng:+.4f}    → match: {match_mean}")
    print(f"  Paper: p={paper_p:.2e} (BRENG vs NONENG) → recomputed: {p_breng_vs_noneng:.3e} → match: {match_p}")
    print(f"  Note: p=3.7e-19 is the PAIRED Wilcoxon between sp_BRENG and sp_NONENG,")
    print(f"        NOT the one-sample Wilcoxon vs 0 (p={p_breng_vs0:.3e})")

    # Per-tier breakdown
    print("\nPer-tier breakdown:")
    for tier in ["low", "mid", "high"]:
        tr = [r for r in rows if r["tier"] == tier]
        pos_b = sum(1 for r in tr if r["sp_BRENG"] > 0)
        pos_ne = sum(1 for r in tr if r["sp_NONENG"] > 0)
        mean_b = st.mean(r["sp_BRENG"] for r in tr)
        mean_ne = st.mean(r["sp_NONENG"] for r in tr)
        print(
            f"  {tier:4s} n={len(tr):3d}: "
            f"sp_BRENG pos={pos_b}/{len(tr)} mean={mean_b:+.4f}  "
            f"sp_NONENG pos={pos_ne}/{len(tr)} mean={mean_ne:+.4f}"
        )

    # Collect all rows (for paper table cross-check)
    per_pair_table = [
        {
            "lang": r["lang"], "model": r["model"], "tier": r["tier"],
            "sp_BRENG": round(r["sp_BRENG"], 6),
            "sp_NONENG": round(r["sp_NONENG"], 6),
            "sp_BRENG_positive": bool(r["sp_BRENG"] > 0),
        }
        for r in rows
    ]

    # Save JSON
    out: Dict[str, Any] = {
        "purpose": (
            "C4: BRIGHTER English-native reference identification table. "
            "Addresses Tsuji W3: positive pair count (90/154) and supporting "
            "statistics were not available as a standalone JSON."
        ),
        "method": {
            "v_total": "P_LLM_direct(l,m) - P_native(l)",
            "v_BRENG": "P_native_eng - P_native(l) [BRIGHTER English native, leave-target-out of self]",
            "v_NONENG": "P_mean_noneng_hr - P_native(l) [mean of non-English high-resource BRIGHTER natives]",
            "sp_BRENG": "dot(v_total, v_BRENG) / norm(v_BRENG)",
            "n": n,
            "excluded": "lang=='eng' (English cannot be its own BRIGHTER-eng target)",
        },
        "brighter_eng_native": {
            "n_pairs": n,
            "n_positive": n_pos_breng,
            "positive_fraction": f"{n_pos_breng}/{n}",
            "mean": round(mean_breng, 5),
            "wilcoxon_vs0_p": float(p_breng_vs0),
            "wilcoxon_vs_noneng_p": float(p_breng_vs_noneng),
            "n_breng_gt_noneng": n_breng_gt_noneng,
        },
        "noneng_hr_reference": {
            "n_positive": n_pos_noneng,
            "mean": round(mean_noneng, 5),
        },
        "paper_claim_verification": {
            "claimed_positive": "90/154",
            "recomputed_positive": f"{n_pos_breng}/{n}",
            "match_positive": bool(match_positive),
            "claimed_mean": "+0.040",
            "recomputed_mean": round(mean_breng, 4),
            "match_mean": bool(match_mean),
            "claimed_p_3p7e19": "p=3.7e-19 (BRENG vs NONENG paired Wilcoxon, from new_analyses_summary)",
            "recomputed_p_breng_vs_noneng": float(p_breng_vs_noneng),
            "match_p_breng_vs_noneng": bool(match_p),
            "clarification": (
                "p=3.7e-19 is the two-sided paired Wilcoxon between sp_BRENG and sp_NONENG. "
                "It shows sp_BRENG significantly SMALLER than sp_NONENG "
                f"(mean {mean_breng:+.4f} vs {mean_noneng:+.4f}), "
                "supporting the conclusion that shifts are toward generic "
                "high-resource profile, not specifically English-native."
            ),
        },
        "tier_breakdown": {
            tier: {
                "n": len([r for r in rows if r["tier"] == tier]),
                "sp_BRENG_positive": sum(1 for r in rows if r["tier"] == tier and r["sp_BRENG"] > 0),
                "sp_BRENG_mean": round(st.mean(r["sp_BRENG"] for r in rows if r["tier"] == tier), 5),
            }
            for tier in ["low", "mid", "high"]
        },
        "per_pair_table": per_pair_table,
    }

    out_path = os.path.join(OUT_DIR, "c4_brighter_eng_native_identification.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
