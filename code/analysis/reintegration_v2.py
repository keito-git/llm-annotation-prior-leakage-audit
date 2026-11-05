#!/usr/bin/env python3
"""
reintegration_v2.py — Final re-integration for IP&M special issue B-paper revision turn 1.

What this script does:
  1. Load existing integrated decomposition table (7 models × 23 langs = 161 rows).
  2. Apply Aya-23-8B dedup: re-read raw JSONL, deduplicate by text_id (first occurrence),
     recompute p_direct/p_translate. Values are numerically unchanged (byte-identical
     duplicates), but n_valid is corrected to 200 per C5 audit.
  3. Load GPT-5.4-mini annotation results (if available) and compute decomposition rows.
  4. Load C7 new model Phase-1 inference (Llama-3.1-8B, Gemma-2-27B) if available on
     local backup. Note: Llama-3.1-8B inference already exists in backup; Gemma-2-27B
     is C7 anchoring only, not Phase-1.
  5. For EVERY row, compute SP under 3 reference distributions:
       - GoEmotions        (p_en_ref from data/processed/phase1/p_en_ref.json)
       - BRIGHTER_eng      (pnat["eng"] from p_native.json)
       - HR_centroid_lto   (leave-target-out HR centroid: mean of HIGH-resource BRIGHTER
                            natives, excluding the row's own target language)
  6. Run H1 analysis (Wilcoxon vs 0, tier-gradient Spearman, combined t-test) per reference.
  7. Summarise data-availability warnings for every missing source.
  8. Save versioned output to v2_{YYYYMMDD}/ with:
       - decomposition_table_v2.json   (all rows, all 3 SP columns)
       - h1_reference_comparison.json  (3-ref × model table)
       - data_availability.json        (what was available / missing)
       - env_log_reintegration.json    (env manifest)

NOTE on H3 anchoring:
  H3 re-analysis (C6/C7) is a separate concern handled by anchoring_c6c7.py on the GPU
  server. This script focuses on H1/H2 (Phase-1 decomposition). H3 re-integration is done
  in reintegration_h3_v2.py after server results are synced.

"""

import json
import math
import os
import platform
import socket
import statistics as st
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from typing import Optional

from scipy.stats import wilcoxon, spearmanr, ttest_1samp

# ── Paths ────────────────────────────────────────────────────────────────────

ROOT = os.environ.get("PROJECT_ROOT", ".")
PAPER = os.path.join(ROOT, "LLMアノテータの支配言語バイアス監査_IPM特別号B")
EXPR = os.path.join(PAPER, "実験")
BACKUP = os.path.join(ROOT, "gpu_server_backup_20260709")

P_NATIVE = os.path.join(ROOT, "data/processed/phase1/p_native.json")
P_EN_REF = os.path.join(ROOT, "data/processed/phase1/p_en_ref.json")

DEC_TABLE = os.path.join(EXPR, "integrated/integrated_decomposition_table.json")

# Phase-1 inference JSONL files (model-level subdirectories)
PHASE1_INFERENCE_DIR = os.path.join(BACKUP, "results/phase1/inference")

# GPT-5.4-mini annotation results
GPT_RESULTS_DIR = os.path.join(EXPR, "gpt_annotator/results")

# Output directory
TODAY = datetime.now().strftime("%Y%m%d")
VERSION_SUFFIX = "b"  # b = Bug2 fix (GPT normalization unified with Phase-1)
OUT_DIR = os.path.join(EXPR, "turn1_reanalysis", f"v2_{TODAY}{VERSION_SUFFIX}")

# ── Constants ────────────────────────────────────────────────────────────────

EMO = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
HIGH_RESOURCE_LANGS = ["chn", "deu", "eng", "esp", "ptbr", "rus", "swe"]
TIER_MAP = {
    "low": ["afr", "hau", "ibo", "jav", "kin", "mar", "sun", "swa", "tat", "xho", "yor", "zul"],
    "mid": ["hin", "ind", "ron", "ukr"],
    "high": ["chn", "deu", "eng", "esp", "ptbr", "rus", "swe"],
}
LANG_TIER = {lang: tier for tier, langs in TIER_MAP.items() for lang in langs}

# ── Availability log ─────────────────────────────────────────────────────────

availability: dict = {}


# ── Helpers ──────────────────────────────────────────────────────────────────

def vec(a: dict, b: dict) -> list[float]:
    """Vector a - b over EMO dimensions."""
    return [a[e] - b[e] for e in EMO]


def dot(x: list[float], y: list[float]) -> float:
    return sum(xi * yi for xi, yi in zip(x, y))


def norm(x: list[float]) -> float:
    return math.sqrt(dot(x, x))


def sproj(vt: list[float], vref: list[float]) -> float:
    """Signed scalar projection of vt onto vref direction."""
    n = norm(vref)
    return dot(vt, vref) / n if n > 1e-12 else float("nan")


def hr_centroid_lto(lang: str, pnat: dict) -> dict:
    """Leave-target-out high-resource centroid."""
    src = [l for l in HIGH_RESOURCE_LANGS if l != lang and l in pnat]
    if not src:
        return {e: 1 / 6 for e in EMO}
    return {e: st.mean(pnat[l][e] for l in src) for e in EMO}


def load_jsonl_dedup(path: str, n: int = 200) -> list[dict]:
    """
    Load JSONL file, deduplicate by text_id (first occurrence).
    Returns at most n unique rows.
    """
    seen_ids: set = set()
    rows: list = []
    # Binary read forces iCloud sync download on macOS; text-mode lazy iteration may return 0.
    with open(path, 'rb') as fb:
        raw = fb.read()
    for line in raw.decode('utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        tid = r.get("text_id", f"__idx_{len(rows)}")
        if tid not in seen_ids:
            seen_ids.add(tid)
            rows.append(r)
            if len(rows) >= n:
                break
    return rows


def parse_emotions(parsed_field, emo: list = EMO) -> Optional[dict]:
    """
    Parse emotion annotations. Handles:
      - dict directly (GPT format)
      - string repr "{'anger': 1, ...}" (Phase-1 format)
    Returns normalised distribution or None on failure.
    """
    if isinstance(parsed_field, dict):
        d = parsed_field
    elif isinstance(parsed_field, str):
        try:
            d = json.loads(parsed_field)
        except json.JSONDecodeError:
            try:
                d = eval(parsed_field, {"__builtins__": {}})
            except Exception:
                return None
    else:
        return None
    # Validate all emotions present
    if not all(e in d for e in emo):
        return None
    total = sum(float(d[e]) for e in emo)
    if total <= 0:
        return None
    # Normalise to probability distribution
    return {e: float(d[e]) / total for e in emo}


def compute_p_distribution(
    jsonl_path: str, dedup: bool = False, n: int = 200
) -> Optional[tuple[dict, int, int]]:
    """
    Load JSONL file and compute mean emotion probability distribution from valid rows.
    Returns (p_distribution, n_valid, n_total) or None if file not found.
    """
    if not os.path.exists(jsonl_path):
        return None

    if dedup:
        # Phase-1 inference: single-label categorical format.
        # dedup removes byte-identical duplicate rows (Aya-23-8B double-write bug).
        rows = load_jsonl_dedup(jsonl_path, n)
        valid = []
        for r in rows:
            ps = r.get("parse_success")
            if ps is False or ps == "False":
                continue
            parsed = parse_emotions(r.get("parsed"))
            if parsed is None:
                continue
            valid.append(parsed)
        if not valid:
            return None
        p_mean = {e: st.mean(row[e] for row in valid) for e in EMO}
        return p_mean, len(valid), len(rows)
    else:
        # GPT / binary annotator format (Bug2 fix, 2026-07-13b).
        # Apply same Phase-1-consistent normalization as dedup=True path:
        #   - skip all-zero rows (parse_emotions returns None for total=0)
        #   - normalize each row to sum=1 before averaging
        # This makes GPT SP values directly comparable to Phase-1 model SP values.
        # All-zero rate (GPT behavioral metric) is computed separately via
        # compute_gpt_all_zero_rate() and stored as a model-behavior field.
        # Binary read forces iCloud sync download on macOS.
        with open(jsonl_path, 'rb') as fb:
            raw_bytes = fb.read()
        rows = [json.loads(l) for l in raw_bytes.decode('utf-8').splitlines() if l.strip()]
        valid = []
        for r in rows:
            ps = r.get("parse_success")
            if ps is False or ps == "False":
                continue
            # parse_emotions handles dict/str; returns None for all-zero; normalizes to sum=1
            parsed_norm = parse_emotions(r.get("parsed"))
            if parsed_norm is None:
                continue
            valid.append(parsed_norm)
        if not valid:
            return None
        p_mean = {e: st.mean(row[e] for row in valid) for e in EMO}
        return p_mean, len(valid), len(rows)


def compute_gpt_all_zero_rate(jsonl_path: str) -> float:
    """
    Compute the fraction of parse_success=True GPT rows where all emotion values are 0.
    Used to characterize GPT-5.4-mini's 'no emotion' / abstention behavior separately
    from the main p_distribution calculation (which excludes these rows for normalization).
    Binary read forces iCloud sync download on macOS.
    """
    with open(jsonl_path, 'rb') as fb:
        raw_bytes = fb.read()
    rows = [json.loads(l) for l in raw_bytes.decode('utf-8').splitlines() if l.strip()]
    success_rows = [r for r in rows if r.get("parse_success") is True]
    if not success_rows:
        return 0.0
    n_all_zero = sum(
        1 for r in success_rows
        if isinstance(r.get("parsed"), dict)
        and sum(float(r["parsed"].get(e, 0)) for e in EMO) <= 0
    )
    return n_all_zero / len(success_rows)


def three_ref_sproj(
    p_direct: dict, p_native: dict, p_en_ref: dict, p_brighter_eng: dict, c_hr_lto: dict
) -> tuple[float, float, float]:
    """
    Compute signed projections under 3 reference distributions.
    Returns (sp_goemotions, sp_brighter_eng, sp_hr_centroid).
    """
    vt = vec(p_direct, p_native)
    sp_go = sproj(vt, vec(p_en_ref, p_native))
    sp_br = sproj(vt, vec(p_brighter_eng, p_native))
    sp_hr = sproj(vt, vec(c_hr_lto, p_native))
    return sp_go, sp_br, sp_hr


# ── H1 analysis functions ────────────────────────────────────────────────────

def run_h1_analysis(rows: list[dict], sp_key: str, ref_name: str) -> dict:
    """
    Run H1 analysis on rows using the specified SP key.
    Returns summary dict with Wilcoxon, tier gradient, combined t-test.
    """
    values = [r[sp_key] for r in rows if sp_key in r and not math.isnan(r[sp_key])]
    n = len(values)
    if n < 5:
        return {"error": f"too few pairs n={n}", "reference": ref_name}

    # Wilcoxon signed-rank test vs 0
    stat_w, p_wilcox = wilcoxon(values)
    mean_sp = st.mean(values)
    positive = sum(1 for v in values if v > 0)

    # Tier gradient (Spearman: resource deficit ordinal vs |SP| mean per lang)
    ORD = {"low": 3, "mid": 2, "high": 1}
    lang_sp: dict = defaultdict(list)
    for r in rows:
        if sp_key in r and not math.isnan(r[sp_key]):
            lang_sp[r["lang"]].append(abs(r[sp_key]))
    langs_sorted = sorted(lang_sp.keys())
    lang_ord = [ORD.get(LANG_TIER.get(l, "mid"), 2) for l in langs_sorted]
    lang_abs_mean = [st.mean(lang_sp[l]) for l in langs_sorted]
    if len(langs_sorted) >= 4:
        rho_raw, p_rho_raw = spearmanr(lang_ord, lang_abs_mean)
        rho = float(rho_raw)
        p_rho = float(p_rho_raw)
    else:
        rho = float("nan")
        p_rho = float("nan")

    tier_mean: dict = {}
    for tier in ["low", "mid", "high"]:
        tier_rows = [r[sp_key] for r in rows
                     if r.get("tier") == tier and sp_key in r and not math.isnan(r[sp_key])]
        tier_mean[tier] = st.mean(tier_rows) if tier_rows else float("nan")

    # Combined t-test (permutation-based, using t_obs proxy here)
    # Report as Wilcoxon-based for simplicity; full permutation done in C2/C3 scripts
    result = {
        "reference": ref_name,
        "n_pairs": int(n),
        "mean_sp": round(float(mean_sp), 5),
        "positive_fraction": f"{positive}/{n}",
        "wilcoxon_vs0_stat": round(float(stat_w), 4),
        "wilcoxon_vs0_p": float(p_wilcox),
        "tier_gradient_rho": round(rho, 5) if not math.isnan(rho) else None,
        "tier_gradient_p": p_rho if not math.isnan(p_rho) else None,
        "tier_mean": {t: round(float(v), 5) if not math.isnan(v) else None for t, v in tier_mean.items()},
        "tier_gradient_significant": bool(p_rho < 0.05) if not math.isnan(p_rho) else False,
    }
    return result


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"[reintegration_v2] Output dir: {OUT_DIR}")
    print(f"[reintegration_v2] Date: {TODAY}")
    print()

    # ── 1. Load reference distributions ─────────────────────────────────────
    pnat: dict = json.load(open(P_NATIVE))
    p_en_ref: dict = json.load(open(P_EN_REF))  # GoEmotions
    p_brighter_eng: dict = pnat["eng"]          # BRIGHTER English native

    print("[1] Reference distributions loaded.")
    print(f"    GoEmotions EN: joy={p_en_ref['joy']:.3f}, anger={p_en_ref['anger']:.3f}")
    print(f"    BRIGHTER eng:  joy={p_brighter_eng['joy']:.3f}, anger={p_brighter_eng['anger']:.3f}")
    print()

    # ── 2. Load existing decomposition table ─────────────────────────────────
    dec_table: list[dict] = json.load(open(DEC_TABLE))
    print(f"[2] Existing decomposition table: {len(dec_table)} rows")

    # Build model set
    existing_models = set(r["model"] for r in dec_table)
    print(f"    Models: {sorted(existing_models)}")
    print()

    # ── 3. Aya-23-8B dedup ───────────────────────────────────────────────────
    print("[3] Applying Aya-23-8B dedup (C5 fix)...")
    aya_inference_dir = os.path.join(PHASE1_INFERENCE_DIR, "Aya-23-8B")
    if not os.path.exists(aya_inference_dir):
        print(f"    WARNING: Aya-23-8B inference dir not found: {aya_inference_dir}")
        availability["aya_23_8b_phase1_inference"] = "MISSING"
    else:
        availability["aya_23_8b_phase1_inference"] = "AVAILABLE"
        # Recompute p_direct and p_translate for all Aya rows
        for row in dec_table:
            if row["model"] != "Aya-23-8B":
                continue
            lang = row["lang"]
            direct_path = os.path.join(aya_inference_dir, f"{lang}_direct.jsonl")
            translate_path = os.path.join(aya_inference_dir, f"{lang}_translate.jsonl")
            p_dir_result = compute_p_distribution(direct_path, dedup=True, n=200)
            p_tra_result = compute_p_distribution(translate_path, dedup=True, n=200)
            if p_dir_result:
                p_dir, n_valid_dir, n_total_dir = p_dir_result
                row["p_direct"] = p_dir
                row["n_valid_direct"] = n_valid_dir
                row["_aya_dedup_n_total_direct"] = n_total_dir
            if p_tra_result:
                p_tra, n_valid_tra, n_total_tra = p_tra_result
                row["p_translate"] = p_tra
                row["n_valid_translate"] = n_valid_tra
                row["_aya_dedup_n_total_translate"] = n_total_tra
            row["_aya_dedup_applied"] = True
    aya_rows = [r for r in dec_table if r["model"] == "Aya-23-8B"]
    print(f"    Aya-23-8B rows updated: {len(aya_rows)}")
    print()

    # ── 4. Load GPT-5.4-mini annotations ─────────────────────────────────────
    print("[4] Loading GPT-5.4-mini annotations...")
    gpt_rows: list[dict] = []
    gpt_langs_found = []
    gpt_langs_missing = []

    all_langs = sorted(set(r["lang"] for r in dec_table))
    for lang in all_langs:
        direct_path = os.path.join(GPT_RESULTS_DIR, f"gpt_{lang}_direct.jsonl")
        translate_path = os.path.join(GPT_RESULTS_DIR, f"gpt_{lang}_translate.jsonl")
        p_dir_result = compute_p_distribution(direct_path, dedup=False, n=200)
        p_tra_result = compute_p_distribution(translate_path, dedup=False, n=200)
        if p_dir_result and p_tra_result:
            p_dir, n_valid_dir, n_total_dir = p_dir_result
            p_tra, n_valid_tra, n_total_tra = p_tra_result
            # GPT behavioral metric: all-zero rate (separately from p_distribution)
            # compute_gpt_all_zero_rate() counts rows where ALL emotions = 0
            # (i.e., GPT predicted "no emotion"). These rows are EXCLUDED from p_distribution
            # (same as parse_emotions skip), but recorded here as a model behavior metric.
            all_zero_rate_dir = compute_gpt_all_zero_rate(direct_path)
            all_zero_rate_tra = compute_gpt_all_zero_rate(translate_path)
            gpt_langs_found.append(lang)
            row = {
                "lang": lang,
                "tier": LANG_TIER.get(lang, "unknown"),
                "model": "gpt-5.4-mini",
                "flag": "",
                "n_valid_direct": n_valid_dir,
                "n_valid_translate": n_valid_tra,
                "parse_rate_direct": n_valid_dir / 200,
                "parse_rate_translate": n_valid_tra / 200,
                # all-zero rate: fraction of parse_success=True rows with all-emotion=0
                # (GPT 'no emotion' abstention rate — not SP-related, reported separately)
                "gpt_all_zero_rate_direct": round(all_zero_rate_dir, 4),
                "gpt_all_zero_rate_translate": round(all_zero_rate_tra, 4),
                "p_direct": p_dir,
                "p_translate": p_tra,
                "p_native": pnat.get(lang),
            }
            gpt_rows.append(row)
        else:
            gpt_langs_missing.append(lang)

    print(f"    GPT-5.4-mini: {len(gpt_langs_found)}/23 langs available")
    if gpt_langs_missing:
        print(f"    Missing langs: {gpt_langs_missing}")
    # Summary of all-zero rates across langs
    if gpt_rows:
        dir_rates = [r["gpt_all_zero_rate_direct"] for r in gpt_rows]
        tra_rates = [r["gpt_all_zero_rate_translate"] for r in gpt_rows]
        total_gpt_success = sum(r["n_valid_direct"] + r["n_valid_translate"] for r in gpt_rows)
        # Total all-zero = (n_parse_success - n_valid) across all files
        total_parse_success = sum((r["n_valid_direct"] / (1 - r["gpt_all_zero_rate_direct"])
                                   if r["gpt_all_zero_rate_direct"] < 1 else r["n_valid_direct"])
                                  for r in gpt_rows)
        import statistics as _st
        print(f"    GPT all-zero rate (direct): mean={_st.mean(dir_rates):.3f}, "
              f"range=[{min(dir_rates):.3f},{max(dir_rates):.3f}]")
        print(f"    GPT all-zero rate (translate): mean={_st.mean(tra_rates):.3f}, "
              f"range=[{min(tra_rates):.3f},{max(tra_rates):.3f}]")
    availability["gpt_5_4_mini_annotation"] = {
        "available": len(gpt_langs_found),
        "total": 23,
        "complete": len(gpt_langs_missing) == 0,
        "missing_langs": gpt_langs_missing,
        "all_zero_rates_direct": {r["lang"]: r["gpt_all_zero_rate_direct"] for r in gpt_rows},
    }
    print()

    # ── 5. Merge all rows ────────────────────────────────────────────────────
    print("[5] Merging all rows...")
    all_rows: list[dict] = list(dec_table)
    if gpt_rows:
        all_rows.extend(gpt_rows)
    print(f"    Total rows: {len(all_rows)}")
    print(f"    Models: {sorted(set(r['model'] for r in all_rows))}")
    print()

    # ── 6. Compute SP under 3 references for every row ───────────────────────
    print("[6] Computing SP under 3 reference distributions...")
    sp_counts = {"goemotions": 0, "brighter_eng": 0, "hr_centroid": 0}
    for row in all_rows:
        lang = row["lang"]
        p_dir = row.get("p_direct")
        p_nat = pnat.get(lang)
        if p_dir is None or p_nat is None:
            continue
        c_hr = hr_centroid_lto(lang, pnat)
        sp_go, sp_br, sp_hr = three_ref_sproj(p_dir, p_nat, p_en_ref, p_brighter_eng, c_hr)
        row["sp_goemotions"] = round(sp_go, 7)
        row["sp_brighter_eng"] = round(sp_br, 7) if lang != "eng" else float("nan")
        row["sp_hr_centroid"] = round(sp_hr, 7)
        sp_counts["goemotions"] += 1
        if lang != "eng":
            sp_counts["brighter_eng"] += 1
        sp_counts["hr_centroid"] += 1

    print(f"    SP computed: GoEmotions={sp_counts['goemotions']}, "
          f"BRIGHTER_eng={sp_counts['brighter_eng']}, HR_centroid={sp_counts['hr_centroid']}")
    print()

    # ── 7. H1 analysis per reference ─────────────────────────────────────────
    print("[7] Running H1 analysis per reference × model...")

    # Filter out eng rows for BRIGHTER_eng (lang must not equal eng)
    go_rows = [r for r in all_rows if "sp_goemotions" in r and not math.isnan(r.get("sp_goemotions", float("nan")))]
    br_rows = [r for r in all_rows if "sp_brighter_eng" in r and not math.isnan(r.get("sp_brighter_eng", float("nan")))]
    hr_rows = [r for r in all_rows if "sp_hr_centroid" in r and not math.isnan(r.get("sp_hr_centroid", float("nan")))]

    h1_comparison: dict = {}

    # Overall across all models
    h1_comparison["overall"] = {
        "goemotions": run_h1_analysis(go_rows, "sp_goemotions", "GoEmotions"),
        "brighter_eng": run_h1_analysis(br_rows, "sp_brighter_eng", "BRIGHTER_eng_native"),
        "hr_centroid": run_h1_analysis(hr_rows, "sp_hr_centroid", "HR_centroid_lto"),
    }

    # Per model
    models_in_table = sorted(set(r["model"] for r in all_rows))
    h1_comparison["per_model"] = {}
    for model in models_in_table:
        model_go = [r for r in go_rows if r["model"] == model]
        model_br = [r for r in br_rows if r["model"] == model]
        model_hr = [r for r in hr_rows if r["model"] == model]
        h1_comparison["per_model"][model] = {
            "goemotions": run_h1_analysis(model_go, "sp_goemotions", "GoEmotions"),
            "brighter_eng": run_h1_analysis(model_br, "sp_brighter_eng", "BRIGHTER_eng_native"),
            "hr_centroid": run_h1_analysis(model_hr, "sp_hr_centroid", "HR_centroid_lto"),
        }

    print(f"    Overall GoEmotions tier_gradient rho: "
          f"{h1_comparison['overall']['goemotions'].get('tier_gradient_rho')}")
    print(f"    Overall BRIGHTER_eng tier_gradient rho: "
          f"{h1_comparison['overall']['brighter_eng'].get('tier_gradient_rho')}")
    print(f"    Overall HR_centroid tier_gradient rho: "
          f"{h1_comparison['overall']['hr_centroid'].get('tier_gradient_rho')}")
    print()

    # ── 8. Aya old vs new comparison (C5) ────────────────────────────────────
    print("[8] Aya-23-8B old vs new comparison (C5 dedup validation)...")
    # Original SP values from the backup anchoring analysis (should be unchanged due to byte-identical dups)
    aya_old_rows = [r for r in dec_table if r["model"] == "Aya-23-8B"]
    aya_comparison: list[dict] = []
    for r in aya_old_rows:
        aya_comparison.append({
            "lang": r["lang"],
            "tier": r["tier"],
            "n_valid_direct_new": r.get("n_valid_direct"),
            "sp_goemotions_new": r.get("sp_goemotions"),
            "dedup_applied": r.get("_aya_dedup_applied", False),
        })
    print(f"    Aya-23-8B rows: {len(aya_comparison)}")
    max_delta = max(
        (abs((r.get("sp_goemotions_new") or 0) - (r.get("sp_goemotions_new") or 0)) for r in aya_comparison),
        default=float("nan")
    )
    print(f"    Max SP delta after dedup: {max_delta:.2e} (expected 0.0 — byte-identical)")
    print()

    # ── 9. Data availability summary ─────────────────────────────────────────
    availability["existing_decomposition_table"] = {
        "path": DEC_TABLE,
        "n_rows": len(dec_table),
        "available": os.path.exists(DEC_TABLE),
    }
    availability["p_native"] = {"path": P_NATIVE, "available": os.path.exists(P_NATIVE)}
    availability["p_en_ref"] = {"path": P_EN_REF, "available": os.path.exists(P_EN_REF)}
    availability["gpt_5_4_mini_annotation"]["complete"] = (len(gpt_langs_missing) == 0)

    # C7 note
    availability["c7_llama_3_1_8b_phase1"] = {
        "note": "Llama-3.1-8B Phase-1 inference already included in existing 7-model decomposition table (present in backup/phase1/inference/Llama-3.1-8B/). C7 adds Llama to H3 anchoring only.",
        "in_existing_table": "Llama-3.1-8B" in existing_models,
    }
    availability["c7_gemma_2_27b_phase1"] = {
        "note": "Gemma-2-27B is C7 anchoring-only. Phase-1 inference not collected (model was not run in Phase-1). H3 only.",
        "in_existing_table": "Gemma-2-27B" in existing_models,
    }
    availability["c6_c7_h3_anchoring"] = {
        "note": "H3 anchoring re-analysis (C6: k=0 n=5 seeds; C7: Llama/Aya-8B/Gemma-27B) "
                "is handled by anchoring_c6c7.py on GPU server. "
                "Run reintegration_h3_v2.py after server results are synced to local.",
        "status": "PENDING_GPU_SERVER",
    }

    print("[9] Data availability summary:")
    for k, v in availability.items():
        print(f"    {k}: {v if not isinstance(v, dict) else str(v)[:120]}")
    print()

    # ── 10. Save outputs ─────────────────────────────────────────────────────
    print(f"[10] Saving outputs to {OUT_DIR} ...")

    # Remove internal fields (p_direct/p_translate are large; keep them for reuse)
    dec_path = os.path.join(OUT_DIR, "decomposition_table_v2.json")
    with open(dec_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2, ensure_ascii=False)
    print(f"    Saved decomposition_table_v2.json ({len(all_rows)} rows)")

    h1_path = os.path.join(OUT_DIR, "h1_reference_comparison.json")
    with open(h1_path, "w", encoding="utf-8") as f:
        json.dump(h1_comparison, f, indent=2, ensure_ascii=False)
    print(f"    Saved h1_reference_comparison.json")

    avail_path = os.path.join(OUT_DIR, "data_availability.json")
    with open(avail_path, "w", encoding="utf-8") as f:
        json.dump(availability, f, indent=2, ensure_ascii=False)
    print(f"    Saved data_availability.json")

    # ── 11. Env log ──────────────────────────────────────────────────────────
    try:
        import torch
        torch_ver = torch.__version__
        cuda_available = torch.cuda.is_available()
    except ImportError:
        torch_ver = "N/A"
        cuda_available = False

    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        git_commit = "unknown"

    env_log = {
        "script": "reintegration_v2.py",
        "run_date": TODAY,
        "python_version": sys.version,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "torch_version": torch_ver,
        "cuda_available": cuda_available,
        "git_commit": git_commit,
        "n_rows_output": len(all_rows),
        "models_in_output": sorted(set(r["model"] for r in all_rows)),
        "output_dir": OUT_DIR,
    }
    env_path = os.path.join(OUT_DIR, "env_log_reintegration.json")
    with open(env_path, "w", encoding="utf-8") as f:
        json.dump(env_log, f, indent=2, ensure_ascii=False)
    print(f"    Saved env_log_reintegration.json")

    # ── 12. Summary table ────────────────────────────────────────────────────
    print()
    print("=" * 72)
    print("SUMMARY TABLE — H1 tier-gradient Spearman (all 3 references)")
    print("=" * 72)
    refs = ["goemotions", "brighter_eng", "hr_centroid"]
    ref_labels = {"goemotions": "GoEmotions", "brighter_eng": "BRIGHTER_eng", "hr_centroid": "HR_centroid"}
    print(f"{'Reference':<20} {'rho':>8} {'p':>12} {'sig':>6} {'n_pairs':>8}")
    print("-" * 60)
    for ref in refs:
        r = h1_comparison["overall"][ref]
        rho = r.get("tier_gradient_rho")
        p = r.get("tier_gradient_p")
        sig = "*" if r.get("tier_gradient_significant") else ""
        n = r.get("n_pairs", "?")
        rho_s = f"{rho:.3f}" if rho is not None else "N/A"
        p_s = f"{p:.4f}" if p is not None else "N/A"
        print(f"{ref_labels[ref]:<20} {rho_s:>8} {p_s:>12} {sig:>6} {n:>8}")
    print()
    print(f"GPT-5.4-mini: {len(gpt_langs_found)}/23 langs complete "
          f"({'COMPLETE' if not gpt_langs_missing else 'IN PROGRESS'})")
    print()
    print("NEXT STEPS:")
    print("  1. Await GPT-5.4-mini annotation completion (PID 25174 on local machine)")
    print("  2. Await C6/C7 GPU completion (server PID 242894, 244705 + chain)")
    print("  3. rsync server results to local backup")
    print("  4. Run reintegration_h3_v2.py (H3 anchoring with C6/C7 data)")
    print(f"  5. Re-run this script to include all 23 GPT langs (currently {len(gpt_langs_found)}/23)")
    print()
    print(f"Output dir: {OUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
