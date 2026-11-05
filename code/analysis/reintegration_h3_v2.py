#!/usr/bin/env python3
"""
reintegration_h3_v2.py — H3 anchoring re-analysis with C6/C7 results.

What this script does:
  1. Load existing anchoring_analysis.json (Qwen+Gemma, k=0 n=1 seed, k>0 n=5 seeds).
  2. Load C6 new k=0 checkpoints (seeds 43,44,45,46) from synced server results
     for Qwen2.5-7B and Gemma-2-9B.
  3. Load C7 new model results (Llama-3.1-8B, Aya-23-8B; Gemma-2-27B excluded) from
     synced server results.
  4. For each (model, lang) pair, collect all seeds' signed_proj for each k.
  5. Run H3 statistical test (k=0 vs k=16):
       - If k=0 std < 1e-10 (deterministic, temp=0): one-sample t-test against k=16
         (popmean = mean(k16 distribution), per A8 fix).
       - Otherwise: Welch two-sample t-test.
  6. Apply Holm correction across all tests.
  7. Save versioned output to v2_{YYYYMMDD}/h3_anchoring_v2.json.

Data sync required before running:
  # (server sync command removed in the public copy)
    # (server sync command removed in the public copy)
    <PROJECT_ROOT>/gpu_server_backup_20260709/results/anchoring_synced/

Then set: ANCHORING_SYNCED_DIR = .../anchoring_synced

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

from scipy.stats import ttest_1samp, ttest_ind
from statsmodels.stats.multitest import multipletests

# ── Paths ────────────────────────────────────────────────────────────────────

ROOT = os.environ.get("PROJECT_ROOT", ".")
PAPER = os.path.join(ROOT, "LLMアノテータの支配言語バイアス監査_IPM特別号B")
EXPR = os.path.join(PAPER, "実験")
BACKUP = os.path.join(ROOT, "gpu_server_backup_20260709")

P_NATIVE = os.path.join(ROOT, "data/processed/phase1/p_native.json")
P_EN_REF = os.path.join(ROOT, "data/processed/phase1/p_en_ref.json")

# Existing anchoring analysis (2-model, k=0 n=1 seed)
ANCHORING_ORIG = os.path.join(BACKUP, "results/anchoring/aggregate/anchoring_analysis.json")

# Synced server results — set this path after rsync from server
# Default: look in anchoring_synced/ under backup dir; fall back to anchoring/
ANCHORING_SYNCED_DIR = os.path.join(BACKUP, "results/anchoring_synced")
if not os.path.exists(ANCHORING_SYNCED_DIR):
    # Fall back to the original anchoring dir (will have partial C6/C7)
    ANCHORING_SYNCED_DIR = os.path.join(BACKUP, "results/anchoring")

TODAY = datetime.now().strftime("%Y%m%d")
VERSION_SUFFIX = "b"  # b = Bug1 fix (consistent normalization, no orig_sp mixing)
OUT_DIR = os.path.join(EXPR, "turn1_reanalysis", f"v2_{TODAY}{VERSION_SUFFIX}")

# ── Constants ────────────────────────────────────────────────────────────────

EMO = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
ANCHOR_LANGS = ["xho", "ibo", "zul", "yor", "eng", "deu"]
TIER_MAP = {
    "xho": "low", "ibo": "low", "zul": "low", "yor": "low",
    "eng": "high", "deu": "high",
}
K_VALUES = [0, 2, 4, 8, 16]
K0_SEEDS_C6 = [42, 43, 44, 45, 46]
KPLUS_SEEDS = [42, 123, 456, 789, 1024]

EXISTING_MODELS = ["Qwen2.5-7B", "Gemma-2-9B"]
# Gemma-2-27B excluded by PI decision (2026-07-12): shared GPU compute constraint.
# Partial output (21 files) preserved at anchoring_synced/Gemma-2-27B/ (read-only).
# Limitations note: "H3 anchoring reports 4 models; Gemma-2-27B anchoring incomplete
# due to shared-GPU compute constraint and is excluded from statistical analysis."
C7_MODELS = ["Llama-3.1-8B", "Aya-23-8B"]
ALL_MODELS = EXISTING_MODELS + C7_MODELS  # 4 models total

# ── Model → checkpoint dir name mapping (server naming) ─────────────────────
MODEL_DIR_MAP = {
    "Qwen2.5-7B": "Qwen2.5-7B",
    "Gemma-2-9B": "Gemma-2-9B",
    "Llama-3.1-8B": "Llama-3.1-8B",
    "Aya-23-8B": "Aya-23-8B",
    "Gemma-2-27B": "Gemma-2-27B",
}

# ── Helpers ──────────────────────────────────────────────────────────────────

def load_checkpoint_sp(
    model: str, lang: str, k: int, seed: int, results_dir: str
) -> Optional[float]:
    """
    Load signed_proj from a per-(model, lang, k, seed) checkpoint JSONL file.

    Normalization: Phase-1-consistent pipeline (Bug1 fix, 2026-07-13b).
    Each row is normalized to sum=1 (same as parse_emotions / Phase-1 decomposition).
    All-zero rows are skipped (total <= 0), identical to Phase-1 pipeline behavior.
    This ensures H3 SP values are on the same scale as H1 SP values (apples-to-apples).

    Previous version used raw multi-label fractions (sum != 1), which caused a
    method-mixing bug when Qwen/Gemma k=0 seed=42 values from anchoring_analysis.json
    (normalized) were combined with seeds 43-46 from this function (unnormalized).

    Returns signed_proj or None if file missing / no valid rows.
    """
    model_dir = os.path.join(results_dir, MODEL_DIR_MAP.get(model, model))
    fname = f"{lang}_k{k:02d}_seed{seed:04d}.jsonl"
    fpath = os.path.join(model_dir, fname)
    if not os.path.exists(fpath):
        return None

    pnat_all = json.load(open(P_NATIVE))
    pen = json.load(open(P_EN_REF))
    pna = pnat_all.get(lang)
    if pna is None:
        return None

    # Phase-1-consistent normalization: normalize each row to sum=1, skip all-zero rows.
    # Binary read forces iCloud sync download on macOS (text-mode lazy iter may return 0 bytes).
    valid_dists: list[list[float]] = []

    with open(fpath, 'rb') as fb:
        raw = fb.read()
    for line in raw.decode('utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("parse_success") not in (True, "True"):
            continue
        parsed = r.get("parsed")
        if isinstance(parsed, str):
            try:
                parsed = json.loads(parsed)
            except Exception:
                try:
                    parsed = eval(parsed, {"__builtins__": {}})
                except Exception:
                    continue
        if parsed is None or not all(e in parsed for e in EMO):
            continue
        total = sum(float(parsed[e]) for e in EMO)
        if total <= 0:
            continue  # skip all-zero rows (same as Phase-1 parse_emotions)
        # Normalize to sum=1
        dist = [float(parsed[e]) / total for e in EMO]
        valid_dists.append(dist)

    if not valid_dists:
        return None

    n_valid = len(valid_dists)
    # Mean of normalized per-row distributions
    p_llm = [sum(d[i] for d in valid_dists) / n_valid for i in range(len(EMO))]

    # Signed projection: v_total = p_llm - p_native, v_ref = p_en_ref - p_native
    vt = [p_llm[i] - pna[EMO[i]] for i in range(len(EMO))]
    vref = [pen[e] - pna[e] for e in EMO]
    norm_ref = math.sqrt(sum(v**2 for v in vref))
    if norm_ref < 1e-12:
        return None
    sp = sum(v * r for v, r in zip(vt, vref)) / norm_ref
    return sp


def run_h3_test(k0_values: list[float], k16_values: list[float],
                model: str, lang: str) -> dict:
    """
    Run H3 statistical test: k=0 vs k=16.
    - If k=0 is deterministic (std < 1e-10): one-sample t-test (A8 fix).
    - Otherwise: Welch two-sample t-test.
    Returns test result dict.
    """
    if not k0_values or not k16_values:
        return {"error": "insufficient_data", "model": model, "lang": lang}

    k0_mean = st.mean(k0_values)
    k0_std = (st.stdev(k0_values) if len(k0_values) > 1 else 0.0)
    k16_mean = st.mean(k16_values)
    k16_std = (st.stdev(k16_values) if len(k16_values) > 1 else 0.0)

    if k0_std < 1e-10 and len(k16_values) >= 2:
        # Deterministic k=0: one-sample t-test against k=16
        t_stat, p_val = ttest_1samp(k16_values, popmean=k0_mean)
        test_type = "one_sample_vs_k0_reference"
        df = len(k16_values) - 1
    elif len(k0_values) >= 2 and len(k16_values) >= 2:
        t_stat, p_val = ttest_ind(k16_values, k0_values, equal_var=False)
        test_type = "welch_two_sample"
        # Welch df approximation
        s1, s2 = k0_std**2, k16_std**2
        n1, n2 = len(k0_values), len(k16_values)
        df = ((s1/n1 + s2/n2)**2 /
              ((s1/n1)**2/(n1-1) + (s2/n2)**2/(n2-1))) if n1 > 1 and n2 > 1 else float("nan")
    else:
        return {
            "error": "insufficient_seeds",
            "model": model, "lang": lang,
            "n_k0": len(k0_values), "n_k16": len(k16_values),
        }

    return {
        "model": model,
        "lang": lang,
        "tier": TIER_MAP.get(lang, "unknown"),
        "test_type": test_type,
        "n_k0": len(k0_values),
        "n_k16": len(k16_values),
        "mean_k0": round(k0_mean, 6),
        "std_k0": round(k0_std, 6),
        "mean_k16": round(k16_mean, 6),
        "std_k16": round(k16_std, 6),
        "delta": round(k16_mean - k0_mean, 6),
        "t_stat": round(float(t_stat), 6),
        "df": round(float(df), 2) if not math.isnan(df) else None,
        "p_val": float(p_val),
        "significant_uncorrected": bool(p_val < 0.05),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"[reintegration_h3_v2] Output dir: {OUT_DIR}")
    print(f"[reintegration_h3_v2] Date: {TODAY}")
    print(f"[reintegration_h3_v2] Anchoring synced dir: {ANCHORING_SYNCED_DIR}")
    print()

    # ── 1. Load anchoring_analysis.json for audit only (NOT used in analysis) ──
    # Bug1 fix (2026-07-13b): anchoring_analysis.json was pre-loaded into all_sp,
    # causing Qwen/Gemma k=0 seed=42 (normalized SP from old JSON) to mix with
    # seeds 43-46 (unnormalized from load_checkpoint_sp). Fix: start all_sp empty
    # and recompute ALL values from raw JSONL with consistent sum=1 normalization.
    print("[1] Loading anchoring_analysis.json for audit comparison (NOT used in analysis)...")
    orig_rows: list[dict] = json.load(open(ANCHORING_ORIG))
    print(f"    Loaded {len(orig_rows)} rows (audit only)")
    orig_sp_audit: dict = {}
    for r in orig_rows:
        key = (r["model"], r["lang"], int(r["k"]), int(r["seed"]))
        orig_sp_audit[key] = r["signed_proj"]
    print(f"    orig_sp_audit has {len(orig_sp_audit)} entries — NOT pre-loaded into all_sp.")
    print()

    # ── 2. Build comprehensive SP table from checkpoints (ALL seeds, ALL models) ─
    # all_sp starts EMPTY. Every (model, lang, k, seed) is recomputed from raw JSONL.
    # No orig_sp values are injected. This ensures single consistent normalization.
    print("[2] Loading ALL checkpoint files from synced dir (single-method pipeline)...")
    all_sp: dict = {}  # Bug1 fix: was dict(orig_sp), now starts empty

    missing_files: list[str] = []
    found_files: list[str] = []

    for model in ALL_MODELS:
        for lang in ANCHOR_LANGS:
            for k in K_VALUES:
                seeds = K0_SEEDS_C6 if k == 0 else KPLUS_SEEDS
                for seed in seeds:
                    key = (model, lang, k, seed)
                    # Removed: `if key in all_sp: continue` guard
                    # (was the source of orig_sp leaking into all_sp)
                    sp = load_checkpoint_sp(model, lang, k, seed, ANCHORING_SYNCED_DIR)
                    if sp is not None:
                        all_sp[key] = sp
                        found_files.append(f"{model}/{lang}_k{k:02d}_seed{seed:04d}")
                    else:
                        missing_files.append(f"{model}/{lang}_k{k:02d}_seed{seed:04d}")

    print(f"    Loaded checkpoint files: {len(found_files)}")
    print(f"    Missing checkpoint files: {len(missing_files)}")
    if missing_files:
        print(f"    Missing (first 20): {missing_files[:20]}")

    # Audit: compare new SP values against old (anchoring_analysis.json)
    audit_diffs = []
    for key, new_sp in all_sp.items():
        if key in orig_sp_audit:
            diff = abs(new_sp - orig_sp_audit[key])
            if diff > 0.001:
                audit_diffs.append((key, orig_sp_audit[key], new_sp, diff))
    print(f"    Audit: {len(audit_diffs)} entries differ by >0.001 from anchoring_analysis.json")
    if audit_diffs:
        print(f"    (Expected: ~{len(orig_sp_audit)} diffs for Qwen/Gemma — normalization change)")
        for k, old, new, diff in sorted(audit_diffs, key=lambda x: -x[3])[:5]:
            print(f"      {k}: old={old:.4f} new={new:.4f} diff={diff:.4f}")
    print()

    # ── 3. Build per-(model, lang) k-wise SP distributions ───────────────────
    print("[3] Aggregating SP by (model, lang, k)...")
    k_sp: dict = defaultdict(lambda: defaultdict(list))  # (model, lang, k) → [sp_seed1, ...]
    for (model, lang, k, seed), sp in all_sp.items():
        k_sp[(model, lang)][k].append(sp)

    # Coverage report
    print("    Coverage (n_seeds per k):")
    for model in ALL_MODELS:
        model_found = any((model, lang) in k_sp for lang in ANCHOR_LANGS)
        if not model_found:
            print(f"      {model}: NO DATA")
            continue
        for lang in ANCHOR_LANGS:
            k_coverage = {k: len(k_sp[(model, lang)].get(k, [])) for k in K_VALUES}
            complete = all(
                (n >= 5 if k > 0 else n >= 5) for k, n in k_coverage.items()
            )
            status = "COMPLETE" if complete else "PARTIAL"
            print(f"      {model}/{lang}: {k_coverage} [{status}]")
    print()

    # ── 4. Run H3 tests ──────────────────────────────────────────────────────
    print("[4] Running H3 t-tests (k=0 vs k=16)...")
    test_results: list[dict] = []

    for model in ALL_MODELS:
        for lang in ANCHOR_LANGS:
            k0_vals = k_sp[(model, lang)].get(0, [])
            k16_vals = k_sp[(model, lang)].get(16, [])
            if not k0_vals or not k16_vals:
                test_results.append({
                    "model": model, "lang": lang,
                    "tier": TIER_MAP.get(lang, "unknown"),
                    "error": "missing_data",
                    "n_k0": len(k0_vals), "n_k16": len(k16_vals),
                })
                continue
            result = run_h3_test(k0_vals, k16_vals, model, lang)
            test_results.append(result)

    # Holm correction across all valid tests
    valid_results = [r for r in test_results if "p_val" in r]
    if valid_results:
        p_vals = [r["p_val"] for r in valid_results]
        reject, p_adj, _, _ = multipletests(p_vals, method="holm")
        for i, r in enumerate(valid_results):
            r["p_holm"] = float(p_adj[i])
            r["significant_holm"] = bool(reject[i])

    print(f"    Valid tests: {len(valid_results)}")
    sig_tests = [r for r in valid_results if r.get("significant_holm", False)]
    print(f"    Significant (Holm): {len(sig_tests)}")
    for r in sig_tests[:10]:
        print(f"      {r['model']}/{r['lang']}: delta={r['delta']:.3f}, "
              f"p={r['p_val']:.4f}, p_holm={r.get('p_holm', '?'):.4f}")
    print()

    # ── 5. Summary table ─────────────────────────────────────────────────────
    print("=" * 72)
    print("H3 SUMMARY: k=0 vs k=16 (tier: low=African, high=eng/deu)")
    print("=" * 72)
    print(f"{'Model':<20} {'Lang':<6} {'Tier':<5} {'k0_n':<5} {'delta':>8} "
          f"{'p':>10} {'p_holm':>10} {'sig':>5}")
    print("-" * 75)
    for r in test_results:
        if "error" in r and r.get("error") in ("missing_data", "insufficient_data",
                                                  "insufficient_seeds"):
            print(f"  {r['model']:<20} {r['lang']:<6} {r.get('tier','?'):<5}  "
                  f"MISSING (k0_n={r.get('n_k0',0)}, k16_n={r.get('n_k16',0)})")
            continue
        sig = "*" if r.get("significant_holm") else (" " if "p_holm" in r else "?")
        print(f"  {r['model']:<20} {r['lang']:<6} {r['tier']:<5} "
              f"{r.get('n_k0', 0):<5} {r.get('delta', float('nan')):>8.3f} "
              f"{r.get('p_val', float('nan')):>10.4f} "
              f"{r.get('p_holm', float('nan')):>10.4f} {sig:>5}")
    print()

    # ── 6. Save outputs ──────────────────────────────────────────────────────
    print(f"[6] Saving to {OUT_DIR} ...")
    h3_out = {
        "purpose": "H3 anchoring re-analysis with C6 (k=0 n=5 seeds) and C7 (3 new models)",
        "run_date": TODAY,
        "anchoring_synced_dir": ANCHORING_SYNCED_DIR,
        "models": ALL_MODELS,
        "anchor_langs": ANCHOR_LANGS,
        "k_values": K_VALUES,
        "k0_seeds_c6": K0_SEEDS_C6,
        "kplus_seeds": KPLUS_SEEDS,
        "n_valid_tests": len(valid_results),
        "n_significant_holm": len(sig_tests),
        "n_missing_checkpoints": len(missing_files),
        "missing_checkpoints": missing_files,
        "test_results": test_results,
    }
    h3_path = os.path.join(OUT_DIR, "h3_anchoring_v2.json")
    with open(h3_path, "w", encoding="utf-8") as f:
        json.dump(h3_out, f, indent=2, ensure_ascii=False)
    print(f"    Saved h3_anchoring_v2.json")

    # ── 7. Env log ───────────────────────────────────────────────────────────
    try:
        import torch
        torch_ver = torch.__version__
    except ImportError:
        torch_ver = "N/A"
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        git_commit = "unknown"

    env_log = {
        "script": "reintegration_h3_v2.py",
        "run_date": TODAY,
        "python_version": sys.version,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "torch_version": torch_ver,
        "git_commit": git_commit,
        "n_sp_entries": len(all_sp),
        "n_test_results": len(test_results),
        "n_valid_tests": len(valid_results),
    }
    env_path = os.path.join(OUT_DIR, "env_log_h3_reintegration.json")
    with open(env_path, "w", encoding="utf-8") as f:
        json.dump(env_log, f, indent=2, ensure_ascii=False)
    print(f"    Saved env_log_h3_reintegration.json")

    print()
    print("NEXT STEPS:")
    print("  1. Complete C6/C7 GPU runs (server).")
    print("  2. rsync server results:")
    print('  (sync step removed in the public copy)')
    print('  (sync step removed in the public copy)')
    print(f"       {os.path.join(BACKUP, 'results/anchoring_synced/')}")
    print(f"  3. Set ANCHORING_SYNCED_DIR = .../anchoring_synced and re-run this script.")
    print()
    print(f"Output dir: {OUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
