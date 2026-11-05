#!/usr/bin/env python3
"""Parse-failure bias check (reviewer robustness).
Q: Are parse-failed texts systematically different from parsed texts
   in (a) length and (b) native emotion label content?
If failures are non-random, the corpus-level distributions (built from parsed
texts only) could be biased. This script quantifies that risk.

Reads all 7-model x 23-lang x 2-cond inference jsonl from the evacuated backup.
No GPU. Pure post-hoc analysis of existing outputs.
"""
import json, ast, glob, os, statistics as st
from scipy.stats import mannwhitneyu

ROOT = "."
BACKUP = f"{ROOT}/gpu_server_backup_20260709/results"
TEXTS = f"{ROOT}/data/processed/phase1/phase1_texts.json"
EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

# --- join table: text_id -> (text, native_labels) ---
tx = {}
for r in json.load(open(TEXTS)):
    nl = r.get("native_labels") or {}
    tx[r["text_id"]] = (r.get("original_text", "") or "",
                        {e: nl.get(e) for e in EMOTIONS})
print(f"join table (phase1_texts): {len(tx)} texts")

rows = []
missing = 0
seen = set()  # R1 fix: keep the first record per (model, condition, text_id); Aya-23-8B files contain double-written rows
for phase in ["phase1", "phase2", "phase3"]:
    for fp in glob.glob(f"{BACKUP}/{phase}/inference/*/*.jsonl"):
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                tid = d.get("text_id")
                if tid not in tx:
                    missing += 1
                    continue
                key = (fp, tid)
                if key in seen:
                    continue
                seen.add(key)
                txt, nl = tx[tid]
                ps = str(d.get("parse_success", "")).lower() == "true"
                rows.append({
                    "lang": d.get("language"),
                    "model": d.get("model"),
                    "cond": d.get("condition"),
                    "success": ps,
                    "len": len(txt),
                    "native": nl,
                })
if missing:
    print(f"WARNING: {missing} inference records had no matching text_id (skipped)")

n = len(rows)
succ = [r for r in rows if r["success"]]
fail = [r for r in rows if not r["success"]]
print(f"total records: {n}")
print(f"parsed (success): {len(succ)} ({100*len(succ)/n:.2f}%)")
print(f"failed: {len(fail)} ({100*len(fail)/n:.2f}%)")
print()

# (a) length comparison
ls_s = [r["len"] for r in succ]
ls_f = [r["len"] for r in fail]
print("== (a) text length (characters) ==")
print(f"  success: mean={st.mean(ls_s):.1f} median={st.median(ls_s):.0f}")
print(f"  failed : mean={st.mean(ls_f):.1f} median={st.median(ls_f):.0f}")
if ls_f:
    u, p = mannwhitneyu(ls_f, ls_s, alternative="two-sided")
    print(f"  Mann-Whitney U two-sided p = {p:.4g}")
    print(f"  ratio failed/success mean length = {st.mean(ls_f)/st.mean(ls_s):.3f}")
print()

# (b) native emotion prevalence comparison (only where native label present)
print("== (b) native emotion prevalence (mean binary presence) ==")
print(f"  {'emotion':9s} {'success':>9s} {'failed':>9s} {'diff':>8s} {'p(MWU)':>9s}")
bias_hits = []
for e in EMOTIONS:
    vs = [r["native"][e] for r in succ if r["native"][e] is not None]
    vf = [r["native"][e] for r in fail if r["native"][e] is not None]
    if not vf or not vs:
        print(f"  {e:9s}  (insufficient data)")
        continue
    ms, mf = st.mean(vs), st.mean(vf)
    try:
        _, p = mannwhitneyu(vf, vs, alternative="two-sided")
    except ValueError:
        p = float("nan")
    flag = " *" if (p == p and p < 0.05) else ""
    if flag:
        bias_hits.append(e)
    print(f"  {e:9s} {ms:9.3f} {mf:9.3f} {mf-ms:+8.3f} {p:9.4g}{flag}")
print()
print(f"emotions with significant success/fail native-label difference (p<0.05): {bias_hits or 'none'}")

# save summary json
out = {
    "n_total": n, "n_success": len(succ), "n_fail": len(fail),
    "fail_rate": len(fail)/n,
    "len_success_mean": st.mean(ls_s), "len_fail_mean": st.mean(ls_f) if ls_f else None,
    "len_ratio_fail_over_succ": (st.mean(ls_f)/st.mean(ls_s)) if ls_f else None,
    "len_mwu_p": (lambda: mannwhitneyu(ls_f, ls_s, alternative="two-sided")[1] if ls_f else None)(),
    "native_prevalence": {
        e: {
            "success": st.mean([r["native"][e] for r in succ if r["native"][e] is not None]),
            "fail": (st.mean([r["native"][e] for r in fail if r["native"][e] is not None])
                     if any(r["native"][e] is not None for r in fail) else None),
            "mwu_p": (lambda vs, vf: (mannwhitneyu(vf, vs, alternative="two-sided")[1]
                                       if vf and vs else None))(
                [r["native"][e] for r in succ if r["native"][e] is not None],
                [r["native"][e] for r in fail if r["native"][e] is not None]),
        } for e in EMOTIONS
    },
    "biased_emotions": bias_hits,
}
os.makedirs(f"{os.path.dirname(__file__)}/integrated", exist_ok=True)
with open(f"{os.path.dirname(os.path.abspath(__file__))}/r1_parse_failure_bias_check_dedup.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("saved: revision_R1/r1_parse_failure_bias_check_dedup.json")
