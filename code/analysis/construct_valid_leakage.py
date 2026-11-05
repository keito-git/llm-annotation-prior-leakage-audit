#!/usr/bin/env python3
"""Construct-valid leakage measure: project the LLM shift onto the direction of a
genre/source-matched HIGH-RESOURCE EMOTION CENTROID (BRIGHTER high-resource languages,
leave-target-out), instead of the genre-confounded GoEmotions (Reddit) reference.
Tests whether the directional and tier-gradient findings survive a reference that is
the same source (BRIGHTER) as the native distributions. No GPU.
"""
import json, os, math, statistics as st
from scipy.stats import spearmanr, wilcoxon

ROOT = os.environ.get("PROJECT_ROOT", ".")
DEC = f"{ROOT}/LLMアノテータの支配言語バイアス監査_IPM特別号B/実験/integrated/integrated_decomposition_table.json"
PN = f"{ROOT}/data/processed/phase1/p_native.json"
EMO = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
HIGH = ["chn", "deu", "eng", "esp", "ptbr", "rus", "swe"]  # high-resource tier

pnat = json.load(open(PN))
dec = json.load(open(DEC))
U = {e: 1/6 for e in EMO}

def vec(a, b): return [a[e]-b[e] for e in EMO]
def dot(x, y): return sum(i*j for i, j in zip(x, y))
def norm(x): return math.sqrt(dot(x, x))
def sproj(vt, vr):
    n = norm(vr); return dot(vt, vr)/n if n > 0 else float("nan")

def centroid(langs):
    ls = [l for l in langs if l in pnat]
    return {e: st.mean(pnat[l][e] for l in ls) for e in EMO}

rows = []
for r in dec:
    lang, model = r["lang"], r["model"]
    if lang not in pnat or not r.get("p_direct"):
        continue
    pna = pnat[lang]
    hr_src = [l for l in HIGH if l != lang]      # leave-target-out
    c = centroid(hr_src)
    vt = vec(r["p_direct"], pna)
    v_hr = vec(c, pna)
    v_un = vec(U, pna)
    rows.append({"lang": lang, "model": model, "tier": r["tier"],
                 "sp_hr": sproj(vt, v_hr), "sp_un": sproj(vt, v_un)})

n = len(rows)
sp = [r["sp_hr"] for r in rows]
print(f"n = {n}")
print(f"HR-centroid leakage: mean={st.mean(sp):+.4f} median={st.median(sp):+.4f} "
      f"positive={sum(1 for x in sp if x>0)}/{n}")

# directional test: is sp_hr systematically > 0? (one-sample Wilcoxon vs 0)
stat, p0 = wilcoxon(sp)
print(f"one-sample Wilcoxon (sp_hr vs 0): p = {p0:.3g}")
# beyond uniform flattening: paired sp_hr vs sp_un
d = [r["sp_hr"]-r["sp_un"] for r in rows]
_, pu = wilcoxon([r["sp_hr"] for r in rows], [r["sp_un"] for r in rows])
print(f"HR-centroid vs uniform: mean diff = {st.mean(d):+.4f}, "
      f"HR larger in {sum(1 for x in d if x>0)}/{n}, Wilcoxon p = {pu:.3g}")

print("\ntier    n    mean_sp_hr   positive")
for tier in ["low", "mid", "high"]:
    tr = [r for r in rows if r["tier"] == tier]
    if tr:
        m = st.mean(r["sp_hr"] for r in tr)
        pos = sum(1 for r in tr if r["sp_hr"] > 0)
        print(f"  {tier:4s} {len(tr):3d}   {m:+.4f}     {pos}/{len(tr)}")

# tier-gradient Spearman (ordinal low=3/mid=2/high=1 vs |sp_hr| per lang mean)
langs = sorted(set(r["lang"] for r in rows))
tiermap = {}
for r in rows: tiermap[r["lang"]] = r["tier"]
ord_map = {"low": 3, "mid": 2, "high": 1}
lang_abs = [st.mean(abs(r["sp_hr"]) for r in rows if r["lang"] == l) for l in langs]
lang_ord = [ord_map[tiermap[l]] for l in langs]
rho, pr = spearmanr(lang_ord, lang_abs)
print(f"\ntier-gradient Spearman(resource-deficit, |sp_hr|) = {rho:.3f} (p={pr:.3f}), N={len(langs)}")

out = {"n": n, "mean": st.mean(sp), "positive": sum(1 for x in sp if x > 0),
       "wilcoxon_vs0_p": p0, "vs_uniform_meandiff": st.mean(d), "vs_uniform_p": pu,
       "tier_mean": {t: st.mean([r["sp_hr"] for r in rows if r["tier"] == t]) for t in ["low","mid","high"]},
       "tier_gradient_rho": rho, "tier_gradient_p": pr}
with open(os.path.join(os.path.dirname(DEC), "construct_valid_leakage.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\nsaved: integrated/construct_valid_leakage.json")
