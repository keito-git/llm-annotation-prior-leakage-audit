#!/usr/bin/env python3
"""C1 identification test (reviewer Critical): is the LLM shift ENGLISH-SPECIFIC,
or explainable by generic flattening toward a uniform / non-English attractor?

For each (lang, model): v_total = p_llm_direct - p_native.
Projection onto three reference directions (all anchored at p_native):
  EN     : v = p_en_ref - p_native      (English GoEmotions)
  UNIF   : v = U - p_native             (uniform 1/6)
  NONENG : v = p_hr_noneng - p_native   (mean native profile of high-resource NON-English langs)
Signed scalar projection = <v_total, v> / |v|.
If EN projection is systematically LARGER than UNIF and NONENG (paired test),
the shift is English-specific -> supports the anglicization framing.
Pure post-hoc analysis of existing outputs. No GPU.
"""
import json, os, math, statistics as st
from scipy.stats import wilcoxon

ROOT = os.environ.get("PROJECT_ROOT", ".")
DEC = f"{ROOT}/LLMアノテータの支配言語バイアス監査_IPM特別号B/実験/integrated/integrated_decomposition_table.json"
PN = f"{ROOT}/data/processed/phase1/p_native.json"
PEN = f"{ROOT}/data/processed/phase1/p_en_ref.json"
EMO = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

pnat = json.load(open(PN))
pen = json.load(open(PEN))
dec = json.load(open(DEC))
U = {e: 1/6 for e in EMO}

HIGH = ["chn", "deu", "eng", "esp", "ptbr", "rus", "swe"]
# non-English high-resource mean native profile
noneng = [l for l in HIGH if l != "eng" and l in pnat]
p_hr_noneng = {e: st.mean(pnat[l][e] for l in noneng) for e in EMO}
# domain-matched English reference: BRIGHTER English native (same source as NONENG)
p_breng = pnat.get("eng")

def vec(a, b):  # a - b over EMO
    return [a[e] - b[e] for e in EMO]

def dot(x, y):
    return sum(xi*yi for xi, yi in zip(x, y))

def norm(x):
    return math.sqrt(dot(x, x))

def sproj(vt, vref):
    n = norm(vref)
    return dot(vt, vref)/n if n > 0 else float("nan")

rows = []
for r in dec:
    lang, model = r["lang"], r["model"]
    if lang not in pnat:
        continue
    pna = pnat[lang]
    p_llm = r.get("p_direct")
    if not p_llm:
        continue
    if lang == "eng":
        continue  # eng cannot be its own target for the BRIGHTER-eng reference
    vt = vec(p_llm, pna)
    vEN = vec(pen, pna)
    vUN = vec(U, pna)
    vNE = vec(p_hr_noneng, pna)
    vBREN = vec(p_breng, pna)
    rows.append({
        "lang": lang, "model": model, "tier": r["tier"],
        "sp_EN": sproj(vt, vEN),
        "sp_UNIF": sproj(vt, vUN),
        "sp_NONENG": sproj(vt, vNE),
        "sp_BRENG": sproj(vt, vBREN),
        "stored_signed": r.get("signed_proj"),
    })

n = len(rows)
def summ(key):
    xs = [r[key] for r in rows if r[key] == r[key]]
    return st.mean(xs), st.median(xs), sum(1 for x in xs if x > 0)

print(f"n pairs = {n} (eng excluded as target for BRIGHTER-eng reference)")
for k in ["sp_EN", "sp_UNIF", "sp_NONENG", "sp_BRENG"]:
    m, med, pos = summ(k)
    print(f"  {k:10s} mean={m:+.4f} median={med:+.4f} positive={pos}/{n}")

# sanity: sp_EN should match stored signed_proj
diffs = [abs(r["sp_EN"] - r["stored_signed"]) for r in rows if r["stored_signed"] is not None]
print(f"  [sanity] max |sp_EN - stored signed_proj| = {max(diffs):.2e}")

# paired tests: EN vs UNIF, EN vs NONENG
def paired(a, b):
    da = [r[a] for r in rows]
    db = [r[b] for r in rows]
    diff = [x-y for x, y in zip(da, db)]
    stat, p = wilcoxon(da, db)
    return st.mean(diff), p, sum(1 for d in diff if d > 0)

print()
for other in ["sp_UNIF", "sp_NONENG"]:
    md, p, win = paired("sp_EN", other)
    print(f"EN(GoEmotions) vs {other:9s}: mean diff = {md:+.4f}, "
          f"EN larger in {win}/{n}, Wilcoxon p = {p:.3g}")
# domain-controlled: BRIGHTER-eng vs non-English high-resource (same source)
md, p, win = paired("sp_BRENG", "sp_NONENG")
print(f"\n[domain-controlled] BRIGHTER-eng vs NONENG (both BRIGHTER): mean diff = {md:+.4f}, "
      f"BRENG larger in {win}/{n}, Wilcoxon p = {p:.3g}")
md, p, win = paired("sp_BRENG", "sp_UNIF")
print(f"[domain-controlled] BRIGHTER-eng vs UNIF: mean diff = {md:+.4f}, "
      f"BRENG larger in {win}/{n}, Wilcoxon p = {p:.3g}")

# by tier (low-resource is the key claim)
print()
for tier in ["low", "mid", "high"]:
    tr = [r for r in rows if r["tier"] == tier]
    if not tr:
        continue
    mEN = st.mean(r["sp_EN"] for r in tr)
    mUN = st.mean(r["sp_UNIF"] for r in tr)
    mNE = st.mean(r["sp_NONENG"] for r in tr)
    print(f"  tier={tier:4s} (n={len(tr):3d}): EN={mEN:+.4f} UNIF={mUN:+.4f} NONENG={mNE:+.4f}")

out = {
    "n": n,
    "mean": {k: summ(k)[0] for k in ["sp_EN", "sp_UNIF", "sp_NONENG"]},
    "positive": {k: summ(k)[2] for k in ["sp_EN", "sp_UNIF", "sp_NONENG"]},
    "paired_EN_vs_UNIF": dict(zip(["mean_diff", "p", "win"], paired("sp_EN", "sp_UNIF"))),
    "paired_EN_vs_NONENG": dict(zip(["mean_diff", "p", "win"], paired("sp_EN", "sp_NONENG"))),
    "cos_EN_UNIF_note": "EN and UNIF reference directions may be collinear; see mean/median",
}
with open(os.path.join(os.path.dirname(DEC), "c1_english_specificity.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\nsaved: integrated/c1_english_specificity.json")
