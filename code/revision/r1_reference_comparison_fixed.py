#!/usr/bin/env python3
"""Recompute Table 4 (three references, 8 models) with one convention for every model.

The original re-integration (reintegration_v2.py) mixed two conventions: Aya-23-8B and
GPT-5.4-mini used per-text-normalized corpus distributions while the other six models used
count-normalized distributions, and the tier map placed afr and mar in the low tier instead
of the mid tier defined in the paper. This script (1) reproduces the original values,
(2) recomputes them with count-normalized distributions for all models and the paper's tiers.
"""
import json, os, math, statistics as st
from collections import defaultdict
from scipy.stats import wilcoxon, spearmanr
ROOT = os.environ.get("PROJECT_ROOT", ".")
EX = f"{ROOT}/LLMアノテータの支配言語バイアス監査_IPM特別号B/実験"
BK = f"{ROOT}/gpu_server_backup_20260709/results"
EMO = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
HR = ["chn", "deu", "eng", "esp", "ptbr", "rus", "swe"]
OLD_TIER = {**{l: "low" for l in ["afr","hau","ibo","jav","kin","mar","sun","swa","tat","xho","yor","zul"]},
            **{l: "mid" for l in ["hin","ind","ron","ukr"]}, **{l: "high" for l in HR}}
PAPER_TIER = {**{l: "low" for l in ["hau","ibo","jav","kin","sun","swa","tat","xho","yor","zul"]},
              **{l: "mid" for l in ["afr","hin","ind","mar","ron","ukr"]}, **{l: "high" for l in HR}}
pnat = json.load(open(f"{ROOT}/data/processed/phase1/p_native.json"))
pref = json.load(open(f"{ROOT}/data/processed/phase1/p_en_ref.json"))
dec = json.load(open(f"{EX}/turn1_reanalysis/v2_20260713b/decomposition_table_v2.json"))

def sproj(p, n, r):
    v = [p[e]-n[e] for e in EMO]; u = [r[e]-n[e] for e in EMO]
    nu = math.sqrt(sum(x*x for x in u)); return sum(a*b for a, b in zip(v, u))/nu
def hr_lto(l):
    src = [x for x in HR if x != l]; return {e: st.mean(pnat[x][e] for x in src) for e in EMO}
def count_dist(path):
    seen, c = set(), {e: 0.0 for e in EMO}
    for line in open(path, "rb").read().decode().splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        if r["text_id"] in seen: continue
        seen.add(r["text_id"])
        if str(r.get("parse_success")).lower() != "true" or not isinstance(r.get("parsed"), dict): continue
        for e in EMO: c[e] += 1.0 if float(r["parsed"].get(e, 0)) > 0 else 0.0
    s = sum(c.values()); return {e: c[e]/s for e in EMO}

def analyse(rows, tier):
    out = {}
    for ref in ["go", "br", "hr"]:
        vals = [(r["lang"], r[ref]) for r in rows if not math.isnan(r[ref])]
        v = [x for _, x in vals]
        by = defaultdict(list)
        for l, x in vals: by[l].append(abs(x))
        ls = sorted(by); ordv = [{"low": 3, "mid": 2, "high": 1}[tier[l]] for l in ls]
        rho = spearmanr(ordv, [st.mean(by[l]) for l in ls])
        out[ref] = dict(n=len(v), mean_sp=st.mean(v), n_pos=sum(x > 0 for x in v),
                        wilcoxon_p=float(wilcoxon(v).pvalue), rho=float(rho.statistic), rho_p=float(rho.pvalue))
    return out

def rows_from(pdirs):
    rows = []
    for (m, l), p in pdirs.items():
        n = pnat[l]
        rows.append(dict(model=m, lang=l, go=sproj(p, n, pref),
                         br=sproj(p, n, pnat["eng"]) if l != "eng" else float("nan"), hr=sproj(p, n, hr_lto(l))))
    return rows

# (1) original p_direct values (as stored) + GPT per-text-normalized, old tier map -> reproduce
orig = {(r["model"], r["lang"]): r["p_direct"] for r in dec}
gdir = f"{EX}/gpt_annotator/results"
def pertext_dist(path):
    vals = []
    for line in open(path, "rb").read().decode().splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        if str(r.get("parse_success")).lower() != "true" or not isinstance(r.get("parsed"), dict): continue
        s = sum(float(r["parsed"].get(e, 0)) for e in EMO)
        if s > 0: vals.append({e: float(r["parsed"][e])/s for e in EMO})
    return {e: st.mean(x[e] for x in vals) for e in EMO}
langs = sorted({r["lang"] for r in dec})
orig.update({("gpt-5.4-mini", l): pertext_dist(f"{gdir}/gpt_{l}_direct.jsonl") for l in langs})
repro = analyse(rows_from(orig), OLD_TIER)
# (2) count-normalized for all models, paper tiers
fixed = {k: v for k, v in orig.items() if k[0] not in ("Aya-23-8B", "gpt-5.4-mini")}
fixed.update({("Aya-23-8B", l): count_dist(f"{BK}/phase1/inference/Aya-23-8B/{l}_direct.jsonl") for l in langs})
fixed.update({("gpt-5.4-mini", l): count_dist(f"{gdir}/gpt_{l}_direct.jsonl") for l in langs})
rows = rows_from(fixed)
res = dict(reproduced_original=repro, fixed_all8=analyse(rows, PAPER_TIER),
           fixed_open7=analyse([r for r in rows if r["model"] != "gpt-5.4-mini"], PAPER_TIER),
           fixed_gpt=analyse([r for r in rows if r["model"] == "gpt-5.4-mini"], PAPER_TIER),
           fixed_aya8b_mean_go=st.mean(r["go"] for r in rows if r["model"] == "Aya-23-8B"))
json.dump(res, open(f"{EX}/revision_R1/r1_reference_comparison_fixed.json", "w"), indent=2)
print(json.dumps(res, indent=1))
