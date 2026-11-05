#!/usr/bin/env python3
"""R2-C3: relate language-wise D_trans (mean over the 7 open-weight models) to the measured
NLLB-200 translation quality (FLORES-200 devtest, xx->eng, chrF++). eng has no translation."""
import json, os
import numpy as np
from scipy.stats import spearmanr
B = os.path.expanduser("~/Desktop/研究/論文/低リソース感情AI/LLMアノテータの支配言語バイアス監査_IPM特別号B/実験")
dec = json.load(open(f"{B}/turn1_reanalysis/v2_20260713b/decomposition_table_v2.json"))
q = json.load(open(f"{B}/revision_R1/r1_nllb_flores_quality.json"))
dec = [r for r in dec if not r["model"].lower().startswith("gpt")]
langs = sorted(q)
dt = {l: float(np.mean([r["d_trans"] for r in dec if r["lang"] == l])) for l in langs}
dp = {l: float(np.mean([abs(r["d_prior"]) for r in dec if r["lang"] == l])) for l in langs}
tier = {r["lang"]: r["tier"] for r in dec}
c = [q[l]["chrfpp"] for l in langs]
def rk(x): return np.argsort(np.argsort(x)).astype(float)
def partial_spearman(x, y, z):
    rx, ry, rz = rk(x), rk(y), rk(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz); ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(np.corrcoef(ex, ey)[0, 1])
r1 = spearmanr(c, [dt[l] for l in langs]); r2 = spearmanr([dp[l] for l in langs], [dt[l] for l in langs])
pr = partial_spearman([dp[l] for l in langs], [dt[l] for l in langs], c)
by_tier = {t: dict(mean_chrfpp=float(np.mean([q[l]["chrfpp"] for l in langs if tier[l] == t])),
                   min_chrfpp=float(min(q[l]["chrfpp"] for l in langs if tier[l] == t)),
                   max_chrfpp=float(max(q[l]["chrfpp"] for l in langs if tier[l] == t)))
           for t in ["high", "mid", "low"]}
n_models = len({r["model"] for r in dec})
out = dict(n_langs=len(langs), n_models=n_models, chrfpp=q, by_tier=by_tier,
           spearman_chrf_dtrans=dict(rho=float(r1.statistic), p=float(r1.pvalue)),
           spearman_dprior_dtrans_22=dict(rho=float(r2.statistic), p=float(r2.pvalue)),
           partial_spearman_dprior_dtrans_given_chrf=pr)
json.dump(out, open(f"{B}/revision_R1/r1_dtrans_vs_mtquality.json", "w"), indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "chrfpp"}, indent=1))
for l in langs: print(l, tier[l], round(q[l]["chrfpp"], 1), round(dt[l], 4))
