#!/usr/bin/env python3
"""R2-C6: why is anchoring inconsistent? Relate the k=0 -> k=16 change to (i) the zero-shot
leakage level and (ii) the zero-shot sample-level agreement (micro-F1) of the same
model-language cell. Uses the stored H3 results and r1_instance_level.json; no inference."""
import json, os
from scipy.stats import spearmanr
B = os.path.expanduser("~/Desktop/研究/論文/低リソース感情AI/LLMアノテータの支配言語バイアス監査_IPM特別号B/実験")
h3 = json.load(open(f"{B}/turn1_reanalysis/v2_20260713b/h3_anchoring_v2.json"))["test_results"]
inst = json.load(open(f"{B}/revision_R1/r1_instance_level.json"))["A_rows"]
name = {"Qwen2.5-7B": "Qwen-2.5-7B"}
f1 = {(r["model"], r["lang"]): r["micro_f1"] for r in inst}
k0 = [t["mean_k0"] for t in h3]; dl = [t["delta"] for t in h3]
F = [f1[(name.get(t["model"], t["model"]), t["lang"])] for t in h3]
r1 = spearmanr(k0, dl); r2 = spearmanr(F, dl)
low = [t for t in h3 if t["tier"] == "low"]
r3 = spearmanr([t["mean_k0"] for t in low], [t["delta"] for t in low])
out = dict(n=len(h3), rho_k0_vs_delta=r1.statistic, p_k0_vs_delta=r1.pvalue,
           rho_microF1_vs_delta=r2.statistic, p_microF1_vs_delta=r2.pvalue,
           low_only=dict(n=len(low), rho=r3.statistic, p=r3.pvalue),
           sig_cells_k0_mean=sum(t["mean_k0"] for t in h3 if t["significant_holm"]) / max(1, sum(t["significant_holm"] for t in h3)),
           nonsig_cells_k0_mean=sum(t["mean_k0"] for t in h3 if not t["significant_holm"]) / sum(not t["significant_holm"] for t in h3),
           cells_k0_gt_0p4=[(t["model"], t["lang"], round(t["mean_k0"], 3), round(t["delta"], 3), t["significant_holm"]) for t in h3 if t["mean_k0"] > 0.4],
           per_model_mean_k0={m: sum(t["mean_k0"] for t in h3 if t["model"] == m) / 6 for m in {t["model"] for t in h3}},
           per_model_mean_delta={m: sum(t["delta"] for t in h3 if t["model"] == m) / 6 for m in {t["model"] for t in h3}})
json.dump(out, open(f"{B}/revision_R1/r1_h3_heterogeneity.json", "w"), indent=2)
print(json.dumps(out, indent=1))
