#!/usr/bin/env python3
"""R1 (sample-level analysis) and R1/R2-C2 (instance-level ambiguity) for the B paper.

Uses the stored Cond-direct per-text outputs of the 7 open-weight models (23 languages x 200
texts) and the BRIGHTER native labels of the same texts. No new inference. CPU only.

(A) Sample-level agreement and error direction, all 23 languages:
    per-text exact match, micro-F1, per-emotion over/under-assignment, and the signed
    projection s_t of each text's error vector onto the language's reference direction
    v_ref(l) = P_EN_ref - P_native(l) (same v_ref as the main analysis).
(B) Instance-level ambiguity, 10 Tier-1 languages with annotator-level labels:
    per-text annotator disagreement H(t) = mean_e binary entropy of the annotators' votes.
    Directional leakage is re-tested on unanimous texts (H(t) = 0) only.
(C) Corrected Option A vs Option B consistency check (annotator presence handled).
"""
from __future__ import annotations
import csv, glob, json, math, os, statistics as st
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon, spearmanr, binomtest

ROOT = os.environ.get("PROJECT_ROOT", ".")
BK = f"{ROOT}/gpu_server_backup_20260709/results"
OUTD = f"{ROOT}/LLMアノテータの支配言語バイアス監査_IPM特別号B/実験/revision_R1"
EMO = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
MODELS = {
    "Qwen-2.5-7B": f"{BK}/phase1/inference/Qwen2.5-7B",
    "Llama-3.1-8B": f"{BK}/phase1/inference/Llama-3.1-8B",
    "Gemma-2-9B": f"{BK}/phase1/inference/Gemma-2-9B",
    "Aya-23-8B": f"{BK}/phase1/inference/Aya-23-8B",
    "Gemma-2-27B": f"{BK}/phase2/inference/Gemma-2-27B",
    "Aya-23-35B": f"{BK}/phase2/inference/Aya-23-35B",
    "Llama-3.1-70B": f"{BK}/phase3/inference/Llama-3.1-70B",
}
TIER = {**{l: "high" for l in ["chn", "deu", "eng", "esp", "ptbr", "rus", "swe"]},
        **{l: "mid" for l in ["afr", "hin", "ind", "mar", "ron", "ukr"]},
        **{l: "low" for l in ["hau", "ibo", "jav", "kin", "sun", "swa", "tat", "xho", "yor", "zul"]}}
TIER1 = ["afr", "chn", "deu", "esp", "hin", "mar", "ptbr", "ron", "swe", "ukr"]
EMO_ALIAS = {"bucurie": "joy", "dezgust": "disgust", "frica": "fear", "furie": "anger",
             "surpriza": "surprise", "tristete": "sadness"}

texts = json.load(open(f"{ROOT}/data/processed/phase1/phase1_texts.json"))
pnat = json.load(open(f"{ROOT}/data/processed/phase1/p_native.json"))
pref = json.load(open(f"{ROOT}/data/processed/phase1/p_en_ref.json"))
LANGS = sorted({t["language"] for t in texts})
by_id = {t["text_id"]: t for t in texts}


def vec(d):
    return np.array([float(d[e]) for e in EMO])


def norm1(v):
    s = v.sum()
    return v / s if s > 0 else None


def vref(lang):
    return vec(pref) - vec(pnat[lang])


def load(model_dir, lang):
    """First occurrence per text_id (Aya-23-8B double-write guard), parse-success only."""
    out = {}
    with open(f"{model_dir}/{lang}_direct.jsonl", "rb") as f:
        for line in f.read().decode("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            tid = r["text_id"]
            if tid in out:
                continue
            ok = r.get("parse_success") in (True, "True")
            p = r.get("parsed")
            if isinstance(p, str):
                try:
                    p = json.loads(p)
                except Exception:
                    try:
                        p = eval(p, {"__builtins__": {}})
                    except Exception:
                        p = None
            if not ok or not isinstance(p, dict) or not all(e in p for e in EMO):
                out[tid] = None
            else:
                out[tid] = np.array([1.0 if float(p[e]) > 0 else 0.0 for e in EMO])
    return out


# ---------------- annotator-level labels (Tier-1) ----------------
def tkey(txt):
    """phase1 texts are lower-cased/normalized; match on NFKC lower-cased alphanumerics only."""
    import re, unicodedata
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", txt or "").lower())


def disagreement_by_text(lang):
    files = glob.glob(f"{ROOT}/data/raw/BRIGHTER/individual_labels/{lang}/*.csv")
    votes = defaultdict(lambda: defaultdict(dict))  # text -> annot -> emo -> 0/1
    present = defaultdict(set)
    for fp in files:
        with open(fp, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            cols = [c for c in rd.fieldnames if c.strip().lower().startswith("annotator")]
            for row in rd:
                txt = tkey(row.get("text") if row.get("text") is not None else row.get("text_content"))
                emo = EMO_ALIAS.get((row.get("emotion") or "").strip().lower(),
                                    (row.get("emotion") or "").strip().lower())
                for c in cols:
                    v = (row.get(c) or "").strip()
                    if v == "":
                        continue
                    present[txt].add(c)
                    if emo in EMO:
                        try:
                            votes[txt][c][emo] = 1 if float(v) > 0 else 0
                        except ValueError:
                            votes[txt][c][emo] = 1
    res = {}
    for txt, ann in present.items():
        if len(ann) < 2:
            continue
        hs = []
        for e in EMO:
            vs = [votes[txt][a].get(e, 0) for a in ann]
            p = sum(vs) / len(vs)
            hs.append(0.0 if p in (0.0, 1.0) else -p * math.log2(p) - (1 - p) * math.log2(1 - p))
        res[txt] = (float(np.mean(hs)), len(ann))
    return res


def jsd(p, q):
    m = (p + q) / 2
    kl = lambda a, b: float(np.sum([x * math.log2(x / y) for x, y in zip(a, b) if x > 0]))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# ---------------- (A) sample-level, all languages ----------------
rows = []
over = defaultdict(list)  # (tier, emo) -> LLM rate - native rate per pair
sanity = {}
for m, d in MODELS.items():
    sp_corpus, sp_count = [], []
    for lang in LANGS:
        llm = load(d, lang)
        u = vref(lang)
        un = u / np.linalg.norm(u)
        exact, tp, fp, fn, s_err, n_err, n_ok = 0, 0, 0, 0, [], 0, 0
        llm_rate, nat_rate, dists = np.zeros(6), np.zeros(6), []
        for tid, y in llm.items():
            if y is None:
                continue
            g = vec(by_id[tid]["native_labels"])
            g = (g > 0).astype(float)
            n_ok += 1
            exact += int(np.array_equal(y, g))
            tp += float((y * g).sum()); fp += float((y * (1 - g)).sum()); fn += float(((1 - y) * g).sum())
            llm_rate += y; nat_rate += g
            yn, gn = norm1(y), norm1(g)
            if yn is not None:
                dists.append(yn)
            if yn is not None and gn is not None and not np.array_equal(y, g):
                n_err += 1
                s_err.append(float((yn - gn) @ un))
        llm_rate /= n_ok; nat_rate /= n_ok
        for i, e in enumerate(EMO):
            over[(TIER[lang], e)].append(float(llm_rate[i] - nat_rate[i]))
        cnt = np.sum([y for y in llm.values() if y is not None], axis=0)
        sp_count.append(float((cnt / cnt.sum() - vec(pnat[lang])) @ u / np.linalg.norm(u)))
        p_llm = np.mean(dists, axis=0)
        sp_corpus.append(float((p_llm - vec(pnat[lang])) @ u / np.linalg.norm(u)))
        rows.append(dict(model=m, lang=lang, tier=TIER[lang], n_ok=n_ok, exact=exact / n_ok,
                         micro_f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan"),
                         n_err_both_nonzero=n_err,
                         frac_err_toward_ref=float(np.mean([s > 0 for s in s_err])) if s_err else float("nan"),
                         mean_s_err=float(np.mean(s_err)) if s_err else float("nan")))
    sanity[m] = dict(per_text_norm=float(np.mean(sp_corpus)), count_norm=float(np.mean(sp_count)))

summary_A = {}
for tier in ["low", "mid", "high", "all"]:
    sel = [r for r in rows if tier == "all" or r["tier"] == tier]
    summary_A[tier] = dict(
        n_pairs=len(sel),
        exact_match=float(np.mean([r["exact"] for r in sel])),
        micro_f1=float(np.mean([r["micro_f1"] for r in sel])),
        frac_err_toward_ref=float(np.nanmean([r["frac_err_toward_ref"] for r in sel])),
        mean_s_err=float(np.nanmean([r["mean_s_err"] for r in sel])),
        pairs_majority_err_toward_ref=int(sum(r["frac_err_toward_ref"] > 0.5 for r in sel)),
    )
per_model_A = {m: dict(exact=float(np.mean([r["exact"] for r in rows if r["model"] == m])),
                       micro_f1=float(np.mean([r["micro_f1"] for r in rows if r["model"] == m])),
                       frac_err_toward_ref=float(np.nanmean([r["frac_err_toward_ref"] for r in rows if r["model"] == m])))
               for m in MODELS}
over_A = {f"{t}|{e}": float(np.mean(v)) for (t, e), v in over.items()}
# sign test: per pair, is the majority of erroneous texts toward the reference?
fr = [r["frac_err_toward_ref"] for r in rows if not math.isnan(r["frac_err_toward_ref"])]
w_frac = wilcoxon([x - 0.5 for x in fr], alternative="greater")

# ---------------- (B) instance-level ambiguity, Tier-1 ----------------
dis = {lang: disagreement_by_text(lang) for lang in TIER1}
B_rows, coverage = [], {}
for lang in TIER1:
    lt = [t for t in texts if t["language"] == lang]
    matched = {t["text_id"]: dis[lang].get(tkey(t["original_text"])) for t in lt}
    coverage[lang] = dict(n_texts=len(lt), n_matched=sum(v is not None for v in matched.values()),
                          n_unanimous=sum(v is not None and v[0] == 0 for v in matched.values()))
    u = vref(lang); un = u / np.linalg.norm(u)
    for m, d in MODELS.items():
        llm = load(d, lang)
        grp = {"unan": [], "disag": []}
        sub = {"unan": ([], []), "disag": ([], [])}
        for tid, y in llm.items():
            if y is None or matched.get(tid) is None:
                continue
            g = (vec(by_id[tid]["native_labels"]) > 0).astype(float)
            key = "unan" if matched[tid][0] == 0 else "disag"
            yn, gn = norm1(y), norm1(g)
            # subset corpus distributions use the count-normalized convention of the main analysis
            sub[key][0].append(y)
            sub[key][1].append(g)
            if yn is not None and gn is not None:
                grp[key].append(float((yn - gn) @ un))
        rec = dict(model=m, lang=lang)
        for key in grp:
            rec[f"n_{key}"] = len(grp[key])
            rec[f"mean_s_{key}"] = float(np.mean(grp[key])) if grp[key] else float("nan")
            # subset corpus-level signed projection (subset native distribution, same reference)
            if sub[key][0] and sub[key][1]:
                cl, cn = np.sum(sub[key][0], axis=0), np.sum(sub[key][1], axis=0)
                pl, pn = cl / cl.sum(), cn / cn.sum()
                ur = vec(pref) - pn
                rec[f"dprior_subset_{key}"] = float((pl - pn) @ ur / np.linalg.norm(ur))
            else:
                rec[f"dprior_subset_{key}"] = float("nan")
        B_rows.append(rec)

def wpos(x):
    x = [v for v in x if not math.isnan(v)]
    return dict(n=len(x), mean=float(np.mean(x)), n_pos=int(sum(v > 0 for v in x)),
                wilcoxon_p_greater=float(wilcoxon(x, alternative="greater").pvalue))

summary_B = dict(
    coverage=coverage,
    mean_s_unanimous=wpos([r["mean_s_unan"] for r in B_rows]),
    dprior_subset_unanimous=wpos([r["dprior_subset_unan"] for r in B_rows]),
    dprior_subset_disagreement=wpos([r["dprior_subset_disag"] for r in B_rows]),
    per_model_unanimous={m: wpos([r["dprior_subset_unan"] for r in B_rows if r["model"] == m]) for m in MODELS},
)
pairs = [(r["dprior_subset_unan"], r["dprior_subset_disag"]) for r in B_rows
         if not math.isnan(r["dprior_subset_unan"]) and not math.isnan(r["dprior_subset_disag"])]
summary_B["unan_vs_disag_paired"] = dict(
    n=len(pairs), mean_unan=float(np.mean([a for a, b in pairs])), mean_disag=float(np.mean([b for a, b in pairs])),
    wilcoxon_two_sided_p=float(wilcoxon([a - b for a, b in pairs]).pvalue))

# ---------------- (C) corrected Option A vs Option B ----------------
U = np.ones(6) / 6
optA = {lang: float(np.mean([v[0] for v in dis[lang].values()])) for lang in TIER1}
optB = {lang: jsd(vec(pnat[lang]) / vec(pnat[lang]).sum(), U) for lang in TIER1}
rhoC = spearmanr([optA[l] for l in TIER1], [optB[l] for l in TIER1])
summary_C = dict(optionA=optA, optionB=optB, spearman_rho=float(rhoC.statistic), p=float(rhoC.pvalue))

out = dict(sanity_corpus_sp_GoEmotions=sanity, A_tier=summary_A, A_model=per_model_A,
           A_overassign=over_A, A_wilcoxon_frac_gt_half=dict(n=len(fr), p=float(w_frac.pvalue)),
           A_rows=rows, B=summary_B, B_rows=B_rows, C=summary_C)
json.dump(out, open(f"{OUTD}/r1_instance_level.json", "w"), indent=2)
print(json.dumps(dict(sanity=sanity, A_tier=summary_A, A_model=per_model_A,
                      A_w=out["A_wilcoxon_frac_gt_half"],
                      B={k: v for k, v in summary_B.items()}, C=summary_C), indent=1))
