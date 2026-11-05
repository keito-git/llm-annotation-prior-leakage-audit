#!/usr/bin/env python3
"""R2-C3: translation quality of the exact NLLB configuration used for Cond-translate.

Translates the first N FLORES-200 devtest sentences of each non-English study language
into English with facebook/nllb-200-distilled-600M (greedy decoding, forced eng_Latn BOS,
max_new_tokens=256, truncation 256 -- identical to phase1_inference.py except CPU/fp32)
and scores them against the English FLORES reference with chrF++ (sacrebleu).
CPU only, 2 threads.
"""
import json, os, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import sacrebleu

torch.set_num_threads(2)
ROOT = os.environ.get("PROJECT_ROOT", ".")
FLO = f"{ROOT}/data/raw/FLORES-200/flores200_dataset/devtest"
OUT = f"{ROOT}/LLMアノテータの支配言語バイアス監査_IPM特別号B/実験/revision_R1/r1_nllb_flores_quality.json"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
LANG_TO_FLORES = {
    "deu": "deu_Latn", "esp": "spa_Latn", "chn": "zho_Hans", "rus": "rus_Cyrl", "swe": "swe_Latn",
    "ptbr": "por_Latn", "hin": "hin_Deva", "mar": "mar_Deva", "ind": "ind_Latn", "afr": "afr_Latn",
    "ron": "ron_Latn", "ukr": "ukr_Cyrl", "hau": "hau_Latn", "yor": "yor_Latn", "ibo": "ibo_Latn",
    "kin": "kin_Latn", "swa": "swh_Latn", "xho": "xho_Latn", "zul": "zul_Latn", "jav": "jav_Latn",
    "sun": "sun_Latn", "tat": "tat_Cyrl"}

def read(code):
    with open(f"{FLO}/{code}.devtest", encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f][:N]

tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M").eval()
bos = tok.convert_tokens_to_ids("eng_Latn")
ref = read("eng_Latn")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for lang, code in LANG_TO_FLORES.items():
    if lang in res:
        continue
    t0 = time.time()
    src = read(code)
    tok.src_lang = code
    hyp = []
    for i in range(0, len(src), 16):
        enc = tok(src[i:i+16], return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            out = model.generate(**enc, forced_bos_token_id=bos, max_new_tokens=256)
        hyp += tok.batch_decode(out, skip_special_tokens=True)
    chrf = sacrebleu.corpus_chrf(hyp, [ref], word_order=2).score
    bleu = sacrebleu.corpus_bleu(hyp, [ref]).score
    res[lang] = {"flores": code, "n": len(src), "chrfpp": chrf, "bleu": bleu, "sec": time.time()-t0}
    json.dump(res, open(OUT, "w"), indent=2)
    print(lang, round(chrf, 1), round(bleu, 1), f"{time.time()-t0:.0f}s", flush=True)
print("DONE")
