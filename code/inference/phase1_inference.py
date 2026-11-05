"""
Phase 1 checkpoint-based LLM inference for 23 languages × 4 models × 2 conditions.

Protocol: v1.4  (2026-07-03)

Models (Phase 1 — small models)
--------------------------------
  Qwen/Qwen2.5-7B-Instruct       (shortname: Qwen2.5-7B)
  meta-llama/Llama-3.1-8B-Instruct (shortname: Llama-3.1-8B)
  google/gemma-2-9b-it            (shortname: Gemma-2-9B)
  CohereForAI/aya-23-8B           (shortname: Aya-23-8B)

Conditions
----------
  direct         : target-language prompt, native text
  translate      : NLLB → English, English prompt

Checkpoint
----------
  results/phase1/inference/{model_short}/{lang}_{condition}.jsonl
  Each file: one JSON line per text (200 lines when complete).
  Resume: if file has >= N_INFERENCE_TEXTS lines → skip.

Language execution order
------------------------
  Sanity group : eng, hin, hau  (for sanity check vs pilot P2)
  High-resource: deu, esp, chn, rus, swe, ptbr
  Mid-resource : mar, ind, afr, ron, ukr
  Low-resource : yor, ibo, kin, swa, xho, zul, jav, sun, tat

GPU: REQUIRED. Set CUDA_VISIBLE_DEVICES before running:
  CUDA_VISIBLE_DEVICES=0 python3 phase1_inference.py [--sanity_only]

Usage
-----
  # Full run (nohup):
  nohup CUDA_VISIBLE_DEVICES=0 python3 /root/lowres_emotion/scripts/phase1_inference.py \
        > /root/lowres_emotion/logs/phase1.log 2>&1 &

  # Sanity check (3 langs, 1 model only — compare vs pilot P2):
  CUDA_VISIBLE_DEVICES=0 python3 /root/lowres_emotion/scripts/phase1_inference.py --sanity_only

Date: 2026-07-03 (v1.4)
"""

from __future__ import annotations

# !! MUST be the very first executable line (before any torch import) !!
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import json
import re
import socket
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# ─────────────────────────────────────────────────────────────────────────────
# Paths (server-side absolute paths)
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR = Path("/root/lowres_emotion")
DATA_DIR = BASE_DIR / "data" / "phase1"
RESULTS_DIR = BASE_DIR / "results" / "phase1"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
SCRIPTS_DIR = BASE_DIR / "scripts"

for d in [DATA_DIR, RESULTS_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

INFERENCE_DIR = RESULTS_DIR / "inference"
AGGREGATE_DIR = RESULTS_DIR / "aggregate"
INFERENCE_DIR.mkdir(parents=True, exist_ok=True)
AGGREGATE_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
N_EMOTIONS = 6
N_INFERENCE_TEXTS = 200
BATCH_SIZE = 16
MAX_NEW_TOKENS = 120
# Minimum failed samples required before flagging bias_severe.
# With fewer failures the single-text distribution is not statistically reliable
# and JSD(failed, success) would spuriously exceed the 0.05 nats threshold.
MIN_BIAS_CHECK_N = 10

# Execution order: sanity group first, then high/mid/low
LANG_ORDER = [
    # Sanity (3 pilot langs — compare vs P2)
    "eng", "hin", "hau",
    # High-resource (remaining 6)
    "deu", "esp", "chn", "rus", "swe", "ptbr",
    # Mid-resource (remaining 5)
    "mar", "ind", "afr", "ron", "ukr",
    # Low-resource (remaining 9)
    "yor", "ibo", "kin", "swa", "xho", "zul", "jav", "sun", "tat",
]
assert len(LANG_ORDER) == 23

CONDITIONS = ["direct", "translate"]

# Model registry  (model_id, shortname, local_dir, is_gated)
MODELS = [
    {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "short": "Qwen2.5-7B",
        "local_dir": MODELS_DIR / "Qwen2.5-7B-Instruct",
        "is_gated": False,
    },
    {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "short": "Llama-3.1-8B",
        "local_dir": MODELS_DIR / "Llama-3.1-8B-Instruct",
        "is_gated": False,
    },
    {
        "model_id": "google/gemma-2-9b-it",
        "short": "Gemma-2-9B",
        "local_dir": MODELS_DIR / "Gemma-2-9B-it",
        "is_gated": True,
    },
    {
        "model_id": "CohereLabs/aya-23-8B",
        "short": "Aya-23-8B",
        "local_dir": MODELS_DIR / "Aya-23-8B",
        "is_gated": True,
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# NLLB translation configuration
# ─────────────────────────────────────────────────────────────────────────────

NLLB_MODEL_DIR = MODELS_DIR / "nllb-200-distilled-600M"
NLLB_MODEL_ID = "facebook/nllb-200-distilled-600M"
TARGET_LANG_NLLB = "eng_Latn"

# BRIGHTER lang → NLLB flores code
LANG_TO_FLORES: dict[str, str] = {
    "eng": "eng_Latn", "deu": "deu_Latn", "esp": "spa_Latn",
    "chn": "zho_Hans", "rus": "rus_Cyrl", "swe": "swe_Latn",
    "ptbr": "por_Latn", "hin": "hin_Deva", "mar": "mar_Deva",
    "ind": "ind_Latn", "afr": "afr_Latn", "ron": "ron_Latn",
    "ukr": "ukr_Cyrl", "hau": "hau_Latn", "yor": "yor_Latn",
    "ibo": "ibo_Latn", "kin": "kin_Latn", "swa": "swh_Latn",
    "xho": "xho_Latn", "zul": "zul_Latn", "jav": "jav_Latn",
    "sun": "sun_Latn", "tat": "tat_Cyrl",
}

# ─────────────────────────────────────────────────────────────────────────────
# Prompt templates
# ─────────────────────────────────────────────────────────────────────────────

_ENGLISH_INSTRUCTION = (
    "You are an emotion annotation assistant. "
    "Classify the following text by assigning a score of 0 or 1 to each of the 6 emotions: "
    "anger, disgust, fear, joy, sadness, surprise. "
    "A score of 1 means the emotion is clearly present; 0 means it is absent or unclear. "
    "Multiple emotions can be 1 simultaneously. "
    'Output ONLY a JSON object with exactly these 6 keys: '
    '{"anger": 0, "disgust": 0, "fear": 0, "joy": 0, "sadness": 0, "surprise": 0}. '
    "Do not add any explanation, comments, or extra text."
)

_LANG_NAMES: dict[str, str] = {
    "eng": "English", "deu": "German", "esp": "Spanish", "chn": "Chinese",
    "rus": "Russian", "swe": "Swedish", "ptbr": "Portuguese (Brazilian)",
    "hin": "Hindi", "mar": "Marathi", "ind": "Indonesian", "afr": "Afrikaans",
    "ron": "Romanian", "ukr": "Ukrainian", "hau": "Hausa", "yor": "Yoruba",
    "ibo": "Igbo", "kin": "Kinyarwanda", "swa": "Swahili", "xho": "Xhosa",
    "zul": "Zulu", "jav": "Javanese", "sun": "Sundanese", "tat": "Tatar",
}


def build_prompt_direct(text: str, lang: str) -> str:
    """Cond-direct: target-language text, English instruction."""
    lang_name = _LANG_NAMES.get(lang, lang)
    return (
        f"{_ENGLISH_INSTRUCTION}\n\n"
        f"[Text in {lang_name}]: {text}"
    )


def build_prompt_translate(translated_text: str) -> str:
    """Cond-translate: NLLB-translated English text, English instruction."""
    return (
        f"{_ENGLISH_INSTRUCTION}\n\n"
        f"[Text (machine-translated to English)]: {translated_text}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Output parser
# ─────────────────────────────────────────────────────────────────────────────

_JSON_PATTERN = re.compile(r'\{[^{}]*\}', re.DOTALL)


def parse_output(output: str) -> Optional[dict[str, int]]:
    """Extract and validate JSON emotion scores from model output.

    Returns dict with 6 integer keys or None on failure.
    """
    for match in _JSON_PATTERN.finditer(output):
        try:
            obj = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        if set(EMOTIONS).issubset(set(obj.keys())):
            result: dict[str, int] = {}
            valid = True
            for e in EMOTIONS:
                v = obj[e]
                if isinstance(v, (int, float)) and v in (0, 0.0, 1, 1.0):
                    result[e] = int(v)
                else:
                    valid = False
                    break
            if valid:
                return result
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Model download helpers
# ─────────────────────────────────────────────────────────────────────────────

def read_hf_token() -> Optional[str]:
    """Read HF_TOKEN from environment or ~/.cache/huggingface/token."""
    # Try env first (CI/container environments)
    token = os.environ.get("HF_TOKEN", "")
    if token:
        return token
    # Try HuggingFace cached token
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        return token_file.read_text().strip()
    return None


def ensure_model_downloaded(model_info: dict) -> bool:
    """Download model if not present in local_dir.

    Returns True if model is available, False if download failed.
    A failed download (e.g., GatedRepoError) is logged but does not crash the run.
    """
    local_dir = model_info["local_dir"]
    model_id = model_info["model_id"]
    short = model_info["short"]

    # Check if already downloaded (look for config.json)
    config_path = local_dir / "config.json"
    if config_path.exists():
        print(f"  [OK] {short} already at {local_dir}")
        return True

    print(f"  [DOWNLOAD] {short} ({model_id}) → {local_dir}")
    local_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    token = None
    if model_info.get("is_gated"):
        token = read_hf_token()
        if not token:
            print(f"  WARNING: No HF_TOKEN found. {short} may fail if gated.")

    t0 = time.time()
    try:
        snapshot_download(
            repo_id=model_id,
            local_dir=str(local_dir),
            ignore_patterns=["*.msgpack", "flax*", "tf_*", "*.ot"],
            token=token,
        )
        print(f"  [DONE] {short} downloaded in {time.time()-t0:.0f}s")
        return True
    except Exception as e:
        err_type = type(e).__name__
        print(f"  [SKIP] {short} download failed ({err_type}): {e}")
        print(f"  → {short} will be skipped in this run. Request HF access if gated.")
        # Remove potentially incomplete download directory
        if local_dir.exists() and not (local_dir / "config.json").exists():
            import shutil
            shutil.rmtree(str(local_dir), ignore_errors=True)
        return False


def ensure_nllb_downloaded() -> None:
    """Download NLLB-200-distilled-600M if not present."""
    config_path = NLLB_MODEL_DIR / "config.json"
    if config_path.exists():
        print(f"  [OK] NLLB already at {NLLB_MODEL_DIR}")
        return
    print(f"  [DOWNLOAD] NLLB → {NLLB_MODEL_DIR}")
    NLLB_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download
    t0 = time.time()
    snapshot_download(
        repo_id=NLLB_MODEL_ID,
        local_dir=str(NLLB_MODEL_DIR),
    )
    print(f"  [DONE] NLLB downloaded in {time.time()-t0:.0f}s")


# ─────────────────────────────────────────────────────────────────────────────
# Translation cache
# ─────────────────────────────────────────────────────────────────────────────

class TranslationCache:
    """Per-language NLLB translation cache stored as JSON."""

    def __init__(self, lang: str):
        self.lang = lang
        self.cache_dir = RESULTS_DIR / "translations"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / f"{lang}_translations.json"
        self._data: dict[str, str] = {}
        if self.cache_file.exists():
            self._data = json.loads(self.cache_file.read_text())

    def get(self, text: str) -> Optional[str]:
        return self._data.get(text)

    def set(self, text: str, translation: str) -> None:
        self._data[text] = translation

    def save(self) -> None:
        self.cache_file.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2)
        )

    def __len__(self) -> int:
        return len(self._data)


# ─────────────────────────────────────────────────────────────────────────────
# NLLB translator
# ─────────────────────────────────────────────────────────────────────────────

class NLLBTranslator:
    """Batch translator using NLLB-200-distilled-600M."""

    def __init__(self):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        print(f"  Loading NLLB from {NLLB_MODEL_DIR}...")
        self.tokenizer = AutoTokenizer.from_pretrained(str(NLLB_MODEL_DIR))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            str(NLLB_MODEL_DIR),
            torch_dtype=torch.float16,
        ).to("cuda")
        self.model.eval()
        # eng_Latn forced BOS token for translation target
        self._eng_bos_id = self.tokenizer.convert_tokens_to_ids("eng_Latn")
        print(f"  NLLB loaded. eng_Latn bos_id={self._eng_bos_id}")

    def translate(
        self,
        texts: list[str],
        source_lang: str,
        batch_size: int = 16,
    ) -> list[str]:
        """Translate texts from source_lang → English in batches."""
        self.tokenizer.src_lang = source_lang
        translations: list[str] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to("cuda")
            with torch.no_grad():
                out = self.model.generate(
                    **enc,
                    forced_bos_token_id=self._eng_bos_id,
                    max_new_tokens=256,
                )
            decoded = self.tokenizer.batch_decode(out, skip_special_tokens=True)
            translations.extend(decoded)
        return translations

    def unload(self):
        del self.model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print("  NLLB unloaded from VRAM.")


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def checkpoint_path(model_short: str, lang: str, condition: str) -> Path:
    p = INFERENCE_DIR / model_short
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{lang}_{condition}.jsonl"


def is_checkpoint_complete(model_short: str, lang: str, condition: str) -> bool:
    """Return True if checkpoint JSONL has >= N_INFERENCE_TEXTS lines."""
    cp = checkpoint_path(model_short, lang, condition)
    if not cp.exists():
        return False
    try:
        lines = [l.strip() for l in cp.read_text().splitlines() if l.strip()]
        return len(lines) >= N_INFERENCE_TEXTS
    except Exception:
        return False


def load_checkpoint_count(model_short: str, lang: str, condition: str) -> int:
    """Return number of completed records in checkpoint."""
    cp = checkpoint_path(model_short, lang, condition)
    if not cp.exists():
        return 0
    lines = [l.strip() for l in cp.read_text().splitlines() if l.strip()]
    return len(lines)


def append_checkpoint(
    model_short: str,
    lang: str,
    condition: str,
    records: list[dict],
) -> None:
    """Append records to checkpoint JSONL (incremental write)."""
    cp = checkpoint_path(model_short, lang, condition)
    with cp.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# LLM inference
# ─────────────────────────────────────────────────────────────────────────────

class LLMAnnotator:
    """Wraps a loaded CausalLM for batch annotation."""

    def __init__(self, model_info: dict):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.short = model_info["short"]
        local_dir = str(model_info["local_dir"])
        print(f"\n  Loading {self.short} from {local_dir}...")
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(
            local_dir, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Left-padding for decoder-only models (prevents position-dependent errors)
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        elapsed = time.time() - t0
        print(f"  {self.short} loaded in {elapsed:.1f}s")

    def annotate_batch(self, prompts: list[str]) -> list[str]:
        """Run batch inference; return raw string outputs."""
        # Build chat messages for each prompt
        chat_inputs: list[str] = []
        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            try:
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                # Fallback: plain text without chat template
                text = prompt
            chat_inputs.append(text)

        enc = self.tokenizer(
            chat_inputs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to("cuda")

        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,          # temperature=0 (greedy)
                temperature=None,         # suppress "do_sample=False but temperature set" warnings
                top_p=None,               # suppress "do_sample=False but top_p set" warnings
                top_k=None,               # suppress "do_sample=False but top_k set" warnings
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # Decode only the generated tokens (not the prompt)
        input_len = enc["input_ids"].shape[1]
        outputs: list[str] = []
        for i in range(len(prompts)):
            gen_ids = out[i, input_len:]
            decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            outputs.append(decoded)
        return outputs

    def unload(self):
        del self.model
        del self.tokenizer
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  {self.short} unloaded from VRAM.")


# ─────────────────────────────────────────────────────────────────────────────
# Per-(model, lang, condition) inference
# ─────────────────────────────────────────────────────────────────────────────

def run_inference_one_combo(
    annotator: LLMAnnotator,
    texts: list[dict],
    lang: str,
    condition: str,
    translated_texts: Optional[list[str]] = None,
) -> dict:
    """Run inference for one (model, lang, condition) combo.

    Returns:
        {
          'records': list[dict],  # one per text
          'n_parsed': int,
          'n_failed': int,
          'failed_text_ids': list[str],
        }
    """
    model_short = annotator.short
    records: list[dict] = []
    n_parsed = 0
    n_failed = 0
    failed_text_ids: list[str] = []

    # Resume from checkpoint
    already_done = load_checkpoint_count(model_short, lang, condition)
    if already_done > 0:
        print(f"    Resume: {already_done} records already in checkpoint.")
    texts_todo = texts[already_done:]

    if not texts_todo:
        print(f"    All {N_INFERENCE_TEXTS} texts already done (checkpoint complete).")
        return {"records": [], "n_parsed": 0, "n_failed": 0, "failed_text_ids": []}

    t_cond_start = time.time()
    batch_records: list[dict] = []

    for batch_start in range(0, len(texts_todo), BATCH_SIZE):
        batch = texts_todo[batch_start : batch_start + BATCH_SIZE]
        global_start = already_done + batch_start

        # Build prompts
        prompts: list[str] = []
        for i, item in enumerate(batch):
            if condition == "direct":
                prompts.append(build_prompt_direct(item["original_text"], lang))
            elif condition == "translate":
                if translated_texts is None:
                    raise ValueError("translated_texts must be provided for 'translate' condition")
                trans_idx = global_start + i
                prompts.append(build_prompt_translate(translated_texts[trans_idx]))
            else:
                raise ValueError(f"Unknown condition: {condition}")

        # Run model
        t_batch = time.time()
        raw_outputs = annotator.annotate_batch(prompts)
        batch_elapsed = time.time() - t_batch

        # Parse + record
        for i, (item, raw_out) in enumerate(zip(batch, raw_outputs)):
            parsed = parse_output(raw_out)
            rec = {
                "text_id": item["text_id"],
                "language": lang,
                "model": model_short,
                "condition": condition,
                "parsed": parsed,
                "raw_output": raw_out,
                "parse_success": parsed is not None,
            }
            batch_records.append(rec)
            if parsed is not None:
                n_parsed += 1
            else:
                n_failed += 1
                failed_text_ids.append(item["text_id"])

        print(
            f"    [{model_short}/{lang}/{condition}] "
            f"batch {global_start//BATCH_SIZE + 1}/{-(-len(texts_todo)//BATCH_SIZE)} "
            f"({batch_elapsed:.1f}s) "
            f"parsed={n_parsed} failed={n_failed}"
        )

        # Incremental checkpoint save
        append_checkpoint(model_short, lang, condition, batch_records)
        records.extend(batch_records)
        batch_records = []

    elapsed = time.time() - t_cond_start
    total = n_parsed + n_failed
    print(
        f"    DONE [{model_short}/{lang}/{condition}]: "
        f"{n_parsed}/{total} parsed ({100*n_parsed/max(1,total):.1f}%) "
        f"in {elapsed:.0f}s"
    )

    return {
        "records": records,
        "n_parsed": n_parsed,
        "n_failed": n_failed,
        "failed_text_ids": failed_text_ids,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Distribution aggregation
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_distribution(records: list[dict]) -> Optional[list[float]]:
    """Aggregate parsed records into a 6D emotion distribution (L1-normalized)."""
    valid_records = [r for r in records if r.get("parse_success") and r.get("parsed")]
    if not valid_records:
        return None
    counts = np.zeros(N_EMOTIONS, dtype=float)
    for r in valid_records:
        for i, e in enumerate(EMOTIONS):
            counts[i] += float(r["parsed"].get(e, 0))
    total = counts.sum()
    if total <= 0.0:
        return None
    return (counts / total).tolist()


def load_all_checkpoint_records(model_short: str, lang: str, condition: str) -> list[dict]:
    """Load all records from checkpoint JSONL."""
    cp = checkpoint_path(model_short, lang, condition)
    if not cp.exists():
        return []
    records: list[dict] = []
    for line in cp.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Bias check for parse failures
# ─────────────────────────────────────────────────────────────────────────────

def bias_check_parse_failures(
    texts: list[dict],
    all_records: list[dict],
) -> dict:
    """Check if parse-failed texts differ from successful texts in emotion dist.

    Compares P_native of failed vs. successful texts.
    A large difference would indicate selection bias.
    """
    text_by_id = {t["text_id"]: t for t in texts}
    failed_ids = {r["text_id"] for r in all_records if not r.get("parse_success")}
    success_ids = {r["text_id"] for r in all_records if r.get("parse_success")}

    def emotion_dist(ids: set) -> Optional[np.ndarray]:
        counts = np.zeros(N_EMOTIONS, dtype=float)
        n = 0
        for tid in ids:
            if tid in text_by_id:
                labels = text_by_id[tid].get("native_labels", {})
                for i, e in enumerate(EMOTIONS):
                    counts[i] += float(labels.get(e, 0))
                n += 1
        if n == 0:
            return None
        total = counts.sum()
        return counts / total if total > 0 else None

    failed_dist = emotion_dist(failed_ids)
    success_dist = emotion_dist(success_ids)

    result: dict = {
        "n_failed": len(failed_ids),
        "n_success": len(success_ids),
        "failed_dist": failed_dist.tolist() if failed_dist is not None else None,
        "success_dist": success_dist.tolist() if success_dist is not None else None,
    }

    if failed_dist is not None and success_dist is not None:
        # JSD between failed and success emotion distributions
        m = 0.5 * (failed_dist + success_dist)
        from scipy.special import rel_entr
        kl_fs = float(np.sum(rel_entr(failed_dist, m + 1e-40)))
        kl_sf = float(np.sum(rel_entr(success_dist, m + 1e-40)))
        jsd_bias = float(0.5 * (kl_fs + kl_sf))
        result["jsd_bias"] = jsd_bias
        # Only flag bias_severe when enough failed samples are available for a
        # statistically reliable estimate.  With n_failed < MIN_BIAS_CHECK_N,
        # a single unusual text can push JSD arbitrarily high (false positive).
        result["bias_severe"] = (jsd_bias > 0.05) and (len(failed_ids) >= MIN_BIAS_CHECK_N)
    else:
        result["jsd_bias"] = None
        result["bias_severe"] = None

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main execution
# ─────────────────────────────────────────────────────────────────────────────

def run_model(
    model_info: dict,
    phase1_texts: list[dict],
    lang_order: list[str],
    nllb_translator: NLLBTranslator,
    translation_caches: dict[str, TranslationCache],
) -> dict:
    """Run all (lang, condition) combos for one model. Returns summary dict."""
    model_short = model_info["short"]
    annotator = LLMAnnotator(model_info)

    model_summary: dict = {
        "model": model_short,
        "langs": {},
    }

    # Group texts by language
    texts_by_lang: dict[str, list[dict]] = {}
    for item in phase1_texts:
        lang = item["language"]
        if lang not in texts_by_lang:
            texts_by_lang[lang] = []
        texts_by_lang[lang].append(item)

    for lang in lang_order:
        if lang not in texts_by_lang:
            print(f"  WARNING: No texts for language {lang}. Skipping.")
            continue

        lang_texts = texts_by_lang[lang]
        print(f"\n  ── Language: {lang} ({len(lang_texts)} texts) ──")

        # Ensure translations cached for this language
        src_flores = LANG_TO_FLORES[lang]
        trans_cache = translation_caches.get(lang)
        translated_texts: Optional[list[str]] = None

        if src_flores != TARGET_LANG_NLLB:  # skip translation for English
            # Check if all texts are already translated
            needs_translation = [
                t for t in lang_texts if trans_cache.get(t["original_text"]) is None
            ]
            if needs_translation:
                print(f"    Translating {len(needs_translation)} texts ({lang} → eng)...")
                raw_texts = [t["original_text"] for t in needs_translation]
                translations = nllb_translator.translate(raw_texts, src_flores)
                for text, trans in zip(raw_texts, translations):
                    trans_cache.set(text, trans)
                trans_cache.save()
                print(f"    Translation done. Cache size: {len(trans_cache)}")
            else:
                print(f"    All {len(lang_texts)} translations cached.")

            translated_texts = [
                trans_cache.get(t["original_text"]) or t["original_text"]
                for t in lang_texts
            ]
        else:
            # English: "translate" condition uses original text directly
            translated_texts = [t["original_text"] for t in lang_texts]

        lang_summary: dict = {}

        for condition in CONDITIONS:
            if is_checkpoint_complete(model_short, lang, condition):
                print(f"    SKIP [{model_short}/{lang}/{condition}]: checkpoint complete")
                lang_summary[condition] = {"status": "checkpoint_complete"}
                continue

            print(f"    Running [{model_short}/{lang}/{condition}]...")
            result = run_inference_one_combo(
                annotator=annotator,
                texts=lang_texts,
                lang=lang,
                condition=condition,
                translated_texts=translated_texts,
            )
            lang_summary[condition] = {
                "n_parsed": result["n_parsed"],
                "n_failed": result["n_failed"],
                "failed_text_ids": result["failed_text_ids"],
                "status": "done",
            }

        # After both conditions done: compute bias check
        all_recs_direct = load_all_checkpoint_records(model_short, lang, "direct")
        all_recs_trans = load_all_checkpoint_records(model_short, lang, "translate")
        bias_direct = bias_check_parse_failures(lang_texts, all_recs_direct)
        bias_trans = bias_check_parse_failures(lang_texts, all_recs_trans)
        lang_summary["bias_check"] = {
            "direct": bias_direct,
            "translate": bias_trans,
        }

        # Parse rate warning
        for cond in CONDITIONS:
            cp_recs = load_all_checkpoint_records(model_short, lang, cond)
            n_total = len(cp_recs)
            n_ok = sum(1 for r in cp_recs if r.get("parse_success"))
            rate = n_ok / max(1, n_total)
            flag = " [LOW PARSE RATE <50% *]" if rate < 0.5 else ""
            lang_summary.setdefault(cond, {})["parse_rate"] = rate
            print(f"    Parse rate [{lang}/{cond}]: {n_ok}/{n_total} = {rate:.2%}{flag}")

        model_summary["langs"][lang] = lang_summary

    annotator.unload()
    return model_summary


def main(sanity_only: bool = False) -> None:
    """Run Phase 1 inference."""
    print("=" * 70)
    print("Phase 1 LLM Inference — 23 languages × 4 models × 2 conditions")
    if sanity_only:
        print("MODE: sanity_only (eng/hin/hau, first model only)")
    print("=" * 70)

    # GPU info
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("WARNING: CUDA not available!")

    # ── Load Phase 1 data ──
    texts_path = DATA_DIR / "phase1_texts.json"
    if not texts_path.exists():
        print(f"ERROR: {texts_path} not found. Run prepare_phase1_data.py first.")
        sys.exit(1)

    phase1_texts: list[dict] = json.loads(texts_path.read_text())
    print(f"Loaded {len(phase1_texts)} texts for {len(set(t['language'] for t in phase1_texts))} languages.")

    # ── Download models if needed ──
    print("\n[Model availability check]")
    ensure_nllb_downloaded()
    available_models: list[dict] = []
    skipped_models: list[str] = []
    for model_info in MODELS:
        ok = ensure_model_downloaded(model_info)
        if ok:
            available_models.append(model_info)
        else:
            skipped_models.append(model_info["short"])
        if sanity_only:
            break  # Only need first model (Qwen) for sanity check

    if skipped_models:
        print(f"\n  [WARNING] Skipped models (access denied or download failed):")
        for m in skipped_models:
            print(f"    - {m}")
        skip_note = AGGREGATE_DIR / "skipped_models.json"
        skip_note.write_text(
            json.dumps({"skipped": skipped_models, "reason": "HF gated access denied or download failed"}, indent=2)
        )

    # ── Load NLLB translator ──
    print("\n[Loading NLLB translator]")
    nllb_translator = NLLBTranslator()

    # ── Pre-warm translation caches ──
    print("\n[Initializing translation caches]")
    translation_caches: dict[str, TranslationCache] = {}
    for lang in LANG_ORDER:
        translation_caches[lang] = TranslationCache(lang)
        print(f"  {lang}: {len(translation_caches[lang])} cached translations")

    # ── Run models ──
    lang_order = ["eng", "hin", "hau"] if sanity_only else LANG_ORDER
    models_to_run = available_models[:1] if sanity_only else available_models

    all_summaries: list[dict] = []
    parse_failure_table: dict[str, dict[str, dict[str, float]]] = {}

    for model_info in models_to_run:
        print(f"\n{'='*70}")
        print(f"MODEL: {model_info['short']}")
        print(f"{'='*70}")

        model_summary = run_model(
            model_info=model_info,
            phase1_texts=phase1_texts,
            lang_order=lang_order,
            nllb_translator=nllb_translator,
            translation_caches=translation_caches,
        )
        all_summaries.append(model_summary)

        # Build parse failure table entry for this model
        for lang in lang_order:
            for cond in CONDITIONS:
                recs = load_all_checkpoint_records(model_info["short"], lang, cond)
                n_total = len(recs)
                n_fail = sum(1 for r in recs if not r.get("parse_success"))
                if lang not in parse_failure_table:
                    parse_failure_table[lang] = {}
                key = f"{model_info['short']}/{cond}"
                parse_failure_table[lang][key] = {
                    "n_total": n_total,
                    "n_fail": n_fail,
                    "fail_rate": n_fail / max(1, n_total),
                    "flag": n_fail / max(1, n_total) > 0.5,
                }

        # Save intermediate aggregate distributions
        _save_phase1_distributions(lang_order)

    # ── Final outputs ──
    _save_phase1_distributions(lang_order)

    # Parse failure table
    pft_path = AGGREGATE_DIR / "parse_failure_table.json"
    pft_path.write_text(
        json.dumps(parse_failure_table, ensure_ascii=False, indent=2)
    )
    print(f"\nParse failure table saved: {pft_path}")

    # Summary
    summary_path = AGGREGATE_DIR / "run_summary.json"
    summary_path.write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=2)
    )
    print(f"Run summary saved: {summary_path}")

    print("\n" + "=" * 70)
    print("Phase 1 inference COMPLETE.")
    print("=" * 70)


def _save_phase1_distributions(langs: list[str]) -> None:
    """Aggregate distributions from all checkpoints and save."""
    result: dict = {}
    for model_info in MODELS:
        mshort = model_info["short"]
        cp_dir = INFERENCE_DIR / mshort
        if not cp_dir.exists():
            continue
        for lang in langs:
            for cond in CONDITIONS:
                recs = load_all_checkpoint_records(mshort, lang, cond)
                if not recs:
                    continue
                dist = aggregate_distribution(recs)
                key = f"{lang}/{mshort}/{cond}"
                result[key] = {
                    "lang": lang,
                    "model": mshort,
                    "condition": cond,
                    "distribution": dist,
                    "n_valid": sum(1 for r in recs if r.get("parse_success")),
                    "n_total": len(recs),
                }
    dist_path = AGGREGATE_DIR / "phase1_distributions.json"
    dist_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1 LLM inference")
    parser.add_argument(
        "--sanity_only",
        action="store_true",
        help="Run only eng/hin/hau with Qwen for sanity check vs pilot P2.",
    )
    args = parser.parse_args()
    main(sanity_only=args.sanity_only)
