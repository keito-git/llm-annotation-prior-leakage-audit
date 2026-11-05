"""
Phase 2 checkpoint-based LLM inference for 23 languages × 2 models × 2 conditions.

Protocol: v1.5  (2026-07-05)

Models (Phase 2 — large models)
---------------------------------
  google/gemma-2-27b-it             (shortname: Gemma-2-27B)   bf16  ~54GB  ACTIVE
  CohereForAI/aya-23-35B            (shortname: Aya-23-35B)    int8  ~35GB  PENDING_GATE

Conditions
----------
  direct         : target-language prompt, native text
  translate      : NLLB → English, English prompt

Checkpoint
----------
  results/phase2/inference/{model_short}/{lang}_{condition}.jsonl
  Each file: one JSON line per text (200 lines when complete).
  Resume: if file has >= N_INFERENCE_TEXTS lines → skip.

Translation cache reuse
-----------------------
  NLLB translations from Phase 1 are reused.
  Cache location: results/phase1/translations/ (read-only in Phase 2).
  If a translation is missing (edge case), NLLB will translate on-demand.

GPU: REQUIRED. CUDA_VISIBLE_DEVICES is set programmatically as the first
     executable statement.

Usage
-----
  # Full run (nohup):
  nohup python3 /root/lowres_emotion/scripts/phase2_inference.py \
        > /root/lowres_emotion/logs/phase2.log 2>&1 &

  # Dry-run check (no inference, just model download + env log):
  python3 /root/lowres_emotion/scripts/phase2_inference.py --dry_run

Date: 2026-07-05 (v1.5)
"""

from __future__ import annotations

# !! MUST be the very first executable line (before any torch import) !!
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import hashlib
import json
import re
import socket
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# ─────────────────────────────────────────────────────────────────────────────
# Paths (server-side absolute paths)
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR = Path("/root/lowres_emotion")
# Phase 2 reuses Phase 1 texts and translation cache (same 200 texts/lang)
DATA_DIR = BASE_DIR / "data" / "phase1"
P1_RESULTS_DIR = BASE_DIR / "results" / "phase1"   # for translation cache reuse
RESULTS_DIR = BASE_DIR / "results" / "phase2"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

for d in [DATA_DIR, RESULTS_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

INFERENCE_DIR = RESULTS_DIR / "inference"
AGGREGATE_DIR = RESULTS_DIR / "aggregate"
INFERENCE_DIR.mkdir(parents=True, exist_ok=True)
AGGREGATE_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

PHASE = 2
PROTOCOL_VERSION = "v1.5"
EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
N_EMOTIONS = 6
N_INFERENCE_TEXTS = 200
BATCH_SIZE = 8          # reduced from Phase 1 (16) to accommodate 27B bf16 model
MAX_NEW_TOKENS = 120
MIN_BIAS_CHECK_N = 10   # minimum failed samples for bias_severe flag

# Execution order: sanity group first, then high/mid/low
LANG_ORDER = [
    # Sanity (3 pilot langs)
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

# Model registry — Phase 2 large models
#   pending_gate=True: download will be attempted; graceful skip on GatedRepoError.
#   quantization="int8": load with bitsandbytes int8 (requires bitsandbytes>=0.41).
MODELS = [
    {
        "model_id": "google/gemma-2-27b-it",
        "short": "Gemma-2-27B",
        "local_dir": MODELS_DIR / "Gemma-2-27B-it",
        "is_gated": True,
        "pending_gate": False,      # Gemma license already approved in Phase 1
        "quantization": None,       # bf16 fits in 97GB GPU
    },
    {
        "model_id": "CohereLabs/aya-23-35B",
        "short": "Aya-23-35B",
        "local_dir": MODELS_DIR / "Aya-23-35B",
        "is_gated": True,
        "pending_gate": False,      # PI approved 2026-07-06; CohereLabs/aya-23-35B gated=auto confirmed
        "quantization": "int8",     # int8 quantization (~35GB); bitsandbytes smoke test runs first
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
# Prompt templates  (identical to Phase 1)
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
    token = os.environ.get("HF_TOKEN", "")
    if token:
        return token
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

    # pending_gate: skip download attempt immediately
    if model_info.get("pending_gate", False):
        print(f"  [SKIP] {short}: pending_gate=True (awaiting PI HF access approval)")
        return False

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
        print(f"  → {short} will be skipped in this run.")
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


def smoke_test_bitsandbytes() -> bool:
    """Verify bitsandbytes is functional for int8 quantization.

    Returns True if bitsandbytes works, False otherwise.
    Called only when an int8 model is about to be loaded.
    """
    try:
        import bitsandbytes as bnb  # noqa: F401
        # Quick smoke test: create a tiny int8 linear layer
        test_linear = bnb.nn.Linear8bitLt(4, 4, has_fp16_weights=False)
        x = torch.randn(1, 4, dtype=torch.float16).cuda()
        test_linear = test_linear.cuda()
        _ = test_linear(x)
        print("  [OK] bitsandbytes int8 smoke test passed.")
        return True
    except Exception as e:
        print(f"  [WARN] bitsandbytes int8 smoke test FAILED: {e}")
        print("  → int8 quantization unavailable. Aya-23-35B will be skipped.")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Translation cache  (reuses Phase 1 cache)
# ─────────────────────────────────────────────────────────────────────────────

class TranslationCache:
    """Per-language NLLB translation cache.

    Phase 2 reads from Phase 1 cache (P1_RESULTS_DIR/translations/); new
    translations are written to RESULTS_DIR/translations/ to avoid modifying
    Phase 1 artifacts.
    """

    def __init__(self, lang: str):
        self.lang = lang
        # Phase 1 cache (read source)
        self._p1_file = P1_RESULTS_DIR / "translations" / f"{lang}_translations.json"
        # Phase 2 cache (write target)
        p2_cache_dir = RESULTS_DIR / "translations"
        p2_cache_dir.mkdir(parents=True, exist_ok=True)
        self._p2_file = p2_cache_dir / f"{lang}_translations.json"
        # Load Phase 1 cache as base
        self._data: dict[str, str] = {}
        if self._p1_file.exists():
            self._data = json.loads(self._p1_file.read_text())
        # Overlay Phase 2 updates (if any)
        if self._p2_file.exists():
            p2_updates = json.loads(self._p2_file.read_text())
            self._data.update(p2_updates)

    def get(self, text: str) -> Optional[str]:
        return self._data.get(text)

    def set(self, text: str, translation: str) -> None:
        self._data[text] = translation

    def save(self) -> None:
        """Save only to Phase 2 location (never overwrite Phase 1)."""
        self._p2_file.write_text(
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
        self._eng_bos_id = self.tokenizer.convert_tokens_to_ids("eng_Latn")
        print(f"  NLLB loaded. eng_Latn bos_id={self._eng_bos_id}")

    def translate(
        self,
        texts: list[str],
        source_lang: str,
        batch_size: int = 16,
    ) -> list[str]:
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
    cp = checkpoint_path(model_short, lang, condition)
    if not cp.exists():
        return False
    try:
        lines = [l.strip() for l in cp.read_text().splitlines() if l.strip()]
        return len(lines) >= N_INFERENCE_TEXTS
    except Exception:
        return False


def load_checkpoint_count(model_short: str, lang: str, condition: str) -> int:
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
    cp = checkpoint_path(model_short, lang, condition)
    with cp.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_all_checkpoint_records(model_short: str, lang: str, condition: str) -> list[dict]:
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
# LLM inference
# ─────────────────────────────────────────────────────────────────────────────

class LLMAnnotator:
    """Wraps a loaded CausalLM for batch annotation."""

    def __init__(self, model_info: dict):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.short = model_info["short"]
        local_dir = str(model_info["local_dir"])
        quantization = model_info.get("quantization")
        print(f"\n  Loading {self.short} from {local_dir}...")
        if quantization:
            print(f"  Quantization: {quantization}")
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(
            local_dir, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Left-padding for decoder-only models
        self.tokenizer.padding_side = "left"

        # Load model (bf16 or int8)
        if quantization == "int8":
            self.model = AutoModelForCausalLM.from_pretrained(
                local_dir,
                load_in_8bit=True,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                local_dir,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
        self.model.eval()
        elapsed = time.time() - t0

        # Log GPU memory after loading
        if torch.cuda.is_available():
            mem_used = torch.cuda.memory_allocated() / 1e9
            mem_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(
                f"  {self.short} loaded in {elapsed:.1f}s  "
                f"(VRAM used: {mem_used:.1f}/{mem_total:.1f} GB)"
            )
        else:
            print(f"  {self.short} loaded in {elapsed:.1f}s")

    def annotate_batch(self, prompts: list[str]) -> list[str]:
        """Run batch inference; return raw string outputs."""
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
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.pad_token_id,
            )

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
    """Run inference for one (model, lang, condition) combo."""
    model_short = annotator.short
    records: list[dict] = []
    n_parsed = 0
    n_failed = 0
    failed_text_ids: list[str] = []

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

        t_batch = time.time()
        raw_outputs = annotator.annotate_batch(prompts)
        batch_elapsed = time.time() - t_batch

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

        n_batches = -(-len(texts_todo) // BATCH_SIZE)  # ceiling division
        print(
            f"    [{model_short}/{lang}/{condition}] "
            f"batch {global_start // BATCH_SIZE + 1}/{n_batches} "
            f"({batch_elapsed:.1f}s) "
            f"parsed={n_parsed} failed={n_failed}"
        )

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


# ─────────────────────────────────────────────────────────────────────────────
# Bias check for parse failures
# ─────────────────────────────────────────────────────────────────────────────

def bias_check_parse_failures(
    texts: list[dict],
    all_records: list[dict],
) -> dict:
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
        m = 0.5 * (failed_dist + success_dist)
        from scipy.special import rel_entr
        kl_fs = float(np.sum(rel_entr(failed_dist, m + 1e-40)))
        kl_sf = float(np.sum(rel_entr(success_dist, m + 1e-40)))
        jsd_bias = float(0.5 * (kl_fs + kl_sf))
        result["jsd_bias"] = jsd_bias
        result["bias_severe"] = (jsd_bias > 0.05) and (len(failed_ids) >= MIN_BIAS_CHECK_N)
    else:
        result["jsd_bias"] = None
        result["bias_severe"] = None

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Environment manifest
# ─────────────────────────────────────────────────────────────────────────────

def save_env_manifest() -> None:
    """Save environment log for reproducibility."""
    # GPU info
    gpu_name = "CUDA_not_available"
    gpu_uuid = "N/A"
    gpu_mem_gb = 0.0
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=gpu_uuid", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            )
            gpu_uuid = result.stdout.strip().split("\n")[0]
        except Exception:
            gpu_uuid = "query_failed"
        gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

    # Data hash
    texts_path = DATA_DIR / "phase1_texts.json"
    data_hash_prefix = "N/A"
    if texts_path.exists():
        h = hashlib.sha256(texts_path.read_bytes()).hexdigest()
        data_hash_prefix = h[:16]

    manifest = {
        "phase": PHASE,
        "protocol_version": PROTOCOL_VERSION,
        "run_pid": os.getpid(),
        "run_start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "N/A",
        "gpu_name": gpu_name,
        "gpu_mem_gb": round(gpu_mem_gb, 1),
        "gpu_uuid": gpu_uuid,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "not_set"),
        "python_version": sys.version,
        "phase1_texts_sha256_prefix": data_hash_prefix,
        "batch_size": BATCH_SIZE,
        "n_inference_texts": N_INFERENCE_TEXTS,
        "models": [
            {
                "short": m["short"],
                "model_id": m["model_id"],
                "quantization": m.get("quantization"),
                "pending_gate": m.get("pending_gate", False),
            }
            for m in MODELS
        ],
    }

    out = AGGREGATE_DIR / "env_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"  env_manifest saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Per-model runner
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

    model_summary: dict = {"model": model_short, "langs": {}}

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

        src_flores = LANG_TO_FLORES[lang]
        trans_cache = translation_caches.get(lang)
        translated_texts: Optional[list[str]] = None

        if src_flores != TARGET_LANG_NLLB:
            needs_translation = [
                t for t in lang_texts if trans_cache.get(t["original_text"]) is None
            ]
            if needs_translation:
                print(f"    Translating {len(needs_translation)} texts ({lang} → eng) [cache miss]...")
                raw_texts = [t["original_text"] for t in needs_translation]
                translations = nllb_translator.translate(raw_texts, src_flores)
                for text, trans in zip(raw_texts, translations):
                    trans_cache.set(text, trans)
                trans_cache.save()
                print(f"    Translation done. Cache size: {len(trans_cache)}")
            else:
                print(f"    All {len(lang_texts)} translations cached (Phase 1 reuse).")

            translated_texts = [
                trans_cache.get(t["original_text"]) or t["original_text"]
                for t in lang_texts
            ]
        else:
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

        # Bias check after both conditions
        all_recs_direct = load_all_checkpoint_records(model_short, lang, "direct")
        all_recs_trans = load_all_checkpoint_records(model_short, lang, "translate")
        bias_direct = bias_check_parse_failures(lang_texts, all_recs_direct)
        bias_trans = bias_check_parse_failures(lang_texts, all_recs_trans)
        lang_summary["bias_check"] = {"direct": bias_direct, "translate": bias_trans}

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


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate distributions
# ─────────────────────────────────────────────────────────────────────────────

def _save_phase2_distributions(langs: list[str], available_models: list[dict]) -> None:
    """Aggregate distributions from all checkpoints and save to phase2 aggregate."""
    result: dict = {}
    for model_info in available_models:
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
    dist_path = AGGREGATE_DIR / "phase2_distributions.json"
    dist_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"  Distributions saved: {dist_path} ({len(result)} entries)")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(dry_run: bool = False) -> None:
    """Run Phase 2 inference."""
    print("=" * 70)
    print("Phase 2 LLM Inference — 23 languages × large models × 2 conditions")
    print(f"Protocol: {PROTOCOL_VERSION}")
    if dry_run:
        print("MODE: dry_run (model download + env log only — no inference)")
    print("=" * 70)

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("WARNING: CUDA not available!")
        if not dry_run:
            print("ERROR: GPU required for inference. Exiting.")
            sys.exit(1)

    # ── Save env manifest ──
    print("\n[Environment manifest]")
    save_env_manifest()

    # ── Load Phase 2 data (same as Phase 1) ──
    texts_path = DATA_DIR / "phase1_texts.json"
    if not texts_path.exists():
        print(f"ERROR: {texts_path} not found.")
        sys.exit(1)
    phase1_texts: list[dict] = json.loads(texts_path.read_text())
    n_langs = len(set(t["language"] for t in phase1_texts))
    print(f"\nLoaded {len(phase1_texts)} texts for {n_langs} languages.")

    # ── Download models ──
    print("\n[Model availability check]")
    ensure_nllb_downloaded()
    available_models: list[dict] = []
    skipped_models: list[dict] = []
    for model_info in MODELS:
        ok = ensure_model_downloaded(model_info)
        if ok:
            available_models.append(model_info)
        else:
            skipped_models.append({
                "short": model_info["short"],
                "reason": "pending_gate" if model_info.get("pending_gate") else "download_failed",
            })

    if skipped_models:
        print(f"\n  [WARNING] Skipped models:")
        for m in skipped_models:
            print(f"    - {m['short']}: {m['reason']}")
        skip_note = AGGREGATE_DIR / "skipped_models.json"
        skip_note.write_text(json.dumps({"skipped": skipped_models}, indent=2))

    if not available_models:
        print("\nERROR: No models available. Cannot proceed.")
        sys.exit(1)

    if dry_run:
        print("\n[dry_run] Skipping inference. Models verified, env log saved.")
        print("Available:", [m["short"] for m in available_models])
        print("Skipped:", [m["short"] for m in skipped_models])
        return

    # ── bitsandbytes smoke test (if any int8 model available) ──
    int8_models = [m for m in available_models if m.get("quantization") == "int8"]
    if int8_models:
        print("\n[bitsandbytes smoke test]")
        bnb_ok = smoke_test_bitsandbytes()
        if not bnb_ok:
            print("  Removing int8 models from run due to bitsandbytes failure.")
            available_models = [m for m in available_models if m.get("quantization") != "int8"]

    # ── Load NLLB translator ──
    print("\n[Loading NLLB translator]")
    nllb_translator = NLLBTranslator()

    # ── Translation caches (reuse Phase 1) ──
    print("\n[Initializing translation caches (Phase 1 reuse)]")
    translation_caches: dict[str, TranslationCache] = {}
    for lang in LANG_ORDER:
        translation_caches[lang] = TranslationCache(lang)
        print(f"  {lang}: {len(translation_caches[lang])} cached translations")

    # ── Run models ──
    all_summaries: list[dict] = []
    parse_failure_table: dict[str, dict[str, dict]] = {}

    for model_info in available_models:
        print(f"\n{'='*70}")
        print(f"MODEL: {model_info['short']}  (quantization={model_info.get('quantization', 'bf16')})")
        print(f"{'='*70}")
        t_model_start = time.time()

        model_summary = run_model(
            model_info=model_info,
            phase1_texts=phase1_texts,
            lang_order=LANG_ORDER,
            nllb_translator=nllb_translator,
            translation_caches=translation_caches,
        )
        all_summaries.append(model_summary)
        model_elapsed = time.time() - t_model_start
        print(f"\n  Model {model_info['short']} completed in {model_elapsed/3600:.2f}h")

        # Build parse failure table
        for lang in LANG_ORDER:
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

        _save_phase2_distributions(LANG_ORDER, available_models)

    # ── Final outputs ──
    _save_phase2_distributions(LANG_ORDER, available_models)

    pft_path = AGGREGATE_DIR / "parse_failure_table.json"
    pft_path.write_text(json.dumps(parse_failure_table, ensure_ascii=False, indent=2))
    print(f"\nParse failure table saved: {pft_path}")

    summary_path = AGGREGATE_DIR / "run_summary.json"
    summary_path.write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2))
    print(f"Run summary saved: {summary_path}")

    print("\n" + "=" * 70)
    print("Phase 2 inference COMPLETE.")
    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 LLM inference (large models)")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Download models and save env manifest only — no inference.",
    )
    args = parser.parse_args()
    main(dry_run=args.dry_run)
