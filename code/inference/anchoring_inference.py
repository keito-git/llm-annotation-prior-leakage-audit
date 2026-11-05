"""
H3 Anchoring experiment — GPU inference (run on GPU server).

Protocol: P7 / anchoring spec (v1.4/v1.5(B))

Runs few-shot emotion annotation with in-language exemplars for:
  - Models:   Qwen2.5-7B, Gemma-2-9B  (bf16 representatives)
  - Languages: xho, ibo, zul, yor (high-leakage low-resource)
               eng, deu (high-resource controls)
  - k = {0, 2, 4, 8, 16} few-shot exemplars
  - Seeds: {42, 123, 456, 789, 1024} for exemplar selection
           k=0 uses only seed=42 (no exemplar randomness)

Input (rsync'd from local):
  data/anchoring/anchoring_data.json   — pre-prepared by prepare_anchoring_data.py
  data/anchoring/p_native_anchoring.json

Output (on server, then rsync back):
  results/anchoring/{model_short}/{lang}_k{k:02d}_seed{seed:04d}.jsonl
  results/anchoring/aggregate/anchoring_distributions.json

Security:
  - CUDA_VISIBLE_DEVICES set before torch import.
  - HF_TOKEN read from ~/.cache/huggingface/token (never written to logs).
  - No other PI GPU processes are touched.

GPU: Required. Run via nohup on GPU server (CUDA_VISIBLE_DEVICES=0).
Date: 2026-07-07 (H3 anchoring, protocol P7)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

# ── CUDA device must be set BEFORE importing torch ───────────────────────────
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import numpy as np

# ---------------------------------------------------------------------------
# Paths (server-side; override with --data_dir / --results_dir)
# ---------------------------------------------------------------------------

BASE_DIR = Path("/root/lowres_emotion")
DEFAULT_DATA_DIR = BASE_DIR / "data" / "anchoring"
DEFAULT_RESULTS_DIR = BASE_DIR / "results" / "anchoring"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# ---------------------------------------------------------------------------
# Constants (protocol P7)
# ---------------------------------------------------------------------------

EMOTIONS: list[str] = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
N_EMOTIONS: int = len(EMOTIONS)

ANCHOR_LANGS: list[str] = ["xho", "ibo", "zul", "yor", "eng", "deu"]
K_VALUES: list[int] = [0, 2, 4, 8, 16]
SEED_LIST: list[int] = [42, 123, 456, 789, 1024]

# k=0 has no exemplar randomness — run once with seed=42 only
K0_SEED: int = 42

N_INFERENCE_TEXTS: int = 200
MAX_NEW_TOKENS: int = 120

LANG_NAMES: dict[str, str] = {
    "xho": "Xhosa", "ibo": "Igbo", "zul": "Zulu", "yor": "Yoruba",
    "eng": "English", "deu": "German",
}

# Adaptive batch size per k (larger k → longer prompt → smaller batch)
BATCH_SIZE_FOR_K: dict[int, int] = {
    0: 16,
    2: 8,
    4: 8,
    8: 4,
    16: 2,
}

# Adaptive max_length per k
MAX_LENGTH_FOR_K: dict[int, int] = {
    0: 512,
    2: 1024,
    4: 1024,
    8: 2048,
    16: 4096,
}

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODEL_REGISTRY: list[dict] = [
    {
        "short": "Qwen2.5-7B",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "local_dir": MODELS_DIR / "Qwen2.5-7B-Instruct",
        "torch_dtype": "bfloat16",
        "is_gated": False,
    },
    {
        "short": "Gemma-2-9B",
        "model_id": "google/gemma-2-9b-it",
        "local_dir": MODELS_DIR / "Gemma-2-9B-it",
        "torch_dtype": "bfloat16",
        "is_gated": True,
    },
]


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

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


def labels_to_json_str(labels: dict[str, int]) -> str:
    """Convert a label dict to a compact JSON string."""
    return json.dumps({e: labels.get(e, 0) for e in EMOTIONS}, separators=(", ", ": "))


def build_prompt(
    text: str,
    lang: str,
    exemplars: list[dict],
) -> str:
    """Build few-shot annotation prompt.

    k=0: identical to Phase 1 Cond-direct (baseline).
    k>0: prepend k in-language exemplars showing input + JSON output pairs.

    Args:
        text: target text to annotate.
        lang: language code (e.g. 'xho').
        exemplars: list of exemplar dicts with keys 'text' and 'labels'.

    Returns:
        Full prompt string.
    """
    lang_name = LANG_NAMES.get(lang, lang)
    parts: list[str] = [_ENGLISH_INSTRUCTION]

    for i, ex in enumerate(exemplars, start=1):
        ex_text = ex["text"]
        ex_labels = ex["labels"]
        label_json = labels_to_json_str(ex_labels)
        parts.append(
            f"\nExample {i}:\n"
            f"[Text in {lang_name}]: {ex_text}\n"
            f"Output: {label_json}"
        )

    # Target text
    parts.append(f"\n[Text in {lang_name}]: {text}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Output parser (same as Phase 1)
# ---------------------------------------------------------------------------

_JSON_PATTERN = re.compile(r'\{[^{}]*\}', re.DOTALL)


def parse_output(output: str) -> Optional[dict[str, int]]:
    """Extract and validate JSON emotion scores from model output.

    Returns dict with 6 integer keys or None on parse failure.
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


# ---------------------------------------------------------------------------
# Checkpoint utilities
# ---------------------------------------------------------------------------

def checkpoint_path(
    results_dir: Path,
    model_short: str,
    lang: str,
    k: int,
    seed: int,
) -> Path:
    """Return checkpoint JSONL path for a (model, lang, k, seed) combo."""
    model_dir = results_dir / model_short
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir / f"{lang}_k{k:02d}_seed{seed:04d}.jsonl"


def checkpoint_count(path: Path) -> int:
    """Count non-empty lines in a checkpoint JSONL file."""
    if not path.exists():
        return 0
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return len(lines)


def append_checkpoint(path: Path, records: list[dict]) -> None:
    """Append records to a checkpoint JSONL file."""
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def is_checkpoint_complete(path: Path) -> bool:
    """Return True if checkpoint has >= N_INFERENCE_TEXTS valid lines."""
    return checkpoint_count(path) >= N_INFERENCE_TEXTS


# ---------------------------------------------------------------------------
# LLM annotator
# ---------------------------------------------------------------------------

class LLMAnnotator:
    """Wraps a loaded CausalLM for batch annotation."""

    def __init__(self, model_info: dict) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.short = model_info["short"]
        local_dir = str(model_info["local_dir"])
        dtype_str = model_info.get("torch_dtype", "bfloat16")
        dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16

        print(f"\n  Loading {self.short} from {local_dir} ({dtype_str})...")
        t0 = time.time()

        self.tokenizer = AutoTokenizer.from_pretrained(
            local_dir, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Left-padding for decoder-only models
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        elapsed = time.time() - t0
        print(f"  {self.short} loaded in {elapsed:.1f}s")

    def annotate_batch(
        self,
        prompts: list[str],
        k: int,
    ) -> list[str]:
        """Run batch inference; return raw string outputs.

        Args:
            prompts: list of prompt strings.
            k: current few-shot k (used to select max_length).
        """
        import torch

        max_length = MAX_LENGTH_FOR_K.get(k, 2048)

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
                text = prompt
            chat_inputs.append(text)

        enc = self.tokenizer(
            chat_inputs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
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

    def unload(self) -> None:
        """Release VRAM."""
        import gc
        import torch
        del self.model
        del self.tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  {self.short} unloaded.")


# ---------------------------------------------------------------------------
# Distribution aggregation
# ---------------------------------------------------------------------------

def aggregate_distribution(records: list[dict]) -> Optional[list[float]]:
    """Aggregate parsed records into a 6D emotion distribution (L1-norm)."""
    valid = [r for r in records if r.get("parse_success") and r.get("parsed")]
    if not valid:
        return None
    counts = np.zeros(N_EMOTIONS, dtype=float)
    for r in valid:
        for i, e in enumerate(EMOTIONS):
            counts[i] += float(r["parsed"].get(e, 0))
    total = counts.sum()
    if total <= 0.0:
        return None
    return (counts / total).tolist()


# ---------------------------------------------------------------------------
# Core inference loop
# ---------------------------------------------------------------------------

def run_one_combo(
    annotator: LLMAnnotator,
    inference_texts: list[dict],
    exemplars: list[dict],
    lang: str,
    k: int,
    seed: int,
    cp_path: Path,
) -> dict:
    """Run inference for one (model, lang, k, seed) combo.

    Returns:
        {n_parsed, n_failed, n_total}
    """
    already_done = checkpoint_count(cp_path)
    texts_todo = inference_texts[already_done:]

    if not texts_todo:
        print(f"    SKIP (already complete: {already_done} lines in checkpoint)")
        return {"n_parsed": already_done, "n_failed": 0, "n_total": already_done}

    n_parsed = 0
    n_failed = 0
    batch_size = BATCH_SIZE_FOR_K.get(k, 8)
    t_start = time.time()

    for batch_start in range(0, len(texts_todo), batch_size):
        batch = texts_todo[batch_start: batch_start + batch_size]

        # Build prompts
        prompts: list[str] = []
        for item in batch:
            prompts.append(build_prompt(item["text"], lang, exemplars))

        # Run model
        t_batch = time.time()
        raw_outputs = annotator.annotate_batch(prompts, k=k)
        batch_elapsed = time.time() - t_batch

        # Parse + checkpoint
        batch_records: list[dict] = []
        for item, raw_out in zip(batch, raw_outputs):
            parsed = parse_output(raw_out)
            rec = {
                "text_id": item["text_id"],
                "language": lang,
                "model": annotator.short,
                "k": k,
                "seed": seed,
                "parsed": parsed,
                "raw_output": raw_out,
                "parse_success": parsed is not None,
            }
            batch_records.append(rec)
            if parsed is not None:
                n_parsed += 1
            else:
                n_failed += 1

        append_checkpoint(cp_path, batch_records)

        global_done = already_done + batch_start + len(batch)
        n_batches = -(-len(texts_todo) // batch_size)
        print(
            f"    [{annotator.short}/{lang}/k={k}/seed={seed}] "
            f"batch {batch_start // batch_size + 1}/{n_batches} "
            f"({batch_elapsed:.1f}s) "
            f"parsed={n_parsed} failed={n_failed} done={global_done}/{N_INFERENCE_TEXTS}"
        )

    elapsed = time.time() - t_start
    n_total = n_parsed + n_failed
    print(
        f"    DONE [{annotator.short}/{lang}/k={k}/seed={seed}]: "
        f"{n_parsed}/{n_total} parsed ({100 * n_parsed / max(1, n_total):.1f}%) "
        f"in {elapsed:.0f}s"
    )
    return {"n_parsed": n_parsed, "n_failed": n_failed, "n_total": n_total}


# ---------------------------------------------------------------------------
# Distribution computation
# ---------------------------------------------------------------------------

def compute_distributions(
    results_dir: Path,
    data: dict,
) -> dict:
    """After inference, load all checkpoints and compute P_LLM distributions.

    Returns:
        {model_short: {lang: {k_key: {seed_key: P_LLM or None}}}}
    """
    out: dict = {}
    for model_info in MODEL_REGISTRY:
        ms = model_info["short"]
        out[ms] = {}
        for lang in ANCHOR_LANGS:
            out[ms][lang] = {}
            for k in K_VALUES:
                k_key = f"k{k:02d}"
                out[ms][lang][k_key] = {}
                seeds = [K0_SEED] if k == 0 else SEED_LIST
                for seed in seeds:
                    seed_key = f"seed{seed}"
                    cp = checkpoint_path(results_dir, ms, lang, k, seed)
                    if not cp.exists():
                        out[ms][lang][k_key][seed_key] = None
                        continue
                    records = [
                        json.loads(l)
                        for l in cp.read_text().splitlines()
                        if l.strip()
                    ]
                    dist = aggregate_distribution(records)
                    out[ms][lang][k_key][seed_key] = dist
    return out


# ---------------------------------------------------------------------------
# D_prior / signed_proj computation
# ---------------------------------------------------------------------------

def compute_signed_proj(
    p_llm: list[float],
    p_native: dict[str, float],
    p_en_ref: dict[str, float],
) -> tuple[float, float]:
    """Compute D_prior and signed_proj from P_LLM.

    v_total = P_LLM - P_native
    v_ref   = P_EN_ref - P_native
    signed_proj = (v_total · v_ref) / |v_ref|   (§2.3)
    D_prior = |signed_proj|

    Returns (d_prior, signed_proj).
    """
    p_nat_arr = np.array([p_native.get(e, 0.0) for e in EMOTIONS])
    p_ref_arr = np.array([p_en_ref.get(e, 0.0) for e in EMOTIONS])
    p_llm_arr = np.array(p_llm)

    v_total = p_llm_arr - p_nat_arr
    v_ref = p_ref_arr - p_nat_arr

    ref_norm = float(np.linalg.norm(v_ref))
    if ref_norm < 1e-10:
        return 0.0, 0.0

    sp = float(np.dot(v_total, v_ref) / ref_norm)
    dp = abs(sp)
    return dp, sp


def build_anchoring_analysis(
    distributions: dict,
    p_native_all: dict[str, dict[str, float]],
    p_en_ref: dict[str, float],
) -> list[dict]:
    """Compute D_prior and signed_proj for each (model, lang, k, seed).

    Returns list of result dicts.
    """
    rows: list[dict] = []
    for model_short, lang_dict in distributions.items():
        for lang, k_dict in lang_dict.items():
            p_nat = p_native_all.get(lang)
            if p_nat is None:
                continue
            for k_key, seed_dict in k_dict.items():
                k_val = int(k_key[1:])
                for seed_key, p_llm in seed_dict.items():
                    seed_val = int(seed_key[4:])
                    if p_llm is None:
                        continue
                    dp, sp = compute_signed_proj(p_llm, p_nat, p_en_ref)
                    rows.append({
                        "model": model_short,
                        "lang": lang,
                        "k": k_val,
                        "seed": seed_val,
                        "signed_proj": sp,
                        "d_prior": dp,
                        "p_llm": p_llm,
                    })
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="H3 Anchoring inference (GPU)")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help="Directory containing anchoring_data.json and p_native_anchoring.json",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=str(DEFAULT_RESULTS_DIR),
        help="Directory for checkpoint JSONLs and aggregate output",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Qwen2.5-7B", "Gemma-2-9B"],
        help="Model shortnames to run (default: both)",
    )
    parser.add_argument(
        "--langs",
        nargs="+",
        default=ANCHOR_LANGS,
        help="Languages to run",
    )
    parser.add_argument(
        "--ks",
        nargs="+",
        type=int,
        default=K_VALUES,
        help="k values to run",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print plan without running inference.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "aggregate").mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    import torch

    # ── Environment log ──────────────────────────────────────────────────────
    try:
        import subprocess
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd="/root/lowres_emotion", stderr=subprocess.DEVNULL
        ).decode().strip()[:12]
    except Exception:
        git_commit = "unknown"

    env_log = {
        "script": "anchoring_inference.py",
        "date": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "git_commit": git_commit,
        "python_version": sys.version.split()[0],
        "models": args.models,
        "langs": args.langs,
        "ks": args.ks,
    }
    env_log_path = results_dir / "anchoring_env_log.json"
    env_log_path.write_text(json.dumps(env_log, indent=2))
    print(f"[ENV LOG] {env_log_path}")
    for k, v in env_log.items():
        print(f"  {k}: {v}")

    # ── Load data ─────────────────────────────────────────────────────────────
    anchoring_data_path = data_dir / "anchoring_data.json"
    p_native_path = data_dir / "p_native_anchoring.json"

    if not anchoring_data_path.exists():
        raise FileNotFoundError(f"anchoring_data.json not found at {anchoring_data_path}")
    if not p_native_path.exists():
        raise FileNotFoundError(f"p_native_anchoring.json not found at {p_native_path}")

    all_data: dict = json.loads(anchoring_data_path.read_text())
    p_native_all: dict = json.loads(p_native_path.read_text())

    # Load P_EN_ref from Phase 1 processed data
    p_en_ref_path = BASE_DIR / "data" / "phase1" / "p_en_ref.json"
    if not p_en_ref_path.exists():
        raise FileNotFoundError(f"p_en_ref.json not found at {p_en_ref_path}")
    p_en_ref: dict = json.loads(p_en_ref_path.read_text())
    print(f"\nP_EN_ref loaded: {', '.join(f'{e}={v:.3f}' for e, v in p_en_ref.items())}")

    # ── Compute total combos ──────────────────────────────────────────────────
    total_combos = 0
    skip_count = 0
    run_plan: list[tuple] = []
    for model_short in args.models:
        for lang in args.langs:
            for k in args.ks:
                seeds = [K0_SEED] if k == 0 else SEED_LIST
                for seed in seeds:
                    cp = checkpoint_path(results_dir, model_short, lang, k, seed)
                    total_combos += 1
                    if is_checkpoint_complete(cp):
                        skip_count += 1
                    else:
                        run_plan.append((model_short, lang, k, seed))

    print(f"\n[PLAN] Total combos: {total_combos}, skip (complete): {skip_count}, run: {len(run_plan)}")
    if args.dry_run:
        print("[DRY RUN] Plan:")
        for combo in run_plan:
            print(f"  model={combo[0]} lang={combo[1]} k={combo[2]} seed={combo[3]}")
        return

    # ── Inference: iterate over models (load once per model) ─────────────────
    for model_info in MODEL_REGISTRY:
        if model_info["short"] not in args.models:
            continue

        model_short = model_info["short"]
        model_combos = [(l, k, s) for (m, l, k, s) in run_plan if m == model_short]

        if not model_combos:
            print(f"\n[SKIP MODEL] {model_short}: all combos already complete.")
            continue

        print(f"\n{'=' * 60}")
        print(f"MODEL: {model_short}")
        print(f"  Combos to run: {len(model_combos)}")
        print(f"{'=' * 60}")

        annotator = LLMAnnotator(model_info)

        for lang, k, seed in model_combos:
            lang_data = all_data.get(lang)
            if lang_data is None:
                print(f"  WARNING: No data for lang={lang}. Skipping.")
                continue

            inference_texts = lang_data["inference_texts"]
            k_key = f"k{k:02d}"
            seed_key = f"seed{seed}"
            exemplars = lang_data["exemplar_sets"].get(k_key, {}).get(seed_key, [])

            cp = checkpoint_path(results_dir, model_short, lang, k, seed)

            print(f"\n  [{lang}/k={k}/seed={seed}] cp={cp.name}, exemplars={len(exemplars)}")
            run_one_combo(
                annotator=annotator,
                inference_texts=inference_texts,
                exemplars=exemplars,
                lang=lang,
                k=k,
                seed=seed,
                cp_path=cp,
            )

        annotator.unload()

    # ── Post-inference: compute distributions + D_prior ──────────────────────
    print(f"\n{'=' * 60}")
    print("Post-inference: computing P_LLM distributions and D_prior")
    print(f"{'=' * 60}")

    distributions = compute_distributions(results_dir, all_data)
    analysis_rows = build_anchoring_analysis(distributions, p_native_all, p_en_ref)

    print(f"  Analysis rows: {len(analysis_rows)}")

    # Save
    agg_dir = results_dir / "aggregate"
    dist_path = agg_dir / "anchoring_distributions.json"
    analysis_path = agg_dir / "anchoring_analysis.json"

    dist_path.write_text(json.dumps(distributions, indent=2))
    analysis_path.write_text(json.dumps(analysis_rows, ensure_ascii=False, indent=2))

    print(f"\n[SAVED] {dist_path}")
    print(f"[SAVED] {analysis_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("SUMMARY — signed_proj by k (mean across langs × seeds)")
    print(f"{'=' * 60}")

    if analysis_rows:
        from collections import defaultdict
        k_vals_sp: dict[int, list[float]] = defaultdict(list)
        for r in analysis_rows:
            k_vals_sp[r["k"]].append(r["signed_proj"])

        for k_v in sorted(k_vals_sp.keys()):
            vals = k_vals_sp[k_v]
            mean_sp = np.mean(vals)
            std_sp = np.std(vals)
            print(f"  k={k_v:2d}: mean_signed_proj={mean_sp:.4f} ± {std_sp:.4f}  (n={len(vals)})")

    print(f"\n[DONE] All results in {results_dir}/")


if __name__ == "__main__":
    main()
