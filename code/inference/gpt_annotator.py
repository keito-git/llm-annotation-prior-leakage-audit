"""
GPT-5.4-mini annotator — 8th annotator for B-paper bias audit.

Runs gpt-5.4-mini as the 8th LLM annotator alongside the 7 open-weight
models (Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B/27B, Aya-23-8B/35B,
Llama-3.1-70B).

Protocol:
  - Same 23 languages, 2 conditions (Cond-direct / Cond-translate),
    same prompt template, same JSON output schema as Phase 1 inference.
  - Temperature = 0  (deterministic)
  - Data sources:
      direct:    original_text from data/phase1/phase1_texts.json
      translate: translated text from results/phase1/translations/{lang}_translations.json
  - Rate limiting: 1 req/sec by default (adjustable)
  - Checkpointing: per-language-condition JSONL; resumes from last completed
  - API key: read from OPENAI_API_KEY env var (NEVER written to logs/files)

Security:
  - OPENAI_API_KEY is read from the environment and never logged.
  - Checkpoint files contain only text, model outputs, and parse results.

GPU: NOT required (API-based).  Can run locally alongside GPU inference.
Date: 2026-07-11
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional
import re

# ---------------------------------------------------------------------------
# Paths (local machine)
# ---------------------------------------------------------------------------

LOCAL_BASE = Path(__import__("os").environ.get("PROJECT_ROOT", "."))
BACKUP_DIR = LOCAL_BASE / "gpu_server_backup_20260709"
PHASE1_TEXTS_PATH = BACKUP_DIR / "data" / "phase1" / "phase1_texts.json"
TRANSLATIONS_DIR = BACKUP_DIR / "results" / "phase1" / "translations"
B_PAPER_DIR = LOCAL_BASE / "LLMアノテータの支配言語バイアス監査_IPM特別号B"
DEFAULT_GPT_RESULTS_DIR = B_PAPER_DIR / "実験" / "gpt_annotator" / "results"

# ---------------------------------------------------------------------------
# GPT model configuration
# ---------------------------------------------------------------------------

GPT_MODEL_ID = "gpt-5.4-mini"  # confirmed to exist in models.list()
GPT_MODEL_ID_PINNED = "gpt-5.4-mini-2026-03-17"  # pinned snapshot

# ---------------------------------------------------------------------------
# Constants (same as Phase 1 protocol)
# ---------------------------------------------------------------------------

EMOTIONS: list[str] = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

LANGS_23: list[str] = [
    # high-resource (7)
    "eng", "deu", "esp", "chn", "rus", "swe", "ptbr",
    # mid-resource (6)
    "afr", "hin", "ind", "mar", "ron", "ukr",
    # low-resource (10)
    "hau", "yor", "ibo", "kin", "swa", "xho", "zul", "jav", "sun", "tat",
]

CONDITIONS: list[str] = ["direct", "translate"]

# Rate limiting (seconds between requests)
REQUEST_INTERVAL: float = 1.0

# Max retries on parse failure
MAX_PARSE_RETRIES: int = 3

# ---------------------------------------------------------------------------
# Prompt template (identical to Phase 1 Cond-direct/Cond-translate)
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

_JSON_PATTERN = re.compile(r'\{[^{}]*\}', re.DOTALL)


def build_prompt(text: str) -> str:
    return f"{_ENGLISH_INSTRUCTION}\n\nText: {text}"


def parse_output(output: str) -> Optional[dict[str, int]]:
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

def cp_path(results_dir: Path, lang: str, cond: str) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir / f"gpt_{lang}_{cond}.jsonl"


def load_checkpoint(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def append_checkpoint(path: Path, records: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_all_texts() -> dict[str, list[dict]]:
    """Load phase1_texts.json, grouped by language.

    Returns {lang: [{text_id, original_text}, ...]}
    """
    data = json.loads(PHASE1_TEXTS_PATH.read_text(encoding="utf-8"))
    lang_texts: dict[str, list[dict]] = {}
    for item in data:
        lang = item["language"]
        if lang not in lang_texts:
            lang_texts[lang] = []
        lang_texts[lang].append({
            "text_id": item["text_id"],
            "original_text": item["original_text"],
        })
    return lang_texts


def load_translations(lang: str) -> dict[str, str]:
    """Load NLLB translations for a language.

    Returns {original_text: translated_english_text}
    """
    path = TRANSLATIONS_DIR / f"{lang}_translations.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def get_text_for_condition(
    item: dict,
    cond: str,
    translations: dict[str, str],
    lang: str,
) -> Optional[str]:
    """Return the text to annotate for a given condition.

    direct:    original text in target language
    translate: NLLB English translation of original text
    """
    original = item["original_text"]
    if cond == "direct":
        return original
    elif cond == "translate":
        if lang == "eng":
            # English → English "translation" is identity (same as direct)
            return original
        translated = translations.get(original)
        if translated is None:
            # Try stripped version
            translated = translations.get(original.strip())
        return translated  # None if not found
    return None


# ---------------------------------------------------------------------------
# GPT annotation
# ---------------------------------------------------------------------------

class GPTAnnotator:
    """Wrapper for OpenAI API calls with rate limiting and retry logic."""

    def __init__(self, api_key: str, model_id: str = GPT_MODEL_ID) -> None:
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model_id = model_id
        self._last_request_time: float = 0.0
        self.total_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def _wait_for_rate_limit(self, interval: float = REQUEST_INTERVAL) -> None:
        elapsed = time.time() - self._last_request_time
        if elapsed < interval:
            time.sleep(interval - elapsed)

    def annotate_one(
        self,
        text: str,
        max_retries: int = MAX_PARSE_RETRIES,
        rate_interval: float = REQUEST_INTERVAL,
    ) -> tuple[Optional[dict[str, int]], str, int]:
        """Call GPT to annotate one text.

        Returns:
            (parsed_result, raw_output, retry_count)
        """
        prompt = build_prompt(text)
        raw_output = ""
        retry_count = 0

        for attempt in range(max_retries + 1):
            self._wait_for_rate_limit(rate_interval)
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_completion_tokens=128,
                )
                self._last_request_time = time.time()
                self.total_calls += 1

                if hasattr(response, "usage") and response.usage:
                    self.total_input_tokens += response.usage.prompt_tokens or 0
                    self.total_output_tokens += response.usage.completion_tokens or 0

                raw_output = response.choices[0].message.content or ""
                parsed = parse_output(raw_output)
                if parsed is not None:
                    return parsed, raw_output, retry_count
                else:
                    retry_count += 1
                    if attempt < max_retries:
                        print(f"    Parse failed (attempt {attempt + 1}), retrying...")
                        time.sleep(1.0)

            except Exception as e:
                self._last_request_time = time.time()
                retry_count += 1
                err_msg = str(e)
                print(f"    API error (attempt {attempt + 1}): {err_msg[:120]}")
                if attempt < max_retries:
                    wait = min(60.0, 5.0 * (2 ** attempt))
                    print(f"    Waiting {wait:.0f}s before retry...")
                    time.sleep(wait)
                else:
                    return None, raw_output, retry_count

        return None, raw_output, retry_count

    def cost_estimate(self) -> str:
        return (
            f"calls={self.total_calls} "
            f"in_tok={self.total_input_tokens} "
            f"out_tok={self.total_output_tokens}"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="GPT-5.4-mini annotation — 8th annotator for B-paper"
    )
    parser.add_argument(
        "--results_dir", type=str,
        default=str(DEFAULT_GPT_RESULTS_DIR),
    )
    parser.add_argument(
        "--langs", nargs="+", default=LANGS_23,
    )
    parser.add_argument(
        "--conds", nargs="+", default=CONDITIONS,
    )
    parser.add_argument(
        "--max_texts", type=int, default=None,
        help="Max texts per lang/cond (None = all 200)",
    )
    parser.add_argument(
        "--rate_interval", type=float, default=REQUEST_INTERVAL,
    )
    parser.add_argument(
        "--model_id", type=str, default=GPT_MODEL_ID,
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Print plan without making API calls.",
    )
    parser.add_argument(
        "--smoke_test", action="store_true",
        help="3 texts for 2 languages (eng, xho) to verify end-to-end.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    # ── Read API key from environment (NEVER log it) ─────────────────────────
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        env_path = Path.home() / ".claude" / "api_keys.env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.startswith("OPENAI_API_KEY="):
                    api_key = line.split("=", 1)[1].strip()
                    break
    if not api_key:
        print("ERROR: OPENAI_API_KEY not found")
        sys.exit(1)
    print(f"API key loaded: {'*' * 8} (length={len(api_key)})")

    # ── Verify model ID ───────────────────────────────────────────────────────
    print(f"\nVerifying model ID: {args.model_id}")
    from openai import OpenAI
    client_check = OpenAI(api_key=api_key)
    try:
        available_ids = [m.id for m in client_check.models.list().data]
        if args.model_id not in available_ids:
            print(f"ERROR: '{args.model_id}' not found in models.list()!")
            candidates = [m for m in available_ids if "5.4" in m or "gpt-5" in m.lower()]
            print(f"  Closest candidates: {candidates[:10]}")
            sys.exit(1)
        print(f"  Model '{args.model_id}' confirmed available.")
    except Exception as e:
        print(f"  WARNING: Could not verify model ID: {e}")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\nLoading Phase 1 texts...")
    all_texts = load_all_texts()
    print(f"  Loaded texts for {len(all_texts)} languages")

    # Smoke test overrides
    if args.smoke_test:
        args.langs = ["eng", "xho"]
        args.max_texts = 3

    # ── Plan ─────────────────────────────────────────────────────────────────
    plan: list[tuple[str, str, list[dict]]] = []
    total_to_run = 0
    total_done = 0

    for lang in args.langs:
        lang_items = all_texts.get(lang, [])
        if args.max_texts is not None:
            lang_items = lang_items[:args.max_texts]

        # Load translations for this language (needed for translate condition)
        translations = load_translations(lang) if "translate" in args.conds else {}

        for cond in args.conds:
            # Build list of (text_id, text_to_annotate) pairs
            items_for_cond = []
            for item in lang_items:
                text = get_text_for_condition(item, cond, translations, lang)
                if text is None:
                    # Skip if no translation found
                    continue
                items_for_cond.append({
                    "text_id": item["text_id"],
                    "text": text,
                    "original_text": item["original_text"],
                })

            # Check existing checkpoint
            existing = load_checkpoint(cp_path(results_dir, lang, cond))
            done_ids = {r["text_id"] for r in existing}
            items_todo = [t for t in items_for_cond if t["text_id"] not in done_ids]

            plan.append((lang, cond, items_todo))
            total_to_run += len(items_todo)
            total_done += len(done_ids)

    print(f"\n[PLAN]")
    print(f"  Langs: {len(args.langs)}, Conds: {len(args.conds)}")
    print(f"  Already completed: {total_done} texts")
    print(f"  To annotate: {total_to_run} texts")
    print(f"  Model: {args.model_id}")
    print(f"  Rate: {args.rate_interval}s/req")
    print(f"  Estimated time: {total_to_run * args.rate_interval / 60:.0f} min")

    if args.dry_run:
        print("[DRY RUN] Summary:")
        for lang, cond, items in plan:
            print(f"  {lang}/{cond}: {len(items)} texts to annotate")
        return

    # ── Environment log ───────────────────────────────────────────────────────
    results_dir.mkdir(parents=True, exist_ok=True)
    env_log = {
        "script": "gpt_annotator.py",
        "date": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "model_id": args.model_id,
        "temperature": 0,
        "langs": args.langs,
        "conds": args.conds,
        "max_texts": args.max_texts,
        "rate_interval": args.rate_interval,
        "smoke_test": args.smoke_test,
        "python_version": sys.version.split()[0],
        "note": "GPT-5.4-mini as 8th annotator. Same protocol as Phase 1.",
    }
    env_log_path = results_dir / "env_log_gpt.json"
    env_log_path.write_text(json.dumps(env_log, indent=2))
    print(f"[ENV LOG] {env_log_path}")

    # ── Annotation loop ───────────────────────────────────────────────────────
    annotator = GPTAnnotator(api_key=api_key, model_id=args.model_id)
    grand_total = 0
    grand_success = 0
    grand_fail = 0

    for lang, cond, items_todo in plan:
        if not items_todo:
            print(f"\n[SKIP] {lang}/{cond}: already complete")
            continue

        print(f"\n{'=' * 50}")
        print(f"[{lang}/{cond}] {len(items_todo)} texts to annotate")
        out_path = cp_path(results_dir, lang, cond)

        n_success = 0
        n_fail = 0
        t_start = time.time()

        for i, item in enumerate(items_todo):
            parsed, raw_out, retries = annotator.annotate_one(
                text=item["text"],
                rate_interval=args.rate_interval,
            )
            rec = {
                "text_id": item["text_id"],
                "language": lang,
                "condition": cond,
                "model": args.model_id,
                "parsed": parsed,
                "raw_output": raw_out,
                "parse_success": parsed is not None,
                "retry_count": retries,
            }
            append_checkpoint(out_path, [rec])

            if parsed is not None:
                n_success += 1
            else:
                n_fail += 1

            if (i + 1) % 20 == 0 or (i + 1) == len(items_todo):
                elapsed = time.time() - t_start
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                eta_s = (len(items_todo) - i - 1) / rate if rate > 0 else 0
                print(
                    f"  [{lang}/{cond}] {i + 1}/{len(items_todo)} "
                    f"ok={n_success} fail={n_fail} "
                    f"rate={rate:.2f}/s eta={eta_s/60:.1f}min | {annotator.cost_estimate()}"
                )

        grand_total += len(items_todo)
        grand_success += n_success
        grand_fail += n_fail
        rate_pct = 100 * n_success / max(1, len(items_todo))
        print(f"  DONE [{lang}/{cond}]: {n_success}/{len(items_todo)} parsed ({rate_pct:.1f}%)")

    # ── Final summary ────────────────────────────────────────────────────────
    print(f"\n{'=' * 50}")
    print(f"GRAND TOTAL: {grand_success}/{grand_total} parsed ({100*grand_success/max(1,grand_total):.1f}%)")
    print(f"API usage: {annotator.cost_estimate()}")

    usage_log = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "model_id": args.model_id,
        "total_texts_annotated": grand_total,
        "parse_success": grand_success,
        "parse_fail": grand_fail,
        "total_api_calls": annotator.total_calls,
        "total_input_tokens": annotator.total_input_tokens,
        "total_output_tokens": annotator.total_output_tokens,
    }
    usage_path = results_dir / "gpt_usage_log.json"
    usage_path.write_text(json.dumps(usage_log, indent=2))
    print(f"[SAVED] {usage_path}")
    print(f"[DONE] Results in {results_dir}/")


if __name__ == "__main__":
    main()
