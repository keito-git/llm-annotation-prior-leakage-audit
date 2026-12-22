# Dominant-language prior leakage audit for LLM emotion annotation

This repository accompanies the article *Large Language Models Pull Low-Resource Emotion
toward a Dominant-Language Prior* by Keito Inoshita and Lisa Shimazu, accepted for
publication in *Information Processing & Management* (2026). It contains the code, the
per-text LLM annotation outputs, and the result files behind every number in the article.

## Contents

| Path | Content |
|---|---|
| `outputs/llm_annotations/<model>/<lang>_{direct,translate}.jsonl` | Per-text labels of the seven open-weight LLMs for 23 languages x 200 texts under Cond-direct and Cond-translate (`text_id`, `parsed` six-emotion labels, `raw_output`, `parse_success`) |
| `outputs/llm_annotations/gpt-5.4-mini/` | Per-text labels of the auxiliary commercial model GPT-5.4-mini (same format) |
| `outputs/anchoring/<model>/<lang>_kXX_seedYYYY.jsonl` | Per-text labels for in-language exemplar anchoring (4 models x 6 languages x k in {0,2,4,8,16} x 5 seeds) |
| `results/integrated/` | Integrated results: directional and tier-stratified permutation tests, diagnostic measures, scaling comparisons, parse-failure analysis |
| `results/reanalysis/` | Final re-integration used in the manuscript: diagnostic table (`decomposition_table_v2.json`), three-reference comparison (`h1_reference_comparison.json`), anchoring tests (`h3_anchoring_v2.json`), language-shuffle and identification analyses |
| `results/revision/` | Analyses added in revision: sample-level errors and unanimous-text leakage (`r1_instance_level.json`), NLLB-200 translation quality on FLORES-200 (`r1_nllb_flores_quality.json`, `r1_dtrans_vs_mtquality.json`), anchoring heterogeneity (`r1_h3_heterogeneity.json`), the three-reference comparison of Table 4 recomputed with count-normalized distributions for all models and the paper's tier definition (`r1_reference_comparison_fixed.json`; supersedes `results/reanalysis/h1_reference_comparison.json`), and the parse-failure check of Appendix A with duplicate records removed (`r1_parse_failure_bias_check_dedup.json`; supersedes `results/integrated/parse_failure_bias_check.json`) |
| `code/data_prep/` | Sampling of the 200 texts per language from BRIGHTER, anchoring splits, English reference distribution |
| `code/inference/` | Annotation scripts (Hugging Face transformers, greedy decoding, JSON output, NLLB-200 translation for Cond-translate) |
| `code/analysis/` | Diagnostic measures, permutation tests, reference comparison, identification analysis, figures |
| `code/revision/` | Scripts for the revision analyses listed above |
| `MANIFEST.sha256` | SHA-256 checksums of every file |

## Data

No third-party text is redistributed; the output files contain text identifiers and labels
only. Obtain the source data from the original providers:

* **BRIGHTER** (SemEval-2025 Task 11): emotion categories and annotator-level labels from
  Hugging Face (`brighter-dataset`). `code/data_prep/prepare_phase1_data.py` re-creates the
  200-text samples (seed 42) and their `text_id`s.
* **GoEmotions**: rater-level release (English reference distribution).
* **FLORES-200**: devtest split (translation-quality check only).

## Reproduction

Set `PROJECT_ROOT` to the directory that holds the data (scripts refer to sub-paths of the
original working directory; adjust them if your layout differs). The order is:

1. `code/data_prep/prepare_phase1_data.py`, `prepare_anchoring_data.py`, `reference_distribution.py`
2. `code/inference/phase1_inference.py` (Qwen-2.5-7B, Llama-3.1-8B, Gemma-2-9B, Aya-23-8B),
   `phase2_inference.py` (Gemma-2-27B, Aya-23-35B int8), `phase3_inference.py`
   (Llama-3.1-70B int8), `anchoring_inference.py`, `anchoring_c6c7.py`
3. `code/analysis/reintegration_v2.py` and `reintegration_h3_v2.py` (final tables), plus
   `permutation_test.py`, `c1_english_specificity.py`, and `c2`-`c5` scripts
4. `code/revision/r1_instance_level.py`, `r1_nllb_flores_quality.py`,
   `r1_dtrans_vs_mtquality.py`, `r1_h3_heterogeneity.py`, `r1_reference_comparison_fixed.py`,
   `r1_parse_failure_bias_check_dedup.py`

The analysis and revision scripts run on CPU from the stored outputs; only step 2 needs a GPU.
Environment: Python 3.11, numpy, scipy, pandas, matplotlib, torch, transformers 4.46.3,
sacrebleu (see `requirements.txt`).

## Citation

If you use this code or these results, please cite:

Keito Inoshita and Lisa Shimazu. Large Language Models Pull Low-Resource Emotion toward a
Dominant-Language Prior. *Information Processing & Management*, 2026 (accepted for
publication).
