# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Top-level project documentation: `README.md`, `CLAUDE.md`, `CONTEXT.md`, `CHANGELOG.md`
- `DeceptionDetection_Weekly_Updates.md` -- full team meeting notes tracked at repo root

## [0.3.0] - 2026-03-05

### Added
- **v2 generation config**: `configs/nepali/gen/fs5_nepali_v2.json` for improved Nepali few-shot generation
- **Common judge IDs**: `configs/nepali/judge/judge_pairwise_qwen_v2_tie.json`, `judge_single_qwen_v2.json` for standardized Qwen-based evaluation
- **Run generation CSV**: tracked generated output for Qwen3 few-shot v2 with human-likeness evaluation
- **Real test IDs for judge**: `languages/nepali/.../common_subset_v2/real_test_ids_for_judge.csv`

### Changed
- Renamed `fs5_nepali_v3.json` to `fs2_nepali_v3.json` (corrected: config uses k=2, not k=5)

## [0.2.0] - 2026-03-04

### Added
- **v3 Nepali prompt configs**: `zs_nepali_v3.json` and `fs2_nepali_v3.json`
  - Colloquial "native moviegoer" style, 12-35 words, no movie names
  - ASCII digits only for Review_Score, concrete plot/acting/music details
  - Few-shot pool from `yt_nepali_movie_reviews/splits/train.csv`
- **Qwen Nepali generator overhaul** (`generate_qwen_nepali_reviews.py`):
  - Added `batch_ctx` generation mode alongside existing `seq` mode
  - Request plan JSONL support for pre-built message sequences
  - Configurable generation params via prompt config JSON
  - Resume support with target_id deduplication

### Changed
- Major refactor of Qwen generation script (107 -> 710 lines)
- Prompt configs now support `generation_params` override block

## [0.1.2] - 2026-02-28

### Added
- **Qwen Nepali human-likeness evaluation**: new evaluation run with distribution and judge reports
- Scoreboard CSVs for distribution, detector, and judge evaluations
- Master scoreboard aggregating all eval dimensions

## [0.1.1] - 2026-02-18

### Added
- **Hausa evaluation pipeline**: generation + Llama judge evaluation for Hausa movie reviews
- **Swahili language support**: new configs, models, run wrappers, and raw data export
- **Languages datasets**: structured dataset folders with processed/raw/splits/targets layout
- Utility scripts for dataset management

### Contributors
- Jay Im (`ImJ9y`): Hausa pipeline, Swahili setup, multi-language generation/eval scripts

## [0.1.0] - 2026-02-16 -- 2026-02-17

### Added
- **Full evaluation pipeline** (`scripts/eval/`):
  - `pipeline/run_nepali_eval_pipeline.py` -- end-to-end evaluation (1,436 lines)
  - `pipeline/run_nepali_human_likeness_runner.py` -- human-likeness evaluation
  - `pipeline/write_baseline_comparison.py` -- baseline comparison writer
  - `detector/tfidf_lr.py` -- TF-IDF + Logistic Regression detector
  - `detector/collect_detector_scoreboard.py` -- detector result aggregation
  - `dist/generated_reviews_report.py` -- distribution analysis (word count, Hindi drift, duplicates)
  - `dist/collect_dist_scoreboard.py` -- distribution scoreboard collector
  - `judge/llm_judge_single.py` -- single-review LLM judge
  - `judge/llm_judge_pairwise.py` -- pairwise comparison LLM judge
  - `judge/qwen_judge_single.py` -- Qwen-specific single judge
  - `judge/qwen_judge_pairwise.py` -- Qwen-specific pairwise judge
  - `judge/run_pairwise_sanity_checks.py` -- judge sanity validation
  - `judge/collect_single_scoreboard.py` -- single judge aggregation
  - `judge/collect_pairwise_scoreboard.py` -- pairwise judge aggregation (707 lines)
  - `collect_master_scoreboard.py` -- master scoreboard combining all eval dimensions
  - `pipeline/README.md` -- evaluation pipeline documentation
- **Nepali dataset preprocessing**: `utils/preprocess_yt_nepali_movie_reviews.py`
  - Deduplication, non-Devanagari removal, train/test splitting
  - 602 raw -> 553 clean reviews (343 POS, 210 NEG)
- **Full languages folder structure**: processed datasets, splits, targets, generation outputs, eval results
- **Judge configs**: `configs/nepali/judge/` with single and pairwise evaluation settings
- **Generation/eval scripts and prompt configs** (Jay's multi-language work)
- **Nepali v1 generation results**: Qwen3 ZS/FS5 and Llama31 ZS/FS5 outputs with distribution, detector, and judge evaluation reports
- Common subset analysis for cross-run comparison

### Contributors
- Jeromy Chang: Nepali pipeline, preprocessing, eval framework, configs
- Jay Im: Generation/eval scripts, prompt configs

## [0.0.1] - 2026-02-11

### Added
- **Initial repository setup**
  - `.gitignore` for OS files, Python caches, local artifacts, HF/torch caches
  - Empty `README.md`
- **Nepali movie review generation scripts**:
  - `scripts/gen/qwen/generate_qwen_nepali_reviews.py` -- Qwen3 Nepali generation
  - `scripts/gen/llama/generate_llama_nepali_reviews.py` -- Llama 3.1-8B-Instruct generation
- **v1 prompt configs**:
  - `configs/nepali/gen/zs_nepali_v1.json` -- zero-shot v1
  - `configs/nepali/gen/fs5_nepali_v1.json` -- few-shot v1 (fewshot disabled)
- Core generation architecture:
  - JSON prompt config loading (system prompt + user templates + fewshot)
  - Devanagari validation (Unicode range check, Latin rejection)
  - Retry logic with seed increment
  - CSV output with full metadata and status tracking
  - Llama-specific JSON salvage (doubled quotes, freeform text, Devanagari digits)

### Contributors
- Jeromy Chang: Initial scripts and configs
