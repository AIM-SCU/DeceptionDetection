# unified_pipeline

`unified_pipeline/` is a greenfield, self-contained pipeline scaffold for the new unified pipeline.

The Python import package remains `unified_baseline` for this naming-cleanup step; only the repository root directory was renamed.

This package is intentionally isolated from the legacy English and Nepali pipelines. Do not import modules from those older pipelines here, and do not shell out to their scripts.

Milestone status:
- Milestone 1 scaffold is in place.
- Milestone 2 added the canonical review schema, human dataset loader, split manifest loader, and normalized split export.
- Milestone 3 adds the generation stage, prompt loader adapter, deterministic exemplar selection, and the CPU-only `mock_generator` backend.
- Milestone 4 adds the integrity stage with conservative exact-match checks, blank/usable checks, duplicate detection, and lightweight script checks.
- Milestone 5 adds eval-input builders for detector, single-judge, primary pairwise, and homogeneous pairwise control inputs.
- Milestone 6 adds the unified XLM-RoBERTa-base detector stage with fresh per-run training, held-out test prediction export, and explicit detector metrics.
- Milestone 7 adds the single-judge stage with preserved prompt-format loading, deterministic `mock_judge` execution, probability parsing, and calibration/discrimination metrics.
- Milestone 8 adds the pairwise stage with preserved prompt-format loading, deterministic `mock_judge` execution, swap-normalized aggregation, and the reliability layer.
- Milestone 9 adds real local-model backends for generation, single-judge, and pairwise judge execution while keeping the mock backends available for smoke tests.
- Milestone 10 adds the aggregate stage with canonical run summaries, flattened run summary rows, and a compact primary-metrics table.
- The pre-smoke compatibility patch adds first-class English MAiDE-up prompt compatibility before real English runs.
- Existing prompt assets from the prior baselines are intentionally preserved and reused as data.
- Aggregate outputs are now written at:
  - `aggregate/run_summary.yaml`
  - `aggregate/run_summary.json`
  - `aggregate/run_summary_row.csv`
  - `aggregate/primary_metrics_row.csv`

What exists now:
- a public entrypoint
- a typed CLI and resolved config object
- a centralized artifact path resolver
- a run context that bootstraps run directories and config files
- a fixed stage engine with load/split, generation, integrity, eval-input, detector, single-judge, and pairwise stages wired in, while later stages remain stubbed

The integrity checks are conservative and CPU-only:
- exact normalized duplicate detection
- exact normalized leakage checks against exemplar/train/test human text
- blank/usable checks for generated rows
- lightweight expected-script checks for Nepali/English runs

The eval-input builders are deterministic and CPU-only:
- detector inputs combine human rows with usable generated rows
- single-judge inputs use held-out test rows only
- primary pairwise inputs are swap-balanced generated-vs-human test pairs
- homogeneous controls are real-vs-real and generated-vs-generated only

The detector stage is shared across languages:
- the baseline detector family is fixed to XLM-RoBERTa-base
- detector training is fresh per run from `eval_inputs/detector_train.csv`
- held-out predictions are exported to `detector/predictions.csv`
- detector metrics are exported to `detector/metrics.yaml`

The single-judge stage is now wired:
- it consumes `eval_inputs/single_judge_test.csv`
- held-out predictions are exported to `single_judge/predictions.csv`
- calibration and discrimination metrics are exported to `single_judge/metrics.yaml`
- the CPU-only `mock_judge` backend is available for smoke tests

The pairwise stage is now wired:
- it consumes `eval_inputs/pairwise_test_pairs.csv`
- it also consumes the homogeneous controls `pairwise_control_real_vs_real.csv` and `pairwise_control_generated_vs_generated.csv`
- raw pairwise decisions are exported to `pairwise/raw_decisions.csv`
- swap-normalized logical-comparison outputs are exported to `pairwise/normalized_decisions.csv`
- primary, reliability, and control summaries are exported to the reserved pairwise YAML artifacts

The aggregate stage now summarizes any completed run:
- it reads the current run root and collects whatever prior stage artifacts exist
- it writes a canonical hierarchical summary to `aggregate/run_summary.yaml` and `aggregate/run_summary.json`
- it writes a flattened one-row run summary to `aggregate/run_summary_row.csv`
- it writes a compact comparison row to `aggregate/primary_metrics_row.csv`
- it tolerates intentionally skipped later stages and leaves missing metrics blank

Pairwise identity and reliability:
- `comparison_group_id` identifies the underlying logical comparison, such as one generated review matched to one human review at a given `k_index`.
- `evaluation_pass` distinguishes repeated evaluations of that same logical comparison; the current values are `initial` and `retest`.
- Because pairwise inputs are swap-balanced, each logical comparison pass produces two raw rows: one unswapped row and one swapped row.
- In practice, raw row identity is `(comparison_group_id, evaluation_pass, swap_flag)`, while normalized logical-comparison identity is `(comparison_group_id, evaluation_pass)`.
- If a logical comparison is selected for test-retest, grouping only by `comparison_group_id` will make it appear to have four raw rows instead of two; that is expected and is not a normalization bug.
- Primary pairwise metrics should be read from the `initial` pass unless explicitly stated otherwise, while `retest` is reserved for repeatability and reliability analysis.

Prompt-family compatibility is now explicit:
- Nepali prompt families remain JSON-output prompts with JSON-style exemplar assistant payloads
- English MAiDE-up prompts are supported as plain-text-output prompts with plain-text exemplar assistant payloads
- the converted English split manifest now lives in `configs/english/splits/maideup_baseline_split_manifest_v1.json`
- the normalized English human CSV is the intended unified input, while the legacy English targets inventory and raw source CSV remain reference-only

Nepali unified split manifest:
- source human dataset: `languages/nepali/datasets/yt_nepali_movie_reviews/processed/processed_clean.csv`
- legacy split sources: `languages/nepali/datasets/yt_nepali_movie_reviews/splits/train.csv` and `languages/nepali/datasets/yt_nepali_movie_reviews/splits/test.csv`
- derivation rule: keep legacy `test.csv` unchanged as unified `test`; take a deterministic 20% stratified subset of legacy `train.csv` by `sentiment` as unified `exemplar`; assign the remaining legacy train IDs to unified `train`
- within each sentiment bucket, review IDs are sorted numerically and the exemplar quota is assigned by the largest-remainder rule
- checked-in manifest: `configs/nepali/splits/yt_nepali_movie_reviews_split_manifest_v1.json`
- regeneration command: `python unified_pipeline/scripts/create_nepali_split_manifest.py`

Real local backends are now available for Milestone 9:
- generation supports `mock_generator`, `qwen3`, `qwen35`, and `llama31`
- single-judge and pairwise judge support `mock_judge`, `qwen3`, `qwen35`, and `llama31`
- the validated working env for the current unified-pipeline path is `deceptiondetect_qwen35`
- Qwen3.5 support is verified via the upgraded Transformers runtime
- smoke validation has passed for generation, single-judge, and pairwise with `qwen3`, `qwen35`, and `llama31`
- default local model paths are:
  - `/WAVE/datasets/oignat_lab/QWEN3`
  - `/WAVE/datasets/oignat_lab/QWEN3.5_9B`
  - `/WAVE/datasets/oignat_lab/Meta-Llama-3.1-8B-Instruct`
- local backend loading is path-only and does not default to Hugging Face downloads
- tokenizer/model loading uses `local_files_only=True` and fails clearly on missing paths or runtime incompatibilities
- `mock_generator` and `mock_judge` remain the intended smoke-test backends for CPU-only environments

Mixed-backend lifecycle handling is now explicit:
- same-backend local runs can stay in one process and reuse the loaded runtime across generation, single-judge, and pairwise stages
- mixed generator/judge local runs can unload the current runtime before a different backend is needed, including `gc.collect()`, `torch.cuda.empty_cache()`, and `torch.cuda.ipc_collect()` when CUDA is available
- `run_unified_primary.py` now exposes `--mixed_backend_mode auto|in_process|staged_subprocess`
- the default `auto` policy resolves to in-process for same-backend runs and staged subprocess execution for mixed-backend runs, which is the safe default for matrix jobs
- staged subprocess mode automatically splits the run after `build_eval_inputs` and resumes the later detector/judge/aggregate stages in a fresh process without changing artifact names or schemas

Nepali baseline matrix workflow:
- dedicated runner: `scripts/run_nepali_baseline_matrix.py`
- generator prep runs once per generator backend through `load_and_split -> generate -> integrity -> build_eval_inputs -> detector`
- judge fanout reuses the shared generator prep root, resumes from `single_judge`, and skips detector on the judge legs
- pairwise control families can be capped with `--pairwise_control_max_logical`; the cap applies separately to `control_real_vs_real` and `control_generated_vs_generated`
- the dedicated matrix runner defaults that cap to `24` unless you override it
- primary pairwise comparisons stay full; only the homogeneous control families are capped
- the matrix runner prints the exact generator-prep and judge-fanout commands before executing them

Baseline thinking policy:
- structured-output baseline runs default to `thinking_enabled=false`
- this applies to generation, single judge, and pairwise judge
- Qwen chat-template rendering requests `enable_thinking=False` when the tokenizer exposes that control
- use `--enable_thinking` or `--disable_thinking` on `run_unified_primary.py` when you want to override the baseline policy for a separate experiment

Nepali smoke harness:
- tiny smoke manifest: `configs/nepali/splits/yt_nepali_movie_reviews_smoke_manifest_v1.json`
- smoke manifest sizes: `exemplar=20`, `train=12`, `test=12`
- selection rule: within each full-manifest split, group IDs by sentiment, allocate the target count proportionally with the largest-remainder rule, then take the lowest numeric IDs in each sentiment bucket
- smoke matrix runner: `scripts/run_nepali_smoke_matrix.py`
- prompt configs used by the smoke matrix:
  - generation: `configs/nepali/gen/fs2_nepali_v3.json`
  - single judge: `configs/nepali/judge/judge_single_v3.json`
  - pairwise judge: `configs/nepali/judge/judge_pairwise_v3_tie.json`
- one combo example:
  - `python unified_pipeline/scripts/run_nepali_smoke_matrix.py --generators qwen3 --judges llama31 --out_root /path/to/smoke_runs`
- full matrix example:
  - `python unified_pipeline/scripts/run_nepali_smoke_matrix.py --out_root /path/to/smoke_runs`
- add `--skip_detector` for a faster diagnostic pass, `--dry_run` to print commands only, and `--continue_on_error` to keep going after a failed combo

Recorded English smoke verification:
- environment: conda env `deceptiondetect`
- host/context: `oignat01`
- successful command path: unified pipeline English real-path run through `detector`
- XLM-R loaded and trained on CUDA
- `detector/predictions.csv`, `detector/metrics.yaml`, and detector stage markers were written successfully

The stage names and artifact layout are reserved and must remain stable for later milestones.
