# Interim F1 Matched-Evaluation Code Freeze

Experiment: Matched TF-IDF versus Single-LLM-Judge Detection, with Pairwise Human-Likeness as a separate evaluation track.

Creation timestamp: 2026-07-14T23:32:14-07:00

Original repository path: `/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection`
Resolved original repository path: `/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection`
Original branch: `F1-diagnostic`
Base commit: `646be1c6ceeb94d0b4445226c49459beeeec889c`
Base commit date: `2026-04-29T16:02:48-07:00`
Base commit subject: `Add detector scoreboards and train-fraction ablations`

New branch: `interim-f1-matched-eval`
Clean worktree path: `/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1`

Active entrypoint: `unified_pipeline/scripts/run_unified_primary.py`
Active package path: `unified_pipeline/src/unified_baseline`

## Included Path Groups

- `unified_pipeline/scripts/run_unified_primary.py`
- `unified_pipeline/pyproject.toml`
- `unified_pipeline/README.md`
- `unified_pipeline/src/unified_baseline/**/*.py`
- `unified_pipeline/src/unified_baseline/README.md`
- `unified_pipeline/configs/**/*.json`
- `unified_pipeline/configs/**/*.yaml`
- `unified_pipeline/configs/**/*.yml`
- `configs/nepali/judge/judge_single_v3.json`
- `configs/nepali/judge/judge_pairwise_llama_v2_tie.json`
- Relevant `unified_pipeline/tests/**/*.py` files that exercise included production code
- `.gitignore` hunk adding `.vendor/`
- `unified_pipeline/reports/interim_f1_code_freeze.md`
- `unified_pipeline/reports/interim_f1_environment_snapshot.txt`

## Excluded Path Groups

- Top-level legacy modifications under `scripts/eval/**`
- Top-level legacy modifications under `scripts/gen/**`
- Top-level `configs/nepali/**` changes
- All changes under `languages/nepali/runs/**`
- Deleted generated CSVs and deleted legacy FS5 configuration
- Top-level `unified_baseline/**`
- Generated experiment outputs, run directories, logs, Slurm logs, temporary files, caches, `.vendor`, `.codex`, model weights and adapters
- Phase 10 fine-tuning data
- Advisor-analysis outputs
- Existing machine-specific environment export files such as `unified_pipeline/deceptiondetect_qwen35_env_export.yml`
- Python caches and bytecode

Original legacy and generated changes were not copied into this clean worktree. Canonical experiment input selection and input hashing are deferred to Step 2. Model revisions and checksums remain to be captured with the eventual run configuration.

No model inference was performed during this code-freeze checkpoint.

## Validation Remediation

Selected validation interpreter: `/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python`

Selected conda environment: `deceptiondetect_qwen35`

Pytest availability: not available in the selected project runtime. The unrelated `inspiration_benchmark_pilot_py312` environment has pytest 9.1.0 but lacks active pipeline dependencies such as `sklearn`, so it was not selected.

The executable validation gate used `unittest` with the selected project runtime. It ran 133 active production-code tests successfully:

- `unified_pipeline.tests.test_aggregate`
- `unified_pipeline.tests.test_artifacts`
- `unified_pipeline.tests.test_cli_config`
- `unified_pipeline.tests.test_detector`
- `unified_pipeline.tests.test_detector_gate`
- `unified_pipeline.tests.test_eval_inputs`
- `unified_pipeline.tests.test_generation`
- `unified_pipeline.tests.test_generation_token_metadata`
- `unified_pipeline.tests.test_integrity`
- `unified_pipeline.tests.test_length_matching`
- `unified_pipeline.tests.test_pairwise`
- `unified_pipeline.tests.test_runtime_lifecycle`
- `unified_pipeline.tests.test_sanity`
- `unified_pipeline.tests.test_single_judge`
- `unified_pipeline.tests.test_tfidf_detector`

`unified_pipeline/tests/test_splits.py` is a relevant pytest-only split validation test. No existing project runtime with both pytest and the active dependencies was available, so it was not executed with pytest. It passed static bytecode compilation with the selected interpreter.

Excluded tests and reasons:

- `unified_pipeline/tests/test_real_backends.py`: includes tests for excluded `run_nepali_smoke_matrix.py` and `run_nepali_baseline_matrix.py` wrapper scripts.
- `unified_pipeline/tests/test_nepali_zs_workflow.py`: targets excluded Nepali smoke/baseline/lenmatched wrapper scripts.
- `unified_pipeline/tests/test_phase10_lora_trainer.py`: targets excluded Phase 10 LoRA training script.
- `unified_pipeline/tests/test_english_workflow.py`: targets excluded English smoke/baseline/lenmatched wrapper scripts.
- `unified_pipeline/tests/test_distmatched_matrix.py`: targets excluded distmatched matrix wrapper scripts.
- `unified_pipeline/tests/test_english_prompt_compat.py`: mixes active prompt-loader coverage with excluded top-level Nepali generation config `configs/nepali/gen/fs2_nepali_v3.json` and excluded converter script `unified_pipeline/scripts/convert_maideup_split_manifest.py`.
- `unified_pipeline/tests/test_english_smoke_manifest.py`, `unified_pipeline/tests/test_nepali_manifest.py`, and `unified_pipeline/tests/test_nepali_smoke_manifest.py`: target excluded manifest helper scripts.
- `unified_pipeline/tests/test_matrix_summary_regression.py`: modified snapshot hunk targeted excluded matrix wrapper scripts; the clean worktree keeps the base version out of the freeze commit.

## Config Dependency Closure

The copied unified configs under `unified_pipeline/configs/**` are lightweight source configs. The active CLI accepts prompt config paths at runtime through `--gen_prompt_config`, `--single_judge_prompt_config`, and `--pairwise_judge_prompt_config`; model weight paths and run outputs were not followed into the freeze.

Two top-level Nepali judge prompt configs were included because the relevant included single-judge and pairwise-judge tests reference them directly and they exercise the active `unified_baseline.judges.prompt_loader` schema:

- `configs/nepali/judge/judge_single_v3.json`
- `configs/nepali/judge/judge_pairwise_llama_v2_tie.json`

These two files are small JSON prompt definitions and secret-pattern scanning found no credential-bearing values.

## Known Portability Risks

- `unified_pipeline/src/unified_baseline/runtime/model_registry.py` contains local `/WAVE/datasets/oignat_lab/...` model paths.
- Some lightweight Phase 10 configs under `unified_pipeline/configs/english/**` reference local `/WAVE/...` adapter, model, and analysis paths. The referenced artifacts themselves were not copied or committed.
- The environment snapshot was collected from the active base conda environment on this machine and is not a lockfile.
