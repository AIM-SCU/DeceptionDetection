# Interim F1 Smoke Submission Guide

This guide is for the interim matched-evaluation rerun preparation. Codex must not submit jobs. The user runs `sbatch` manually.

## Smoke Order

Submit the six smoke jobs first. They use tiny English and Nepali split manifests and write to:

`unified_pipeline/runs/interim_f1_full_matrix_v1_smoke`

Each smoke cell runs generation, integrity, sanity checks, eval-input construction, word TF-IDF + LR, character TF-IDF + LR, aggregation, and then the post-cell verifier. Single-judge and pairwise-judge inference are skipped; their input CSVs are still built.

The English source dataset is referenced read-only from the protected historical repository because it is not present in the clean code worktree:

`/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/languages/english/datasets/human_reviews_normalized__maideup_baseline_en.csv`

## Proceed Criteria

Proceed to full-job planning only if all six smoke jobs:

- exit 0;
- produce `config/provenance.json`;
- produce `verification/cell_verification.json` with `"ok": true`;
- produce both `detector/tfidf_lr_word/predictions.csv` and `detector/tfidf_lr_char/predictions.csv`;
- keep `single_judge` and `pairwise` stages marked `skipped`;
- show no detector exclusions, split overlap, missing pairwise swaps, or provenance failures.

## Inspecting Jobs

Use `squeue -u "$USER"` for queue state. Check logs under:

`unified_pipeline/slurm_logs/interim_f1/`

Return the `.out` and `.err` files for each smoke job, plus each smoke run's:

- `config/provenance.json`
- `aggregate/run_summary.yaml`
- `detector/detector_summary.yaml`
- `verification/cell_verification.json`
- `verification/cell_verification.txt`

## Resume Safety

Do not use `--overwrite` for full jobs. If a smoke job fails after creating a run root, review the failure first. Resume only with an explicit manual decision and the same cell ID.

## Smoke Commands For User Submission

```bash
sbatch unified_pipeline/scripts/slurm/interim_f1_smoke_english_llama31.sbatch
sbatch unified_pipeline/scripts/slurm/interim_f1_smoke_nepali_fs2_llama31.sbatch
sbatch unified_pipeline/scripts/slurm/interim_f1_smoke_english_qwen3.sbatch
sbatch unified_pipeline/scripts/slurm/interim_f1_smoke_nepali_fs2_qwen3.sbatch
sbatch unified_pipeline/scripts/slurm/interim_f1_smoke_english_qwen35.sbatch
sbatch unified_pipeline/scripts/slurm/interim_f1_smoke_nepali_fs2_qwen35.sbatch
```

## Clean Full Matrix V2 Array

The clean nine-cell full rerun uses:

`unified_pipeline/configs/interim_f1/full_matrix_v2.json`

It writes only to this immutable output root:

`unified_pipeline/runs/interim_f1_full_matrix_v2`

The v2 matrix explicitly authorizes closest-valid out-of-range selection when no in-range candidate is available after five attempts. Closest-valid rows are verifier warnings, not automatic full-run failures, only when the full generated pool passes the length distribution gate, all expected counts are complete, and no final generated row is excluded from detector or judge inputs. Smoke verification remains strict.

Submit the full array manually with:

```bash
sbatch unified_pipeline/scripts/slurm/interim_f1_full_matrix_v2_array.sbatch
```

The array maps indices `0-8` to:

- `0`: `english_llama31`
- `1`: `english_qwen3`
- `2`: `english_qwen35`
- `3`: `nepali_fs2_llama31`
- `4`: `nepali_fs2_qwen3`
- `5`: `nepali_fs2_qwen35`
- `6`: `nepali_zs_llama31`
- `7`: `nepali_zs_qwen3`
- `8`: `nepali_zs_qwen35`

Logs are written under:

`unified_pipeline/slurm_logs/interim_f1_full_matrix_v2/`

For each completed cell, return the Slurm `.out` and `.err` files plus:

- `config/provenance.json`
- `generation/generation_summary.yaml`
- `generation/generation_attempts_lenmatched.jsonl`
- `analysis/sanity_v2/sanity_summary.json`
- `analysis/sanity_v2/word_count_summary.csv`
- `analysis/sanity_v2/word_count_distribution_tests.csv`
- `eval_inputs/detector_test.csv`
- `eval_inputs/single_judge_test.csv`
- `eval_inputs/pairwise_test_pairs.csv`
- `detector/tfidf_lr_word/predictions.csv`
- `detector/tfidf_lr_char/predictions.csv`
- `aggregate/run_summary.yaml`
- `verification/cell_verification.json`
- `verification/cell_verification.txt`

## Legacy Full Job Note

The older one-cell full `.sbatch` files remain under `unified_pipeline/scripts/slurm/` for historical traceability. Use the v2 array above for the clean nine-cell rerun; it caps concurrency at three tasks with `#SBATCH --array=0-8%3`.
