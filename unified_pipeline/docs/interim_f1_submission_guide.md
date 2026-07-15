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

## Full Jobs Prepared But Not Authorized

The nine full `.sbatch` files are prepared under `unified_pipeline/scripts/slurm/`. Do not submit them until the smoke outputs above have been reviewed and Step 2D explicitly authorizes full execution.

Recommended maximum full-job concurrency after approval: two jobs at a time, unless the scheduler confirms separate L40S GPUs for three concurrent jobs.
