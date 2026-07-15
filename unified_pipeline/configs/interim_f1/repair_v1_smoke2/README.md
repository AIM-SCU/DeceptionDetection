# Interim F1 Repair Smoke 2

`repair_v1_smoke2` supersedes `repair_v1_smoke1`. It keeps the same six smoke cells and 18 selected target IDs, but exercises the target-aware max-new-token correction and the original item-level allowed word-count interval for replacement acceptance.

It must write only to:

`unified_pipeline/runs/interim_f1_full_matrix_v2_repair_smoke2`

It must not be treated as the canonical repair output root:

`unified_pipeline/runs/interim_f1_full_matrix_v2_repair_v1`

Run only the Slurm array wrapper:

`sbatch unified_pipeline/scripts/slurm/interim_f1_repair_v1_smoke2_array.sbatch`

After completion, return the Slurm stdout/stderr logs plus each smoke cell's `generation/repair_completion.json`, `generation/repair_checkpoint.json`, `generation/repair_attempts_lenmatched.jsonl`, generated clean CSVs, and `config/repair_provenance.json`.
