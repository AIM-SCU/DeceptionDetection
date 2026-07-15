# Interim F1 Repair Smoke 1

`repair_v1_smoke1` is superseded by `repair_v1_smoke2`. Do not submit the smoke1 Slurm array.

`repair_v1_smoke1` is a noncanonical repair-generation smoke array derived from the committed `repair_v1` manifests. It is only for validating real production backend integration and strict repair success on a representative subset.

It must write only to:

`unified_pipeline/runs/interim_f1_full_matrix_v2_repair_smoke1`

It must not be treated as the canonical repair output root:

`unified_pipeline/runs/interim_f1_full_matrix_v2_repair_v1`

Run only the Slurm array wrapper:

`sbatch unified_pipeline/scripts/slurm/interim_f1_repair_v1_smoke1_array.sbatch`

After completion, return the Slurm stdout/stderr logs plus each smoke cell's `generation/repair_completion.json`, `generation/repair_checkpoint.json`, `generation/repair_attempts_lenmatched.jsonl`, generated clean CSVs, and `config/repair_provenance.json`.
