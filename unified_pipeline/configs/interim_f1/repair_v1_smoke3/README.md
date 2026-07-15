# Interim F1 Repair Smoke 3

`repair_v1_smoke3` is a noncanonical focused repair-generation smoke for the deterministic length-feedback retry mechanism. It covers the two smoke2 unresolved cells plus a Nepali ZS Qwen3 stress slice.

## Scientific contract

The length-feedback retry is a quality-control correction inside repair generation. It uses only generation-time validity information from the previous draft: parse status, language check, wrapper check, collision check, word count, target word count, and the original item-level allowed interval. It does not use detector predictions, judge outputs, F1, labels beyond the existing generation constraints, or any downstream outcome.

Attempt 1 remains the original production prompt. Attempts 2-5 receive deterministic feedback only when the previous parsed draft was otherwise valid but outside the original interval, or distinctness guidance when the previous draft collided. The five-attempt budget is unchanged, closest-valid/out-of-range fallback remains prohibited, and final repaired cells must still pass the unchanged integrity, length, and sanity gates.

It must write only to:

`unified_pipeline/runs/interim_f1_full_matrix_v2_repair_smoke3`

It must not be treated as the canonical repair output root:

`unified_pipeline/runs/interim_f1_full_matrix_v2_repair_v1`

Run only the Slurm array wrapper:

`sbatch unified_pipeline/scripts/slurm/interim_f1_repair_v1_smoke3_array.sbatch`

After completion, return the Slurm stdout/stderr logs plus each smoke cell's `generation/repair_completion.json`, `generation/repair_checkpoint.json`, `generation/repair_attempts_lenmatched.jsonl`, generated clean CSVs, and `config/repair_provenance.json`.
