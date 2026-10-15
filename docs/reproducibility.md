# Reproducing the approved experiments

Run from `multilingual_deception_detection/` unless stated otherwise. The project-relative layout and original source bytes are retained. Local sibling imports, exact prompt bytes, seeds, and source-hash gates are preserved. Original contracts can reference excluded private inputs, logs, PDFs, and output paths; those references are upstream provenance, not promises that these files are public.

## Inspect and validate without inference

At the repository root, run `sha256sum -c SHA256SUMS`. The README's two unittest commands validate frozen prompt/parser behavior and canonical calibration arithmetic using synthetic inputs. No review corpus or weights are needed for those tests. The release preparation separately checks every published source copy and all 84 primary PNG hashes.

## Authorized private inputs

Restore the exact human/generated local schemas, IDs, rendered text hashes, original splits, eligibility overlay, handpicked examples/candidate pool, original pair manifest, and original prediction/terminal archives. See `data_access.md`. The three public identity projections preserve IDs/order/hashes and omit private text; they cannot replace whole-file hash-bound originals. Do not select new examples, resample populations, or change frozen hashes. A verified HF-to-local restoration adapter is not supplied.

## Original detector execution

The final training/prediction entry point is `scripts/run_maideup_detector_production_v1.py`. Its subcommands run in this order: fit-source (80 tasks), fit-logo (80 tasks), reconcile-models, predict-source-target, predict-logo, reconcile-predictions. The exact task maps and execution identity are in `scripts/maideup_detector_production_contract_v1.py` and the production freeze. Original SLURM wrappers are `slurm/run_maideup_detector_phase_a1_source_fit_v1.sbatch`, `run_maideup_detector_phase_a2_logo_fit_v1.sbatch`, `run_maideup_detector_phase_b1_source_target_prediction_v1.sbatch`, `run_maideup_detector_phase_b2_logo_prediction_v1.sbatch`, and `run_maideup_detector_phase_c_reconciliation_v1.sbatch` in the same directory. Validation scripts and frozen protocols preserve parameter selection and random seeds.

The CLI definitions can be inspected without training:

```sh
python3 -B scripts/run_maideup_detector_production_v1.py --help
python3 -B scripts/compute_maideup_detector_metrics_v1.py --help
```

The original source-fit invocation is `python3 scripts/run_maideup_detector_production_v1.py fit-source --task-index "$SLURM_ARRAY_TASK_ID" --execution-id "$MAIDEUP_DETECTOR_EXECUTION_ID"`. Use the exact frozen task/identity contracts, not an invented execution ID. The wrappers preserve original scheduler/account/path bindings and require local adaptation before use elsewhere.

## Original single-judge execution

Zero-shot uses `slurm/run_maideup_zero_shot_production_batched_v2.sh` with BACKEND, CONDITION (ZS_BINARY or ZS_CONFIDENCE), and SHARD_ID (0..7). That wrapper verifies model fingerprints and assets before invoking:

```sh
python3 scripts/run_maideup_zero_shot_production_batched_v2.py --backend "$BACKEND" --condition "$CONDITION" --shard-id "$SHARD_ID"
```

Use the included standard/Pangea SLURM profiles for their qualified routing. Both independently executed conditions must be restored; confidence labels cannot replace binary predictions.

Few-shot uses `scripts/run_maideup_few_shot_production_v1_2.py` and the exact staged launchers under `reports/maideup_llm_judge_final_v1/few_shot_production_staged_launcher_v1_2/slurm/`. The production shard command is `python3 scripts/run_maideup_few_shot_production_v1_2.py --shard-id "$SHARD_ID"`. The frozen shard registry determines valid shard identities. Include the request-local repair via `scripts/run_maideup_few_shot_self_demo_repair_v1.py` before final canonical audit and `scripts/compute_maideup_few_shot_metrics_v1.py`. Original pre-repair contaminated requests are superseded, never pooled into final metrics.

Native F1, matched sensitivity, and calibration are respectively governed by `scripts/build_maideup_heatmap_step3c_v1.py`, `scripts/build_maideup_heatmap_step3d_v1.py`, and the E1B/E2–E8 contracts. Calibration uses `scripts/maideup_calibration_metrics_v1.py` and persisted E4 bin primitives; no inference is needed to inspect the recorded decomposition.

## Original pairwise execution and analysis

Build pairs with `scripts/build_maideup_pairwise_primary_v1_pairs.py`, trials with `scripts/build_maideup_pairwise_primary_v1_trials.py`, and production calls with `scripts/build_maideup_pairwise_primary_v1_production_calls.py`. Hash-bound private review/pair files and model/runtime qualifications must be restored first. The original submission controller `scripts/submit_maideup_pairwise_primary_v1_production_pass.py` enforces pass order, reconciliation, and environment gates. The production runner invocation for each qualified backend and pass is:

```sh
python3 scripts/run_maideup_pairwise_primary_v1_production.py --mode PRODUCTION --backend "$BACKEND" --pass-id "$PASS_ID"
```

PASS_ID takes P1_O1R1, P2_O2R1, P3_O1R2, P4_O1R3 in that order. The relevant original GPU wrapper is `slurm/run_maideup_pairwise_primary_v1_production.sbatch`. Each pass requires its independent reconciliation receipt. Restore the final composition and use `python3 scripts/execute_maideup_pairwise_primary_v1_frozen_analysis_v1.py` for the frozen strict analysis under its recorded CPU environment. Its SLURM wrapper is `slurm/run_maideup_pairwise_primary_v1_frozen_analysis_v1.sbatch`. The later relaxed sensitivity is separately implemented in `scripts/run_maideup_relaxed_sensitivity_analysis_v1.py`; its outputs never replace strict results.

## Figures and environment limits

Original plotting commands are `python3 scripts/plot_maideup_heatmap_step4_v1.py` and `python3 scripts/plot_maideup_calibration_step_e7_v1.py`. They use frozen display ledgers and fixed output namespaces. Run only in a separate reproduction copy with its expected output directory cleared; do not overwrite the published figures. They may generate PDFs locally; only the frozen primary PNGs are published. No final pairwise figure command is asserted.

See `../environments/README.md` for recorded profiles. The exact plotting runtime, portable WAVE-path changes, private restoration adapter, and local Gemma configuration patch remain unresolved. A raw-terminal/clustered analysis replay requires private archives beyond the HF review snapshot. These are explicit reproducibility limits, not missing experimental results. Full inference, expensive statistics, or scheduler submissions were not run during release packaging.
