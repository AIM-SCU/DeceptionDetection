# MAIDE-UP V2 prediction-only detector production

Status: `STATIC_GATE_READY_FOR_SUBMISSION_REVIEW`; Phase A, canonical TEST
inference, and every Slurm submission remain unauthorized and unexecuted.

## Frozen methodology

The final authority is
`data/evaluation/maideup_multigen_v2/detector_final_methodology_v1/final_detector_methodology_freeze_v1.json`.
It binds the validated feature-cap decision, lowercase=True freeze, primary LR
C=100 freeze, and sensitivity LinearSVC C=1 freeze. No further detector
hyperparameter selection is permitted.

The input is canonical rendered review text under `unmasked_primary`, normalized
with NFC only. There is no NFKC or language-specific preprocessing. TF-IDF is
character 3–5 grams, lowercase=True, `strip_accents=None`, `min_df=2`,
`max_df=1.0`, `max_features=200000`, float64, L2-normalized, with IDF,
smooth-IDF, non-binary counts, and no sublinear TF.

Primary LR uses L2/lbfgs, C=100, balanced class weights, tolerance 1e-4,
max_iter=2000, seed 12345, and `P(GENERATED) >= 0.5`. Sensitivity LinearSVC
uses L2 squared hinge, dual=True, C=1, balanced class weights, tolerance 1e-4,
max_iter=20000, seed 12345, and `decision_function >= 0`. SVC calibration and
probabilities are forbidden.

Only TRAIN is fitted. VALIDATION remains methodology-selection evidence and is
not combined with TRAIN. TEST never enters fitting.

## Production topology

Phase A1 has 80 array tasks. Each language × source-generator task loads its
TRAIN pair population, fits TF-IDF exactly once, and fits both LR and LinearSVC
on that same sparse matrix. Phase A2 has 80 language × held-out-generator tasks.
Each LOGO target contributes one human row and seven non-held-out generated
rows; the held-out generator is absent. Again, TF-IDF is fitted once and shared
by both classifiers.

The total is 160 vectorizer fits, 160 LR fits, 160 LinearSVC fits, and 320
classifier fits. Each content-addressed model directory contains one joblib
vectorizer, both joblib estimators, canonical vocabulary and IDF-state
artifacts, and a hash-bound manifest. Exact Python, sklearn, NumPy, SciPy, and
joblib versions are required at load time. Hash, configuration, vocabulary,
IDF, population, freeze, implementation, convergence, or version differences
fail before model use.

Phase B1 has 80 grouped tasks. One source bundle is loaded once and reused
across all eight target generators and both classifiers, producing 16 artifacts
per task: 80 Seen and 560 cross-generator groups per classifier. Phase B2 has
80 grouped LOGO tasks, each producing one LR and one SVC artifact for its
held-out generator. This yields 640 source-target plus 80 LOGO groups per
classifier, 720 per classifier, and 1,440 total. No fitting occurs in Phase B.

Phase C first requires 160/160 valid shared model bundles and then 1,440/1,440
valid prediction artifacts. It checks identity, exact records, hashes,
convergence, reuse, finite score domains, thresholds, duplicates, missing and
extra artifacts, and forbidden fields. It calculates no performance value.

## Canonical adapter and TEST firewall

The readiness audit opens only the release/population manifests and matched
target metadata. It validates frozen hashes, target IDs, record identities, and
counts (7,679 TRAIN, 954 VALIDATION, 966 TEST) without opening a TEST split
review file. Future TEST row loading fails unless
`MAIDEUP_DETECTOR_PRODUCTION_TEST_AUTHORIZED=YES` is present. The Phase-B
wrappers enforce the same gate before the Python process starts. Ordered TEST
rows bind test-population, record-order, target-order, and release-split hashes.

True labels are retained as record provenance only. Prediction formation uses
only scores, never labels. Production code has no performance-helper import,
correctness comparison, correctness flag, confusion count, aggregate, or other
performance calculation. A later separately authorized
`compute_maideup_detector_metrics_v1.py` may consume frozen predictions only;
it may not refit TF-IDF/classifiers or rerun inference.

## Prepared Slurm topology and resources

No wrapper contains a submission command. The prepared topology is:

| Phase | Tasks | Each task | CPU | RAM | Time | Throttle |
|---|---:|---|---:|---:|---:|---:|
| A1 source fitting | 80 | one vectorizer + LR + SVC | 1 | 4 GiB | 1 h | 8 |
| A2 LOGO fitting | 80 | one vectorizer + LR + SVC | 1 | 8 GiB | 2 h | 4 |
| B1 source-target prediction | 80 | 8 targets × 2 classifiers | 1 | 4 GiB | 1 h | 8 |
| B2 LOGO prediction | 80 | 1 target × 2 classifiers | 1 | 4 GiB | 30 min | 8 |
| C reconciliation | 1 | models, then predictions | 1 | 4 GiB | 1 h | 1 |

These requests are conservative relative to prior 140–230 MiB classifier
measurements and source feature diagnostics, while allowing extra headroom for
fresh TF-IDF fitting, larger seven-generator LOGO matrices, serialization, and
filesystem buffers. All numerical thread counts are fixed to one and CUDA is
disabled.

## Future commands — not executed

Use one immutable execution identity consistently. After separate Phase-A
authorization:

```bash
export MAIDEUP_DETECTOR_EXECUTION_ID=<approved-immutable-run-id>
export MAIDEUP_DETECTOR_PHASE_A_AUTHORIZED=YES
sbatch slurm/run_maideup_detector_phase_a1_source_fit_v1.sbatch
sbatch slurm/run_maideup_detector_phase_a2_logo_fit_v1.sbatch
```

After both arrays complete, reconcile models before any TEST authorization:

```bash
/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python scripts/run_maideup_detector_production_v1.py reconcile-models
```

Only after separate canonical TEST authorization and a passing model
reconciliation:

```bash
export MAIDEUP_DETECTOR_EXECUTION_ID=<same-approved-immutable-run-id>
export MAIDEUP_DETECTOR_PRODUCTION_TEST_AUTHORIZED=YES
sbatch slurm/run_maideup_detector_phase_b1_source_target_prediction_v1.sbatch
sbatch slurm/run_maideup_detector_phase_b2_logo_prediction_v1.sbatch
```

After both prediction arrays complete:

```bash
export MAIDEUP_DETECTOR_EXECUTION_ID=<same-approved-immutable-run-id>
export MAIDEUP_DETECTOR_PHASE_C_AUTHORIZED=YES
sbatch slurm/run_maideup_detector_phase_c_reconciliation_v1.sbatch
```

Phase C stops after completeness validation. It does not initiate another
phase.
