# MAIDE-UP V2 final classical-detector protocol

Status update (2026-09-08): validation Stages 1–3 are complete, lowercase=True,
LR C=100, and LinearSVC C=1 are explicitly frozen, and the final methodology
freeze has been created. The historical prospective design below is retained
as provenance. Current production authority and the prediction-only boundary
are documented in `maideup_detector_prediction_only_production_v1.md`. Phase A
and canonical TEST inference still require separate explicit authorization.

The primary detector is NFC-normalized canonical rendered review text with a
character 3–5 gram TF–IDF representation and balanced logistic regression.
The required classical sensitivity is `LinearSVC` consuming the exact same
train-fitted TF–IDF matrix. The machine-readable authority is
`configs/maideup_detector_final_protocol_v1.json`.

The primary population is the frozen eight-backend matched target core after a
global U+FFFD quality overlay. If any human or accepted generated realization
contains U+FFFD, its target is excluded from the human row, all eight generated
rows, every regime, and the already assigned split. The frozen V2 release is
never modified. `scripts/build_maideup_detector_population_v2.py` creates the
versioned overlay and target population with source hashes checked before and
after its bounded streaming scan.

The frozen build found 75 offending generated realization rows and zero human
rows (84 U+FFFD code points), belonging to 74 unique targets. Excluding those targets leaves 9,599 eligible
targets: 7,679 train, 954 validation, and 966 test. This corresponds to 9,599
human rows and 76,792 generated rows (86,391 longform rows total).

Seen uses one human and one source-generator row per target. Cross-generator
evaluation reuses the source model and train-fitted vectorizer; target-generator
text never enters fitting. LOGO train/validation uses one human row plus seven
generated rows per target, with the held-out generator absent. LOGO test uses
one human and one held-out generated row.

The unmasked NFC representation is primary. The predefined artifact-control
sensitivity removes deterministic, metadata-derived hotel/city spans found by
NFC plus Unicode casefold exact matching on both classes. It uses no fuzzy
matching or sentinels and collapses each Unicode whitespace run to one ASCII
space after removal.

## Frozen feature-cap decision

The completed production diagnostic is
`data/evaluation/maideup_multigen_v2/feature_cap_diagnostic_v1`. Its 80 cells
cover 10 languages by eight source generators. Reconciliation passed with
80/80 valid cells and zero missing, duplicate, failed, malformed, hash-mismatch,
status-mismatch, or warning cases. The content-addressed authorities are:

- production reconciliation SHA-256:
  `6026ad6667393492a95ebb8ca4a3b69dba420245d406f477da9169b35798ff86`;
- SLURM accounting overlay SHA-256:
  `fa76d2120377fe8bfbc8eb6162e849e9d67ea56fcde95a1f16da65e056a42978`.

Candidate vocabulary size ranged from 20,561 to 77,502 (median 44,239;
mean 44,665.875). The maximum was Russian × `command_r7b`. All 80
vocabularies were below 200,000: none equalled or exceeded the cap, every
retained fraction was 1.0, and no truncation occurred. The maximum used only
38.751% of capacity. There were no zero-feature train, validation, or test rows
and no descriptive rows with `nnz <= 5`.

Therefore `max_features=200000` is frozen as a conservative, inactive global
ceiling for these frozen detector training populations. It is not an
empirically optimized value and is not an active multilingual capacity
constraint. No classifier was fitted and no detector performance was used in
this decision; validation and test transforms served representation-coverage
diagnostics only, without test-label metrics.

The other frozen representation choices are `analyzer="char"`, character
`ngram_range=(3,5)`, NFC normalization, `strip_accents=None`, `min_df=2`,
`max_df=1.0`, `binary=False`, `norm="l2"`, `use_idf=True`,
`smooth_idf=True`, and `sublinear_tf=False`. Still provisional pending the
validation-only study are `lowercase=True` versus `False`, logistic-regression
`C`, and LinearSVC `C`.

## Prospective validation-only design

The smallest sufficient design is staged. Stage 1 compares lowercase `True`
(the default) with `False` using logistic regression at `C=1.0` over all 80
language × source-generator populations. It requires 160 TF–IDF fits, 160 LR
fits, and 160 validation cells. Each train matrix, validation transform, and
label vector is persisted as a content-addressed cache bundle.

After lowercase is frozen, LR `C` selection reuses the selected-lowercase
Stage-1 `C=1` fits and requires only 320 additional fits for `C` in
`{0.01, 0.1, 10, 100}`. LinearSVC then requires 240 fits for `C` in
`{0.1, 1, 10}` using the same selected-lowercase sparse matrices. Thus the
complete study has 160 TF–IDF fits, 480 unique LR fits, 240 LinearSVC fits, 720
classifier fits, and 720 validation evaluation cells. TF–IDF is never refitted
for a classifier or `C` value.

Only the detector-eligible matched population of 9,599 targets is permitted,
with existing split assignments unchanged. Each source-specific train or
validation population contains one human and one realization from that source
generator per matched target. Underlying target sets remain identical across
the eight generators within each language. Backend-specific enlarged
populations are prohibited. Test labels and test performance cannot participate
in configuration selection; there is no n-gram, feature-cap, language-specific,
or generator-specific search.

## Validation metric and selection contract

GENERATED is positive (`1`) and HUMAN is negative (`0`). Every result records
exactly five scientific metrics: generated-class F1 and accuracy as main
metrics, plus ROC-AUC, generated-class precision, and generated-class recall as
secondary metrics. It also records TP, FP, TN, and FN. LR ROC-AUC uses the
generated-class probability; LinearSVC ROC-AUC uses `decision_function`
without calibration. Balanced accuracy is not part of this metric or selection
contract.

Selection uses unweighted means across the 80 language × source-generator
cells, plus language means across each language's eight sources. The primary
selection statistic is mean generated-class F1 and the co-main guardrail is
mean accuracy. ROC-AUC, precision, and recall are reported but cannot affect
selection.

For lowercase and each classifier's `C`, retain the default unless an
alternative meets all four frozen criteria: mean F1 improvement at least
`0.005`; mean accuracy delta at least `-0.005`; positive language-mean F1 delta
in at least 6/10 languages; and no language-mean F1 delta below `-0.01`.
Multiple qualifying `C` candidates are ordered by highest mean F1. Candidates
within strictly less than `0.001` mean F1 are tied, then resolved by proximity
to `C=1` on the log10 scale and finally by the smaller `C`. These rules are
prospective and may not change after validation results are observed.

Future provenance must use the complete scientific identity implemented in
`scripts/maideup_detector_protocol_v2.py`. Language/generator-only lookup is
not supported. Duplicate complete identities, input hash mismatches,
`ConvergenceWarning`, or `max(n_iter_) >= max_iter` fail closed.
The convergence record must persist warnings and iteration state and invalid
fits cannot enter aggregation.

Stage 1 is implemented by
`scripts/run_maideup_detector_validation_stage1_v1.py`, with fail-closed bundle
validation, atomic promotion, 160-cell reconciliation, and deterministic
lowercase decision artifacts in
`scripts/maideup_detector_validation_contract_v1.py`. The prepared SLURM array
is `slurm/run_maideup_detector_validation_stage1_v1.sbatch`; it contains no
submission command and refuses execution without an explicit authorization
environment variable. Every result binds release, overlay, matched population,
backend train and validation split artifacts, language, source, representation, lowercase, vectorizer,
classifier, `C`, seed, train and validation population hashes, ordered record
identity hashes, vocabulary, convergence state, metrics, cache artifacts, and
implementation hashes. The runner opens only release-manifest-bound train and
validation split files; the combined pair file and test split file are never
opened. Test metadata is used only while checking the matched target manifest's
global split integrity. Test text and labels are not loaded, retained,
transformed, or scored.

## Stage-1 canary and operational review

The canonical task mapping uses two 80-cell blocks. Indices 0–79 are
`lowercase=True`, and 80–159 are `lowercase=False`. Within either block,
`base_index = array_index % 80`, `language_index = base_index // 8`, and
`source_index = base_index % 8`, using the frozen language and source orders.
Russian × `command_r7b` × lowercase `False` is therefore task 141.

The wrapper's output-root override moves the result, matrix cache, failures,
reconciliation, and decision namespace together. Canary submission must also
override SLURM stdout/stderr paths. Output location is execution provenance but
is excluded from scientific identity, while collisions within either namespace
remain fatal.

The prepared request is one CPU, 8 GiB, one hour, and at most eight concurrent
tasks, with every numerical thread variable fixed to one and CUDA disabled.
This provides substantial headroom over the diagnostic maximums: about 229 MB
Python RSS, 2.05 seconds, 1,580 train rows, approximately 1.34 million train
nonzeros, 16.2 MB train CSR storage, and 2.1 MB validation CSR storage. The LR
fit and compressed cache writes add work but do not justify the earlier 96 GiB,
12-hour diagnostic request.

A canary is operational only. Success requires scheduler `COMPLETED/0:0`, the
exact task-141 identity, validated atomic bundle promotion, all cache and
implementation hashes, valid convergence, no warning or failure sidecar, the
exact five metrics and consistent confusion counts, train-only TF–IDF,
validation-only transformation, a closed test firewall, and recorded wall
time/RSS/cache sizes. Metric magnitudes cannot change thresholds, candidates,
`C`, lowercase policy, feature settings, or any other scientific methodology.
The lowercase decision remains unavailable until reconciliation proves all 160
production cells valid. Stage 2/3 must load and reproduce the content-addressed
decision artifact; a missing, edited, or manually overridden decision fails.
