# MAIDE-UP zero-shot canonical results and audit v1

Audit verdict: **PASS WITH DOCUMENTED EXCEPTIONS**.

This package covers the independently materialized `ZS_BINARY` and `ZS_CONFIDENCE` production conditions. Each condition contains 691,128 scientific calls: 8 judges x 86,391 frozen review realizations. The common expected population is 9,599 targets in ten languages, with one HUMAN and eight `AI GENERATED` realizations per target. Of 1,382,256 expected calls, 1,382,250 are terminal `completed_valid` and 6 are terminal `model_invalid`; residual infrastructure failure and missing counts are zero.

The authoritative inputs are the immutable production index at `data/manifests/maideup_llm_judge_zero_shot_production_v1`, the append-only attempts below `reports/maideup_llm_judge_zero_shot_production_v1`, and the frozen protocol/configuration assets listed in `run_provenance.json`. No model inference, response repair, relabeling, exclusion change, rebalancing, or deduplication was performed.

## Metric contract

`AI GENERATED` is positive. Hard metrics use the returned label on valid responses; zero division is 0; coverage is N valid / N expected. For `ZS_CONFIDENCE`, confidence is confidence in the returned label, P(AI)=confidence for an AI label and 1-confidence for a HUMAN label. ROC-AUC is empirical and tie-aware. Selected-label ECE uses ten frozen bins over [0.50,1.00]. Binary-condition ROC-AUC/ECE fields are intentionally blank.

Atomic generator cells contain the HUMAN review and the selected generator review for every target in a language. HUMAN predictions are reused only as an analysis view and are never treated as extra inference calls. Pooled overall/language rows use every unique inference call once. Generator summaries include both pooled pair rows and the frozen unweighted language macro; overall summaries likewise include unique-call pooled and unweighted-language-macro rows. `aggregation_method` makes these distinct.

## Inclusion/state policy

`completed_valid` enters metrics. `model_invalid` is terminal and excluded from performance metrics but counted against coverage. `infrastructure_failure` may retry only the identical scientific call; a later terminal record is recovered. A terminal record forbids later attempts. In these outputs there are no invalid or infrastructure-failure attempts and therefore no recovered calls.

## Files

- `completion_audit.csv`: unique-call completion by condition and judge.
- `cell_metrics.csv`: finest condition x judge x language x generator paired cells.
- `overall_metrics.csv`, `language_metrics.csv`, `generator_metrics.csv`, `language_generator_metrics.csv`: canonical breakdowns with explicit aggregation methods.
- `confidence_metrics.csv`: confidence-condition metric views.
- `calibration_bins.csv`: nonempty ECE-bin counts and sufficient summaries.
- `retry_invalid_audit.csv`: aggregate attempt-layer, retry, parser-invalid, and serialization accounting.
- `terminal_invalid_records.csv`: record-level inventory of all terminal invalid responses.
- `anomalies.csv`: concrete non-performance audit exceptions.
- `run_provenance.json`: hashes, runs, models, population, contracts, and all 128 source attempt-file identities.
- `verification_report.json`: independent package/source reconciliation assertions.
- `audit_report.md`: concise scientific audit.
- `package_manifest.json`: package file inventory and purposes.
- `checksums.sha256`: SHA-256 for every stable package file except the checksum file itself.

No scientific performance interpretation is made here.
