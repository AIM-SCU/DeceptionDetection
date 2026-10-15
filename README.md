# Multilingual Deception Detection

## Overview

Research on multilingual human-versus-generated hotel review detection, with three experiment families: traditional detectors, single-judge evaluations, and the latest forced-choice pairwise experiment. Frozen scientific outputs are preserved with their original populations and metric definitions.

## Dataset

Ten languages: Chinese, English, French, German, Italian, Korean, Romanian, Russian, Spanish, and Turkish. Eight generators: Qwen3.5-9B, Gemma-3-12B, Llama-3.1-8B-Instruct, Ministral-8B, Aya-Expanse-8B, Command-R7B, Phi-4, and Pangea-7B (exact model identities are in the judge registries).

The generated reviews are hosted in the private [AIM-SCU dataset](https://huggingface.co/datasets/AIM-SCU/multilingual-deception-detection-generated-reviews), revision `fee828ff8bc285b7a9eaf634b96fea2955397dc9`. Authorized AIM-SCU access is required. Original MAiDE-up reviews, generated reviews, and model weights are excluded from this repository. [Data restoration requirements](docs/data_access.md) include original human data, exact handpicked examples, and private prediction archives for full replay.

The detector/judge core contains 9,599 targets after the frozen matched-core and U+FFFD eligibility filters. The frozen splits contain 7,679 training, 954 validation, and 966 test targets. Different evaluation families use different subsets of this core.

## Experiment 1 — Traditional Detectors

The completed classifiers are Logistic Regression (primary; C=100) and LinearSVC (sensitivity; C=1). Both use train-fitted NFC-normalized character 3–5 gram TF–IDF, at most 200,000 features, lowercase=True, balanced class weights, and frozen random-seed/configuration contracts.

* **Seen:** train on a source generator and evaluate that generator's TEST human/generated pairs.
* **Cross:** reuse the source-fitted detector on a different generator's TEST pairs; 560 off-diagonal cells per classifier.
* **LOGO:** fit with the held-out generator excluded and evaluate that generator's TEST pairs.

Each classifier has 80 Seen, 560 Cross, and 80 LOGO point records. Training, splitting, selection, metrics, and SLURM implementations remain under `multilingual_deception_detection/`. The final primary heatmaps display Logistic Regression; LinearSVC results remain separately labeled.

## Experiment 2 — Single-Judge Evaluations

Zero-shot binary, zero-shot confidence, few-shot binary, and few-shot confidence conditions are completed. Every condition has Seen, Cross, and LOGO analysis outputs, with method-specific generator roles.

* **Zero-shot Seen/Cross:** the generated-review generator equals/differs from the judge. Each judge independently scores one HUMAN and eight generated realizations per target. Generator-paired views reuse HUMAN predictions. LOGO is a frozen outcome-blind nonself allocation made after inference, not a recovered production allocation.
* **Few-shot Seen/Cross:** the demonstration-source generator equals/differs from the judge; generated targets match the demonstration source. Six demonstrations contain three per class. LOGO_NONSELF uses fourteen examples, seven per class, excluding the judge's generator from generated demonstrations and targets.

The populations are different: zero-shot uses 9,599 targets with unique-call HUMAN:AI composition 1:8; few-shot uses 9,564 targets and balanced relationship-specific populations after 35 core demonstration-target exclusions. Original handpicked selections, order, and 1,646 request-local repairs are preserved through identities and hashes; example text requires authorized private restoration. Native, matched-sensitivity, and pair-valid ZS–FS comparisons are separately labeled.

Confidence conditions have canonical top-label ECE with ten fixed bins over [0.50,1.00]. Binary conditions do not have ECE. The [scientific protocols](docs/scientific_protocols.md) explain exact populations, invalid denominators, calibration, and matching rules.

## Experiment 3 — Pairwise Evaluations

Only MAIDEUP_PAIRWISE_PRIMARY_V1 is included. Each of 9,599 fixed pairs contains one HUMAN and one AI review and is judged by eight models.

| Condition | Verified definition | Completed calls | Strict valid | Strict invalid |
| --- | --- | ---: | ---: | ---: |
| O1R1 | O1 initial ordering; seed_R1 | 76,792 | 47,085 | 29,707 |
| O2R1 | O2 exact A/B swap; same seed_R1 | 76,792 | 47,061 | 29,731 |
| O1R2 | O1 initial ordering; seed_R2 | 76,792 | 47,032 | 29,760 |
| O1R3 | O1 initial ordering; seed_R3 | 76,792 | 47,251 | 29,541 |

O1 is the frozen balanced initial A/B assignment. O2 swaps the same reviews. R1/R2/R3 identify frozen pair-specific decoding seeds; O1R1 and O2R1 share R1. **Ties are not permitted.** Valid responses assign exactly one HUMAN and one AI GENERATED label. Invalid responses receive no prediction and are excluded only from the relevant evaluable denominator; they remain in coverage and end-to-end sensitivities.

The recorded outcomes are primary O1R1 F1/accuracy, swap consistency, position preference P_A and D, swap-robust accuracy, repeat agreement, invalid rate, and separately named end-to-end sensitivities. The later relaxed-parser analysis of these same passes is secondary. All four passes and the strict analysis are complete; some judge metrics remain undefined because their strict outputs are all invalid. See [pairwise protocol and denominator definitions](docs/scientific_protocols.md#latest-pairwise-protocol).

## Results

The [complete condition inventory](docs/experiment_status.csv) identifies implementations, configurations, results, figures, and evidence. Paths below are relative to `multilingual_deception_detection/`:

| Output | Frozen location |
| --- | --- |
| LR and LinearSVC point results | `data/evaluation/maideup_multigen_v2/detector_production_metrics_v1/` |
| Full-precision LR summary CSVs | `reports/maideup_multigen_v2/advisor_reporting/` |
| Native F1 ledgers for LR and four judge conditions | `data/evaluation/maideup_heatmap_step3c_v1/` |
| Secondary matched F1 ledgers | `data/evaluation/maideup_heatmap_step3d_v1/` |
| Calibration bin primitives and display ledgers | `data/evaluation/maideup_calibration_step_e4_v1/`, `data/evaluation/maideup_calibration_step_e6_v1/` |
| Primary F1 figures (60 PNGs) | `data/evaluation/maideup_heatmap_step4_v1/figures/` |
| Primary ECE figures (24 PNGs) | `data/evaluation/maideup_calibration_step_e7_v1/figures/` |
| Pairwise strict results and intervals | `results/maideup_pairwise_primary_v1/analysis_v1/` |
| Same-experiment parser sensitivity | `results/maideup_pairwise_primary_v1/relaxed_sensitivity_analysis_v1/` |

No certified final pairwise PNG was identified. Frozen CSV/JSON outputs are provided without new figures or reconstructed results. Cross figure diagonals display Seen values; only off-diagonal cells constitute Cross results.

## Reproducibility

Verify the staged release from its root:

```sh
sha256sum -c SHA256SUMS
cd multilingual_deception_detection
python3 -B -m unittest discover -s tests -p 'test_maideup_pairwise_primary_v1_protocol.py'
python3 -B -m unittest discover -s tests -p 'test_maideup_calibration_metrics_v1.py'
```

[Reproduction instructions](docs/reproducibility.md) give original entry points, production phase order, data requirements, and remaining portability constraints. [Recorded environments](environments/README.md) distinguish detector, judge, statistics, and plotting profiles. The release supports inspection of frozen results and bounded tests. Full historical replay additionally needs authorized inputs, original environment bindings, and fixed output namespaces. No model inference is required to inspect the published results.

## Attribution and Limitations

This release preserves the AIM-SCU research artifacts and upstream MAiDE-up data provenance. No new licensing grant, author list, or publication citation is asserted; a redistribution license and citation metadata require owner confirmation before external publication. Model and dataset permissions remain governed by their respective owners.

Native zero-shot and few-shot outcomes are not a prompt-only controlled comparison. Detector TEST populations differ from all-split judge populations. Zero-shot LOGO is a post-inference analysis allocation. Few-shot relationship units reuse observations. Matched-comparison target-cluster intervals were deferred. Pairwise strict validity varies substantially across judges; undefined values are retained. Human pairwise annotation completion is not established. Exact data restoration and a portable Gemma runtime patch remain unvalidated; these limits prevent an unconditional end-to-end reproduction claim.
