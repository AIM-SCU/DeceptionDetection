# MAIDE-UP Matched Zero-Shot vs Few-Shot Comparison v1

Status: **PASS — scientific interpretation ready**

This package aligns every final canonical few-shot experimental unit to the canonical zero-shot prediction for the same scored review and judge under the analogous condition. Zero-shot predictions are intentionally replicated across few-shot relationship contexts to preserve matched weighting; these expanded rows are not independent observations.

## Alignment

- FS units: 2,754,432
- Matched: 2,754,432
- Unmapped / ambiguous: 0 / 0
- Unique represented zero-shot predictions: 1,377,216
- Historical/noncanonical zero-shot mappings: 0

## Matched overall results

Binary few-shot changed predicted-AI prevalence from 1.115% to 15.962%, recall from 0.804% to 20.158%, accuracy from 49.690% to 54.197%, and F1 from 0.0157 to 0.3056.

Confidence few-shot changed predicted-AI prevalence from 0.776% to 17.550%, recall from 0.616% to 21.141%, accuracy from 49.839% to 53.591%, F1 from 0.0121 to 0.3130, ROC-AUC from 0.5076 to 0.5501, and ECE from 0.4309 to 0.3615.

The bounded diagnostic classification is: **both criterion/prevalence shift and discrimination improvement**. A special Seen advantage is not supported by the prespecified descriptive accuracy criterion across both conditions. Full transition, relationship, judge, language, confidence, and calibration evidence is in the CSV files and `scientific_story_summary.json`.

## Contract notes

- Positive class: `AI GENERATED`.
- Performance denominators: pair-valid common support; invalids remain in coverage accounting.
- Accuracy comparisons use the balanced FS-aligned support, not the old raw 1:8 zero-shot pool.
- Confidence score: returned confidence for AI predictions and `1-confidence` for HUMAN predictions.
- ECE: selected-label confidence, ten fixed 0.05-width bins over [0.50, 1.00].
- No row-wise IID tests or intervals were computed. Cluster bootstrap by base target ID is deferred.
- No inference, artifact repair, canonical-source mutation, or presentation graphics were performed.

The deterministic package top SHA-256 is recorded in `manifest.json`.
