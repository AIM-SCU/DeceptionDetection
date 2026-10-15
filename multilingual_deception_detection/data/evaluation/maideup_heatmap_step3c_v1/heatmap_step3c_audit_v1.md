# MAIDE-UP heatmap Step 3C audit

**STEP 3C: PASS.** Protocol-native AI-positive F1 was computed directly from the five frozen Step-2 canonical tables. Legacy metrics were opened only after the 3,600-cell native ledger and 4,000-value display ledger had passed their initial validation.

## Metric and identity

Positive: `AI GENERATED`; negative: `HUMAN`. Only valid predictions enter TP/FP/TN/FN; invalid calls remain assigned and counted as invalid. `F1_AI = 2TP/(2TP+FP+FN)`, `precision = TP/(TP+FP)`, and `recall = TP/(TP+FN)`; each zero denominator returns 0, following the frozen Step-1 contract and judge protocol. Values retain Python double precision in CSV text.

Each prediction-population SHA-256 is over lexicographically sorted UTF-8 compact JSON arrays `[language,target_id,review_id,true_label,pred_label]`, with `ensure_ascii=False` and one LF per valid record. Backend roles are fixed in the primitive cell key; paths and call provenance are excluded. Step-3A assigned, HUMAN, AI, and valid hashes and all seven population counts were reproduced exactly from an on-disk sorted observation index. Observation identities and labels came only from canonical Step-2 tables.

The primary metric path increments integer confusion counts while streaming rows. A separate path encodes each sorted valid truth/prediction pair into a 0–3 code, tabulates codes, and computes harmonic precision/recall F1. The maximum independent F1 difference was 2.2204460492503131e-16, under the 1e-15 tolerance. A second physical pass verified all ledger counts, identities, display source references, numeric values, and canonical order indices. No Cross diagonal was created as a primitive Cross cell.

## Cardinality and legacy reconciliation

Every method has 80 Seen, 80 LOGO, and 560 true Cross primitive cells; its display has 80 Seen, 80 LOGO, and 640 Cross matrix values. All 4,000 display values trace to primitive metric row IDs, with Seen diagonal and Cross off diagonal.

Before value comparison, 3,440 cells were classified `EXPECTED_EXACT_MATCH`: 720 traditional detector LR cells, 1,440 few-shot cells, and 1,280 zero-shot Seen/Cross cells. The detector references are per-cell `generated_f1` records with frozen production/prediction/metric identities; few-shot references are the audited canonical cell source table; zero-shot references are the canonical production audit's paired Seen/Cross cells. Legacy confusion counts and valid totals were compared in addition to F1. Legacy few-shot Cross diagonal presentation rows duplicate Seen and were not counted twice. All expected exact comparisons passed; maximum F1 difference 1.1102230246251565e-16, tolerance 1e-15.

The 160 zero-shot LOGO cells are `NOT_EXPECTED_TO_MATCH`: the final assigned reviews came from the documented post-inference Step-1D allocation. The historical aggregate audit has no LOGO cells and cannot prove equivalent allocation. No alternative selection was searched. These cells are valid native outputs, but no exact legacy F1 claim is made.

The reconciliation ledger records each classification, reference path and record locator, reason, values, difference, tolerance, and result. No matched sensitivity metric, inference, heatmap, or Step 3D output was produced.
