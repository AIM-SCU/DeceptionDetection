# Zero-shot production scientific audit

## 1. Scope discovered

The authoritative conditions are `ZS_BINARY` and `ZS_CONFIDENCE`. The judge set is `qwen35_9b, gemma3_12b, llama31_8b_instruct, ministral_8b, aya_expanse_8b, command_r7b, phi_4, pangea_7b`; the generator set is identical; languages are `Chinese, English, French, German, Italian, Korean, Romanian, Russian, Spanish, Turkish`. The population is the frozen 9,599-target detector-eligible all-split matched core, yielding 86,391 review realizations and 691,128 calls per condition.

## 2. Completion integrity

All 128 expected shards are `COMPLETE`. `ZS_BINARY`: 691,128/691,128 accepted valid. `ZS_CONFIDENCE`: 691,122/691,128 accepted valid, with 6 terminal model-invalid responses. Failed, missing, duplicate, unexpected, and retry counts are zero.

## 3. Population integrity

Every expected target has exactly one HUMAN and one generated realization from each of eight generators. Expected membership is identical across conditions. Accepted-valid review membership also matches for seven judges; `llama31_8b_instruct` has 6 binary-only valid review realizations because their confidence responses are terminal invalid. Accepted target-level membership still matches exactly (0 condition-only targets), because other realizations keep all affected targets represented. The expected unique-call class balance per condition/judge is 9,599 HUMAN and 76,792 `AI GENERATED`; paired language-generator cells are balanced before invalid-output exclusions.

## 4. Cross-condition comparability

Population membership and truth labels match. Scientific call IDs are disjoint because condition is frozen into identity. Output roots, SLURM job IDs, v2 execution IDs, raw responses, and prompt hashes are condition-specific, with zero job/execution identifier overlap. This supports independent inference rather than retrospective confidence annotation.

## 5. Metric-contract verification

The hash-pinned `metric_specification_v1.json` and implementation define returned-label hard classification, `AI GENERATED` positive, valid-only metrics, zero-division 0, exact confidence transformation, tie-aware ROC-AUC, and ten-bin selected-label ECE. Aggregation methods are explicit in every row. No unresolved metric definition was used.

## 6. Metric reconstruction verification

Every pooled row's TP/FP/TN/FN reproduces F1, accuracy, precision, and recall. Counts reconcile from atomic cells to paired generator pools and from unique language groups to the unique overall pool. Macro rows are independently reproduced as unweighted means of ten language rows and intentionally have blank confusion cells.

## 7. Confidence-metric verification

Every stored confidence re-parsed under the frozen v2 parser and lies in [0.50,1.00]. ROC-AUC uses P(AI) from the frozen top-label transformation. ECE bin boundaries and contributions are retained in `calibration_bins.csv`.

## 8. Anomalies

Five exceptions are recorded in `anomalies.csv`: absent official final reconciliation, stale prepared/not-submitted status fields, an untracked project directory under the enclosing Git HEAD, missing upstream revision strings for six judges, and six frozen terminal invalid confidence responses. Only the six invalids change metric inclusion, exactly as required by the frozen valid-only/coverage policy.

## 9. Final audit verdict

**PASS WITH DOCUMENTED EXCEPTIONS**. The completed scientific call universe, population, condition independence, terminal-invalid treatment, and reconstructed metrics reconcile. The six invalids are transparently excluded from valid-only performance metrics and retained in coverage/accounting.
