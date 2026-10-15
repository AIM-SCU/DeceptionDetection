# Scientific protocol distinctions

## Population and sampling

The frozen generated-review release records 9,985 source targets and 79,880 generator slots. It contains 79,667 accepted generated rows and 213 terminal missing slots; missing slots are not review rows. Its complete matched core is 9,673 targets. A global U+FFFD overlay removes 74 targets, leaving the detector/judge core of 9,599. The original split assignments remain: 7,679 train, 954 validation, 966 test targets.

The final classical models train on train data only. Validation selected lowercase=True, Logistic Regression C=100, and LinearSVC C=1. Character 3–5 gram TF–IDF is train-fitted, with NFC normalization, max_features=200000, and balanced classifier class weights. Source models/vectorizers are reused across Cross evaluations. LOGO fitting excludes the held-out generator. Canonical detector performance uses the TEST split. The completed point-metric package contains 80 Seen, 560 Cross, and 80 LOGO records per classifier. Production metric fields, including balanced accuracy, remain as recorded; the validation-only selection contract has a distinct metric scope.

Zero-shot independently executes binary and confidence conditions for eight judges over all 86,391 review realizations in the 9,599-target core, spanning the frozen splits. Each condition has 691,128 calls. The unique-call pool has one HUMAN and eight generated realizations per target; paired generator analysis views reuse the HUMAN prediction without creating another inference. Combined canonical completion is 1,382,250 valid and six confidence-invalid responses.

Few-shot handpicking selected 70 HUMAN examples and 240 AI examples. Seventy HUMAN demonstration target IDs are excluded globally from the broader corpus; 35 intersect the 9,599-target core. The scoring core is therefore 9,564 targets, containing 86,076 unique review realizations. Each condition builds 1,377,216 balanced relationship-specific experimental units: 153,024 Seen, 1,071,168 Cross, and 153,024 LOGO_NONSELF. HUMAN observations are reused across contexts, so expanded units are dependent. FS_BINARY has 64 invalid results; FS_CONFIDENCE has none.

Seen/Cross uses six examples, three per class. LOGO_NONSELF uses fourteen examples, seven per class; generated demonstrations exclude the judge's generator. Cross changes the relationship between demonstration-source generator and judge, not a detector training source. Preserve the precise backend role mappings in the original contracts. LOGO here does not mean the same operation as detector leave-one-generator-out fitting.

## Demonstration authority and repair

The original selected candidate IDs, text hashes, selected flags, source record IDs, condition-specific assignment manifests, and ordered sequences are authoritative. Example blocks use the frozen SHA-256 mirrored ordering algorithm and exact rendered text without normalization. Administrative identifiers/generator fields are hidden from the visible example grammar.

The initial block reuse permitted exact AI demonstration/self-review collisions in 1,646 requests across 97 AI reviews. A request-local amendment replaced only the colliding demonstration using the frozen AI_PRIMARY candidate rank/ID rule within the same language/generator, then regenerated those requests under new content-addressed IDs. Final canonical outcomes comprise 2,752,786 clean original units and 1,646 repaired units; superseded contaminated outcomes are excluded. The completed canonical audit, not the earlier readiness README, establishes final status.

The replacement registry, old-to-new mappings, repair rule, and final canonical source inventory are essential. The 2,606 shared-base-target overlaps across different generators are distinct realizations allowed by the documented gate. They are not exact scored-review demonstration collisions. Replacing the handpicked pool with new random examples would define a different experiment.

## Native and matched comparisons

The Step-3C primary ledger has 3,600 primitive cells across LR, ZS_BINARY, ZS_CONFIDENCE, FS_BINARY, and FS_CONFIDENCE. It stores original confusion counts, validity/coverage counts, F1, and population hashes. Its display ledger contains 4,000 values because Cross diagonals reuse Seen cells. These ledgers supply the 60 primary F1 figures.

Zero-shot LOGO uses a frozen, post-inference, outcome-blind allocation. It is an analysis assignment, not a recovered historical production allocation. All 160 zero-shot LOGO F1 cells are explicitly not expected to reproduce an earlier LOGO aggregate. Do not tune that assignment to outcomes.

Step-3D is a secondary matched-population sensitivity. Detector-anchored Seen/Cross uses exact detector TEST identities. FS-anchored LOGO uses its original assigned generator; the relevant ZS generated prediction may come from an existing ZS Cross call. Matched detector-versus-judge LOGO is NOT_DEFINED because the generator roles select different observations.

The separate `zs_vs_fs_comparison_v1` package aligns 2,754,432 FS units to 1,377,216 unique ZS predictions, intentionally repeating ZS predictions across FS relationship contexts. Performance uses pair-valid common support; invalids remain in coverage. It provides descriptive matched differences and transitions, not IID row-wise inference. Target-cluster bootstrap was explicitly deferred.

## Calibration

Canonical top-label ECE measures confidence in the returned label against whether that label is correct. It does not bin P(AI) against AI prevalence. Its ten fixed bins are [0.50,0.55), …, [0.95,1.00], with 1.00 in the final bin. Confidence enters without pre-binning rounding. Each nonempty bin contributes `(n_bin / N_valid) * abs(bin_accuracy - mean_confidence)`; empty bins contribute zero. Invalid responses remain assigned for coverage and are excluded from performance denominators.

For ROC-AUC, P(AI) is confidence for an AI label and 1-confidence for a HUMAN label. Binary conditions have no continuous confidence and no ECE/AUC value. Hard-label authority is the independently returned condition-specific label.

E1B applied the recovered historical zero-shot rule to few-shot as a **canonical extension**, rather than claiming historical FS calibration was already frozen. Archived pilot code instead calculates class-probability ECE over [0,1]; that metric belongs to a different protocol.

The calibration freeze has 1,440 PROTOCOL_NATIVE and 1,440 MATCHED_SENSITIVITY primitive cells. All 720 native ZS/FS paired assigned-population hashes differ; all 720 matched pairs agree. Matched assignment precedes validity filtering and retains condition-specific valid counts; it is not an implicit pair-valid intersection. This differs from the separate FS-aligned comparison package's pair-valid rule. E2 expands some unique ZS calls into multiple analysis rows: six terminal invalid calls become seven invalid rows, including a LOGO reuse. FS confidence has no invalid rows.

Primary ECE is reproducible from E4 persisted bin primitives. E6 contains display/comparison ledgers and E7 contains 24 primary heatmaps. Six auxiliary reliability diagrams and historical reconciliation groups are outside the primary set. E8 human review is operator attestation, not a new independent visual inspection. Frozen values remain unchanged.

## Latest pairwise protocol

The sole published pairwise experiment is MAIDEUP_PAIRWISE_PRIMARY_V1. Its authoritative definitions are in `configs/judge/maideup_pairwise_primary_v1/experiment_contract_v1.json`, `primary_prompt_v1.txt`, `parser_contract_v1.json`, `production_contract_v2.json`, and `analysis_contract_v1.json`. The executable pass mapping is `scripts/maideup_pairwise_primary_v1_protocol.py::PASSES`.

Exactly one HUMAN review and one generated review are selected per target from the 9,599-target core across all original splits. Generator allocation is balanced globally and within language/city/sentiment strata through the frozen hash-ranked quota/max-flow procedure. O1 A/B assignment is balanced globally (4,799/4,800) and within language/city/sentiment/assigned-generator cells. O2 is a mechanical swap of the same reviews. Root seed: 9043916140201550164. Pair-specific repeat seeds use SHA-256 under the DECODING namespace; they are not the literal integers 1, 2, and 3.

| Condition | Pass | Ordering | Decoding seed | Purpose |
| --- | --- | --- | --- | --- |
| O1R1 | P1_O1R1 | Frozen initial O1 | seed_R1 | Primary classification |
| O2R1 | P2_O2R1 | Exact A/B swap of O1 | Same seed_R1 | Swap and position controls |
| O1R2 | P3_O1R2 | Same O1 reviews/order | seed_R2 | Repeat reliability |
| O1R3 | P4_O1R3 | Same O1 reviews/order | seed_R3 | Repeat reliability |

Eight judges each complete 9,599 calls in each pass: 307,168 terminal calls overall, with no missing calls or unresolved infrastructure outcomes. The completion receipts and global independent audit establish production status; earlier contracts with pending checkpoint fields describe their preparation date, not current completion. The frozen strict analysis completion is `results/maideup_pairwise_primary_v1/analysis_v1/primary_analysis_complete_v1.json`.

Ties are not permitted. The task assigns one review HUMAN and the other AI GENERATED. For a valid output, the review assigned AI GENERATED is the selected generated candidate; classification correctness asks whether it is the true generated review. The strict parser requires exactly one JSON object, exactly review_A/review_B keys, and both exact labels once each. Duplicate keys, fences, explanations, alternate labels, repeated labels, or malformed output are invalid. No normalization, repair, or semantic reprompt is applied. Model-invalid output remains terminal with no prediction. Infrastructure failures may receive the same-call infrastructure retry permitted by the production contract (at most three attempts); the final audit observed one attempt for every call.

Primary F1_AI and accuracy use valid O1R1 outcomes; each valid pair contributes two labels and F1 equals accuracy under this forced-choice confusion construction. Pairwise accuracy uses correct selected AI / valid O1R1 pairs. P_A and D=2*P_A-1 use valid O1R1/O2R1 calls. Swap consistency and swap-robust accuracy require both orientations valid. Test-retest requires all three O1 repeats valid; supplementary pairwise retest agreements use their own pair-valid supports. End-to-end correctness, swap reliability, and test-retest sensitivities use all assigned pairs and retain invalid failures in the denominator. Zero valid support is JSON null / CSV NA, never an invented zero F1. The CSVs retain numerators, denominators, excluded-invalid counts, and per-pass invalid counts.

The frozen statistics use 10,000 pair-cluster bootstrap replicates with seed 6326643992990078352, stratified by language/sentiment/assigned-generator; the four-pass/eight-judge bundle travels together. Directional exact binomial tests use the eight-judge Holm family. A later frozen relaxed-parser sensitivity reuses these same four passes and remains a separately named secondary analysis; it does not replace strict predictions or permit ties. No final pairwise PNG was certified in the inspected final result packages. No figure or new metric has been manufactured. Human annotation completion is not established.
