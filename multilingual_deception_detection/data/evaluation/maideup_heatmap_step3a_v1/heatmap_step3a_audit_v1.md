# MAIDE-UP 60 heatmaps: Step 3A population equivalence audit

**STEP 3A: PASS.** This is an outcome-blind population audit. No F1, accuracy, other performance metric, heatmap, matched analysis subset, or new inference was produced.

## Scientific identity and assigned/valid distinction

A primitive metric cell is identified by `(method, analysis_regime, language, cell_row_backend, cell_col_backend)`. Within a cell, one classification observation is identified by `(language, target_id, review_id, true_label)`. This includes the actual review realization and truth while excluding source-file paths, call IDs, and prediction outcomes that do not define the evaluated observation. Backend roles are fixed by the cell; the same review may intentionally appear in several zero-shot HUMAN or detector/judge views.

The hash input for each observation is the UTF-8 JSON array `[language,target_id,review_id,true_label]`, with no ASCII escaping or optional spaces, followed by LF. Sort these serialized identities lexicographically, concatenate, and SHA-256 hash. The inventory contains separate assigned, HUMAN, AI, and valid-subset hashes. An invalid call remains assigned and contributes to the assigned hash; it is omitted only from the valid hash.

The package has 3,600 primitive cell inventory rows: 80 Seen, 560 true off-diagonal Cross, and 80 LOGO per method. These cells sum to all 5,658,048 Step-2 canonical rows. There are no synthetic Cross diagonals or `CROSS_MATRIX` rows.

## Binary versus confidence

Every corresponding assigned cell matches exactly for ZS_BINARY versus ZS_CONFIDENCE and separately for FS_BINARY versus FS_CONFIDENCE (720 cells per pair). Invalidity changes valid membership, not assignment:

| Pair | Assigned left-only | Assigned right-only | Valid-population differences |
|---|---:|---:|---|
| ZS_BINARY / ZS_CONFIDENCE | 0 | 0 | Confidence has six invalid Cross analysis rows and one invalid LOGO row; the LOGO row reuses one of those six source calls. |
| FS_BINARY / FS_CONFIDENCE | 0 | 0 | Binary has 1 invalid Seen, 61 invalid Cross, and 2 invalid LOGO rows; confidence has none. |

## Zero-shot versus few-shot

The **5,040-row count gap per corresponding condition** is exactly the 35 in-primary demonstration targets excluded from few-shot scoring: 560 Seen + 3,920 Cross + 560 LOGO zero-shot rows. Every exclusion identity is listed in the difference manifest and belongs to the frozen `demo_target_exclusions.csv` entries with `in_primary_scored_population=yes` and `scored_rows_excluded=9`. `freeze_manifest.json#scored_population` records 9,599 baseline and 9,564 retained targets. The few-shot runtime builder `load_population()` applies these exclusions before building requests.

| Regime, per ZS/FS condition pair | ZS assigned | FS assigned | Intersection | ZS-only | FS-only |
|---|---:|---:|---:|---:|---:|
| Seen | 153,584 | 153,024 | 153,024 | 560 | 0 |
| Cross | 1,075,088 | 1,071,168 | 1,071,168 | 3,920 | 0 |
| LOGO | 153,584 | 153,024 | 117,631 | 35,953 | 35,393 |

LOGO has an additional **identity** difference beyond the 560 excluded rows. Among 9,564 retained targets and eight judges, 35,393 assigned generated realizations differ between the canonical zero-shot allocation on 9,599 targets and the frozen few-shot allocation on 9,564 targets. Each changed assignment produces one ZS-only and one FS-only generated observation. The remaining 41,119 retained generated assignments agree; the 76,512 retained HUMAN assignments agree. The exact changed review IDs occur in the difference manifest. The few-shot LOGO generated rows were checked against the preexisting `build_logo_allocation()` rule in `scripts/build_maideup_few_shot_runtime_bundle_v1.py`: remove demonstration targets before quota calculation, hash-order the retained targets and slots, then assign one of seven nonself generators. All observed few-shot LOGO assignments match that rule. No unexplained ZS/FS assigned identity remains.

Thus **“ZS and FS differ only by added demonstrations” is not literally true of the frozen scored populations**. Seen/Cross differ only by the frozen anti-leakage exclusions; their common assigned population could later be obtained by an outcome-blind ZS restriction to the FS scored targets. For LOGO, merely restricting the existing canonical ZS LOGO table to those targets does not align generated review identities. The universal ZS tensor contains the predictions needed for a separately specified aligned slice, but no such matched subset was constructed here.

## Traditional detector versus single-judge methods

Traditional Seen cells and judge Seen cells align by language and evaluated generator. In all 80 Seen cells for each judge condition, all 15,456 detector assigned observations appear in the judge cell with the same review ID and true label. The detector uses TEST only (966 targets); none of the 35 few-shot excluded primary targets appears in its TEST rows.

Traditional Cross cells use row A as **training generator** and column B as **evaluated generator**. Judge Cross cells use row A as **evaluated generator** and column B as **judge**. Those visual coordinates do not identify corresponding cells, so a same-coordinate cell comparison would be scientifically misleading. LOGO columns likewise mean heldout/evaluated generator for the detector but judge backend for judge methods. For these regimes, the comparison artifact includes exact **regime-level unique-review projections**, which remove repeated analysis views while retaining review ID, target ID, language, and true class.

| Judge condition | Regime projection | Detector reviews | Judge reviews | Intersection | Detector-only | Judge-only |
|---|---|---:|---:|---:|---:|---:|
| ZS_BINARY / ZS_CONFIDENCE | Seen or Cross | 8,694 | 86,391 | 8,694 | 0 | 77,697 |
| FS_BINARY / FS_CONFIDENCE | Seen or Cross | 8,694 | 86,076 | 8,694 | 0 | 77,382 |
| ZS_BINARY / ZS_CONFIDENCE | LOGO | 8,694 | 60,440 | 6,065 | 2,629 | 54,375 |
| FS_BINARY / FS_CONFIDENCE | LOGO | 8,694 | 60,072 | 6,081 | 2,613 | 53,991 |

The exact review IDs and labels agree in every intersection because they are part of the comparison identity. Detector observations are a strict assigned subset of judge Seen and Cross review projections; a common TEST review population is available without new inference. Detector LOGO is not a subset of judge LOGO: the detector evaluates each heldout generator's review, while each judge LOGO cell selects one nonself generator per target. Their unique-review intersection is available, but it does not equate the original cells' different backend roles. No final matched comparison design was selected.

## Files and validation

`heatmap_step3a_population_inventory_v1.csv.gz` records cell counts and deterministic hashes. `heatmap_step3a_population_comparisons_v1.csv.gz` records 3,212 exact cell or documented projection comparisons and intersection arithmetic. `heatmap_step3a_population_differences_v1.csv.gz` contains 2,253,757 actual differing observation records, including assigned and valid scopes. `heatmap_step3a_zs_fs_difference_decomposition_v1.csv` groups the exact ZS/FS differences by condition pair, regime, language, cell backend roles, true class, side, and frozen cause; the full target/review identities remain in the difference manifest. The population hashes reproduced identically on a second on-disk inventory pass. An independent pass verified every difference record count against its comparison's left/right-only counts. All 35 excluded target IDs and all few-shot LOGO generated assignments were checked against frozen artifacts. The validation and manifest record hashes and status.
