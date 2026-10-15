# MAIDE-UP 60 heatmaps: Step 3B metric-population policy freeze

**STEP 3B: PASS.** The primary metric population is **PROTOCOL_NATIVE**. The original 60 figures retain each method's frozen Seen, LOGO, and true off-diagonal Cross populations. `CROSS_MATRIX[A,A]` will later take its native Seen cell with `cell_regime=SEEN`; `CROSS_MATRIX[A,B]` for A≠B will take the native Cross cell with `cell_regime=CROSS`. No metric or figure was calculated in this step.

## Native comparisons

Step 3A proves exact assigned-population equality for binary versus confidence within ZS and separately within FS. Native ZS versus FS compares the frozen protocols; it is not a literal prompt-only comparison because FS excludes 35 scored targets and its LOGO generator assignments change when quotas are recalculated. Native detector versus judge Seen/Cross is structurally comparable, with different scored universe sizes. Native detector versus judge LOGO is a structural protocol comparison only; its generated-review selections and backend roles are not observation-matched. These categories are machine-readable in `heatmap_step3b_comparability_contract_v1.csv`.

## Separate matched-comparison sensitivity populations

The three immutable identity files are **secondary selections**. They do not replace any native Step-2 row or primary figure:

| Secondary population | Assigned anchor rows | Required rows found in each of ZS_BINARY, ZS_CONFIDENCE, FS_BINARY, FS_CONFIDENCE |
|---|---:|---:|
| DETECTOR_ANCHORED_SEEN | 15,456 | 15,456 |
| DETECTOR_ANCHORED_CROSS | 108,192 | 108,192 |
| FS_ANCHORED_LOGO | 153,024 | 153,024 |

Seen is anchored to the exact traditional detector TEST identities in each language/generator cell. Cross is anchored to the exact off-diagonal detector TEST cells. Its scientifically corresponding judge cell is explicitly mapped: detector **training source B, evaluated generator A** maps to judge **evaluated generator A, judge B**. This transposes the display positions while preserving both methods' frozen role meanings. Each anchor identity is matched on language, target ID, review ID, and true label, with the cell/backend roles also checked. Every required judge row was found exactly once.

FS_ANCHORED_LOGO uses the frozen FS LOGO assigned identities, including the FS-selected generated backend for each target and judge. Step 3A proved that FS_BINARY and FS_CONFIDENCE have identical assigned cells. For each ZS condition, the same HUMAN observation is selected from its canonical ZS LOGO HUMAN row; the FS-assigned nonself generated observation is selected from its existing ZS Cross row at generated backend G and judge J. This is possible because ZS production judged every review with every judge. The canonical ZS LOGO allocation and rows remain unchanged. All 153,024 required source rows were found exactly once in each of the four judge conditions.

The identity files contain no prediction, confidence, correctness, F1, or validity-status field. They were constructed from detector TEST membership and FS LOGO assignment identities before any validity filtering. Each file was independently checked for sorted unique identities, balanced HUMAN/AI assigned counts, role mapping, row count, and SHA-256. The selected source coverage was checked against the canonical Step-2 tables with an on-disk SQLite index. No inference or population resampling occurred.

## Assigned versus valid support

The matching contract is defined at the **assigned** level. Later metric construction will apply each method's frozen terminal valid/invalid policy to the selected rows and report assigned and metric-valid support separately. An invalid prediction remains assigned, is excluded from valid-only F1, and is never replaced or resampled. None of those outcomes influenced the matched identities.

## Detector/judge LOGO boundary

**DETECTOR_JUDGE_LOGO_MATCHED_ANALYSIS = NOT_DEFINED.** Detector LOGO tests each heldout generator; judge LOGO assigns one nonself generated realization per target and judge. Forcing either selection to match the other would redefine a frozen experiment. This is a scientific nondefinition, not a missing computation and not an NA metric value.

`heatmap_step3b_metric_population_contract_v1.yaml` freezes the native and secondary rules. `heatmap_step3b_matched_population_manifest_v1.json` lists the three selection files and exact method coverage. `heatmap_step3b_manifest_v1.json` records governing artifact and output hashes. No F1, confusion matrix, heatmap, or Step 3C extraction was produced.
