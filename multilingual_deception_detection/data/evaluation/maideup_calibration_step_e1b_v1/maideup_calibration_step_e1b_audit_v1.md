# MAIDE-UP calibration Step E1B methodology freeze, v1

**STEP E1B: PASS.** This package freezes a new canonical analysis decision. It computes no ECE, bin statistic, Brier score, negative log loss, calibration table, or figure, and it does not begin Step E2.

## HISTORICAL — recovered zero-shot rule

Step E1 identified the historical `ZS_CONFIDENCE` selected-label ECE in `configs/judge/maideup_llm_judge_final_v1/metric_specification_v1.json#top_label_ece` and its implementation in `scripts/maideup_llm_judge_protocol_v1.py:193-239`. The model reported a finite confidence in inclusive [0.50,1.00] that its **returned label** was correct. The per-row correctness indicator was one exactly when that returned label matched frozen truth. The confidence entered ECE unchanged; the separate derived `P(AI GENERATED)` did not enter historical ECE.

The rule has ten fixed, equal-width bins: `[0.50,0.55)`, `[0.55,0.60)`, `[0.60,0.65)`, `[0.65,0.70)`, `[0.70,0.75)`, `[0.75,0.80)`, `[0.80,0.85)`, `[0.85,0.90)`, `[0.90,0.95)`, and `[0.95,1.00]`. The implementation converts the parsed number via `Decimal(str(confidence))`, assigns exactly 1.00 to the final bin, and otherwise uses the fixed 0.05 index formula. Empty bins contribute zero. For each nonempty bin `b`, it computes `n_b`, `acc_b=mean(correct)`, and `conf_b=mean(returned confidence)`; ECE is `sum_b (n_b/N_valid) × |acc_b−conf_b|`, where `N_valid` is the valid count in that same population. It is an unscaled fraction, with no pre-binning rounding or ×100 conversion. The historical function requires nonempty valid input.

Historical zero-shot advisor ECE is per judge on unique valid calls for the overall value, with additional language and HUMAN/generated-backend pair groups. It is expected to reproduce only when the exact historical group and rule are reconstructed. Historical advisor tables are reconciliation targets, never a source of canonical metrics. Step E1 found no historical advisor LOGO ECE population and no frozen historical few-shot ECE definition or population.

## CANONICAL ANALYSIS DECISION — same rule, two conditions

The exact historical ZS **TOP-LABEL ECE** rule above is now the primary calibration metric for both `ZS_CONFIDENCE` and `FS_CONFIDENCE`. It measures calibration of confidence assigned to the predicted class against the event that the predicted class was correct. It is distinct from classwise or AI-probability ECE, which would bin `P(AI GENERATED)` against AI prevalence. `ZS_BINARY` and `FS_BINARY` remain outside ECE scope because they have no continuous confidence field. No bin count, boundary, closure, denominator, or invalid policy was selected by looking at outcomes.

## EXTENSION — few-shot status

Applying that rule to `FS_CONFIDENCE` is a **CANONICAL EXTENSION OF HISTORICAL ZS ECE DEFINITION**. The FS confidence prompt and parser have the same selected-label probability semantics. This decision makes the mathematical rule common while retaining FS's own frozen population. It does **not** claim that few-shot ECE or an advisor FS ECE value was historically frozen. No historical FS value is required for reconciliation; any old number discovered later needs provenance before it becomes a reconciliation target.

## PRIMARY — PROTOCOL_NATIVE populations and cells

For both conditions, the primary assigned observations are the corresponding frozen Step-2 `SEEN`, `CROSS`, and `LOGO` rows. ZS and FS retain their own protocol-native targets and allocations; the 35 few-shot demonstration targets excluded from scoring and the differing LOGO generated assignments are not silently harmonized. Validity is applied **after** assignment. Each later reported cell must retain `n_assigned`, `n_valid`, and `n_invalid`, and only valid confidence responses may enter ECE. Invalids are never imputed, replaced, repaired, or resampled.

The primitive cell key is `(condition, analysis_regime, language, cell_row_backend, cell_col_backend)`, with `cell_col_backend=judge_backend`. There are 80 Seen, 560 genuinely off-diagonal Cross, and 80 LOGO cells per condition in the frozen Step-2 geometry. Seen's row backend is the evaluated/generated backend, equal to the judge. ZS Cross row is evaluated/generated backend and column is judge. FS Cross row is the **demonstration-source generator**, which is also the generated-review backend for AI rows; column is judge. FS `source_backend` preserves that demonstration role. For LOGO, the frozen Step-2 `cell_row_backend` is **null**, the column is judge, and `target_backend` names the selected generator on AI rows. This is the exact Step-2 role convention; no display matrix is created here.

The ZS LOGO population remains the Step-1D post-inference, outcome-blind canonical analysis allocation. It is not represented as a historical advisor LOGO population. FS LOGO remains its frozen few-shot protocol-native assignment. The six terminal-invalid ZS confidence calls identified in E1 have no valid parsed confidence; six Cross analysis rows and one LOGO analysis row (reusing one of those calls) remain assigned. FS confidence has no terminal-invalid Step-2 rows. The complete source/validity accounting is in the E1 audit and frozen Step-2 validation.

## SECONDARY — MATCHED_SENSITIVITY

Direct ZS/FS sensitivity comparisons use only the existing Step-3B identities. Matched Seen uses `DETECTOR_ANCHORED_SEEN`; matched Cross uses `DETECTOR_ANCHORED_CROSS` with its frozen role mapping; matched LOGO uses `FS_ANCHORED_LOGO`. For that LOGO identity, the ZS HUMAN row comes from canonical ZS LOGO and the FS-assigned AI review comes from the existing ZS Cross call at the FS-selected generator. This leaves the canonical ZS LOGO allocation intact.

Step-3B matching is fixed on **assigned** observation identities before either condition's validity filter. Each matched identity remains assigned if one condition's output is invalid, with method-specific valid counts. There is no implicit complete-case intersection. Any paired/common-valid sensitivity would need a separate explicit contract. These matched selections never replace primary native populations.

## Possible later secondary metrics

| Statistic | Capability | E1B status |
|---|---|---|
| Brier score | SUPPORTED by binary truth and derived `P(AI)` | Possible secondary analysis; not selected or computed. |
| Binary negative log loss | SUPPORTED by the same fields; an exact endpoint error yields +infinity | Possible secondary analysis; endpoint reporting policy remains to be chosen. |
| AI-class calibration ECE | SUPPORTED in principle by `P(AI)` and AI truth | Possible secondary analysis; its binning and aggregation remain unfrozen. |

The primary top-label ECE never substitutes `P(AI)` for selected-label confidence.

## Reconciliation and provenance

Historical ZS ECE is `EXPECTED_TO_REPRODUCE` only for an exact historical population and definition. Historical advisor ZS LOGO ECE is `NOT_EXPECTED_TO_REPRODUCE` absent independently frozen historical population evidence. FS ECE has `NO HISTORICAL VALUE REQUIRED`. Methodology cannot be tuned to old numbers.

The machine-readable contract names the E1 contract, audit, and source inventory; the historical metric specification and implementation; frozen Step-2 schema and manifest; Step-3B policy and exact identity manifest; and the ZS LOGO allocation. The manifest binds their file hashes and the three E1B deliverables. No prior artifact was modified.
