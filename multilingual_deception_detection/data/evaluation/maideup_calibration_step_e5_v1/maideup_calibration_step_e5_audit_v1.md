# MAIDE-UP calibration Step E5 audit

Status: **PASS**. This stage reads the E4 historical cell ledger and historical machine-readable reports; it computes no new ECE. All E4 and historical package checksums passed before comparison.

## Historical sources and semantics

The source inventory covers 34 machine-readable artifacts in the frozen advisor, canonical audit, and analysis extract packages, plus rendered advisor prose mirrors. Full-precision CSV ECE values are unscaled fractions, not percentages. The advisor's pooled unique-call rows map to E4 `OVERALL_UNIQUE` and `LANGUAGE_UNIQUE`; its pooled HUMAN-generator pairs map to `GENERATOR_PAIR` and `LANGUAGE_GENERATOR_PAIR`. Mapping uses condition, aggregation method, language, judge, and generator identifiers. Source mirrors and figure tables repeat historical values deliberately; they are retained as separate records with stable source row IDs.

Historical `unweighted_language_macro` and `derived_unweighted_generator_macro_of_pooled_human_generator_pairs` rows are arithmetic means of subgroup ECE values, not ECE of a pooled observation set. E4 did not materialize those macro groups, so they are marked `HISTORICAL_AGGREGATION_NOT_MATERIALIZED` without approximation. Cross-judge descriptive summaries, replication subsets, and exploratory contrasts are marked `NOT_COMPARABLE` for their different populations or aggregation. These statuses are not numeric failures. No FS or historical LOGO comparator is asserted; in particular, the 80 canonical native ZS LOGO cells have no historical advisor LOGO value. Among current native/matched E4 cells, 640 native ZS Seen/Cross cells share an exact assigned-population, valid-population, and bin-membership hash with a historical group; 2240 cells lack such a direct counterpart. E5 uses only historical-namespace ECE values for numeric reconciliation. Counts by condition and regime are in validation.

## Precision and results

Historical pooled ECEs were saved as full-precision binary64 decimal strings. The old implementation sequentially accumulated bin confidence across as many as 86,391 predictions; E4 accumulated exact decimal strings and used compensated final summation. The comparison freezes absolute tolerance `1e-11` with zero relative tolerance to allow binary64 accumulation drift; values are never rounded to make them match. Two advisor tables retain only three-decimal ECE. Their 16 values are classified as rounded-value reconciliation and compared by formatting E4 to exactly three decimals; they are not counted as full-precision agreements.

8,826 full-precision comparable source records map to all 792 E4 historical groups. 8,826 match and 0 mismatch. All 16 rounded display values match at their stored precision. Maximum absolute difference: `1.5432100042289676e-12`; mean absolute difference: `4.066340888904703e-14`. 1,182 reported ECE-related records are explicitly not comparable. The reconciliation ledger gives every numeric source value, identity mapping, E3 population/bin hash via E4, E4 metric, difference, and classification. The trace JSON covers overall, judge, language, generator, language-generator, and one documented unmaterialized macro.

This is historical reconciliation only; it makes no comparative scientific claim and creates no figures.
