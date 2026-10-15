# MAIDE-UP calibration Step E4 audit

Status: **PASS**. E4 constructs metrics only. It makes no calibration comparison or interpretation.

## Metric and inputs

The E1B contract defines top-label ECE: the confidence is the returned probability assigned to the selected label, and correctness indicates whether that label matches the frozen truth. Its ten fixed bins, including 0.50 and 1.00 endpoint rules, were frozen before E4. E4 reads E3's cell assignments and bin IDs; it does not choose populations or bins. All E1B, E2, and E3 governing hashes passed before computation. No old advisor ECE value was read.

## Calculation

For each frozen cell and each bin, E4 sums the unchanged persisted decimal confidence strings, counts valid memberships, and counts correct valid memberships. It divides bin counts by that cell's **condition-specific valid** denominator. Empty bins have zero counts and contribution, with blank mean, accuracy, and gap. The cell metric is the sum of ten ordered weighted gaps. Native (1,440 cells) is the primary namespace; matched sensitivity (1,440) uses E3's assigned matches with separate ZS/FS validity; historical ZS advisor reconciliation (792) is labeled separately and is not the current primary analysis.

Confidence accumulation uses exact base-10 `Decimal` addition of persisted strings. Ratios and weighted gaps use Python binary64; `math.fsum` sums the ten bin contributions in bin order. ECE is stored with Python's full round-trip float representation, without presentation rounding. The frozen independent comparison tolerance is absolute 1e-12, with zero relative tolerance.

E3's six terminal-invalid calls create seven native analysis memberships (six Cross and one LOGO); matched and historical group memberships reuse those frozen invalid rows as applicable. E4 checks that every invalid membership has no confidence, correctness, or bin and excludes it from all primitives. Counts retain invalid memberships in `n_assigned` and `n_invalid`.

## Verification

36,720 saved bin rows and 3,672 saved cell metrics passed decomposition, count, weight, range, and readback checks. An independent routine reopened the saved bin ledger and reconstructed every ECE using only count, confidence sum, correct count, and valid denominator. Its maximum absolute difference is 0.0. Ten isolated toy tests passed. The traceback JSON gives E3 row identifiers and frozen bins, primitive arrays, and ECE for ten category cases plus an invalid-cell case.

Historical advisor ECE values have **not** been reconciled; that comparison belongs to E5. No figures or ranking tables were created.
