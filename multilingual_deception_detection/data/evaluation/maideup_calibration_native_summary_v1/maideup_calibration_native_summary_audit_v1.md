# MAIDE-UP post-freeze native summary ECE v1

Status: **PASS**.

Source: `data/evaluation/maideup_calibration_step_e4_v1/maideup_calibration_step_e4_cell_metrics_v1.csv.gz`. The frozen E4 compressed ledger SHA-256 is `b8377bb7c3b2f658ca434079b181c8c484ff33594d7729c54916f0b0962aa63a`,
matching the final E8 freeze manifest before any ledger decompression or CSV reading.
The E8 manifest hash also matches its final checksums file.

Only PROTOCOL_NATIVE primitive metrics are averaged. No ECE was recomputed.
No prediction-level data or confidence bins were used. No matched population was used.
No historical reconciliation population was used. No display cells were averaged,
including CROSS_MATRIX rows or the Seen diagonal copied into E6 Cross displays.

Each condition contains 80 SEEN, 560 CROSS, and 80 LOGO primitive cells, totaling 720.
Validation checks both counts and the complete ten-language/eight-backend primitive grid,
cell IDs, duplicates, missing/non-finite values, and the ECE range [0,1].

Every primitive scientific cell receives equal weight. The overall mean is the arithmetic
mean of 720 frozen ECE values: math.fsum(values) / 720. Cross contributes 560/720,
Seen 80/720, and LOGO 80/720. No review-count, n_valid, language-size, judge-size,
or other additional weighting is applied. This is macro-average ECE, not pooled ECE.

The independent overall check uses (80 * Seen + 560 * Cross + 80 * LOGO) / 720,
with absolute tolerance 1e-15 and zero relative tolerance.

| Condition | Regime | Primitive cells | Full-precision mean | 3 decimals |
|---|---|---:|---:|---:|
| ZS_CONFIDENCE | SEEN | 80 | 0.4352520325813886 | 0.435 |
| ZS_CONFIDENCE | CROSS | 560 | 0.43057916129173596 | 0.431 |
| ZS_CONFIDENCE | LOGO | 80 | 0.43062993850183073 | 0.431 |
| ZS_CONFIDENCE | OVERALL | 720 | 0.4311040111250412 | 0.431 |
| FS_CONFIDENCE | SEEN | 80 | 0.36528106510751296 | 0.365 |
| FS_CONFIDENCE | CROSS | 560 | 0.3609760880521417 | 0.361 |
| FS_CONFIDENCE | LOGO | 80 | 0.362451388842043 | 0.362 |
| FS_CONFIDENCE | OVERALL | 720 | 0.36161834114606095 | 0.362 |

Independent check absolute differences:

- ZS_CONFIDENCE: 0.0
- FS_CONFIDENCE: 0.0

Reproduce: `python3 scripts/summarize_maideup_calibration_native_v1.py`.
Verify: `sha256sum -c data/evaluation/maideup_calibration_native_summary_v1/maideup_calibration_native_summary_checksums.sha256`
from the repository root. The checksum list covers the CSV, validation, audit,
manifest, and deterministic script; it excludes itself. PASS is returned only
after all saved output bytes, manifest hashes, and checksum entries are verified.
Existing v1 files must match exactly. No E1-E8 artifact is written.
No scientific interpretation is made.
