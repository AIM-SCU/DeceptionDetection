# Interim Pilot V1 Closeout

## 1. Pilot Purpose

The interim pilot was a mixed-domain feasibility and diagnostic study—English hotel reviews and Nepali movie reviews—not a controlled cross-language domain comparison. It validated the end-to-end workflow before construction of a cleaner ten-language, multi-generator hotel-review benchmark. It tested whether frozen human-review splits, generated reviews, integrity controls, detector evaluation, and judge evaluation could be carried through to qualified comparisons while preserving known failures and provenance.

## 2. Frozen Git State

- Repository: `/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection`
- Worktree: `/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1`
- Branch: `interim-f1-matched-eval`
- Commit at document creation: `1853f4c5f6d2419140a14b82694ebe75d7bc5341`
- Intended future tag: `interim-pilot-v1-final` (not yet created)
- Document creation date: 2026-07-21
- Worktree clean before document creation: yes

## 3. Pilot Scope

The accepted matrix covers English hotel reviews and Nepali movie reviews. English uses the English prompting condition; Nepali uses zero-shot (ZS) and few-shot-two (FS2) conditions. Review generators are Llama 3.1, Qwen 3, and Qwen 3.5. The certified detector is word TF-IDF with logistic regression. The certified judge comparison uses the Qwen 3.5 single-judge backend; Qwen 3.5 review generation and Qwen 3.5 judging are separate roles.

The pilot also exercised split, duplication, leakage, language, wrapper, distribution-sanity, and detector-integrity checks. Pairwise infrastructure and earlier reliability investigations are retained as exploratory work, but final pairwise results are not part of the certified comparison. Supplementary TF-IDF controls test random predictions, shuffled labels, balanced small20 training, and full training on three separately frozen populations.

Primary evidence: `unified_pipeline/runs/interim_f1_final_matrix_v1`, `unified_pipeline/runs/interim_f1_final_single_judge_full_v2`, and `unified_pipeline/runs/interim_f1_final_matrix_v1/reports/certified_f1_comparison_v1`.

## 4. End-to-End Pipeline

The final detector packages record `load_and_split`, `generate`, `integrity`, `sanity`, `build_eval_inputs`, `detector`, and `aggregate` as complete for all nine cells. `single_judge` and `pairwise` are recorded as skipped in those packages. The complete single-judge work was handled separately under `unified_pipeline/runs/interim_f1_final_single_judge_full_v2`; its 27 metric files cover three judge backends across the nine generated populations. Pairwise input construction was verified, but final pairwise inference was intentionally excluded. The final package therefore reflects the repository stage sequence while keeping detector, single-judge, and exploratory pairwise evidence in their actual run packages.

## 5. Certified Population Matrix

All detector-integrity gates are valid. Qwen 3.5 single-judge metrics have complete parse coverage (parse rate 1.0, zero dropped parse failures) for these rows.

| Population | Domain | Condition | Generator | Human | Generated | Word TF-IDF F1 | Qwen3.5 judge F1 | Detector integrity | Judge coverage | Qualification |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| English / Llama 3.1 | Hotel reviews | English | Llama 3.1 | 160 | 160 | 0.93670886075949367 | 0.493723849372385 | valid | 320/320 parsed | certified |
| English / Qwen 3 | Hotel reviews | English | Qwen 3 | 160 | 160 | 0.99065420560747663 | 0.51851851851851849 | valid | 320/320 parsed | certified |
| English / Qwen 3.5 | Hotel reviews | English | Qwen 3.5 | 160 | 160 | 0.94936708860759489 | 0.54838709677419351 | valid | 320/320 parsed | certified; self-judge |
| Nepali FS2 / Llama 3.1 | Movie reviews | FS2 | Llama 3.1 | 111 | 111 | 0.81132075471698106 | 0.624505928853755 | valid | 222/222 parsed | certified |
| Nepali FS2 / Qwen 3 | Movie reviews | FS2 | Qwen 3 | 111 | 111 | 0.97737556561085981 | 0.69172932330827064 | valid | 222/222 parsed | certified |
| Nepali FS2 / Qwen 3.5 | Movie reviews | FS2 | Qwen 3.5 | 111 | 111 | 0.97716894977168944 | 0.56198347107438018 | valid | 222/222 parsed | certified; self-judge |
| Nepali ZS / Llama 3.1 | Movie reviews | ZS | Llama 3.1 | 111 | 111 | 0.95495495495495497 | 0.65637065637065639 | valid | 222/222 parsed | certified |
| Nepali ZS / Qwen 3 | Movie reviews | ZS | Qwen 3 | 111 | 111 | 0.98630136986301375 | 0.67680608365019013 | valid | 222/222 parsed | certified |
| Nepali ZS / Qwen 3.5 | Movie reviews | ZS | Qwen 3.5 | 111 | 111 | 1 | 0.50643776824034337 | valid | 222/222 parsed | certified; self-judge |

Exact values come from `unified_pipeline/runs/interim_f1_final_matrix_v1/reports/certified_f1_comparison_v1/matched_primary_comparison_v1.csv`.

## 6. Certified Findings

Word TF-IDF F1 exceeds Qwen 3.5 single-judge F1 in every certified population; the exact gaps range from -0.18681482586322606 to -0.49356223175965663 when calculated as judge minus TF-IDF. Performance varies by language/condition and generator, but this pilot does not establish causes for that variation. Qwen 3.5 judge parse coverage was complete with zero retries in the certified comparison.

The sensitivity artifact records six degenerate-probability method rows for Qwen 3, especially in Nepali cells; these rows can yield generated-class F1 near 0.67 from near-boundary, near-always-generated decisions and must be interpreted with AUROC. The primary Qwen 3.5 rows in the certified table are not flagged as degenerate. Pairwise results are excluded from certified F1 aggregation.

## 7. Supplementary TF-IDF Sanity Validation

| Population | Test H/G | Random BA/AUROC | Shuffled BA/AUROC | Small20 F1/AUROC | Full F1/AUROC | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| English Qwen3.5 distmatched 512-token split2 source | 160/160 | 0.50125 / 0.5064765625 | 0.5075000000000001 / 0.4996796875 | 0.7937317236694457 / 0.8812265625 | 0.9685534591194969 / 0.99578125 | behavior validated on supplementary population; not certified population |
| Pre-final Nepali ZS Qwen3 lenmatched source | 111/111 | 0.48288288288288295 / 0.48272055839623407 | 0.5153153153153152 / 0.517409301193085 | 0.9293311532379045 / 0.9935232529827125 | 0.9954751131221717 / 0.9999188377566754 | behavior validated on supplementary population; not certified population |
| Pre-final unbalanced Nepali FS2 Qwen3.5 source | 111/109 | 0.4846102983717662 / 0.4839077609719811 | 0.484147450202496 / 0.4828498222993636 | 0.8799390664651957 / 0.9614926853458965 | 0.9767441860465116 / 0.9976031076948508 | qualified post-integrity-filtered unbalanced population; not certified population |

Random and shuffled controls remained near chance on average. Small real training sets learned meaningful but variable signal, and full training reproduced the saved detector result. These are supplementary detector sanity results on the specific frozen sources. None is the same frozen population as its certified matrix counterpart, and none may replace a certified value.

The English output predates the final harness revision: its historical schema omits later test-balance fields, metadata retains schema label `tfidf_detector_sanity_v1`, and it must not be claimed as generated by the exact transferred harness hash. Its original bytes are preserved for provenance. Source: `unified_pipeline/reports/tfidf_sanity/supplementary/README.md` and the three committed summary files.

## 8. Integrity and Leakage Findings

The nine certified cells record zero train/test/exemplar split overlaps; unique split IDs; zero exact generated duplicates within or across splits; zero generated matches to exemplars or human train/test text; complete required fields; language checks passing; and valid detector gates with zero train/test exclusions. Generated-text wrapper checks pass. Authorized closest-valid length rows are retained as nonblocking qualifications in cell verification artifacts rather than silently removed.

Integrity-failed or catastrophic-duplication populations are not accepted into the certified matrix. Duplicate and repair handling remains visible in precursor manifests and final-selection provenance. The supplementary Nepali FS2 source is specifically post-integrity-filtered and unbalanced (111 human, 109 generated), so it is qualified and cannot be substituted for the balanced certified FS2 population.

## 9. Judge Reliability Findings

The retained complete single-judge matrix supports backend variation: Qwen 3.5 is the certified primary judge, while Qwen 3 and Llama 3.1 rows are sensitivity evidence. Qwen 3 has six documented degenerate-probability rows; discrimination metrics must accompany F1. Across all 27 final single-judge metric files, parse coverage is 100% and dropped parse failures total zero. The certified Qwen 3.5 rows also record zero retries.

Swap consistency, position bias, and test-retest reliability belong to the exploratory pairwise framework. The final detector packages mark pairwise execution skipped, and the certified comparison explicitly excludes pairwise from F1 aggregation. No final pairwise numerical claim is promoted here because the accepted final roots do not contain a certified pairwise results package.

## 10. Accepted, Qualified, and Excluded Artifacts

| Artifact or run family | Classification | Reason | Preservation method |
| --- | --- | --- | --- |
| `interim_f1_final_matrix_v1` | Accepted final pilot evidence | Certified nine-population detector matrix and integrity records | External manifest plus deterministic bundle hash |
| `interim_f1_final_single_judge_full_v2` | Accepted final pilot evidence | Complete 27-cell single-judge package; Qwen3.5 rows feed primary comparison | External manifest plus deterministic bundle hash |
| Nested `certified_f1_comparison_v1` | Accepted final pilot evidence | Exact certified primary and sensitivity tables | Included within final-matrix external bundle |
| Supplementary TF-IDF sanity package | Accepted final pilot evidence | Random, shuffled, small20, and full detector validation | Compact files committed; 75 external files covered by committed manifest |
| Authorized closest-valid generation rows | Qualified evidence | Nonblocking length qualifications retained in cell verification | Retained inside final matrix root |
| Pre-final unbalanced Nepali FS2 sanity source | Qualified evidence | Post-integrity-filtered 111/109 population | Committed compact summaries and external hashes |
| Qwen3 degenerate-probability sensitivity rows | Qualified evidence | Boundary probabilities weaken discrimination interpretation | Retained in certified sensitivity artifacts |
| Precursor, repair, and earlier pairwise investigations | Qualified provenance | Useful development/reliability history but not certified comparison | Existing configs/reports; excluded from closeout checksum roots |
| Final pairwise evaluation | Excluded | Pairwise stages skipped; excluded from F1 aggregation | No certified pairwise package claimed |
| Integrity-failed, catastrophic-duplication, failed/canceled, smoke, and superseded runs | Excluded | Did not satisfy accepted final selection | Not included in closeout checksum roots |
| Llama 3.1 single-judge sensitivity rows | Qualified evidence; excluded from the certified primary comparison | Generally weaker and poorly calibrated in the retained sensitivity analysis; not the certified primary judge | Retained in the accepted single-judge bundle without promotion to primary results |

## 11. Reproducibility

Source, configs, tests, the closeout package, and compact supplementary summaries are committed or prepared for review. The ignored final run roots are covered by `docs/interim_pilot_v1_external_artifacts.sha256`; the 75 supplementary prediction/selection artifacts remain separately covered by `unified_pipeline/reports/tfidf_sanity/supplementary/external_artifacts.sha256` and are intentionally not duplicated.

`unified_pipeline/reports/interim_f1_environment_snapshot.txt` records Python 3.10.19 and relevant package versions, but it is a machine snapshot rather than a lockfile. Resolved configs and supplementary metadata contain historical absolute WAVE paths. Exact model checkpoint revisions, quantization state, and checkpoint checksums are not documented sufficiently and model checkpoint contents were not hashed. Dataset source paths and split manifests are recorded, but retained evidence does not fully establish upstream versions or licenses. Supplementary metadata truthfully retains the historical dirty-worktree branch/commit. Six historical supplementary CSVs retain CRLF bytes; normalization would break audited hashes.

Backup status is unresolved: neither external final root is marked backed up. Bundle fingerprints must be verified after copying to protected storage.

## 12. Lessons Transferred to the Main Benchmark

- Use one review domain across all languages.
- Freeze splits before generation.
- Separate generator and judge roles explicitly.
- Test multiple generator and judge families.
- Use integrity gates before evaluation.
- Keep random and shuffled detector controls.
- Require reliability gates for pairwise judges.
- Avoid mixing ZS and FS2 unless prompting strategy is a formal factor.
- Pilot at small scale before full generation.
- Preserve source-review grouping to prevent leakage.

## 13. Pilot Closure Decision

The interim work is closed as a successful, qualified pilot. No additional scientific runs should be added to this pilot; future scientific work belongs on the new multilingual benchmark branch. The pilot should be tagged only after these closeout files are reviewed and committed, external checksums and backups are verified, and the branch is pushed remotely.

## 14. Remaining Freeze Actions

- Review and commit closeout documents.
- Back up external artifacts and verify bundle fingerprints.
- Configure and push the branch upstream.
- Create and push the annotated `interim-pilot-v1-final` tag.
- Create the new experiment branch.
- Archive old work on the new branch.
