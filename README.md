# Behavioral Analysis of LLM Judges for Multilingual Review Deception Detection

## Overview

How reliably can LLM judges distinguish human-written hotel reviews from AI-generated ones across languages? We compare lightweight supervised detectors with zero-shot and few-shot LLM judges, then examine whether pairwise judgments remain consistent when the same reviews are presented in reverse order. We also analyze the linguistic cues that contribute to detector predictions.

**[Dataset](datasets/maideup-expanded/) · [Evaluation protocols](docs/scientific_protocols.md) · [Reproducibility](docs/reproducibility.md) · [Result traceability](docs/result_traceability.csv)**

### Key findings

- Logistic regression achieved the highest generated-class F1 across the ten languages in the Seen, Cross, and leave-one-generator-out (LOGO) evaluations.
- LLM judges more accurately classified human–human pairs than AI–AI pairs in the same-origin controls. Reversing mixed-origin pairs also often changed their judgments.
- Lightweight detectors used both recurring and language-specific cues. In English, downtoners were associated with AI-generated reviews and contributed to detector predictions.

## Dataset

The [expanded MAiDE-up corpus](datasets/maideup-expanded/) is stored in this branch. It contains **89,652 hotel reviews** across **10 languages** and **8 generators**.

| Population | Human-written | AI-generated | Total |
|---|---:|---:|---:|
| Full corpus | 9,985 | 79,667 | 89,652 |
| Matched detector and judge core | 9,599 | 76,792 | 86,391 |

The matched core applies the frozen eligibility filters. Its target split contains 7,679 training, 954 validation, and 966 test targets. Individual experiments use different subsets of this core.

**Generators:** Qwen3.5-9B, Gemma-3-12B, Llama-3.1-8B-Instruct, Ministral-8B, Aya-Expanse-8B, Command-R7B, Phi-4, and Pangea-7B. Exact model identities are recorded in the judge registries.

### Sample reviews

Each pair shows excerpts from a human-written review and its AI-generated counterpart for the same target. Personal names and exact dates are omitted where applicable.

<details>
<summary>Chinese</summary>

**Human-written:** 性价比超高的酒店，虽然价格比较贵，但是享受到的服务环境都还不错。

**AI-generated (Qwen3.5-9B):** 这家酒店的位置非常便利，前台的服务也特别热情，让我在安卡拉的停留感到十分舒适。

</details>

<details>
<summary>English</summary>

**Human-written:** Staff. [name omitted] was a great help during our stay.

**AI-generated (Qwen3.5-9B):** The room was spotless and the breakfast spread was amazing with fresh Turkish pastries.

</details>

<details>
<summary>French</summary>

**Human-written:** Pas besoin de tourner pendant un moment pour trouver une place de Parking, un membre de l’hôtel se charge de prendre votre voiture En soirée la rue n’est pas très familiale

**AI-generated (Qwen3.5-9B):** L'accueil chaleureux et la chambre spacieuse avec vue sur la ville ont rendu notre séjour très agréable. Le petit-déjeuner était un peu limité en termes de choix de fruits frais.

</details>

<details>
<summary>German</summary>

**Human-written:** hotel war sehr sauber und sehr zentral

**AI-generated (Qwen3.5-9B):** Die freundlichen Mitarbeiter und die zentrale Lage machten unseren Aufenthalt in Ankara unvergesslich.

</details>

<details>
<summary>Italian</summary>

**Human-written:** Staff molto gentile, veramente. Colazione tipica ricca. Camera pulita molto bene, spaziosa. Letti grandi e comodi. Bagno in ordine.

**AI-generated (Qwen3.5-9B):** L'hotel si trova in una zona centrale molto comoda per esplorare Ankara. La camera era moderna, pulita e disponeva di tutto ciò che serve per un soggiorno breve. Il personale è…

</details>

<details>
<summary>Korean</summary>

**Human-written:** 싸고 침대가 진짜 너무 좋아요 없어요

**AI-generated (Qwen3.5-9B):** 안قرة의 중심에 위치한 숙소로 깔끔한 인테리어와 조용한 객실이 인상적이었습니다. 아침에 서비스가 다소 느려서 조금 서둘러야 했습니다.

</details>

<details>
<summary>Romanian</summary>

**Human-written:** locație, personalul, curățenia , piscinele și mâncarea !

**AI-generated (Qwen3.5-9B):** Săptămâna mea la acest hotel a fost minunată; serviciile au fost impecabile și personalul foarte primitor.

</details>

<details>
<summary>Russian</summary>

**Human-written:** Отдыхали в этом отеле с [date omitted] по [date omitted]. Отель хороший, завтрак тоже хороший, даже традиционный суп Çorba подавали утром. Отзывчивый и дружелюбный персонал, гов…

**AI-generated (Qwen3.5-9B):** Мы приехали в Анкару и сразу почувствовали уют в этом отеле. Персонал был очень гостеприимным и помог со всеми вопросами на ресепшене. Номер чистый и светлый, с удобным постельн…

</details>

<details>
<summary>Spanish</summary>

**Human-written:** Buena ubicación. Bonitas instalaciones.

**AI-generated (Qwen3.5-9B):** La habitación estaba impecable y el personal fue extremadamente amable, haciendo que nuestra estancia en Ankara fuera muy agradable.

</details>

<details>
<summary>Turkish</summary>

**Human-written:** Personeli kaliteli ve güler yüzlü gerisi teferruat 🥰🥰🥰

**AI-generated (Qwen3.5-9B):** Huzurlu bir konum ve çok memnun kaldığım temiz odalar.

</details>

### Browse reviews by language

Each JSONL file contains one review per line. The generated column links to one generator partition per language. The language folders contain the other seven generator partitions.

| Language | Human-written reviews | AI-generated reviews |
|---|---|---|
| Chinese | [Human](datasets/maideup-expanded/human/Chinese/reviews.jsonl) | [Qwen3.5-9B](datasets/maideup-expanded/Chinese/qwen35_9b/reviews.jsonl) |
| English | [Human](datasets/maideup-expanded/human/English/reviews.jsonl) | [Qwen3.5-9B](datasets/maideup-expanded/English/qwen35_9b/reviews.jsonl) |
| French | [Human](datasets/maideup-expanded/human/French/reviews.jsonl) | [Qwen3.5-9B](datasets/maideup-expanded/French/qwen35_9b/reviews.jsonl) |
| German | [Human](datasets/maideup-expanded/human/German/reviews.jsonl) | [Qwen3.5-9B](datasets/maideup-expanded/German/qwen35_9b/reviews.jsonl) |
| Italian | [Human](datasets/maideup-expanded/human/Italian/reviews.jsonl) | [Qwen3.5-9B](datasets/maideup-expanded/Italian/qwen35_9b/reviews.jsonl) |
| Korean | [Human](datasets/maideup-expanded/human/Korean/reviews.jsonl) | [Qwen3.5-9B](datasets/maideup-expanded/Korean/qwen35_9b/reviews.jsonl) |
| Romanian | [Human](datasets/maideup-expanded/human/Romanian/reviews.jsonl) | [Qwen3.5-9B](datasets/maideup-expanded/Romanian/qwen35_9b/reviews.jsonl) |
| Russian | [Human](datasets/maideup-expanded/human/Russian/reviews.jsonl) | [Qwen3.5-9B](datasets/maideup-expanded/Russian/qwen35_9b/reviews.jsonl) |
| Spanish | [Human](datasets/maideup-expanded/human/Spanish/reviews.jsonl) | [Qwen3.5-9B](datasets/maideup-expanded/Spanish/qwen35_9b/reviews.jsonl) |
| Turkish | [Human](datasets/maideup-expanded/human/Turkish/reviews.jsonl) | [Qwen3.5-9B](datasets/maideup-expanded/Turkish/qwen35_9b/reviews.jsonl) |

See the [dataset schema](datasets/maideup-expanded/dataset_schema.json), [generation protocol](datasets/maideup-expanded/generation_protocol.json), and [human-review provenance](datasets/maideup-expanded/human_source_provenance.json). The [dataset card](datasets/maideup-expanded/README.md) documents attribution and redistribution status.

The corpus is available in this branch. Full historical replay also requires model snapshots, environment bindings, and protected artifacts such as the original attempt or prediction archives. See [Data access and restoration](docs/data_access.md).

## Experiment 1 — Traditional Detectors

The completed classifiers are Logistic Regression (primary; C=100) and LinearSVC (sensitivity; C=1). Both use train-fitted NFC-normalized character 3–5 gram TF–IDF, at most 200,000 features, lowercase=True, balanced class weights, and frozen random-seed/configuration contracts.

* **Seen:** train on a source generator and evaluate that generator's TEST human/generated pairs.
* **Cross:** reuse the source-fitted detector on a different generator's TEST pairs; 560 off-diagonal cells per classifier.
* **LOGO:** fit with the held-out generator excluded and evaluate that generator's TEST pairs.

Each classifier has 80 Seen, 560 Cross, and 80 LOGO point records. Training, splitting, selection, metrics, and SLURM implementations remain under `multilingual_deception_detection/`. The final primary heatmaps display Logistic Regression; LinearSVC results remain separately labeled.

## Experiment 2 — Single-Judge Evaluations

Zero-shot binary, zero-shot confidence, few-shot binary, and few-shot confidence conditions are completed. Every condition has Seen, Cross, and LOGO analysis outputs, with method-specific generator roles.

* **Zero-shot Seen/Cross:** the generated-review generator equals/differs from the judge. Each judge independently scores one HUMAN and eight generated realizations per target. Generator-paired views reuse HUMAN predictions. LOGO is a frozen outcome-blind nonself allocation made after inference, not a recovered production allocation.
* **Few-shot Seen/Cross:** the demonstration-source generator equals/differs from the judge; generated targets match the demonstration source. Six demonstrations contain three per class. LOGO_NONSELF uses fourteen examples, seven per class, excluding the judge's generator from generated demonstrations and targets.

The populations are different: zero-shot uses 9,599 targets with unique-call HUMAN:AI composition 1:8; few-shot uses 9,564 targets and balanced relationship-specific populations after 35 core demonstration-target exclusions. Original handpicked selections, order, and 1,646 request-local repairs are preserved through identities and hashes; example text requires authorized private restoration. Native, matched-sensitivity, and pair-valid ZS–FS comparisons are separately labeled.

Confidence conditions have canonical top-label ECE with ten fixed bins over [0.50,1.00]. Binary conditions do not have ECE. The [scientific protocols](docs/scientific_protocols.md) explain exact populations, invalid denominators, calibration, and matching rules.

## Experiment 3 — Pairwise Evaluations

Only MAIDEUP_PAIRWISE_PRIMARY_V1 is included. Each of 9,599 fixed pairs contains one HUMAN and one AI review and is judged by eight models.

| Condition | Verified definition | Completed calls | Strict valid | Strict invalid |
| --- | --- | ---: | ---: | ---: |
| O1R1 | O1 initial ordering; seed_R1 | 76,792 | 47,085 | 29,707 |
| O2R1 | O2 exact A/B swap; same seed_R1 | 76,792 | 47,061 | 29,731 |
| O1R2 | O1 initial ordering; seed_R2 | 76,792 | 47,032 | 29,760 |
| O1R3 | O1 initial ordering; seed_R3 | 76,792 | 47,251 | 29,541 |

O1 is the frozen balanced initial A/B assignment. O2 swaps the same reviews. R1/R2/R3 identify frozen pair-specific decoding seeds; O1R1 and O2R1 share R1. **Ties are not permitted.** Valid responses assign exactly one HUMAN and one AI GENERATED label. Invalid responses receive no prediction and are excluded only from the relevant evaluable denominator; they remain in coverage and end-to-end sensitivities.

The recorded outcomes are primary O1R1 F1/accuracy, swap consistency, position preference P_A and D, swap-robust accuracy, repeat agreement, invalid rate, and separately named end-to-end sensitivities. The later relaxed-parser analysis of these same passes is secondary. All four passes and the strict analysis are complete; some judge metrics remain undefined because their strict outputs are all invalid. See [pairwise protocol and denominator definitions](docs/scientific_protocols.md#latest-pairwise-protocol).

## Results

The [complete condition inventory](docs/experiment_status.csv) identifies implementations, configurations, results, figures, and evidence. Paths below are relative to `multilingual_deception_detection/`:

| Output | Frozen location |
| --- | --- |
| LR and LinearSVC point results | `data/evaluation/maideup_multigen_v2/detector_production_metrics_v1/` |
| Full-precision LR summary CSVs | `reports/maideup_multigen_v2/advisor_reporting/` |
| Native F1 ledgers for LR and four judge conditions | `data/evaluation/maideup_heatmap_step3c_v1/` |
| Secondary matched F1 ledgers | `data/evaluation/maideup_heatmap_step3d_v1/` |
| Calibration bin primitives and display ledgers | `data/evaluation/maideup_calibration_step_e4_v1/`, `data/evaluation/maideup_calibration_step_e6_v1/` |
| Primary F1 figures (60 PNGs) | `data/evaluation/maideup_heatmap_step4_v1/figures/` |
| Primary ECE figures (24 PNGs) | `data/evaluation/maideup_calibration_step_e7_v1/figures/` |
| Pairwise strict results and intervals | `results/maideup_pairwise_primary_v1/analysis_v1/` |
| Same-experiment parser sensitivity | `results/maideup_pairwise_primary_v1/relaxed_sensitivity_analysis_v1/` |

No certified final pairwise PNG was identified. Frozen CSV/JSON outputs are provided without new figures or reconstructed results. Cross figure diagonals display Seen values; only off-diagonal cells constitute Cross results.

## Reproducibility

Verify the staged release from its root:

```sh
sha256sum -c SHA256SUMS
cd multilingual_deception_detection
python3 -B -m unittest discover -s tests -p 'test_maideup_pairwise_primary_v1_protocol.py'
python3 -B -m unittest discover -s tests -p 'test_maideup_calibration_metrics_v1.py'
```

[Reproduction instructions](docs/reproducibility.md) give original entry points, production phase order, data requirements, and remaining portability constraints. [Recorded environments](environments/README.md) distinguish detector, judge, statistics, and plotting profiles. The release supports inspection of frozen results and bounded tests. Full historical replay additionally needs authorized inputs, original environment bindings, and fixed output namespaces. No model inference is required to inspect the published results.

## Attribution and Limitations

This release preserves the research artifacts and upstream MAiDE-up data provenance. No new dataset license is assigned. Redistribution remains subject to the permissions of the respective data and model owners.

Native zero-shot and few-shot outcomes are not a prompt-only controlled comparison. Detector TEST populations differ from all-split judge populations. Zero-shot LOGO is a post-inference analysis allocation. Few-shot relationship units reuse observations. Matched-comparison target-cluster intervals were deferred. Pairwise strict validity varies substantially across judges; undefined values are retained. Human pairwise annotation completion is not established. Exact data restoration and a portable Gemma runtime patch remain unvalidated; these limits prevent an unconditional end-to-end reproduction claim.
