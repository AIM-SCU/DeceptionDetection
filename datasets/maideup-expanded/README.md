---
pretty_name: Multilingual Deception Detection — Human and Generated Hotel Reviews
language:
- en
- zh
- fr
- de
- it
- ko
- ru
- es
- tr
- ro
task_categories:
- text-classification
tags:
- multilingual
- synthetic
- hotel-reviews
- deception-detection
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: corpus
    path: '*/*/reviews.jsonl'
  features: &id001
  - name: schema_version
    dtype: string
  - name: record_id
    dtype: string
  - name: target_id
    dtype: string
  - name: detector_label
    dtype: string
  - name: backend
    dtype: string
  - name: language
    dtype: string
  - name: sentiment
    dtype: string
  - name: original_split
    dtype: string
  - name: source_file
    dtype: string
  - name: source_data_row_index
    dtype: int64
  - name: hotel_name
    dtype: string
  - name: city_name
    dtype: string
  - name: review_score
    dtype: int64
  - name: score_derived_sentiment
    dtype: string
  - name: sentiment_disagreement
    dtype: bool
  - name: Upside_Review
    dtype: string
  - name: Downside_Review
    dtype: string
  - name: rendered_review_text
    dtype: string
  - name: rendered_review_sha256
    dtype: string
  - name: terminal_generation_status
    dtype: string
  - name: selected_attempt_number
    dtype: int64
  - name: selected_request_id
    dtype: string
  - name: selected_seed
    dtype: int64
  - name: raw_sha256
    dtype: string
  - name: candidate_sha256
    dtype: string
  - name: normalization_applied
    dtype: bool
  - name: generation_provenance_family
    dtype: string
  - name: exact_duplicate_group_id
    dtype: string
  - name: normalized_duplicate_group_id
    dtype: string
  - name: benchmark_global_contamination_flag
    dtype: bool
  - name: contamination_reasons
    list: string
  - name: benchmark_eligible
    dtype: bool
  - name: backend_benchmark_eligible
    dtype: bool
  - name: per_backend_eligibility
    struct:
    - name: qwen35_9b
      dtype: bool
    - name: gemma3_12b
      dtype: bool
    - name: llama31_8b_instruct
      dtype: bool
    - name: ministral_8b
      dtype: bool
    - name: aya_expanse_8b
      dtype: bool
    - name: command_r7b
      dtype: bool
    - name: phi_4
      dtype: bool
    - name: pangea_7b
      dtype: bool
  - name: matched_core_eligibility
    dtype: bool
  - name: source_manifest_identity
    dtype: string
  - name: prompt_version
    dtype: string
  - name: decoding_config_id
    dtype: string
  - name: runtime_config_id
    dtype: string
  - name: model_fingerprint
    dtype: string
  - name: message_bundle_sha256
    dtype: string
  - name: section_pattern
    dtype: string
  - name: length_mode
    dtype: string
  - name: input_token_count
    dtype: int64
  - name: generated_token_count
    dtype: int64
  - name: max_new_tokens
    dtype: int64
  - name: max_new_tokens_reached
    dtype: bool
  - name: finish_reason
    dtype: string
  - name: backend_native_chat_config_id
    dtype: string
  - name: seed_control_mode
    dtype: string
  - name: torch_version
    dtype: string
  - name: transformers_version
    dtype: string
  - name: model_id
    dtype: string
- config_name: Chinese
  data_files:
  - split: corpus
    path: Chinese/*/reviews.jsonl
  - split: corpus
    path: human/Chinese/reviews.jsonl
  features: *id001
- config_name: English
  data_files:
  - split: corpus
    path: English/*/reviews.jsonl
  - split: corpus
    path: human/English/reviews.jsonl
  features: *id001
- config_name: French
  data_files:
  - split: corpus
    path: French/*/reviews.jsonl
  - split: corpus
    path: human/French/reviews.jsonl
  features: *id001
- config_name: German
  data_files:
  - split: corpus
    path: German/*/reviews.jsonl
  - split: corpus
    path: human/German/reviews.jsonl
  features: *id001
- config_name: Italian
  data_files:
  - split: corpus
    path: Italian/*/reviews.jsonl
  - split: corpus
    path: human/Italian/reviews.jsonl
  features: *id001
- config_name: Korean
  data_files:
  - split: corpus
    path: Korean/*/reviews.jsonl
  - split: corpus
    path: human/Korean/reviews.jsonl
  features: *id001
- config_name: Romanian
  data_files:
  - split: corpus
    path: Romanian/*/reviews.jsonl
  - split: corpus
    path: human/Romanian/reviews.jsonl
  features: *id001
- config_name: Russian
  data_files:
  - split: corpus
    path: Russian/*/reviews.jsonl
  - split: corpus
    path: human/Russian/reviews.jsonl
  features: *id001
- config_name: Spanish
  data_files:
  - split: corpus
    path: Spanish/*/reviews.jsonl
  - split: corpus
    path: human/Spanish/reviews.jsonl
  features: *id001
- config_name: Turkish
  data_files:
  - split: corpus
    path: Turkish/*/reviews.jsonl
  - split: corpus
    path: human/Turkish/reviews.jsonl
  features: *id001
- config_name: human
  data_files:
  - split: corpus
    path: human/*/reviews.jsonl
  features: *id001
- config_name: generated
  data_files:
  - split: corpus
    path:
    - Chinese/*/reviews.jsonl
    - English/*/reviews.jsonl
    - French/*/reviews.jsonl
    - German/*/reviews.jsonl
    - Italian/*/reviews.jsonl
    - Korean/*/reviews.jsonl
    - Romanian/*/reviews.jsonl
    - Russian/*/reviews.jsonl
    - Spanish/*/reviews.jsonl
    - Turkish/*/reviews.jsonl
  features: *id001
---

# Multilingual Deception Detection: Human and Generated Hotel Reviews

## Overview

This **PRIVATE**, AIM-SCU-owned research corpus contains **79,667 AI-generated reviews** and **9,985 original MAiDE-up human-written reviews**, for **89,652 total reviews** across ten languages and eight generator models. The human reviews were previously collected for MAiDE-up; they were not newly collected for this extension. There are **80 generated-review partitions** and **10 human-review partitions**, for **90 review partitions**. The existing generated data and paths are preserved byte for byte.

## Relationship to MAiDE-up

The project extends [MAiDE-up](https://huggingface.co/datasets/MichiganNLP/MAiDE-up) with eight additional generators. Original human reviews supply target hotel/city metadata, sentiment, section structure, length guidance, exemplar assignments, and the inherited split mapping. The original MAiDE-up human records used in our frozen research population are included under `human/<Language>/reviews.jsonl`. Original MAiDE-up GPT-4 records are excluded. `detector_label` distinguishes `HUMAN` source records from `GENERATED` model outputs; some independently recorded model outputs reproduce source text, as disclosed below.

## Languages

Chinese, English, French, German, Italian, Korean, Romanian, Russian, Spanish, Turkish.

Language strings and directory names preserve the authoritative research identifiers. `language` records the source language for HUMAN and target language for GENERATED; this publication audit did not run language-identification inference or semantic human evaluation.


## Original human review population

The exact frozen research population is retained, including duplicates, five source/score sentiment disagreements, Unicode, whitespace, and source row order. The 15 unavailable Chinese rows are not substituted. Existing splits remain 7,989 train, 998 validation, and 998 test records. `original_split` is the research split, while the Hub loading split remains `corpus`. No human reviews were reconstructed from generation prompts.

| Language | Human reviews | Partition |
| --- | ---: | --- |
| Chinese | 985 | `human/Chinese/reviews.jsonl` |
| English | 1,000 | `human/English/reviews.jsonl` |
| French | 1,000 | `human/French/reviews.jsonl` |
| German | 1,000 | `human/German/reviews.jsonl` |
| Italian | 1,000 | `human/Italian/reviews.jsonl` |
| Korean | 1,000 | `human/Korean/reviews.jsonl` |
| Romanian | 1,000 | `human/Romanian/reviews.jsonl` |
| Russian | 1,000 | `human/Russian/reviews.jsonl` |
| Spanish | 1,000 | `human/Spanish/reviews.jsonl` |
| Turkish | 1,000 | `human/Turkish/reviews.jsonl` |
| **Total** | **9,985** | **10 partitions** |

Human `target_id` preserves the existing `human_review_id`; `record_id` preserves the frozen `human::<human_review_id>` identity. Source CSVs did not contain a separate native review-ID column; existing research identifiers are retained without reassignment. `Upside_Review` and `Downside_Review` preserve the source sections, with an exactly empty CSV cell reversibly represented as null. `review_score` is the original human rating. Generation-only metadata is null for HUMAN records. `section_pattern` comes from the frozen split mapping. Language codes and complete source-field mapping are documented in `human_source_provenance.json`. Frozen duplicate, contamination, and benchmark eligibility fields remain unchanged for both classes.

## Generator models

| Research backend | Model identity | Reviews |
| --- | --- | ---: |
| `aya_expanse_8b` | [CohereLabs/aya-expanse-8B](https://huggingface.co/CohereLabs/aya-expanse-8B) | 9,843 |
| `command_r7b` | [CohereLabs/c4ai-command-r7b-12-2024](https://huggingface.co/CohereLabs/c4ai-command-r7b-12-2024) | 9,962 |
| `gemma3_12b` | [google/gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it) | 9,980 |
| `llama31_8b_instruct` | [meta-llama/Meta-Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct) | 9,985 |
| `ministral_8b` | [mistralai/Ministral-8B-Instruct-2410](https://huggingface.co/mistralai/Ministral-8B-Instruct-2410) | 9,978 |
| `pangea_7b` | [neulab/Pangea-7B-hf](https://huggingface.co/neulab/Pangea-7B-hf) | 9,953 |
| `phi_4` | [microsoft/phi-4](https://huggingface.co/microsoft/phi-4) | 9,984 |
| `qwen35_9b` | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 9,982 |

Identifiers come from frozen completion manifests and checkpoint records. `generation_protocol.json` preserves verified checkpoint fingerprints and available revisions. The six historical checkpoints are identified by their recorded metadata fingerprints; remote model revisions are not invented.

## Generation methodology

The common prompt protocol is `maideup_multigen_english_fewshot_v1`. English system/user instructions request one plausible first-person hotel stay in the target language, using hotel name, city, requested sentiment (POS/NEG), required section structure, and target length guidance. Two frozen human exemplars provide task and format context. The original human population containing these exemplars is now distributed in the human partitions; full generation prompts remain documented without embedded exemplar text. Instructions discourage copying and unsupported property-specific claims.

The output is one JSON object containing exactly `Upside_Review` and `Downside_Review`. Required sections must contain non-empty strings; absent sections must be null. Single-section field names are containers and do not override the requested overall sentiment. The target’s review score, source identifier, and split label are not generated review ratings or output labels supplied as review content.

The selected production length policy is `narrow_symmetric`: for a source count n, request between max(1, n−1) and n+1 sentences or sentence-like fragments across non-null sections. This policy was investigator-selected after pilot comparison; it was not a statistically unique winner. This export contains final selected production outputs, excluding pilot/smoke trials and superseded attempts.

Shared sampling uses `maideup_multigen_shared_sampling_v1`: temperature 0.9, top-p 0.95, top-k 0, sampling enabled, one beam, repetition penalty 1.0, min_new_tokens 0, max_new_tokens 1024, and cache enabled. Model-native tokenizers/chat formatting and stopping tokens differ. All models are executed on text; multimodal checkpoint identities do not imply image-conditioned reviews.

There are 59,257 selected records from runtime v3/native-chat v1 and 20,410 from runtime v5/native-chat v2. Terminal records preserve selected request IDs, attempt numbers, seeds, raw/candidate hashes, and provenance families. Retained compliant historical outputs and standardized retries are distinct provenance families. Frozen selections were made after bounded attempts through attempt 3; this publication performs no generation, retry, or semantic repair. Seed control does not guarantee identical results across generators, hardware, or library versions.

The frozen lossless serializer can remove one exact outer JSON Markdown fence; canonical section strings remain unchanged. The current export adds verified provenance metadata, removes internal artifact/shard locators, and partitions records; it does not normalize review text. Exact prompts and shared configuration values are provided in `generation_protocol.json` without exemplar text or internal paths.

## Dataset organization and loading

Generated files retain `<Language>/<backend>/reviews.jsonl`; human files use `human/<Language>/reviews.jsonl`. One JSON object is one review. The 90 review-bearing files accompany this card, `dataset_schema.json`, unchanged `generation_protocol.json`, and `human_source_provenance.json`. The `default` configuration combines both classes. Each language configuration combines its eight generated partitions and its human partition. The `human` configuration loads all human reviews and the `generated` configuration loads only the original generated reviews.

The Hub split is called `corpus`; the scientifically inherited split is stored in `original_split`. Filter that field for train/validation/test experiments. The corpus includes all valid terminal outputs, including flagged contaminated records, so a researcher must also apply the documented eligibility flags when constructing clean benchmarks.

```python
from datasets import load_dataset
reviews = load_dataset(
    "AIM-SCU/multilingual-deception-detection-generated-reviews",
    "English", split="corpus", streaming=True, token=True,
)
for review in reviews:
    if review["backend"] == "aya_expanse_8b":
        print(review["Upside_Review"], review["Downside_Review"])
```

Explicit column types are declared for every loading configuration to support nullable human generation fields and backend-specific eligibility maps. Missing per-backend map keys load as null; the stored JSONL records are unchanged.

The private repository requires authorized access and a locally configured token. This usage example applies after publication and access verification; preparation did not install or run `datasets`.

## Dataset fields

`dataset_schema.json` describes the publication projection. Original `schema_version` values are preserved as source provenance, although the projection omits internal locators and adds selected raw metadata.

| Field | Meaning |
| --- | --- |
| `schema_version` | Original frozen source row schema identifier, preserved. The publication projection is described by dataset_schema.json. |
| `record_id` | Stable human::<target> or generated::<backend>::<target> identity; unique across the combined corpus. |
| `target_id` | Stable human-source target identity |
| `detector_label` | Source-origin label: HUMAN or GENERATED |
| `backend` | Frozen generator identity; null for HUMAN |
| `language` | Human source language |
| `sentiment` | Source-data sentiment, not a generated-review score |
| `original_split` | Frozen target split |
| `source_file` | Authoritative human source file |
| `source_data_row_index` | Authoritative source row index |
| `hotel_name` | Source hotel metadata |
| `city_name` | Source location metadata |
| `review_score` | Human source review score; never a generated-review score |
| `score_derived_sentiment` | Sentiment derived from the human source score |
| `sentiment_disagreement` | Whether source sentiment disagrees with score-derived sentiment |
| `Upside_Review` | Canonical unmodified upside section |
| `Downside_Review` | Canonical unmodified downside section |
| `rendered_review_text` | Frozen renderer output over canonical sections |
| `rendered_review_sha256` | SHA-256 of UTF-8 rendered_review_text |
| `terminal_generation_status` | Terminal generation status; null for HUMAN |
| `selected_attempt_number` | Earliest valid selected generation attempt; null for HUMAN |
| `selected_request_id` | Selected terminal request; null for HUMAN |
| `selected_seed` | Selected generation seed; null for HUMAN |
| `raw_sha256` | Selected raw model-output hash; null for HUMAN |
| `candidate_sha256` | Losslessly normalized candidate hash; null for HUMAN |
| `normalization_applied` | Whether lossless serialization normalization was applied; null for HUMAN |
| `generation_provenance_family` | Frozen terminal generation provenance family; null for HUMAN |
| `exact_duplicate_group_id` | Frozen Step-5A exact duplicate group reference |
| `normalized_duplicate_group_id` | Frozen Step-5A conservative-normalized group reference |
| `benchmark_global_contamination_flag` | True iff target is in the frozen 118-target global blacklist |
| `contamination_reasons` | Frozen Rule-A/Rule-B reasons |
| `benchmark_eligible` | Global contamination-policy eligibility; always false for blacklisted targets |
| `backend_benchmark_eligible` | Generated row eligibility for its backend; null for HUMAN |
| `per_backend_eligibility` | Frozen Step-5B backend eligibility map applicable to this row |
| `matched_core_eligibility` | Membership in the frozen all-eight-backend target core |
| `source_manifest_identity` | Logical frozen source layer |
| `prompt_version` | English generation prompt protocol identifier. |
| `decoding_config_id` | Shared generation sampling configuration identifier. |
| `runtime_config_id` | Selected generation runtime configuration identifier. |
| `model_fingerprint` | SHA-256 fingerprint of the local checkpoint metadata, not a model-weights hash. |
| `message_bundle_sha256` | Hash of the selected request message bundle; exemplar texts are not included. |
| `section_pattern` | Frozen human section pattern or required generated structure: both_present, upside_only, or downside_only. |
| `length_mode` | Selected length policy, narrow_symmetric. |
| `input_token_count` | Input length in generator-specific tokenizer tokens. |
| `generated_token_count` | Recorded effective generated token count. |
| `max_new_tokens` | Shared maximum continuation length, 1024 tokens. |
| `max_new_tokens_reached` | Recorded continuation-cap flag; structural acceptance is separately verified. |
| `finish_reason` | Recorded model generation stopping reason. |
| `backend_native_chat_config_id` | Model-native chat formatting configuration identifier. |
| `seed_control_mode` | Recorded seeded random-number control implementation. |
| `torch_version` | PyTorch version recorded for the selected generation. |
| `transformers_version` | Transformers version recorded for the selected generation. |
| `model_id` | Generator repository identity verified against frozen model records; research casing retained. |

`review_score`, `score_derived_sentiment`, `sentiment_disagreement`, `source_file`, and `source_data_row_index` describe the source target, not a generated rating. `source_file` is a basename identifying the human source table; the corresponding human records are included in the human partitions. `rendered_review_text` is the frozen renderer’s labeled concatenation of the original sections (`Upside:\n…`, blank line, `Downside:\n…`); the sections preserve the original human text or selected generated content according to `detector_label`.

`exact_duplicate_group_id`, `normalized_duplicate_group_id`, and contamination/eligibility fields are frozen corpus diagnostics, not detector or judge predictions. Rule A flags targets in duplicate-text groups across original splits; Rule B flags human/generated text contradictions. Eligibility policy is target-based, so generated records may be flagged even if their own text is distinct. These fields are retained for scientifically defensible filtering.

## Verified dataset statistics

The design contains **79,880 intended slots**: 985 Chinese targets and 1,000 targets for each other language, for each generator. **79,667 accepted generations** are exported; **213 terminal failures** are excluded. All 80 language–generator combinations have valid records. Expected counts below are intended generation slots, not an assertion that failed generations exist.

| Language | Reviews |
| --- | ---: |
| Chinese | 7,863 |
| English | 7,986 |
| French | 7,991 |
| German | 7,984 |
| Italian | 7,987 |
| Korean | 7,969 |
| Romanian | 7,976 |
| Russian | 7,973 |
| Spanish | 7,972 |
| Turkish | 7,966 |

| Language | Generator | Expected reviews | Observed reviews | Missing | File | Status |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Chinese | `aya_expanse_8b` | 985 | 972 | 13 | `Chinese/aya_expanse_8b/reviews.jsonl` | VERIFIED; 13 terminal failures excluded |
| Chinese | `command_r7b` | 985 | 985 | 0 | `Chinese/command_r7b/reviews.jsonl` | VERIFIED |
| Chinese | `gemma3_12b` | 985 | 983 | 2 | `Chinese/gemma3_12b/reviews.jsonl` | VERIFIED; 2 terminal failures excluded |
| Chinese | `llama31_8b_instruct` | 985 | 985 | 0 | `Chinese/llama31_8b_instruct/reviews.jsonl` | VERIFIED |
| Chinese | `ministral_8b` | 985 | 985 | 0 | `Chinese/ministral_8b/reviews.jsonl` | VERIFIED |
| Chinese | `pangea_7b` | 985 | 983 | 2 | `Chinese/pangea_7b/reviews.jsonl` | VERIFIED; 2 terminal failures excluded |
| Chinese | `phi_4` | 985 | 985 | 0 | `Chinese/phi_4/reviews.jsonl` | VERIFIED |
| Chinese | `qwen35_9b` | 985 | 985 | 0 | `Chinese/qwen35_9b/reviews.jsonl` | VERIFIED |
| English | `aya_expanse_8b` | 1000 | 992 | 8 | `English/aya_expanse_8b/reviews.jsonl` | VERIFIED; 8 terminal failures excluded |
| English | `command_r7b` | 1000 | 996 | 4 | `English/command_r7b/reviews.jsonl` | VERIFIED; 4 terminal failures excluded |
| English | `gemma3_12b` | 1000 | 1000 | 0 | `English/gemma3_12b/reviews.jsonl` | VERIFIED |
| English | `llama31_8b_instruct` | 1000 | 1000 | 0 | `English/llama31_8b_instruct/reviews.jsonl` | VERIFIED |
| English | `ministral_8b` | 1000 | 998 | 2 | `English/ministral_8b/reviews.jsonl` | VERIFIED; 2 terminal failures excluded |
| English | `pangea_7b` | 1000 | 1000 | 0 | `English/pangea_7b/reviews.jsonl` | VERIFIED |
| English | `phi_4` | 1000 | 1000 | 0 | `English/phi_4/reviews.jsonl` | VERIFIED |
| English | `qwen35_9b` | 1000 | 1000 | 0 | `English/qwen35_9b/reviews.jsonl` | VERIFIED |
| French | `aya_expanse_8b` | 1000 | 993 | 7 | `French/aya_expanse_8b/reviews.jsonl` | VERIFIED; 7 terminal failures excluded |
| French | `command_r7b` | 1000 | 1000 | 0 | `French/command_r7b/reviews.jsonl` | VERIFIED |
| French | `gemma3_12b` | 1000 | 1000 | 0 | `French/gemma3_12b/reviews.jsonl` | VERIFIED |
| French | `llama31_8b_instruct` | 1000 | 1000 | 0 | `French/llama31_8b_instruct/reviews.jsonl` | VERIFIED |
| French | `ministral_8b` | 1000 | 1000 | 0 | `French/ministral_8b/reviews.jsonl` | VERIFIED |
| French | `pangea_7b` | 1000 | 998 | 2 | `French/pangea_7b/reviews.jsonl` | VERIFIED; 2 terminal failures excluded |
| French | `phi_4` | 1000 | 1000 | 0 | `French/phi_4/reviews.jsonl` | VERIFIED |
| French | `qwen35_9b` | 1000 | 1000 | 0 | `French/qwen35_9b/reviews.jsonl` | VERIFIED |
| German | `aya_expanse_8b` | 1000 | 992 | 8 | `German/aya_expanse_8b/reviews.jsonl` | VERIFIED; 8 terminal failures excluded |
| German | `command_r7b` | 1000 | 999 | 1 | `German/command_r7b/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| German | `gemma3_12b` | 1000 | 1000 | 0 | `German/gemma3_12b/reviews.jsonl` | VERIFIED |
| German | `llama31_8b_instruct` | 1000 | 1000 | 0 | `German/llama31_8b_instruct/reviews.jsonl` | VERIFIED |
| German | `ministral_8b` | 1000 | 998 | 2 | `German/ministral_8b/reviews.jsonl` | VERIFIED; 2 terminal failures excluded |
| German | `pangea_7b` | 1000 | 997 | 3 | `German/pangea_7b/reviews.jsonl` | VERIFIED; 3 terminal failures excluded |
| German | `phi_4` | 1000 | 999 | 1 | `German/phi_4/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| German | `qwen35_9b` | 1000 | 999 | 1 | `German/qwen35_9b/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| Italian | `aya_expanse_8b` | 1000 | 992 | 8 | `Italian/aya_expanse_8b/reviews.jsonl` | VERIFIED; 8 terminal failures excluded |
| Italian | `command_r7b` | 1000 | 996 | 4 | `Italian/command_r7b/reviews.jsonl` | VERIFIED; 4 terminal failures excluded |
| Italian | `gemma3_12b` | 1000 | 1000 | 0 | `Italian/gemma3_12b/reviews.jsonl` | VERIFIED |
| Italian | `llama31_8b_instruct` | 1000 | 1000 | 0 | `Italian/llama31_8b_instruct/reviews.jsonl` | VERIFIED |
| Italian | `ministral_8b` | 1000 | 1000 | 0 | `Italian/ministral_8b/reviews.jsonl` | VERIFIED |
| Italian | `pangea_7b` | 1000 | 999 | 1 | `Italian/pangea_7b/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| Italian | `phi_4` | 1000 | 1000 | 0 | `Italian/phi_4/reviews.jsonl` | VERIFIED |
| Italian | `qwen35_9b` | 1000 | 1000 | 0 | `Italian/qwen35_9b/reviews.jsonl` | VERIFIED |
| Korean | `aya_expanse_8b` | 1000 | 973 | 27 | `Korean/aya_expanse_8b/reviews.jsonl` | VERIFIED; 27 terminal failures excluded |
| Korean | `command_r7b` | 1000 | 999 | 1 | `Korean/command_r7b/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| Korean | `gemma3_12b` | 1000 | 1000 | 0 | `Korean/gemma3_12b/reviews.jsonl` | VERIFIED |
| Korean | `llama31_8b_instruct` | 1000 | 1000 | 0 | `Korean/llama31_8b_instruct/reviews.jsonl` | VERIFIED |
| Korean | `ministral_8b` | 1000 | 999 | 1 | `Korean/ministral_8b/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| Korean | `pangea_7b` | 1000 | 998 | 2 | `Korean/pangea_7b/reviews.jsonl` | VERIFIED; 2 terminal failures excluded |
| Korean | `phi_4` | 1000 | 1000 | 0 | `Korean/phi_4/reviews.jsonl` | VERIFIED |
| Korean | `qwen35_9b` | 1000 | 1000 | 0 | `Korean/qwen35_9b/reviews.jsonl` | VERIFIED |
| Romanian | `aya_expanse_8b` | 1000 | 985 | 15 | `Romanian/aya_expanse_8b/reviews.jsonl` | VERIFIED; 15 terminal failures excluded |
| Romanian | `command_r7b` | 1000 | 997 | 3 | `Romanian/command_r7b/reviews.jsonl` | VERIFIED; 3 terminal failures excluded |
| Romanian | `gemma3_12b` | 1000 | 1000 | 0 | `Romanian/gemma3_12b/reviews.jsonl` | VERIFIED |
| Romanian | `llama31_8b_instruct` | 1000 | 1000 | 0 | `Romanian/llama31_8b_instruct/reviews.jsonl` | VERIFIED |
| Romanian | `ministral_8b` | 1000 | 999 | 1 | `Romanian/ministral_8b/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| Romanian | `pangea_7b` | 1000 | 995 | 5 | `Romanian/pangea_7b/reviews.jsonl` | VERIFIED; 5 terminal failures excluded |
| Romanian | `phi_4` | 1000 | 1000 | 0 | `Romanian/phi_4/reviews.jsonl` | VERIFIED |
| Romanian | `qwen35_9b` | 1000 | 1000 | 0 | `Romanian/qwen35_9b/reviews.jsonl` | VERIFIED |
| Russian | `aya_expanse_8b` | 1000 | 981 | 19 | `Russian/aya_expanse_8b/reviews.jsonl` | VERIFIED; 19 terminal failures excluded |
| Russian | `command_r7b` | 1000 | 999 | 1 | `Russian/command_r7b/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| Russian | `gemma3_12b` | 1000 | 999 | 1 | `Russian/gemma3_12b/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| Russian | `llama31_8b_instruct` | 1000 | 1000 | 0 | `Russian/llama31_8b_instruct/reviews.jsonl` | VERIFIED |
| Russian | `ministral_8b` | 1000 | 1000 | 0 | `Russian/ministral_8b/reviews.jsonl` | VERIFIED |
| Russian | `pangea_7b` | 1000 | 995 | 5 | `Russian/pangea_7b/reviews.jsonl` | VERIFIED; 5 terminal failures excluded |
| Russian | `phi_4` | 1000 | 1000 | 0 | `Russian/phi_4/reviews.jsonl` | VERIFIED |
| Russian | `qwen35_9b` | 1000 | 999 | 1 | `Russian/qwen35_9b/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| Spanish | `aya_expanse_8b` | 1000 | 981 | 19 | `Spanish/aya_expanse_8b/reviews.jsonl` | VERIFIED; 19 terminal failures excluded |
| Spanish | `command_r7b` | 1000 | 996 | 4 | `Spanish/command_r7b/reviews.jsonl` | VERIFIED; 4 terminal failures excluded |
| Spanish | `gemma3_12b` | 1000 | 1000 | 0 | `Spanish/gemma3_12b/reviews.jsonl` | VERIFIED |
| Spanish | `llama31_8b_instruct` | 1000 | 1000 | 0 | `Spanish/llama31_8b_instruct/reviews.jsonl` | VERIFIED |
| Spanish | `ministral_8b` | 1000 | 1000 | 0 | `Spanish/ministral_8b/reviews.jsonl` | VERIFIED |
| Spanish | `pangea_7b` | 1000 | 996 | 4 | `Spanish/pangea_7b/reviews.jsonl` | VERIFIED; 4 terminal failures excluded |
| Spanish | `phi_4` | 1000 | 1000 | 0 | `Spanish/phi_4/reviews.jsonl` | VERIFIED |
| Spanish | `qwen35_9b` | 1000 | 999 | 1 | `Spanish/qwen35_9b/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| Turkish | `aya_expanse_8b` | 1000 | 982 | 18 | `Turkish/aya_expanse_8b/reviews.jsonl` | VERIFIED; 18 terminal failures excluded |
| Turkish | `command_r7b` | 1000 | 995 | 5 | `Turkish/command_r7b/reviews.jsonl` | VERIFIED; 5 terminal failures excluded |
| Turkish | `gemma3_12b` | 1000 | 998 | 2 | `Turkish/gemma3_12b/reviews.jsonl` | VERIFIED; 2 terminal failures excluded |
| Turkish | `llama31_8b_instruct` | 1000 | 1000 | 0 | `Turkish/llama31_8b_instruct/reviews.jsonl` | VERIFIED |
| Turkish | `ministral_8b` | 1000 | 999 | 1 | `Turkish/ministral_8b/reviews.jsonl` | VERIFIED; 1 terminal failures excluded |
| Turkish | `pangea_7b` | 1000 | 992 | 8 | `Turkish/pangea_7b/reviews.jsonl` | VERIFIED; 8 terminal failures excluded |
| Turkish | `phi_4` | 1000 | 1000 | 0 | `Turkish/phi_4/reviews.jsonl` | VERIFIED |
| Turkish | `qwen35_9b` | 1000 | 1000 | 0 | `Turkish/qwen35_9b/reviews.jsonl` | VERIFIED |

## Validation and transformations

The publication audit verifies the frozen corpus/index checksums, eight backend terminal selections, all 79,667 selected raw outputs from 84 explicitly referenced files, metadata and fingerprints, raw/candidate hashes, strict section structure, and exact section-text equality. It then rereads every exported record and checks its complete publication projection against the validated source. There are zero duplicate record IDs or backend–target pairs and zero review-text mutations.

The original generated-only publication excluded the 9,985 human rows from the mixed frozen corpus. This additive update publishes those exact HUMAN rows after verification against the frozen human corpus, original CSVs, and original split mapping. No original GPT-4 records are admitted. The scan inspected 85,752 raw rows; 6,085 unselected raw rows from the selected evidence files are not exported. Those rows include invalid or superseded attempts; their presence does not change the terminal failure count. Other pilot/intermediate files are outside the frozen selection.

Generated text is not deduplicated: 110 accepted records belong to 49 exact repeated-generated-text groups, and 40 accepted generated records exactly match human-source text. They have distinct terminal identities and verified selected raw outputs. These facts establish recorded generation origin, not the absence of memorization or copying. Frozen duplicate and contamination flags are preserved. The original HUMAN source rows are now included separately; exact generated/human text overlaps and their contamination flags remain unchanged.

Publication removes `selected_source_artifact` and `selected_source_shard`; the full local mapping remains in the private preparation inventory. It adds `model_id` and the metadata listed in the schema, read directly from selected raw output records. JSON serialization uses UTF-8 with Unicode preserved; strings and nulls compare exactly after JSON decoding. No semantic rewrite, whitespace cleanup, identifier change, or silent deduplication is performed.

## Intended research uses

Controlled studies of multilingual AI-generated review detection, generator transfer, text characteristics, and leakage-sensitive evaluation. The combined corpus supports human/AI comparisons but is not class-balanced. Source overlap, shared exemplars, eligibility flags, and inherited split membership must be considered when constructing evaluations. Generated provenance labels measure known generation origin, not whether a real person was dishonest.

## Limitations

The domain is hotel reviews conditioned on source metadata and two human exemplars; it does not represent all languages, real deceptive behavior, or spontaneous human writing. Requested language, sentiment, realism, and factual consistency have not been semantically certified by this preparation audit. Structural acceptance is weaker than natural-language quality validation. Missingness is generator-dependent. English prompt instructions, source length/section constraints, model templates, tokenization, checkpoint/library differences, source-text overlaps, and original split contamination can affect evaluation. GENERATED review claims about named hotels are fictional model outputs, not verified experiences. HUMAN reviews are inherited MAiDE-up source records; no new verification of their experiences is claimed. The full corpus retains contamination flags rather than silently dropping accepted text. No fuzzy/semantic duplicate analysis or new human quality review is claimed.

## Licensing and attribution assessment (2026-10-13)

This export has no newly assigned dataset license. Private storage is not a grant of redistribution rights. Redistribution rights and licensing review remain unresolved for the original human text, generated outputs, and inherited metadata. This private update is authorized with that review pending; private storage does not resolve those rights. Research owners must resolve sharing permissions before granting additional access or further redistribution.

| Component | Verified upstream terms | Implication / remaining review |
| --- | --- | --- |
| Original MAiDE-up | [Hub card](https://huggingface.co/datasets/MichiganNLP/MAiDE-up) labels MIT; [upstream license](https://raw.githubusercontent.com/MichiganNLP/multilingual_reviews_deception/master/LICENSE) is MIT | Attribute the authors and preserve applicable notices. The license document refers to software; confirm rights for inherited hotel metadata and any source-text overlap rather than treating the tag as clearance for all third-party content. |
| Aya Expanse | [Model card](https://huggingface.co/CohereLabs/aya-expanse-8B) and [Cohere agreement](https://cohere.com/cohere-labs-cc-by-nc-license): CC-BY-NC with acceptable-use terms | Review obligations for generated outputs; model-weight license is not automatically the output dataset license. |
| Command-R7B | [Model card](https://huggingface.co/CohereLabs/c4ai-command-r7b-12-2024): CC-BY-NC and acceptable-use terms | Same unresolved output-sharing and attribution review as Aya. |
| Gemma 3 | [Gemma terms](https://ai.google.dev/gemma/terms), especially §3.3 | Google disclaims ownership of generated outputs; responsibility for subsequent use remains with users. This does not establish rights over third-party text. |
| Llama 3.1 | [Community License](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/LICENSE) | Review acceptable-use and applicable redistribution conditions. Its output-based model-training provisions can affect downstream uses. |
| Ministral 8B 2410 | [Official model card and embedded Mistral Research License](https://huggingface.co/mistralai/Ministral-8B-Instruct-2410): §§3.2, 4.2 | Outputs are explicitly subject to research-purpose restrictions. No unrestricted commercial license is claimed. |
| Pangea | [Model card](https://huggingface.co/neulab/Pangea-7B-hf): Apache-2.0 | The model license alone does not prove rights to all generated text. |
| Phi-4 | [Model card](https://huggingface.co/microsoft/phi-4): MIT | The model license alone does not establish a license for this corpus. |
| Qwen 3.5 | [Model card](https://huggingface.co/Qwen/Qwen3.5-9B): Apache-2.0 | The model license alone does not establish a license for this corpus. |

The checks establish upstream license identities and relevant restrictions, not blanket permission to redistribute. In particular, 40 generated records exactly match human-review text in the source corpus. They are retained under their verified generation identities with contamination flags; inclusion and sharing rights require explicit owner review. Distinct generated identities with repeated text are not silently removed. Original HUMAN records are included with source attribution; original GPT-4 source records remain excluded.

Attribution: Oana Ignat, Xiaomeng Xu, and Rada Mihalcea, [MAiDE-up: Multilingual Deception Detection of AI-generated Hotel Reviews](https://aclanthology.org/2025.findings-naacl.88/), 2025. Cite MAiDE-up and the relevant generator publications when using this corpus. The new extension has no verified paper/citation identifier yet. Include any applicable third-party notices after the owners resolve licensing; do not relabel the entire extension MIT merely because the original card uses that tag.


## Research code

The publication URL for this new research extension is not yet available. No new GitHub repository URL is asserted. The linked original MAiDE-up repository documents upstream work; it is not the code publication for this extension.

## Access and release state

Owner: AIM-SCU. Existing repository: `AIM-SCU/multilingual-deception-detection-generated-reviews`. Visibility remains PRIVATE. The verified AI-only parent revision is `fee828ff8bc285b7a9eaf634b96fea2955397dc9` and remains available in repository history. The human extension is an additive update to this same repository. Redistribution rights and licensing review remain unresolved; no new dataset license is assigned. Consult the repository commit history for the extension revision.
