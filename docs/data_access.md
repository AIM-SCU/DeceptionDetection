# Data access and restoration

## Corpus in this branch

The [expanded MAiDE-up corpus](../datasets/maideup-expanded/) contains 89,652 hotel reviews across ten languages: 9,985 original human-written reviews and 79,667 AI-generated reviews. The matched detector and judge core contains 9,599 human-written reviews and 76,792 generated reviews. Individual experiments apply their own selection and exclusion rules, documented in the [scientific protocols](scientific_protocols.md).

- Human-written reviews: `datasets/maideup-expanded/human/<Language>/reviews.jsonl`
- AI-generated reviews: `datasets/maideup-expanded/<Language>/<generator>/reviews.jsonl`

Each file contains one JSON record per line. See the [dataset card](../datasets/maideup-expanded/README.md) for access and redistribution status, the [schema](../datasets/maideup-expanded/dataset_schema.json) for field definitions, and [human-review provenance](../datasets/maideup-expanded/human_source_provenance.json) for source attribution.

## Restoring experimental inputs

Some scripts expect the original `multilingual_deception_detection/data/` layout. Follow the [reproducibility guide](reproducibility.md) for the target experiment. Restoration needs to preserve the frozen target and review IDs, split assignments, generator assignments, and eligibility rules.

The few-shot and pairwise selection files store review identities and related metadata. Resolve any required demonstration text by its original record ID and verify the exact rendered-text hash. Preserve the frozen demonstration order and replacement mappings when reconstructing requests.

## Full historical replay

The included corpus supports inspection of the review data. Full replay of certain inference audits also requires authorized access to original attempt and prediction archives, package receipts, and the recorded model snapshots and runtime environment. The [result traceability inventory](result_traceability.csv) maps reported results to frozen artifacts that can be inspected without rerunning inference.