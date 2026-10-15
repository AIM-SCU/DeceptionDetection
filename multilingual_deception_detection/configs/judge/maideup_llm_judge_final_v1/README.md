# MAIDE-UP V2 final single-review judge protocol v1

This bundle implements the metadata-only protocol boundary for `ZS_BINARY` and
`ZS_CONFIDENCE`. It does not load models, run inference, create the production
call universe, or finalize few-shot examples.

The primary population is the frozen 9,599-target detector-eligible all-split
core. The secondary direct-comparison population is its exact 966-target TEST
projection. Both are hash-pinned in `population_registry_v1.json`; neither
source artifact is modified.

For each zero-shot condition, every retained target contributes one HUMAN and
eight generated review realizations, and each realization is judged by all
eight judges. Before future demonstration exclusions, this is 691,128 calls
per condition. Seen, Cross, and LOGO_NONSELF are analysis views over these
calls and do not create more inference.

The two prompt containers are raw-byte pinned. Their `SYSTEM PROMPT` and
`USER PROMPT` headings are transport delimiters, not model-visible content.
The splitter preserves the message bodies byte-for-byte, including trailing
newlines, and replaces exactly one `{REVIEW_TEXT}` placeholder.

The parser accepts exactly one complete JSON object. It rejects duplicate
keys, code fences, prose, missing or extra keys, invalid labels, Boolean or
string confidence, non-finite numbers, and confidence outside `[0.50, 1.00]`.
Malformed model output is final for the scientific call. Only an
infrastructure failure may retry the identical call under the same `call_id`.

The judge registry pins local snapshot fingerprints and model/tokenizer/chat
metadata. Six historical snapshots do not record a repository revision; their
local fingerprint is therefore authoritative. Gemma's native context limit is
not explicit in its local config, so this protocol freezes a conservative
8,192-token operational cap for every judge and requires runtime qualification.

The LOGO_NONSELF module implements a condition-independent, domain-separated
SHA-256 allocation algorithm and accepts an exclusion set. No final allocation
is written until manual demonstrations and their exclusions are frozen.

Run the lightweight checks with:

```bash
python3 -m pytest -q tests/test_maideup_llm_judge_protocol_v1.py
python3 scripts/validate_maideup_llm_judge_protocol_v1.py --output /tmp/readiness.json
```

The checked-in static readiness report says PASS for proceeding to the
eight-backend qualification canary. It is not a production-readiness PASS and
does not claim that the canary ran.
