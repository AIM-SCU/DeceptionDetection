# Data access and restoration

The generated-review dataset is **PRIVATE**: [AIM-SCU/multilingual-deception-detection-generated-reviews](https://huggingface.co/datasets/AIM-SCU/multilingual-deception-detection-generated-reviews).

Use the published revision `fee828ff8bc285b7a9eaf634b96fea2955397dc9`. Access requires AIM-SCU authorization. There is no anonymous/public download path. The publication revision is supplied by the completed dataset publication; this packaging pass does not repeat its remote validation.

GitHub contains no review corpus, generated-review payload, model weights, or credentials. Original human reviews and generation exemplars require separate authorized source access. The generated-review snapshot alone must not be assumed to include those human texts or all local audit archives.

The scientific manifests retain stable target/review IDs, original split assignments, exact rendered-text hashes, handpicked candidate selections, demonstration order, request replacement mappings, and generator assignments. The source scripts expect the original `multilingual_deception_detection/data/...` layout. A data adapter must restore that layout or provide documented overrides from authorized inputs, verify the original hashes, and apply the recorded eligibility/exclusion policies without resampling.

Selected HUMAN/AI demonstration identity CSVs omit text and raw hotel/location fields. The compressed pair identity projection omits raw hotel metadata and internal source paths. These are new public derivatives, not byte-identical substitutes for whole-file hash-bound originals. Reconstruct demonstration text by its original record ID and exact rendered-text hash. Request-local repairs require the original AI_PRIMARY candidate pool and frozen replacement mappings, not a fresh candidate ranking.

Full replay of the frozen inference audits additionally requires the original private attempt/prediction archives and package receipts. Those archives are not established as part of the HF generated-review snapshot. Keep them in authorized storage; no archive upload or second generated-review publication is proposed here.

The exact restoration adapter and protected archive distribution remain release preparation tasks. Until they are implemented and tested, describe the release as providing frozen aggregate results and implementations with conditional access to data, not as an end-to-end anonymous reproduction package.
