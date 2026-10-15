# Recorded environment profiles

These requirement files are recorded profiles derived from existing provenance. No package installation or environment validation was performed for this release preparation. They are not a single universal lock for all experiments.

- `detector-requirements.txt`: exact Python/scikit-learn/NumPy/SciPy/joblib versions from a production model bundle's `manifest.json`, read as metadata only. No serialized model was loaded or copied. PyYAML is required by shared registry helpers and its version is recorded in the addendum profile.
- `judge-requirements.txt`: versions and Transformers source commit in `configs/runtime/maideup_addendum_environment_v2.json`. Original torch CUDA build is 12.8. Appropriate hardware/driver access and original model snapshot identities are external requirements. Local model paths must be configured rather than replaced by unpinned latest checkpoints.
- `figures-requirements.txt`: Pillow and external DejaVu font requirements. The exact plotting runtime has not been independently established from a per-figure environment receipt. Keep this uncertainty visible until a clean rendering check.
- Strict pairwise analysis completion records Python 3.9.25 and standard-library statistics. Its compatibility wrapper supports the frozen analysis implementation; preserve the recorded bootstrap seed and 10,000 replicates. Relaxed sensitivity also imports NumPy.
- Existing tests use unittest in many files; any pytest-only runner dependency remains to be established from the selected tests. No pytest version is invented here.

The runtime qualification contract binds a local `transformers/models/gemma3/configuration_gemma3.py` hash (`99fcb862085bdcb90cf9d19451e434db1e60081afd47716e5dafaa25c18c3dfc`). A portable representation of that environment-specific source/patch has not been captured in this release. Installing the recorded Transformers commit alone is not established as sufficient.

Never publish the original virtual environment, local Hugging Face caches, token files, or model weights. Preserve upstream environment metadata and record separately any portable installation changes.
