#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
PYTHON=/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python
OUTPUT_ROOT="${PROJECT_ROOT}/reports/maideup_llm_judge_final_v1/few_shot_production_v1_2/self_demo_repair_v1"
test -n "${SLURM_JOB_ID:?SLURM allocation required}"
test -n "${CUDA_VISIBLE_DEVICES:?CUDA allocation required}"
test "${REPAIR_PRODUCTION_AUTHORIZED:-NO}" = YES
test -n "${SHARD_ID:?SHARD_ID required}"
test -n "${REPAIR_SCOPE:?REPAIR_SCOPE required}"
test -n "${RESOURCE_PROFILE:?RESOURCE_PROFILE required}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "${PROJECT_ROOT}"
IFS=$'\t' read -r BACKEND EXPECTED_PROFILE OUTPUT_NAMESPACE < <(
  "${PYTHON}" scripts/run_maideup_few_shot_self_demo_repair_v1.py --shard-id "${SHARD_ID}" --scope "${REPAIR_SCOPE}" --print-shell-fields
)
test "${RESOURCE_PROFILE}" = "${EXPECTED_PROFILE}"
EXECUTION_ROOT="${OUTPUT_ROOT}/${BACKEND}/executions/${SLURM_JOB_ID}"
mkdir -p "${EXECUTION_ROOT}"
"${PYTHON}" scripts/verify_maideup_judge_backend_fingerprint_v1.py --backend "${BACKEND}" --output "${EXECUTION_ROOT}/fingerprint_verification.json"
exec "${PYTHON}" scripts/run_maideup_few_shot_self_demo_repair_v1.py \
  --shard-id "${SHARD_ID}" --scope "${REPAIR_SCOPE}" --execute \
  --fingerprint-record "${EXECUTION_ROOT}/fingerprint_verification.json" --output-root "${OUTPUT_ROOT}"
