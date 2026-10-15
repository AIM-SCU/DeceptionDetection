#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
PYTHON=/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python
OUTPUT_ROOT="${PROJECT_ROOT}/reports/maideup_llm_judge_zero_shot_production_v1"

case "${BACKEND:?BACKEND must be set}" in
  qwen35_9b|gemma3_12b|llama31_8b_instruct|ministral_8b|aya_expanse_8b|command_r7b|phi_4|pangea_7b) ;;
  *) echo "invalid backend: ${BACKEND}" >&2; exit 2 ;;
esac
case "${CONDITION:?CONDITION must be set}" in
  ZS_BINARY|ZS_CONFIDENCE) ;;
  *) echo "invalid condition: ${CONDITION}" >&2; exit 2 ;;
esac
case "${SHARD_ID:?SHARD_ID must be set}" in
  0|1|2|3|4|5|6|7) ;;
  *) echo "invalid shard: ${SHARD_ID}" >&2; exit 2 ;;
esac
test -n "${SLURM_JOB_ID:?SLURM allocation required}"
test -n "${CUDA_VISIBLE_DEVICES:?CUDA allocation required}"

export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
SHARD_PADDED="$(printf '%02d' "${SHARD_ID}")"
SHARD_ROOT="${OUTPUT_ROOT}/${CONDITION}/${BACKEND}/shard_${SHARD_PADDED}"
EXECUTION_ROOT="${SHARD_ROOT}/executions/${SLURM_JOB_ID}"
mkdir -p "${EXECUTION_ROOT}"
cd "${PROJECT_ROOT}"

"${PYTHON}" scripts/verify_maideup_judge_backend_fingerprint_v1.py --backend "${BACKEND}" --output "${EXECUTION_ROOT}/fingerprint_verification.json"
"${PYTHON}" scripts/verify_maideup_zero_shot_production_batched_assets_v2.py --backend "${BACKEND}" --condition "${CONDITION}" --shard-id "${SHARD_ID}" --fingerprint-record "${EXECUTION_ROOT}/fingerprint_verification.json" --output "${EXECUTION_ROOT}/run_metadata.json"
exec "${PYTHON}" scripts/run_maideup_zero_shot_production_batched_v2.py --backend "${BACKEND}" --condition "${CONDITION}" --shard-id "${SHARD_ID}" --output-root "${OUTPUT_ROOT}"
