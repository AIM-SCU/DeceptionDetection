#!/usr/bin/env bash
# Train-only char-TF-IDF feature-cap diagnostic; no classifier or metrics.
# Prepared against 2026-09-06 WAVE availability: oignat_lab had one idle
# 384-CPU node with ~1.5 TB RAM. Four concurrent 96 GB tasks cap use at 384 GB.
#SBATCH --job-name=maideup_feature_cap_v1
#SBATCH --partition=oignat_lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-79%4
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/maideup_multigen_v2/feature_cap_v1_%A_%a.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/maideup_multigen_v2/feature_cap_v1_%A_%a.err

set -euo pipefail

if [[ "${MAIDEUP_FEATURE_CAP_DIAGNOSTIC_AUTHORIZED:-}" != "YES" ]]; then
  echo "[REFUSED] feature-cap diagnostic requires explicit execution authorization"
  exit 2
fi

PROJECT_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
PYTHON_BIN=/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python
PROTOCOL_CONFIG="$PROJECT_ROOT/configs/maideup_detector_final_protocol_v1.json"
RELEASE_MANIFEST="$PROJECT_ROOT/data/releases/maideup_multigen_v2_final_v1/maideup_multigen_v2_final_release_manifest_v1.json"
ELIGIBILITY_OVERLAY="$PROJECT_ROOT/data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_eligibility_overlay_v1.jsonl"
MATCHED_POPULATION="$PROJECT_ROOT/data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_matched_population_v1.jsonl"
DEFAULT_FINAL_ROOT="$PROJECT_ROOT/data/evaluation/maideup_multigen_v2/feature_cap_diagnostic_v1"
FINAL_ROOT="${MAIDEUP_FEATURE_CAP_OUTPUT_ROOT:-$DEFAULT_FINAL_ROOT}"
[[ "$FINAL_ROOT" == /* ]] || { echo "[REFUSED] output root must be absolute: $FINAL_ROOT"; exit 2; }
FINAL_OUTPUT="$FINAL_ROOT/cell_$(printf '%02d' "$SLURM_ARRAY_TASK_ID").json"
FAILURE_ROOT="$FINAL_ROOT/failures"
FAILURE_OUTPUT="$FAILURE_ROOT/cell_$(printf '%02d' "$SLURM_ARRAY_TASK_ID")_job_${SLURM_ARRAY_JOB_ID}_${SLURM_JOB_ID}.failed.json"
EXPECTED_PROTOCOL_SHA256=2901f33d77cc162d0286ddd3f76dfe2d99d47d25a93c683023620cb5fcd76534
EXPECTED_RELEASE_SHA256=996fbe72068e03ce7e4d1f925d5f8e035bbae99a99bf5d4bd60e1ee4bb381a9b
EXPECTED_OVERLAY_SHA256=bc45a39745f3430a1b6b9add3cca1faaf3048e8d603b7f75e055a210ddbfdf13
EXPECTED_POPULATION_SHA256=c566c25ba57b7080bea0390fe36032da2b0a317ade73ff52a889080f16c906f1
EXPECTED_SCIENTIFIC_POPULATION_SHA256=752feee118d842f5068ae078a03302bd1ec9337514fe2c581d9e9b76b863cbfe
EXPECTED_VECTORIZER_CONFIG_SHA256=6410899ccde29d3f3323f358b41e53f9323798fe044c367f68c786ba80e232a7
EXPECTED_DIAGNOSTIC_SCRIPT_SHA256=f89f6f63b34614ae6728e2f5162cf054414963423451bcee745a39787b7e6cd6
EXPECTED_PROTOCOL_MODULE_SHA256=52192d07c58f9a2b19f2b16ad3772ef62e4e61924d1f9dfb6766b050fdbb898f
EXPECTED_RESULT_VALIDATOR_SHA256=974831631dc71bcf37975672ddb879a8cbc0705006f087d2248cc1839c62bbb8
ACTUAL_SLURM_WRAPPER_SHA256=$(sha256sum "${BASH_SOURCE[0]}" | awk '{print $1}')

[[ ! -e "$FINAL_OUTPUT" ]] || { echo "[REFUSED] output exists: $FINAL_OUTPUT"; exit 2; }
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

LOCAL_BASE=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
WORK_DIR=$(mktemp -d "$LOCAL_BASE/maideup_feature_cap_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.XXXXXX")
LOCAL_OUTPUT="$WORK_DIR/result.json"
LOCAL_FAILURE="$WORK_DIR/result.failed.json"
STAGED_OUTPUT=""
cleanup() {
  if [[ -n "$STAGED_OUTPUT" && -e "$STAGED_OUTPUT" ]]; then
    rm -f -- "$STAGED_OUTPUT"
  fi
  rm -rf -- "$WORK_DIR"
}
trap cleanup EXIT

cd "$PROJECT_ROOT"
HASH_VALIDATION_ARGS=(
  --expected-release-manifest-sha256 "$EXPECTED_RELEASE_SHA256"
  --expected-protocol-config-sha256 "$EXPECTED_PROTOCOL_SHA256"
  --expected-eligibility-overlay-sha256 "$EXPECTED_OVERLAY_SHA256"
  --expected-matched-population-sha256 "$EXPECTED_POPULATION_SHA256"
  --expected-scientific-population-sha256 "$EXPECTED_SCIENTIFIC_POPULATION_SHA256"
  --expected-vectorizer-config-sha256 "$EXPECTED_VECTORIZER_CONFIG_SHA256"
  --expected-diagnostic-script-sha256 "$EXPECTED_DIAGNOSTIC_SCRIPT_SHA256"
  --expected-protocol-module-sha256 "$EXPECTED_PROTOCOL_MODULE_SHA256"
  --expected-result-validator-sha256 "$EXPECTED_RESULT_VALIDATOR_SHA256"
  --expected-slurm-wrapper-sha256 "$ACTUAL_SLURM_WRAPPER_SHA256"
)

promote_exclusive() {
  local source_path=$1
  local final_path=$2
  local final_directory
  final_directory=$(dirname "$final_path")
  mkdir -p "$final_directory"
  [[ ! -e "$final_path" ]] || { echo "[REFUSED] output exists: $final_path"; return 2; }
  STAGED_OUTPUT=$(mktemp "$final_directory/.feature_cap_result.XXXXXX")
  cp -- "$source_path" "$STAGED_OUTPUT"
  chmod 0444 "$STAGED_OUTPUT"
  ln -- "$STAGED_OUTPUT" "$final_path"
  rm -f -- "$STAGED_OUTPUT"
  STAGED_OUTPUT=""
}

if ! "$PYTHON_BIN" scripts/diagnose_maideup_feature_cap_v1.py \
  --task-index "$SLURM_ARRAY_TASK_ID" \
  --protocol-config "$PROTOCOL_CONFIG" \
  --release-manifest "$RELEASE_MANIFEST" \
  --eligibility-overlay "$ELIGIBILITY_OVERLAY" \
  --matched-population "$MATCHED_POPULATION" \
  --expected-protocol-sha256 "$EXPECTED_PROTOCOL_SHA256" \
  --expected-release-sha256 "$EXPECTED_RELEASE_SHA256" \
  --expected-overlay-sha256 "$EXPECTED_OVERLAY_SHA256" \
  --expected-population-sha256 "$EXPECTED_POPULATION_SHA256" \
  --expected-scientific-population-sha256 "$EXPECTED_SCIENTIFIC_POPULATION_SHA256" \
  --expected-vectorizer-config-sha256 "$EXPECTED_VECTORIZER_CONFIG_SHA256" \
  --expected-diagnostic-script-sha256 "$EXPECTED_DIAGNOSTIC_SCRIPT_SHA256" \
  --expected-protocol-module-sha256 "$EXPECTED_PROTOCOL_MODULE_SHA256" \
  --expected-result-validator-sha256 "$EXPECTED_RESULT_VALIDATOR_SHA256" \
  --expected-slurm-wrapper-sha256 "$ACTUAL_SLURM_WRAPPER_SHA256" \
  --representation unmasked_primary \
  --output-root "$FINAL_ROOT" \
  --slurm-job-id "$SLURM_JOB_ID" \
  --slurm-array-job-id "$SLURM_ARRAY_JOB_ID" \
  --slurm-array-task-id "$SLURM_ARRAY_TASK_ID" \
  --output "$LOCAL_OUTPUT" \
  --failure-output "$LOCAL_FAILURE"; then
  [[ -f "$LOCAL_FAILURE" ]] || { echo "[FAILED] diagnostic failed without a failure artifact"; exit 3; }
  "$PYTHON_BIN" scripts/maideup_feature_cap_contract_v1.py validate-failure \
    --path "$LOCAL_FAILURE" --task-index "$SLURM_ARRAY_TASK_ID"
  promote_exclusive "$LOCAL_FAILURE" "$FAILURE_OUTPUT"
  echo "[FAILED] diagnostic failure artifact promoted: $FAILURE_OUTPUT"
  exit 3
fi

[[ -f "$LOCAL_OUTPUT" ]] || { echo "[FAILED] diagnostic produced no result"; exit 3; }
if ! "$PYTHON_BIN" scripts/maideup_feature_cap_contract_v1.py promote-result \
  --path "$LOCAL_OUTPUT" \
  --final-path "$FINAL_OUTPUT" \
  --validation-failure-path "$LOCAL_FAILURE" \
  --task-index "$SLURM_ARRAY_TASK_ID" \
  --matched-population-path "$MATCHED_POPULATION" \
  "${HASH_VALIDATION_ARGS[@]}"; then
  [[ -f "$LOCAL_FAILURE" ]] || { echo "[FAILED] result validation failed without a failure artifact"; exit 3; }
  "$PYTHON_BIN" scripts/maideup_feature_cap_contract_v1.py validate-failure \
    --path "$LOCAL_FAILURE" --task-index "$SLURM_ARRAY_TASK_ID"
  promote_exclusive "$LOCAL_FAILURE" "$FAILURE_OUTPUT"
  echo "[FAILED] validation failure artifact promoted: $FAILURE_OUTPUT"
  exit 3
fi
echo "[COMPLETE] validated result promoted: $FINAL_OUTPUT"
