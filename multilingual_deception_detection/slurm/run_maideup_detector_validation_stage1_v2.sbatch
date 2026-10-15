#!/usr/bin/env bash
# Authorized scope: Stage-1 only (160 TF-IDF + LR C=1 validation fits).
# Stage 2, Stage 3, and all test-set operations remain prohibited.
#SBATCH --job-name=maideup_det_val_s1_v2
#SBATCH --partition=oignat_lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-159%8
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/maideup_multigen_v2/detector_validation_stage1_v2_%A_%a.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/maideup_multigen_v2/detector_validation_stage1_v2_%A_%a.err

set -euo pipefail

if [[ "${MAIDEUP_VALIDATION_STAGE1_V2_AUTHORIZED:-}" != "YES" ]]; then
  echo "[REFUSED] Stage-1 validation v2 requires explicit authorization"
  exit 2
fi

PROJECT_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
PYTHON_BIN=/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python
PROTOCOL_CONFIG="$PROJECT_ROOT/configs/maideup_detector_validation_protocol_v2.json"
RELEASE_MANIFEST="$PROJECT_ROOT/data/releases/maideup_multigen_v2_final_v1/maideup_multigen_v2_final_release_manifest_v1.json"
ELIGIBILITY_OVERLAY="$PROJECT_ROOT/data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_eligibility_overlay_v1.jsonl"
MATCHED_POPULATION="$PROJECT_ROOT/data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_matched_population_v1.jsonl"
RUNNER="$PROJECT_ROOT/scripts/run_maideup_detector_validation_stage1_v2.py"
CONTRACT="$PROJECT_ROOT/scripts/maideup_detector_validation_stage1_contract_v2.py"
DEFAULT_OUTPUT_ROOT="$PROJECT_ROOT/data/evaluation/maideup_multigen_v2/detector_validation_stage1_v2"
OUTPUT_ROOT="${MAIDEUP_VALIDATION_STAGE1_V2_OUTPUT_ROOT:-$DEFAULT_OUTPUT_ROOT}"
[[ "$OUTPUT_ROOT" == /* ]] || { echo "[REFUSED] output root must be absolute"; exit 2; }
[[ "$OUTPUT_ROOT" == "$DEFAULT_OUTPUT_ROOT" ]] || { echo "[REFUSED] non-canonical output root"; exit 2; }

EXPECTED_RELEASE_MANIFEST_SHA256=996fbe72068e03ce7e4d1f925d5f8e035bbae99a99bf5d4bd60e1ee4bb381a9b
EXPECTED_PROTOCOL_CONFIG_SHA256=2df92e34df611bcc2327096053ac3854f8dcdfe70c9666794866f515d3078210
EXPECTED_ELIGIBILITY_OVERLAY_SHA256=bc45a39745f3430a1b6b9add3cca1faaf3048e8d603b7f75e055a210ddbfdf13
EXPECTED_MATCHED_POPULATION_SHA256=c566c25ba57b7080bea0390fe36032da2b0a317ade73ff52a889080f16c906f1
EXPECTED_SCIENTIFIC_POPULATION_SHA256=752feee118d842f5068ae078a03302bd1ec9337514fe2c581d9e9b76b863cbfe
EXPECTED_PROTOCOL_MODULE_SHA256=25aa0569dbf481f692b9911095cb3fc56888de607c6fb0c4edd606e0566aabf4
EXPECTED_VALIDATION_RUNNER_SHA256=9051491b4707b9d5ff5246e57b6636d0ca1cc77ae63655934f30e08c1cdfb956
EXPECTED_RESULT_CONTRACT_SHA256=79ca0db39d0ab6a79877578e769d3fe1ece316476ddd35530a1a577c4c5ed7d8
ACTUAL_SLURM_WRAPPER_SHA256=$(sha256sum "${BASH_SOURCE[0]}" | awk '{print $1}')

CELL_NAME=$(printf 'cell_%03d' "$SLURM_ARRAY_TASK_ID")
FINAL_DIR="$OUTPUT_ROOT/$CELL_NAME"
FAILURE_ROOT="$OUTPUT_ROOT/failures"
FAILURE_OUTPUT="$FAILURE_ROOT/${CELL_NAME}_job_${SLURM_ARRAY_JOB_ID}_${SLURM_JOB_ID}.json"
[[ ! -e "$FINAL_DIR" ]] || { echo "[REFUSED] output exists: $FINAL_DIR"; exit 2; }

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

LOCAL_BASE=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
WORK_DIR=$(mktemp -d "$LOCAL_BASE/maideup_detector_validation_stage1_v2_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.XXXXXX")
LOCAL_BUNDLE="$WORK_DIR/bundle"
LOCAL_FAILURE="$WORK_DIR/failure.json"
STAGED_FAILURE=""
cleanup() {
  if [[ -n "$STAGED_FAILURE" && -e "$STAGED_FAILURE" ]]; then
    rm -f -- "$STAGED_FAILURE"
  fi
  rm -rf -- "$WORK_DIR"
}
trap cleanup EXIT

HASH_ARGS=(
  --expected-release-manifest-sha256 "$EXPECTED_RELEASE_MANIFEST_SHA256"
  --expected-protocol-config-sha256 "$EXPECTED_PROTOCOL_CONFIG_SHA256"
  --expected-eligibility-overlay-sha256 "$EXPECTED_ELIGIBILITY_OVERLAY_SHA256"
  --expected-matched-population-sha256 "$EXPECTED_MATCHED_POPULATION_SHA256"
  --expected-scientific-population-sha256 "$EXPECTED_SCIENTIFIC_POPULATION_SHA256"
  --expected-protocol-module-sha256 "$EXPECTED_PROTOCOL_MODULE_SHA256"
  --expected-validation-runner-sha256 "$EXPECTED_VALIDATION_RUNNER_SHA256"
  --expected-result-contract-sha256 "$EXPECTED_RESULT_CONTRACT_SHA256"
  --expected-slurm-wrapper-sha256 "$ACTUAL_SLURM_WRAPPER_SHA256"
)

cd "$PROJECT_ROOT"
if ! "$PYTHON_BIN" "$RUNNER" \
  --task-index "$SLURM_ARRAY_TASK_ID" \
  --bundle-dir "$LOCAL_BUNDLE" \
  --failure-output "$LOCAL_FAILURE" \
  --output-root "$OUTPUT_ROOT" \
  --release-manifest "$RELEASE_MANIFEST" \
  --protocol-config "$PROTOCOL_CONFIG" \
  --eligibility-overlay "$ELIGIBILITY_OVERLAY" \
  --matched-population "$MATCHED_POPULATION" \
  --slurm-job-id "$SLURM_JOB_ID" \
  --slurm-array-job-id "$SLURM_ARRAY_JOB_ID" \
  --slurm-array-task-id "$SLURM_ARRAY_TASK_ID" \
  "${HASH_ARGS[@]}"; then
  [[ -f "$LOCAL_FAILURE" ]] || { echo "[FAILED] runner produced no failure artifact"; exit 3; }
  mkdir -p "$FAILURE_ROOT"
  STAGED_FAILURE=$(mktemp "$FAILURE_ROOT/.stage1_v2_failure.XXXXXX")
  cp -- "$LOCAL_FAILURE" "$STAGED_FAILURE"
  chmod 0444 "$STAGED_FAILURE"
  ln -- "$STAGED_FAILURE" "$FAILURE_OUTPUT"
  rm -f -- "$STAGED_FAILURE"
  STAGED_FAILURE=""
  echo "[FAILED] failure artifact promoted: $FAILURE_OUTPUT"
  exit 3
fi

"$PYTHON_BIN" "$CONTRACT" promote-result \
  --source-dir "$LOCAL_BUNDLE" \
  --final-dir "$FINAL_DIR" \
  --task-index "$SLURM_ARRAY_TASK_ID" \
  --release-manifest "$RELEASE_MANIFEST" \
  --matched-population "$MATCHED_POPULATION" \
  "${HASH_ARGS[@]}"
echo "[COMPLETE] validated Stage-1 v2 bundle promoted: $FINAL_DIR"
