#!/usr/bin/env bash
# Prepared only; this task does not authorize Stage 3.
#SBATCH --job-name=maideup_det_val_s3_v2
#SBATCH --partition=oignat_lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-239%8
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/maideup_multigen_v2/detector_validation_stage3_v2_%A_%a.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/maideup_multigen_v2/detector_validation_stage3_v2_%A_%a.err
set -euo pipefail

[[ "${MAIDEUP_VALIDATION_STAGE3_V2_AUTHORIZED:-}" == "YES" ]] || { echo "[REFUSED] Stage 3 is not authorized"; exit 2; }
ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
PYTHON=/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python
PROTOCOL="$ROOT/configs/maideup_detector_validation_protocol_v2.json"
RELEASE="$ROOT/data/releases/maideup_multigen_v2_final_v1/maideup_multigen_v2_final_release_manifest_v1.json"
ELIGIBILITY="$ROOT/data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_eligibility_overlay_v1.jsonl"
MATCHED="$ROOT/data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_matched_population_v1.jsonl"
STAGE1_ROOT="$ROOT/data/evaluation/maideup_multigen_v2/detector_validation_stage1_v2"
FREEZE="$STAGE1_ROOT/reconciliation/lowercase_freeze_v2.json"
LR_C_FREEZE="$ROOT/data/evaluation/maideup_multigen_v2/detector_validation_stage2_lr_c_v2/reconciliation/lr_c_freeze_v2.json"
OUTPUT_ROOT="$ROOT/data/evaluation/maideup_multigen_v2/detector_validation_stage3_linearsvc_c_v2"
RUNNER="$ROOT/scripts/run_maideup_detector_validation_sensitivity_v2.py"
CONTRACT="$ROOT/scripts/maideup_detector_validation_sensitivity_contract_v2.py"
[[ -f "$FREEZE" ]] || { echo "[REFUSED] explicit lowercase freeze absent"; exit 2; }
[[ -f "$LR_C_FREEZE" ]] || { echo "[REFUSED] explicit LR C freeze absent"; exit 2; }

HASH_ARGS=(
  --expected-release-manifest-sha256 996fbe72068e03ce7e4d1f925d5f8e035bbae99a99bf5d4bd60e1ee4bb381a9b
  --expected-protocol-config-sha256 2df92e34df611bcc2327096053ac3854f8dcdfe70c9666794866f515d3078210
  --expected-eligibility-overlay-sha256 bc45a39745f3430a1b6b9add3cca1faaf3048e8d603b7f75e055a210ddbfdf13
  --expected-matched-population-sha256 c566c25ba57b7080bea0390fe36032da2b0a317ade73ff52a889080f16c906f1
  --expected-scientific-population-sha256 752feee118d842f5068ae078a03302bd1ec9337514fe2c581d9e9b76b863cbfe
  --expected-protocol-module-sha256 25aa0569dbf481f692b9911095cb3fc56888de607c6fb0c4edd606e0566aabf4
  --expected-stage1-runner-sha256 9051491b4707b9d5ff5246e57b6636d0ca1cc77ae63655934f30e08c1cdfb956
  --expected-stage1-contract-sha256 79ca0db39d0ab6a79877578e769d3fe1ece316476ddd35530a1a577c4c5ed7d8
  --expected-stage1-wrapper-sha256 2323b0fd13e2ba5cf5ffe1664d84dbd7eef24081227f6b856aad24364f9587b1
  --expected-sensitivity-runner-sha256 53a396bf79b21433c26baae367331ae8cc219b97c2f2bce3690b9634e44a84c2
  --expected-sensitivity-contract-sha256 5a6732d62ca770773de01877316dacf601f067dceedc14758706e0cf5e5b561c
  --expected-slurm-wrapper-sha256 "$(sha256sum "${BASH_SOURCE[0]}" | awk '{print $1}')"
)

CELL=$(printf 'cell_%03d' "$SLURM_ARRAY_TASK_ID")
FINAL="$OUTPUT_ROOT/$CELL"
[[ ! -e "$FINAL" ]] || { echo "[REFUSED] output exists: $FINAL"; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
WORK=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/maideup_stage3_v2_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.XXXXXX")
trap 'rm -rf -- "$WORK"' EXIT

if ! "$PYTHON" "$RUNNER" --stage 3 --task-index "$SLURM_ARRAY_TASK_ID" --bundle-dir "$WORK/bundle" \
  --failure-output "$WORK/failure.json" --stage1-root "$STAGE1_ROOT" --freeze "$FREEZE" --lr-c-freeze "$LR_C_FREEZE" \
  --protocol "$PROTOCOL" --release-manifest "$RELEASE" --eligibility-overlay "$ELIGIBILITY" \
  --matched-population "$MATCHED" --slurm-job-id "$SLURM_JOB_ID" \
  --slurm-array-job-id "$SLURM_ARRAY_JOB_ID" --slurm-array-task-id "$SLURM_ARRAY_TASK_ID" \
  "${HASH_ARGS[@]}"; then
  mkdir -p "$OUTPUT_ROOT/failures"
  cp -- "$WORK/failure.json" "$OUTPUT_ROOT/failures/${CELL}_${SLURM_JOB_ID}.json"
  exit 3
fi
"$PYTHON" "$CONTRACT" --stage 3 --task-index "$SLURM_ARRAY_TASK_ID" --bundle-dir "$WORK/bundle" \
  --final-dir "$FINAL" --stage1-root "$STAGE1_ROOT" --freeze "$FREEZE" --lr-c-freeze "$LR_C_FREEZE" \
  --release-manifest "$RELEASE" --matched-population "$MATCHED" "${HASH_ARGS[@]}"
