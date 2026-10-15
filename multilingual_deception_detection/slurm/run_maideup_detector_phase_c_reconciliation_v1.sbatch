#!/bin/bash
#SBATCH --job-name=maideup_det_c_reconcile
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/maideup_multigen_v2/detector_production_v1/c_%j.out
#SBATCH --error=logs/maideup_multigen_v2/detector_production_v1/c_%j.err

set -euo pipefail

if [[ "${MAIDEUP_DETECTOR_PHASE_C_AUTHORIZED:-}" != "YES" ]]; then
  echo "Phase C is not authorized" >&2
  exit 64
fi
: "${MAIDEUP_DETECTOR_EXECUTION_ID:?set MAIDEUP_DETECTOR_EXECUTION_ID}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

cd /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python \
  scripts/run_maideup_detector_production_v1.py reconcile-predictions \
  --execution-id "${MAIDEUP_DETECTOR_EXECUTION_ID}"
