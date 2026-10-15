#!/bin/bash
#SBATCH --job-name=maideup_det_a1_source
#SBATCH --partition=oignat_lab
#SBATCH --array=0-79%8
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/maideup_multigen_v2/detector_production_v1/a1_%A_%a.out
#SBATCH --error=logs/maideup_multigen_v2/detector_production_v1/a1_%A_%a.err

set -euo pipefail

if [[ "${MAIDEUP_DETECTOR_PHASE_A_AUTHORIZED:-}" != "YES" ]]; then
  echo "Phase A is not authorized" >&2
  exit 64
fi
: "${MAIDEUP_DETECTOR_EXECUTION_ID:?set MAIDEUP_DETECTOR_EXECUTION_ID}"
: "${SLURM_ARRAY_TASK_ID:?missing Slurm array task ID}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

cd /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python \
  scripts/run_maideup_detector_production_v1.py fit-source \
  --task-index "${SLURM_ARRAY_TASK_ID}" \
  --execution-id "${MAIDEUP_DETECTOR_EXECUTION_ID}"
