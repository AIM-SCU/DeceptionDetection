#!/bin/bash
#SBATCH --job-name=maideup_det_stage_m2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/maideup_multigen_v2/detector_production_analysis_v1/stage_m2_%j.out
#SBATCH --error=logs/maideup_multigen_v2/detector_production_analysis_v1/stage_m2_%j.err

set -euo pipefail

if [[ "${MAIDEUP_DETECTOR_ANALYSIS_AUTHORIZED:-}" != "YES" ]]; then
  echo "Canonical Stage-M2 analysis is not authorized" >&2
  exit 64
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
unset MAIDEUP_DETECTOR_PRODUCTION_TEST_AUTHORIZED
unset MAIDEUP_DETECTOR_METRICS_AUTHORIZED

cd /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
mkdir -p logs/maideup_multigen_v2/detector_production_analysis_v1

/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python \
  scripts/compute_maideup_detector_analysis_v1.py canonical \
  --execution-id maideup-detector-prod-v1-20260908T195121Z-fccfd8e24292466b8d9417dc6439cc06 \
  --metric-root data/evaluation/maideup_multigen_v2/detector_production_metrics_v1 \
  --prediction-root data/evaluation/maideup_multigen_v2/detector_production_predictions_v1 \
  --output-root data/evaluation/maideup_multigen_v2/detector_production_analysis_v1
