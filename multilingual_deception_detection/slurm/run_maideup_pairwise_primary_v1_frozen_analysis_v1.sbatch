#!/usr/bin/env bash
#SBATCH --job-name=pairwise_primary_analysis_v1
#SBATCH --partition=oignat_lab
#SBATCH --account=student
#SBATCH --nodelist=oignat01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_pairwise_primary_v1/primary_analysis_execution_v1/analysis_%j.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_pairwise_primary_v1/primary_analysis_execution_v1/analysis_%j.err
set -euo pipefail
cd /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec /usr/bin/python3 -B scripts/execute_maideup_pairwise_primary_v1_frozen_analysis_v1.py
