#!/usr/bin/env bash
#SBATCH --job-name=if1_smoke_npfs2_llama31_v2
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1/unified_pipeline/slurm_logs/interim_f1/%x_%j.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1/unified_pipeline/slurm_logs/interim_f1/%x_%j.err
#SBATCH --partition=oignat_lab
#SBATCH --nodelist=oignat01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

set -euo pipefail
mkdir -p /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1/unified_pipeline/slurm_logs/interim_f1
export INTERIM_F1_MATRIX_SPEC=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1/unified_pipeline/configs/interim_f1/smoke_matrix_v1.json
export INTERIM_F1_CELL_ID=smoke_nepali_fs2_llama31_v2
exec /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1/unified_pipeline/scripts/slurm/interim_f1_run_cell.sh
