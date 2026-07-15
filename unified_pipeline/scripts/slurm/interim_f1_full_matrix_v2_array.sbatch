#!/usr/bin/env bash
#SBATCH --job-name=if1_full_v2
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1/unified_pipeline/slurm_logs/interim_f1_full_matrix_v2/%x_%A_%a.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1/unified_pipeline/slurm_logs/interim_f1_full_matrix_v2/%x_%A_%a.err
#SBATCH --partition=oignat_lab
#SBATCH --nodelist=oignat01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00
#SBATCH --array=0-8%3

set -euo pipefail

REPO_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1
LOG_ROOT="$REPO_ROOT/unified_pipeline/slurm_logs/interim_f1_full_matrix_v2"
mkdir -p "$LOG_ROOT"

export INTERIM_F1_MATRIX_SPEC="$REPO_ROOT/unified_pipeline/configs/interim_f1/full_matrix_v2.json"

case "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}" in
  0) export INTERIM_F1_CELL_ID=english_llama31 ;;
  1) export INTERIM_F1_CELL_ID=english_qwen3 ;;
  2) export INTERIM_F1_CELL_ID=english_qwen35 ;;
  3) export INTERIM_F1_CELL_ID=nepali_fs2_llama31 ;;
  4) export INTERIM_F1_CELL_ID=nepali_fs2_qwen3 ;;
  5) export INTERIM_F1_CELL_ID=nepali_fs2_qwen35 ;;
  6) export INTERIM_F1_CELL_ID=nepali_zs_llama31 ;;
  7) export INTERIM_F1_CELL_ID=nepali_zs_qwen3 ;;
  8) export INTERIM_F1_CELL_ID=nepali_zs_qwen35 ;;
  *)
    echo "Unsupported SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
    ;;
esac

exec "$REPO_ROOT/unified_pipeline/scripts/slurm/interim_f1_run_cell.sh"
