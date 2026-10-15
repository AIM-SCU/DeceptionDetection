#!/usr/bin/env bash
#SBATCH --job-name=pairwise_c5_qual
#SBATCH --partition=oignat_lab
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:ada:1
#SBATCH --time=24:00:00
#SBATCH --array=0-7%4
#SBATCH --no-requeue
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/pairwise_c5_%A_%a.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/pairwise_c5_%A_%a.err

set -euo pipefail
cd /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BACKENDS=(qwen35_9b gemma3_12b llama31_8b_instruct ministral_8b aya_expanse_8b command_r7b phi_4 pangea_7b)
case "${CP5_STAGE:?CP5_STAGE must be sweep or qualify}" in sweep|qualify) ;; *) exit 2 ;; esac
exec /WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python -B \
  scripts/run_maideup_pairwise_primary_v1_runtime_qualification.py \
  --stage "${CP5_STAGE}" --backend "${BACKENDS[$SLURM_ARRAY_TASK_ID]}"
