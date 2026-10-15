#!/usr/bin/env bash
#SBATCH --job-name=pairwise_primary_prod_v1
#SBATCH --partition=oignat_lab
#SBATCH --account=student
#SBATCH --nodelist=oignat01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:ada:1
#SBATCH --time=08:00:00
#SBATCH --array=0-7%4
#SBATCH --no-requeue
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/pairwise_prod_v1_%A_%a.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/pairwise_prod_v1_%A_%a.err
set -euo pipefail
cd /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BACKENDS=(qwen35_9b gemma3_12b llama31_8b_instruct ministral_8b aya_expanse_8b command_r7b phi_4 pangea_7b)
exec /WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python -B \
 scripts/run_maideup_pairwise_primary_v1_production.py --mode PRODUCTION \
 --backend "${BACKENDS[$SLURM_ARRAY_TASK_ID]}" --pass-id "${PAIRWISE_PASS_ID:?pass required}" --resume
