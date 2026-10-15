#!/usr/bin/env bash
#SBATCH --job-name=judge_zs_batch_v2_std
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/judge_zs_batch_v2_std_%A_%a.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/logs/judge_zs_batch_v2_std_%A_%a.err
#SBATCH --account=student
#SBATCH --partition=oignat_lab
#SBATCH --nodelist=oignat01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:ada:1
#SBATCH --time=24:00:00
#SBATCH --array=0-111%4
#SBATCH --no-requeue

set -euo pipefail
BACKENDS=(qwen35_9b gemma3_12b llama31_8b_instruct ministral_8b aya_expanse_8b command_r7b phi_4)
UNIT=$((SLURM_ARRAY_TASK_ID / 8))
export SHARD_ID=$((SLURM_ARRAY_TASK_ID % 8))
export BACKEND="${BACKENDS[$((UNIT / 2))]}"
if (( UNIT % 2 == 0 )); then
  export CONDITION=ZS_BINARY
else
  export CONDITION=ZS_CONFIDENCE
fi
exec /usr/bin/bash /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/slurm/run_maideup_zero_shot_production_batched_v2.sh
