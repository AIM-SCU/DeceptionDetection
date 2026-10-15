#!/usr/bin/env bash
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_llm_judge_final_v1/few_shot_production_staged_launcher_v1_2/slurm/logs/%x_%j.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_llm_judge_final_v1/few_shot_production_staged_launcher_v1_2/slurm/logs/%x_%j.err
#SBATCH --account=student
#SBATCH --partition=oignat_lab
#SBATCH --nodelist=oignat01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:ada:1
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --mem=128G

set -euo pipefail
export RESOURCE_PROFILE=pangea_128G_L40S
exec /usr/bin/bash /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_llm_judge_final_v1/few_shot_production_staged_launcher_v1_2/slurm/run_production_shard_v1_2.sh
