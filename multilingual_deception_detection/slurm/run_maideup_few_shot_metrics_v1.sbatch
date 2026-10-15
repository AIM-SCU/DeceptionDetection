#!/usr/bin/env bash
#SBATCH --job-name=maideup_fs_metrics_v1
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_llm_judge_final_v1/few_shot_metrics_v1_%j.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_llm_judge_final_v1/few_shot_metrics_v1_%j.err
#SBATCH --account=student
#SBATCH --partition=oignat_lab
#SBATCH --nodelist=oignat01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --no-requeue

set -euo pipefail
cd /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
exec /usr/bin/python3 scripts/compute_maideup_few_shot_metrics_v1.py
