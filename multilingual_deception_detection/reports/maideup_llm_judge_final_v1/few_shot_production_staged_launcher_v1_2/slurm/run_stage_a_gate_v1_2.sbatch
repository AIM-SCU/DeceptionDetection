#!/usr/bin/env bash
#SBATCH --job-name=fsv3_stage_a_gate
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_llm_judge_final_v1/few_shot_production_staged_launcher_v1_2/slurm/logs/%x_%j.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_llm_judge_final_v1/few_shot_production_staged_launcher_v1_2/slurm/logs/%x_%j.err
#SBATCH --account=student
#SBATCH --partition=oignat_lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --no-requeue

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd /WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
exec /WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python scripts/audit_maideup_few_shot_stage_a_gate_v1_2.py
