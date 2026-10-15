#!/usr/bin/env bash
#SBATCH --job-name=maideup_fs_self_demo_repair_v1
#SBATCH --output=logs/maideup_fs_self_demo_repair_v1_%j.out
#SBATCH --error=logs/maideup_fs_self_demo_repair_v1_%j.err
#SBATCH --account=student
#SBATCH --partition=oignat_lab
#SBATCH --nodelist=oignat01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --no-requeue

set -euo pipefail
PROJECT_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
cd "${PROJECT_ROOT}"
export PYTHONDONTWRITEBYTECODE=1
exec python3 scripts/build_maideup_few_shot_self_demo_repair_v1.py
