#!/usr/bin/env bash
# Prepared targeted repair production launcher. Do not submit without explicit authorization.
#SBATCH --job-name=maideup_fs_repair_lane
#SBATCH --output=logs/maideup_fs_repair_lane_%A_%a.out
#SBATCH --error=logs/maideup_fs_repair_lane_%A_%a.err
#SBATCH --account=student
#SBATCH --partition=oignat_lab
#SBATCH --nodelist=oignat01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:ada:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue

set -euo pipefail
PROJECT_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection
PYTHON=/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python
SCOPE="${1:?stage_a or full scope required}"
test "${SCOPE}" = stage_a -o "${SCOPE}" = full
test "${REPAIR_PRODUCTION_AUTHORIZED:-NO}" = YES
test "${SLURM_ARRAY_TASK_COUNT:-0}" = 3
test "${SLURM_ARRAY_TASK_ID}" -ge 1
export REPAIR_SCOPE="${SCOPE}"
cd "${PROJECT_ROOT}"
mapfile -t SHARDS < <("${PYTHON}" -c 'import json,sys; p=json.load(open("reports/maideup_llm_judge_final_v1/few_shot_self_demo_repair_v1/targeted_production_plan.json")); lane=p["lane_structure"][int(sys.argv[1])]; print("\n".join(lane["shards_in_order"]))' "${SLURM_ARRAY_TASK_ID}")
for SHARD_ID in "${SHARDS[@]}"; do
  export SHARD_ID
  BACKEND=$("${PYTHON}" -c 'import json,sys; rows=[json.loads(x) for x in open("reports/maideup_llm_judge_final_v1/few_shot_self_demo_repair_v1/targeted_production_shards.jsonl")]; print(next(x["judge_backend"] for x in rows if x["shard_id"]==sys.argv[1]))' "${SHARD_ID}")
  if test "${BACKEND}" = pangea_7b; then export RESOURCE_PROFILE=pangea_128G_L40S; else export RESOURCE_PROFILE=standard_64G_L40S; fi
  /usr/bin/bash slurm/run_maideup_few_shot_self_demo_repair_v1.sh
done
