#!/usr/bin/env bash
#SBATCH --job-name=if1_single_judge_full_v2
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1/unified_pipeline/slurm_logs/interim_f1_final_single_judge_full_v2/%x_%A_%a.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1/unified_pipeline/slurm_logs/interim_f1_final_single_judge_full_v2/%x_%A_%a.err
#SBATCH --partition=oignat_lab
#SBATCH --nodelist=oignat01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-26%3

set -euo pipefail

REPO_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1
PIPELINE_ROOT="$REPO_ROOT/unified_pipeline"
PYTHON_BIN=/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python
SINGLE_JUDGE_CLI="$PIPELINE_ROOT/scripts/run_interim_f1_final_single_judge.py"
FINAL_ROOT="$PIPELINE_ROOT/runs/interim_f1_final_matrix_v1"
MATRIX="$FINAL_ROOT/final_matrix_v1.json"
OUTPUT_ROOT="$PIPELINE_ROOT/runs/interim_f1_final_single_judge_full_v2"
LOG_ROOT="$PIPELINE_ROOT/slurm_logs/interim_f1_final_single_judge_full_v2"
EXPECTED_MAPPING_HASH=f5f4da52024c1fcd6bd7844e6e1cd4db916bc1c7b15573090e4661a6bc5369f7

mkdir -p "$LOG_ROOT"

case "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}" in
  0) JUDGE_BACKEND=qwen35; CELL_ID=english_llama31 ;;
  1) JUDGE_BACKEND=qwen35; CELL_ID=english_qwen3 ;;
  2) JUDGE_BACKEND=qwen35; CELL_ID=english_qwen35 ;;
  3) JUDGE_BACKEND=qwen35; CELL_ID=nepali_fs2_llama31 ;;
  4) JUDGE_BACKEND=qwen35; CELL_ID=nepali_fs2_qwen3 ;;
  5) JUDGE_BACKEND=qwen35; CELL_ID=nepali_fs2_qwen35 ;;
  6) JUDGE_BACKEND=qwen35; CELL_ID=nepali_zs_llama31 ;;
  7) JUDGE_BACKEND=qwen35; CELL_ID=nepali_zs_qwen3 ;;
  8) JUDGE_BACKEND=qwen35; CELL_ID=nepali_zs_qwen35 ;;
  9) JUDGE_BACKEND=qwen3; CELL_ID=english_llama31 ;;
  10) JUDGE_BACKEND=qwen3; CELL_ID=english_qwen3 ;;
  11) JUDGE_BACKEND=qwen3; CELL_ID=english_qwen35 ;;
  12) JUDGE_BACKEND=qwen3; CELL_ID=nepali_fs2_llama31 ;;
  13) JUDGE_BACKEND=qwen3; CELL_ID=nepali_fs2_qwen3 ;;
  14) JUDGE_BACKEND=qwen3; CELL_ID=nepali_fs2_qwen35 ;;
  15) JUDGE_BACKEND=qwen3; CELL_ID=nepali_zs_llama31 ;;
  16) JUDGE_BACKEND=qwen3; CELL_ID=nepali_zs_qwen3 ;;
  17) JUDGE_BACKEND=qwen3; CELL_ID=nepali_zs_qwen35 ;;
  18) JUDGE_BACKEND=llama31; CELL_ID=english_llama31 ;;
  19) JUDGE_BACKEND=llama31; CELL_ID=english_qwen3 ;;
  20) JUDGE_BACKEND=llama31; CELL_ID=english_qwen35 ;;
  21) JUDGE_BACKEND=llama31; CELL_ID=nepali_fs2_llama31 ;;
  22) JUDGE_BACKEND=llama31; CELL_ID=nepali_fs2_qwen3 ;;
  23) JUDGE_BACKEND=llama31; CELL_ID=nepali_fs2_qwen35 ;;
  24) JUDGE_BACKEND=llama31; CELL_ID=nepali_zs_llama31 ;;
  25) JUDGE_BACKEND=llama31; CELL_ID=nepali_zs_qwen3 ;;
  26) JUDGE_BACKEND=llama31; CELL_ID=nepali_zs_qwen35 ;;
  *)
    echo "Unsupported SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
    ;;
esac

echo "[$(date)] Starting final single-judge full v2"
echo "cell_id=$CELL_ID"
echo "judge_backend=$JUDGE_BACKEND"
echo "final_root=$FINAL_ROOT"
echo "output_root=$OUTPUT_ROOT"
echo "matrix=$MATRIX"
echo "expected_mapping_hash=$EXPECTED_MAPPING_HASH"
echo "hostname=$(hostname)"
echo "slurm_job_id=${SLURM_JOB_ID:-}"
echo "slurm_array_job_id=${SLURM_ARRAY_JOB_ID:-}"
echo "slurm_array_task_id=${SLURM_ARRAY_TASK_ID:-}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-}"

source /WAVE/users2/unix/jchang5/miniconda3/etc/profile.d/conda.sh
conda activate deceptiondetect_qwen35
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PIPELINE_ROOT/src:${PYTHONPATH:-}"

cd "$REPO_ROOT"

echo "git_head=$(git rev-parse HEAD)"
echo "git_branch=$(git branch --show-current)"
echo "git_status_short_begin"
git status --short
echo "git_status_short_end"
echo "python_path=$(command -v python)"
python --version
"$PYTHON_BIN" --version

for path in "$SINGLE_JUDGE_CLI" "$MATRIX" "$FINAL_ROOT/$(
  printf 'interim_f1_%s_final_matrix_v1' "$CELL_ID"
)"; do
  if [[ -e "$path" ]]; then
    echo "exists: $path"
  else
    echo "missing: $path" >&2
    exit 1
  fi
done

"$PYTHON_BIN" "$SINGLE_JUDGE_CLI" \
  --execute \
  --scope full \
  --matrix "$MATRIX" \
  --final-root "$FINAL_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --cell-id "$CELL_ID" \
  --judge-backend "$JUDGE_BACKEND" \
  --expected-mapping-hash "$EXPECTED_MAPPING_HASH"

echo "[$(date)] Finished final single-judge full v2"
