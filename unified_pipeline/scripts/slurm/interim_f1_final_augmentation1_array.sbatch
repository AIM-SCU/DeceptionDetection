#!/usr/bin/env bash
#SBATCH --job-name=if1_final_aug1
#SBATCH --output=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1/unified_pipeline/slurm_logs/interim_f1_final_augmentation1/%x_%A_%a.out
#SBATCH --error=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1/unified_pipeline/slurm_logs/interim_f1_final_augmentation1/%x_%A_%a.err
#SBATCH --partition=oignat_lab
#SBATCH --nodelist=oignat01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --array=0-3%3

set -euo pipefail

REPO_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1
PIPELINE_ROOT="$REPO_ROOT/unified_pipeline"
PYTHON_BIN=/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python
REPAIR_CLI="$PIPELINE_ROOT/scripts/run_interim_f1_repair_generation.py"
PARENT_MATRIX="$PIPELINE_ROOT/configs/interim_f1/full_matrix_v2.json"
PARENT_OUTPUT_ROOT="$PIPELINE_ROOT/runs/interim_f1_full_matrix_v2"
REPAIR_MANIFEST_DIR="$PIPELINE_ROOT/configs/interim_f1/repair_v1"
AUGMENTATION_SPEC_DIR="$PIPELINE_ROOT/configs/interim_f1/repair_v1_final_augmentation1"
AUGMENTATION_CONFIG="$AUGMENTATION_SPEC_DIR/augmentation_generation_config.json"
REPAIR_OUTPUT_ROOT="$PIPELINE_ROOT/runs/interim_f1_full_matrix_v2_repair_v1"
LOG_ROOT="$PIPELINE_ROOT/slurm_logs/interim_f1_final_augmentation1"

mkdir -p "$LOG_ROOT"

case "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}" in
  0) CELL_ID=english_qwen3 ;;
  1) CELL_ID=nepali_fs2_llama31 ;;
  2) CELL_ID=nepali_zs_qwen3 ;;
  3) CELL_ID=nepali_fs2_qwen35 ;;
  *)
    echo "Unsupported SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
    ;;
esac

MANIFEST="$REPAIR_MANIFEST_DIR/${CELL_ID}.repair_manifest.json"
AUGMENTATION_SPEC="$AUGMENTATION_SPEC_DIR/${CELL_ID}.augmentation_manifest.json"

if [[ "$CELL_ID" == "english_llama31" ]]; then
  echo "Refusing to augment frozen control cell: $CELL_ID" >&2
  exit 2
fi
if [[ "$REPAIR_OUTPUT_ROOT" == "$PARENT_OUTPUT_ROOT" ]]; then
  echo "Refusing to use parent output root as repair output: $REPAIR_OUTPUT_ROOT" >&2
  exit 2
fi

echo "[$(date)] Starting interim F1 final candidate augmentation cell"
echo "cell_id=$CELL_ID"
echo "manifest=$MANIFEST"
echo "augmentation_spec=$AUGMENTATION_SPEC"
echo "augmentation_config=$AUGMENTATION_CONFIG"
echo "parent_matrix=$PARENT_MATRIX"
echo "parent_output_root=$PARENT_OUTPUT_ROOT"
echo "repair_output_root=$REPAIR_OUTPUT_ROOT"
echo "hostname=$(hostname)"
echo "slurm_job_id=${SLURM_JOB_ID:-}"
echo "slurm_array_job_id=${SLURM_ARRAY_JOB_ID:-}"
echo "slurm_array_task_id=${SLURM_ARRAY_TASK_ID:-}"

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

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "nvidia-smi not available"
fi

for path in \
  "$REPAIR_CLI" \
  "$PARENT_MATRIX" \
  "$MANIFEST" \
  "$AUGMENTATION_SPEC" \
  "$AUGMENTATION_CONFIG" \
  "$PARENT_OUTPUT_ROOT" \
  "$REPAIR_OUTPUT_ROOT" \
  /WAVE/datasets/oignat_lab/QWEN3 \
  /WAVE/datasets/oignat_lab/QWEN3.5_9B \
  /WAVE/datasets/oignat_lab/Meta-Llama-3.1-8B-Instruct; do
  if [[ -e "$path" ]]; then
    echo "exists: $path"
  else
    echo "missing: $path" >&2
    exit 1
  fi
done

echo "augmentation_spec_sha256=$(sha256sum "$AUGMENTATION_SPEC" | awk '{print $1}')"
echo "augmentation_config_sha256=$(sha256sum "$AUGMENTATION_CONFIG" | awk '{print $1}')"

"$PYTHON_BIN" "$REPAIR_CLI" \
  --execute \
  --candidate-augmentation \
  --parent-matrix "$PARENT_MATRIX" \
  --manifest "$MANIFEST" \
  --augmentation-spec "$AUGMENTATION_SPEC" \
  --cell-id "$CELL_ID" \
  --parent-output-root "$PARENT_OUTPUT_ROOT" \
  --repair-output-root "$REPAIR_OUTPUT_ROOT" \
  --augmentation-config "$AUGMENTATION_CONFIG"

echo "[$(date)] Finished interim F1 final candidate augmentation cell"
