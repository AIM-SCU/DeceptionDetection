#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${INTERIM_F1_MATRIX_SPEC:-}" ]]; then
  echo "INTERIM_F1_MATRIX_SPEC is required" >&2
  exit 2
fi
if [[ -z "${INTERIM_F1_CELL_ID:-}" ]]; then
  echo "INTERIM_F1_CELL_ID is required" >&2
  exit 2
fi

REPO_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection_interim_f1
PIPELINE_ROOT="$REPO_ROOT/unified_pipeline"
PYTHON_BIN=/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python
RUNNER="$PIPELINE_ROOT/scripts/run_interim_f1_cell.py"

echo "[$(date)] Starting interim F1 cell"
echo "cell_id=$INTERIM_F1_CELL_ID"
echo "matrix_spec=$INTERIM_F1_MATRIX_SPEC"
echo "hostname=$(hostname)"
echo "pwd=$REPO_ROOT"
echo "slurm_job_id=${SLURM_JOB_ID:-}"
echo "slurm_job_name=${SLURM_JOB_NAME:-}"

source /WAVE/users2/unix/jchang5/miniconda3/etc/profile.d/conda.sh
conda activate deceptiondetect_qwen35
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
  "$RUNNER" \
  "$PIPELINE_ROOT/scripts/run_unified_primary.py" \
  "$PIPELINE_ROOT/scripts/verify_interim_f1_cell.py" \
  "$INTERIM_F1_MATRIX_SPEC" \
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

"$PYTHON_BIN" "$RUNNER" \
  --matrix-spec "$INTERIM_F1_MATRIX_SPEC" \
  --cell-id "$INTERIM_F1_CELL_ID"

echo "[$(date)] Finished interim F1 cell"
