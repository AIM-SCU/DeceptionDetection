#!/usr/bin/env bash
set -euo pipefail
[[ "${MAIDEUP_ATTEMPT_V3_STAGE_A_AUTHORIZED:-}" == YES ]] || { echo "[REFUSED] explicit Stage A authorization required"; exit 2; }
LAUNCHER_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_llm_judge_final_v1/few_shot_production_staged_launcher_v1_2
DEFAULT_PRODUCTION_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_llm_judge_final_v1/few_shot_production_v1_2
if [[ "${MAIDEUP_FAKE_SCHEDULER:-}" == YES ]]; then PRODUCTION_ROOT="${MAIDEUP_PRODUCTION_ROOT_OVERRIDE:?fake output root required}"; else PRODUCTION_ROOT="${DEFAULT_PRODUCTION_ROOT}"; fi
SBATCH_BIN="${SBATCH_BIN:-sbatch}"
RECEIPT="${PRODUCTION_ROOT}/submission/stage_a_jobs.tsv"
test ! -e "${RECEIPT}"
mkdir -p "${PRODUCTION_ROOT}/submission"
STANDARD="${LAUNCHER_ROOT}/slurm/run_production_standard_v1_2.sbatch"
PANGEA="${LAUNCHER_ROOT}/slurm/run_production_pangea_v1_2.sbatch"
job_fsprod_0001=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0001 --export=ALL,SHARD_ID=fsprod_0001 ${STANDARD})
printf '%s\t%s\t%s\n' 'fsprod_0001' "${job_fsprod_0001}" '0' >> "${RECEIPT}"
job_fsprod_0002=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0002 --export=ALL,SHARD_ID=fsprod_0002 ${STANDARD})
printf '%s\t%s\t%s\n' 'fsprod_0002' "${job_fsprod_0002}" '1' >> "${RECEIPT}"
job_fsprod_0003=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0003 --export=ALL,SHARD_ID=fsprod_0003 ${STANDARD})
printf '%s\t%s\t%s\n' 'fsprod_0003' "${job_fsprod_0003}" '2' >> "${RECEIPT}"
job_fsprod_0004=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0004 --export=ALL,SHARD_ID=fsprod_0004 ${STANDARD})
printf '%s\t%s\t%s\n' 'fsprod_0004' "${job_fsprod_0004}" '3' >> "${RECEIPT}"
printf 'Submitted Stage A: 4 lane roots only.\n'
