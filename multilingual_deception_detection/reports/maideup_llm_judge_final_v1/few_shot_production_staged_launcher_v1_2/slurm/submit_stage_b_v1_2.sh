#!/usr/bin/env bash
set -euo pipefail
[[ "${MAIDEUP_ATTEMPT_V3_STAGE_B_AUTHORIZED:-}" == YES ]] || { echo "[REFUSED] explicit Stage B authorization required"; exit 2; }
LAUNCHER_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_llm_judge_final_v1/few_shot_production_staged_launcher_v1_2
DEFAULT_PRODUCTION_ROOT=/WAVE/projects2/oignat_lab/Jeromy/DeceptionDetection/multilingual_deception_detection/reports/maideup_llm_judge_final_v1/few_shot_production_v1_2
if [[ "${MAIDEUP_FAKE_SCHEDULER:-}" == YES ]]; then PRODUCTION_ROOT="${MAIDEUP_PRODUCTION_ROOT_OVERRIDE:?fake output root required}"; else PRODUCTION_ROOT="${DEFAULT_PRODUCTION_ROOT}"; fi
SBATCH_BIN="${SBATCH_BIN:-sbatch}"
STAGE_A_RECEIPT="${PRODUCTION_ROOT}/submission/stage_a_jobs.tsv"
GATE_REPORT="${MAIDEUP_STAGE_GATE_REPORT_OVERRIDE:-${PRODUCTION_ROOT}/submission/stage_a_gate.json}"
STAGE_B_RECEIPT="${PRODUCTION_ROOT}/submission/stage_b_jobs.tsv"
test -s "${STAGE_A_RECEIPT}"
test ! -e "${STAGE_B_RECEIPT}"
"/WAVE/users2/unix/jchang5/miniconda3/envs/deceptiondetect_qwen35/bin/python" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["status"] == "PASS" and r["roots_passed"] == 4 and r["stage_b_jobs"] == 102' "${GATE_REPORT}"
STANDARD="${LAUNCHER_ROOT}/slurm/run_production_standard_v1_2.sbatch"
PANGEA="${LAUNCHER_ROOT}/slurm/run_production_pangea_v1_2.sbatch"
job_fsprod_0001=$(awk -F '\t' '$1=="fsprod_0001" {print $2}' "${STAGE_A_RECEIPT}")
test -n "${job_fsprod_0001}"
job_fsprod_0005=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0005 --dependency=afterany:${job_fsprod_0001} --export=ALL,SHARD_ID=fsprod_0005 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0005' "${job_fsprod_0005}" '0' "${job_fsprod_0001}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0051=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0051 --dependency=afterany:${job_fsprod_0005} --export=ALL,SHARD_ID=fsprod_0051 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0051' "${job_fsprod_0051}" '0' "${job_fsprod_0005}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0083=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0083 --dependency=afterany:${job_fsprod_0051} --export=ALL,SHARD_ID=fsprod_0083 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0083' "${job_fsprod_0083}" '0' "${job_fsprod_0051}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0085=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0085 --dependency=afterany:${job_fsprod_0083} --export=ALL,SHARD_ID=fsprod_0085 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0085' "${job_fsprod_0085}" '0' "${job_fsprod_0083}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0096=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0096 --dependency=afterany:${job_fsprod_0085} --export=ALL,SHARD_ID=fsprod_0096 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0096' "${job_fsprod_0096}" '0' "${job_fsprod_0085}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0099=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0099 --dependency=afterany:${job_fsprod_0096} --export=ALL,SHARD_ID=fsprod_0099 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0099' "${job_fsprod_0099}" '0' "${job_fsprod_0096}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0103=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0103 --dependency=afterany:${job_fsprod_0099} --export=ALL,SHARD_ID=fsprod_0103 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0103' "${job_fsprod_0103}" '0' "${job_fsprod_0099}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0016=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0016 --dependency=afterany:${job_fsprod_0103} --export=ALL,SHARD_ID=fsprod_0016 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0016' "${job_fsprod_0016}" '0' "${job_fsprod_0103}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0011=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0011 --dependency=afterany:${job_fsprod_0016} --export=ALL,SHARD_ID=fsprod_0011 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0011' "${job_fsprod_0011}" '0' "${job_fsprod_0016}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0036=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0036 --dependency=afterany:${job_fsprod_0011} --export=ALL,SHARD_ID=fsprod_0036 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0036' "${job_fsprod_0036}" '0' "${job_fsprod_0011}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0038=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0038 --dependency=afterany:${job_fsprod_0036} --export=ALL,SHARD_ID=fsprod_0038 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0038' "${job_fsprod_0038}" '0' "${job_fsprod_0036}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0042=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0042 --dependency=afterany:${job_fsprod_0038} --export=ALL,SHARD_ID=fsprod_0042 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0042' "${job_fsprod_0042}" '0' "${job_fsprod_0038}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0093=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0093 --dependency=afterany:${job_fsprod_0042} --export=ALL,SHARD_ID=fsprod_0093 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0093' "${job_fsprod_0093}" '0' "${job_fsprod_0042}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0021=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0021 --dependency=afterany:${job_fsprod_0093} --export=ALL,SHARD_ID=fsprod_0021 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0021' "${job_fsprod_0021}" '0' "${job_fsprod_0093}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0057=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0057 --dependency=afterany:${job_fsprod_0021} --export=ALL,SHARD_ID=fsprod_0057 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0057' "${job_fsprod_0057}" '0' "${job_fsprod_0021}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0026=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0026 --dependency=afterany:${job_fsprod_0057} --export=ALL,SHARD_ID=fsprod_0026 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0026' "${job_fsprod_0026}" '0' "${job_fsprod_0057}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0030=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0030 --dependency=afterany:${job_fsprod_0026} --export=ALL,SHARD_ID=fsprod_0030 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0030' "${job_fsprod_0030}" '0' "${job_fsprod_0026}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0075=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0075 --dependency=afterany:${job_fsprod_0030} --export=ALL,SHARD_ID=fsprod_0075 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0075' "${job_fsprod_0075}" '0' "${job_fsprod_0030}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0079=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0079 --dependency=afterany:${job_fsprod_0075} --export=ALL,SHARD_ID=fsprod_0079 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0079' "${job_fsprod_0079}" '0' "${job_fsprod_0075}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0068=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0068 --dependency=afterany:${job_fsprod_0079} --export=ALL,SHARD_ID=fsprod_0068 ${PANGEA})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0068' "${job_fsprod_0068}" '0' "${job_fsprod_0079}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0069=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0069 --dependency=afterany:${job_fsprod_0068} --export=ALL,SHARD_ID=fsprod_0069 ${PANGEA})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0069' "${job_fsprod_0069}" '0' "${job_fsprod_0068}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0061=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0061 --dependency=afterany:${job_fsprod_0069} --export=ALL,SHARD_ID=fsprod_0061 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0061' "${job_fsprod_0061}" '0' "${job_fsprod_0069}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0033=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0033 --dependency=afterany:${job_fsprod_0061} --export=ALL,SHARD_ID=fsprod_0033 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0033' "${job_fsprod_0033}" '0' "${job_fsprod_0061}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0081=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0081 --dependency=afterany:${job_fsprod_0033} --export=ALL,SHARD_ID=fsprod_0081 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0081' "${job_fsprod_0081}" '0' "${job_fsprod_0033}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0000=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0000 --dependency=afterany:${job_fsprod_0081} --export=ALL,SHARD_ID=fsprod_0000 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0000' "${job_fsprod_0000}" '0' "${job_fsprod_0081}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0002=$(awk -F '\t' '$1=="fsprod_0002" {print $2}' "${STAGE_A_RECEIPT}")
test -n "${job_fsprod_0002}"
job_fsprod_0065=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0065 --dependency=afterany:${job_fsprod_0002} --export=ALL,SHARD_ID=fsprod_0065 ${PANGEA})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0065' "${job_fsprod_0065}" '1' "${job_fsprod_0002}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0049=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0049 --dependency=afterany:${job_fsprod_0065} --export=ALL,SHARD_ID=fsprod_0049 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0049' "${job_fsprod_0049}" '1' "${job_fsprod_0065}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0053=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0053 --dependency=afterany:${job_fsprod_0049} --export=ALL,SHARD_ID=fsprod_0053 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0053' "${job_fsprod_0053}" '1' "${job_fsprod_0049}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0087=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0087 --dependency=afterany:${job_fsprod_0053} --export=ALL,SHARD_ID=fsprod_0087 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0087' "${job_fsprod_0087}" '1' "${job_fsprod_0053}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0098=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0098 --dependency=afterany:${job_fsprod_0087} --export=ALL,SHARD_ID=fsprod_0098 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0098' "${job_fsprod_0098}" '1' "${job_fsprod_0087}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0102=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0102 --dependency=afterany:${job_fsprod_0098} --export=ALL,SHARD_ID=fsprod_0102 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0102' "${job_fsprod_0102}" '1' "${job_fsprod_0098}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0014=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0014 --dependency=afterany:${job_fsprod_0102} --export=ALL,SHARD_ID=fsprod_0014 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0014' "${job_fsprod_0014}" '1' "${job_fsprod_0102}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0015=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0015 --dependency=afterany:${job_fsprod_0014} --export=ALL,SHARD_ID=fsprod_0015 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0015' "${job_fsprod_0015}" '1' "${job_fsprod_0014}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0008=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0008 --dependency=afterany:${job_fsprod_0015} --export=ALL,SHARD_ID=fsprod_0008 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0008' "${job_fsprod_0008}" '1' "${job_fsprod_0015}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0012=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0012 --dependency=afterany:${job_fsprod_0008} --export=ALL,SHARD_ID=fsprod_0012 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0012' "${job_fsprod_0012}" '1' "${job_fsprod_0008}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0039=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0039 --dependency=afterany:${job_fsprod_0012} --export=ALL,SHARD_ID=fsprod_0039 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0039' "${job_fsprod_0039}" '1' "${job_fsprod_0012}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0090=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0090 --dependency=afterany:${job_fsprod_0039} --export=ALL,SHARD_ID=fsprod_0090 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0090' "${job_fsprod_0090}" '1' "${job_fsprod_0039}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0018=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0018 --dependency=afterany:${job_fsprod_0090} --export=ALL,SHARD_ID=fsprod_0018 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0018' "${job_fsprod_0018}" '1' "${job_fsprod_0090}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0022=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0022 --dependency=afterany:${job_fsprod_0018} --export=ALL,SHARD_ID=fsprod_0022 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0022' "${job_fsprod_0022}" '1' "${job_fsprod_0018}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0024=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0024 --dependency=afterany:${job_fsprod_0022} --export=ALL,SHARD_ID=fsprod_0024 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0024' "${job_fsprod_0024}" '1' "${job_fsprod_0022}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0027=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0027 --dependency=afterany:${job_fsprod_0024} --export=ALL,SHARD_ID=fsprod_0027 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0027' "${job_fsprod_0027}" '1' "${job_fsprod_0024}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0031=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0031 --dependency=afterany:${job_fsprod_0027} --export=ALL,SHARD_ID=fsprod_0031 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0031' "${job_fsprod_0031}" '1' "${job_fsprod_0027}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0076=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0076 --dependency=afterany:${job_fsprod_0031} --export=ALL,SHARD_ID=fsprod_0076 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0076' "${job_fsprod_0076}" '1' "${job_fsprod_0031}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0023=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0023 --dependency=afterany:${job_fsprod_0076} --export=ALL,SHARD_ID=fsprod_0023 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0023' "${job_fsprod_0023}" '1' "${job_fsprod_0076}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0045=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0045 --dependency=afterany:${job_fsprod_0023} --export=ALL,SHARD_ID=fsprod_0045 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0045' "${job_fsprod_0045}" '1' "${job_fsprod_0023}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0071=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0071 --dependency=afterany:${job_fsprod_0045} --export=ALL,SHARD_ID=fsprod_0071 ${PANGEA})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0071' "${job_fsprod_0071}" '1' "${job_fsprod_0045}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0032=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0032 --dependency=afterany:${job_fsprod_0071} --export=ALL,SHARD_ID=fsprod_0032 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0032' "${job_fsprod_0032}" '1' "${job_fsprod_0071}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0034=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0034 --dependency=afterany:${job_fsprod_0032} --export=ALL,SHARD_ID=fsprod_0034 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0034' "${job_fsprod_0034}" '1' "${job_fsprod_0032}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0059=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0059 --dependency=afterany:${job_fsprod_0034} --export=ALL,SHARD_ID=fsprod_0059 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0059' "${job_fsprod_0059}" '1' "${job_fsprod_0034}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0067=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0067 --dependency=afterany:${job_fsprod_0059} --export=ALL,SHARD_ID=fsprod_0067 ${PANGEA})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0067' "${job_fsprod_0067}" '1' "${job_fsprod_0059}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0043=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0043 --dependency=afterany:${job_fsprod_0067} --export=ALL,SHARD_ID=fsprod_0043 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0043' "${job_fsprod_0043}" '1' "${job_fsprod_0067}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0003=$(awk -F '\t' '$1=="fsprod_0003" {print $2}' "${STAGE_A_RECEIPT}")
test -n "${job_fsprod_0003}"
job_fsprod_0066=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0066 --dependency=afterany:${job_fsprod_0003} --export=ALL,SHARD_ID=fsprod_0066 ${PANGEA})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0066' "${job_fsprod_0066}" '2' "${job_fsprod_0003}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0050=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0050 --dependency=afterany:${job_fsprod_0066} --export=ALL,SHARD_ID=fsprod_0050 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0050' "${job_fsprod_0050}" '2' "${job_fsprod_0066}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0082=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0082 --dependency=afterany:${job_fsprod_0050} --export=ALL,SHARD_ID=fsprod_0082 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0082' "${job_fsprod_0082}" '2' "${job_fsprod_0050}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0084=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0084 --dependency=afterany:${job_fsprod_0082} --export=ALL,SHARD_ID=fsprod_0084 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0084' "${job_fsprod_0084}" '2' "${job_fsprod_0082}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0088=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0088 --dependency=afterany:${job_fsprod_0084} --export=ALL,SHARD_ID=fsprod_0088 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0088' "${job_fsprod_0088}" '2' "${job_fsprod_0084}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0100=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0100 --dependency=afterany:${job_fsprod_0088} --export=ALL,SHARD_ID=fsprod_0100 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0100' "${job_fsprod_0100}" '2' "${job_fsprod_0088}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0104=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0104 --dependency=afterany:${job_fsprod_0100} --export=ALL,SHARD_ID=fsprod_0104 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0104' "${job_fsprod_0104}" '2' "${job_fsprod_0100}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0006=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0006 --dependency=afterany:${job_fsprod_0104} --export=ALL,SHARD_ID=fsprod_0006 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0006' "${job_fsprod_0006}" '2' "${job_fsprod_0104}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0009=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0009 --dependency=afterany:${job_fsprod_0006} --export=ALL,SHARD_ID=fsprod_0009 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0009' "${job_fsprod_0009}" '2' "${job_fsprod_0006}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0017=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0017 --dependency=afterany:${job_fsprod_0009} --export=ALL,SHARD_ID=fsprod_0017 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0017' "${job_fsprod_0017}" '2' "${job_fsprod_0009}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0040=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0040 --dependency=afterany:${job_fsprod_0017} --export=ALL,SHARD_ID=fsprod_0040 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0040' "${job_fsprod_0040}" '2' "${job_fsprod_0017}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0091=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0091 --dependency=afterany:${job_fsprod_0040} --export=ALL,SHARD_ID=fsprod_0091 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0091' "${job_fsprod_0091}" '2' "${job_fsprod_0040}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0019=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0019 --dependency=afterany:${job_fsprod_0091} --export=ALL,SHARD_ID=fsprod_0019 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0019' "${job_fsprod_0019}" '2' "${job_fsprod_0091}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0055=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0055 --dependency=afterany:${job_fsprod_0019} --export=ALL,SHARD_ID=fsprod_0055 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0055' "${job_fsprod_0055}" '2' "${job_fsprod_0019}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0058=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0058 --dependency=afterany:${job_fsprod_0055} --export=ALL,SHARD_ID=fsprod_0058 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0058' "${job_fsprod_0058}" '2' "${job_fsprod_0055}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0028=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0028 --dependency=afterany:${job_fsprod_0058} --export=ALL,SHARD_ID=fsprod_0028 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0028' "${job_fsprod_0028}" '2' "${job_fsprod_0058}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0089=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0089 --dependency=afterany:${job_fsprod_0028} --export=ALL,SHARD_ID=fsprod_0089 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0089' "${job_fsprod_0089}" '2' "${job_fsprod_0028}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0074=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0074 --dependency=afterany:${job_fsprod_0089} --export=ALL,SHARD_ID=fsprod_0074 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0074' "${job_fsprod_0074}" '2' "${job_fsprod_0089}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0078=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0078 --dependency=afterany:${job_fsprod_0074} --export=ALL,SHARD_ID=fsprod_0078 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0078' "${job_fsprod_0078}" '2' "${job_fsprod_0074}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0046=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0046 --dependency=afterany:${job_fsprod_0078} --export=ALL,SHARD_ID=fsprod_0046 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0046' "${job_fsprod_0046}" '2' "${job_fsprod_0078}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0060=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0060 --dependency=afterany:${job_fsprod_0046} --export=ALL,SHARD_ID=fsprod_0060 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0060' "${job_fsprod_0060}" '2' "${job_fsprod_0046}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0063=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0063 --dependency=afterany:${job_fsprod_0060} --export=ALL,SHARD_ID=fsprod_0063 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0063' "${job_fsprod_0063}" '2' "${job_fsprod_0060}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0095=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0095 --dependency=afterany:${job_fsprod_0063} --export=ALL,SHARD_ID=fsprod_0095 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0095' "${job_fsprod_0095}" '2' "${job_fsprod_0063}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0080=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0080 --dependency=afterany:${job_fsprod_0095} --export=ALL,SHARD_ID=fsprod_0080 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0080' "${job_fsprod_0080}" '2' "${job_fsprod_0095}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0054=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0054 --dependency=afterany:${job_fsprod_0080} --export=ALL,SHARD_ID=fsprod_0054 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0054' "${job_fsprod_0054}" '2' "${job_fsprod_0080}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0004=$(awk -F '\t' '$1=="fsprod_0004" {print $2}' "${STAGE_A_RECEIPT}")
test -n "${job_fsprod_0004}"
job_fsprod_0072=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0072 --dependency=afterany:${job_fsprod_0004} --export=ALL,SHARD_ID=fsprod_0072 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0072' "${job_fsprod_0072}" '3' "${job_fsprod_0004}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0048=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0048 --dependency=afterany:${job_fsprod_0072} --export=ALL,SHARD_ID=fsprod_0048 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0048' "${job_fsprod_0048}" '3' "${job_fsprod_0072}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0052=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0052 --dependency=afterany:${job_fsprod_0048} --export=ALL,SHARD_ID=fsprod_0052 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0052' "${job_fsprod_0052}" '3' "${job_fsprod_0048}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0086=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0086 --dependency=afterany:${job_fsprod_0052} --export=ALL,SHARD_ID=fsprod_0086 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0086' "${job_fsprod_0086}" '3' "${job_fsprod_0052}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0097=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0097 --dependency=afterany:${job_fsprod_0086} --export=ALL,SHARD_ID=fsprod_0097 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0097' "${job_fsprod_0097}" '3' "${job_fsprod_0086}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0101=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0101 --dependency=afterany:${job_fsprod_0097} --export=ALL,SHARD_ID=fsprod_0101 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0101' "${job_fsprod_0101}" '3' "${job_fsprod_0097}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0105=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0105 --dependency=afterany:${job_fsprod_0101} --export=ALL,SHARD_ID=fsprod_0105 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0105' "${job_fsprod_0105}" '3' "${job_fsprod_0101}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0007=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0007 --dependency=afterany:${job_fsprod_0105} --export=ALL,SHARD_ID=fsprod_0007 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0007' "${job_fsprod_0007}" '3' "${job_fsprod_0105}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0010=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0010 --dependency=afterany:${job_fsprod_0007} --export=ALL,SHARD_ID=fsprod_0010 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0010' "${job_fsprod_0010}" '3' "${job_fsprod_0007}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0035=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0035 --dependency=afterany:${job_fsprod_0010} --export=ALL,SHARD_ID=fsprod_0035 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0035' "${job_fsprod_0035}" '3' "${job_fsprod_0010}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0037=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0037 --dependency=afterany:${job_fsprod_0035} --export=ALL,SHARD_ID=fsprod_0037 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0037' "${job_fsprod_0037}" '3' "${job_fsprod_0035}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0041=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0041 --dependency=afterany:${job_fsprod_0037} --export=ALL,SHARD_ID=fsprod_0041 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0041' "${job_fsprod_0041}" '3' "${job_fsprod_0037}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0092=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0092 --dependency=afterany:${job_fsprod_0041} --export=ALL,SHARD_ID=fsprod_0092 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0092' "${job_fsprod_0092}" '3' "${job_fsprod_0041}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0020=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0020 --dependency=afterany:${job_fsprod_0092} --export=ALL,SHARD_ID=fsprod_0020 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0020' "${job_fsprod_0020}" '3' "${job_fsprod_0092}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0056=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0056 --dependency=afterany:${job_fsprod_0020} --export=ALL,SHARD_ID=fsprod_0056 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0056' "${job_fsprod_0056}" '3' "${job_fsprod_0020}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0025=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0025 --dependency=afterany:${job_fsprod_0056} --export=ALL,SHARD_ID=fsprod_0025 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0025' "${job_fsprod_0025}" '3' "${job_fsprod_0056}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0029=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0029 --dependency=afterany:${job_fsprod_0025} --export=ALL,SHARD_ID=fsprod_0029 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0029' "${job_fsprod_0029}" '3' "${job_fsprod_0025}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0073=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0073 --dependency=afterany:${job_fsprod_0029} --export=ALL,SHARD_ID=fsprod_0073 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0073' "${job_fsprod_0073}" '3' "${job_fsprod_0029}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0077=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0077 --dependency=afterany:${job_fsprod_0073} --export=ALL,SHARD_ID=fsprod_0077 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0077' "${job_fsprod_0077}" '3' "${job_fsprod_0073}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0044=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0044 --dependency=afterany:${job_fsprod_0077} --export=ALL,SHARD_ID=fsprod_0044 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0044' "${job_fsprod_0044}" '3' "${job_fsprod_0077}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0070=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0070 --dependency=afterany:${job_fsprod_0044} --export=ALL,SHARD_ID=fsprod_0070 ${PANGEA})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0070' "${job_fsprod_0070}" '3' "${job_fsprod_0044}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0062=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0062 --dependency=afterany:${job_fsprod_0070} --export=ALL,SHARD_ID=fsprod_0062 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0062' "${job_fsprod_0062}" '3' "${job_fsprod_0070}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0094=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0094 --dependency=afterany:${job_fsprod_0062} --export=ALL,SHARD_ID=fsprod_0094 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0094' "${job_fsprod_0094}" '3' "${job_fsprod_0062}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0047=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0047 --dependency=afterany:${job_fsprod_0094} --export=ALL,SHARD_ID=fsprod_0047 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0047' "${job_fsprod_0047}" '3' "${job_fsprod_0094}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0013=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0013 --dependency=afterany:${job_fsprod_0047} --export=ALL,SHARD_ID=fsprod_0013 ${STANDARD})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0013' "${job_fsprod_0013}" '3' "${job_fsprod_0047}" >> "${STAGE_B_RECEIPT}"
job_fsprod_0064=$("${SBATCH_BIN}" --parsable --job-name=fsv3_fsprod_0064 --dependency=afterany:${job_fsprod_0013} --export=ALL,SHARD_ID=fsprod_0064 ${PANGEA})
printf '%s\t%s\t%s\t%s\n' 'fsprod_0064' "${job_fsprod_0064}" '3' "${job_fsprod_0013}" >> "${STAGE_B_RECEIPT}"
printf 'Submitted Stage B: 102 dependent jobs after gate and explicit authorization.\n'
