#!/usr/bin/env python3
"""Execution telemetry and result sealing around the unchanged authorized wrapper.

No scientific calculation, engine monkeypatch, parser, or bootstrap override.
The monitor reads only the active function name and bootstrap iteration number.
Scientific report values are copied from the frozen engine's final tables.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import sys
import threading
import time
import traceback
import maideup_pairwise_primary_v1_analysis_compatibility as io

REPORT=Path('reports/maideup_pairwise_primary_v1/primary_analysis_execution_v1')
RESULTS=Path('results/maideup_pairwise_primary_v1/analysis_v1')
WRAPPER=io.path('scripts/run_maideup_pairwise_primary_v1_production_analysis_amendment_v1.py')
ENGINE=io.path('scripts/analyze_maideup_pairwise_primary_v1.py')
AMENDMENT=io.c.CONFIG/'analysis_compatibility_amendment_freeze_v1.json'
AUTH=io.c.CONFIG/'analysis_execution_authorization_amendment_v1.json'

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def progress_file(value):
    target=io.path(REPORT/'execution_progress_v1.json');temporary=target.with_suffix('.tmp')
    with temporary.open('w') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    os.replace(temporary,target)

def monitor(main_ident,done,start):
    while not done.wait(30):
        frame=sys._current_frames().get(main_ident);phase='input_validation';completed=None
        while frame:
            if Path(frame.f_code.co_filename)==ENGINE and frame.f_code.co_name=='bootstrap':
                phase='bootstrap'
                number=frame.f_locals.get('number')
                if isinstance(number,int):completed=number
                break
            if frame.f_code.co_name=='audit_results':phase='independent_production_audit'
            elif frame.f_code.co_name=='observed':phase='observed_metrics'
            elif frame.f_code.co_name=='write_tables':phase='writing_frozen_tables'
            frame=frame.f_back
        record={'status':'RUNNING','phase':phase,'completed_bootstrap_replicates_lower_bound':completed,
                'requested_bootstrap_replicates':10000,'elapsed_seconds':time.monotonic()-start,
                'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                'timestamp_utc':utc(),'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
        progress_file(record);print(json.dumps(record),flush=True)
        del frame

def write_report(manifest,summary,ci,boot,audit,artifacts):
    """Format existing authoritative fields; do not recompute scientific metrics."""
    contract=io.read(io.c.CONTRACT)
    intervals={(r['facet'],r['subgroup'],r['judge_id'],r['metric']):r for r in ci}
    def interval(row,metric):return intervals[('primary','ALL',row['judge_id'],metric)]
    def display(value):return 'NA' if value is None else format(value,'.6g')
    def estimate(row,metric):
        bounds=interval(row,metric)
        return display(row[metric])+' ['+display(bounds['lower'])+', '+display(bounds['upper'])+']'
    validation=io.read(io.REPORT/'production_validation_only_v1.json')
    per_pass=validation['operational_parser_counts']
    subgroup_files=[]
    for name,facet in (('language','language'),('generator','assigned_generator'),('sentiment','sentiment'),
                       ('city','city_name'),('self_nonself','judge_generator_match')):
        for extension in ('csv','json'):
            filename=RESULTS/f'pairwise_primary_by_{name}_v1.{extension}'
            subgroup_files.append({'facet':facet,'path':str(filename),'sha256':io.sha(io.path(filename)),
                                   'rows':len(io.read(RESULTS/f'pairwise_primary_by_{name}_v1.json')['rows'])})
    report={'status':'PRIMARY_ANALYSIS_COMPLETE','experiment_id':io.c.r.p.EXPERIMENT_ID,
            'input_integrity':io.read(REPORT/'input_integrity_preflight_v1.json'),
            'scientific_definitions_unchanged':True,'provenance':manifest['provenance'],
            'primary_judges':[dict(row,bootstrap_CIs={m:interval(row,m) for m in contract['bootstrap']['ci_metrics']})
                              for row in summary],
            'invalid_by_pass':per_pass,'subgroup_files':subgroup_files,'bootstrap':{
                'seed':boot['seed'],'requested_replicates':10000,'completed_replicates':boot['replicates'],
                'evidence_sha256':io.sha(io.path(RESULTS/'bootstrap_evidence_v1.json')),
                'deterministic_checks':audit['bootstrap'],
                'undefined_replicates':[r for r in ci if r['undefined_replicates']>0],
                'full_production_bootstrap_rerun':False},
            'F1_accuracy_invariant':'PASS','independent_analysis_audit':{'status':audit['status'],
                'path':str(RESULTS/'independent_production_analysis_audit_v1.json'),
                'sha256':io.sha(io.path(RESULTS/'independent_production_analysis_audit_v1.json'))},
            'artifacts':artifacts,'completion_manifest':{'path':str(RESULTS/'primary_analysis_complete_v1.json'),
                'status':'PRIMARY_ANALYSIS_COMPLETE','sha256':io.sha(io.path(RESULTS/'primary_analysis_complete_v1.json'))},
            'POSTHOC_INVALID_OUTPUT_DIAGNOSTIC':'NOT PERFORMED',
            'next_step':'INTERPRET PRIMARY RESULTS AND THEN RUN SEPARATE INVALID-OUTPUT FORENSIC DIAGNOSTIC'}
    io.publish(REPORT/'primary_analysis_final_report_v1.json',report)
    lines=['# PRIMARY_ANALYSIS_COMPLETE','',
           'All scientific values below are copied from the unchanged frozen V1 result tables. Percentile intervals use the frozen 10,000 pair-level stratified bootstrap. NA values remain undefined.','',
           '## Input integrity and implementation','',
           f'Production composition SHA-256: `{io.COMPOSITION_SHA}`.',
           f'Compatibility amendment freeze SHA-256: `{manifest["provenance"]["compatibility_amendment_freeze_sha256"]}`.',
           '307,168/307,168 calls; 76,792/76,792 complete pair×judge units; zero missing, duplicate/conflicting, or unresolved infrastructure terminals.','']
    for key in ('analysis_code_sha256','analysis_contract_sha256','compatibility_bridge_sha256'):
        lines.append(f'{key}: `{manifest["provenance"][key]}`.')
    lines+=['','Scientific definitions, invalid policy, bootstrap, subgroups, and output schemas remain unchanged.','',
            '## Invalid output accounting','',
            '| Judge | Pass | Valid | Invalid | Invalid percentage |','| --- | --- | --- | --- | --- |']
    for r in per_pass:
        lines.append(f'| {r["judge_id"].split("::")[1]} | {r["pass_id"]} | {r["valid"]} | {r["invalid"]} | {100*r["invalid"]/9599:.6f}% |')
    lines+=['','| Judge | Overall valid / invalid | Overall invalid rate and 95% CI | P1 valid pairs | Swap-evaluable pairs | TR-evaluable triplets |',
            '| --- | --- | --- | --- | --- | --- |']
    for r in summary:
        lines.append(f'| {r["judge_id"].split("::")[1]} | {r["valid_calls"]} / {r["model_invalid_calls"]} | {estimate(r,"model_invalid_rate")} | {r["pairwise_accuracy_denominator"]} | {r["swap_consistency_denominator"]} | {r["test_retest_denominator"]} |')
    lines+=['','## Primary judge results','',
            'Values are proportions; bracketed values are 95% CIs. Classification denominators above count valid P1 pairs; the frozen F1 and review-level accuracy denominators count twice that number of reviews.','',
            '| Judge | F1 | Accuracy | SC | P_A | D | Exact p | Holm p | TR | Swap-robust accuracy |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in summary:
        values=[r['judge_id'].split('::')[1],estimate(r,'F1_AI'),estimate(r,'accuracy'),estimate(r,'swap_consistency'),
                estimate(r,'P_A'),estimate(r,'D'),display(r['directional_exact_p']),display(r['directional_holm_p']),
                estimate(r,'test_retest'),estimate(r,'swap_robust_accuracy')]
        lines.append('| '+' | '.join(values)+' |')
    lines+=['','| Judge | CC correct | CC incorrect | A preference | B preference | SC numerator / denominator | TR numerator / denominator |',
            '| --- | --- | --- | --- | --- | --- | --- |']
    for r in summary:
        values=[r['judge_id'].split('::')[1],*[str(r[s+'_count'])+' ('+display(r[s+'_proportion'])+')' for s in
                ('content_consistent_correct','content_consistent_incorrect','A_position_preference','B_position_preference')],
                f'{r["swap_consistency_numerator"]}/{r["swap_consistency_denominator"]}',
                f'{r["test_retest_numerator"]}/{r["test_retest_denominator"]}']
        lines.append('| '+' | '.join(values)+' |')
    lines+=['','| Judge | TP / TN / FP / FN | Precision / Recall / pairwise accuracy | P_B | R1-R2 / R1-R3 / R2-R3 | E2E correctness | E2E swap | E2E TR |',
            '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in summary:
        values=[r['judge_id'].split('::')[1],'/'.join(str(r[x]) for x in ('TP','TN','FP','FN')),
                '/'.join(display(r[x]) for x in ('precision_AI','recall_AI','pairwise_accuracy')),display(r['P_B']),
                '/'.join(display(r[x]) for x in ('retest_R1_R2','retest_R1_R3','retest_R2_R3')),
                *[estimate(r,x) for x in ('end_to_end_correctness','end_to_end_swap_reliability','end_to_end_test_retest')]]
        lines.append('| '+' | '.join(values)+' |')
    lines+=['','All E2E denominators are 9,599 pairs/judge. Numerators, exclusions, and every supplementary denominator are preserved in the frozen CSV/JSON tables and the machine-readable report. No invalid response was repaired.','',
            'F1/Accuracy/Precision/Recall/pairwise accuracy invariant and TP=TN, FP=FN: **PASS**.','',
            '## Subgroup outputs','', '| Facet | File | Rows | SHA-256 |','| --- | --- | --- | --- |']
    for r in subgroup_files:lines.append(f'| {r["facet"]} | `{r["path"]}` | {r["rows"]} | `{r["sha256"]}` |')
    lines+=['','## Bootstrap','',
            'Seed: **6326643992990078352**. Requested/completed: **10,000/10,000**. Unit: pair_id. Strata: language × sentiment × assigned_generator. All passes and judges move together.',
            'Deterministic check: **PASS**, based on independent reconstruction of all 10,000 whole-pair draws. The production bootstrap was run once; no claim of a second full metric-bootstrap execution is made.',
            f'Bootstrap evidence SHA-256: `{report["bootstrap"]["evidence_sha256"]}`.','',
            '| Primary judge | Metric | Defined replicates | Undefined replicates |','| --- | --- | --- | --- |']
    for r in ci:
        if r['facet']=='primary':lines.append(f'| {r["judge_id"].split("::")[1]} | {r["metric"]} | {r["defined_replicates"]} | {r["undefined_replicates"]} |')
    lines+=['','All subgroup undefined-replicate counts are available in pairwise_primary_bootstrap_ci_v1.csv/json and the machine-readable report; undefined values were never replaced by zero.','',
            '## Independent analysis audit','',
            f'**{audit["status"]}**. SHA-256: `{report["independent_analysis_audit"]["sha256"]}`. Source metrics, subgroup rows, deterministic bootstrap draws, provenance and CI structure were checked independently of the primary metric functions.','',
            '## Result artifacts','', '| Path | SHA-256 |','| --- | --- |']
    for r in artifacts:lines.append(f'| `{r["path"]}` | `{r["sha256"]}` |')
    lines+=['','## Primary analysis completion manifest','',
            f'`{report["completion_manifest"]["path"]}`; status **PRIMARY_ANALYSIS_COMPLETE**; SHA-256 `{report["completion_manifest"]["sha256"]}`.',
            'Detached checksum accompanies the completion manifest. Scientific result artifacts and both completion manifests are read-only.','',
            'POSTHOC_INVALID_OUTPUT_DIAGNOSTIC = **NOT PERFORMED**.','',report['next_step']]
    with io.path(REPORT/'primary_analysis_final_report_v1.md').open('x') as stream:stream.write('\n'.join(lines)+'\n')

def seal():
    completion=io.read(RESULTS/'primary_analysis_completion_manifest_v1.json')
    audit=io.read(RESULTS/'independent_production_analysis_audit_v1.json')
    boot=io.read(RESULTS/'bootstrap_evidence_v1.json')
    summary=io.read(RESULTS/'pairwise_primary_judge_summary_v1.json')['rows']
    ci=io.read(RESULTS/'pairwise_primary_bootstrap_ci_v1.json')['rows']
    io.require(completion['status']=='PRIMARY_ANALYSIS_COMPLETE' and audit['status']=='PASS',
               'seal: main analysis/independent audit not complete')
    io.require(boot['seed']==6326643992990078352 and boot['replicates']==10000,'seal: bootstrap incomplete')
    io.require(len(summary)==8 and set(r['judge_id'] for r in summary)==set(io.c.JUDGES),'seal: judge rows')
    for r in summary:
        io.require(r['TP']==r['TN'] and r['FP']==r['FN'] and
                   r['F1_AI']==r['accuracy']==r['precision_AI']==r['recall_AI']==r['pairwise_accuracy'],
                   'seal: F1/accuracy invariant')
    io.frozen_integrity()
    frozen=io.read(AMENDMENT)
    for item in frozen['artifacts']+frozen['source_bindings']:io.bind(item['path'],item['sha256'])
    for item in completion['artifacts']:io.bind(item['path'],item['sha256'])
    artifacts=[{'path':str(p.relative_to(io.ROOT.resolve())),'sha256':io.sha(p)}
               for p in sorted(io.path(RESULTS).iterdir()) if p.is_file()]
    manifest=dict(completion,artifacts=artifacts,timestamp_sealed_utc=utc(),
                  bootstrap_replicates_completed=10000,bootstrap_evidence_sha256=io.sha(io.path(RESULTS/'bootstrap_evidence_v1.json')),
                  deterministic_bootstrap_check='PASS',F1_accuracy_invariant='PASS',
                  execution_authorization_sha256=io.sha(io.path(AUTH)),
                  execution_launcher_sha256=io.sha(Path(__file__)),
                  POSTHOC_INVALID_OUTPUT_DIAGNOSTIC='NOT PERFORMED')
    final=RESULTS/'primary_analysis_complete_v1.json';io.publish(final,manifest)
    digest=io.sha(io.path(final))
    with io.path(final.with_suffix('.sha256')).open('x') as stream:stream.write(digest+'  '+final.name+'\n')
    for item in artifacts:io.bind(item['path'],item['sha256'])
    for p in io.path(RESULTS).iterdir():
        if p.is_file():p.chmod(0o444)
    write_report(manifest,summary,ci,boot,audit,artifacts)
    return {'status':'PRIMARY_ANALYSIS_COMPLETE','completion_manifest':str(final),'sha256':digest,
            'bootstrap_replicates_completed':10000,'independent_audit':'PASS',
            'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'timestamp_utc':utc()}

def main():
    done=threading.Event();start=time.monotonic()
    try:
        io.require(io.sha(WRAPPER)==io.read(AMENDMENT)['artifacts'][next(
            i for i,a in enumerate(io.read(AMENDMENT)['artifacts']) if a['path']==str(WRAPPER.relative_to(io.ROOT.resolve())))]['sha256'],
                   'execution: frozen wrapper drift')
        authorization=io.read(AUTH)
        io.require(authorization['execution_launcher_sha256']==io.sha(Path(__file__)),
                   'execution: launcher drift')
        io.publish(REPORT/'execution_environment_v1.json',{
            'status':'RUNNING','timestamp_utc':utc(),'environment':io.c.environment(),
            'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'PID':os.getpid(),
            'requested_replicates':10000,'seed':6326643992990078352,
            'execution_launcher_sha256':io.sha(Path(__file__))})
        observer=threading.Thread(target=monitor,args=(threading.get_ident(),done,start),daemon=True)
        observer.start()
        sys.argv=[str(WRAPPER),'--mode','execute']
        runpy.run_path(str(WRAPPER),run_name='__main__')
        done.set();observer.join()
        result=seal();io.publish(REPORT/'execution_terminal_receipt_v1.json',result)
        progress_file(result);print(json.dumps(result),flush=True)
    except BaseException as error:
        done.set()
        report={'status':'STOP','error_type':type(error).__name__,'error':str(error),'timestamp_utc':utc(),
                'elapsed_seconds':time.monotonic()-start,'results_sealed':False,
                'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
        io.publish(REPORT/'execution_stop_receipt_v1.json',report);progress_file(report)
        traceback.print_exc();raise

if __name__=='__main__':main()
