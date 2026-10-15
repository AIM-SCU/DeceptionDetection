#!/usr/bin/env python3
"""Dry-run by default; actual submission requires later frozen authorization."""
import argparse
from pathlib import Path
import subprocess
import maideup_pairwise_primary_v1_production_runtime as r
import reconcile_maideup_pairwise_primary_v1_production_pass as reconciliation

def require_barrier(pass_id, validator=reconciliation.validate_prior_receipt):
    passes=[x[0] for x in r.p.PASSES];r.require(pass_id in passes,'unknown pass')
    index=passes.index(pass_id)
    return validator(passes[index-1]) if index else None

def authorization_gate():
    path=r.ROOT/r.c4.CONFIG_REL/'production_submission_authorization_v1.json'
    r.require(path.is_file(),'full production not authorized: later Checkpoint-7 and explicit production authorization required')
    auth=r.c4.read_json(path)
    r.require(auth.get('status')=='EXPLICIT_PRODUCTION_AUTHORIZED' and auth.get('production_version')==r.VERSION,'invalid production authorization')
    r.require(auth.get('checkpoint6_manifest_sha256')==r.c4.file_sha(r.ROOT/r.BUNDLE_REL),'authorization bundle mismatch')
    c7=r.ROOT/auth['checkpoint7_manifest_path']
    r.require(r.c4.file_sha(c7)==auth['checkpoint7_manifest_sha256'] and r.c4.read_json(c7).get('status')=='ANALYSIS_IMPLEMENTATION_FROZEN','Checkpoint-7 freeze absent')
    return auth

def inspect_namespace_unit(backend,active_backend=None):
    r.require(active_backend is None or active_backend in r.c4.BACKENDS,'unknown active backend')
    return active_backend is None or backend==active_backend

def preflight(pass_id, require_authorization=False, active_backend=None):
    r.verify_upstream();contract=r.verify_contract()
    prior=require_barrier(pass_id)
    units=[u for u in r.c4.jsonl(r.ROOT/r.UNIT_REL) if u['pass_id']==pass_id]
    r.require(len(units)==8 and [u['backend_id'] for u in units]==list(r.c4.BACKENDS),'task/judge mapping mismatch')
    call_sha=r.c4.file_sha(r.ROOT/r.CALL_REL)
    for unit in units:
        r.require(set(unit)==r.UNIT_FIELDS and unit['expected_calls']==9599 and unit['call_manifest_sha256']==call_sha,'unit binding/count mismatch')
        r.require(unit['output_namespace']==str(r.PRODUCTION_REL/pass_id/unit['backend_id']),'wrong production namespace')
        directory=r.ROOT/unit['output_namespace']
        if directory.exists() and inspect_namespace_unit(unit['backend_id'],active_backend):
            expected={c['call_id']:c for c in r.calls_for(unit['backend_id'],pass_id)}
            r.require(all(p.name=='.writer.lock' or p.name.startswith(('attempts_','job_')) for p in directory.iterdir()),'unexpected production namespace data')
            native=r.native_reference_inputs(unit['backend_id'],{c['trial_id'] for c in expected.values()})
            with r.writer_lock(directory):
                history,terminal=r.ledger_state(r.ledger_rows(directory,recover=active_backend is not None),expected,native,check_header=True)
            r.require(all(not row['canary_only'] for events in history.values() for phases in events.values() for row in phases.values()),'canary evidence in production namespace')
    if require_authorization:
        authorization_gate()
        bundle=r.c4.read_json(r.ROOT/r.BUNDLE_REL)
        r.require(bundle['status']=='PRODUCTION_ORCHESTRATION_QUALIFIED_NOT_AUTHORIZED','C6 bundle status')
        for item in bundle['artifacts']:r.require(r.c4.file_sha(r.ROOT/item['path'])==item['sha256'],'C6 artifact drift')
    else:
        audit=r.ROOT/r.CANARY_AUDIT_REL
        r.require(audit.is_file() and r.c4.read_json(audit)['status']=='PASS' and r.c4.read_json(audit)['exact_matches']==64,'independent canary PASS required')
    return {'status':'PASS','pass_id':pass_id,'intended_calls':76792,'intended_jobs':8,'calls_per_task':9599,'max_concurrent_gpu_tasks':4,'batch_size':1,'output_namespace':str(r.PRODUCTION_REL/pass_id),'previous_pass_receipt':prior,'submit_performed':False,'production_authorized':require_authorization,'resource_request':contract['slurm'],'task_to_judge':dict(enumerate(r.c4.BACKENDS))}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pass-id',required=True,choices=[x[0] for x in r.p.PASSES]);parser.add_argument('--submit',action='store_true');parser.add_argument('--output-report');args=parser.parse_args()
    result=preflight(args.pass_id,require_authorization=args.submit)
    if args.submit:
        directory=r.ROOT/r.PRODUCTION_REL/'submissions';directory.mkdir(parents=True,exist_ok=True)
        # Record intent before sbatch. Never automatically resubmit an uncertain submission.
        intent=directory/(args.pass_id+'_submission_intent_v1.json')
        r.exclusive_json(intent,dict(result,timestamp_utc=r.utc()))
        command=['sbatch','--parsable','--export=ALL,PAIRWISE_PASS_ID='+args.pass_id,str(r.ROOT/'slurm/run_maideup_pairwise_primary_v1_production.sbatch')]
        response=subprocess.run(command,capture_output=True,text=True)
        r.exclusive_json(directory/(args.pass_id+'_submission_response_v1.json'),{'command':command,'returncode':response.returncode,'stdout':response.stdout,'stderr':response.stderr})
        r.require(response.returncode==0,'production submission failed; inspect preserved response before any retry')
        result['submit_performed']=True;result['slurm_job_id']=response.stdout.strip()
    if args.output_report:r.exclusive_json(Path(args.output_report),result)
    print(result)

if __name__=='__main__':main()
