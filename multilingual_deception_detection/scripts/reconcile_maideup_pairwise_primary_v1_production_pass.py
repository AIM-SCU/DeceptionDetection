#!/usr/bin/env python3
"""Independent raw-ledger reconciliation; never rewrite attempts or infer outcomes."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import maideup_pairwise_primary_v1_production_runtime as r

def reconcile_unit(calls, directory, canary=False, native=None, check_header=True):
    attempts,terminal=r.ledger_state(r.ledger_rows(directory),calls,native,check_header)
    r.require(all(row['canary_only'] is canary for events in attempts.values() for phases in events.values() for row in phases.values()),"canary cannot count as production")
    for events in attempts.values():
        for phases in events.values():
            for row in phases.values():r.require(row['output_namespace']==str(directory.relative_to(r.ROOT)),"wrong output namespace")
    exhausted=[cid for cid,events in attempts.items() if cid not in terminal and len(events)==3 and 'infrastructure_failure' in events[3]]
    missing=len(calls)-len(terminal)-len(exhausted)
    counts=Counter(row['parser_status'] for row in terminal.values())
    report={"expected":len(calls),"terminal_completed":len(terminal),"terminal_infrastructure_failure":len(exhausted),"missing":missing,"duplicate_terminal":0,"conflicting_completed":0,"wrong_pass":0,"wrong_judge":0,"wrong_seed":0,"wrong_fingerprint":0,"wrong_prompt_input":0,"parser_valid":counts['model_valid'],"parser_invalid":counts['model_invalid']}
    inventory=[]
    for path in sorted(directory.rglob('*')):
        if path.is_file() and path.name!='.writer.lock' and not path.name.endswith('.tmp'):
            inventory.append({"path":str(path.relative_to(r.ROOT)),"sha256":r.c4.file_sha(path)})
    return report,terminal,inventory

def index_row(call_id,row):
    return {"call_id":call_id,"attempt_id":row['attempt_id'],"trial_id":row['trial_id'],"judge_id":row['judge_id'],"pass_id":row['pass_id'],"output_namespace":row['output_namespace'],"terminal_record_sha256":hashlib.sha256(r.canonical(row)).hexdigest(),"raw_response_sha256":row['raw_response_sha256'],"continuation_sha256":row['continuation_sha256'],"parser_status":row['parser_status']}

def receipt_payload(pass_id, counts, raw_inventory, index_sha, scope):
    return {"schema_version":"maideup_pairwise_primary_pass_reconciliation_receipt_v1","experiment_id":r.p.EXPERIMENT_ID,"production_version":r.VERSION,"pass_id":pass_id,"scope":scope,"status":"PASS","counts":counts,"accounted":counts['terminal_completed']+counts['terminal_infrastructure_failure'],"raw_inventory":raw_inventory,"canonical_terminal_index_sha256":index_sha,"runner_sha256":r.c4.file_sha(r.ROOT/'scripts/run_maideup_pairwise_primary_v1_production.py'),"production_contract_sha256":r.c4.file_sha(r.ROOT/r.CONTRACT_REL),"call_manifest_sha256":r.c4.file_sha(r.ROOT/r.CALL_REL),"job_unit_manifest_sha256":r.c4.file_sha(r.ROOT/r.UNIT_REL),"reconciliation_script_sha256":r.c4.file_sha(Path(__file__)),"model_fingerprints":{judge:m['model_fingerprint_sha256'] for judge,m in r.model_bindings().items()}}

def nonproduction_receipt(terminal, counts, inventory, directory, scope):
    r.require(scope in ('SYNTHETIC','CANARY_ONLY'),'nonproduction receipt scope')
    r.require(not directory.resolve().is_relative_to((r.ROOT/r.PRODUCTION_REL).resolve()),'nonproduction receipt cannot enter production namespace')
    r.require(counts['expected']==counts['terminal_completed']==len(terminal) and counts['terminal_infrastructure_failure']==counts['missing']==0,'nonproduction receipt incomplete')
    directory.mkdir(parents=True,exist_ok=True)
    index=directory/'canonical_terminal_index_v1.jsonl'
    with index.open('xb') as f:
        for cid,row in terminal.items():f.write(r.canonical(index_row(cid,row)))
        f.flush();__import__('os').fsync(f.fileno())
    receipt=receipt_payload('CANARY_ALL_PASSES' if scope=='CANARY_ONLY' else 'SYNTHETIC',counts,inventory,r.c4.file_sha(index),scope)
    receipt['canonical_terminal_index_path']=str(index.relative_to(r.ROOT)) if index.is_relative_to(r.ROOT) else str(index)
    r.exclusive_json(directory/'nonproduction_reconciliation_receipt_v1.json',receipt)
    return receipt

def reconcile_pass(pass_id, persist=False):
    r.verify_upstream();r.verify_contract()
    r.require(pass_id in [x[0] for x in r.p.PASSES],"unknown pass")
    grouped={backend:{} for backend in r.c4.BACKENDS}
    for call in r.c4.jsonl(r.ROOT/r.CALL_REL):
        if call['pass_id']==pass_id:
            r.execution_for_call(call);backend=call['judge_id'].split('::')[1]
            r.require(call['call_id'] not in grouped[backend],"duplicate expected call")
            grouped[backend][call['call_id']]=call
    counts=Counter();inventory=[];digest=hashlib.sha256();index_rows=[] if persist else None
    for backend,calls in grouped.items():
        r.require(len(calls)==9599,"judge/pass universe mismatch")
        native=r.native_reference_inputs(backend,{c['trial_id'] for c in calls.values()})
        directory=r.ROOT/r.PRODUCTION_REL/pass_id/backend
        report,terminal,raw=reconcile_unit(calls,directory,native=native)
        counts.update(report);inventory+=raw
        for cid in calls:
            if cid in terminal:
                row=index_row(cid,terminal[cid]);digest.update(r.canonical(row))
                if persist:index_rows.append(row)
    r.require(counts['expected']==76792 and counts['terminal_completed']==76792 and counts['terminal_infrastructure_failure']==counts['missing']==0,"production pass incomplete or infrastructure exhausted")
    receipt=receipt_payload(pass_id,dict(counts),inventory,digest.hexdigest(),'PRODUCTION')
    if persist:
        directory=r.ROOT/r.PRODUCTION_REL/pass_id/'reconciliation'
        directory.mkdir(parents=True,exist_ok=True)
        index_path=directory/'canonical_terminal_index_v1.jsonl'
        with index_path.open('xb') as f:
            for row in index_rows:f.write(r.canonical(row))
            f.flush();__import__('os').fsync(f.fileno())
        r.require(r.c4.file_sha(index_path)==digest.hexdigest(),'terminal index hash')
        receipt['canonical_terminal_index_path']=str(index_path.relative_to(r.ROOT))
        r.exclusive_json(directory/'pass_reconciliation_receipt_v1.json',receipt)
    return receipt

def validate_prior_receipt(pass_id):
    path=r.ROOT/r.PRODUCTION_REL/pass_id/'reconciliation/pass_reconciliation_receipt_v1.json'
    r.require(path.is_file(),"prior independent PASS receipt required: "+pass_id)
    receipt=r.c4.read_json(path)
    r.require(receipt['scope']=='PRODUCTION' and receipt['status']=='PASS' and receipt['counts']['terminal_completed']==76792,'synthetic/canary receipt cannot authorize production')
    observed=reconcile_pass(pass_id,persist=False)
    compare=dict(receipt);index_path=compare.pop('canonical_terminal_index_path')
    r.require(compare==observed and r.c4.file_sha(r.ROOT/index_path)==receipt['canonical_terminal_index_sha256'],'prior pass receipt/evidence drift')
    return {'path':str(path.relative_to(r.ROOT)),'sha256':r.c4.file_sha(path)}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pass-id',required=True,choices=[x[0] for x in r.p.PASSES]);parser.add_argument('--freeze-receipt',action='store_true');args=parser.parse_args()
    print(reconcile_pass(args.pass_id,persist=args.freeze_receipt))

if __name__=='__main__':main()
