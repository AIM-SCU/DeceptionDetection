#!/usr/bin/env python3
"""Independent universe/canary/final audits, without importing the builder/runner."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import maideup_pairwise_primary_v1_production_runtime as r
import reconcile_maideup_pairwise_primary_v1_production_pass as reconciliation

def audit_universe():
    before=r.verify_upstream();r.verify_contract()
    execution=list(r.c4.jsonl(r.ROOT/r.c4.DATA_REL/'execution_trial_manifest_v1.jsonl'))
    r.require(len(execution)==38396 and len({x['trial_id'] for x in execution})==38396,'frozen execution population')
    seen=set();passes=Counter();judges=Counter();cells=Counter();pairs=Counter();trials=Counter();edges={}
    index=0
    models=r.model_bindings();judge_order=['pairwise_primary_v1::'+x for x in r.c4.BACKENDS]
    for row in r.c4.jsonl(r.ROOT/r.CALL_REL):
        r.require(index<307168,'extra production call')
        trial=r.execution_for_call(row)
        expected_trial=execution[index//8];expected_judge=judge_order[index%8]
        r.require(trial==expected_trial and row['judge_id']==expected_judge,'independent expansion/order/seed mismatch')
        r.require(row['call_id'] not in seen,'duplicate call ID');seen.add(row['call_id'])
        passes[row['pass_id']]+=1;judges[row['judge_id']]+=1;cells[(row['pass_id'],row['judge_id'])]+=1;pairs[row['pair_id']]+=1;trials[row['trial_id']]+=1
        key=(row['pass_id'],row['judge_id'])
        if key not in edges:edges[key]=[row['call_id'],row['call_id']]
        edges[key][1]=row['call_id'];index+=1
    r.require(index==len(seen)==307168 and set(passes.values())=={76792} and len(passes)==4,'total/pass call counts')
    r.require(len(judges)==8 and set(judges.values())=={38396} and len(cells)==32 and set(cells.values())=={9599},'judge/cell counts')
    r.require(len(pairs)==9599 and set(pairs.values())=={32} and len(trials)==38396 and set(trials.values())=={8},'pair/trial expansion')
    units=list(r.c4.jsonl(r.ROOT/r.UNIT_REL));r.require(len(units)==32,'job unit count')
    for index,unit in enumerate(units):
        r.require(set(unit)==r.UNIT_FIELDS,'unit field allowlist')
        order=index//8+1;backend=r.c4.BACKENDS[index%8];pass_id=r.p.PASSES[order-1][0];judge=judge_order[index%8]
        r.require(unit['job_unit_id']==r.unit_id(backend,pass_id) and unit['pass_order']==order and unit['pass_id']==pass_id and unit['backend_id']==backend and unit['judge_id']==judge,'unit identity/order')
        r.require(unit['expected_calls']==9599 and [unit['first_call_id'],unit['last_call_id']]==edges[(pass_id,judge)],'unit boundaries/count')
        r.require(unit['call_manifest_sha256']==r.c4.file_sha(r.ROOT/r.CALL_REL) and unit['model_fingerprint_sha256']==models[judge]['model_fingerprint_sha256'],'unit hash/fingerprint')
        r.require(unit['decoding_contract_sha256']==r.c4.file_sha(r.ROOT/r.c4.CONFIG_REL/'decoding_contract_v1.json') and unit['qualified_runtime_contract_sha256']==r.c4.file_sha(r.ROOT/r.c5.CONTRACT_REL),'unit runtime binding')
        r.require(unit['output_namespace']==str(r.PRODUCTION_REL/pass_id/backend),'unit namespace')
    by_pair={}
    for row in execution:by_pair.setdefault(row['pair_id'],{})[row['pass_order']]=row
    for rows in by_pair.values():
        a,b,c,d=[rows[n] for n in (1,2,3,4)]
        r.require(a['decoding_seed']==b['decoding_seed'] and a['review_A_blind_key']==b['review_B_blind_key'] and a['review_B_blind_key']==b['review_A_blind_key'],'swap identity/seed')
        r.require(a['review_A_rendered_review_sha256']==b['review_B_rendered_review_sha256'] and a['review_B_rendered_review_sha256']==b['review_A_rendered_review_sha256'],'swap review hash')
        for field in ('review_A_blind_key','review_B_blind_key','review_A_rendered_review_sha256','review_B_rendered_review_sha256','messages_sha256','user_content_sha256'):
            r.require(a[field]==c[field]==d[field],'retest input placement/content drift')
        r.require(len({a['decoding_seed'],c['decoding_seed'],d['decoding_seed']})==3,'retest seed distinctness')
    selected=list(r.c4.jsonl(r.ROOT/r.CANARY_MANIFEST_REL));suite_rows=list(r.c4.jsonl(r.ROOT/r.c5.SUITE_REL))
    rank=lambda pid:r.p.text_sha(f'{r.p.EXPERIMENT_ID}|{r.p.ROOT_SEED}|PRODUCTION_RUNNER_CANARY|{pid}|')
    selected_pairs=[]
    for category in ('balanced_core','context_stress','length_imbalance_stress'):
        selected_pairs+=sorted((s for s in suite_rows if s['selection_reason']==category),key=lambda x:rank(x['pair_id']))[:2]
    used={s['pair_id'] for s in selected_pairs}
    selected_pairs+=sorted((s for s in suite_rows if s['pair_id'] not in used),key=lambda x:rank(x['pair_id']))[:2]
    r.require(len(selected)==8 and len({s['trial_id'] for s in selected})==8,'canary count/unique')
    for index,selection in enumerate(selected):
        expected_pair=selected_pairs[index]
        trial=by_pair[expected_pair['pair_id']][index%4+1]
        r.require(selection['trial_id']==trial['trial_id'] and selection['pair_id']==trial['pair_id'] and selection['pass_id']==trial['pass_id'] and selection['selection_reason']==expected_pair['selection_reason'] and selection['selection_rank_sha256']==rank(trial['pair_id']),'independent canary selection')
        r.require(selection['canary_only'] is True and selection['scientific_use'] is False and selection['namespace']=='PRODUCTION_RUNNER_CANARY','canary selection flags')
    return {'status':'PASS','total_calls':307168,'unique_call_ids':307168,'duplicates':0,'missing':0,'calls_per_pass':dict(passes),'calls_per_judge':dict(judges),'calls_per_judge_pass':9599,'calls_per_pair':32,'job_units':32,'forbidden_fields':0,'swap_pair_judge_units_pass':76792,'retest_placement_hash_units_pass':76792,'distinct_retest_seed_units_pass':76792,'all_judges_batch_size':1,'canary_selection_independently_verified':True,'peak_login_rss_mib':r.rss_mib(),'frozen_upstream_before':before,'frozen_upstream_after':r.verify_upstream()}

def canary_comparison(expected,observed):
    return {'input_ids_sha256':expected['input_ids_sha256']==observed['input_ids_sha256'],'continuation_token_ids':expected['generated_continuation_token_ids']==observed['generated_continuation_token_ids'],'continuation_length':expected['continuation_length']==observed['continuation_length'],'raw_response_bytes':expected['raw_decoded_response'].encode('utf-8')==observed['raw_decoded_response'].encode('utf-8'),'parser_status':expected['parser_status']==observed['parser_status'],'parsed_assignment':expected['parsed_assignment']==observed['parsed_assignment']}

def audit_canary():
    r.verify_upstream();r.verify_contract();selected={s['trial_id'] for s in r.c4.jsonl(r.ROOT/r.CANARY_MANIFEST_REL)}
    r.require(len(selected)==8,'canary trial identities')
    results=[];evidence=[];matches=0;expected_count=0
    for backend in r.c4.BACKENDS:
        calls={c['call_id']:c for c in r.calls_for(backend,canary=True)}
        native=r.native_reference_inputs(backend,selected)
        directory=r.ROOT/r.CANARY_REL/backend
        counts,terminal,inventory=reconciliation.reconcile_unit(calls,directory,canary=True,native=native)
        r.require(counts['terminal_completed']==8 and counts['missing']==counts['terminal_infrastructure_failure']==0,'canary accounting')
        reference={x['trial_id']:x for x in r.c4.jsonl(r.ROOT/r.c5.REPORT_REL/backend/'B1_REFERENCE_A/raw_generations.jsonl') if x['trial_id'] in selected}
        r.require(len(reference)==8,'frozen reference subset')
        mismatch=[]
        for cid,row in terminal.items():
            comparison=canary_comparison(reference[row['trial_id']],row)
            r.require(row['model_fingerprint_sha256']==reference[row['trial_id']]['model_fingerprint_sha256'],'canary fingerprint drift')
            matches+=int(all(comparison.values()));expected_count+=1
            if not all(comparison.values()):mismatch.append({'call_id':cid,'fields':[k for k,v in comparison.items() if not v]})
        results.append({'backend_id':backend,'expected':8,'completed':8,'exact_matches':8-len(mismatch),'mismatches':mismatch,'accounting':counts,'reference_sha256':r.c4.file_sha(r.ROOT/r.c5.REPORT_REL/backend/'B1_REFERENCE_A/raw_generations.jsonl')})
        evidence+=inventory
    result={'status':'PASS' if matches==expected_count==64 else 'FAIL','canary_only':True,'scientific_use':False,'expected':64,'completed':expected_count,'exact_matches':matches,'judges':results,'raw_inventory':evidence,'audit_script_sha256':r.c4.file_sha(Path(__file__)),'peak_login_rss_mib':r.rss_mib()}
    return result

def production_namespace_empty():
    root=r.ROOT/r.PRODUCTION_REL
    files=[str(p.relative_to(r.ROOT)) for p in root.rglob('*') if p.is_file()] if root.exists() else []
    r.require(not files,'STOP: unexpected production attempt/output data: '+str(files[:8]))
    return {'production_completed_calls':0,'production_attempt_records':0,'production_namespace':str(r.PRODUCTION_REL),'namespace_exists':root.exists()}

def final_audit():
    before=r.verify_upstream();r.verify_contract()
    universe=r.c4.read_json(r.ROOT/r.UNIVERSE_AUDIT_REL)
    r.require(universe['status']=='PASS','universe audit absent')
    canary=audit_canary();r.require(canary['status']=='PASS' and canary['exact_matches']==64,'canary audit failure')
    old=r.c4.read_json(r.ROOT/r.CANARY_AUDIT_REL)
    for field in ('status','expected','completed','exact_matches','judges','raw_inventory','audit_script_sha256'):r.require(canary[field]==old[field],'canary evidence changed after audit')
    tests=r.c4.read_json(r.ROOT/r.CPU_RESULTS_REL);r.require(tests['status']=='PASS' and all(t['returncode']==0 for t in tests['tests']),'CPU tests failed')
    namespace=production_namespace_empty()
    import submit_maideup_pairwise_primary_v1_production_pass as submit
    dryrun=submit.preflight('P1_O1R1')
    barriers={}
    for pass_id in [x[0] for x in r.p.PASSES][1:]:
        try:submit.preflight(pass_id)
        except r.p.ProtocolError as exc:barriers[pass_id]={'refused':True,'reason':str(exc)}
        else:raise r.p.ProtocolError('pass barrier bypass')
    try:submit.authorization_gate()
    except r.p.ProtocolError:authorization_refused=True
    else:raise r.p.ProtocolError('unexpected full production authorization')
    r.require(before==r.verify_upstream(),'frozen upstream changed')
    return {'status':'PASS','implementation_revision':r.IMPLEMENTATION_REVISION,'production_version':r.VERSION,'scientific_use':False,'production_authorized':False,'frozen_upstream_before':before,'frozen_upstream_after':r.verify_upstream(),'universe_audit_sha256':r.c4.file_sha(r.ROOT/r.UNIVERSE_AUDIT_REL),'canary_audit_sha256':r.c4.file_sha(r.ROOT/r.CANARY_AUDIT_REL),'cpu_tests_sha256':r.c4.file_sha(r.ROOT/r.CPU_RESULTS_REL),'production_namespace':namespace,'p1_dryrun':dryrun,'pass_barriers':barriers,'full_production_authorization_refused':authorization_refused,'full_production_jobs_submitted':0,'peak_login_rss_mib':r.rss_mib(),'checkpoint7_started':False}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',required=True,choices=('universe','canary','final'));args=parser.parse_args()
    report={'universe':audit_universe,'canary':audit_canary,'final':final_audit}[args.stage]()
    if args.stage=='canary' and report['status']=='PASS':
        terminal={};counts=Counter()
        for backend in r.c4.BACKENDS:
            calls={c['call_id']:c for c in r.calls_for(backend,canary=True)}
            native=r.native_reference_inputs(backend,{c['trial_id'] for c in calls.values()})
            unit_counts,rows,_=reconciliation.reconcile_unit(calls,r.ROOT/r.CANARY_REL/backend,canary=True,native=native)
            terminal.update(rows);counts.update(unit_counts)
        receipt=reconciliation.nonproduction_receipt(terminal,dict(counts),report['raw_inventory'],r.ROOT/r.REPORT_REL/'canary_reconciliation','CANARY_ONLY')
        report['canary_reconciliation_receipt_sha256']=r.c4.file_sha(r.ROOT/r.REPORT_REL/'canary_reconciliation/nonproduction_reconciliation_receipt_v1.json')
    name={'universe':r.UNIVERSE_AUDIT_REL.name,'canary':r.CANARY_AUDIT_REL.name,'final':r.FINAL_AUDIT_REL.name}[args.stage]
    r.exclusive_json(r.ROOT/r.REPORT_REL/name,report)
    if args.stage=='final':
        r.exclusive_json(r.ROOT/r.REPORT_REL/'p1_dryrun_preflight_v2.json',report['p1_dryrun'])
        paths=[Path(x['path']) for x in r.c4.read_json(r.ROOT/r.CONTRACT_REL)['bindings']]+[r.CONTRACT_REL,r.c4.CONFIG_REL/'production_contract_v1.json']
        paths+=[x.relative_to(r.ROOT) for x in (r.ROOT/r.REPORT_REL).rglob('*') if x.is_file()]
        paths+=[x.relative_to(r.ROOT) for x in (r.ROOT/'logs').glob('pairwise_c6_canary_*') if x.is_file()]
        artifacts=[{'path':str(path),'sha256':r.c4.file_sha(r.ROOT/path)} for path in sorted(set(paths))]
        r.exclusive_json(r.ROOT/r.BUNDLE_REL,{'schema_version':'maideup_pairwise_primary_checkpoint6_preflight_manifest_v1','experiment_id':r.p.EXPERIMENT_ID,'production_version':r.VERSION,'status':'PRODUCTION_ORCHESTRATION_QUALIFIED_NOT_AUTHORIZED','production_authorized':False,'batch_size':1,'production_completed_calls':0,'full_production_jobs_submitted':0,'checkpoint7_started':False,'upstream':report['frozen_upstream_after'],'production_contract_sha256':r.c4.file_sha(r.ROOT/r.CONTRACT_REL),'independent_preflight_sha256':r.c4.file_sha(r.ROOT/r.REPORT_REL/name),'artifacts':artifacts})
    print({key:report[key] for key in ('status','peak_login_rss_mib') if key in report})
    r.require(report['status']=='PASS','independent audit failed')

if __name__=='__main__':main()
