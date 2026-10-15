#!/usr/bin/env python3
"""Qualify all production calls; never loads outcomes or scientific trial rows."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone

import maideup_relaxed_parser_a_v1 as a
import maideup_relaxed_parser_b_v1 as b
from run_maideup_invalid_output_forensic_v1 import verify, sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/maideup_pairwise_primary_v1/relaxed_parser_qualification_v1'
FORENSIC=ROOT/'results/maideup_pairwise_primary_v1/posthoc_invalid_output_diagnostic_v1'
CONTRACT=ROOT/'configs/judge/maideup_pairwise_primary_v1/relaxed_parser_sensitivity_contract_v1.json'
EXPECTED={'P1_O1R1':29707,'P2_O2R1':29731,'P3_O1R2':29760,'P4_O1R3':29541}

def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def canonical(obj):return (json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
def write(name,obj):
    with (OUT/name).open('xb') as f:f.write(canonical(obj))

def evaluate(original_status,strict_assignment,raw):
    if original_status=='model_valid':
        # Do not invoke, normalize or reparse a strict-valid response.
        return {'relaxed_status':'STRICT_VALID','relaxed_assignment':strict_assignment,
                'parser_a':None,'parser_b':None,'disagreement':False,'recovery_invoked':False}
    require(original_status=='model_invalid' and strict_assignment is None,'invalid original status/assignment')
    pa=a.recover(raw);pb=b.recover(raw)
    disagreement=pa['recoverable']!=pb['recoverable'] or pa['assignment']!=pb['assignment']
    recovered=pa['recoverable'] and pb['recoverable'] and not disagreement
    return {'relaxed_status':'RECOVERED_VALID' if recovered else 'UNRECOVERABLE_INVALID',
            'relaxed_assignment':pa['assignment'] if recovered else None,
            'parser_a':pa,'parser_b':pb,'disagreement':disagreement,'recovery_invoked':True}

def main():
    candidate=json.loads((OUT/'relaxed_parser_candidate_lock_v1.json').read_bytes())
    for p,h in candidate['implementation_bindings'].items():require(sha(ROOT/p)==h,'candidate changed after lock')
    require(sha(CONTRACT)==candidate['contract_sha256'],'contract changed after lock')
    composition,snapshot=verify()
    previous=json.loads((FORENSIC/'posthoc_invalid_output_diagnostic_status_v1.json').read_bytes())
    for p,h in previous['artifacts'].items():require(sha(ROOT/p)==h,'forensic evidence drift')
    forensic_status={}
    for line in (FORENSIC/'invalid_output_call_diagnostics_v1.jsonl').open('rb'):
        r=json.loads(line);require(r['parser_status']=='model_invalid','invalid population contamination')
        forensic_status[r['call_id']]=r['recoverability']
    require(len(forensic_status)==118739,'forensic invalid population')
    write('relaxed_parser_input_bindings_v1.json',snapshot)
    print('Sealed primary, frozen strict parser, production and forensic evidence verified.',flush=True)
    seen=set();invalid_seen=set();handles={};counts=Counter();pass_counts={};paths=Counter();rules=Counter();rejections=Counter();delta=Counter();disagree=[]
    impl={'parser_a':sha(ROOT/'scripts/maideup_relaxed_parser_a_v1.py'),'parser_b':sha(ROOT/'scripts/maideup_relaxed_parser_b_v1.py')}
    valid_immutable=0
    try:
        with (OUT/'relaxed_parser_call_qualification_v1.jsonl').open('xb') as dst:
            for entry in composition['pass_artifacts']:
                local=Counter()
                for line in (ROOT/entry['canonical_terminal_index_path']).open('rb'):
                    x=json.loads(line);cid=x['call_id'];require(cid not in seen,'duplicate call');seen.add(cid)
                    p=x['raw_ledger_path']
                    if p not in handles:handles[p]=(ROOT/p).open('rb')
                    f=handles[p];f.seek(x['raw_byte_offset']);rawline=f.read(x['raw_byte_length'])
                    require(hashlib.sha256(rawline).hexdigest()==x['raw_record_sha256'],'raw evidence hash mismatch')
                    r=json.loads(rawline)
                    for field in ('call_id','judge_id','pass_id','parser_status','raw_response_sha256'):require(r[field]==x[field],'index/raw identity')
                    raw=r['raw_decoded_response'];require(hashlib.sha256(raw.encode()).hexdigest()==r['raw_response_sha256'],'raw output hash')
                    require(r['event']=='completed_generation' and r['scientific_use'] and not r['canary_only'],'nonproduction source')
                    original=r['parser_status'];strict=r['parsed_assignment'];result=evaluate(original,strict,raw)
                    local['total_calls']+=1;counts['total_calls']+=1;counts[result['relaxed_status']]+=1;local[result['relaxed_status']]+=1
                    if original=='model_valid':
                        require(result['relaxed_assignment']==strict and result['parser_a'] is result['parser_b'] is None,'strict valid changed')
                        require(canonical(result['relaxed_assignment'])==canonical(strict),'strict valid representation changed')
                        valid_immutable+=1
                    else:
                        require(cid in forensic_status,'not in sealed invalid population');invalid_seen.add(cid)
                        counts['strict_invalid']+=1;local['strict_invalid']+=1
                        pa,pb=result['parser_a'],result['parser_b']
                        counts['parser_a_recovered']+=pa['recoverable'];counts['parser_b_recovered']+=pb['recoverable']
                        counts['jointly_unrecoverable']+=not(pa['recoverable'] or pb['recoverable'])
                        counts['jointly_recovered_same_assignment']+=result['relaxed_status']=='RECOVERED_VALID'
                        counts['jointly_recovered_assignment_denominator']+=pa['recoverable'] and pb['recoverable']
                        counts['parser_disagreements']+=result['disagreement']
                        for label,res in [('parser_a',pa),('parser_b',pb)]:
                            if not res['recoverable']:rejections[label,res['rejection_reason']]+=1
                        if result['relaxed_status']=='RECOVERED_VALID':
                            assignment=result['relaxed_assignment']
                            require(set(assignment)=={'review_A','review_B'} and set(assignment.values())=={'HUMAN','AI GENERATED'},'invalid recovered assignment')
                            require(pa['normalized_representation']==pb['normalized_representation'] and pa['normalized_representation_sha256']==pb['normalized_representation_sha256'],'normalized representations disagree')
                            pathway=' -> '.join(pa['rules_applied']) or 'NO_TRANSFORMATION'
                            paths[pathway]+=1;rules.update(pa['rules_applied'])
                        delta[forensic_status[cid],result['relaxed_status']]+=1
                    row={'call_id':cid,'raw_response_sha256':r['raw_response_sha256'],
                         'parser_status':original,'strict_parser_status':original,'strict_assignment':strict,
                         'raw_evidence_pointer':{k:x[k] for k in ('raw_ledger_path','raw_ledger_sha256','raw_byte_offset','raw_byte_length','raw_record_sha256')},
                         'parser_implementation_sha256':impl,'contract_sha256':candidate['contract_sha256'],
                         'disagreement_flag':'RELAXED_PARSER_DISAGREEMENT' if result['disagreement'] else None,**result}
                    dst.write(canonical(row))
                    if result['disagreement']:disagree.append(row)
                require(local['strict_invalid']==EXPECTED[entry['pass_id']],'pass invalid accounting')
                pass_counts[entry['pass_id']]=dict(local)
                print(entry['pass_id'],json.dumps(dict(local)),flush=True)
    finally:
        for f in handles.values():f.close()
    require(len(seen)==307168 and len(invalid_seen)==118739 and set(forensic_status)==invalid_seen,'population completeness')
    require(valid_immutable==188429 and counts['STRICT_VALID']==188429,'strict-valid population drift')
    summary={'status':'FULL_POPULATION_QUALIFICATION_COMPLETE_AWAITING_INDEPENDENT_AUDIT',
             'analysis_status':'POSTHOC_SENSITIVITY_ANALYSIS','HUMAN_VALIDATION_COMPLETED':False,
             'human_validation_omission_reason':json.loads(CONTRACT.read_bytes())['human_validation_omission_reason'],
             'counts':dict(counts),'per_pass':pass_counts,'strict_valid_assignments_unchanged':valid_immutable,
             'strict_valid_assignments_expected':188429,'strict_valid_recovery_invocations':0,
             'recoverability_agreement_count':118739-counts['parser_disagreements'],
             'recoverability_status_agreement_count':118739-(counts['parser_a_recovered']+counts['parser_b_recovered']-2*counts['jointly_recovered_assignment_denominator']),
             'assignment_agreement_among_jointly_recovered_count':counts['jointly_recovered_same_assignment'],
             'assignment_agreement_among_jointly_recovered_denominator':counts['jointly_recovered_assignment_denominator'],
             'original_forensic_recoverable':96093,'forensic_vs_qualification_cross_tabulation':[
                 {'forensic_recoverability':f,'relaxed_status':s,'count':n} for (f,s),n in sorted(delta.items())],
             'primary_results':'UNCHANGED','GROUND_TRUTH_USED_FOR_RECOVERY':False,'MODEL_SPECIFIC_RULES':False,
             'scientific_performance':'NOT CALCULATED','contract_sha256':sha(CONTRACT),
             'timestamp_utc':datetime.now(timezone.utc).isoformat()}
    write('relaxed_parser_full_population_qualification_v1.json',summary)
    write('relaxed_parser_disagreement_inventory_v1.json',{'count':len(disagree),'final_policy':'UNRECOVERABLE_INVALID','cases':disagree})
    path_rows=[{'ordered_recovery_path':p,'count':n} for p,n in sorted(paths.items())]
    write('relaxed_parser_rule_frequencies_v1.json',{'pathways':path_rows,'individual_rules':[{'rule':r,'count':n} for r,n in sorted(rules.items())]})
    with (OUT/'relaxed_parser_rule_frequencies_v1.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['ordered_recovery_path','count']);w.writeheader();w.writerows(path_rows)
    write('relaxed_parser_rejection_reasons_v1.json',[{'parser':p,'rejection_reason':r,'count':n} for (p,r),n in sorted(rejections.items())])
    for p,h in snapshot.items():require(sha(ROOT/p)==h,'sealed production/primary evidence changed')
    for p,h in previous['artifacts'].items():require(sha(ROOT/p)==h,'forensic evidence changed')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
