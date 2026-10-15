#!/usr/bin/env python3
"""Complete-population forensic diagnostic, isolated from confirmatory analysis."""
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import maideup_invalid_output_forensic_v1 as classifier
from audit_maideup_invalid_output_forensic_v1 import procedure_two
import maideup_pairwise_primary_v1_protocol as frozen_parser

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/maideup_pairwise_primary_v1/posthoc_invalid_output_diagnostic_v1'
SPEC = OUT / 'invalid_output_taxonomy_freeze_v2.json'
PRIMARY = ROOT / 'results/maideup_pairwise_primary_v1/analysis_v1'
COMPOSITION = ROOT / 'results/maideup_pairwise_primary_v1/production_v1/production_complete_composition_v1.json'
EXPECTED = {'P1_O1R1':29707,'P2_O2R1':29731,'P3_O1R2':29760,'P4_O1R3':29541}
REC = ['RECOVERABLE_UNAMBIGUOUS','AMBIGUOUS','NONRECOVERABLE']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def canonical(obj):return (json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
def read(path):return json.loads(Path(path).read_bytes())
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def write(name,obj):
    with (OUT/name).open('xb') as f:f.write(canonical(obj))
def table(name,rows):
    write(name+'.json',rows)
    with (OUT/(name+'.csv')).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rel(p):return str(Path(p).relative_to(ROOT))

def verify():
    required={'primary_analysis_complete_v1.json':'14a36207db5b547c01ffb97a0ec76eb11635786f140703d26524fa9b930095c3',
              'independent_production_analysis_audit_v1.json':'5b65988d15f25dafe7c0a9665f9030b8a0229a413563f0bb76d7287a644dceee',
              'bootstrap_evidence_v1.json':'d21ace544058d962342c9625af3fe4c36eae2384ca1daa8265953d290cbb5160'}
    for n,h in required.items():require(sha(PRIMARY/n)==h,'sealed primary mismatch: '+n)
    manifest=read(PRIMARY/'primary_analysis_complete_v1.json')
    require(manifest['status']=='PRIMARY_ANALYSIS_COMPLETE','primary not sealed')
    for item in manifest['artifacts']:require(sha(ROOT/item['path'])==item['sha256'],'primary artifact drift')
    composition=read(COMPOSITION)
    require(sha(COMPOSITION)==manifest['provenance']['production_composition_sha256'],'composition binding')
    snapshot={rel(p):sha(p) for p in PRIMARY.iterdir() if p.is_file()}
    for p,h in composition['frozen_chain'].items():
        require(sha(ROOT/p)==h,'frozen chain drift: '+p);snapshot[p]=h
    bundle=read(ROOT/'configs/judge/maideup_pairwise_primary_v1/checkpoint4_bundle_manifest_v1.json')
    for item in bundle['artifacts']:
        if item['path'] in ('scripts/maideup_pairwise_primary_v1_protocol.py','configs/judge/maideup_pairwise_primary_v1/parser_contract_v1.json'):
            require(sha(ROOT/item['path'])==item['sha256'],'frozen parser drift');snapshot[item['path']]=item['sha256']
    snapshot[rel(COMPOSITION)]=sha(COMPOSITION)
    for entry in composition['pass_artifacts']:
        for prefix in ('canonical_terminal_index','raw_output_inventory','receipt','independent_audit'):
            path=entry[prefix+'_path'];h=entry[prefix+'_sha256']
            require(sha(ROOT/path)==h,'production evidence drift: '+path);snapshot[path]=h
        inventory=read(ROOT/entry['raw_output_inventory_path'])['files']
        for item in inventory:
            path=ROOT/item['path'];require(sha(path)==item['sha256'],'raw ledger drift')
            require(path.stat().st_size==item['byte_size'],'raw ledger size drift');snapshot[item['path']]=item['sha256']
    return composition,snapshot

def main():
    require(SPEC.exists(),'taxonomy must be frozen first')
    spec=read(SPEC)
    require(spec['precedence']==classifier.CATEGORIES,'precedence mismatch')
    for p,h in spec['implementation_bindings'].items():require(sha(ROOT/p)==h,'diagnostic code changed after freeze')
    composition,snapshot=verify()
    print('Sealed primary, frozen parser, production composition and raw inventories verified.',flush=True)
    write('invalid_output_input_bindings_v1.json',snapshot)
    totals=Counter();invalid=Counter();pc=Counter();fc=Counter();rc=Counter();lengths=defaultdict(Counter)
    examples={};sample=defaultdict(list);other=[];handles={};seen=set();raw_checked=0
    try:
        with (OUT/'invalid_output_call_diagnostics_v1.jsonl').open('xb') as dst:
            for entry in composition['pass_artifacts']:
                for index_number,line in enumerate((ROOT/entry['canonical_terminal_index_path']).open('rb'),1):
                    x=json.loads(line);cid=x['call_id'];require(cid not in seen,'duplicate call');seen.add(cid)
                    path=x['raw_ledger_path']
                    if path not in handles:handles[path]=(ROOT/path).open('rb')
                    f=handles[path];f.seek(x['raw_byte_offset']);b=f.read(x['raw_byte_length'])
                    require(hashlib.sha256(b).hexdigest()==x['raw_record_sha256'],'raw record hash')
                    r=json.loads(b);raw=r['raw_decoded_response'];raw_checked+=1
                    require(hashlib.sha256(raw.encode()).hexdigest()==r['raw_response_sha256']==x['raw_response_sha256'],'raw output hash')
                    require(hashlib.sha256(canonical(r)).hexdigest()==x['terminal_record_sha256'],'terminal hash')
                    for k in ('call_id','judge_id','pass_id','parser_status','trial_id'):
                        require(r[k]==x[k],'index/raw identity')
                    require(r['scientific_use'] and not r['canary_only'] and r['event']=='completed_generation','nonproduction raw')
                    parsed=frozen_parser.response_record(raw)
                    require(parsed['status']==r['parser_status'],'frozen parser status discrepancy')
                    require(parsed['parsed_output']==r['parsed_assignment'],'original assignment drift')
                    j=r['judge_id'].split('::')[-1];p=r['pass_id'];status=r['parser_status']
                    require(status in ('model_valid','model_invalid'),'unknown production parser status')
                    toks=r['generated_continuation_token_ids'];eos=r['effective_generation_kwargs']['eos_token_id']
                    require(r['effective_generation_kwargs']['max_new_tokens']==64,'token limit drift')
                    require(len(toks)==r['continuation_length'] and len(toks)<=64,'token count mismatch')
                    require(r['cap_hit']==(len(toks)==64 and toks[-1] not in eos),'cap metadata mismatch')
                    require(r['stop_reason']==('native_eos' if toks[-1] in eos else 'max_new_tokens'),'stop metadata mismatch')
                    totals[(j,p)]+=1
                    lengths[(j,p,status)][(len(toks),r['cap_hit'],r['stop_reason'],not raw.strip())]+=1
                    if status!='model_invalid':continue
                    invalid[(j,p)]+=1
                    # Ground truth, review text, other calls and outcomes are never arguments.
                    diagnosis=classifier.classify(raw,r['cap_hit'],r['stop_reason'],procedure_two(raw))
                    row={'call_id':cid,'pair_id':r['pair_id'],'judge':j,'pass':p,'parser_status':status,
                         'parser_failure_error':parsed['parser_error'],'raw_output_sha256':r['raw_response_sha256'],
                         'raw_output_evidence_pointer':{k:x[k] for k in ('raw_ledger_path','raw_ledger_sha256','raw_byte_offset','raw_byte_length','raw_line_number','raw_record_sha256')},
                         'canonical_index_pointer':{'path':entry['canonical_terminal_index_path'],'line':index_number},
                         'continuation_length':len(toks),'cap_hit':r['cap_hit'],'stop_reason':r['stop_reason'],**diagnosis}
                    dst.write(canonical(row));cat=diagnosis['primary_failure_reason'];rec=diagnosis['recoverability']
                    pc[(j,p,cat)]+=1;rc[(j,p,rec)]+=1
                    for flag in diagnosis['all_failure_flags']:fc[(j,p,flag)]+=1
                    key=(j,p,cat);rank=hashlib.sha256(('FORENSIC_VALIDATION_V1|'+cid).encode()).hexdigest()
                    candidate={'call_id':cid,'raw_output_sha256':r['raw_response_sha256'],'judge':j,'pass':p,
                               'raw_response':raw,'review_rank_sha256':rank,'primary_failure_reason':cat,'recoverability':rec}
                    sample[key].append(candidate);sample[key].sort(key=lambda y:y['review_rank_sha256']);sample[key]=sample[key][:5]
                    if cat=='OTHER':other.append(candidate)
                    if cat not in examples or rank<examples[cat]['review_rank_sha256']:examples[cat]=candidate
                count=sum(v for (j,p),v in invalid.items() if p==entry['pass_id'])
                require(count==EXPECTED[entry['pass_id']],'pass invalid count mismatch')
                print(entry['pass_id'],count,'invalid outputs categorized.',flush=True)
    finally:
        for f in handles.values():f.close()
    require(len(seen)==307168 and sum(invalid.values())==118739,'population mismatch')
    judges=sorted(composition['per_judge']);passes=list(EXPECTED)
    summaries=[]
    for j in ['ALL']+judges:
        n=sum(v for (jj,p),v in totals.items() if j=='ALL' or jj==j)
        ni=sum(v for (jj,p),v in invalid.items() if j=='ALL' or jj==j)
        summaries.append({'judge':j,'total_production_calls':n,'invalid_calls':ni,'invalid_rate':ni/n,
                          **{rec:sum(v for (jj,p,rr),v in rc.items() if (j=='ALL' or jj==j) and rr==rec) for rec in REC}})
    table('invalid_output_forensic_summary_v1',summaries)
    byjudge=[];bypass=[];recover=[]
    for j in ['ALL']+judges:
        denom=sum(v for (jj,p),v in invalid.items() if j=='ALL' or jj==j)
        prod=sum(v for (jj,p),v in totals.items() if j=='ALL' or jj==j)
        for cat in classifier.CATEGORIES:
            n=sum(v for (jj,p,c),v in pc.items() if (j=='ALL' or jj==j) and c==cat)
            nf=sum(v for (jj,p,c),v in fc.items() if (j=='ALL' or jj==j) and c==cat)
            byjudge.append({'judge':j,'failure_category':cat,'primary_count':n,'primary_rate_among_invalid':n/denom,
                            'all_flags_count':nf,'all_flags_rate_among_invalid':nf/denom,'invalid_denominator':denom,
                            'production_denominator':prod,'primary_rate_among_production':n/prod})
        for rec in REC:
            n=sum(v for (jj,p,r),v in rc.items() if (j=='ALL' or jj==j) and r==rec)
            recover.append({'judge':j,'pass':'ALL','recoverability':rec,'count':n,'rate_among_invalid':n/denom,
                            'invalid_denominator':denom,'production_denominator':prod,'rate_among_production':n/prod})
    for j in judges:
        for p in passes:
            denom=invalid[(j,p)];prod=totals[(j,p)]
            for cat in classifier.CATEGORIES:
                n=pc[(j,p,cat)];nf=fc[(j,p,cat)]
                bypass.append({'judge':j,'pass':p,'failure_category':cat,'primary_count':n,
                               'primary_rate_among_invalid':n/denom if denom else None,'all_flags_count':nf,
                               'all_flags_rate_among_invalid':nf/denom if denom else None,
                               'invalid_denominator':denom,'production_denominator':prod})
            for rec in REC:
                n=rc[(j,p,rec)]
                recover.append({'judge':j,'pass':p,'recoverability':rec,'count':n,
                                'rate_among_invalid':n/denom if denom else None,'invalid_denominator':denom,
                                'production_denominator':prod,'rate_among_production':n/prod})
    table('invalid_output_failure_categories_by_judge_v1',byjudge)
    table('invalid_output_failure_categories_by_pass_v1',bypass)
    table('invalid_output_recoverability_v1',recover)
    length_rows=[]
    for (j,p,status),hist in sorted(lengths.items()):
        n=sum(hist.values());cap=sum(v for (l,c,s,e),v in hist.items() if c)
        length_rows.append({'judge':j,'pass':p,'original_parser_status':status,'calls':n,
            'mean_continuation_tokens':sum(l*v for (l,c,s,e),v in hist.items())/n,
            'min_continuation_tokens':min(l for l,c,s,e in hist),'max_continuation_tokens':max(l for l,c,s,e in hist),
            'cap_hit_count':cap,'cap_hit_rate':cap/n,'native_eos_count':sum(v for (l,c,s,e),v in hist.items() if s=='native_eos'),
            'max_new_tokens_stop_count':sum(v for (l,c,s,e),v in hist.items() if s=='max_new_tokens'),
            'empty_generation_count':sum(v for (l,c,s,e),v in hist.items() if e),
            'truncated_primary_count':pc[(j,p,'TRUNCATED_OUTPUT')] if status=='model_invalid' else None})
    table('invalid_output_length_termination_v1',length_rows)
    write('invalid_output_representative_examples_v1.json',{'selection':'minimum SHA256 rank per primary category; no correctness used',
          'raw_responses_verbatim':True,'categories_absent':[c for c in classifier.CATEGORIES if c not in examples],
          'examples':[examples[c] for c in classifier.CATEGORIES if c in examples]})
    selected={x['call_id']:x for group in sample.values() for x in group}
    selected.update({x['call_id']:x for x in other})
    validation=list(sorted(selected.values(),key=lambda x:x['review_rank_sha256']))
    blinded=[];answerkey=[]
    for i,x in enumerate(validation,1):
        rid=f'forensic_review_{i:05d}'
        blinded.append({'review_id':rid,'raw_response':x['raw_response'],'human_primary_failure_reason':None,
                        'human_recoverability':None,'reviewer_id':None,'notes':None})
        answerkey.append({'review_id':rid,**{k:v for k,v in x.items() if k!='raw_response'}})
    write('invalid_output_human_validation_blinded_sample_v1.json',blinded)
    write('invalid_output_human_validation_automated_key_v1.json',answerkey)
    write('invalid_output_human_validation_v1.json',{'status':'PENDING_ACTUAL_HUMAN_REVIEW',
        'design':'Five lowest SHA256-ranked calls per observed judge/pass/primary-category stratum, or census for smaller strata; census of OTHER added. Automated labels and judge/pass hidden in blinded sample.',
        'sample_size':len(blinded),'observed_strata':len(sample),'other_census_count':len(other),
        'reviewed_by_human':0,'primary_category_agreement':None,'recoverability_agreement':None,'disagreements':None,
        'agreement_plan':'Report exact agreements and disagreements overall and per stratum; any systematic error requires a versioned taxonomy revision, new freeze and full rerun. These are diagnostic labels, never scientific predictions.',
        'completion_gate':'A human must complete and sign the blinded sample; agent review cannot stand in for human validation.'})
    deep=[]
    for j in ['gemma3_12b','phi_4']:
        rows=[x for x in byjudge if x['judge']==j and x['primary_count']]
        deep.append({'judge':j,'total_calls':composition['per_judge'][j],'invalid_calls':sum(invalid[(j,p)] for p in passes),
                     'primary_category_counts':rows,'recoverability':[x for x in recover if x['judge']==j],
                     'pass_categories':[x for x in bypass if x['judge']==j and x['primary_count']],
                     'length_termination':[x for x in length_rows if x['judge']==j],
                     'strict_parser_rule':'A fenced/prose-wrapped object is not a bare JSON document; exact keys, exact string labels, unique keys and one label each are also required.',
                     'interpretation_note':'Complete category counts and termination evidence govern; no recovered scientific performance was calculated.'})
    write('invalid_output_gemma_phi_diagnostic_v1.json',deep)
    global_recovered=summaries[0]['RECOVERABLE_UNAMBIGUOUS']
    recommendation='RELAXED_PARSER_SENSITIVITY_JUSTIFIED' if global_recovered/sum(invalid.values())>=spec['recommendation_minimum_recoverable_fraction'] else 'RELAXED_PARSER_SENSITIVITY_NOT_JUSTIFIED'
    write('invalid_output_relaxed_parser_recommendation_v1.json',{
        'recommendation':recommendation,'provisional_until_human_validation':True,
        'reason':f'{global_recovered} invalid outputs have agreement of two independent raw-only procedures.',
        'proposed_transformation_classes_only':['remove a single complete Markdown code fence enclosing one otherwise-contract-valid object',
             'isolate one otherwise-contract-valid object surrounded by prose with no competing assignment',
             'consider separately enumerated key/label aliases only after human validation',
             'consider a separately frozen complete two-clause plain-text assignment grammar'],
        'relaxed_parser_created':False,'scientific_performance_under_relaxed_parser':'NOT CALCULATED',
        'next_step':'FREEZE RELAXED-PARSER SENSITIVITY PROTOCOL BEFORE COMPUTING RECOVERED PERFORMANCE' if recommendation.endswith('_JUSTIFIED') and not recommendation.endswith('_NOT_JUSTIFIED') else 'INTERPRET PRIMARY ANALYSIS WITHOUT RELAXED-PARSER SENSITIVITY'})
    accounting={'diagnostic_id':'POSTHOC_INVALID_OUTPUT_DIAGNOSTIC_V1','status':'AUTOMATED_CATEGORIZATION_COMPLETE_HUMAN_VALIDATION_PENDING',
        'total_production_calls':len(seen),'invalid_calls':sum(invalid.values()),'expected_invalid_calls':118739,
        'invalid_calls_accounted':'118739 / 118739','per_pass_invalid':{p:sum(invalid[(j,p)] for j in judges) for p in passes},
        'raw_records_verified':raw_checked,'valid_records_in_individual_diagnostic':0,'original_statuses_preserved':True,
        'production_valid_status_name':'model_valid (the authoritative production spelling of parser-valid)',
        'primary_results':'UNCHANGED','scientific_performance_under_relaxed_parser':'NOT CALCULATED',
        'taxonomy_sha256':sha(SPEC),'snapshot_sha256':sha(OUT/'invalid_output_input_bindings_v1.json'),
        'human_validation_status':'PENDING_ACTUAL_HUMAN_REVIEW','timestamp_utc':datetime.now(timezone.utc).isoformat()}
    for p,h in snapshot.items():require(sha(ROOT/p)==h,'input changed during diagnostic: '+p)
    write('invalid_output_forensic_accounting_v1.json',accounting)
    print(json.dumps(summaries,indent=2),flush=True)
    print('Human review pending. No completion manifest issued.',flush=True)

if __name__=='__main__':main()
