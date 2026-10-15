#!/usr/bin/env python3
"""Independent source hydration/semantic identity and production output audit.

Does not import the analyzer, bridge projections, or analyzer calculations.
Reuses the frozen *independent* auditor's independently written reference formulas,
not its synthetic-only entry point. Production sufficient counts are built here.
validation_only never selects a predicted review or computes a semantic metric.
"""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import itertools
import math
from pathlib import Path
import random
import resource
import maideup_pairwise_primary_v1_analysis_compatibility as io
import audit_maideup_pairwise_primary_v1_analysis as reference

c=io.c

def source_calls(composition,trials):
    """Own source/index reader and payload assembly, independent of bridge."""
    for entry in composition['pass_artifacts']:
        namespace_handles={}
        try:
            with io.path(entry['canonical_terminal_index_path']).open('rb') as index_stream:
                for number,index_bytes in enumerate(index_stream,1):
                    index=c.r.p.strict_json(index_bytes.decode())
                    ledger=index['raw_ledger_path']
                    if ledger not in namespace_handles:
                        namespace_handles[ledger]=io.path(ledger).open('rb')
                    stream=namespace_handles[ledger]
                    stream.seek(index['raw_byte_offset']);raw=stream.read(index['raw_byte_length'])
                    io.require(hashlib.sha256(raw).hexdigest()==index['raw_record_sha256'],
                               'independent: raw byte pointer')
                    record=c.r.p.strict_json(raw.decode())
                    io.require(hashlib.sha256(io.canonical(record)).hexdigest()==index['terminal_record_sha256'],
                               'independent: terminal provenance')
                    trial=trials[record['trial_id']]
                    io.require(record['event']==record['runtime_status']=='completed_generation'
                               and record['infrastructure_error'] is None,'independent: unresolved infrastructure')
                    io.require(record['scientific_use'] is True and record['canary_only'] is False
                               and record.get('qualification_only',False) is False,'independent: contamination')
                    for key in set(record)&set(index):
                        io.require(record[key]==index[key],'independent: index/terminal mismatch')
                    io.require(record['pass_id']==entry['pass_id'] and record['judge_id'] in c.JUDGES
                               and record['call_id']==record['judge_id']+'::'+trial['trial_id'],
                               'independent: source scientific membership')
                    for key in io.CALL_FIELDS:
                        if key not in ('call_id','judge_id'):
                            io.require(record[key]==trial[key],'independent: source field '+key)
                    io.require(record['applied_seed']==trial['decoding_seed'],'independent: source seed')
                    status=record['parser_status'];assignment=record['parsed_assignment']
                    io.require(status in ('model_valid','model_invalid'),'independent: terminal status')
                    if status=='model_invalid':io.require(assignment is None,'independent: repaired invalid')
                    else:
                        io.require(type(assignment) is dict and sorted(assignment)==['review_A','review_B']
                                   and sorted(assignment.values())==['AI GENERATED','HUMAN'],
                                   'independent: valid assignment representation')
                    # raw_decoded_response is opaque; never accessed or reparsed.
                    result={key:record[key] for key in io.CALL_FIELDS}
                    result.update({key:trial[key] for key in io.REVIEW_FIELDS})
                    result['parser_status']=status;result['parsed_assignment']=assignment
                    result['applied_seed']=record['applied_seed']
                    result['scientific_trial_sha256']=hashlib.sha256(io.canonical(trial)).hexdigest()
                    result['source']={
                        'index_path':entry['canonical_terminal_index_path'],
                        'index_sha256':entry['canonical_terminal_index_sha256'],
                        'index_row_number':number,'index_row_sha256':hashlib.sha256(index_bytes).hexdigest()}
                    for key in ('raw_ledger_path','raw_ledger_sha256','raw_byte_offset','raw_byte_length',
                                'raw_line_number','raw_record_sha256','terminal_record_sha256','attempt_id',
                                'raw_response_sha256','continuation_sha256'):
                        result['source'][key]=index[key]
                    yield result
        finally:
            for stream in namespace_handles.values():stream.close()

def compare_call(source,projected):
    io.require(set(projected)==io.PAYLOAD_FIELDS,'independent: projected schema')
    for key in io.PAYLOAD_FIELDS:
        io.require(projected[key]==source[key],'independent: semantic payload drift: '+key)

def identity_scan(source,projection,pair_count,receipts=None):
    units={};counts=Counter();preserved=0;valid=0;source_digest=hashlib.sha256();projection_digest=hashlib.sha256()
    marker=object()
    for expected,actual in itertools.zip_longest(source,projection,fillvalue=marker):
        io.require(expected is not marker and actual is not marker,'independent: missing/extra call')
        compare_call(expected,actual)
        p,j,pass_id=expected['pair_id'],expected['judge_id'],expected['pass_id']
        unit=(p,j);bit=1<<c.PASSES.index(pass_id)
        io.require(not units.get(unit,0)&bit,'independent: duplicate call/unit')
        units[unit]=units.get(unit,0)|bit;preserved+=1
        valid+=expected['parser_status']=='model_valid';counts[(j,pass_id,expected['parser_status'])]+=1
        source_digest.update(io.canonical(expected));projection_digest.update(io.canonical(actual))
    io.require(preserved==32*pair_count and len(units)==8*pair_count and set(units.values())=={15},
               'independent: population accounting')
    io.require(all(sum(counts[(j,p,s)] for s in ('model_valid','model_invalid'))==pair_count
                   for p in c.PASSES for j in c.JUDGES),'independent: per judge/pass universe')
    if receipts:
        for receipt in receipts:
            p=receipt['pass_id'];operational={v['judge']:v for v in receipt['per_judge']}
            for j in c.JUDGES:
                for status,key in (('model_valid','parser_valid'),('model_invalid','model_invalid')):
                    io.require(counts[(j,p,status)]==operational[j.split('::')[1]][key],
                               'independent: operational invalid identity')
    return {'status':'PASS','calls_preserved':preserved,'parser_statuses_preserved':preserved,
            'valid_parsed_assignments_preserved':valid,'invalid_without_assignment_preserved':preserved-valid,
            'seeds_preserved':preserved,'orientation_repeat_preserved':preserved,
            'review_identities_preserved':preserved,'source_evidence_bindings_preserved':preserved,
            'complete_pair_judge_units':len(units),'missing':0,'duplicates':0,
            'source_semantic_payload_sha256':source_digest.hexdigest(),
            'compatibility_semantic_payload_sha256':projection_digest.hexdigest(),
            'production_scientific_metrics_calculated':False}

def validate(manifest_path=io.REPORT/'projection/compatibility_input_manifest_v1.json'):
    composition,bundles=io.source_bindings();pairs,trials=io.manifests()
    manifest=io.read(manifest_path)
    io.require(manifest['status']=='PRODUCTION_ANALYSIS_INPUT_VALIDATED_NO_METRICS_RUN'
               and manifest['calls']==307168 and manifest['complete_pair_judge_units']==76792,
               'independent: validation manifest')
    io.require(manifest['bootstrap']==io.read(c.CONTRACT)['bootstrap']
               and manifest['output_schemas']==io.read(c.CONTRACT)['output_schemas'],
               'independent: scientific contract drift')
    io.bind(manifest['projection']['path'],manifest['projection']['sha256'])
    report=identity_scan(source_calls(composition,trials),
                         (row for _,_,row in io.rows(manifest['projection']['path'])),len(pairs),
                         [receipt for _,receipt,_ in bundles])
    report.update(production_composition_sha256=io.COMPOSITION_SHA,
                  analysis_freeze_sha256=io.V1[str(c.FREEZE)],
                  validation_manifest_sha256=io.sha(io.path(manifest_path)),
                  production_scientific_results='NOT CALCULATED',
                  production_bootstrap_replicates_executed=0,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    return report

def reference_counts(pairs,calls):
    """Production sufficient counts, independently mapped from SOURCE assignments.

    This function is never called by validation_only.
    """
    outcomes=defaultdict(dict)
    for row in calls:
        p,j,pass_id=row['pair_id'],row['judge_id'],row['pass_id']
        assignment=row['parsed_assignment']
        position=None if assignment is None else ('A' if assignment['review_A']=='AI GENERATED' else 'B')
        io.require(pass_id not in outcomes[(p,j)],'independent: duplicate metric input')
        outcomes[(p,j)][pass_id]=position
    totals={}
    for pid in sorted(pairs):
        pair=pairs[pid]
        for judge in c.JUDGES:
            observations=outcomes[(pid,judge)]
            io.require(set(observations)==set(c.PASSES),'independent: incomplete metric unit')
            positions=[observations[p] for p in c.PASSES]
            identities=[None if v is None else pair[('o2' if i==1 else 'o1')+'_review_'+v+'_record_id']
                        for i,v in enumerate(positions)]
            valid=[value is not None for value in identities];both=valid[0] and valid[1]
            same=both and identities[0]==identities[1];correct=valid[0] and identities[0]==pair['ai_record_id']
            cc=int(same and correct);cw=int(same and not correct)
            ap=int(both and not same and positions[0]==positions[1]=='A')
            bp=int(both and not same and positions[0]==positions[1]=='B')
            io.require(cc+cw+ap+bp==int(both),'independent: swap partition')
            trip=valid[0] and valid[2] and valid[3]
            repeats=[]
            for first,second in ((0,2),(0,3),(2,3)):
                evaluable=valid[first] and valid[second]
                repeats.extend((int(evaluable and identities[first]==identities[second]),int(evaluable)))
            values=[1,*map(int,valid),int(correct),cc,cw,ap,bp,positions[:2].count('A'),int(trip),
                    int(trip and identities[0]==identities[2]==identities[3]),*repeats]
            for key in reference.keys(pair,judge):
                target=totals.setdefault(key,[0]*19)
                for n,value in enumerate(values):target[n]+=value
    return totals

def metric_rows(totals):
    expected={key:reference.reference_row(values,key[2],key[0]=='primary') for key,values in totals.items()}
    family=[expected[('primary','ALL',j)]['directional_exact_p'] for j in c.JUDGES]
    for j,p in zip(c.JUDGES,reference.holm_reference(family)):
        expected[('primary','ALL',j)]['directional_holm_p']=p
    return expected

def audit_bootstrap_structure(boot,ci_rows,pairs,keys):
    contract=io.read(c.CONTRACT)['bootstrap'];replicates=contract['replicates']
    io.require(boot['scope']=='PRODUCTION' and boot['seed']==contract['seed']
               and boot['replicates']==replicates and boot['resample_unit']=='pair_id'
               and boot['strata']==contract['strata'],'independent: bootstrap configuration')
    strata=defaultdict(list)
    for pid in sorted(pairs):
        pair=pairs[pid];strata[tuple(pair[f] for f in contract['strata'])].append(pid)
    rng=random.Random(contract['seed']);digest=hashlib.sha256();first=[]
    for iteration in range(replicates):
        draw=[]
        for key in sorted(strata):
            members=strata[key]
            draw.extend(members[rng.randrange(len(members))] for _ in members)
        digest.update(io.canonical(draw))
        if iteration<3:first.append(draw)
    io.require(boot['sample_pair_ids_sha256']==digest.hexdigest() and boot['first_three_samples']==first,
               'independent: bootstrap deterministic pairing')
    expected={(facet,subgroup,judge,metric) for facet,subgroup,judge in keys for metric in reference.METRICS}
    seen=set()
    for row in ci_rows:
        key=tuple(row[f] for f in ('facet','subgroup','judge_id','metric'))
        io.require(key in expected and key not in seen,'independent: CI identity');seen.add(key)
        defined=row['defined_replicates'];undefined=row['undefined_replicates']
        io.require(type(defined) is int and type(undefined) is int and min(defined,undefined)>=0
                   and defined+undefined==row['requested_replicates']==replicates,'independent: undefined CI accounting')
        if defined==0:
            io.require(row['lower'] is None and row['upper'] is None and row['reason']=='NO_DEFINED_REPLICATES',
                       'independent: undefined CI bounds')
        else:
            low,high=row['lower'],row['upper'];minimum=-1 if row['metric']=='D' else 0
            io.require(isinstance(low,(int,float)) and isinstance(high,(int,float))
                       and math.isfinite(low) and math.isfinite(high) and minimum<=low<=high<=1
                       and row['reason'] is None,'independent: CI structure')
    io.require(seen==expected and ci_rows==boot['intervals'],'independent: missing/disagreeing CIs')
    io.require(boot['paired_differences']==[],'independent: unfrozen extra comparisons')
    return {'status':'PASS','ci_rows':len(seen),'seed':contract['seed'],'replicates':replicates,
            'all_pair_draws_independently_verified':True,'ci_structure_verified':True,
            'percentile_values_independently_recomputed':False}

def audit_results(directory):
    """Future execution gate only: source metrics + full deterministic draws + CI structure."""
    validation=validate();composition,_=io.source_bindings();pairs,trials=io.manifests()
    totals=reference_counts(pairs,source_calls(composition,trials));expected=metric_rows(totals)
    contract=io.read(c.CONTRACT);directory=io.path(directory);verified=0
    names={'pairwise_primary_judge_summary_v1':'primary','pairwise_primary_swap_decomposition_v1':'swap',
           'pairwise_primary_by_language_v1':'language','pairwise_primary_by_generator_v1':'assigned_generator',
           'pairwise_primary_by_sentiment_v1':'sentiment','pairwise_primary_by_city_v1':'city_name',
           'pairwise_primary_by_self_nonself_v1':'judge_generator_match','pairwise_primary_bootstrap_ci_v1':'ci'}
    ci_rows=None
    for name,facet in names.items():
        obj=io.read(directory/(name+'.json'));columns=contract['output_schemas'][name]['columns']
        seen=set();expected_keys=set(expected) if facet=='ci' else {
            key for key in expected if key[0]==('primary' if facet in ('primary','swap') else facet)}
        for row in obj['rows']:
            io.require(set(row)==set(columns),'independent: output schema')
            if facet=='ci':continue
            key=('primary','ALL',row['judge_id']) if facet in ('primary','swap') else (facet,row['subgroup'],row['judge_id'])
            io.require(key in expected_keys and key not in seen,'independent: table membership');seen.add(key)
            target=expected[key] if facet=='primary' else dict(expected[key],subgroup=key[1])
            reference.compare(row,target);verified+=1
            io.require(target['F1_AI']==target['accuracy']==target['precision_AI']==target['recall_AI']
                       ==target['pairwise_accuracy'],'independent: forced choice invariant')
            io.require(target['TP']==target['TN'] and target['FP']==target['FN'],'independent: confusion invariant')
        if facet!='ci':io.require(seen==expected_keys,'independent: table coverage')
        else:ci_rows=obj['rows']
        with (directory/(name+'.csv')).open(newline='') as stream:
            reader=csv.DictReader(stream);io.require(reader.fieldnames==columns,'independent: CSV schema')
            io.require(list(reader)==[{k:'NA' if v is None else str(v) for k,v in row.items()} for row in obj['rows']],
                       'independent: CSV/JSON mismatch')
        verify_provenance(obj['provenance'])
    account=io.read(directory/'pairwise_primary_analysis_accounting_v1.json')
    io.require(account['scope']=='PRODUCTION' and account['status']=='PASS' and account['pairs']==9599
               and account['terminal_calls']==307168 and all(account[k]==0 for k in
                   ('unresolved_infrastructure','missing','duplicates')),'independent: result accounting')
    io.require(account['calls_per_judge']=={j:38396 for j in c.JUDGES}
               and account['calls_per_pass']=={p:76792 for p in c.PASSES},'independent: result cell accounting')
    verify_provenance(account['provenance'])
    boot=audit_bootstrap_structure(io.read(directory/'bootstrap_evidence_v1.json'),ci_rows,pairs,expected)
    return {'status':'PASS','source_identity':validation,'metric_rows_verified':verified,'bootstrap':boot,
            'F1_accuracy_invariant':'PASS','main_analyzer_metric_functions_reused':False,
            'independent_reference_engine_sha256':io.V1['scripts/audit_maideup_pairwise_primary_v1_analysis.py'],
            'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}

def verify_provenance(provenance):
    composition=io.read(io.COMPOSITION)
    expected={
        'experiment_id':c.r.p.EXPERIMENT_ID,'synthetic_only':False,
        'production_composition_sha256':io.COMPOSITION_SHA,
        'analysis_freeze_sha256':io.V1[str(c.FREEZE)],
        'analysis_code_sha256':io.V1['scripts/analyze_maideup_pairwise_primary_v1.py'],
        'analysis_contract_sha256':io.V1[str(c.CONTRACT)],
        'bootstrap_seed':c.SEED,'bootstrap_replicates':c.REPLICATES,
        'pass_receipt_sha256':dict(zip(c.PASSES,io.RECEIPT_SHAS)),
        'canonical_terminal_index_sha256':dict(zip(c.PASSES,io.INDEX_SHAS))}
    for name in ('pair_manifest_sha256','pair_freeze_sha256','checkpoint4_manifest_sha256',
                 'checkpoint5_manifest_sha256','checkpoint6_manifest_sha256','scientific_trial_manifest_sha256'):
        paths={'pair_manifest_sha256':c.r.c4.PAIR_REL,'pair_freeze_sha256':c.r.c4.DATA_REL/'pair_manifest_freeze_v1.json',
               'checkpoint4_manifest_sha256':c.CONFIG/'checkpoint4_bundle_manifest_v1.json',
               'checkpoint5_manifest_sha256':c.CONFIG/'checkpoint5_runtime_qualification_manifest_v1.json',
               'checkpoint6_manifest_sha256':c.CONFIG/'checkpoint6_production_preflight_manifest_v1.json',
               'scientific_trial_manifest_sha256':c.SCIENCE}
        expected[name]=io.sha(io.path(paths[name]))
    freeze=io.path(c.CONFIG/'analysis_compatibility_amendment_freeze_v1.json')
    expected['compatibility_amendment_freeze_sha256']=io.sha(freeze)
    for key,value in expected.items():io.require(provenance[key]==value,'independent: result provenance '+key)
    io.require(provenance['timestamp_utc'] and provenance['environment'],'independent: execution environment')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('validation_only','results'),default='validation_only')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--results',type=Path,default=Path('results/maideup_pairwise_primary_v1/analysis_v1'))
    args=parser.parse_args()
    if args.mode=='results':
        io.require(io.path(c.CONFIG/'analysis_execution_authorization_amendment_v1.json').is_file(),
                   'independent: later execution authorization absent')
        report=audit_results(args.results)
    else:report=validate()
    io.publish(args.output,report)
    print({'status':report['status'],'mode':args.mode,'peak_rss_mib':report['peak_rss_mib']})

if __name__=='__main__':main()
