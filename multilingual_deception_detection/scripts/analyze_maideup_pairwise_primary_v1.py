#!/usr/bin/env python3
"""Frozen forced-choice analysis. C7 exercises only synthetic reconciled chains."""
import argparse
from array import array
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import random
import datetime
import maideup_pairwise_primary_v1_analysis_contract as c

STATES = ('content_consistent_correct','content_consistent_incorrect','A_position_preference','B_position_preference')
FACETS = ('language','assigned_generator','sentiment','city_name','judge_generator_match')
CI_METRICS = ('swap_consistency','P_A','D','test_retest','F1_AI','accuracy','swap_robust_accuracy','model_invalid_rate','end_to_end_correctness','end_to_end_swap_reliability','end_to_end_test_retest')
COUNT_FIELDS = ('pairs','v1','v2','v3','v4','correct','CC_correct','CC_incorrect','A_pref','B_pref','A_selected','triplets','stable','agree12','den12','agree13','den13','agree23','den23')

def ratio(n,d):
    return n/d if d else None

def exact_binomial(a,b):
    c.require(type(a) is int and type(b) is int and a>=0 and b>=0, 'binomial integer counts')
    n=a+b
    if not n:return None
    # At p=.5 probability ordering is symmetric: exactly twice the smaller tail.
    k=min(a,b);term=1;total=1
    for i in range(1,k+1):
        term=term*(n-i+1)//i;total+=term
    return float(min(Fraction(1), Fraction(2*total, 1<<n)))

def holm(values):
    """Eight-member primary family. Undefined tests occupy slots with p=1."""
    c.require(len(values)==8, 'Holm primary family must contain eight judges')
    order=sorted(range(8), key=lambda i:(1.0 if values[i] is None else values[i],i))
    result=[None]*8;running=0.0
    for rank,i in enumerate(order):
        p=values[i]
        if p is not None:
            c.require(0<=p<=1, 'invalid p-value')
            running=max(running,min(1.0,(8-rank)*p));result[i]=running
    return result

def reject_contamination(row):
    c.require(row.get('qualification_only',False) is False and row.get('canary_only') is False and row.get('scientific_use') is True, 'qualification/canary/non-scientific contamination')

def semantic(row,trial):
    reject_contamination(row)
    status=row['parser_status'];assignment=row['parsed_assignment']
    c.require(status in ('model_valid','model_invalid'), 'unresolved infrastructure outcome')
    if status=='model_invalid':
        c.require(assignment is None, 'invalid prediction cannot be repaired')
        return {'ai_selected_position':None,'ai_selected_record_id':None,'ai_selected_source':None}
    c.require(type(assignment) is dict and set(assignment)=={'review_A','review_B'} and set(assignment.values())=={'HUMAN','AI GENERATED'}, 'invalid forced choice')
    pos='A' if assignment['review_A']=='AI GENERATED' else 'B'
    c.require({trial['review_A_source'],trial['review_B_source']}=={'HUMAN','AI'}, 'ground truth requires one AI and one HUMAN')
    return {'ai_selected_position':pos,'ai_selected_record_id':trial['review_'+pos+'_record_id'],'ai_selected_source':trial['review_'+pos+'_source']}

def _receipt_precheck(composition, synthetic):
    scope='SYNTHETIC' if synthetic else 'PRODUCTION'
    c.require(composition['schema_version']=='maideup_pairwise_primary_production_composition_v1' and composition['experiment_id']==c.r.p.EXPERIMENT_ID, 'composition identity')
    c.require(composition['status']=='PASS' and composition['scope']==scope, 'composition status/scope')
    c.require(composition['production_version']==c.r.VERSION, 'composition production version')
    c.require(composition['upstream']==c.UPSTREAM, 'composition upstream bindings')
    entries=composition['passes']
    c.require(len(entries)==4 and tuple(x['pass_id'] for x in entries)==c.PASSES, 'all four ordered passes required')
    paths=[]
    # Presence and receipt validity for all four passes precede terminal parsing.
    for entry in entries:
        path=c.safe_path(entry['receipt_path'])
        c.require(path.is_file(), 'missing independent PASS receipt')
        c.require(c.r.c4.file_sha(path)==entry['receipt_sha256'], 'receipt hash drift')
        receipt=c.r.c4.read_json(path)
        c.require(receipt['schema_version']=='maideup_pairwise_primary_pass_reconciliation_receipt_v1' and receipt['experiment_id']==c.r.p.EXPERIMENT_ID and receipt['production_version']==c.r.VERSION, 'receipt identity')
        c.require(receipt['status']=='PASS' and receipt['scope']==scope and receipt['pass_id']==entry['pass_id'], 'receipt scope/pass/status')
        expected=composition['pair_count']*8
        counts=receipt['counts']
        for name in ('expected','terminal_completed'):c.require(counts[name]==expected, 'receipt incomplete')
        for name in ('terminal_infrastructure_failure','missing','duplicate_terminal','conflicting_completed','wrong_pass','wrong_judge','wrong_seed','wrong_fingerprint','wrong_prompt_input'):
            c.require(counts[name]==0, 'receipt accounting failure: '+name)
        c.require(counts['parser_valid']+counts['parser_invalid']==expected and receipt['accounted']==expected, 'receipt parser accounting')
        bindings={'call_manifest_sha256':c.UPSTREAM[str(c.r.CALL_REL)],'job_unit_manifest_sha256':c.UPSTREAM[str(c.r.UNIT_REL)],'production_contract_sha256':c.r.c4.file_sha(c.ROOT/c.r.CONTRACT_REL),'runner_sha256':c.r.c4.file_sha(c.ROOT/'scripts/run_maideup_pairwise_primary_v1_production.py'),'reconciliation_script_sha256':c.r.c4.file_sha(c.ROOT/'scripts/reconcile_maideup_pairwise_primary_v1_production_pass.py'),'model_fingerprints':{j:m['model_fingerprint_sha256'] for j,m in c.r.model_bindings().items()}}
        for key,value in bindings.items():c.require(receipt[key]==value, 'receipt binding mismatch: '+key)
        index=c.safe_path(receipt['canonical_terminal_index_path'])
        if not synthetic:
            expected_dir=(c.ROOT/c.r.PRODUCTION_REL/entry['pass_id']/'reconciliation').resolve()
            c.require(path.parent==expected_dir and index.parent==expected_dir, 'production reconciliation namespace')
        c.require(index.is_file() and c.r.c4.file_sha(index)==receipt['canonical_terminal_index_sha256'], 'terminal index drift')
        inventory={}
        for item in receipt['raw_inventory']:
            raw=c.safe_path(item['path'])
            allowed=(c.ROOT/(c.FIXTURES if synthetic else c.r.PRODUCTION_REL/entry['pass_id'])).resolve()
            c.require(raw.is_relative_to(allowed), 'raw inventory contamination')
            c.require(str(raw) not in inventory, 'duplicate inventory path')
            c.require(c.r.c4.file_sha(raw)==item['sha256'], 'reconciled raw evidence drift')
            inventory[str(raw)]=item['sha256']
        paths.append((entry['pass_id'],receipt,index,inventory))
    return paths

def load_chain(path, synthetic=False):
    """Only indexed, hash-bound completed terminals enter the analysis.

    Journals are scanned one segment at a time solely to hydrate reconciled index
    pointers. Unindexed attempts never define predictions or denominators.
    """
    path=Path(path).resolve()
    if synthetic:c.require(path.is_relative_to((c.ROOT/c.FIXTURES).resolve()), 'synthetic input namespace')
    else:c.require(path==(c.ROOT/c.COMPOSITION).resolve(), 'fixed production composition path required')
    composition=c.r.c4.read_json(path)
    c.require(tuple(composition['judge_ids'])==c.JUDGES, 'all eight frozen judges required')
    c.require(type(composition['pair_count']) is int and composition['pair_count']>0, 'pair count')
    if not synthetic:c.require(composition['pair_count']==9599, 'production pair universe')
    passes=_receipt_precheck(composition,synthetic)
    manifests={}
    for key in ('pair_manifest','scientific_trial_manifest'):
        binding=composition[key];p=c.safe_path(binding['path'])
        c.require(c.r.c4.file_sha(p)==binding['sha256'], 'scientific manifest drift')
        if synthetic:c.require(p.is_relative_to((c.ROOT/c.FIXTURES).resolve()), 'synthetic provenance namespace')
        else:c.require(p==c.ROOT/(c.r.c4.PAIR_REL if key=='pair_manifest' else c.SCIENCE), 'frozen provenance path')
        manifests[key]=p
    pairs={}
    for pair in c.r.c4.jsonl(manifests['pair_manifest']):
        c.require(pair['pair_id'] not in pairs and pair['human_record_id']!=pair['ai_record_id'], 'duplicate pair/source')
        pairs[pair['pair_id']]=dict(pair,judges={j:{} for j in c.JUDGES})
    c.require(len(pairs)==composition['pair_count'] and len({p['target_id'] for p in pairs.values()})==len(pairs), 'pair/target population')
    trials={}
    for trial in c.r.c4.jsonl(manifests['scientific_trial_manifest']):
        pid=trial['pair_id'];tid=trial['trial_id'];pass_id=trial['pass_id']
        c.require(pid in pairs and tid not in trials and pass_id in c.PASSES, 'scientific trial identity')
        pair=pairs[pid];orientation='o2' if pass_id==c.PASSES[1] else 'o1'
        c.require(tid==pid+'::'+c.r.p.PASSES[c.PASSES.index(pass_id)][1], 'trial/pass mapping')
        for pos in ('A','B'):
            c.require(trial['review_'+pos+'_record_id']==pair[orientation+'_review_'+pos+'_record_id'] and trial['review_'+pos+'_source']==pair[orientation+'_review_'+pos+'_source'], 'trial/pair provenance')
        trials[tid]=trial
    c.require(len(trials)==4*len(pairs), 'four trials per pair required')
    seen=set();per_judge=Counter();per_pass=Counter()
    for pass_id,receipt,index,inventory in passes:
        pointers={};by_namespace=defaultdict(dict)
        for row in c.r.c4.jsonl(index):
            cid=row['call_id'];tid=row['trial_id'];j=row['judge_id']
            c.require(cid not in seen and cid not in pointers, 'duplicate/conflicting terminal call')
            c.require(tid in trials and j in c.JUDGES and row['pass_id']==pass_id==trials[tid]['pass_id'] and cid==j+'::'+tid, 'terminal call membership')
            c.require(row['parser_status'] in ('model_valid','model_invalid'), 'infrastructure terminal prohibited')
            namespace=c.safe_path(row['output_namespace'])
            if not synthetic:c.require(namespace==(c.ROOT/c.r.PRODUCTION_REL/pass_id/j.split('::')[1]).resolve(), 'wrong unit namespace')
            pointers[cid]=row;by_namespace[str(namespace)][cid]=row
        c.require(len(pointers)==len(pairs)*8, 'missing canonical terminals')
        parser_counts=Counter()
        for namespace,wanted in by_namespace.items():
            found=set()
            segments=sorted(p for p in inventory if Path(p).parent==Path(namespace) and Path(p).name.startswith('attempts_') and p.endswith('.jsonl'))
            c.require(segments, 'indexed terminal source absent')
            for segment in segments:
                # Frozen C6 reader recognizes preserved, receipt-bound partial tails.
                # Reading one selected segment never materializes its history.
                with Path(segment).open('rb') as f:
                    offset=0
                    for line in f:
                        if not line.endswith(b'\n'):
                            partial=Path(segment).with_suffix('.partial_receipt.json')
                            c.require(str(partial) in inventory and not f.read(1), 'unbound partial source')
                            proof=c.r.c4.read_json(partial)
                            c.require(proof['segment_sha256']==inventory[segment] and proof['valid_prefix_bytes']==offset and proof['partial_bytes']==len(line) and proof['partial_sha256']==hashlib.sha256(line).hexdigest(), 'partial receipt mismatch')
                            break
                        offset+=len(line);record=c.r.p.strict_json(line.decode())
                        if record.get('event')!='completed_generation':continue
                        cid=record.get('call_id')
                        c.require(cid in wanted and cid not in found, 'unindexed/duplicate completed terminal')
                        pointer=wanted[cid]
                        c.require(hashlib.sha256(c.r.canonical(record)).hexdigest()==pointer['terminal_record_sha256'], 'terminal record conflict')
                        for key in ('call_id','attempt_id','trial_id','judge_id','pass_id','output_namespace','parser_status','raw_response_sha256','continuation_sha256'):
                            c.require(record[key]==pointer[key], 'terminal/index identity drift')
                        trial=trials[record['trial_id']]
                        if not synthetic:
                            c.require(record['runtime_status']=='completed_generation' and record['infrastructure_error'] is None and record['applied_seed']==trial['decoding_seed'], 'terminal runtime/seed')
                            parsed=c.r.p.response_record(record['raw_decoded_response'])
                            c.require(parsed['status']==record['parser_status'] and parsed['parsed_output']==record['parsed_assignment'], 'parser provenance')
                        value=semantic(record,trial)
                        pair=pairs[trial['pair_id']];pair['judges'][record['judge_id']][pass_id]=value
                        found.add(cid);seen.add(cid);per_judge[record['judge_id']]+=1;per_pass[pass_id]+=1;parser_counts[record['parser_status']]+=1
            c.require(found==set(wanted), 'indexed terminal not found')
        c.require(parser_counts['model_valid']==receipt['counts']['parser_valid'] and parser_counts['model_invalid']==receipt['counts']['parser_invalid'], 'receipt parser counts differ')
    n=len(pairs)
    c.require(len(seen)==32*n and set(per_judge.values())=={4*n} and len(per_judge)==8 and set(per_pass.values())=={8*n}, 'final terminal accounting')
    c.require(composition['terminal_calls']==32*n, 'composition terminal count')
    for pair in pairs.values():
        for results in pair['judges'].values():c.require(set(results)==set(c.PASSES), 'missing pair/judge trial')
    provenance={'experiment_id':c.r.p.EXPERIMENT_ID,'synthetic_only':synthetic,'pair_manifest_sha256':composition['pair_manifest']['sha256'],'scientific_trial_manifest_sha256':composition['scientific_trial_manifest']['sha256'],'production_call_manifest_sha256':c.UPSTREAM[str(c.r.CALL_REL)],'checkpoint6_manifest_sha256':c.UPSTREAM[str(c.r.BUNDLE_REL)],'production_composition_sha256':c.r.c4.file_sha(path),'analysis_contract_sha256':c.r.c4.file_sha(c.ROOT/c.CONTRACT),'analysis_code_sha256':c.r.c4.file_sha(Path(__file__)),'bootstrap_seed':c.SEED,'bootstrap_replicates':c.REPLICATES,'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'environment':c.environment()}
    accounting={'scope':'SYNTHETIC' if synthetic else 'PRODUCTION','status':'PASS','pairs':n,'terminal_calls':32*n,'calls_per_judge':dict(per_judge),'calls_per_pass':dict(per_pass),'unresolved_infrastructure':0,'missing':0,'duplicates':0,'provenance':provenance}
    return [pairs[k] for k in sorted(pairs)],accounting

def contribution(pair,judge):
    x=[pair['judges'][judge][p] for p in c.PASSES]
    valid=[z['ai_selected_position'] is not None for z in x]
    swap=all(valid[:2]);same=swap and x[0]['ai_selected_record_id']==x[1]['ai_selected_record_id']
    correct=valid[0] and x[0]['ai_selected_source']=='AI'
    cc_correct=same and correct;cc_wrong=same and not correct
    ap=swap and not same and x[0]['ai_selected_position']==x[1]['ai_selected_position']=='A'
    bp=swap and not same and x[0]['ai_selected_position']==x[1]['ai_selected_position']=='B'
    c.require(sum((cc_correct,cc_wrong,ap,bp))==int(swap), 'swap states not exhaustive')
    trip=valid[0] and valid[2] and valid[3]
    stable=trip and len({x[i]['ai_selected_record_id'] for i in (0,2,3)})==1
    repeat=[]
    for a,b in ((0,2),(0,3),(2,3)):
        evaluable=valid[a] and valid[b];repeat.extend((int(evaluable and x[a]['ai_selected_record_id']==x[b]['ai_selected_record_id']),int(evaluable)))
    return tuple(map(int,(1,*valid,correct,cc_correct,cc_wrong,ap,bp,sum(z['ai_selected_position']=='A' for z in x[:2]),trip,stable,*repeat)))

def ci_values(t):
    n,v1,v2,v3,v4,correct,cc,cw,ap,bp,a,trip,stable,*_=t
    swap=cc+cw+ap+bp;orient=v1+v2
    return (ratio(cc+cw,swap),ratio(a,orient),ratio(2*a-orient,orient),ratio(stable,trip),ratio(correct,v1),ratio(correct,v1),ratio(cc,swap),ratio(4*n-v1-v2-v3-v4,4*n),ratio(correct,n),ratio(cc+cw,n),ratio(stable,n))

def summary(t,judge,tests=True):
    n,v1,v2,v3,v4,correct,cc,cw,ap,bp,a,trip,stable,a12,d12,a13,d13,a23,d23=t
    swap=cc+cw+ap+bp;orient=v1+v2;invalid=4*n-v1-v2-v3-v4
    row={'judge_id':judge,'pairs':n,'total_production_calls':4*n,'valid_calls':4*n-invalid,'model_invalid_calls':invalid}
    row.update(dict(zip(CI_METRICS,ci_values(t))))
    metrics={'swap_consistency':(cc+cw,swap,n-swap),'P_A':(a,orient,2*n-orient),'D':(2*a-orient,orient,2*n-orient),'test_retest':(stable,trip,n-trip),'F1_AI':(2*correct,2*v1,n-v1),'accuracy':(2*correct,2*v1,n-v1),'swap_robust_accuracy':(cc,swap,n-swap),'model_invalid_rate':(invalid,4*n,0),'end_to_end_correctness':(correct,n,0),'end_to_end_swap_reliability':(cc+cw,n,0),'end_to_end_test_retest':(stable,n,0),'pairwise_accuracy':(correct,v1,n-v1),'P_B':(orient-a,orient,2*n-orient),'retest_R1_R2':(a12,d12,n-d12),'retest_R1_R3':(a13,d13,n-d13),'retest_R2_R3':(a23,d23,n-d23)}
    for metric,(num,den,excluded) in metrics.items():
        row[metric]=ratio(num,den);row[metric+'_numerator']=num;row[metric+'_denominator']=den;row[metric+'_excluded_invalid']=excluded
    for name,count in zip(STATES,(cc,cw,ap,bp)):
        row[name+'_count']=count;row[name+'_proportion']=ratio(count,swap);row[name+'_denominator']=swap;row[name+'_excluded_invalid']=n-swap
    row.update(TP=correct,TN=correct,FP=v1-correct,FN=v1-correct,precision_AI=ratio(correct,v1),recall_AI=ratio(correct,v1),A_pref_count=ap,B_pref_count=bp,directional_proportion=ratio(ap,ap+bp),directional_test_n=ap+bp,directional_exact_p=exact_binomial(ap,bp) if tests else None,directional_holm_p=None,directional_test_reason='NO_SWAP_INCONSISTENT_PAIRS' if ap+bp==0 else None,position_evaluable_pair_D=ratio(ap-bp,swap),pairs_either_orientation_invalid=n-swap)
    for pass_id,v in zip(c.PASSES,(v1,v2,v3,v4)):row['invalid_'+pass_id]=n-v
    c.require(sum(row[s+'_count'] for s in STATES)==swap and cc+cw==row['swap_consistency_numerator'], 'swap decomposition identity')
    c.require(row['F1_AI']==row['accuracy']==row['precision_AI']==row['recall_AI']==row['pairwise_accuracy'], 'forced-choice F1 identity')
    if swap:
        # Complete-pair D differs from primary D when only one orientation is valid.
        complete_a=cc+cw+2*ap
        c.require(Fraction(2*complete_a-2*swap,2*swap)==Fraction(ap-bp,swap), 'position decomposition identity')
    return row

def group_keys(pair,judge):
    return [('primary','ALL',judge)]+[(facet,('SELF' if judge.split('::')[1]==pair['assigned_generator'] else 'NONSELF') if facet=='judge_generator_match' else pair[facet],judge) for facet in FACETS]

def prepare(pairs):
    data=[];keys=set()
    for pair in pairs:
        entries=[]
        for judge in c.JUDGES:
            k=group_keys(pair,judge);keys.update(k);entries.append((contribution(pair,judge),k))
        data.append(entries)
    return data,sorted(keys)

def aggregate(data,keys,weights=None):
    totals={key:[0]*len(COUNT_FIELDS) for key in keys}
    for index,entries in enumerate(data):
        weight=1 if weights is None else weights.get(index,0)
        if not weight:continue
        for values,groups in entries:
            for key in groups:
                target=totals[key]
                for i,value in enumerate(values):
                    if value:target[i]+=weight*value
    return totals

def observed(pairs):
    data,keys=prepare(pairs);totals=aggregate(data,keys)
    rows={key:summary(t,key[2],tests=key[0]=='primary') for key,t in totals.items()}
    primary=[rows[('primary','ALL',j)] for j in c.JUDGES]
    for row,p in zip(primary,holm([x['directional_exact_p'] for x in primary])):row['directional_holm_p']=p
    return rows

def strata(pairs):
    result=defaultdict(list)
    for i,pair in enumerate(pairs):result[(pair['language'],pair['sentiment'],pair['assigned_generator'])].append(i)
    return [result[key] for key in sorted(result)]

def resamples(pairs,replicates=c.REPLICATES,seed=c.SEED):
    rng=random.Random(seed)
    for _ in range(replicates):
        yield [members[rng.randrange(len(members))] for members in strata(pairs) for _ in members]

def percentile(values,q):
    if not values:return None
    x=(len(values)-1)*q;lo=math.floor(x);hi=math.ceil(x)
    return values[lo]+(values[hi]-values[lo])*(x-lo)

def paired_delta(a,b):
    c.require(len(a)==len(b), 'paired bootstrap lengths differ')
    return [None if x is None or y is None or math.isnan(x) or math.isnan(y) else x-y for x,y in zip(a,b)]

def bootstrap(pairs,replicates=c.REPLICATES,seed=c.SEED,test_only=False,comparisons=()):
    c.require(test_only or (replicates==c.REPLICATES and seed==c.SEED), 'production bootstrap override forbidden')
    c.require(type(replicates) is int and replicates>0, 'bootstrap replicate count')
    data,keys=prepare(pairs)
    distributions={(key,metric):array('d') for key in keys for metric in CI_METRICS}
    digest=hashlib.sha256();first=[]
    for number,sample in enumerate(resamples(pairs,replicates,seed)):
        digest.update(c.r.canonical([pairs[i]['pair_id'] for i in sample]))
        if number<3:first.append([pairs[i]['pair_id'] for i in sample])
        totals=aggregate(data,keys,Counter(sample))
        for key,t in totals.items():
            for metric,value in zip(CI_METRICS,ci_values(t)):
                distributions[(key,metric)].append(float('nan') if value is None else value)
    intervals=[]
    def interval(values,identity):
        finite=sorted(v for v in values if v is not None and not math.isnan(v))
        return dict(identity,lower=percentile(finite,.025),upper=percentile(finite,.975),defined_replicates=len(finite),undefined_replicates=replicates-len(finite),requested_replicates=replicates,reason='NO_DEFINED_REPLICATES' if not finite else None)
    for (key,metric),values in sorted(distributions.items()):
        intervals.append(interval(values,{'facet':key[0],'subgroup':key[1],'judge_id':key[2],'metric':metric}))
    deltas=[]
    for a,b,metric in comparisons:
        c.require(a in c.JUDGES and b in c.JUDGES and metric in CI_METRICS,'paired comparison identity')
        values=paired_delta(distributions[(('primary','ALL',a),metric)],distributions[(('primary','ALL',b),metric)])
        deltas.append(interval(values,{'judge_A':a,'judge_B':b,'metric':metric,'direction':'judge_A - judge_B'}))
    distribution_hash=hashlib.sha256()
    for key,values in sorted(distributions.items()):
        distribution_hash.update(c.r.canonical(key))
        # Canonical serialization avoids machine byte order and NaN encodings.
        distribution_hash.update(c.r.canonical([None if math.isnan(x) else x for x in values]))
    return {'scope':'SYNTHETIC' if test_only else 'PRODUCTION','seed':seed,'replicates':replicates,'resample_unit':'pair_id','strata':['language','sentiment','assigned_generator'],'sample_pair_ids_sha256':digest.hexdigest(),'metric_replicates_sha256':distribution_hash.hexdigest(),'first_three_samples':first,'intervals':intervals,'paired_differences':deltas}

def table_names():
    return {'primary':'pairwise_primary_judge_summary_v1','swap':'pairwise_primary_swap_decomposition_v1','language':'pairwise_primary_by_language_v1','assigned_generator':'pairwise_primary_by_generator_v1','sentiment':'pairwise_primary_by_sentiment_v1','city_name':'pairwise_primary_by_city_v1','judge_generator_match':'pairwise_primary_by_self_nonself_v1','bootstrap':'pairwise_primary_bootstrap_ci_v1'}

def schemas():
    fields=list(summary([0]*len(COUNT_FIELDS),c.JUDGES[0]))
    return {name:{'formats':['csv','json'],'columns':(['facet','subgroup','judge_id','metric','lower','upper','defined_replicates','undefined_replicates','requested_replicates','reason'] if key=='bootstrap' else (fields if key=='primary' else ['subgroup']+fields))} for key,name in table_names().items()} | {'pairwise_primary_analysis_accounting_v1':{'formats':['json'],'fields':['scope','status','pairs','terminal_calls','calls_per_judge','calls_per_pass','unresolved_infrastructure','missing','duplicates','provenance']}}

def write_tables(directory,rows,boot,accounting):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    names=table_names();schema=schemas()
    tables={names['primary']:[rows[('primary','ALL',j)] for j in c.JUDGES],names['swap']:[dict(rows[('primary','ALL',j)],subgroup='ALL') for j in c.JUDGES],names['bootstrap']:boot['intervals']}
    for facet in FACETS:tables[names[facet]]=[dict(row,subgroup=key[1]) for key,row in rows.items() if key[0]==facet]
    for name,records in tables.items():
        columns=schema[name]['columns']
        c.require(all(set(x)==set(columns) for x in records),'output table schema mismatch: '+name)
        c.r.exclusive_json(directory/(name+'.json'),{'provenance':accounting['provenance'],'rows':records})
        with (directory/(name+'.csv')).open('x',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
            writer.writerows({k:'NA' if v is None else v for k,v in row.items()} for row in records)
    c.r.exclusive_json(directory/'pairwise_primary_analysis_accounting_v1.json',accounting)
    c.r.exclusive_json(directory/'bootstrap_evidence_v1.json',boot)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=('SYNTHETIC','PRODUCTION'))
    parser.add_argument('--composition',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();synthetic=args.mode=='SYNTHETIC'
    c.verify_upstream()
    if synthetic:
        c.empty_production()
        c.require(args.output.resolve().is_relative_to((c.ROOT/c.REPORT/'synthetic_outputs').resolve()), 'dedicated synthetic output namespace required')
    else:
        c.verify_freeze()
        c.require(args.output.resolve()==(c.ROOT/'results/maideup_pairwise_primary_v1/analysis_v1').resolve(), 'fixed production analysis output namespace')
    pairs,accounting=load_chain(args.composition,synthetic)
    rows=observed(pairs);boot=bootstrap(pairs,test_only=synthetic)
    write_tables(args.output,rows,boot,accounting)
    print({'status':'PASS','synthetic_only':synthetic,'pairs':len(pairs),'terminal_calls':accounting['terminal_calls'],'bootstrap_replicates':boot['replicates']})

if __name__=='__main__':main()
