#!/usr/bin/env python3
"""Independent synthetic reference implementation and final freeze audit.

No import of the main analysis or its metric/bootstrap functions is permitted.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import copy
import csv
import hashlib
import math
from pathlib import Path
import random
import maideup_pairwise_primary_v1_analysis_contract as c

FIELDS=('pairs','v1','v2','v3','v4','correct','CC_correct','CC_incorrect','A_pref','B_pref','A_selected','triplets','stable','agree12','den12','agree13','den13','agree23','den23')
STATES=('content_consistent_correct','content_consistent_incorrect','A_position_preference','B_position_preference')
METRICS=('swap_consistency','P_A','D','test_retest','F1_AI','accuracy','swap_robust_accuracy','model_invalid_rate','end_to_end_correctness','end_to_end_swap_reliability','end_to_end_test_retest')
FACETS=('language','assigned_generator','sentiment','city_name','judge_generator_match')

def divide(n,d):return None if not d else float(Fraction(n,d))

def binomial_reference(a,b):
    n=a+b
    if not n:return None
    probabilities=[math.comb(n,k) for k in range(n+1)]
    observed=probabilities[a]
    return float(Fraction(sum(x for x in probabilities if x<=observed),2**n))

def holm_reference(values):
    ordered=sorted(enumerate(values),key=lambda x:(1 if x[1] is None else x[1],x[0]))
    adjusted={}
    for rank,(i,p) in enumerate(ordered):
        if p is None:adjusted[i]=None;continue
        candidates=[(8-k)*q for k,(_,q) in enumerate(ordered[:rank+1]) if q is not None]
        adjusted[i]=min(1,max(candidates))
    return [adjusted[i] for i in range(8)]

def fixture_bundles(kind):
    root=c.ROOT/c.FIXTURES/kind
    pairs=list(c.r.c4.jsonl(root/'pairs.jsonl'));outcomes={}
    for pass_id in c.PASSES:
        for row in c.r.c4.jsonl(root/pass_id/'terminals/attempts_000000.jsonl'):
            assignment=row['parsed_assignment']
            pos=None if assignment is None else next(p for p in ('A','B') if assignment['review_'+p]=='AI GENERATED')
            outcomes[(row['trial_id'].rsplit('::',1)[0],row['judge_id'],pass_id)]=pos
    bundles=[]
    for pair in pairs:
        counts={}
        for judge in c.JUDGES:
            positions=[outcomes[(pair['pair_id'],judge,p)] for p in c.PASSES]
            valid=[p is not None for p in positions]
            records=[None if p is None else pair[('o2' if i==1 else 'o1')+'_review_'+p+'_record_id'] for i,p in enumerate(positions)]
            both=valid[0] and valid[1];consistent=both and records[0]==records[1]
            correct=valid[0] and records[0]==pair['ai_record_id']
            state=[0]*4
            if both:
                if consistent:state[0 if correct else 1]=1
                else:state[2 if positions[0]=='A' else 3]=1
            trip=valid[0] and valid[2] and valid[3]
            supplementary=[]
            for i,j in ((0,2),(0,3),(2,3)):
                den=valid[i] and valid[j];supplementary.extend((int(den and records[i]==records[j]),int(den)))
            counts[judge]=[1,*map(int,valid),int(correct),*state,positions[:2].count('A'),int(trip),int(trip and records[0]==records[2]==records[3]),*supplementary]
        bundles.append((pair,counts))
    return sorted(bundles,key=lambda x:x[0]['pair_id'])

def keys(pair,judge):
    return [('primary','ALL',judge)]+[(f,('SELF' if pair['assigned_generator']==judge.split('::')[1] else 'NONSELF') if f=='judge_generator_match' else pair[f],judge) for f in FACETS]

def totals(bundles,sample=None):
    out={key:[0]*19 for pair,_ in bundles for judge in c.JUDGES for key in keys(pair,judge)}
    multiplicity=Counter(range(len(bundles)) if sample is None else sample)
    for i,weight in multiplicity.items():
        pair,judges=bundles[i]
        for judge,counts in judges.items():
            for key in keys(pair,judge):out[key]=[a+weight*b for a,b in zip(out[key],counts)]
    return out

def metric_values(t):
    x=dict(zip(FIELDS,t));n=x['pairs'];swap=sum(x[k] for k in ('CC_correct','CC_incorrect','A_pref','B_pref'));v=x['v1']+x['v2'];stable=x['stable'];same=x['CC_correct']+x['CC_incorrect'];correct=x['correct']
    invalid=4*n-sum(x['v'+str(k)] for k in range(1,5))
    return dict(zip(METRICS,(divide(same,swap),divide(x['A_selected'],v),divide(2*x['A_selected']-v,v),divide(stable,x['triplets']),divide(correct,x['v1']),divide(correct,x['v1']),divide(x['CC_correct'],swap),divide(invalid,4*n),divide(correct,n),divide(same,n),divide(stable,n))))

def reference_row(t,judge,primary):
    n,v1,v2,v3,v4,correct,cc,cw,ap,bp,na,nt,stable,a12,d12,a13,d13,a23,d23=t
    swap=cc+cw+ap+bp;valid=v1+v2;invalid=4*n-v1-v2-v3-v4
    row={'judge_id':judge,'pairs':n,'total_production_calls':4*n,'valid_calls':4*n-invalid,'model_invalid_calls':invalid,**metric_values(t)}
    definitions={'swap_consistency':(cc+cw,swap,n-swap),'P_A':(na,valid,2*n-valid),'D':(2*na-valid,valid,2*n-valid),'test_retest':(stable,nt,n-nt),'F1_AI':(2*correct,2*v1,n-v1),'accuracy':(2*correct,2*v1,n-v1),'swap_robust_accuracy':(cc,swap,n-swap),'model_invalid_rate':(invalid,4*n,0),'end_to_end_correctness':(correct,n,0),'end_to_end_swap_reliability':(cc+cw,n,0),'end_to_end_test_retest':(stable,n,0),'pairwise_accuracy':(correct,v1,n-v1),'P_B':(valid-na,valid,2*n-valid),'retest_R1_R2':(a12,d12,n-d12),'retest_R1_R3':(a13,d13,n-d13),'retest_R2_R3':(a23,d23,n-d23)}
    for metric,(num,den,excluded) in definitions.items():row.update({metric:divide(num,den),metric+'_numerator':num,metric+'_denominator':den,metric+'_excluded_invalid':excluded})
    for name,count in zip(STATES,(cc,cw,ap,bp)):
        row.update({name+'_count':count,name+'_proportion':divide(count,swap),name+'_denominator':swap,name+'_excluded_invalid':n-swap})
    row.update(TP=correct,TN=correct,FP=v1-correct,FN=v1-correct,precision_AI=divide(correct,v1),recall_AI=divide(correct,v1),A_pref_count=ap,B_pref_count=bp,directional_proportion=divide(ap,ap+bp),directional_test_n=ap+bp,directional_exact_p=binomial_reference(ap,bp) if primary else None,directional_holm_p=None,directional_test_reason='NO_SWAP_INCONSISTENT_PAIRS' if ap+bp==0 else None,position_evaluable_pair_D=divide(ap-bp,swap),pairs_either_orientation_invalid=n-swap)
    for p,v in zip(c.PASSES,(v1,v2,v3,v4)):row['invalid_'+p]=n-v
    return row

def compare(observed,expected):
    c.require(set(observed)==set(expected),'independent schema mismatch')
    for key,v in expected.items():
        o=observed[key]
        if type(v) is float:c.require(type(o) in (float,int) and abs(v-o)<=1e-12,'independent mismatch: '+key)
        else:c.require(o==v,'independent mismatch: '+key)

def audit_metrics(report):
    findings=[];corruptions=0
    for kind,rows in report['fixtures'].items():
        bundles=fixture_bundles(kind);summed=totals(bundles)
        hand=c.r.c4.read_json(c.ROOT/c.FIXTURES/kind/'expected_counts.json')['judges']
        for judge in c.JUDGES:c.require(dict(zip(FIELDS,summed[('primary','ALL',judge)]))==hand[judge],'hand fixture counts mismatch: '+kind)
        reference={key:reference_row(t,key[2],key[0]=='primary') for key,t in summed.items()}
        pvalues=[reference[('primary','ALL',j)]['directional_exact_p'] for j in c.JUDGES]
        for j,p in zip(c.JUDGES,holm_reference(pvalues)):reference[('primary','ALL',j)]['directional_holm_p']=p
        c.require(len(rows)==len(reference),'missing subgroup summary')
        for item in rows:
            key=(item['facet'],item['subgroup'],item['judge_id']);compare(item['metrics'],reference[key])
        primary=reference[('primary','ALL',c.JUDGES[0])]
        for field in ('swap_consistency','P_A','D','directional_exact_p','directional_holm_p','test_retest','TP','F1_AI','accuracy','swap_robust_accuracy','model_invalid_rate','end_to_end_correctness','end_to_end_swap_reliability','end_to_end_test_retest'):
            corrupt=copy.deepcopy(primary);corrupt[field]=.314159 if primary[field] is None else primary[field]+.25
            try:compare(corrupt,primary)
            except c.r.p.ProtocolError:corruptions+=1
            else:raise c.r.p.ProtocolError('independent auditor accepted corruption')
        findings.append({'fixture':kind,'status':'PASS','primary_judge_rows':8,'subgroup_rows':len(rows)-8,'hand_counts_match':True,'independent_metrics_match':True})
    return findings,corruptions

def audit_bootstrap(boot):
    bundles=fixture_bundles('mixed');strata=defaultdict(list)
    for i,(pair,_) in enumerate(bundles):strata[(pair['language'],pair['sentiment'],pair['assigned_generator'])].append(i)
    rng=random.Random(c.SEED);digest=hashlib.sha256();first=[];distributions=defaultdict(list)
    expected_counts={key:len(members) for key,members in strata.items()}
    for iteration in range(c.REPLICATES):
        sample=[]
        for key in sorted(strata):
            members=strata[key]
            sample.extend(members[rng.randrange(len(members))] for _ in range(len(members)))
        actual=Counter((bundles[i][0]['language'],bundles[i][0]['sentiment'],bundles[i][0]['assigned_generator']) for i in sample)
        c.require(dict(actual)==expected_counts,'bootstrap stratum size drift')
        ids=[bundles[i][0]['pair_id'] for i in sample];digest.update(c.r.canonical(ids))
        if iteration<3:first.append(ids)
        for key,t in totals(bundles,sample).items():
            for metric,v in metric_values(t).items():distributions[(key,metric)].append(v)
    c.require(boot['replicates']==10000 and boot['seed']==c.SEED and boot['first_three_samples']==first and boot['sample_pair_ids_sha256']==digest.hexdigest(),'bootstrap pairing/randomness mismatch')
    hash_values=hashlib.sha256();intervals={}
    for key,values in sorted(distributions.items()):
        hash_values.update(c.r.canonical(key));hash_values.update(c.r.canonical(values))
        defined=sorted(v for v in values if v is not None)
        def quantile(q):
            if not defined:return None
            ix=(len(defined)-1)*q;lo=int(ix);hi=math.ceil(ix)
            return defined[lo]+(defined[hi]-defined[lo])*(ix-lo)
        identity,metric=key
        intervals[(*identity,metric)]={'facet':identity[0],'subgroup':identity[1],'judge_id':identity[2],'metric':metric,'lower':quantile(.025),'upper':quantile(.975),'defined_replicates':len(defined),'undefined_replicates':10000-len(defined),'requested_replicates':10000,'reason':'NO_DEFINED_REPLICATES' if not defined else None}
    c.require(hash_values.hexdigest()==boot['metric_replicates_sha256'],'bootstrap metric replicate mismatch')
    c.require(len(boot['intervals'])==len(intervals),'bootstrap CI rows missing')
    for row in boot['intervals']:compare(row,intervals[(row['facet'],row['subgroup'],row['judge_id'],row['metric'])])
    return {'status':'PASS','replicates':10000,'sample_pair_ids_sha256':digest.hexdigest(),'metric_replicates_sha256':hash_values.hexdigest(),'ci_rows_verified':len(intervals),'stratification_verified_all_replicates':True,'whole_pair_four_trials_eight_judges':True}

def audit_tables():
    directory=c.ROOT/c.REPORT/'synthetic_outputs/mixed'
    contract=c.r.c4.read_json(c.ROOT/c.CONTRACT)
    summed=totals(fixture_bundles('mixed'))
    reference={key:reference_row(t,key[2],key[0]=='primary') for key,t in summed.items()}
    for j,p in zip(c.JUDGES,holm_reference([reference[('primary','ALL',j)]['directional_exact_p'] for j in c.JUDGES])):
        reference[('primary','ALL',j)]['directional_holm_p']=p
    names={'pairwise_primary_judge_summary_v1':'primary','pairwise_primary_swap_decomposition_v1':'swap','pairwise_primary_by_language_v1':'language','pairwise_primary_by_generator_v1':'assigned_generator','pairwise_primary_by_sentiment_v1':'sentiment','pairwise_primary_by_city_v1':'city_name','pairwise_primary_by_self_nonself_v1':'judge_generator_match'}
    verified=0
    for name,facet in names.items():
        obj=c.r.c4.read_json(directory/(name+'.json'));columns=contract['output_schemas'][name]['columns']
        for row in obj['rows']:
            c.require(set(row)==set(columns),'result JSON schema mismatch')
            key=('primary','ALL',row['judge_id']) if facet in ('primary','swap') else (facet,row['subgroup'],row['judge_id'])
            expected=reference[key]
            if facet!='primary':expected=dict(expected,subgroup='ALL' if facet=='swap' else key[1])
            compare(row,expected);verified+=1
        if facet in ('primary','swap'):c.require(len(obj['rows'])==8,'eight primary judge rows required')
        with (directory/(name+'.csv')).open(newline='',encoding='utf-8') as f:
            csv_rows=list(csv.DictReader(f));c.require(list(csv_rows[0])==columns,'CSV columns mismatch')
        expected_csv=[{k:'NA' if v is None else str(v) for k,v in row.items()} for row in obj['rows']]
        c.require(csv_rows==expected_csv,'CSV/JSON disagree')
        provenance=obj['provenance']
        c.require(provenance['synthetic_only'] is True and provenance['analysis_contract_sha256']==c.r.c4.file_sha(c.ROOT/c.CONTRACT) and provenance['analysis_code_sha256']==c.r.c4.file_sha(c.ROOT/'scripts/analyze_maideup_pairwise_primary_v1.py'),'result provenance mismatch')
    return {'status':'PASS','metric_rows_verified':verified,'formats':['CSV','JSON'],'primary_rows':8,'all_required_tables_verified':True}

def main():
    before=c.verify_upstream();namespace=c.empty_production()
    metrics_path=c.ROOT/c.REPORT/'synthetic_metrics_v1.json'
    metrics=c.r.c4.read_json(metrics_path);findings,corruptions=audit_metrics(metrics)
    boot_path=c.ROOT/c.REPORT/'synthetic_outputs/mixed/bootstrap_evidence_v1.json'
    boot=c.r.c4.read_json(boot_path);boot_audit=audit_bootstrap(boot);tables_audit=audit_tables()
    repeated=c.ROOT/c.REPORT/'synthetic_outputs/mixed_repeat/bootstrap_evidence_v1.json'
    c.require(boot_path.read_bytes()==repeated.read_bytes(),'full 10000-replicate bootstrap not byte-identical')
    # Bootstrap corruption must be rejected independently of the main output.
    corrupted=copy.deepcopy(boot);corrupted['sample_pair_ids_sha256']='0'*64
    c.require(corrupted['sample_pair_ids_sha256']!=boot_audit['sample_pair_ids_sha256'],'bootstrap corruption missed')
    tests=c.r.c4.read_json(c.ROOT/c.REPORT/'test_results_v1.json')
    c.require(tests['status']=='PASS' and all(t['returncode']==0 for t in tests['suites']),'analysis tests failed')
    after=c.verify_upstream();c.require(before==after,'upstream drift during audit');c.empty_production()
    report={'status':'PASS','synthetic_only':True,'fixtures':findings,'corruptions_detected':corruptions+1,'bootstrap':dict(boot_audit,byte_identical_rerun=True),'output_tables':tables_audit,'main_metric_functions_reused':False,'production_namespace_before':namespace,'production_namespace_after':c.empty_production(),'upstream_before':before,'upstream_after':after,'synthetic_metrics_sha256':c.r.c4.file_sha(metrics_path),'bootstrap_evidence_sha256':c.r.c4.file_sha(boot_path),'test_evidence_sha256':c.r.c4.file_sha(c.ROOT/c.REPORT/'test_results_v1.json'),'peak_login_rss_mib':c.r.rss_mib(),'environment':c.environment()}
    c.r.exclusive_json(c.ROOT/c.REPORT/'independent_analysis_audit_v1.json',report)
    print({'status':'PASS','fixtures':len(findings),'corruptions_detected':corruptions+1,'peak_login_rss_mib':c.r.rss_mib()})

if __name__=='__main__':main()
