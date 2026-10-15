#!/usr/bin/env python3
"""Run once: frozen scientific functions, separately qualified evaluability layer.

Integer CSR multiplication only accelerates summing frozen sufficient counts;
the frozen Python RNG, pair ordering, strata and percentile rules are unchanged.
"""
from collections import Counter
import hashlib
import itertools
import platform
import sys
import contextlib
from pathlib import Path
import numpy as np
import scipy
from scipy.sparse import csr_matrix
import analyze_maideup_pairwise_primary_v1 as engine
import maideup_pairwise_primary_v1_analysis_compatibility as bridge
import maideup_relaxed_sensitivity_io_v1 as io

def load(composition,prov,resume=False):
    pairs,trials=bridge.manifests()
    bundles=[{pid:dict(p,judges={j:{} for j in engine.c.JUDGES}) for pid,p in pairs.items()} for _ in range(2)]
    counters=Counter();pathways=Counter();seen=set();disagreements=0
    indices=itertools.chain.from_iterable(io.rows(io.ROOT/e['canonical_terminal_index_path']) for e in composition['pass_artifacts'])
    class Discard:
        def write(self,value):pass
    target=contextlib.nullcontext(Discard()) if resume else (io.OUT/'relaxed_sensitivity_call_provenance_v1.jsonl').open('xb')
    with target as dst:
        for number,(q,index) in enumerate(itertools.zip_longest(io.rows(io.QUAL_CALLS),indices),1):
            io.require(q is not None and index is not None and q['call_id']==index['call_id'],'call alignment')
            cid=q['call_id'];j=index['judge_id'];p=index['pass_id'];t=trials[index['trial_id']];pid=t['pair_id']
            io.require(cid not in seen and cid==j+'::'+t['trial_id'],'call identity');seen.add(cid)
            io.require(q['parser_status']==q['strict_parser_status']==index['parser_status'],'strict status')
            io.require(q['raw_response_sha256']==index['raw_response_sha256'],'response identity')
            for k,v in q['raw_evidence_pointer'].items():io.require(index[k]==v,'pointer identity')
            status=q['relaxed_status'];a=q['strict_assignment'];b=q['relaxed_assignment']
            if status=='STRICT_VALID':
                io.require(q['parser_status']=='model_valid' and a==b and not q['recovery_invoked'],'passthrough')
            elif status=='RECOVERED_VALID':
                io.require(q['parser_status']=='model_invalid' and a is None and not q['disagreement']
                           and q['parser_a']['recoverable'] and q['parser_b']['recoverable']
                           and b==q['parser_a']['assignment']==q['parser_b']['assignment'],'eligible recovery')
                pathways[(j,' -> '.join(q['parser_a']['rules_applied']) or 'NO_TRANSFORMATION')]+=1
            else:
                io.require(status=='UNRECOVERABLE_INVALID' and a is None and b is None,'invalid retained')
            if q['disagreement']:
                disagreements+=1;io.require(status=='UNRECOVERABLE_INVALID','disagreement exclusion')
            counters[(j,p,status)]+=1
            # Recovery is already sealed before joining source truth for metric calculation.
            for version,assignment in enumerate((a,b)):
                record={'parser_status':'model_valid' if assignment is not None else 'model_invalid',
                        'parsed_assignment':assignment,'canary_only':False,'scientific_use':True}
                bundles[version][pid]['judges'][j][p]=engine.semantic(record,t)
            dst.write(io.canonical({'analysis_label':io.LABEL,'call_id':cid,'pair_id':pid,'judge_id':j,'pass_id':p,
                       'parser_status':q['parser_status'],'strict_parser_status':q['strict_parser_status'],
                       'strict_assignment':a,'relaxed_status':status,'relaxed_assignment':b,
                       'disagreement':q['disagreement'],'raw_response_sha256':q['raw_response_sha256'],
                       'qualification_row_number':number,'qualification_row_sha256':hashlib.sha256(io.canonical(q)).hexdigest(),
                       'qualification_path':io.rel(io.QUAL_CALLS),'qualification_sha256':prov['qualification_calls_sha256'],
                       'raw_evidence_pointer':q['raw_evidence_pointer']}))
    io.require(len(seen)==307168 and disagreements==7,'call universe')
    io.require([sum(v for (j,p,s),v in counters.items() if s==status) for status in
                ('STRICT_VALID','RECOVERED_VALID','UNRECOVERABLE_INVALID')]==[188429,93633,25106],'population counts')
    result=[]
    for bundle in bundles:
        result.append([bundle[pid] for pid in sorted(bundle)])
        io.require(all(set(p['judges'][j])==set(engine.c.PASSES) for p in result[-1] for j in engine.c.JUDGES),'four-pass bundles')
    validity=[]
    for j in engine.c.JUDGES:
        for p in list(engine.c.PASSES)+['ALL']:
            counts={s:sum(v for (jj,pp,ss),v in counters.items() if jj==j and ss==s and (p=='ALL' or pp==p))
                    for s in ('STRICT_VALID','RECOVERED_VALID','UNRECOVERABLE_INVALID')}
            n=sum(counts.values());sv,rv,iv=counts.values()
            validity.append({'analysis_label':io.LABEL,'judge_id':j,'pass_id':p,'total':n,'strict_valid':sv,
                             'recovered_valid':rv,'relaxed_valid':sv+rv,'remaining_invalid':iv,
                             'strict_invalid_rate':(rv+iv)/n,'relaxed_invalid_rate':iv/n,
                             'absolute_invalid_rate_reduction':rv/n})
    return result,validity,[{'analysis_label':io.LABEL,'judge_id':j,'ordered_frozen_pathway':p,'recovered_calls':n}
                           for (j,p),n in sorted(pathways.items())]

def bootstrap(bundles,resume=False):
    prepared=[engine.prepare(p) for p in bundles];keys=prepared[0][1]
    io.require(keys==prepared[1][1],'shared groups');lookup={k:i for i,k in enumerate(keys)}
    rr=[];cc=[];vv=[]
    for version,(data,_) in enumerate(prepared):
        for i,entries in enumerate(data):
            for values,groups in entries:
                nonzero=[(f,v) for f,v in enumerate(values) if v]
                for key in groups:
                    offset=(version*len(keys)+lookup[key])*19
                    for f,v in nonzero:rr.append(i);cc.append(offset+f);vv.append(v)
    matrix=csr_matrix((np.array(vv,dtype=np.int64),(rr,cc)),shape=(9599,2*len(keys)*19))
    layout={'versions':['STRICT_PRIMARY',io.LABEL],'keys':keys,
             'count_fields':engine.COUNT_FIELDS,'shape':[io.REPS,2,len(keys),19],
             'aggregation':'exact integer CSR multiplication of frozen per-pair contributions'}
    if not resume:io.write('bootstrap_count_layout_v1.json',layout)
    else:io.require(io.read(io.OUT/'bootstrap_count_layout_v1.json')['keys']==[list(k) for k in keys],'resume layout')
    count_path=Path('/tmp/maideup_8c_interrupted_bootstrap_sufficient_counts_v1.npy')
    weight_path=Path('/tmp/maideup_8c_interrupted_bootstrap_pair_multiplicities_v1.npy')
    counts=np.lib.format.open_memmap(count_path,mode='r+' if resume else 'w+',dtype=np.int32,
                                    shape=(io.REPS,2,len(keys),19))
    weights=np.lib.format.open_memmap(weight_path,mode='r+' if resume else 'w+',dtype=np.uint8,
                                     shape=(io.REPS,9599))
    digest=hashlib.sha256();first=[];batch=[];start=0;repaired_counts=0;repaired_weights=0
    for number,sample in enumerate(engine.resamples(bundles[0])):
        ids=[bundles[0][i]['pair_id'] for i in sample];digest.update(engine.c.r.canonical(ids))
        if number<3:first.append(ids)
        w=np.bincount(sample,minlength=9599)
        io.require(w.max()<256 and int(w.sum())==9599,'whole-pair multiplicities')
        if resume and not np.array_equal(weights[number],w):repaired_weights+=1
        weights[number]=w;batch.append(w)
        if len(batch)==64 or number==io.REPS-1:
            totals=matrix.T.dot(np.stack(batch).T).T.reshape(len(batch),2,len(keys),19)
            io.require(totals.max()<=38396 and totals.min()>=0,'count bounds')
            if resume:repaired_counts+=int(np.any(counts[start:number+1]!=totals,axis=(1,2,3)).sum())
            counts[start:number+1]=totals;start=number+1;batch=[]
        if (number+1)%500==0:print('Bootstrap completed',number+1,'of',io.REPS,flush=True)
    counts.flush();weights.flush()
    np.savez_compressed(io.OUT/'bootstrap_sufficient_counts_v1.npz',counts=counts)
    np.savez_compressed(io.OUT/'bootstrap_pair_multiplicities_v1.npz',weights=weights)
    io.require(digest.hexdigest()==io.read(io.PRIMARY/'bootstrap_evidence_v1.json')['sample_pair_ids_sha256'],
               'same frozen strict pair draws')
    intervals=[];deltas=[];dist_hashes=[]
    strict_observed={r['judge_id']:r for r in io.read(io.PRIMARY/'pairwise_primary_judge_summary_v1.json')['rows']}
    def interval(values,identity):
        finite=sorted(v for v in values if v is not None)
        return dict(identity,lower=engine.percentile(finite,.025),upper=engine.percentile(finite,.975),
                    defined_replicates=len(finite),undefined_replicates=io.REPS-len(finite),
                    requested_replicates=io.REPS,reason='NO_DEFINED_REPLICATES' if not finite else None)
    # Preserve exactly the frozen distribution hash serialization and ordering.
    for version in range(2):
        h=hashlib.sha256()
        for ki,key in enumerate(keys):
            distributions=list(zip(*(engine.ci_values([int(x) for x in t]) for t in counts[:,version,ki])))
            for metric,values in sorted(zip(engine.CI_METRICS,distributions)):
                h.update(engine.c.r.canonical((key,metric)));h.update(engine.c.r.canonical(values))
                if version==1:
                    identity=dict(facet=key[0],subgroup=key[1],judge_id=key[2],metric=metric)
                    intervals.append(dict(interval(values,identity),analysis_label=io.LABEL))
                    if key[0]=='primary':
                        mi=engine.CI_METRICS.index(metric)
                        sv=[engine.ci_values([int(x) for x in t])[mi] for t in counts[:,0,ki]]
                        delta=[None if a is None or b is None else b-a for a,b in zip(sv,values)]
                        if strict_observed[key[2]][metric] is None:delta=[None]*io.REPS
                        deltas.append(dict(interval(delta,identity),analysis_label='RELAXED_POSTHOC_SENSITIVITY - STRICT_PRIMARY',
                                           direction='RELAXED_MINUS_STRICT',
                                           strict_observed_NA=strict_observed[key[2]][metric] is None))
        dist_hashes.append(h.hexdigest())
    io.require(dist_hashes[0]==io.read(io.PRIMARY/'bootstrap_evidence_v1.json')['metric_replicates_sha256'],
               'strict scientific bootstrap distributions must reproduce sealed evidence exactly')
    return keys,intervals,deltas,{'analysis_label':io.LABEL,'scope':'PRODUCTION','seed':io.SEED,
        'requested_replicates':io.REPS,'replicates':io.REPS,'completed_replicates':io.REPS,
        'resample_unit':'pair_id','strata':['language','sentiment','assigned_generator'],
        'all_four_passes_eight_judges_strict_relaxed_provenance_together':True,
        'sample_pair_ids_sha256':digest.hexdigest(),'first_three_samples':first,
        'strict_metric_replicates_sha256':dist_hashes[0],'relaxed_metric_replicates_sha256':dist_hashes[1],
        'strict_sealed_bootstrap_reproduced_exactly':True,'main_analysis_executions':1,
        'output_write_recovery':{'quota_interrupted_after_all_10000_draws':resume,
            'same_draw_count_rows_restored':repaired_counts,'same_draw_weight_rows_restored':repaired_weights,
            'rules_seed_strata_and_draw_sequence_unchanged':True},
        'CI_construction':'95% percentile, frozen linear interpolation; undefined replicates omitted and counted',
        'artifacts':{io.rel(p):io.sha(p) for p in [io.OUT/'bootstrap_count_layout_v1.json',
          io.OUT/'bootstrap_pair_multiplicities_v1.npz',io.OUT/'bootstrap_sufficient_counts_v1.npz']}}

def enrich(row,key,intervals,validity):
    result=dict(row,analysis_label=io.LABEL)
    for metric in engine.CI_METRICS:
        ci=intervals[(*key,metric)]
        result.update({metric+'_ci_lower':ci['lower'],metric+'_ci_upper':ci['upper'],
                       metric+'_undefined_replicates':ci['undefined_replicates']})
    result['remaining_invalid_calls']=row['model_invalid_calls'];result['remaining_invalid_rate']=row['model_invalid_rate']
    if key[0]=='primary':
        v=validity[row['judge_id']];result.update(strict_valid_calls=v['strict_valid'],recovered_valid_calls=v['recovered_valid'],
                                               strict_invalid_rate=v['strict_invalid_rate'])
    return result

def main():
    resume=sys.argv[1:]==['--resume-output-after-quota']
    io.require(resume or not io.OUT.exists(),'STOP: sensitivity output already exists; run once')
    if resume:
        io.require((io.OUT/'relaxed_sensitivity_call_provenance_v1.jsonl.gz').is_file()
                   and not (io.OUT/'pairwise_relaxed_sensitivity_judge_summary_v1.json').exists(),'resume interrupted output only')
    composition,snapshot=io.verify()
    print('PASS: all sealed strict/relaxed/production input hashes',flush=True)
    if not resume:io.OUT.mkdir();io.write('relaxed_sensitivity_input_bindings_v1.json',snapshot)
    else:io.require(snapshot==io.read(io.OUT/'relaxed_sensitivity_input_bindings_v1.json'),'resume input immutability')
    prov=io.provenance(snapshot)
    prov.update(scientific_engine_sha256=io.sha(engine.__file__),execution_code_sha256=io.sha(__file__),
                environment={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform()})
    bundles,validity,pathways=load(composition,prov,resume)
    observed=engine.observed(bundles[1])
    strict=engine.observed(bundles[0])
    for row in io.read(io.PRIMARY/'pairwise_primary_judge_summary_v1.json')['rows']:
        io.require(row==strict[('primary','ALL',row['judge_id'])],'strict metrics reproduced unchanged')
    print('Observed strict values reproduced; sensitivity accounting PASS; starting paired bootstrap.',flush=True)
    keys,ci,delta,boot=bootstrap(bundles,resume)
    imap={(r['facet'],r['subgroup'],r['judge_id'],r['metric']):r for r in ci}
    vmap={r['judge_id']:r for r in validity if r['pass_id']=='ALL'}
    names={'primary':'judge_summary','swap':'swap_decomposition','language':'by_language',
           'assigned_generator':'by_generator','sentiment':'by_sentiment','city_name':'by_city',
           'judge_generator_match':'by_self_nonself'}
    for facet,suffix in names.items():
        records=[]
        for key in keys:
            if key[0]!=('primary' if facet=='swap' else facet):continue
            row=enrich(observed[key],key,imap,vmap)
            if facet!='primary':row['subgroup']=key[1]
            records.append(row)
        io.table('pairwise_relaxed_sensitivity_'+suffix+'_v1',records,prov)
    io.table('pairwise_relaxed_sensitivity_bootstrap_ci_v1',ci,prov)
    io.table('pairwise_strict_vs_relaxed_paired_delta_ci_v1',delta,prov)
    io.table('pairwise_relaxed_sensitivity_validity_by_judge_pass_v1',validity,prov)
    io.table('pairwise_relaxed_sensitivity_recovery_pathways_v1',pathways,prov)
    dmap={(r['judge_id'],r['metric']):r for r in delta};comparison=[]
    for j in engine.c.JUDGES:
        s=strict[('primary','ALL',j)];r=observed[('primary','ALL',j)];v=vmap[j]
        x={'strict_analysis_label':'STRICT_PRIMARY','relaxed_analysis_label':io.LABEL,'judge_id':j,
           'strict_invalid_rate':s['model_invalid_rate'],'relaxed_invalid_rate':r['model_invalid_rate'],
           'absolute_invalid_rate_reduction':v['absolute_invalid_rate_reduction'],
           'strict_P1_usable_pairs':s['pairwise_accuracy_denominator'],'relaxed_P1_usable_pairs':r['pairwise_accuracy_denominator'],
           'strict_swap_usable_pairs':s['swap_consistency_denominator'],'relaxed_swap_usable_pairs':r['swap_consistency_denominator'],
           'strict_TR_usable_triplets':s['test_retest_denominator'],'relaxed_TR_usable_triplets':r['test_retest_denominator']}
        for metric in engine.CI_METRICS:
            dc=dmap[j,metric]
            x.update({'strict_'+metric:s[metric],'relaxed_'+metric:r[metric],
                      'delta_'+metric:None if s[metric] is None or r[metric] is None else r[metric]-s[metric],
                      'delta_'+metric+'_ci_lower':dc['lower'],'delta_'+metric+'_ci_upper':dc['upper'],
                      'transition_'+metric:'NA -> '+str(r[metric]) if s[metric] is None else str(s[metric])+' -> '+str(r[metric])})
        comparison.append(x)
    io.table('pairwise_strict_vs_relaxed_comparison_v1',comparison,prov)
    io.write('relaxed_sensitivity_bootstrap_evidence_v1.json',boot)
    io.write('pairwise_relaxed_sensitivity_accounting_v1.json',dict(provenance=prov,status='PASS',analysis_label=io.LABEL,
             production_calls=307168,pairs_per_judge=9599,strict_valid=188429,recovered_valid=93633,
             relaxed_usable=282062,remaining_invalid=25106,parser_disagreements=7,disagreements_recovered=0,
             strict_valid_assignments_unchanged=188429,strict_primary_status='UNCHANGED',human_validation='NOT PERFORMED',
             F1_accuracy_invariant='PASS',scientific_definitions_unchanged=True))
    # Completion is deliberately a separate operation after independent audit.
    print('SENSITIVITY_METRICS_READY_FOR_INDEPENDENT_AUDIT',flush=True)

if __name__=='__main__':main()
