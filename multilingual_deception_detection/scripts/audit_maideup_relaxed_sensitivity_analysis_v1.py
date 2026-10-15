#!/usr/bin/env python3
"""Independent 8C raw-reader/count/metric/bootstrap audit; no main functions called."""
from collections import Counter,defaultdict
import ast,csv,hashlib,inspect,itertools,math,random,json
import numpy as np
import audit_maideup_pairwise_primary_v1_analysis as ref
import maideup_relaxed_parser_a_v1 as parser_a
import maideup_relaxed_parser_b_v1 as parser_b
import maideup_relaxed_sensitivity_io_v1 as io

def source_counts(composition,pairs):
    judges=list(ref.c.JUDGES);passes=list(ref.c.PASSES);pids=sorted(pairs)
    pi={p:i for i,p in enumerate(pids)};ji={j:i for i,j in enumerate(judges)}
    positions=np.zeros((2,len(pids),8,4),dtype=np.int8)
    seen=set();counters=Counter();paths=Counter();handles={};disagreements=0
    indices=itertools.chain.from_iterable(io.rows(io.ROOT/e['canonical_terminal_index_path']) for e in composition['pass_artifacts'])
    enriched=io.rows(io.OUT/'relaxed_sensitivity_call_provenance_v1.jsonl.gz')
    try:
        for index,q,pr in itertools.zip_longest(indices,io.rows(io.QUAL_CALLS),enriched):
            io.require(index is not None and q is not None and pr is not None,'audit population lengths')
            cid=index['call_id'];io.require(cid not in seen and cid==q['call_id']==pr['call_id'],'audit unique identity');seen.add(cid)
            path=index['raw_ledger_path']
            if path not in handles:handles[path]=(io.ROOT/path).open('rb')
            f=handles[path];f.seek(index['raw_byte_offset']);rawbytes=f.read(index['raw_byte_length'])
            io.require(hashlib.sha256(rawbytes).hexdigest()==index['raw_record_sha256'],'audit raw pointer')
            r=json.loads(rawbytes);raw=r['raw_decoded_response']
            io.require(hashlib.sha256(io.canonical(r)).hexdigest()==index['terminal_record_sha256'],'audit terminal hash')
            io.require(hashlib.sha256(raw.encode()).hexdigest()==q['raw_response_sha256']==index['raw_response_sha256'],'audit response hash')
            for k in ('call_id','judge_id','pass_id','trial_id','parser_status'):io.require(r[k]==index[k],'audit source identity')
            io.require(r['scientific_use'] and not r['canary_only'] and r['event']=='completed_generation','audit production only')
            original=r['parsed_assignment'];status=r['parser_status']
            io.require(original==q['strict_assignment'] and status==q['strict_parser_status']==q['parser_status'],'audit strict preservation')
            if status=='model_valid':
                recovered=original;final='STRICT_VALID';disagreement=False
                io.require(q['parser_a'] is None and q['parser_b'] is None and not q['recovery_invoked'],'audit no valid recovery')
            else:
                io.require(status=='model_invalid' and original is None,'audit invalid source')
                # Raw-only recovery BEFORE the scientific truth join below.
                # Full results were independently replayed in frozen Python 3.9.
                # Python 3.12 tokenize changes rejected-input reason strings.
                a=q['parser_a'];b=q['parser_b']
                disagreement=(a['recoverable']!=b['recoverable'] or (a['recoverable'] and b['recoverable'] and a['assignment']!=b['assignment']))
                recovered=a['assignment'] if a['recoverable'] and b['recoverable'] and not disagreement else None
                final='RECOVERED_VALID' if recovered is not None else 'UNRECOVERABLE_INVALID'
                if recovered is not None:paths[(r['judge_id'],' -> '.join(a['rules_applied']) or 'NO_TRANSFORMATION')]+=1
            io.require(q['relaxed_status']==final and q['relaxed_assignment']==recovered and q['disagreement']==disagreement,'audit eligibility')
            if disagreement:disagreements+=1;io.require(recovered is None,'audit disagreements')
            for k in ('parser_status','strict_parser_status','strict_assignment','relaxed_status','relaxed_assignment','disagreement','raw_response_sha256','raw_evidence_pointer'):
                io.require(pr[k]==q[k],'audit sensitivity provenance '+k)
            io.require(pr['qualification_row_number']==len(seen) and pr['qualification_row_sha256']==hashlib.sha256(io.canonical(q)).hexdigest(),'audit qualification pointer')
            if len(seen)==1:io.require(pr['qualification_sha256']==io.sha(io.QUAL_CALLS),'audit qualification binding')
            pid=r['pair_id'];j=r['judge_id'];p=r['pass_id']
            io.require(pr['pair_id']==pid and pr['judge_id']==j and pr['pass_id']==p and pr['analysis_label']==io.LABEL,'audit join provenance')
            io.require(cid==j+'::'+pid+'::'+('O1R1','O2R1','O1R2','O1R3')[passes.index(p)],'audit call membership')
            for version,assignment in enumerate((original,recovered)):
                if assignment is not None:
                    io.require(set(assignment)=={'review_A','review_B'} and set(assignment.values())=={'AI GENERATED','HUMAN'},'audit forced choice')
                    positions[version,pi[pid],ji[j],passes.index(p)]=1 if assignment['review_A']=='AI GENERATED' else 2
            counters[j,p,final]+=1
            if len(seen)%76792==0:print('Audit raw-only eligibility verified',len(seen),'calls',flush=True)
    finally:
        for f in handles.values():f.close()
    io.require(len(seen)==307168 and disagreements==7,'audit universe')
    io.require([sum(n for (j,p,s),n in counters.items() if s==status) for status in ('STRICT_VALID','RECOVERED_VALID','UNRECOVERABLE_INVALID')]==[188429,93633,25106],'audit eligibility counts')
    data=np.zeros((2,len(pids),8,19),dtype=np.int64)
    for i,pid in enumerate(pids):
        pair=pairs[pid]
        for v in range(2):
            for k,j in enumerate(judges):
                pos=[None if x==0 else 'A' if x==1 else 'B' for x in positions[v,i,k]]
                selected=[None if x is None else pair[('o2' if n==1 else 'o1')+'_review_'+x+'_record_id'] for n,x in enumerate(pos)]
                valid=[x is not None for x in selected];swap=valid[0] and valid[1]
                correct=valid[0] and selected[0]==pair['ai_record_id'];same=swap and selected[0]==selected[1];states=[0]*4
                if swap:states[(0 if correct else 1) if same else (2 if pos[0]=='A' else 3)]=1
                trip=valid[0] and valid[2] and valid[3];stable=trip and selected[0]==selected[2]==selected[3];retest=[]
                for a,b in ((0,2),(0,3),(2,3)):
                    both=valid[a] and valid[b];retest.extend([int(both and selected[a]==selected[b]),int(both)])
                data[v,i,k]=[1,*map(int,valid),int(correct),*states,pos[:2].count('A'),int(trip),int(stable),*retest]
    return pids,data,counters,paths

def group_members(pids,pairs):
    groups=defaultdict(list)
    for i,pid in enumerate(pids):
        for j in ref.c.JUDGES:
            for key in ref.keys(pairs[pid],j):groups[key].append(i)
    return dict(sorted(groups.items()))

def check_table(name):
    x=io.read(io.OUT/(name+'.json'));records=x['rows'];io.require(x['analysis_label']==io.LABEL,'audit framing')
    with (io.OUT/(name+'.csv')).open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f)
        io.require(len(reader.fieldnames)==len(set(reader.fieldnames)) and set(reader.fieldnames)==set(records[0]),'audit CSV schema')
        io.require(list(reader)==[{k:'NA' if v is None else str(v) for k,v in r.items()} for r in records],'audit CSV/JSON identity')
    return records

def quantile(values,q):
    if not values:return None
    index=(len(values)-1)*q;lo=int(index);hi=math.ceil(index)
    return values[lo]+(values[hi]-values[lo])*(index-lo)

def boot_audit(pids,pairs,data,groups):
    layout=io.read(io.OUT/'bootstrap_count_layout_v1.json');keys=list(groups)
    io.require(layout['keys']==[list(k) for k in keys] and layout['count_fields']==list(ref.FIELDS),'audit layout')
    saved=np.load(io.OUT/'bootstrap_sufficient_counts_v1.npz')['counts'];weights=np.load(io.OUT/'bootstrap_pair_multiplicities_v1.npz')['weights']
    io.require(saved.shape==(10000,2,len(keys),19) and saved.dtype==np.int32,'audit count schema')
    io.require(weights.shape==(10000,9599) and weights.dtype==np.uint8,'audit weight schema')
    strata=defaultdict(list)
    for i,pid in enumerate(pids):strata[tuple(pairs[pid][f] for f in ('language','sentiment','assigned_generator'))].append(i)
    rng=random.Random(io.SEED);digest=hashlib.sha256();first=[];ji={j:i for i,j in enumerate(ref.c.JUDGES)}
    for start in range(0,10000,64):
        stop=min(start+64,10000);ownweights=[]
        for iteration in range(start,stop):
            sample=[]
            for s in sorted(strata):
                members=strata[s];sample.extend(members[rng.randrange(len(members))] for _ in members)
            draw=[pids[i] for i in sample];digest.update(io.canonical(draw))
            if iteration<3:first.append(draw)
            w=np.bincount(sample,minlength=9599);io.require(np.array_equal(w,weights[iteration]),'audit all draws')
            io.require(all(int(w[members].sum())==len(members) for members in strata.values()),'audit all strata');ownweights.append(w)
        w=np.array(ownweights,dtype=np.float64)
        # Independent dense sums instead of the runner's sparse integer sums.
        for ki,key in enumerate(keys):
            members=groups[key];j=ji[key[2]]
            for version in range(2):
                own=w[:,members] @ data[version,members,j].astype(np.float64)
                io.require(np.array_equal(own,saved[start:stop,version,ki]),'audit every count/replicate')
        if stop%1000<64:print('Audit independently checked bootstrap',stop,'of 10000',flush=True)
    boot=io.read(io.OUT/'relaxed_sensitivity_bootstrap_evidence_v1.json')
    io.require(boot['seed']==io.SEED and boot['replicates']==boot['completed_replicates']==10000 and boot['resample_unit']=='pair_id' and boot['strata']==['language','sentiment','assigned_generator'],'audit bootstrap design')
    io.require(digest.hexdigest()==boot['sample_pair_ids_sha256'] and first==boot['first_three_samples'],'audit deterministic evidence')
    strict_boot=io.read(io.PRIMARY/'bootstrap_evidence_v1.json');io.require(digest.hexdigest()==strict_boot['sample_pair_ids_sha256'],'audit strict draws')
    cis=check_table('pairwise_relaxed_sensitivity_bootstrap_ci_v1');delta=check_table('pairwise_strict_vs_relaxed_paired_delta_ci_v1')
    cim={(r['facet'],r['subgroup'],r['judge_id'],r['metric']):r for r in cis};dm={(r['judge_id'],r['metric']):r for r in delta}
    io.require(len(cim)==len(cis)==len(keys)*11 and len(dm)==len(delta)==88,'audit CI coverage')
    strict_rows={r['judge_id']:r for r in io.read(io.PRIMARY/'pairwise_primary_judge_summary_v1.json')['rows']};hashes=[]
    def check_interval(values,r):
        finite=sorted(x for x in values if x is not None)
        io.require(r['requested_replicates']==10000 and r['defined_replicates']==len(finite) and r['undefined_replicates']==10000-len(finite),'audit undefined replicates')
        io.require(r['lower']==quantile(finite,.025) and r['upper']==quantile(finite,.975),'audit percentile bounds')
    for version in range(2):
        h=hashlib.sha256()
        for ki,key in enumerate(keys):
            values=[ref.metric_values([int(x) for x in t]) for t in saved[:,version,ki]]
            for metric in sorted(ref.METRICS):
                v=[x[metric] for x in values];h.update(io.canonical((key,metric)));h.update(io.canonical(v))
                if version==1:
                    check_interval(v,cim[(*key,metric)])
                    if key[0]=='primary':
                        strict=[ref.metric_values([int(x) for x in t])[metric] for t in saved[:,0,ki]]
                        dv=[None if a is None or b is None else b-a for a,b in zip(strict,v)]
                        if strict_rows[key[2]][metric] is None:dv=[None]*10000
                        check_interval(dv,dm[key[2],metric])
        hashes.append(h.hexdigest());print('Audit all percentiles independently verified, version',version,flush=True)
    io.require(hashes==[boot['strict_metric_replicates_sha256'],boot['relaxed_metric_replicates_sha256']],'audit metric replicate hashes')
    io.require(hashes[0]==strict_boot['metric_replicates_sha256'],'audit sealed strict distributions')
    for p,h in boot['artifacts'].items():io.require(io.sha(io.ROOT/p)==h,'audit bootstrap artifact hash')
    return {'status':'PASS','replicates':10000,'seed':io.SEED,'sample_pair_ids_sha256':digest.hexdigest(),
            'all_sufficient_counts_independently_recomputed':True,'all_percentiles_independently_recomputed':True,
            'strict_metric_replicates_sha256':hashes[0],'relaxed_metric_replicates_sha256':hashes[1],
            'deterministic_reproducibility':'PASS','ci_rows_verified':len(cis),'paired_delta_ci_rows_verified':len(delta)},cim,dm

def main():
    composition,snapshot=io.verify();io.require(snapshot==io.read(io.OUT/'relaxed_sensitivity_input_bindings_v1.json'),'audit input snapshot')
    replay=io.read(io.OUT/'independent_raw_parser_replay_8c_v1.json')
    io.require(replay['status']=='PASS' and replay['all_full_parser_results_identical_to_frozen_qualification']
               and replay['qualification_calls_sha256']==io.sha(io.QUAL_CALLS),'audit independent frozen-runtime replay')
    for parser in (parser_a,parser_b):
        io.require(list(inspect.signature(parser.recover).parameters)==['raw'],'audit raw-only interface')
        tree=ast.parse(inspect.getsource(parser));forbidden={'true_source','ground_truth','correctness','pair_id','trial_id','pass_id','judge_id','ai_record_id','human_record_id'}
        io.require(not ({n.id for n in ast.walk(tree) if isinstance(n,ast.Name)} & forbidden),'audit parser independence')
    pairs={p['pair_id']:p for p in io.rows(io.ROOT/'data/manifests/maideup_pairwise_primary_v1/pair_manifest_v1.jsonl')};io.require(len(pairs)==9599,'audit pairs')
    pids,data,counters,paths=source_counts(composition,pairs);groups=group_members(pids,pairs);ji={j:i for i,j in enumerate(ref.c.JUDGES)};expected=[]
    for version in range(2):
        values={key:ref.reference_row([int(x) for x in data[version,members,ji[key[2]]].sum(axis=0)],key[2],key[0]=='primary') for key,members in groups.items()}
        holm=ref.holm_reference([values['primary','ALL',j]['directional_exact_p'] for j in ref.c.JUDGES])
        for j,p in zip(ref.c.JUDGES,holm):values['primary','ALL',j]['directional_holm_p']=p
        expected.append(values)
    for r in io.read(io.PRIMARY/'pairwise_primary_judge_summary_v1.json')['rows']:ref.compare(r,expected[0]['primary','ALL',r['judge_id']])
    bootstrap,cim,dm=boot_audit(pids,pairs,data,groups);verified=0
    names={'judge_summary':'primary','swap_decomposition':'primary','by_language':'language','by_generator':'assigned_generator','by_sentiment':'sentiment','by_city':'city_name','by_self_nonself':'judge_generator_match'}
    for suffix,facet in names.items():
        records=check_table('pairwise_relaxed_sensitivity_'+suffix+'_v1');seen=set()
        for r in records:
            key=(facet,'ALL' if facet=='primary' else r['subgroup'],r['judge_id']);seen.add(key)
            target=expected[1][key];ref.compare({k:r[k] for k in target},target);verified+=1
            io.require(r['analysis_label']==io.LABEL and r['remaining_invalid_calls']==target['model_invalid_calls'] and r['remaining_invalid_rate']==target['model_invalid_rate'],'audit metric framing')
            for metric in ref.METRICS:
                ci=cim[(*key,metric)]
                io.require(r[metric+'_ci_lower']==ci['lower'] and r[metric+'_ci_upper']==ci['upper'] and r[metric+'_undefined_replicates']==ci['undefined_replicates'],'audit attached CIs')
            io.require(r['TP']==r['TN'] and r['FP']==r['FN'] and r['F1_AI']==r['accuracy']==r['precision_AI']==r['recall_AI']==r['pairwise_accuracy'],'audit F1 invariant')
        io.require(len(seen)==len(records) and seen=={k for k in groups if k[0]==facet},'audit subgroup coverage')
    validity=check_table('pairwise_relaxed_sensitivity_validity_by_judge_pass_v1');io.require(len(validity)==40,'audit validity rows')
    for r in validity:
        j=r['judge_id'];p=r['pass_id'];n=[sum(v for (jj,pp,s),v in counters.items() if jj==j and s==status and (p=='ALL' or pp==p)) for status in ('STRICT_VALID','RECOVERED_VALID','UNRECOVERABLE_INVALID')];sv,rv,iv=n;total=sum(n)
        io.require([r[x] for x in ('strict_valid','recovered_valid','remaining_invalid')]==n and r['total']==total and r['relaxed_valid']==sv+rv and r['strict_invalid_rate']==(rv+iv)/total and r['relaxed_invalid_rate']==iv/total and r['absolute_invalid_rate_reduction']==rv/total,'audit judge/pass counts')
    recovery=check_table('pairwise_relaxed_sensitivity_recovery_pathways_v1')
    io.require({(r['judge_id'],r['ordered_frozen_pathway']):r['recovered_calls'] for r in recovery}==dict(paths),'audit pathway counts')
    # Independent family reporting; no scientific performance stratification.
    mapping={'MARKDOWN_FENCE_REMOVAL':'Markdown fence','SINGLE_OBJECT_EXTRACTION':'surrounding prose',
             'KEY_ALIAS_NORMALIZATION':'key normalization','LABEL_ALIAS_NORMALIZATION':'label normalization',
             'LABEL_WHITESPACE_NORMALIZATION':'label normalization','SINGLE_QUOTE_NORMALIZATION':'single quotes',
             'TRAILING_COMMA_REMOVAL':'trailing comma','PLAIN_TEXT_ASSIGNMENT_GRAMMAR':'plain-text assignment'}
    family=Counter();incidence=Counter()
    for (j,path),n in paths.items():
        found={mapping[k] for k in path.split(' -> ') if k in mapping}
        category=next(iter(found)) if len(found)==1 else 'permitted combined pathway'
        family[j,category]+=n
        for f in found:incidence[j,f]+=n
    families=check_table('pairwise_relaxed_sensitivity_recovery_families_v1')
    io.require(len(families)==64,'audit family coverage')
    for r in families:
        key=r['judge_id'],r['recovery_family']
        io.require(r['recovered_calls']==family[key] and r['rule_incidence_calls']==incidence[key]
                   and r['performance_by_pathway']=='NOT CALCULATED','audit recovery family reporting')
    comparisons=check_table('pairwise_strict_vs_relaxed_comparison_v1');io.require(len(comparisons)==8,'audit comparison rows')
    for r in comparisons:
        j=r['judge_id'];s=expected[0]['primary','ALL',j];v=expected[1]['primary','ALL',j]
        io.require(r['strict_analysis_label']=='STRICT_PRIMARY' and r['relaxed_analysis_label']==io.LABEL,'audit comparison framing')
        io.require(r['strict_invalid_rate']==s['model_invalid_rate'] and r['relaxed_invalid_rate']==v['model_invalid_rate']
                   and abs(r['absolute_invalid_rate_reduction']-(s['model_invalid_rate']-v['model_invalid_rate']))<1e-15,'audit invalid rate comparison')
        for name,metric in [('P1_usable_pairs','pairwise_accuracy'),('swap_usable_pairs','swap_consistency'),('TR_usable_triplets','test_retest')]:
            io.require(r['strict_'+name]==s[metric+'_denominator'] and r['relaxed_'+name]==v[metric+'_denominator'],'audit comparison denominators')
        for m in ref.METRICS:
            io.require(r['strict_'+m]==s[m] and r['relaxed_'+m]==v[m],'audit comparison estimates')
            io.require(r['delta_'+m]==(None if s[m] is None or v[m] is None else v[m]-s[m]),'audit NA delta')
            io.require(r['delta_'+m+'_ci_lower']==dm[j,m]['lower'] and r['delta_'+m+'_ci_upper']==dm[j,m]['upper'],'audit paired delta CI')
    account=io.read(io.OUT/'pairwise_relaxed_sensitivity_accounting_v1.json')
    io.require([account[k] for k in ('production_calls','strict_valid','recovered_valid','relaxed_usable','remaining_invalid','parser_disagreements')]==[307168,188429,93633,282062,25106,7] and account['disagreements_recovered']==0,'audit accounting')
    _,after=io.verify();io.require(after==snapshot,'audit input immutability after analysis')
    artifacts={io.rel(p):io.sha(p) for p in sorted(io.OUT.iterdir()) if p.is_file()}
    audit={'status':'PASS','analysis_label':io.LABEL,'strict_primary_status':'UNCHANGED','human_validation':'NOT PERFORMED','metric_rows_verified':verified,'calls_verified':307168,'eligible_recoveries_used':93633,'remaining_invalid':25106,'disagreements_excluded':7,'F1_accuracy_invariant':'PASS','recovery_truth_correctness_cross_pass_independence':'PASS','frozen_parsers_raw_only_replayed_all_invalid_calls':True,'raw_parser_replay_sha256':io.sha(io.OUT/'independent_raw_parser_replay_8c_v1.json'),'main_metric_functions_called':False,'all_subgroup_identities_verified':True,'bootstrap':bootstrap,'independent_audit_code_sha256':io.sha(__file__),'independent_reference_code_sha256':io.sha(ref.__file__),'output_artifacts':artifacts,'input_snapshot_sha256':hashlib.sha256(io.canonical(snapshot)).hexdigest()}
    io.write('independent_relaxed_sensitivity_analysis_audit_v1.json',audit)
    print('INDEPENDENT_RELAXED_SENSITIVITY_ANALYSIS_AUDIT_PASS',flush=True)

if __name__=='__main__':main()
