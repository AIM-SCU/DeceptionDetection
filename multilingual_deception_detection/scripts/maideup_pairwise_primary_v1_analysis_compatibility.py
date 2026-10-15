"""Deterministic IO bridge; no metric calculation or raw-response interpretation.

The frozen CLI's namespace guards cannot accept the real completion receipts.
Instead expose its logical pair bundles to its unchanged callable metric engine.
Projection rows retain parsed assignments verbatim and hash-bound source pointers.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import maideup_pairwise_primary_v1_analysis_contract as c

ROOT = c.ROOT
CONFIG = c.CONFIG
REPORT = Path('reports/maideup_pairwise_primary_v1/analysis_compatibility_amendment_v1')
COMPOSITION = c.r.PRODUCTION_REL/'production_complete_composition_v1.json'
COMPOSITION_SHA = 'be2ebf0dd6adbd3710760b0b195200bc02ae89bccee9838538dadf76117feb4b'
GLOBAL_SHA = 'e4dcabeeb1c05ea6360cd6c2452c7be990dddfa424b0112c73b9a6d1df0ed14a'
V1 = {
 str(c.FREEZE): 'dafcd3533d93945cf15477af1f7794567476b98b93f54804ee9e1f75a71e5237',
 'scripts/analyze_maideup_pairwise_primary_v1.py': '5fafcffc284e215ae856f586057c281e7e092f394ec1e04afff38df6372324e9',
 'scripts/audit_maideup_pairwise_primary_v1_analysis.py': 'c1cc5f271e0c532d0f3c1b4da753660103cfee5f3249980e7cad1284b4057390',
 str(c.CONTRACT): '84cc21745aa3ef2cd54db5401fd88261dc6572a8a0c28f3d14dbdb4562c2d047',
}
RECEIPT_SHAS = (
 '9ce377e4d71db15e473336fcc1a181c381bf6910cac7e8b1ed93558703a7458f',
 '41a56bd0b18784aeb83c6c7a45ecb8718e9ac4850d6d33c70fea86054e645ddf',
 'a078b0531ab4e7d556ddc8a68bc57f52b34f8dd23e6e57c2e3c9ffd27f29ecb1',
 'd83d4389cf5f5eda6e169965dcbc7a8921a985259614aa8a3b72166f1693c8be')
INDEX_SHAS = (
 'b8668b8870a1d04f4f7ea0c772c87e41ec529b8b34b1206a9a2cfbb51faa962a',
 '7c7e86f0ea45db5c212a2f4a740eabc050e1b77a9ed2c680653f864068fd8da1',
 'b6cd644fff99e27385f2f7f9822491fa3010483d1040cfbc2369e1ffb51b5b0b',
 'b529d3efd4b214aab6f182ae292c4f06d7ad92f7abde98cad4d1eceafba8ca38')
STOP = {
 str(Path('reports/maideup_pairwise_primary_v1/checkpoint7_analysis_unlock_stop_v1')/'checkpoint7_analysis_unlock_stop_v1.md'): '04d7683011a8db732d36364d919701a2d81792d06eb6a189db13ef09c1bcebe8',
 str(Path('reports/maideup_pairwise_primary_v1/checkpoint7_analysis_unlock_stop_v1')/'checkpoint7_analysis_unlock_stop_v1.json'): '5b3187c2556c2693a08761fdd35e056f12afb09230f0b7bae3c4828e17dea7d6'}
require = c.require
CALL_FIELDS = ('call_id','trial_id','pair_id','judge_id','pass_id','orientation','repeat_id',
               'decoding_seed','review_A_blind_key','review_B_blind_key',
               'review_A_rendered_review_sha256','review_B_rendered_review_sha256')
REVIEW_FIELDS = ('review_A_record_id','review_B_record_id','review_A_source','review_B_source')
PAYLOAD_FIELDS = set(CALL_FIELDS + REVIEW_FIELDS + ('parser_status','parsed_assignment',
                    'applied_seed','source','scientific_trial_sha256'))

def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def path(value):
    p=(ROOT/value).resolve()
    require(p.is_relative_to(ROOT.resolve()),'compatibility: outside workspace')
    return p

def read(value):
    return c.r.p.strict_json(path(value).read_text())

def bind(value,expected):
    p=path(value);require(p.is_file() and sha(p)==expected,'compatibility: source hash drift: '+str(value))
    return {'path':str(p.relative_to(ROOT.resolve())),'sha256':expected}

def rows(value):
    with path(value).open('rb') as f:
        for number,line in enumerate(f,1):
            require(line.endswith(b'\n'),'compatibility: incomplete JSONL')
            yield number,line,c.r.p.strict_json(line.decode())

def publish(value,obj):
    c.r.exclusive_json(path(value),obj)

def frozen_integrity():
    for name,digest in dict(V1,**STOP).items():bind(name,digest)
    freeze=c.verify_freeze()
    c.verify_upstream()
    require(c.SEED==6326643992990078352 and c.REPLICATES==10000,'compatibility: bootstrap constants drift')
    contract=read(c.CONTRACT)
    require(contract['bootstrap']['seed']==c.SEED and contract['bootstrap']['replicates']==c.REPLICATES,
            'compatibility: bootstrap contract drift')
    return freeze

def source_bindings():
    frozen_integrity();bind(COMPOSITION,COMPOSITION_SHA)
    composition=read(COMPOSITION)
    require(composition['experiment_id']==c.r.p.EXPERIMENT_ID and composition['scope']=='PRODUCTION'
            and composition['status']=='PRODUCTION_COMPLETE_ANALYSIS_READY','compatibility: composition identity')
    for name,digest in composition['frozen_chain'].items():bind(name,digest)
    bind(composition['independent_global_audit_path'],GLOBAL_SHA)
    audit=read(composition['independent_global_audit_path'])
    for obj in (composition,audit):
        require(obj['expected_scientific_calls']==obj['terminal_completed_calls']==307168
                and obj['complete_four_call_units']==obj['pair_judge_units']==76792,'compatibility: global population')
        require(all(obj[k]==0 for k in ('missing','duplicate_conflict','unresolved_infrastructure_terminals')),
                'compatibility: global accounting')
    require(audit['status']=='PASS' and audit['qualification_canary_contamination']==0
            and audit['pass_artifacts']==composition['pass_artifacts'],'compatibility: global audit')
    require(tuple(a['pass_id'] for a in composition['pass_artifacts'])==c.PASSES,'compatibility: pass order')
    bundles=[]
    for number,(entry,pass_id) in enumerate(zip(composition['pass_artifacts'],c.PASSES),1):
        receipt_path=c.r.PRODUCTION_REL/pass_id/'reconciliation'/f'pass{number}_reconciliation_receipt_v1.json'
        index_path=Path(f'reports/maideup_pairwise_primary_v1/p{number}_completion_v1/canonical_terminal_index_v1.jsonl')
        require(entry['receipt_path']==str(receipt_path) and entry['receipt_sha256']==RECEIPT_SHAS[number-1]
                and entry['canonical_terminal_index_path']==str(index_path)
                and entry['canonical_terminal_index_sha256']==INDEX_SHAS[number-1],'compatibility: source location/binding')
        for key in ('receipt','canonical_terminal_index','raw_output_inventory','independent_audit'):
            bind(entry[key+'_path'],entry[key+'_sha256'])
        receipt=read(receipt_path)
        require(receipt['schema_version']==f'maideup_pairwise_primary_pass{number}_reconciliation_receipt_v1'
                and receipt['status']=='PASS' and receipt['scope']=='PRODUCTION' and receipt['pass_id']==pass_id,
                'compatibility: receipt identity')
        for key in ('canonical_terminal_index','raw_output_inventory','independent_audit'):
            require(all(receipt[key+s]==entry[key+s] for s in ('_path','_sha256')),'compatibility: receipt artifact mismatch')
        counts=receipt['counts']
        require(counts['expected']==counts['terminal_completed']==76792
                and counts['parser_valid']+counts['parser_invalid']==76792,'compatibility: receipt population')
        require(all(value==0 for key,value in counts.items() if key not in
                    ('expected','terminal_completed','parser_valid','parser_invalid')),'compatibility: receipt error')
        inventory=read(entry['raw_output_inventory_path'])
        require(inventory['pass_id']==pass_id,'compatibility: inventory pass')
        files={}
        for item in inventory['files']:
            require(item['path'] not in files,'compatibility: duplicate inventory')
            bind(item['path'],item['sha256'])
            require(path(item['path']).stat().st_size==item['byte_size'],'compatibility: raw byte size')
            files[item['path']]=item
        independent=read(entry['independent_audit_path'])
        require(independent['status']=='PASS' and independent['counts']==counts,'compatibility: pass audit')
        bundles.append((entry,receipt,files))
    return composition,bundles

def manifests(synthetic=None):
    if synthetic is None:
        pair_path=c.r.c4.PAIR_REL;trial_path=c.SCIENCE
        bundle=read(c.r.c4.CONFIG_REL/'checkpoint4_bundle_manifest_v1.json')
        bound={item['path']:item['sha256'] for item in bundle['artifacts']}
        bind(pair_path,c.UPSTREAM[str(pair_path)]);bind(trial_path,bound[str(trial_path)])
    else:
        pair_path=c.FIXTURES/synthetic/'pairs.jsonl';trial_path=c.FIXTURES/synthetic/'trials.jsonl'
    pairs={};trials={}
    for _,_,p in rows(pair_path):
        require(p['pair_id'] not in pairs and p['human_record_id']!=p['ai_record_id'],'compatibility: pair identity')
        pairs[p['pair_id']]=p
    for _,_,t in rows(trial_path):
        require(t['trial_id'] not in trials and t['pair_id'] in pairs and t['pass_id'] in c.PASSES,'compatibility: trial identity')
        p=pairs[t['pair_id']];i=c.PASSES.index(t['pass_id']);o='o2' if i==1 else 'o1'
        require(t['trial_id']==p['pair_id']+'::'+c.r.p.PASSES[i][1],'compatibility: trial mapping')
        for position in ('A','B'):
            for suffix in ('record_id','source'):
                require(t[f'review_{position}_{suffix}']==p[f'{o}_review_{position}_{suffix}'],'compatibility: review identity')
        if synthetic is None:
            require(t['orientation']==('O2' if i==1 else 'O1')
                    and t['repeat_id']==('R1','R1','R2','R3')[i]
                    and t['decoding_seed']==p['seed_'+t['repeat_id']],'compatibility: orientation/repeat/seed')
        trials[t['trial_id']]=t
    require(len(trials)==4*len(pairs),'compatibility: incomplete trial universe')
    if synthetic is None:require(len(pairs)==9599,'compatibility: pair count')
    return pairs,trials

def validate_assignment(status,assignment):
    require(status in ('model_valid','model_invalid'),'compatibility: infrastructure terminal')
    if status=='model_invalid':require(assignment is None,'compatibility: invalid cannot be repaired')
    else:require(type(assignment) is dict and set(assignment)=={'review_A','review_B'}
                 and set(assignment.values())=={'HUMAN','AI GENERATED'},'compatibility: forced choice representation')

def payload(record,trial,index,entry,number,index_line):
    require(record['canary_only'] is False and record['scientific_use'] is True
            and record.get('qualification_only',False) is False,'compatibility: contamination')
    require(record['event']==record['runtime_status']=='completed_generation'
            and record['infrastructure_error'] is None,'compatibility: noncompleted call')
    require(record['judge_id'] in c.JUDGES and record['call_id']==record['judge_id']+'::'+trial['trial_id'],
            'compatibility: call membership')
    for key in CALL_FIELDS:
        if key in ('call_id','judge_id'):continue
        require(record[key]==trial[key],'compatibility: scientific field drift: '+key)
    require(record['applied_seed']==trial['decoding_seed'],'compatibility: applied seed')
    validate_assignment(record['parser_status'],record['parsed_assignment'])
    require(index['parser_status']==record['parser_status'],'compatibility: parser status identity')
    for key in set(index)&set(record):require(index[key]==record[key],'compatibility: pointer/record identity: '+key)
    output={key:record[key] for key in CALL_FIELDS}
    output.update({key:trial[key] for key in REVIEW_FIELDS})
    output.update(parser_status=record['parser_status'],parsed_assignment=record['parsed_assignment'],
                  applied_seed=record['applied_seed'],scientific_trial_sha256=hashlib.sha256(canonical(trial)).hexdigest(),
                  source={'index_path':entry['canonical_terminal_index_path'],
                          'index_sha256':entry['canonical_terminal_index_sha256'],'index_row_number':number,
                          'index_row_sha256':hashlib.sha256(index_line).hexdigest(),
                          **{key:index[key] for key in ('raw_ledger_path','raw_ledger_sha256','raw_byte_offset',
                              'raw_byte_length','raw_line_number','raw_record_sha256','terminal_record_sha256',
                              'attempt_id','raw_response_sha256','continuation_sha256')}})
    return output

def production_payloads(bundles,trials):
    for entry,receipt,files in bundles:
        handle=None;current=None;seen=set();counts=Counter()
        try:
            for number,line,index in rows(entry['canonical_terminal_index_path']):
                cid=index['call_id'];tid=index['trial_id'];judge=index['judge_id']
                require(cid not in seen and tid in trials and judge in c.JUDGES
                        and index['pass_id']==entry['pass_id']==trials[tid]['pass_id'],'compatibility: duplicate/foreign call')
                namespace=str(c.r.PRODUCTION_REL/entry['pass_id']/judge.split('::')[1])
                require(index['output_namespace']==namespace,'compatibility: terminal namespace')
                raw=index['raw_ledger_path']
                require(raw in files and files[raw]['sha256']==index['raw_ledger_sha256']
                        and Path(raw).parent==Path(namespace),'compatibility: evidence pointer')
                if raw!=current:
                    if handle:handle.close()
                    handle=path(raw).open('rb');current=raw
                handle.seek(index['raw_byte_offset']);raw_line=handle.read(index['raw_byte_length'])
                require(raw_line.endswith(b'\n') and hashlib.sha256(raw_line).hexdigest()==index['raw_record_sha256'],
                        'compatibility: raw pointer hash')
                record=c.r.p.strict_json(raw_line.decode())
                require(hashlib.sha256(canonical(record)).hexdigest()==index['terminal_record_sha256'],
                        'compatibility: terminal hash')
                # Never access raw_decoded_response, tokens, or attempt history.
                result=payload(record,trials[tid],index,entry,number,line)
                require(record['model_fingerprint_sha256']==read_model_fingerprints()[judge],
                        'compatibility: fingerprint drift')
                seen.add(cid);counts[(judge,result['parser_status'])]+=1
                yield result
            require(len(seen)==76792,'compatibility: missing call')
            require(all(sum(counts[(j,s)] for s in ('model_valid','model_invalid'))==9599 for j in c.JUDGES),
                    'compatibility: judge population')
            for status,key in (('model_valid','parser_valid'),('model_invalid','parser_invalid')):
                require(sum(counts[(j,status)] for j in c.JUDGES)==receipt['counts'][key],'compatibility: invalid counts drift')
                by_judge={item['judge']:item for item in receipt['per_judge']}
                for j in c.JUDGES:
                    receipt_key='parser_valid' if status=='model_valid' else 'model_invalid'
                    require(counts[(j,status)]==by_judge[j.split('::')[1]][receipt_key],
                            'compatibility: judge/pass invalid counts drift')
        finally:
            if handle:handle.close()

def read_model_fingerprints():
    return {judge:item['model_fingerprint_sha256'] for judge,item in c.r.model_bindings().items()}

def bootstrap_contract():
    contract=read(c.CONTRACT)
    require(contract['bootstrap']['seed']==c.SEED and contract['bootstrap']['replicates']==10000,
            'compatibility: bootstrap binding')
    return contract['bootstrap']

def build_projection(directory=REPORT/'projection'):
    directory=path(directory);require(not directory.exists(),'compatibility: output already exists')
    composition,bundles=source_bindings();pairs,trials=manifests()
    directory.mkdir(parents=True)
    projected=directory/'projected_calls_v1.jsonl';units={};counts=Counter();total=0
    with projected.open('xb') as stream:
        for call in production_payloads(bundles,trials):
            unit=(call['pair_id'],call['judge_id']);bit=1<<c.PASSES.index(call['pass_id'])
            require(not units.get(unit,0)&bit,'compatibility: duplicate unit')
            units[unit]=units.get(unit,0)|bit
            stream.write(canonical(call));counts[(call['judge_id'],call['pass_id'],call['parser_status'])]+=1;total+=1
    require(total==307168 and len(units)==76792 and set(units.values())=={15},'compatibility: complete units')
    report={'status':'PRODUCTION_ANALYSIS_INPUT_VALIDATED_NO_METRICS_RUN','purpose':'PRODUCTION_INTERFACE_COMPATIBILITY_ONLY',
            'production_composition':{'path':str(COMPOSITION),'sha256':COMPOSITION_SHA},
            'global_audit':{'path':composition['independent_global_audit_path'],'sha256':GLOBAL_SHA},
            'passes':composition['pass_artifacts'],'pairs':len(pairs),'calls':total,'complete_pair_judge_units':len(units),
            'missing':0,'duplicate_conflict':0,'unresolved_infrastructure':0,'qualification_canary_contamination':0,
            'bootstrap':bootstrap_contract(),'output_schemas':read(c.CONTRACT)['output_schemas'],
            'projection':{'path':str(projected.relative_to(ROOT.resolve())),'sha256':sha(projected)},
            'operational_parser_counts':[{'judge_id':j,'pass_id':p,'valid':counts[(j,p,'model_valid')],
                                         'invalid':counts[(j,p,'model_invalid')]} for p in c.PASSES for j in c.JUDGES],
            'scientific_results':'NOT CALCULATED','production_bootstrap_replicates_executed':0,
            'raw_response_contents_inspected':False,'posthoc_invalid_diagnostic':'NOT PERFORMED',
            'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    publish(directory/'compatibility_input_manifest_v1.json',report)
    return report

def engine_pairs(projected,pairs,trials):
    """Only called for synthetic qualification or subsequently authorized execution."""
    import analyze_maideup_pairwise_primary_v1 as engine
    result={pid:dict(p,judges={j:{} for j in c.JUDGES}) for pid,p in pairs.items()}
    for call in projected:
        pid,j,p=call['pair_id'],call['judge_id'],call['pass_id']
        require(p not in result[pid]['judges'][j],'compatibility: duplicate engine input')
        result[pid]['judges'][j][p]=engine.semantic(
            {'parser_status':call['parser_status'],'parsed_assignment':call['parsed_assignment'],
             'canary_only':False,'scientific_use':True},trials[call['trial_id']])
    for pair in result.values():
        for values in pair['judges'].values():require(set(values)==set(c.PASSES),'compatibility: missing engine input')
    return [result[pid] for pid in sorted(result)]

def synthetic_pairs(kind):
    """The same projection/engine handoff, using frozen invented records only."""
    pairs,trials=manifests(kind);calls=[]
    for pass_id in c.PASSES:
        for _,_,record in rows(c.FIXTURES/kind/pass_id/'terminals/attempts_000000.jsonl'):
            validate_assignment(record['parser_status'],record['parsed_assignment'])
            trial=trials[record['trial_id']]
            calls.append({'pair_id':trial['pair_id'],'trial_id':trial['trial_id'],
                          'judge_id':record['judge_id'],'pass_id':pass_id,
                          'parser_status':record['parser_status'],'parsed_assignment':record['parsed_assignment']})
    return engine_pairs(calls,pairs,trials)
