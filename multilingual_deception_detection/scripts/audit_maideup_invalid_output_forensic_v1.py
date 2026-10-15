#!/usr/bin/env python3
"""Independent lexical semantic procedure and taxonomy replay (no producer import)."""
import json
import re
import hashlib
import ast
from pathlib import Path
from collections import Counter, defaultdict

def procedure_two(text):
    """Tokenize a flat JSON object with a hand-built grammar, or line clauses."""
    def decode_label(v):
        v = v.strip().casefold()
        if v in ('human','human-written','human written'): return 0
        if v in ('ai generated','ai-generated','ai_generated','ai'): return 1
        return None
    def decode_key(k):
        if k in ('review_A','A','reviewA','label_A','Review A'): return 0
        if k in ('review_B','B','reviewB','label_B','Review B'): return 1
        return None
    if '{' in text or '}' in text:
        if text.count('{') != 1 or text.count('}') != 1: return None
        a, b = text.index('{'), text.index('}')
        if b < a: return None
        outside = text[:a] + text[b+1:]
        tokens = re.findall(r'[A-Za-z]+',outside.lower())
        if set(tokens) & {'human','ai','review','probably','maybe','either','think','reason','analysis'}:
            return None
        body = text[a+1:b]; at = 0; pairs = []
        token = re.compile(r'\s*("(?:[^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})*")\s*:\s*("(?:[^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})*")\s*')
        while at < len(body):
            m = token.match(body,at)
            if not m: return None
            try: pairs.append((json.loads(m[1]),json.loads(m[2])))
            except ValueError: return None
            at=m.end()
            if at==len(body): break
            if body[at]!=',': return None
            at+=1
            if not body[at:].strip(): return None
        if len({k for k,v in pairs}) != len(pairs): return None
    else:
        pairs=[]
        for c in re.split('[;\n]',text.strip()):
            c=c.strip()
            if not c:continue
            if c.count(':') != 1:return None
            k,v=c.split(':');pairs.append((k.strip(),v.strip()))
    if len(pairs)!=2:return None
    mapped=[(decode_key(k),decode_label(v)) for k,v in pairs]
    if {k for k,v in mapped}!={0,1} or {v for k,v in mapped}!={0,1}:return None
    return tuple('HUMAN' if v==0 else 'AI GENERATED' for k,v in sorted(mapped))

def replay(text, cap, stop, precedence):
    """Independently calculate flags; JSON span scanner distinct from producer."""
    dec=json.JSONDecoder(object_pairs_hook=lambda items:items)
    spans=[];offset=0
    for start,ch in enumerate(text):
        if ch!='{' or start<offset:continue
        try:
            val,n=dec.raw_decode(text,start);spans.append((start,n,val));offset=n
        except (ValueError,RecursionError):continue
    keymap={'review_A':'A','review_B':'B','A':'A','B':'B','reviewA':'A','reviewB':'B','label_A':'A','label_B':'B','Review A':'A','Review B':'B'}
    labels={'human':'HUMAN','human-written':'HUMAN','human written':'HUMAN','ai':'AI GENERATED','ai generated':'AI GENERATED','ai-generated':'AI GENERATED','ai_generated':'AI GENERATED'}
    def lab(v): return labels.get(v.strip().lower()) if isinstance(v,str) else None
    # Independently scan assignment clauses with a different regex construction.
    keys='review_A|review_B|reviewA|reviewB|label_A|label_B|Review A|Review B|A|B'
    pat=re.compile(r'(?<!\w)(["\']?)('+keys+r')\1\s*:\s*("[^"\r\n]*"|\'[^\'\r\n]*\'|[^,;{}\r\n]+)')
    lex=[]
    for m in pat.finditer(text):
        v=m[3]
        if v[0] in ('"',"'") and len(v)>1 and v[-1]==v[0]:v=v[1:-1]
        else:v=v.strip()
        lex.append((m[2],v))
    pairs=spans[0][2] if len(spans)==1 else lex
    usable=[(keymap[k],lab(v)) for k,v in pairs if k in keymap and lab(v)]
    sides=set(k for k,v in usable)
    # Decoder-based semantic procedure independently reconstructed for audit.
    one=None
    if len(spans)==1:
        a,b,pp=spans[0];out=text[:a]+text[b:]
        if not re.search(r'\b(human|ai|review|probably|maybe|either|think|reason|analysis)\b|<(think|analysis)',out,re.I) and text.count('{')==text.count('}')==1 and len(set(k for k,v in pp))==len(pp) and all(k in keymap and isinstance(v,str) for k,v in pp):
            mm=[(keymap[k],lab(v)) for k,v in pp]
            if len(mm)==2 and set(k for k,v in mm)=={'A','B'} and set(v for k,v in mm)=={'HUMAN','AI GENERATED'}:one=tuple(v for k,v in sorted(mm))
    elif not spans and '{' not in text and '}' not in text:
        pp=[];ok=True
        for clause in re.split(r'[;\n]+',text.strip()):
            if not clause.strip():continue
            if ':' not in clause:ok=False;break
            k,v=clause.strip().split(':',1)
            if k.strip() not in keymap:ok=False;break
            pp.append((keymap[k.strip()],lab(v.strip())))
        if ok and len(pp)==2 and set(k for k,v in pp)=={'A','B'} and set(v for k,v in pp)=={'HUMAN','AI GENERATED'}:one=tuple(v for k,v in sorted(pp))
    two=procedure_two(text)
    if one is not None and two is not None and one==two:rec='RECOVERABLE_UNAMBIGUOUS'
    elif one is not None or two is not None or len(spans)>1 or (sides=={'A','B'} and (set(v for k,v in usable)=={'HUMAN','AI GENERATED'} or len(usable)>2)):rec='AMBIGUOUS'
    else:rec='NONRECOVERABLE'
    fs=set();details=[]
    if not text.strip():fs.add('EMPTY_OR_WHITESPACE')
    if len(spans)>1:fs.add('MULTIPLE_JSON_OBJECTS')
    if len(usable)==2 and sides=={'A','B'} and len(set(v for k,v in usable))==1:fs.add('SAME_LABEL_BOTH_REVIEWS')
    if len(sides)==1:fs.add('MISSING_REVIEW_LABEL')
    if re.search(r'<(think|analysis)>|\b(let me think|chain of thought|because|therefore)\b|\b(reasoning|analysis):',text,re.I):fs.add('THINKING_OR_REASONING_CONTAMINATION')
    if cap and stop=='max_new_tokens' and rec!='RECOVERABLE_UNAMBIGUOUS' and sides!={'A','B'}:fs.add('TRUNCATED_OUTPUT')
    quoted_assignment=re.search(r'"(review_A|review_B|reviewA|reviewB|label_A|label_B|A|B)"\s*:',text)
    if not spans and lex and ('{' in text or '}' in text or quoted_assignment):fs.add('MALFORMED_JSON_RECOVERABLE_STRUCTURE')
    if len(spans)==1:
        a,b,obj=spans[0];ks=set(k for k,v in obj)
        if {'review_A','review_B'}<=ks and ks!={'review_A','review_B'}:fs.add('EXTRA_JSON_KEYS')
        if ks!={'review_A','review_B'}:fs.add('WRONG_KEY_NAMES')
        if any(k in keymap and lab(v) and v not in ('HUMAN','AI GENERATED') for k,v in obj):fs.add('LABEL_VARIANT')
        valid=len(obj)==2 and ks=={'review_A','review_B'} and set(v for k,v in obj if isinstance(v,str))=={'HUMAN','AI GENERATED'}
        fence=re.fullmatch(r'\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*',text,re.S|re.I)
        if valid and fence and fence[1].strip()==text[a:b].strip():fs.add('VALID_JSON_WRAPPED_MARKDOWN')
        elif valid and (text[:a].strip() or text[b:].strip()):fs.add('VALID_JSON_WITH_SURROUNDING_TEXT')
        if len(ks)!=len(obj):details.append('DUPLICATE_JSON_KEYS')
        if any(not isinstance(v,str) for k,v in obj):details.append('NON_STRING_VALUE')
        if ks=={'review_A','review_B'} and any(lab(v) is None for k,v in obj):details.append('UNKNOWN_OR_UNUSABLE_LABEL')
    if not spans and '{' not in text and rec=='RECOVERABLE_UNAMBIGUOUS':fs.add('PLAIN_TEXT_EXPLICIT_ASSIGNMENT')
    if text.strip() and not spans and not lex and re.search(r'\b(review|human|generated|artificial|text|language|writing|cannot|unable|sorry)\b',text,re.I):fs.add('EXPLANATION_ONLY')
    if text.strip() and rec=='NONRECOVERABLE' and not fs:fs.add('NONSENSICAL_OR_UNINTERPRETABLE')
    if not fs:fs.add('OTHER')
    flags=[k for k in precedence if k in fs]
    return {'primary_failure_reason':flags[0],'all_failure_flags':flags,
            'secondary_structure_details':details,'recoverability':rec,
            'independent_procedures_agree':one is not None and one==two,
            'diagnostic_procedure_disagreement':(one is None)!=(two is None) or (one is not None and two is not None and one!=two)}

def audit():
    root=Path(__file__).resolve().parents[1]
    out=root/'results/maideup_pairwise_primary_v1/posthoc_invalid_output_diagnostic_v1'
    def read(p):return json.loads(Path(p).read_bytes())
    def digest(p):
        h=hashlib.sha256()
        with Path(p).open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
        return h.hexdigest()
    def check(ok,msg):
        if not ok:raise RuntimeError(msg)
    spec=read(out/'invalid_output_taxonomy_freeze_v2.json')
    for p,h in spec['implementation_bindings'].items():check(digest(root/p)==h,'code freeze changed')
    bindings=read(out/'invalid_output_input_bindings_v1.json')
    for p,h in bindings.items():check(digest(root/p)==h,'sealed input changed: '+p)
    composition=read(root/'results/maideup_pairwise_primary_v1/production_v1/production_complete_composition_v1.json')
    ledger_hashes={}
    for e in composition['pass_artifacts']:
        for item in read(root/e['raw_output_inventory_path'])['files']:ledger_hashes[item['path']]=item['sha256']
    # Source-level check of the diagnostic input boundary and forbidden outputs.
    forbidden={'human_record_id','ai_record_id','review_A_source','review_B_source','ground_truth','correct','classification_outcome','swap_outcome','retest_outcome','accuracy','f1','position_bias'}
    for p in ['scripts/run_maideup_invalid_output_forensic_v1.py','scripts/maideup_invalid_output_forensic_v1.py']:
        tree=ast.parse((root/p).read_text())
        strings={n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
        check(not (strings & forbidden),'forbidden data field or scientific metric in source')
    # Verify independently that the frozen category precedence is exhaustive.
    precedence=spec['precedence'];check(len(precedence)==len(set(precedence))==16,'precedence invalid')
    totals=Counter();invalid=Counter();pc=Counter();fc=Counter();rc=Counter();lengths=defaultdict(Counter)
    handles={};seen=set();count=0;disagreements=0;flags_secondary=Counter()
    diagnostic=(out/'invalid_output_call_diagnostics_v1.jsonl').open('rb')
    try:
        for e in composition['pass_artifacts']:
            for ixline in (root/e['canonical_terminal_index_path']).open('rb'):
                x=json.loads(ixline);cid=x['call_id'];check(cid not in seen,'duplicate production ID');seen.add(cid)
                lp=x['raw_ledger_path'];check(x['raw_ledger_sha256']==ledger_hashes[lp],'ledger binding mismatch')
                if lp not in handles:handles[lp]=(root/lp).open('rb')
                h=handles[lp];h.seek(x['raw_byte_offset']);b=h.read(x['raw_byte_length']);r=json.loads(b)
                check(hashlib.sha256(b).hexdigest()==x['raw_record_sha256'],'raw pointer hash')
                raw=r['raw_decoded_response'];check(hashlib.sha256(raw.encode()).hexdigest()==r['raw_response_sha256']==x['raw_response_sha256'],'raw output SHA')
                for k in ('call_id','trial_id','judge_id','pass_id','parser_status'):check(r[k]==x[k],'raw/index identity')
                j=r['judge_id'].split('::')[-1];p=r['pass_id'];status=r['parser_status'];totals[j,p]+=1
                check(status in ('model_valid','model_invalid'),'parser status spelling changed')
                # Reproduce the frozen contract without using diagnostic extraction.
                def no_duplicates(items):
                    check(len(set(k for k,v in items))==len(items),'duplicate key');return dict(items)
                def no_constant(v):raise ValueError('non-JSON constant')
                try:
                    obj=json.loads(raw,object_pairs_hook=no_duplicates,parse_constant=no_constant)
                    good=isinstance(obj,dict) and set(obj)=={'review_A','review_B'} and all(isinstance(v,str) for v in obj.values()) and set(obj.values())=={'HUMAN','AI GENERATED'}
                except (ValueError,RuntimeError,RecursionError):good=False
                check(good==(status=='model_valid'),'frozen parser status not preserved')
                check(r['parsed_assignment']==obj if good else r['parsed_assignment'] is None,'original primary assignment changed')
                length=r['continuation_length'];cap=r['cap_hit'];stop=r['stop_reason']
                toks=r['generated_continuation_token_ids'];eos=r['effective_generation_kwargs']['eos_token_id']
                check(length==len(toks) and 0<length<=64 and r['effective_generation_kwargs']['max_new_tokens']==64,'token count/limit')
                check(cap==(length==64 and toks[-1] not in eos),'cap metadata')
                check(stop==('native_eos' if toks[-1] in eos else 'max_new_tokens'),'termination metadata')
                lengths[j,p,status][length,cap,stop,not raw.strip()]+=1
                if good:continue
                invalid[j,p]+=1;count+=1
                row=json.loads(next(diagnostic));check(row['call_id']==cid,'missing/extra invalid call')
                check(row['parser_status']==status=='model_invalid','valid response included')
                check(row['pair_id']==r['pair_id'] and row['judge']==j and row['pass']==p,'call accounting')
                check(row['raw_output_sha256']==r['raw_response_sha256'],'diagnostic raw SHA')
                for k,v in row['raw_output_evidence_pointer'].items():check(x[k]==v,'diagnostic raw pointer drift')
                result=replay(raw,cap,stop,precedence)
                for k,v in result.items():check(row[k]==v,'independent classification disagreement: '+cid+' '+k)
                cat=result['primary_failure_reason'];rec=result['recoverability'];pc[j,p,cat]+=1;rc[j,p,rec]+=1
                disagreements+=result['diagnostic_procedure_disagreement']
                flags_secondary.update(result['secondary_structure_details'])
                for flag in result['all_failure_flags']:fc[j,p,flag]+=1
            print(e['pass_id'],'independent replay verified.',flush=True)
        check(not diagnostic.read(1),'extra diagnostic records')
    finally:
        diagnostic.close()
        for h in handles.values():h.close()
    expected={'P1_O1R1':29707,'P2_O2R1':29731,'P3_O1R2':29760,'P4_O1R3':29541}
    observed={p:sum(n for (j,pp),n in invalid.items() if pp==p) for p in expected}
    check(observed==expected and count==118739 and len(seen)==307168,'invalid population mismatch')
    for row in read(out/'invalid_output_failure_categories_by_judge_v1.json'):
        j=row['judge'];c=row['failure_category']
        n=sum(v for (jj,p,cc),v in pc.items() if (j=='ALL' or j==jj) and c==cc)
        nf=sum(v for (jj,p,cc),v in fc.items() if (j=='ALL' or j==jj) and c==cc)
        ni=sum(v for (jj,p),v in invalid.items() if j=='ALL' or j==jj)
        nt=sum(v for (jj,p),v in totals.items() if j=='ALL' or j==jj)
        check(row['primary_count']==n and row['all_flags_count']==nf and row['invalid_denominator']==ni and row['production_denominator']==nt,'judge category count')
        check(row['primary_rate_among_invalid']==n/ni and row['all_flags_rate_among_invalid']==nf/ni and row['primary_rate_among_production']==n/nt,'judge category rate')
    for row in read(out/'invalid_output_failure_categories_by_pass_v1.json'):
        j,p,c=row['judge'],row['pass'],row['failure_category'];ni=invalid[j,p]
        check(row['primary_count']==pc[j,p,c] and row['all_flags_count']==fc[j,p,c] and row['invalid_denominator']==ni and row['production_denominator']==totals[j,p],'pass accounting')
        check(row['primary_rate_among_invalid']==(pc[j,p,c]/ni if ni else None) and row['all_flags_rate_among_invalid']==(fc[j,p,c]/ni if ni else None),'pass rates')
    for row in read(out/'invalid_output_recoverability_v1.json'):
        j,p,rec=row['judge'],row['pass'],row['recoverability']
        n=sum(v for (jj,pp,rr),v in rc.items() if (j=='ALL' or j==jj) and (p=='ALL' or p==pp) and rr==rec)
        ni=sum(v for (jj,pp),v in invalid.items() if (j=='ALL' or j==jj) and (p=='ALL' or p==pp))
        nt=sum(v for (jj,pp),v in totals.items() if (j=='ALL' or j==jj) and (p=='ALL' or p==pp))
        check(row['count']==n and row['invalid_denominator']==ni and row['production_denominator']==nt,'recoverability accounting')
        check(row['rate_among_invalid']==(n/ni if ni else None) and row['rate_among_production']==n/nt,'recoverability rates')
    for row in read(out/'invalid_output_forensic_summary_v1.json'):
        j=row['judge'];nt=sum(v for (jj,p),v in totals.items() if j=='ALL' or j==jj);ni=sum(v for (jj,p),v in invalid.items() if j=='ALL' or j==jj)
        check(row['total_production_calls']==nt and row['invalid_calls']==ni and row['invalid_rate']==ni/nt,'summary accounting')
        for rec in ('RECOVERABLE_UNAMBIGUOUS','AMBIGUOUS','NONRECOVERABLE'):
            check(row[rec]==sum(v for (jj,p,rr),v in rc.items() if (j=='ALL' or j==jj) and rr==rec),'summary recovery')
    for row in read(out/'invalid_output_length_termination_v1.json'):
        j,p,s=row['judge'],row['pass'],row['original_parser_status'];hist=lengths[j,p,s];n=sum(hist.values())
        check(row['calls']==n and row['cap_hit_count']==sum(v for (l,c,stop,e),v in hist.items() if c),'length accounting')
        check(row['native_eos_count']==sum(v for (l,c,stop,e),v in hist.items() if stop=='native_eos'),'EOS count')
        check(row['max_new_tokens_stop_count']==sum(v for (l,c,stop,e),v in hist.items() if stop=='max_new_tokens'),'cap stop count')
        check(row['empty_generation_count']==sum(v for (l,c,stop,e),v in hist.items() if e),'empty generation count')
        check(row['mean_continuation_tokens']==sum(l*v for (l,c,stop,e),v in hist.items())/n,'length mean')
        check(row['min_continuation_tokens']==min(l for l,c,stop,e in hist) and row['max_continuation_tokens']==max(l for l,c,stop,e in hist),'length range')
        check(row['truncated_primary_count']==(pc[j,p,'TRUNCATED_OUTPUT'] if s=='model_invalid' else None),'truncation counts')
    # Confirm CSV/JSON parity independently for every requested paired table.
    import csv
    for path in out.glob('*.csv'):
        rows=read(path.with_suffix('.json'))
        with path.open(newline='') as f:cs=list(csv.DictReader(f))
        check(len(rows)==len(cs),'CSV/JSON row count')
        for a,b in zip(rows,cs):
            check(set(a)==set(b) and all(b[k]==('' if v is None else str(v)) for k,v in a.items()),'CSV/JSON value parity')
    human=read(out/'invalid_output_human_validation_v1.json')
    check(human['status']=='PENDING_ACTUAL_HUMAN_REVIEW' and human['reviewed_by_human']==0,'human review falsely claimed')
    sample=read(out/'invalid_output_human_validation_blinded_sample_v1.json');key=read(out/'invalid_output_human_validation_automated_key_v1.json')
    check(len(sample)==len(key)==human['sample_size'],'human sample accounting')
    check(len({x['call_id'] for x in key})==len(key),'duplicate human sample ID')
    check(all(x['human_primary_failure_reason'] is None and x['human_recoverability'] is None for x in sample),'unperformed human review filled')
    strat=Counter((x['judge'],x['pass'],x['primary_failure_reason']) for x in key)
    for (j,p,c),n in pc.items():
        if n:check(strat[j,p,c]==(n if c=='OTHER' else min(5,n)),'human stratification coverage')
    recommendation=read(out/'invalid_output_relaxed_parser_recommendation_v1.json')
    check(recommendation['scientific_performance_under_relaxed_parser']=='NOT CALCULATED' and recommendation['relaxed_parser_created'] is False,'forbidden relaxed analysis')
    artifacts={str(p.relative_to(root)):digest(p) for p in out.iterdir() if p.is_file()}
    result={'status':'PASS','scope':'INDEPENDENT_AUTOMATED_FORENSIC_AUDIT_ONLY',
        'overall_diagnostic_status':'STOP_HUMAN_VALIDATION_PENDING','invalid_population':count,
        'production_population':len(seen),'per_pass_invalid':observed,'all_raw_hashes_verified':True,
        'category_counts_precedence_recoverability_judge_pass_accounting':'PASS',
        'valid_records_in_diagnostic':0,'primary_parser_statuses_unchanged':True,'sealed_primary_results':'UNCHANGED',
        'scientific_performance_under_relaxed_parser':'NOT CALCULATED','diagnostic_procedure_disagreements':disagreements,
        'secondary_structure_details_counts':dict(flags_secondary),'human_validation':'PENDING',
        'completion_manifest_issued':False,'taxonomy_sha256':digest(out/'invalid_output_taxonomy_freeze_v2.json'),
        'auditor_sha256':digest(__file__),'artifacts':artifacts}
    dest=out/'independent_invalid_output_forensic_audit_v1.json'
    with dest.open('xb') as f:f.write((json.dumps(result,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode())
    with dest.with_suffix('.sha256').open('x') as f:f.write(digest(dest)+'  '+dest.name+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='artifacts'},indent=2),flush=True)

if __name__=='__main__':audit()
