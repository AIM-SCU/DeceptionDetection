"""Checkpoint 8C shared IO only; no scientific metric functions."""
import csv
import hashlib
import json
import gzip
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/maideup_pairwise_primary_v1/relaxed_sensitivity_analysis_v1'
PRIMARY = ROOT/'results/maideup_pairwise_primary_v1/analysis_v1'
QUAL = ROOT/'results/maideup_pairwise_primary_v1/relaxed_parser_qualification_v1'
FREEZE = ROOT/'configs/judge/maideup_pairwise_primary_v1/relaxed_parser_sensitivity_freeze_v1.json'
QUAL_CALLS = QUAL/'relaxed_parser_call_qualification_v1.jsonl'
LABEL = 'RELAXED_POSTHOC_SENSITIVITY'
SEED = 6326643992990078352
REPS = 10000

def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def canonical(x):
    return (json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()

def read(p): return json.loads(Path(p).read_bytes())
def rows(p):
    opener=gzip.open if str(p).endswith('.gz') else open
    with opener(p,'rb') as f:
        for b in f: yield json.loads(b)

def rel(p): return str(Path(p).relative_to(ROOT))
def write(name,x):
    with (OUT/name).open('xb') as f: f.write(canonical(x))

def table(name,records,provenance):
    write(name+'.json',{'analysis_label':LABEL,'provenance':provenance,'rows':records})
    with (OUT/(name+'.csv')).open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader()
        w.writerows({k:'NA' if v is None else v for k,v in r.items()} for r in records)

def verify():
    # Read-only verification of every strict, upstream, index and raw-ledger hash.
    import run_maideup_invalid_output_forensic_v1 as original
    require(sha(FREEZE)=='02b9a63de852d4f53f20b4db9bb4e28c09f67affe38b77ff47692b75db499e97','STOP: freeze hash')
    freeze=read(FREEZE)
    require(freeze['status']=='RELAXED_PARSER_SENSITIVITY_FROZEN_AWAITING_ANALYSIS','STOP: freeze status')
    require(FREEZE.with_suffix('.sha256').read_text().split()[0]==sha(FREEZE),'STOP: freeze detached hash')
    snapshot={rel(FREEZE):sha(FREEZE)}
    for p,h in freeze['artifacts'].items():
        require(sha(ROOT/p)==h,'STOP: frozen artifact drift '+p);snapshot[p]=h
    composition,strict=original.verify();snapshot.update(strict)
    # Frozen engine/contract are also authenticated by the sealed strict provenance.
    p=read(PRIMARY/'primary_analysis_complete_v1.json')['provenance']
    for field,path in [('analysis_code_sha256','scripts/analyze_maideup_pairwise_primary_v1.py'),
                       ('analysis_contract_sha256','configs/judge/maideup_pairwise_primary_v1/analysis_contract_v1.json')]:
        require(sha(ROOT/path)==p[field],'STOP: scientific definition drift');snapshot[path]=p[field]
    q=read(QUAL/'relaxed_parser_full_population_qualification_v1.json')
    expected={'strict_invalid':118739,'parser_a_recovered':93633,'parser_b_recovered':93640,
              'jointly_recovered_same_assignment':93633,'parser_disagreements':7,
              'RECOVERED_VALID':93633,'STRICT_VALID':188429,'UNRECOVERABLE_INVALID':25106,'total_calls':307168}
    require(all(q['counts'][k]==v for k,v in expected.items()),'STOP: qualification accounting')
    require(q['strict_valid_assignments_unchanged']==188429 and q['strict_valid_recovery_invocations']==0,'STOP: strict mutation')
    return composition,snapshot

def provenance(snapshot):
    return {'experiment_id':'MAIDEUP_PAIRWISE_PRIMARY_V1','analysis_type':'POSTHOC_RELAXED_PARSER_SENSITIVITY',
            'analysis_label':LABEL,'strict_primary_label':'STRICT_PRIMARY','strict_primary_status':'UNCHANGED',
            'strict_primary_completion_sha256':sha(PRIMARY/'primary_analysis_complete_v1.json'),
            'relaxed_parser_freeze_sha256':sha(FREEZE),'qualification_calls_sha256':sha(QUAL_CALLS),
            'human_validation':'NOT PERFORMED','bootstrap_seed':SEED,'bootstrap_replicates':REPS,
            'input_snapshot_sha256':hashlib.sha256(canonical(snapshot)).hexdigest()}
