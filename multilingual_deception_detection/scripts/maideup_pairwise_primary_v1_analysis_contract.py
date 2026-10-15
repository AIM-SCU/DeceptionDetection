"""CPU-only, outcome-free Checkpoint 7 contracts and integrity checks."""
import hashlib
from pathlib import Path
import platform
import sys
import maideup_pairwise_primary_v1_production_runtime as r

ROOT = r.ROOT
CONFIG = r.c4.CONFIG_REL
REPORT = Path('reports/maideup_pairwise_primary_v1/checkpoint7_analysis_preproduction_v1')
FIXTURES = Path('tests/fixtures/maideup_pairwise_primary_v1_analysis')
CONTRACT = CONFIG/'analysis_contract_v1.json'
FREEZE = CONFIG/'analysis_freeze_v1.json'
COMPOSITION = r.PRODUCTION_REL/'production_composition_v1.json'
SCIENCE = r.c4.DATA_REL/'scientific_trial_manifest_v1.jsonl'
PASSES = tuple(x[0] for x in r.p.PASSES)
JUDGES = tuple('pairwise_primary_v1::'+x for x in r.c4.BACKENDS)
REPLICATES = 10000
SEED_PAYLOAD = f'{r.p.EXPERIMENT_ID}|{r.p.ROOT_SEED}|ANALYSIS_BOOTSTRAP'
SEED = int.from_bytes(hashlib.sha256(SEED_PAYLOAD.encode()).digest()[:8], 'big') & 0x7fffffffffffffff
UPSTREAM = dict(r.UPSTREAM, **{
 str(r.BUNDLE_REL): '45a126fb9c59dc5ca8b48565c4eb6a032e7d36c6ff0f7922ffbc0d27a4286e59',
 str(r.CALL_REL): 'cd5ee35f260cee8e4c0aae2d4282e3e9112fef2fd369e6abbb368d5ae81a1bc7',
 str(r.UNIT_REL): '82f104f8f467546f23c482877a686efa368127e9329d01318153f5fe1d85588d'})
require = r.require

def verify_upstream():
    """Hash response-containing artifacts as opaque bytes; never parse outcomes."""
    for path, expected in UPSTREAM.items():
        require(r.c4.file_sha(ROOT/path)==expected, 'frozen upstream drift: '+path)
    r.verify_upstream(); r.verify_contract()
    for item in r.c4.read_json(ROOT/r.BUNDLE_REL)['artifacts']:
        require(r.c4.file_sha(ROOT/item['path'])==item['sha256'], 'C6 transitive drift: '+item['path'])
    return dict(UPSTREAM)

def empty_production():
    files = [p for p in (ROOT/r.PRODUCTION_REL).rglob('*') if p.is_file()]
    require(not files, 'STOP: unexpected production files; contents were not inspected')
    return {'production_completed_calls': 0, 'production_files': 0, 'outcome_content_inspected': False}

def environment():
    return {'python': sys.version, 'platform': platform.platform(), 'statistics_dependencies': 'Python standard library only'}

def safe_path(raw, base=ROOT):
    path = (base/raw).resolve()
    require(path.is_relative_to(ROOT), 'path outside workspace')
    return path

def verify_freeze():
    freeze = r.c4.read_json(ROOT/FREEZE)
    detached = (ROOT/FREEZE.with_suffix('.sha256')).read_text().split()[0]
    require(detached==r.c4.file_sha(ROOT/FREEZE), 'analysis freeze drift')
    require(freeze['status']=='ANALYSIS_FROZEN_AWAITING_PRODUCTION', 'analysis is not frozen')
    for item in freeze['artifacts']:
        require(r.c4.file_sha(ROOT/item['path'])==item['sha256'], 'frozen analysis drift: '+item['path'])
    return freeze
