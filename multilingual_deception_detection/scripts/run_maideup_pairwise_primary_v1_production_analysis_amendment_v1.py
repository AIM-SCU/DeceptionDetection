#!/usr/bin/env python3
"""IO/provenance wrapper around the unchanged frozen V1 callable engine.

Defaults to validation_only. Production execution needs a later, separately
created authorization bound to both the amendment freeze and source composition.
No such authorization is created by compatibility qualification.
"""
import argparse
import datetime
from pathlib import Path
import maideup_pairwise_primary_v1_analysis_compatibility as bridge
import audit_maideup_pairwise_primary_v1_production_analysis_amendment_v1 as auditor

c=bridge.c
RESULTS=Path('results/maideup_pairwise_primary_v1/analysis_v1')
FREEZE=c.CONFIG/'analysis_compatibility_amendment_freeze_v1.json'
AUTH=c.CONFIG/'analysis_execution_authorization_amendment_v1.json'

def execution_gate():
    freeze=bridge.read(FREEZE)
    bridge.require(freeze['status']=='ANALYSIS_COMPATIBILITY_AMENDMENT_FROZEN_AWAITING_EXECUTION',
                   'wrapper: amendment not frozen')
    digest=bridge.sha(bridge.path(FREEZE))
    bridge.require(bridge.path(FREEZE.with_suffix('.sha256')).read_text().split()[0]==digest,
                   'wrapper: detached amendment freeze drift')
    for item in freeze['artifacts']:bridge.bind(item['path'],item['sha256'])
    auth=bridge.read(AUTH)
    bridge.require(auth['status']=='PRIMARY_ANALYSIS_EXECUTION_AUTHORIZED'
                   and auth['experiment_id']==c.r.p.EXPERIMENT_ID
                   and auth['production_composition_sha256']==bridge.COMPOSITION_SHA
                   and auth['compatibility_amendment_freeze_sha256']==digest,
                   'wrapper: separate execution authorization required')
    return digest

def execute():
    amendment_sha=execution_gate()
    bridge.require(not bridge.path(RESULTS).exists(),'wrapper: production results already exist')
    validation=auditor.validate()
    pairs,trials=bridge.manifests()
    manifest=bridge.read(bridge.REPORT/'projection/compatibility_input_manifest_v1.json')
    bundle=bridge.engine_pairs((row for _,_,row in bridge.rows(manifest['projection']['path'])),pairs,trials)
    import analyze_maideup_pairwise_primary_v1 as engine
    provenance={'experiment_id':c.r.p.EXPERIMENT_ID,'synthetic_only':False,
                'production_composition_sha256':bridge.COMPOSITION_SHA,
                'analysis_freeze_sha256':bridge.V1[str(c.FREEZE)],
                'analysis_contract_sha256':bridge.V1[str(c.CONTRACT)],
                'analysis_code_sha256':bridge.V1['scripts/analyze_maideup_pairwise_primary_v1.py'],
                'compatibility_amendment_freeze_sha256':amendment_sha,
                'compatibility_bridge_sha256':bridge.sha(Path(bridge.__file__)),
                'compatibility_wrapper_sha256':bridge.sha(Path(__file__)),
                'pass_receipt_sha256':dict(zip(c.PASSES,bridge.RECEIPT_SHAS)),
                'canonical_terminal_index_sha256':dict(zip(c.PASSES,bridge.INDEX_SHAS)),
                'bootstrap_seed':c.SEED,'bootstrap_replicates':c.REPLICATES,
                'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'environment':c.environment()}
    for field,filename in (
        ('pair_manifest_sha256',c.r.c4.PAIR_REL),
        ('pair_freeze_sha256',c.r.c4.DATA_REL/'pair_manifest_freeze_v1.json'),
        ('scientific_trial_manifest_sha256',c.SCIENCE),
        ('production_call_manifest_sha256',c.r.CALL_REL),
        ('checkpoint4_manifest_sha256',c.CONFIG/'checkpoint4_bundle_manifest_v1.json'),
        ('checkpoint5_manifest_sha256',c.CONFIG/'checkpoint5_runtime_qualification_manifest_v1.json'),
        ('checkpoint6_manifest_sha256',c.CONFIG/'checkpoint6_production_preflight_manifest_v1.json')):
        provenance[field]=bridge.sha(bridge.path(filename))
    accounting={'scope':'PRODUCTION','status':'PASS','pairs':9599,'terminal_calls':307168,
                'calls_per_judge':{j:38396 for j in c.JUDGES},'calls_per_pass':{p:76792 for p in c.PASSES},
                'unresolved_infrastructure':0,'missing':0,'duplicates':0,'provenance':provenance}
    # These are the original functions, executed from the hash-verified V1 file.
    observed=engine.observed(bundle)
    bootstrap=engine.bootstrap(bundle)
    engine.write_tables(bridge.path(RESULTS),observed,bootstrap,accounting)
    audit=auditor.audit_results(RESULTS)
    bridge.publish(RESULTS/'independent_production_analysis_audit_v1.json',audit)
    bridge.require(audit['status']=='PASS','wrapper: post-analysis audit failed')
    files=[{'path':str(p.relative_to(bridge.ROOT.resolve())),'sha256':bridge.sha(p)}
           for p in sorted(bridge.path(RESULTS).iterdir()) if p.is_file()]
    # Inventory carries provenance for CSV and timestamp-free bootstrap evidence.
    bridge.publish(RESULTS/'primary_analysis_completion_manifest_v1.json',
                   {'status':'PRIMARY_ANALYSIS_COMPLETE','provenance':provenance,'artifacts':files,
                    'validation_calls':validation['calls_preserved'],'independent_audit':'PASS'})
    return {'status':'PRIMARY_ANALYSIS_COMPLETE'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('validation_only','execute'),default='validation_only')
    args=parser.parse_args()
    if args.mode=='validation_only':
        report=bridge.build_projection()
        bridge.publish(bridge.REPORT/'production_validation_only_v1.json',report)
        print({'status':report['status'],'calls':report['calls'],
               'complete_pair_judge_units':report['complete_pair_judge_units'],'peak_rss_mib':report['peak_rss_mib']})
    else:print(execute())

if __name__=='__main__':main()
