#!/usr/bin/env python3
"""Stream the frozen execution-only call expansion; no model or outcomes."""
from collections import Counter
import hashlib
from pathlib import Path
import sys
import maideup_pairwise_primary_v1_production_runtime as r

CODE_PATHS = [
 "scripts/maideup_pairwise_primary_v1_production_runtime.py",
 "scripts/build_maideup_pairwise_primary_v1_production_calls.py",
 "scripts/run_maideup_pairwise_primary_v1_production.py",
 "scripts/reconcile_maideup_pairwise_primary_v1_production_pass.py",
 "scripts/audit_maideup_pairwise_primary_v1_production_preflight.py",
 "scripts/submit_maideup_pairwise_primary_v1_production_pass.py",
 "slurm/run_maideup_pairwise_primary_v1_production.sbatch",
 "slurm/run_maideup_pairwise_primary_v1_production_canary.sbatch",
 "tests/test_build_maideup_pairwise_primary_v1_production_calls.py",
 "tests/test_run_maideup_pairwise_primary_v1_production.py",
 "tests/test_reconcile_maideup_pairwise_primary_v1_production_pass.py",
 "tests/test_audit_maideup_pairwise_primary_v1_production_preflight.py"]
CODE_PATHS.append("tests/pairwise_primary_production_fixtures.py")

def expand(execution, models):
    for trial in execution:
        r.p.validate_execution_record(trial)
        for judge,model in models.items():
            yield dict(trial,schema_version="maideup_pairwise_primary_production_call_v1",production_version=r.VERSION,call_id=judge+"::"+trial["trial_id"],judge_id=judge,batch_size=1,model_fingerprint_sha256=model["model_fingerprint_sha256"])

def select_canary(suite_rows, execution):
    """Two pairs per category, then two extra pairs; one trial per chosen pair."""
    def rank(pair,suffix=""):
        return r.p.text_sha(f"{r.p.EXPERIMENT_ID}|{r.p.ROOT_SEED}|PRODUCTION_RUNNER_CANARY|{pair}|{suffix}")
    selected=[]
    for category in ("balanced_core","context_stress","length_imbalance_stress"):
        selected+=sorted((row for row in suite_rows if row["selection_reason"]==category),key=lambda x:rank(x["pair_id"]))[:2]
    used={x["pair_id"] for x in selected}
    selected+=sorted((x for x in suite_rows if x["pair_id"] not in used),key=lambda x:rank(x["pair_id"]))[:2]
    trials={(t["pair_id"],t["pass_order"]):t for t in execution}
    result=[]
    for index,row in enumerate(selected):
        t=trials[(row["pair_id"],index%4+1)]
        result.append({"schema_version":"maideup_pairwise_primary_production_canary_selection_v1","experiment_id":r.p.EXPERIMENT_ID,"canary_only":True,"scientific_use":False,"trial_id":t["trial_id"],"pair_id":t["pair_id"],"pass_id":t["pass_id"],"selection_reason":row["selection_reason"],"selection_rank_sha256":rank(row["pair_id"]),"namespace":"PRODUCTION_RUNNER_CANARY"})
    return result

def main():
    before=r.verify_upstream()
    prod=r.ROOT/r.PRODUCTION_REL
    r.require(not prod.exists() or not any(p.is_file() for p in prod.rglob('*')), "STOP: unexpected production data")
    models=r.model_bindings();stats={};counts=Counter();pair_order={}
    with (r.ROOT/r.CALL_REL).open("xb") as out:
        for call in expand(r.c4.jsonl(r.ROOT/r.c4.DATA_REL/"execution_trial_manifest_v1.jsonl"),models):
            r.require(set(call)==r.CALL_FIELDS,"call allowlist")
            r.c4.write_row(out,call);counts[call["pass_id"]]+=1
            key=(call["pass_id"],call["judge_id"])
            if key not in stats:stats[key]=[0,call["call_id"],call["call_id"]]
            stats[key][0]+=1;stats[key][2]=call["call_id"]
        out.flush();__import__('os').fsync(out.fileno())
    call_sha=r.c4.file_sha(r.ROOT/r.CALL_REL)
    with (r.ROOT/r.UNIT_REL).open("xb") as out:
        for order,(pass_id,*_) in enumerate(r.p.PASSES,1):
            for backend in r.c4.BACKENDS:
                judge="pairwise_primary_v1::"+backend;n,first,last=stats[(pass_id,judge)]
                r.require(n==9599,"job unit count")
                r.c4.write_row(out,{"schema_version":"maideup_pairwise_primary_production_job_unit_v1","experiment_id":r.p.EXPERIMENT_ID,"production_version":r.VERSION,"job_unit_id":r.unit_id(backend,pass_id),"pass_id":pass_id,"pass_order":order,"judge_id":judge,"backend_id":backend,"expected_calls":n,"first_call_id":first,"last_call_id":last,"call_manifest_sha256":call_sha,"model_fingerprint_sha256":models[judge]["model_fingerprint_sha256"],"decoding_contract_sha256":r.c4.file_sha(r.ROOT/r.c4.CONFIG_REL/"decoding_contract_v1.json"),"qualified_runtime_contract_sha256":r.c4.file_sha(r.ROOT/r.c5.CONTRACT_REL),"output_namespace":str(r.PRODUCTION_REL/pass_id/backend)})
    execution=list(r.c4.jsonl(r.ROOT/r.c4.DATA_REL/"execution_trial_manifest_v1.jsonl"))
    selected=select_canary(list(r.c4.jsonl(r.ROOT/r.c5.SUITE_REL)),execution)
    with (r.ROOT/r.CANARY_MANIFEST_REL).open("xb") as out:
        for row in selected:r.c4.write_row(out,row)
    report={"status":"BUILT_REQUIRES_INDEPENDENT_AUDIT","scientific_use":False,"production_version":r.VERSION,"total_calls":sum(counts.values()),"calls_per_pass":dict(counts),"job_units":len(stats),"peak_login_rss_mib":r.rss_mib(),"frozen_upstream_before":before,"frozen_upstream_after":r.verify_upstream()}
    r.exclusive_json(r.ROOT/r.c4.DATA_REL/"production_call_manifest_report_v1.json",report)
    bindings=[{"path":str(path),"sha256":r.c4.file_sha(r.ROOT/path)} for path in [*map(Path,CODE_PATHS),r.CALL_REL,r.UNIT_REL,r.CANARY_MANIFEST_REL,r.c4.DATA_REL/"production_call_manifest_report_v1.json"]]
    r.exclusive_json(r.ROOT/r.CONTRACT_REL,{"schema_version":"maideup_pairwise_primary_production_contract_v1","experiment_id":r.p.EXPERIMENT_ID,"production_version":r.VERSION,"status":"BUILT_NOT_AUTHORIZED","production_authorized":False,"batch_size":1,"maximum_infrastructure_attempts":3,"generation_kwargs":r.p.GENERATION_KWARGS,"fresh_context":True,"model_invalid_terminal":True,"native_b1_source_path":str(r.C5_SOURCE_REL),"native_b1_source_sha256":r.C5_SOURCE_SHA,"native_b1_ast_sha256":r.p.text_sha(__import__('ast').dump(__import__('ast').Module(body=r.qualified_native_b1_ast(),type_ignores=[]),include_attributes=False)),"upstream":before,"production_namespace":str(r.PRODUCTION_REL),"canary_namespace":str(r.CANARY_REL),"passes":[x[0] for x in r.p.PASSES],"judge_order":list(r.c4.BACKENDS),"slurm":{"array":"0-7%4","gpu":"gpu:ada:1","gpu_model":"NVIDIA L40S","cpus":8,"memory":"64G","walltime":"08:00:00","resource_basis":"slowest C5 B1 0.647 examples/s; 9599 calls approximately 4.12h; 8h includes model load/I/O and operational headroom; WAVE MaxTime 7 days"},"bindings":bindings})
    print(report)

if __name__=="__main__":main()
