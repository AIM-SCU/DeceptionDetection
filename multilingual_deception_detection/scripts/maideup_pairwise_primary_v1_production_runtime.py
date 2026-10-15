#!/usr/bin/env python3
"""Weight-free contracts and durable, append-only production mechanics."""
import ast
from collections import defaultdict
from contextlib import contextmanager
import copy
import datetime
import fcntl
import functools
import hashlib
import json
import os
from pathlib import Path
import resource

import build_maideup_pairwise_primary_v1_trials as c4
import build_maideup_pairwise_primary_v1_qualification_suite as c5
import maideup_pairwise_primary_v1_protocol as p
from maideup_pairwise_primary_v1_protocol import require

ROOT = c4.ROOT
VERSION = "MAIDEUP_PAIRWISE_PRIMARY_V1_PRODUCTION_V1"
REPORT_REL = Path("reports/maideup_pairwise_primary_v1/checkpoint6_production_preflight_v1")
PRODUCTION_REL = Path("results/maideup_pairwise_primary_v1/production_v1")
IMPLEMENTATION_REVISION = 2
CANARY_REL = REPORT_REL / "canary_attempt_2"
CALL_REL = c4.DATA_REL / "production_call_manifest_v1.jsonl"
UNIT_REL = c4.DATA_REL / "production_job_units_v1.jsonl"
CANARY_MANIFEST_REL = c4.DATA_REL / "production_runner_canary_v1.jsonl"
CONTRACT_REL = c4.CONFIG_REL / "production_contract_v2.json"
UNIVERSE_AUDIT_REL = REPORT_REL / "production_universe_independent_audit_v2.json"
CANARY_AUDIT_REL = REPORT_REL / "canary_independent_audit_v2.json"
CPU_RESULTS_REL = REPORT_REL / "cpu_test_results_v2.json"
FINAL_AUDIT_REL = REPORT_REL / "final_independent_preflight_v2.json"
BUNDLE_REL = c4.CONFIG_REL / "checkpoint6_production_preflight_manifest_v1.json"
C5_SOURCE_REL = Path("scripts/run_maideup_pairwise_primary_v1_runtime_qualification.py")
C5_SOURCE_SHA = "aa7ad66cb0c104ec6d9b017e9fa5be5a09b431a6799387d584924a5fe2203270"
UPSTREAM = {
    str(c4.PAIR_REL): c4.PAIR_SHA, str(c4.FREEZE_REL): c4.FREEZE_SHA,
    str(c4.CONFIG_REL / "checkpoint4_bundle_manifest_v1.json"): c5.BUNDLE_SHA,
    str(c4.CONFIG_REL / "qualified_batch_registry_v1.json"): "dfdf34dd9b01a2273fc5a2fd699c611af52a475f620e6ef736390e8afe4c9e75",
    str(c4.CONFIG_REL / "checkpoint5_runtime_qualification_manifest_v1.json"): "2d76147c417e6b1ead8d8dba4d94b10631cc5c908995b04c4683fe5d003c12a3",
}
CALL_FIELDS = p.EXECUTION_FIELDS | frozenset(("production_version", "call_id", "judge_id", "batch_size", "model_fingerprint_sha256"))
UNIT_FIELDS = frozenset(("schema_version", "experiment_id", "production_version", "job_unit_id", "pass_id", "pass_order", "judge_id", "backend_id", "expected_calls", "first_call_id", "last_call_id", "call_manifest_sha256", "model_fingerprint_sha256", "decoding_contract_sha256", "qualified_runtime_contract_sha256", "output_namespace"))
FORBIDDEN = frozenset(("ground_truth", "true_label", "true_target_class", "source", "assigned_generator", "correct_answer", "correctness", "sentiment", "city", "hotel", "human_record_id", "ai_record_id", "source_generator", "target_generator"))
EVENTS = frozenset(("started", "tokens_completed", "completed_generation", "infrastructure_failure"))
ATTEMPT_EXTRA = frozenset(("attempt_id", "attempt_number", "event", "runtime_status", "canary_only", "scientific_use", "output_namespace", "header_path", "header_sha256", "runner_sha256", "production_contract_sha256", "execution_manifest_sha256", "call_manifest_sha256", "decoding_contract_sha256", "tokenizer_config_sha256", "chat_template_sha256", "dtype", "gpu_model", "gpu_uuid", "slurm_job_id", "slurm_task_id", "timestamp_utc", "elapsed_seconds", "input_token_count", "input_ids_sha256", "attention_mask_sha256", "generated_continuation_token_ids", "continuation_sha256", "continuation_length", "raw_decoded_response", "raw_response_sha256", "parser_status", "parsed_assignment", "stop_reason", "cap_hit", "infrastructure_error", "applied_seed", "fresh_context", "effective_generation_kwargs", "memory_timing"))
ATTEMPT_FIELDS = CALL_FIELDS | ATTEMPT_EXTRA

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def canonical(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode("utf-8")

def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def exclusive_json(path, row):
    """Publish a fully fsynced file without replacing any previous evidence."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("."+path.name+"."+str(os.getpid())+".tmp")
    with temp.open("xb") as f:
        f.write(canonical(row)); f.flush(); os.fsync(f.fileno())
    try: os.link(temp, path)
    finally: temp.unlink()
    fsync_directory(path.parent)

def verify_upstream():
    for path, sha in UPSTREAM.items(): require(c4.file_sha(ROOT/path)==sha, "FAIL: frozen upstream drift: "+path)
    c5.verify_frozen(); c5.verify_implementation()
    bundle = c4.read_json(ROOT/c4.CONFIG_REL/"checkpoint5_runtime_qualification_manifest_v1.json")
    for item in bundle["artifacts"]: require(c4.file_sha(ROOT/item["path"])==item["sha256"], "FAIL: transitive C5 drift: "+item["path"])
    require(c4.file_sha(ROOT/bundle["artifact_inventory_path"])==bundle["artifact_inventory_sha256"], "C5 inventory drift")
    registry = c4.read_json(ROOT/c4.CONFIG_REL/"qualified_batch_registry_v1.json")
    require(len(registry["judges"])==8 and all(j["selected_production_candidate_batch_size"]==1 for j in registry["judges"]), "B>1 prohibited")
    return dict(UPSTREAM)

def verify_contract():
    contract = c4.read_json(ROOT/CONTRACT_REL)
    require(contract["production_version"]==VERSION and contract["batch_size"]==1 and contract["maximum_infrastructure_attempts"]==3, "production contract identity")
    require(contract["generation_kwargs"]==p.GENERATION_KWARGS, "frozen decoding override")
    for item in contract["bindings"]: require(c4.file_sha(ROOT/item["path"])==item["sha256"], "production artifact drift: "+item["path"])
    return contract

@functools.lru_cache(maxsize=1)
def model_bindings():
    return {j["pairwise_judge_id"]: j["model_binding"] for j in c4.read_json(ROOT/c4.CONFIG_REL/"judge_runtime_registry_v1.json")["judges"]}

def execution_for_call(row):
    require(type(row) is dict and set(row)==CALL_FIELDS, "call field allowlist")
    require(row["schema_version"]=="maideup_pairwise_primary_production_call_v1" and row["production_version"]==VERSION, "call version")
    require(row["batch_size"]==1 and type(row["batch_size"]) is int, "B>1 prohibited")
    require(row["judge_id"] in model_bindings() and row["call_id"]==row["judge_id"]+"::"+row["trial_id"], "call identity")
    require(row["model_fingerprint_sha256"]==model_bindings()[row["judge_id"]]["model_fingerprint_sha256"], "call fingerprint")
    execution={key:row[key] for key in p.EXECUTION_FIELDS}; execution["schema_version"]=p.EXECUTION_SCHEMA
    return p.validate_execution_record(execution)

def unit_id(backend, pass_id): return pass_id+"::"+backend

def attempt_identity(call_id, number, canary=False):
    prefix='CANARY_ONLY::implementation_'+str(IMPLEMENTATION_REVISION)+'::' if canary else ''
    return prefix+call_id+'::attempt_'+str(number)

def calls_for(backend, pass_id=None, canary=False):
    judge="pairwise_primary_v1::"+backend
    canary_ids={r["trial_id"] for r in c4.jsonl(ROOT/CANARY_MANIFEST_REL)} if canary else None
    for row in c4.jsonl(ROOT/CALL_REL):
        if row["judge_id"]==judge and (canary_ids is None and row["pass_id"]==pass_id or canary_ids is not None and row["trial_id"] in canary_ids):
            execution_for_call(row); yield row

def native_reference_inputs(backend, trial_ids):
    return {r["trial_id"]:{k:r.get(k) for k in ("input_ids_sha256", "input_token_count", "attention_mask_sha256")} for r in c4.jsonl(ROOT/c5.REPORT_REL/backend/"sweep/native_inputs.jsonl") if r["trial_id"] in trial_ids}

def qualified_native_b1_ast():
    """Reuse the exact frozen C5 B1 branch; never copy or change its sampler."""
    require(c4.file_sha(ROOT/C5_SOURCE_REL)==C5_SOURCE_SHA, "qualified B1 source drift")
    tree=ast.parse((ROOT/C5_SOURCE_REL).read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="run_generation")
    branches=[n for n in ast.walk(function) if isinstance(n,ast.If) and ast.unparse(n.test)=="size == 1 or len(group) == 1"]
    require(len(branches)==1, "qualified native B1 branch unresolved")
    return copy.deepcopy(branches[0].body)

@functools.lru_cache(maxsize=1)
def compiled_native_b1():
    body=qualified_native_b1_ast()
    body.append(ast.parse("return generated, applied_seeds, draw_counts, seeding").body[0])
    function=ast.FunctionDef(name="_qualified_native_b1",args=ast.arguments(posonlyargs=[],args=[ast.arg(arg=x) for x in ("adapter","torch","batch","kwargs","group")],kwonlyargs=[],kw_defaults=[],defaults=[]),body=body,decorator_list=[])
    namespace={"require":require}; code=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    exec(compile(code,str(ROOT/C5_SOURCE_REL),"exec"),namespace)
    return namespace["_qualified_native_b1"]

def native_b1_generate(adapter, torch, batch, kwargs, execution):
    require(kwargs==p.generation_kwargs(model_bindings()[execution["judge_id"]]["native_eos_token_ids"],model_bindings()[execution["judge_id"]]["native_pad_token_id"]), "generation kwargs override")
    require(batch["input_ids"].shape[0]==1 and "past_key_values" not in batch, "native B1 fresh input required")
    return compiled_native_b1()(adapter,torch,batch,kwargs,[execution])

@contextmanager
def writer_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/".writer.lock").open("a+b") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)

def ledger_rows(directory, recover=False):
    """Keep partial bytes unchanged; seal their hash and continue in a new segment."""
    segments=sorted(directory.glob("attempts_*.jsonl"))
    for path in segments:
        offset=0
        with path.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    require(not f.read(1), "non-final partial line")
                    receipt_path=path.with_suffix(".partial_receipt.json")
                    evidence={"segment":path.name,"segment_sha256":c4.file_sha(path),"valid_prefix_bytes":offset,"partial_bytes":len(line),"partial_sha256":hashlib.sha256(line).hexdigest(),"preserved_without_rewrite":True}
                    if receipt_path.exists(): require(c4.read_json(receipt_path)==evidence,"partial receipt drift")
                    elif recover and path==segments[-1]: exclusive_json(receipt_path,evidence)
                    else: raise p.ProtocolError("unsealed truncated final ledger line: "+str(path))
                    break
                row=p.strict_json(line.decode("utf-8"));require(type(row) is dict,"ledger object")
                offset+=len(line);yield row

class Ledger:
    def __init__(self,directory):
        self.directory=directory
        indices=[int(p.stem.split("_")[-1]) for p in directory.glob("attempts_*.jsonl")]
        self.path=directory/("attempts_%06d.jsonl"%(max(indices,default=-1)+1))
        self.handle=self.path.open("xb");fsync_directory(directory)
    def append(self,row):
        self.handle.write(canonical(row));self.handle.flush();os.fsync(self.handle.fileno())
    def close(self):self.handle.close()

def validate_attempt(row, call, native=None, check_header=False):
    require(set(row)==ATTEMPT_FIELDS,"attempt field allowlist")
    for key in CALL_FIELDS-{"schema_version"}:require(row[key]==call[key],"attempt/call drift: "+key)
    require(row["schema_version"]=="maideup_pairwise_primary_production_attempt_v1", "attempt schema")
    n=row["attempt_number"];require(type(n) is int and 1<=n<=3,"fourth infrastructure attempt prohibited")
    require(row["attempt_id"]==attempt_identity(call["call_id"],n,row["canary_only"]) and row["event"] in EVENTS,"attempt identity/event")
    require(type(row["canary_only"]) is bool and row["scientific_use"] is (not row["canary_only"]),"output use flags")
    require(row["gpu_model"]=="NVIDIA L40S" and row["dtype"]==model_bindings()[call["judge_id"]]["runtime_dtype"], "qualified hardware/precision")
    require(row["effective_generation_kwargs"]==p.generation_kwargs(model_bindings()[call["judge_id"]]["native_eos_token_ids"],model_bindings()[call["judge_id"]]["native_pad_token_id"]),"attempt decoding override")
    if check_header:
        require(c4.file_sha(ROOT/row["header_path"])==row["header_sha256"],"header drift")
        header=c4.read_json(ROOT/row["header_path"])
        for key in ("judge_id","model_fingerprint_sha256","runner_sha256","production_contract_sha256","gpu_uuid","slurm_job_id"):
            require(row[key]==header[key],"header/attempt drift: "+key)
        require(row["runner_sha256"]==c4.file_sha(ROOT/"scripts/run_maideup_pairwise_primary_v1_production.py") and row["production_contract_sha256"]==c4.file_sha(ROOT/CONTRACT_REL),"attempt runtime binding drift")
    if row["event"] in ("tokens_completed","completed_generation"):
        require(row["applied_seed"]==call["decoding_seed"] and row["fresh_context"] is True,"seed/context drift")
        tokens=row["generated_continuation_token_ids"]
        require(type(tokens) is list and 0<len(tokens)<=64 and all(type(t) is int and t>=0 for t in tokens),"continuation token representation")
        require(row["continuation_sha256"]==p.text_sha(p.compact_json(tokens)) and row["continuation_length"]==len(tokens),"continuation integrity")
        if native:
            require(row["input_ids_sha256"]==native["input_ids_sha256"] and row["input_token_count"]==native["input_token_count"] and row["attention_mask_sha256"]==native["attention_mask_sha256"],"wrong prompt/native input")
    if row["event"]=="completed_generation":
        parsed=p.response_record(row["raw_decoded_response"])
        require(row["raw_response_sha256"]==p.text_sha(row["raw_decoded_response"]) and row["parser_status"]==parsed["status"] and row["parsed_assignment"]==parsed["parsed_output"],"raw/parser integrity")
        require(row["runtime_status"]=="completed_generation" and row["infrastructure_error"] is None,"completed attempt status")
    if row["event"]=="infrastructure_failure":require(row["infrastructure_error"] and row["runtime_status"]=="infrastructure_failure","infrastructure status")

def ledger_state(rows, calls, native=None, check_header=False):
    attempts=defaultdict(dict);completed={}
    for row in rows:
        cid=row["call_id"];require(cid in calls,"unknown/wrong judge/pass call")
        validate_attempt(row,calls[cid],native.get(row["trial_id"]) if native else None,check_header)
        by_number=attempts[cid];n=row["attempt_number"];event=row["event"]
        require(cid not in completed,"record after terminal completed generation")
        if event=="started":
            require(n==len(by_number)+1 and (n==1 or "infrastructure_failure" in by_number[n-1]),"attempt order/retry eligibility")
            by_number[n]={}
        require(n in by_number and "started" in by_number[n] or event=="started","event without durable start")
        events=by_number[n];require(event not in events,"duplicate attempt event")
        if event=="tokens_completed":require("infrastructure_failure" not in events,"tokens after failure")
        if event=="infrastructure_failure":require("tokens_completed" not in events,"completed generation cannot retry")
        if event=="completed_generation":
            require("tokens_completed" in events and "infrastructure_failure" not in events,"completion without durable tokens")
            prior=events["tokens_completed"]
            for key in ("generated_continuation_token_ids","input_ids_sha256","applied_seed","continuation_sha256","gpu_uuid","header_sha256"):
                require(row[key]==prior[key],"finalized generation drift: "+key)
            completed[cid]=row
        events[event]=row
    return attempts,completed

def resume_plan(attempts, completed, calls):
    result=[]
    for cid in calls:
        if cid in completed:continue
        history=attempts.get(cid,{})
        if not history:result.append((cid,"generate",1));continue
        n=max(history);events=history[n]
        if "tokens_completed" in events:result.append((cid,"finalize",n))
        elif "infrastructure_failure" not in events:result.append((cid,"interrupted",n))
        elif n<3:result.append((cid,"generate",n+1))
        else:result.append((cid,"exhausted",n))
    return result

def rss_mib():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
