#!/usr/bin/env python3
"""Native B1 job runner; CANARY_ONLY and future-authorized production only."""
import argparse
import os
from pathlib import Path
import platform
import sys
import time

import maideup_pairwise_primary_v1_production_runtime as r
import run_maideup_pairwise_primary_v1_runtime_qualification as q5

def output_directory(backend, pass_id, mode, override=None):
    r.require(mode in ('CANARY_ONLY','PRODUCTION'),'explicit supported execution mode required')
    expected=r.ROOT/(r.CANARY_REL/backend if mode=="CANARY_ONLY" else r.PRODUCTION_REL/pass_id/backend)
    r.require(override is None or Path(override).resolve()==expected.resolve(),"output namespace override rejected")
    return expected

def base_attempt(call, number, header_path, header, directory, canary):
    row=dict(call,schema_version="maideup_pairwise_primary_production_attempt_v1")
    row.update({key:None for key in r.ATTEMPT_EXTRA})
    row.update(attempt_id=r.attempt_identity(call['call_id'],number,canary),attempt_number=number,event="started",runtime_status="started",canary_only=canary,scientific_use=not canary,output_namespace=str(directory.relative_to(r.ROOT)),header_path=str(header_path.relative_to(r.ROOT)),header_sha256=r.c4.file_sha(header_path),timestamp_utc=r.utc(),fresh_context=True,effective_generation_kwargs=r.p.generation_kwargs(r.model_bindings()[call["judge_id"]]["native_eos_token_ids"],r.model_bindings()[call["judge_id"]]["native_pad_token_id"]))
    for key in ("runner_sha256","production_contract_sha256","execution_manifest_sha256","call_manifest_sha256","decoding_contract_sha256","tokenizer_config_sha256","chat_template_sha256","dtype","gpu_model","gpu_uuid","slurm_job_id","slurm_task_id"):
        row[key]=header[key]
    return row

def finalize_tokens(packet, tokenizer):
    raw=tokenizer.decode(packet["generated_continuation_token_ids"],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    parsed=r.p.response_record(raw)
    return dict(packet,event="completed_generation",runtime_status="completed_generation",raw_decoded_response=raw,raw_response_sha256=r.p.text_sha(raw),parser_status=parsed["status"],parsed_assignment=parsed["parsed_output"],timestamp_utc=r.utc(),infrastructure_error=None)

def interrupted_record(start):
    return dict(start,event="infrastructure_failure",runtime_status="infrastructure_failure",infrastructure_error={"type":"InterruptedExecution","message":"durable start without durable generation completion; exact infrastructure retry eligible"},timestamp_utc=r.utc())

def native_input_identity(inputs):
    ids=inputs['input_ids'][0].detach().cpu().tolist()
    return (len(ids),q5.values_hash(ids),q5.tensor_hash(inputs['attention_mask']) if 'attention_mask' in inputs else None)

def resume_check(backend, pass_id, mode, override=None):
    r.verify_upstream();r.verify_contract()
    directory=output_directory(backend,pass_id,mode,override)
    calls={c["call_id"]:c for c in r.calls_for(backend,pass_id,canary=mode=="CANARY_ONLY")}
    native=r.native_reference_inputs(backend,{c["trial_id"] for c in calls.values()})
    before={p.name:r.c4.file_sha(p) for p in directory.glob("attempts_*.jsonl")}
    attempts,completed=r.ledger_state(r.ledger_rows(directory),calls,native,check_header=True)
    plan=r.resume_plan(attempts,completed,calls)
    after={p.name:r.c4.file_sha(p) for p in directory.glob("attempts_*.jsonl")}
    r.require(before==after,"resume check rewrote raw evidence")
    return {"status":"PASS","canary_only":mode=="CANARY_ONLY","scientific_use":False,"expected_calls":len(calls),"terminal_completed":len(completed),"skipped_terminal":len(completed),"pending_calls":len(plan),"generation_performed":False,"model_loaded":False,"raw_hashes_before":before,"raw_hashes_after":after}

def run(backend, pass_id, mode, override=None, resume=False):
    r.require(mode in ('CANARY_ONLY','PRODUCTION'),'explicit supported execution mode required')
    q5.allocation_guard();r.verify_upstream();contract=r.verify_contract()
    if mode=="PRODUCTION":
        import submit_maideup_pairwise_primary_v1_production_pass as submission
        submission.preflight(pass_id,require_authorization=True,active_backend=backend)
    directory=output_directory(backend,pass_id,mode,override)
    calls={c["call_id"]:c for c in r.calls_for(backend,pass_id,canary=mode=="CANARY_ONLY")}
    r.require(len(calls)==(8 if mode=="CANARY_ONLY" else 9599),"job call count")
    native=r.native_reference_inputs(backend,{c["trial_id"] for c in calls.values()})
    r.require(len(native)==len(calls),"native input evidence missing")
    with r.writer_lock(directory):
        r.require(resume or not any(directory.glob("attempts_*.jsonl")),"existing ledger requires explicit resume")
        old=list(r.ledger_rows(directory,recover=resume))
        attempts,completed=r.ledger_state(old,calls,native,check_header=True)
        for failure_path in directory.glob('job_*/failure.json'):
            failure=r.c4.read_json(failure_path)
            r.require(not failure.get('generation_returned') or failure.get('durable_tokens'), 'STOP: returned generation lacks durable tokens; automatic regeneration prohibited')
        run_index=max([int(p.name.split('_')[-1]) for p in directory.glob("job_*" ) if p.is_dir()],default=-1)+1
        job_dir=directory/("job_%06d"%run_index);job_dir.mkdir()
        fingerprint=q5.verify_fingerprint(backend,job_dir)
        r.require(fingerprint["backend_fingerprint_sha256"]==r.model_bindings()["pairwise_primary_v1::"+backend]["model_fingerprint_sha256"],"fingerprint mismatch abort")
        plan=r.resume_plan(attempts,completed,calls)
        if not plan:
            summary={"status":"ALREADY_COMPLETE","skipped_terminal":len(completed),"generated":0,"model_loaded":False,"canary_only":mode=="CANARY_ONLY","scientific_use":False}
            r.exclusive_json(job_dir/"summary.json",summary);return summary
        r.require(not any(action=="exhausted" for _,action,_ in plan),"three infrastructure attempts exhausted")
        adapter,torch,transformers=q5.load_adapter(backend,weights=True)
        model=r.model_bindings()["pairwise_primary_v1::"+backend]
        machine=q5.machine_metadata(torch,transformers,model)
        r.require(machine["gpu_model"]==contract["slurm"]["gpu_model"],"unqualified GPU class")
        header=dict(machine,schema_version="maideup_pairwise_primary_production_job_header_v1",experiment_id=r.p.EXPERIMENT_ID,production_version=r.VERSION,judge_id="pairwise_primary_v1::"+backend,pass_id=pass_id,canary_only=mode=="CANARY_ONLY",scientific_use=mode=="PRODUCTION",python_version=platform.python_version(),runner_sha256=r.c4.file_sha(Path(__file__)),production_contract_sha256=r.c4.file_sha(r.ROOT/r.CONTRACT_REL),execution_manifest_sha256=r.c4.file_sha(r.ROOT/r.c4.DATA_REL/"execution_trial_manifest_v1.jsonl"),call_manifest_sha256=r.c4.file_sha(r.ROOT/r.CALL_REL),decoding_contract_sha256=r.c4.file_sha(r.ROOT/r.c4.CONFIG_REL/"decoding_contract_v1.json"),slurm_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),start_timestamp_utc=r.utc(),fingerprint_verification_sha256=r.c4.file_sha(job_dir/"fingerprint_verification.json"))
        header_path=job_dir/"header.json";r.exclusive_json(header_path,header)
        reviews=q5.review_store();limit,basis=q5.supported_context(model)
        ledger=r.Ledger(directory);generated_count=0
        try:
            for cid,action,n in plan:
                call=calls[cid]
                if action=="finalize":
                    ledger.append(finalize_tokens(attempts[cid][n]["tokens_completed"],adapter._tokenizer));continue
                if action=="interrupted":
                    ledger.append(interrupted_record(attempts[cid][n]["started"]))
                    r.require(n<3,"three infrastructure attempts exhausted after interruption")
                    n+=1
                start=base_attempt(call,n,header_path,header,directory,mode=="CANARY_ONLY")
                ledger.append(start)
                generation_returned=False;durable_tokens=False;begin=time.monotonic()
                try:
                    execution=r.execution_for_call(call)
                    inputs,observations=q5.native_inputs(adapter,execution,reviews)
                    length,input_sha,mask_sha=native_input_identity(inputs)
                    r.require(length+64<=limit and input_sha==native[call["trial_id"]]["input_ids_sha256"] and length==native[call["trial_id"]]["input_token_count"] and mask_sha==native[call["trial_id"]]["attention_mask_sha256"],"frozen native input/context mismatch")
                    kwargs=r.p.generation_kwargs(model["native_eos_token_ids"],model["native_pad_token_id"])
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    generated,applied,draws,method=r.native_b1_generate(adapter,torch,inputs,kwargs,call)
                    generation_returned=True
                    tokens=q5.continuation_ids(generated[0].detach().cpu().tolist(),length,model["native_eos_token_ids"])
                    torch.cuda.synchronize()
                    memory={"peak_allocated_vram_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_vram_bytes":torch.cuda.max_memory_reserved(),"total_vram_bytes":machine["gpu_total_vram_bytes"],"oom":False,"cuda_errors":[]}
                    packet=dict(start,event="tokens_completed",runtime_status="generation_completed_pending_finalization",timestamp_utc=r.utc(),elapsed_seconds=time.monotonic()-begin,input_token_count=length,input_ids_sha256=input_sha,attention_mask_sha256=mask_sha,generated_continuation_token_ids=tokens,continuation_sha256=q5.values_hash(tokens),continuation_length=len(tokens),stop_reason="native_eos" if tokens[-1] in model["native_eos_token_ids"] else "max_new_tokens",cap_hit=len(tokens)==64 and tokens[-1] not in model["native_eos_token_ids"],applied_seed=applied[0],memory_timing=memory)
                    r.validate_attempt(packet,call,native[call["trial_id"]]);ledger.append(packet);durable_tokens=True
                    final=finalize_tokens(packet,adapter._tokenizer);r.validate_attempt(final,call,native[call["trial_id"]]);ledger.append(final)
                    generated_count+=1
                    if generated_count%100==0:print(backend,pass_id,"completed calls",generated_count,flush=True)
                except Exception as exc:
                    if not generation_returned:
                        ledger.append(dict(start,event="infrastructure_failure",runtime_status="infrastructure_failure",timestamp_utc=r.utc(),elapsed_seconds=time.monotonic()-begin,infrastructure_error={"type":type(exc).__name__,"message":str(exc)}))
                    # Never retry a returned generation. Durable token events finalize on resume.
                    r.exclusive_json(job_dir/"failure.json",{"status":"STOP","error_type":type(exc).__name__,"error":str(exc),"call_id":cid,"attempt_number":n,"generation_returned":generation_returned,"durable_tokens":durable_tokens,"canary_only":mode=="CANARY_ONLY","scientific_use":False})
                    raise
        finally:
            ledger.close();adapter.unload()
        rows=r.ledger_rows(directory);history,terminal=r.ledger_state(rows,calls,native,check_header=True)
        r.require(len(terminal)==len(calls),"job terminal accounting incomplete")
        summary={"status":"COMPLETE_REQUIRES_INDEPENDENT_RECONCILIATION","expected":len(calls),"terminal_completed":len(terminal),"generated_this_run":generated_count,"skipped_terminal":len(completed),"canary_only":mode=="CANARY_ONLY","scientific_use":mode=="PRODUCTION","context_limit":limit,"context_basis":basis}
        r.exclusive_json(job_dir/"summary.json",summary);print(summary);return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",required=True,choices=("CANARY_ONLY","PRODUCTION"))
    parser.add_argument("--backend",required=True,choices=r.c4.BACKENDS)
    parser.add_argument("--pass-id",choices=[x[0] for x in r.p.PASSES])
    parser.add_argument("--output-namespace")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--resume-check",action="store_true")
    args=parser.parse_args()
    r.require(args.mode=="CANARY_ONLY" or args.pass_id is not None,"production pass required")
    if args.resume_check:print(resume_check(args.backend,args.pass_id,args.mode,args.output_namespace))
    else:run(args.backend,args.pass_id,args.mode,args.output_namespace,args.resume)

if __name__=="__main__":main()
