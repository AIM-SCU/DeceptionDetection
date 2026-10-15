"""Synthetic ledger fixtures using execution-safe identities only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import maideup_pairwise_primary_v1_production_runtime as r
import build_maideup_pairwise_primary_v1_production_calls as builder
import run_maideup_pairwise_primary_v1_production as runner

MODELS=r.model_bindings()
TRIAL=next(r.c4.jsonl(r.ROOT/r.c4.DATA_REL/'execution_trial_manifest_v1.jsonl'))
CALL=next(builder.expand([TRIAL],MODELS))

def start(number=1,canary=True):
    call=dict(CALL);row=dict(call,schema_version='maideup_pairwise_primary_production_attempt_v1')
    row.update({key:None for key in r.ATTEMPT_EXTRA})
    row.update(attempt_id=r.attempt_identity(call['call_id'],number,canary),attempt_number=number,event='started',runtime_status='started',canary_only=canary,scientific_use=not canary,output_namespace='synthetic',gpu_model='NVIDIA L40S',dtype=MODELS[call['judge_id']]['runtime_dtype'],effective_generation_kwargs=r.p.generation_kwargs(MODELS[call['judge_id']]['native_eos_token_ids'],MODELS[call['judge_id']]['native_pad_token_id']),timestamp_utc='2000-01-01T00:00:00+00:00')
    return row

def tokens(number=1,canary=True):
    ids=[10,248046]
    return dict(start(number,canary),event='tokens_completed',runtime_status='generation_completed_pending_finalization',applied_seed=CALL['decoding_seed'],fresh_context=True,generated_continuation_token_ids=ids,continuation_sha256=r.p.text_sha(r.p.compact_json(ids)),continuation_length=len(ids),input_token_count=100,input_ids_sha256='1'*64,attention_mask_sha256='2'*64)

class Tokenizer:
    def __init__(self,raw):self.raw=raw
    def decode(self,*args,**kwargs):return self.raw

def final(number=1,valid=True,canary=True):
    raw='{"review_A":"HUMAN","review_B":"AI GENERATED"}' if valid else 'malformed response retained'
    return runner.finalize_tokens(tokens(number,canary),Tokenizer(raw))

def failure(number=1,canary=True):return runner.interrupted_record(start(number,canary))

def state(rows):return r.ledger_state(rows,{CALL['call_id']:CALL})
