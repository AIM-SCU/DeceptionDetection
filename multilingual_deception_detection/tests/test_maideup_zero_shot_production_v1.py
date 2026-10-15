from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_maideup_zero_shot_production_index_v1 as builder  # noqa: E402
import run_maideup_zero_shot_production_shard_v1 as runtime  # noqa: E402
from reconcile_maideup_zero_shot_production_v1 import reconciliation_arithmetic  # noqa: E402


INDEX = builder.DEFAULT_OUTPUT


def test_exact_canonical_and_per_judge_counts():
    manifest = builder.validate(INDEX)
    assert manifest["review_structure"] == {"targets":9599,"reviews":86391,"by_source_label":{"AI GENERATED":76792,"HUMAN":9599}}
    assert manifest["call_universe"]["total"] == 1_382_256
    assert manifest["call_universe"]["per_condition"] == {"ZS_BINARY":691128,"ZS_CONFIDENCE":691128}
    assert set(manifest["call_universe"]["per_backend_condition"].values()) == {86391}


def test_no_duplicate_review_or_call_id_evidence():
    rows = list(builder.jsonl(INDEX / "canonical_review_index_v1.jsonl"))
    assert len(rows) == len({row["review_record_id"] for row in rows}) == 86391
    assert builder.validate(INDEX)["call_universe"]["total"] == 1_382_256


def test_deterministic_membership_no_cross_condition_reuse():
    config = json.loads(builder.CONFIG.read_text())
    models, prompts, decoding = builder.load_context(config)
    review = next(builder.jsonl(INDEX / "canonical_review_index_v1.jsonl"))
    binary = builder.call_record(review,"gemma3_12b","ZS_BINARY",models,prompts,decoding)
    confidence = builder.call_record(review,"gemma3_12b","ZS_CONFIDENCE",models,prompts,decoding)
    assert binary["call_id"] != confidence["call_id"]
    assert builder.shard_for_call(binary["call_id"],8) == builder.shard_for_call(binary["call_id"],8)


def test_stable_shard_hashes_and_bounds():
    manifest = builder.validate(INDEX)
    assert manifest["sharding"]["total_shards"] == 128
    assert 10_500 < manifest["sharding"]["minimum_calls"] <= manifest["sharding"]["maximum_calls"] < 11_100
    record = manifest["sharding"]["shards"][0]
    assert hashlib.sha256((INDEX / record["path"]).read_bytes()).hexdigest() == record["sha256"]


def _row(call_id: str, number: int, status: str, attempt: str | None = None):
    return {"scientific_call_id":call_id,"attempt_id":attempt or f"attempt_{call_id}_{number}","attempt_number":number,"backend":"phi_4","condition":"ZS_BINARY","shard_id":0,"status":status,"raw_response":None,"raw_response_sha256":None}


def test_streaming_resume_completed_skip_and_infrastructure_retry():
    expected = {"call_a","call_b","call_c"}
    rows = iter([_row("call_a",1,"completed_valid"),_row("call_b",1,"model_invalid"),_row("call_c",1,"infrastructure_failure")])
    state = runtime.resume_state(rows,expected,"phi_4","ZS_BINARY",0)
    assert state == {"call_a":("skip",1),"call_b":("skip",1),"call_c":("run",2)}


def test_model_invalid_no_retry_and_completed_call_skip():
    assert runtime.resume_state([_row("call_a",1,"model_invalid")],{"call_a"},"phi_4","ZS_BINARY",0)["call_a"] == ("skip",1)
    assert runtime.resume_state([_row("call_a",1,"completed_valid")],{"call_a"},"phi_4","ZS_BINARY",0)["call_a"] == ("skip",1)


def test_conflicting_duplicate_fails_closed():
    with pytest.raises(runtime.ProductionRuntimeError, match="terminal"):
        runtime.resume_state([_row("call_a",1,"completed_valid"),_row("call_a",2,"completed_valid")],{"call_a"},"phi_4","ZS_BINARY",0)
    with pytest.raises(runtime.ProductionRuntimeError, match="duplicate attempt"):
        runtime.resume_state([_row("call_a",1,"infrastructure_failure","same"),_row("call_a",2,"infrastructure_failure","same")],{"call_a"},"phi_4","ZS_BINARY",0)


def _metadata():
    config = json.loads(builder.CONFIG.read_text())
    models, _, _ = builder.load_context(config)
    return config, models, {"all_assets_verified_this_job":True,"slurm_job_id":"123","backend":"phi_4","condition":"ZS_BINARY","shard_id":0,"prompt_sha256":config["frozen_inputs"]["ZS_BINARY_prompt_sha256"],"parser_contract_sha256":config["serialization_v2"]["parser_contract_sha256"],"serialization_contract_sha256":config["serialization_v2"]["serialization_contract_sha256"],"model_fingerprint_sha256":models["phi_4"]["model_fingerprint_sha256"],"single_example_inference":True,"batching":False}


@pytest.mark.parametrize(("field","value","message"),[("prompt_sha256","0"*64,"prompt hash"),("parser_contract_sha256","0"*64,"parser contract"),("model_fingerprint_sha256","0"*64,"model fingerprint")])
def test_wrong_frozen_runtime_hash_fails(field, value, message):
    config, models, metadata = _metadata()
    with pytest.raises(runtime.ProductionRuntimeError, match=message):
        runtime.validate_run_metadata({**metadata,field:value},"phi_4","ZS_BINARY",0,"123",models["phi_4"]["model_fingerprint_sha256"],config)


def test_final_reconciliation_arithmetic():
    assert reconciliation_arithmetic(1_382_256,1_382_250,4,2,0) == {"expected":1_382_256,"completed_valid":1_382_250,"model_invalid":4,"infrastructure_failed":2,"never_attempted":0,"pending":2,"accounted_for":1_382_256}
    with pytest.raises(Exception, match="does not close"):
        reconciliation_arithmetic(80,79,0,0,0)
