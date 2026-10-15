#!/usr/bin/env python3
"""Run or safely resume one qualified single-example production shard."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from build_maideup_zero_shot_production_index_v1 import (
    BACKENDS,
    CONFIG,
    DEFAULT_OUTPUT as INDEX_ROOT,
    ZERO_SHOT_CONDITIONS,
    call_record,
    jsonl,
    load_context,
    shard_for_call,
)
from maideup_llm_judge_protocol_v1 import canonical_json_bytes, render_zero_shot_messages, scientific_hash
from maideup_llm_judge_serialization_v2 import SerializationV2Error, parse_response_v2
from reconcile_maideup_zero_shot_canary_v2 import validate_runtime_template


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "reports/maideup_llm_judge_zero_shot_production_v1"
REVIEW_INDEX = INDEX_ROOT / "canonical_review_index_v1.jsonl"
BUNDLE_V1 = ROOT / "configs/judge/maideup_llm_judge_final_v1"
TERMINAL_STATUSES = {"completed_valid", "model_invalid"}


class ProductionRuntimeError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise ProductionRuntimeError(message)


def attempt_id(call_id: str, attempt_number: int, job_id: str) -> str:
    payload = {"scientific_call_id": call_id, "attempt_number": attempt_number, "slurm_job_id": job_id}
    return f"attempt_{scientific_hash('maideup_zero_shot_production_attempt_v1', payload)}"


def resume_state(rows: Iterable[Mapping[str, Any]], expected: set[str], backend: str, condition: str, shard_id: int) -> dict[str, tuple[str, int]]:
    history: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    attempt_ids: set[str] = set()
    for row in rows:
        call_id = row.get("scientific_call_id")
        require(call_id in expected, "attempt has unexpected scientific call ID")
        require(row.get("backend") == backend and row.get("condition") == condition and row.get("shard_id") == shard_id, "attempt topology mismatch")
        require(row.get("attempt_id") not in attempt_ids, "duplicate attempt ID")
        attempt_ids.add(row["attempt_id"])
        if row.get("raw_response") is not None:
            require(hashlib.sha256(row["raw_response"].encode()).hexdigest() == row.get("raw_response_sha256"), "raw response hash mismatch")
        history[call_id].append(row)
    result = {}
    for call_id in expected:
        attempts = history.get(call_id, [])
        numbers = [row.get("attempt_number") for row in attempts]
        require(numbers == list(range(1, len(numbers) + 1)), "non-contiguous attempt sequence")
        terminals = [row for row in attempts if row.get("status") in TERMINAL_STATUSES]
        require(len(terminals) <= 1, "conflicting duplicate terminal attempts")
        if terminals:
            require(attempts[-1] is terminals[0], "attempt exists after terminal result")
            result[call_id] = ("skip", len(attempts))
        else:
            require(all(row.get("status") == "infrastructure_failure" for row in attempts), "unknown attempt status")
            result[call_id] = ("run", len(attempts) + 1)
    return result


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical_json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _tokens(value: Any) -> list[int]:
    value = value.detach().cpu().tolist() if hasattr(value, "detach") else value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(item) for item in value]


def append_attempt(stream: Any, row: Mapping[str, Any], durable: bool) -> None:
    stream.write(canonical_json_bytes(row))
    stream.flush()
    if durable:
        os.fsync(stream.fileno())


def validate_run_metadata(
    metadata: Mapping[str, Any], backend: str, condition: str, shard_id: int,
    job_id: str, model_hash: str, config: Mapping[str, Any],
) -> None:
    require(metadata.get("all_assets_verified_this_job") is True, "same-job verification missing")
    require(metadata.get("slurm_job_id") == job_id, "same-job verification mismatch")
    require(metadata.get("backend") == backend and metadata.get("condition") == condition and metadata.get("shard_id") == shard_id, "run metadata topology mismatch")
    require(metadata.get("prompt_sha256") == config["frozen_inputs"][f"{condition}_prompt_sha256"], "prompt hash mismatch")
    require(metadata.get("parser_contract_sha256") == config["serialization_v2"]["parser_contract_sha256"], "parser contract mismatch")
    require(metadata.get("serialization_contract_sha256") == config["serialization_v2"]["serialization_contract_sha256"], "serialization contract mismatch")
    require(metadata.get("model_fingerprint_sha256") == model_hash, "model fingerprint mismatch")
    require(metadata.get("single_example_inference") is True and metadata.get("batching") is False, "unqualified batching/runtime path")


def expected_calls(backend: str, condition: str, shard_id: int) -> tuple[dict[str, dict], dict[str, Any], dict[str, Any], str]:
    config = json.loads(CONFIG.read_text())
    models, prompts, decoding_hash = load_context(config)
    calls = {}
    for review in jsonl(REVIEW_INDEX):
        call = call_record(review, backend, condition, models, prompts, decoding_hash)
        if shard_for_call(call["call_id"], 8) == shard_id:
            calls[call["call_id"]] = {"review": review, "call": call}
    shard = json.loads((INDEX_ROOT / "shards" / condition / backend / f"shard_{shard_id:02d}.json").read_text())
    require(len(calls) == shard["expected_call_count"], "derived shard call count mismatch")
    digest = hashlib.sha256()
    for value in calls.values():
        digest.update(f"{value['call']['call_id']}\n".encode())
    require(digest.hexdigest() == shard["ordered_call_ids_sha256"], "derived shard ordering/hash mismatch")
    return calls, models, prompts, decoding_hash


def run(args: argparse.Namespace) -> dict[str, Any]:
    job_id = os.environ.get("SLURM_JOB_ID")
    require(job_id is not None and os.environ.get("CUDA_VISIBLE_DEVICES") not in {None, "", "NoDevFiles"}, "production inference requires a GPU SLURM allocation")
    require(os.environ.get("BACKEND") == args.backend and os.environ.get("CONDITION") == args.condition, "environment topology mismatch")
    shard_root = args.output_root / args.condition / args.backend / f"shard_{args.shard_id:02d}"
    execution_root = shard_root / "executions" / job_id
    metadata = json.loads((execution_root / "run_metadata.json").read_text())
    calls, models, prompts, _ = expected_calls(args.backend, args.condition, args.shard_id)
    config = json.loads(CONFIG.read_text())
    validate_run_metadata(metadata, args.backend, args.condition, args.shard_id, job_id, models[args.backend]["model_fingerprint_sha256"], config)
    attempts_path = shard_root / "attempts.jsonl"
    lock_path = shard_root / ".writer.lock"
    started = time.monotonic()
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ProductionRuntimeError("another writer owns this shard") from exc
        old_rows = list(jsonl(attempts_path)) if attempts_path.exists() else []
        state = resume_state(old_rows, set(calls), args.backend, args.condition, args.shard_id)
        pending = {call_id for call_id, (action, _) in state.items() if action == "run"}
        adapter: Any = None
        torch: Any = None
        load_error: str | None = None
        if pending:
            try:
                import run_maideup_generation as generation_v1
                import run_maideup_generation_v4 as generation_v4
                import validate_generation_model_registry_v2 as registry_v2

                torch = __import__("torch")
                require(torch.cuda.is_available(), "CUDA unavailable")
                definitions = generation_v4.resolve_adapter_definitions(registry_v2.load_registry(generation_v4.REGISTRY_PATH))
                model = models[args.backend]
                adapter = generation_v4.BackendAdapterV4(
                    definitions[args.backend], generation_v4.load_json(generation_v4.RUNTIME_CONFIG_PATH),
                    generation_v1.load_json(generation_v1.DECODING_CONFIG_PATH), model["model_fingerprint_sha256"],
                    native_chat_config=generation_v4.load_json(generation_v4.NATIVE_CHAT_CONFIG_PATH), fingerprints_verified=True,
                )
                adapter.load()
            except Exception as exc:
                load_error = f"{type(exc).__name__}: {exc}"
        source_path = ROOT / json.loads(CONFIG.read_text())["frozen_inputs"]["review_source"]["path"]
        pending_by_review = {value["review"]["review_record_id"]: call_id for call_id, value in calls.items() if call_id in pending}
        written = 0
        with attempts_path.open("ab") as stream:
            for source in jsonl(source_path):
                call_id = pending_by_review.get(source["record_id"])
                if call_id is None:
                    continue
                expected = calls[call_id]
                review = expected["review"]
                require(hashlib.sha256(source["rendered_review_text"].encode()).hexdigest() == review["review_text_sha256"], "review text hash mismatch")
                number = state[call_id][1]
                new_attempt_id = attempt_id(call_id, number, job_id)
                base = {"schema_version":"maideup_zero_shot_production_attempt_v1","scientific_call_id":call_id,"attempt_id":new_attempt_id,"attempt_number":number,"slurm_job_id":job_id,"backend":args.backend,"condition":args.condition,"shard_id":args.shard_id,"prompt_sha256":metadata["prompt_sha256"],"serialization_contract_sha256":metadata["serialization_contract_sha256"],"parser_contract_sha256":metadata["parser_contract_sha256"],"model_fingerprint_sha256":metadata["model_fingerprint_sha256"]}
                call_started = time.monotonic()
                if load_error is not None:
                    row = {**base,"status":"infrastructure_failure","raw_response":None,"raw_response_sha256":None,"error":load_error}
                else:
                    try:
                        messages = render_zero_shot_messages(ROOT / prompts[args.condition]["path"], source["rendered_review_text"], prompts[args.condition]["raw_sha256"])
                        inputs = adapter.prepare_text_only_inputs(messages)
                        problem = validate_runtime_template(args.backend, adapter.last_native_chat_metadata, models[args.backend]["chat_template_interface"])
                        require(problem is None, str(problem))
                        input_ids = _tokens(inputs["input_ids"])
                        require(len(input_ids) + 64 <= min(8192, models[args.backend].get("native_context_limit_tokens") or 8192), "context_limit_failure")
                        eos_ids = [int(value) for value in models[args.backend]["native_eos_token_ids"]]
                        pad_id = models[args.backend].get("native_pad_token_id")
                        kwargs: dict[str, Any] = {"do_sample":False,"max_new_tokens":64,"eos_token_id":eos_ids}
                        if pad_id is not None:
                            kwargs["pad_token_id"] = int(pad_id)
                        with torch.inference_mode():
                            generated = adapter._model.generate(**inputs, **kwargs)
                        effective = _tokens(generated)[len(input_ids):]
                        if pad_id is not None:
                            while effective and effective[-1] == int(pad_id):
                                effective.pop()
                        eos_positions = [index for index, token in enumerate(effective) if token in set(eos_ids)]
                        raw = adapter._tokenizer.decode(effective, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        raw_hash = hashlib.sha256(raw.encode()).hexdigest()
                        truncated = len(effective) == 64 and not eos_positions
                        common = {**base,"raw_response":raw,"raw_response_sha256":raw_hash,"generated_token_ids":effective,"input_token_count":len(input_ids),"generated_token_count":len(effective),"native_eos_token_positions":eos_positions,"output_truncated":truncated,"native_chat_metadata":dict(adapter.last_native_chat_metadata),"effective_generation_kwargs":kwargs}
                        if truncated:
                            row = {**common,"status":"model_invalid","parsed_response":None,"serialization_form":None,"parsing_artifact_id":None,"invalid_reason_category":"output_truncation","invalid_reason":"generation reached max_new_tokens without native EOS"}
                        else:
                            try:
                                parsed = parse_response_v2(raw,args.condition,inference_call_id=call_id,source_attempt_id=new_attempt_id,serialization_contract_sha256=metadata["serialization_contract_sha256"],parser_contract_sha256=metadata["parser_contract_sha256"])
                                row = {**common,"status":"completed_valid","parsed_response":parsed.canonical_parsed_object,"serialization_form":parsed.serialization_form,"parsing_artifact_id":parsed.parsing_artifact_id,"selected_json_text_sha256":parsed.selected_json_text_sha256}
                            except SerializationV2Error as exc:
                                row = {**common,"status":"model_invalid","parsed_response":None,"serialization_form":None,"parsing_artifact_id":None,"invalid_reason_category":exc.reason_category,"invalid_reason":str(exc)}
                    except Exception as exc:
                        row = {**base,"status":"infrastructure_failure","raw_response":None,"raw_response_sha256":None,"error":f"{type(exc).__name__}: {exc}"}
                row["elapsed_seconds"] = time.monotonic() - call_started
                written += 1
                append_attempt(stream, row, written % 25 == 0)
                if written % 25 == 0:
                    atomic_json(shard_root / "progress.json", {"job_id":job_id,"attempt_rows_before":len(old_rows),"attempt_rows_written":written,"last_scientific_call_id":call_id})
            stream.flush()
            os.fsync(stream.fileno())
        if adapter is not None:
            adapter.unload()
        all_rows = list(jsonl(attempts_path))
        final_state = resume_state(all_rows, set(calls), args.backend, args.condition, args.shard_id)
        status_counts = Counter(row["status"] for row in all_rows)
        terminal_count = sum(action == "skip" for action, _ in final_state.values())
        pending_count = len(calls) - terminal_count
        summary = {"schema_version":"maideup_zero_shot_production_shard_summary_v1","backend":args.backend,"condition":args.condition,"shard_id":args.shard_id,"expected":len(calls),"terminal":terminal_count,"pending":pending_count,"attempt_rows":len(all_rows),"status_counts":dict(sorted(status_counts.items())),"performance_metrics_computed":False,"status":"COMPLETE" if pending_count==0 else "INCOMPLETE"}
        atomic_json(shard_root / "progress.json", summary)
        atomic_json(shard_root / "shard_summary.json", summary)
        atomic_json(execution_root / "termination.json", {**summary,"elapsed_seconds":time.monotonic()-started,"attempt_rows_written_this_job":written,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"unmanaged_child_or_background_processes":False})
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--condition", choices=ZERO_SHOT_CONDITIONS, required=True)
    parser.add_argument("--shard-id", type=int, choices=range(8), required=True)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    try:
        report = run(args)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
