#!/usr/bin/env python3
"""Run or safely resume one backend of the production-like few-shot canary."""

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
from typing import Any, Iterable, Mapping, Sequence

from maideup_llm_judge_serialization_v2 import SerializationV2Error, parse_response_v2
from reconcile_maideup_zero_shot_canary_v2 import validate_runtime_template
from run_maideup_few_shot_batching_qualification_v1 import chunks, extract, prepare_batch


ROOT = Path(__file__).resolve().parents[1]
CANARY = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_qualification_canary_v1"
RUNTIME = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_runtime_bundle_v1"
QUAL = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_batching_qualification_v1"
BACKENDS = (
    "qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b",
    "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b",
)
CONDITIONS = ("FS_BINARY", "FS_CONFIDENCE")
RELATIONSHIPS = ("SEEN", "CROSS", "LOGO_NONSELF")
TERMINAL = {"completed_valid", "model_invalid"}
PARSER_SHA = "ea4f1624fce63949fad4bed0885590b7130b60ab8b1526af1baa86d89b144afc"
DECODING_SHA = "c961e97a3d77ceea325efe246091763463810b47a46a944d55fb5d2fdb18a275"
MODEL_SHA = "c83cfc3dc5f3c453a0cb809adb093c287609bacd898c952fb99f27ccc8deb794"
QUALIFIED_SHA = "a14476239ecae446b8747afc089e4693f38f0a99234f2a5dfd4d5b80af5c7af4"


class CanaryRuntimeError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise CanaryRuntimeError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def append_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("ab") as stream:
        for row in rows:
            stream.write(canonical(row))
        stream.flush()
        os.fsync(stream.fileno())


def attempt_id(request_id: str, number: int, job_id: str) -> str:
    return "canary_attempt_" + hashlib.sha256(f"{request_id}\0{number}\0{job_id}".encode()).hexdigest()


def sentinel_id(request_id: str, job_id: str) -> str:
    return "canary_sentinel_" + hashlib.sha256(f"{request_id}\0{job_id}".encode()).hexdigest()


def load_state(rows: Sequence[Mapping[str, Any]], expected: set[str], backend: str) -> tuple[dict[str, tuple[str, int]], dict[str, Mapping[str, Any]]]:
    history: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    seen_attempts: set[str] = set()
    for row in rows:
        request_id = row.get("request_id")
        require(request_id in expected, "attempt has unexpected request ID")
        require(row.get("judge_backend") == backend, "attempt backend mismatch")
        require(row.get("attempt_id") not in seen_attempts, "duplicate attempt ID")
        seen_attempts.add(row["attempt_id"])
        if row.get("raw_response") is not None:
            require(hashlib.sha256(row["raw_response"].encode()).hexdigest() == row.get("raw_response_sha256"), "raw response hash mismatch")
        history[request_id].append(row)
    state: dict[str, tuple[str, int]] = {}
    terminals: dict[str, Mapping[str, Any]] = {}
    for request_id in expected:
        attempts = history.get(request_id, [])
        require([row.get("attempt_number") for row in attempts] == list(range(1, len(attempts) + 1)), "non-contiguous attempt history")
        finished = [row for row in attempts if row.get("runtime_status") in TERMINAL]
        require(len(finished) <= 1, "duplicate terminal record")
        if finished:
            require(attempts[-1] is finished[0], "attempt after terminal record")
            state[request_id] = ("skip", len(attempts))
            terminals[request_id] = finished[0]
        else:
            require(all(row.get("runtime_status") == "infrastructure_failed" for row in attempts), "unknown runtime status")
            state[request_id] = ("run", len(attempts) + 1)
    return state, terminals


def validate_assets(args: argparse.Namespace, job_id: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    manifest = json.loads((CANARY / "canary_manifest.json").read_text())
    require(manifest.get("status") == "FROZEN_PRE_INFERENCE", "canary manifest is not frozen")
    require(manifest["canary_panel_sha256"] == sha256_file(CANARY / "canary_requests.jsonl"), "canary panel hash mismatch")
    require(sha256_file(RUNTIME / "model_contract.json") == MODEL_SHA, "model contract mismatch")
    require(sha256_file(RUNTIME / "decoding_contract.json") == DECODING_SHA, "decoding contract mismatch")
    require(sha256_file(RUNTIME / "parser_contract.json") == PARSER_SHA, "parser contract mismatch")
    require(sha256_file(QUAL / "qualified_batch_sizes.json") == QUALIFIED_SHA, "qualified batching artifact mismatch")
    fingerprint = json.loads((CANARY / "fingerprints" / f"{args.backend}_{job_id}.json").read_text())
    require(fingerprint.get("verified_this_job") is True, "same-job fingerprint verification absent")
    require(fingerprint.get("slurm_job_id") == job_id and fingerprint.get("backend_key") == args.backend, "fingerprint job/backend mismatch")
    calls = [row for row in iter_jsonl(CANARY / "canary_requests.jsonl") if row["judge_backend"] == args.backend]
    require(len(calls) == 120 and len({row["request_id"] for row in calls}) == 120, "backend call cardinality mismatch")
    qualified = json.loads((QUAL / "qualified_batch_sizes.json").read_text())
    models = {row["backend_id"]: row for row in json.loads((RUNTIME / "model_contract.json").read_text())["models"]}
    model = models[args.backend]
    require(fingerprint["backend_fingerprint_sha256"] == model["model_fingerprint_sha256"], "fingerprint/model contract mismatch")
    for call in calls:
        key = f"{args.backend}/{call['condition']}/{call['relationship_prompt_family']}"
        require(call["assigned_batch_size"] == qualified["cells"][key]["recommended_batch_size"], "wrong assigned batch size")
        require(call["decoding_contract_sha256"] == DECODING_SHA and call["parser_contract_sha256"] == PARSER_SHA, "call contract mismatch")
        require(hashlib.sha256(canonical(call["rendered_messages"])).hexdigest() == call["rendered_prompt_sha256"], "call prompt hash mismatch")
    return calls, model, qualified


def load_adapter(backend: str, model: Mapping[str, Any]) -> tuple[Any, Any, float]:
    import run_maideup_generation as generation_v1
    import run_maideup_generation_v4 as generation_v4
    import validate_generation_model_registry_v2 as registry_v2

    torch = __import__("torch")
    require(torch.cuda.is_available(), "CUDA unavailable")
    definitions = generation_v4.resolve_adapter_definitions(registry_v2.load_registry(generation_v4.REGISTRY_PATH))
    started = time.monotonic()
    adapter = generation_v4.BackendAdapterV4(
        definitions[backend], generation_v4.load_json(generation_v4.RUNTIME_CONFIG_PATH),
        generation_v1.load_json(generation_v1.DECODING_CONFIG_PATH), model["model_fingerprint_sha256"],
        native_chat_config=generation_v4.load_json(generation_v4.NATIVE_CHAT_CONFIG_PATH), fingerprints_verified=True,
    )
    adapter.load()
    return adapter, torch, time.monotonic() - started


def parse(raw: str, condition: str, request_id: str, source_attempt_id: str) -> tuple[dict[str, Any] | None, str | None, str | None, str | None]:
    parser_condition = "ZS_BINARY" if condition == "FS_BINARY" else "ZS_CONFIDENCE"
    try:
        parsed = parse_response_v2(raw, parser_condition, inference_call_id=request_id, source_attempt_id=source_attempt_id, parser_contract_sha256=PARSER_SHA)
        return parsed.canonical_parsed_object, parsed.serialization_form, parsed.parsing_artifact_id, None
    except SerializationV2Error as exc:
        return None, None, None, f"{exc.reason_category}: {exc}"


def execute_group(
    adapter: Any, torch: Any, model: Mapping[str, Any], group: Sequence[Mapping[str, Any]],
    batch_size: int, job_id: str, state: Mapping[str, tuple[str, int]], batch_index: int,
) -> list[dict[str, Any]]:
    started = time.monotonic()
    batch_id = "canary_batch_" + hashlib.sha256(f"{job_id}\0{model['backend_id']}\0{batch_index}\0{group[0]['request_id']}".encode()).hexdigest()
    try:
        inputs, widths, chat_metadata, pad = prepare_batch(adapter, group, model, torch)
        for metadata in chat_metadata:
            require(validate_runtime_template(model["backend_id"], metadata, model["chat_template_interface"]) is None, "chat template mismatch")
        eos = [int(value) for value in model["native_eos_token_ids"]]
        context_limit = min(8192, model.get("native_context_limit_tokens") or 8192)
        require(all(width + 64 <= context_limit for width in widths), "context limit failure")
        kwargs = {"do_sample": False, "max_new_tokens": 64, "eos_token_id": eos, "pad_token_id": pad}
        with torch.inference_mode():
            generated = adapter._model.generate(**inputs, **kwargs)
        continuations = extract(generated.detach().cpu().tolist(), len(inputs["input_ids"][0]), pad, eos)
        require(len(continuations) == len(group), "batch output cardinality mismatch")
        decoded = adapter._tokenizer.batch_decode(
            [item["effective_generated_token_ids"] for item in continuations],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        rows: list[dict[str, Any]] = []
        for position, (call, width, metadata, token_data, raw) in enumerate(zip(group, widths, chat_metadata, continuations, decoded)):
            number = state[call["request_id"]][1]
            identity = attempt_id(call["request_id"], number, job_id)
            eos_positions = token_data["native_eos_token_positions"]
            truncated = len(token_data["effective_generated_token_ids"]) >= 64 and not eos_positions
            parsed, form, parsing_id, parse_error = parse(str(raw), call["condition"], call["request_id"], identity)
            status = "completed_valid" if parse_error is None and not truncated else "model_invalid"
            if truncated:
                parse_error = "output_truncation: generation reached max_new_tokens without native EOS"
                parsed, form, parsing_id = None, None, None
            rows.append({
                "schema_version": "maideup_few_shot_canary_attempt_v1",
                "attempt_id": identity, "attempt_number": number, "slurm_job_id": job_id,
                "request_id": call["request_id"], "condition_pair_id": call["condition_pair_id"],
                "condition": call["condition"], "judge_backend": call["judge_backend"],
                "relationship_family": call["relationship_family"], "relationship_prompt_family": call["relationship_prompt_family"],
                "language": call["language"], "source_generator": call.get("source_generator"),
                "target_generator": call.get("target_generator"), "target_id": call["target_id"],
                "review_record_id": call["review_record_id"], "true_target_class": call["true_target_class"],
                "runtime_status": status, "parser_status": "valid" if status == "completed_valid" else "invalid",
                "parse_error": parse_error, "parsed_output": parsed, "serialization_form": form,
                "parsing_artifact_id": parsing_id, "raw_response": str(raw),
                "raw_response_sha256": hashlib.sha256(str(raw).encode()).hexdigest(),
                "generated_token_ids": token_data["effective_generated_token_ids"],
                "generated_token_count": len(token_data["effective_generated_token_ids"]),
                "input_token_count": width, "native_eos_token_positions": eos_positions,
                "terminated_by_native_eos": bool(eos_positions), "reached_max_new_tokens": truncated,
                "output_truncated": truncated, "effective_eos_token_ids": eos,
                "effective_pad_token_id": pad, "batch_size_configured": batch_size,
                "batch_size_actual": len(group), "batch_position": position,
                "partial_batch": len(group) < batch_size, "batch_execution_id": batch_id,
                "request_output_alignment_verified": True,
                "rendered_prompt_sha256": call["rendered_prompt_sha256"],
                "prompt_template_sha256": call["prompt_template_sha256"],
                "demo_block_sha256": call["demo_block_sha256"],
                "target_text_sha256": call["target_text_sha256"],
                "decoding_contract_sha256": call["decoding_contract_sha256"],
                "parser_contract_sha256": call["parser_contract_sha256"],
                "model_entry_sha256": call["model_entry_sha256"],
                "canary_output_relative_path": call["canary_output_relative_path"],
                "native_chat_metadata": metadata, "generation_kwargs": kwargs,
                "batch_elapsed_seconds": time.monotonic() - started,
            })
        return rows
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return [{
            "schema_version": "maideup_few_shot_canary_attempt_v1",
            "attempt_id": attempt_id(call["request_id"], state[call["request_id"]][1], job_id),
            "attempt_number": state[call["request_id"]][1], "slurm_job_id": job_id,
            "request_id": call["request_id"], "condition_pair_id": call["condition_pair_id"],
            "condition": call["condition"], "judge_backend": call["judge_backend"],
            "relationship_family": call["relationship_family"], "relationship_prompt_family": call["relationship_prompt_family"],
            "language": call["language"], "source_generator": call.get("source_generator"),
            "target_generator": call.get("target_generator"), "target_id": call["target_id"],
            "review_record_id": call["review_record_id"], "true_target_class": call["true_target_class"],
            "runtime_status": "infrastructure_failed", "parser_status": "not_run", "parse_error": None,
            "raw_response": None, "raw_response_sha256": None, "generated_token_ids": None,
            "batch_size_configured": batch_size, "batch_size_actual": len(group),
            "batch_execution_id": batch_id, "request_output_alignment_verified": False,
            "rendered_prompt_sha256": call["rendered_prompt_sha256"],
            "demo_block_sha256": call["demo_block_sha256"], "target_text_sha256": call["target_text_sha256"],
            "decoding_contract_sha256": call["decoding_contract_sha256"],
            "parser_contract_sha256": call["parser_contract_sha256"],
            "model_entry_sha256": call["model_entry_sha256"], "error": error,
            "batch_elapsed_seconds": time.monotonic() - started,
        } for call in group]


def execute_sentinels(
    adapter: Any, torch: Any, model: Mapping[str, Any], calls: Sequence[Mapping[str, Any]],
    terminals: Mapping[str, Mapping[str, Any]], job_id: str,
) -> list[dict[str, Any]]:
    cells: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for call in calls:
        if call["assigned_batch_size"] > 1:
            cells[(call["condition"], call["relationship_prompt_family"])].append(call)
    rows: list[dict[str, Any]] = []
    for index, (cell, options) in enumerate(sorted(cells.items())):
        call = min(options, key=lambda row: hashlib.sha256(("maideup_few_shot_canary_sentinel_v1\0" + row["request_id"]).encode()).hexdigest())
        reference = terminals[call["request_id"]]
        synthetic_state = {call["request_id"]: ("run", 1)}
        sentinel_scope = f"{job_id}:sentinel"
        generated = execute_group(adapter, torch, model, [call], 1, sentinel_scope, synthetic_state, 10000 + index)[0]
        generated["slurm_job_id"] = job_id
        generated["schema_version"] = "maideup_few_shot_canary_sentinel_v1"
        generated["sentinel_id"] = sentinel_id(call["request_id"], job_id)
        generated["qualified_production_batch_size"] = call["assigned_batch_size"]
        generated["reference_attempt_id"] = reference["attempt_id"]
        generated["token_id_equal"] = generated.get("generated_token_ids") == reference.get("generated_token_ids")
        generated["raw_output_equal"] = generated.get("raw_response") == reference.get("raw_response")
        generated["parsed_output_equal"] = generated.get("parsed_output") == reference.get("parsed_output")
        generated["sentinel_pass"] = (
            generated.get("runtime_status") == "completed_valid"
            and generated["token_id_equal"] and generated["raw_output_equal"] and generated["parsed_output_equal"]
        )
        rows.append(generated)
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    job_id = os.environ.get("SLURM_JOB_ID")
    require(job_id is not None, "SLURM allocation required")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") not in {None, "", "NoDevFiles"}, "GPU allocation required")
    require(os.environ.get("BACKEND") == args.backend, "BACKEND environment mismatch")
    calls, model, _qualified = validate_assets(args, job_id)
    backend_root = args.output_root / "runtime" / args.backend
    backend_root.mkdir(parents=True, exist_ok=True)
    attempts_path = backend_root / "attempts.jsonl"
    sentinel_path = backend_root / "sentinel_attempts.jsonl"
    lock_path = backend_root / ".writer.lock"
    expected = {call["request_id"] for call in calls}
    started = time.monotonic()
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CanaryRuntimeError("another writer owns this backend") from exc
        before_hash = sha256_file(attempts_path) if attempts_path.exists() else hashlib.sha256(b"").hexdigest()
        old_rows = list(iter_jsonl(attempts_path))
        state, terminals = load_state(old_rows, expected, args.backend)
        pending = {request_id for request_id, (action, _) in state.items() if action == "run"}
        sentinel_rows = list(iter_jsonl(sentinel_path))
        required_sentinel_count = len({(call["condition"], call["relationship_prompt_family"]) for call in calls if call["assigned_batch_size"] > 1})
        if sentinel_rows:
            require(len(sentinel_rows) == required_sentinel_count, "sentinel result cardinality mismatch")
            require(len({row["sentinel_id"] for row in sentinel_rows}) == len(sentinel_rows), "duplicate sentinel result")
        adapter = torch = None
        load_seconds = 0.0
        written = 0
        if pending or not sentinel_rows:
            adapter, torch, load_seconds = load_adapter(args.backend, model)
        if pending:
            batch_index = 0
            for condition in CONDITIONS:
                for relationship in RELATIONSHIPS:
                    group_calls = [call for call in calls if call["condition"] == condition and call["relationship_family"] == relationship and call["request_id"] in pending]
                    if not group_calls:
                        continue
                    batch_sizes = {call["assigned_batch_size"] for call in group_calls}
                    require(len(batch_sizes) == 1, "mixed configured batch sizes within relationship group")
                    batch_size = next(iter(batch_sizes))
                    for group in chunks(group_calls, batch_size):
                        produced = execute_group(adapter, torch, model, group, batch_size, job_id, state, batch_index)
                        append_rows(attempts_path, produced)
                        written += len(produced)
                        batch_index += 1
            current_rows = list(iter_jsonl(attempts_path))
            state, terminals = load_state(current_rows, expected, args.backend)
        if not sentinel_rows and all(request_id in terminals and terminals[request_id]["runtime_status"] == "completed_valid" for request_id in expected):
            sentinel_rows = execute_sentinels(adapter, torch, model, calls, terminals, job_id)
            append_rows(sentinel_path, sentinel_rows)
        if adapter is not None:
            adapter.unload()
        current_rows = list(iter_jsonl(attempts_path))
        state, terminals = load_state(current_rows, expected, args.backend)
        status_counts = Counter(row.get("runtime_status") for row in current_rows)
        terminal_counts = Counter(row.get("runtime_status") for row in terminals.values())
        pending_after = sum(action == "run" for action, _ in state.values())
        sentinel_pass = len(sentinel_rows) == required_sentinel_count and all(row.get("sentinel_pass") is True for row in sentinel_rows)
        after_hash = sha256_file(attempts_path) if attempts_path.exists() else hashlib.sha256(b"").hexdigest()
        resume_invocation = len(old_rows) > 0 and not pending
        if resume_invocation:
            require(before_hash == after_hash, "resume rewrote primary attempts")
            audit = {
                "schema_version": "maideup_few_shot_canary_backend_resume_audit_v1",
                "backend": args.backend, "slurm_job_id": job_id,
                "valid_outputs_before_resume": len(terminals), "pending_before_resume": 0,
                "skipped_valid": len(terminals), "resubmitted": written,
                "duplicate_terminal_records": 0, "output_sha256_before": before_hash,
                "output_sha256_after": after_hash,
                "status": "PASS" if len(terminals) == 120 and written == 0 and before_hash == after_hash else "FAIL",
            }
            if (backend_root / "resume_audit.json").exists():
                require(json.loads((backend_root / "resume_audit.json").read_text()) == audit, "resume audit collision differs")
            else:
                atomic_json(backend_root / "resume_audit.json", audit)
        summary = {
            "schema_version": "maideup_few_shot_canary_backend_execution_v1",
            "backend": args.backend, "slurm_job_id": job_id,
            "gpu_name": None if torch is None else torch.cuda.get_device_name(0),
            "expected_primary": 120, "terminal_primary": len(terminals),
            "terminal_status_counts": dict(sorted(terminal_counts.items())),
            "all_attempt_status_counts": dict(sorted(status_counts.items())),
            "pending_primary": pending_after, "attempts_written_this_invocation": written,
            "sentinel_expected": required_sentinel_count, "sentinel_observed": len(sentinel_rows),
            "sentinel_pass": sentinel_pass, "resume_invocation": resume_invocation,
            "model_load_seconds": load_seconds, "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "effective_eos_token_ids": [int(value) for value in model["native_eos_token_ids"]],
            "pangea_text_only_path": args.backend == "pangea_7b",
            "status": "PASS" if len(terminals) == 120 and terminal_counts == Counter({"completed_valid": 120}) and pending_after == 0 and sentinel_pass else "FAIL",
            "production_authorized": False,
        }
        executions = backend_root / "executions"
        executions.mkdir(exist_ok=True)
        index = len(list(executions.glob("execution_*.json"))) + 1
        atomic_json(executions / f"execution_{index:02d}.json", summary)
        atomic_json(backend_root / "latest_summary.json", summary)
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--output-root", type=Path, default=CANARY)
    args = parser.parse_args()
    try:
        report = run(args)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
