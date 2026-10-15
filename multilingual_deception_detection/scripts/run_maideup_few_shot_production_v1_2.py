#!/usr/bin/env python3
"""Run MAIDE-UP few-shot production with an authoritative final-write boundary."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import resource
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import run_maideup_few_shot_production_v1 as legacy
import run_maideup_few_shot_production_v1_1 as amendment_v1_1
from run_maideup_few_shot_qualification_canary_v1 import (
    append_rows,
    load_adapter,
    load_state,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/maideup_llm_judge_final_v1"
ORIGINAL_READINESS = BASE / "few_shot_production_readiness_v1"
READINESS_V1_2 = BASE / "few_shot_production_readiness_v1_2"
RUNTIME = BASE / "few_shot_runtime_bundle_v1"
SMOKE = BASE / "few_shot_production_write_path_smoke_v1_2"
DEFAULT_OUTPUT = BASE / "few_shot_production_v1_2"
SMOKE_OUTPUT = SMOKE / "runtime"
FINAL_SCHEMA = "maideup_few_shot_production_attempt_v1_1"
FUTURE_ATTEMPT = "execution_attempt_v3"
ORIGINAL_READINESS_SHA = "1be9b214e53a674ec1179daa08f00c1ba13ddf6a2535ba6bcf81465360230a31"

CALL_REQUIRED = amendment_v1_1.PRODUCTION_CALL_REQUIRED_FIELDS
FINAL_REQUIRED = frozenset({
    "schema_version", "attempt_id", "attempt_number", "slurm_job_id",
    "request_id", "condition", "judge_backend", "relationship_family",
    "relationship_prompt_family", "language", "source_generator",
    "target_generator", "target_id", "review_record_id", "true_target_class",
    "runtime_status", "parser_status", "parse_error", "raw_response",
    "raw_response_sha256", "generated_token_ids", "batch_size_configured",
    "batch_size_actual", "batch_execution_id", "request_output_alignment_verified",
    "rendered_prompt_sha256", "prompt_template_sha256", "demo_block_sha256",
    "target_text_sha256", "decoding_contract_sha256", "parser_contract_sha256",
    "model_entry_sha256", "canary_output_relative_path", "production_shard_id",
    "production_output_namespace", "batch_elapsed_seconds",
})
SUCCESS_REQUIRED = frozenset({
    "parsed_output", "serialization_form", "parsing_artifact_id",
    "generated_token_count", "input_token_count", "native_eos_token_positions",
    "terminated_by_native_eos", "reached_max_new_tokens", "output_truncated",
    "effective_eos_token_ids", "effective_pad_token_id", "batch_position",
    "partial_batch", "native_chat_metadata", "generation_kwargs",
})
ALLOWED_FIELDS = FINAL_REQUIRED | SUCCESS_REQUIRED | frozenset({"error"})
IMMUTABLE_FROM_CALL = (
    "request_id", "condition", "judge_backend", "relationship_family",
    "relationship_prompt_family", "language", "source_generator",
    "target_generator", "target_id", "review_record_id", "true_target_class",
    "rendered_prompt_sha256", "prompt_template_sha256", "demo_block_sha256",
    "target_text_sha256", "decoding_contract_sha256", "parser_contract_sha256",
    "model_entry_sha256", "canary_output_relative_path",
)


class FinalWriteError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise FinalWriteError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_shard_manifest(shard_id: str) -> dict[str, Any]:
    return amendment_v1_1.load_shard_manifest(shard_id)


def verify_frozen_inputs(shard: Mapping[str, Any]) -> None:
    legacy.verify_core(shard, final_required=False)
    require(sha256_file(ORIGINAL_READINESS / "readiness_manifest.json") == ORIGINAL_READINESS_SHA,
            "original readiness hash mismatch")


def verify_readiness_v1_2() -> None:
    manifest_path = READINESS_V1_2 / "readiness_manifest.json"
    sidecar = READINESS_V1_2 / "readiness_manifest.sha256"
    require(manifest_path.exists() and sidecar.exists(), "v1.2 readiness package is absent")
    require(sha256_file(manifest_path) == sidecar.read_text().split()[0], "v1.2 readiness sidecar mismatch")
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get("status") == "PASS", "v1.2 readiness is not PASS")
    require(manifest.get("production_submission_authorized") is False,
            "readiness artifact must not authorize production")
    require(manifest["implementation"]["production_runner_sha256"] == sha256_file(Path(__file__)),
            "v1.2 production runner differs from frozen readiness")


def normalize_call(call: Mapping[str, Any]) -> dict[str, Any]:
    normalized = amendment_v1_1.normalize_production_call(call)
    normalized.pop("condition_pair_id", None)
    return normalized


def validate_final_record(row: Mapping[str, Any], call: Mapping[str, Any], *,
                          shard_id: str | None, namespace: str) -> None:
    missing = sorted(FINAL_REQUIRED - set(row))
    extra = sorted(set(row) - ALLOWED_FIELDS)
    require(not missing, f"final attempt missing fields: {missing}")
    require(not extra, f"final attempt has uncontracted fields: {extra}")
    require("condition_pair_id" not in row, "Canary-only condition_pair_id leaked")
    require(row["schema_version"] == FINAL_SCHEMA, "final schema_version mismatch")
    require(row["production_shard_id"] == shard_id, "final shard identity mismatch")
    require(row["production_output_namespace"] == namespace, "final namespace mismatch")
    for key in IMMUTABLE_FROM_CALL:
        require(row.get(key) == call.get(key), f"final immutable metadata mismatch: {key}")
    require(isinstance(row["attempt_id"], str) and row["attempt_id"], "invalid attempt_id")
    require(isinstance(row["attempt_number"], int) and row["attempt_number"] >= 1, "invalid attempt_number")
    require(isinstance(row["slurm_job_id"], str) and row["slurm_job_id"], "invalid slurm_job_id")
    require(isinstance(row["batch_size_configured"], int) and row["batch_size_configured"] >= 1,
            "invalid configured batch size")
    require(isinstance(row["batch_size_actual"], int) and row["batch_size_actual"] >= 1,
            "invalid actual batch size")
    require(row["batch_size_configured"] == call["assigned_batch_size"], "batch assignment drift")
    require(row["runtime_status"] in {"completed_valid", "model_invalid", "infrastructure_failed"},
            "invalid runtime_status")
    if row["runtime_status"] in {"completed_valid", "model_invalid"}:
        require(not (SUCCESS_REQUIRED - set(row)), "terminal model result lacks success-path fields")
        require(isinstance(row["request_output_alignment_verified"], bool), "alignment flag is not boolean")
    if row["raw_response"] is None:
        require(row["raw_response_sha256"] is None, "null response has a hash")
    else:
        require(hashlib.sha256(row["raw_response"].encode()).hexdigest() == row["raw_response_sha256"],
                "raw response hash mismatch")


def finalize_rows(raw_rows: Sequence[Mapping[str, Any]], calls: Sequence[Mapping[str, Any]], *,
                  shard_id: str | None, namespace: str) -> list[dict[str, Any]]:
    require(len(raw_rows) == len(calls), "executor output cardinality mismatch")
    by_id = {call["request_id"]: normalize_call(call) for call in calls}
    require(len(by_id) == len(calls), "duplicate request in finalization group")
    seen: set[str] = set()
    final: list[dict[str, Any]] = []
    for raw in raw_rows:
        request_id = raw.get("request_id")
        require(request_id in by_id and request_id not in seen, "executor identity/order mismatch")
        seen.add(request_id)
        call = by_id[request_id]
        row = dict(raw)
        row.pop("condition_pair_id", None)
        for key in IMMUTABLE_FROM_CALL:
            if key in row:
                require(row[key] == call.get(key), f"executor metadata mismatch: {key}")
            else:
                row[key] = call.get(key)
        # This module is the sole owner of every final production-only field.
        row["schema_version"] = FINAL_SCHEMA
        row["production_shard_id"] = shard_id
        row["production_output_namespace"] = namespace
        validate_final_record(row, call, shard_id=shard_id, namespace=namespace)
        final.append(row)
    require(seen == set(by_id), "executor omitted a request")
    return final


def append_validate_readback(path: Path, rows: Sequence[Mapping[str, Any]],
                             calls: Sequence[Mapping[str, Any]], *, shard_id: str | None,
                             namespace: str) -> list[dict[str, Any]]:
    require(len(rows) == len(calls), "write cardinality mismatch")
    for row, call in zip(rows, calls):
        validate_final_record(row, normalize_call(call), shard_id=shard_id, namespace=namespace)
    before = path.stat().st_size if path.exists() else 0
    append_rows(path, rows)
    with path.open("rb") as stream:
        stream.seek(before)
        payload = stream.read()
    expected_bytes = b"".join(canonical(row) for row in rows)
    require(payload == expected_bytes, "serialized append differs from validated canonical bytes")
    readback = [json.loads(line) for line in payload.splitlines() if line]
    require(len(readback) == len(rows), "read-back cardinality mismatch")
    for index, (row, call) in enumerate(zip(readback, calls)):
        validate_final_record(row, normalize_call(call), shard_id=shard_id, namespace=namespace)
        require(row == rows[index], "read-back record differs from pre-write record")
    return readback


Executor = Callable[[Any, Any, Mapping[str, Any], Sequence[Mapping[str, Any]], int, str,
                     Mapping[str, tuple[str, int]], int], list[dict[str, Any]]]


def execute_finalize_persist(*, adapter: Any, torch: Any, model: Mapping[str, Any],
                             group: Sequence[Mapping[str, Any]], batch_size: int,
                             job_id: str, state: Mapping[str, tuple[str, int]], batch_index: int,
                             attempts_path: Path, shard_id: str | None, namespace: str,
                             executor: Executor = amendment_v1_1.execute_production_group) -> list[dict[str, Any]]:
    raw = executor(adapter, torch, model, group, batch_size, job_id, state, batch_index)
    final = finalize_rows(raw, group, shard_id=shard_id, namespace=namespace)
    return append_validate_readback(attempts_path, final, group, shard_id=shard_id, namespace=namespace)


def run_execution(*, calls: Sequence[Mapping[str, Any]], groups: Sequence[Sequence[Mapping[str, Any]]],
                  backend: str, model: Mapping[str, Any], fingerprint_path: Path, output_root: Path,
                  namespace: str, shard_id: str | None, expected_batches: Mapping[str, int],
                  resume_check: bool = False) -> dict[str, Any]:
    job_id = os.environ.get("SLURM_JOB_ID")
    require(job_id is not None, "SLURM allocation required")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") not in {None, "", "NoDevFiles"}, "GPU allocation required")
    legacy.validate_fingerprint(fingerprint_path, backend, job_id, model["model_fingerprint_sha256"])
    amendment_v1_1.validate_model_specials(backend, model)
    expected = {call["request_id"] for call in calls}
    require(len(expected) == len(calls), "duplicate request in execution set")
    output_root.mkdir(parents=True, exist_ok=True)
    attempts_path = output_root / "attempts.jsonl"
    lock_path = output_root / ".writer.lock"
    started = time.monotonic()
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FinalWriteError("another writer owns this namespace") from exc
        recovered = legacy.recover_final_partial_line(attempts_path, output_root / "recovered_partial_tails")
        old_rows = list(iter_jsonl(attempts_path)) if attempts_path.exists() else []
        call_by_id = {call["request_id"]: call for call in calls}
        for row in old_rows:
            require(row.get("request_id") in call_by_id, "existing attempt has unknown request")
            validate_final_record(row, normalize_call(call_by_id[row["request_id"]]),
                                  shard_id=shard_id, namespace=namespace)
        before_hash = sha256_file(attempts_path) if attempts_path.exists() else hashlib.sha256(b"").hexdigest()
        state, terminals = load_state(old_rows, expected, backend)
        pending_ids = {key for key, (action, _number) in state.items() if action == "run"}
        if resume_check:
            after_hash = sha256_file(attempts_path) if attempts_path.exists() else hashlib.sha256(b"").hexdigest()
            report = {
                "schema_version": "maideup_few_shot_production_resume_audit_v1_2",
                "status": "PASS" if not pending_ids and len(terminals) == len(calls) and before_hash == after_hash else "FAIL",
                "backend": backend, "slurm_job_id": job_id, "valid_before_resume": len(terminals),
                "skipped_valid": len(terminals), "resubmitted": 0, "pending": len(pending_ids),
                "before_sha256": before_hash, "after_sha256": after_hash,
                "model_loaded": False, "inference_run": False,
            }
            atomic_json(output_root / "resume_audit.json", report)
            return report
        adapter = torch = None
        load_seconds = 0.0
        written = 0
        if pending_ids:
            adapter, torch, load_seconds = load_adapter(backend, model)
            try:
                for batch_index, original_group in enumerate(groups):
                    group = [call for call in original_group if call["request_id"] in pending_ids]
                    if not group:
                        continue
                    batch_size = int(original_group[0]["assigned_batch_size"])
                    rows = execute_finalize_persist(
                        adapter=adapter, torch=torch, model=model, group=group, batch_size=batch_size,
                        job_id=job_id, state=state, batch_index=batch_index, attempts_path=attempts_path,
                        shard_id=shard_id, namespace=namespace,
                    )
                    written += len(rows)
            finally:
                adapter.unload()
        current_rows = list(iter_jsonl(attempts_path)) if attempts_path.exists() else []
        for row in current_rows:
            validate_final_record(row, normalize_call(call_by_id[row["request_id"]]),
                                  shard_id=shard_id, namespace=namespace)
        state, terminals = load_state(current_rows, expected, backend)
        terminal_counts = Counter(row["runtime_status"] for row in terminals.values())
        pending_after = sum(action == "run" for action, _number in state.values())
        summary = {
            "schema_version": "maideup_few_shot_production_execution_v1_2",
            "status": "COMPLETE" if pending_after == 0 and len(terminals) == len(calls) else "INCOMPLETE_RETRYABLE",
            "slurm_job_id": job_id, "shard_id": shard_id, "judge_backend": backend,
            "expected_requests": len(calls), "terminal_records": len(terminals),
            "terminal_status_counts": dict(sorted(terminal_counts.items())), "pending_requests": pending_after,
            "attempts_written_this_invocation": written, "skipped_terminal": len(calls) - len(pending_ids),
            "expected_batches": dict(sorted(expected_batches.items())), "model_load_seconds": load_seconds,
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "gpu_name": None if torch is None else torch.cuda.get_device_name(0),
            "recovered_partial_tail_bytes": recovered,
            "attempts_sha256": sha256_file(attempts_path) if attempts_path.exists() else hashlib.sha256(b"").hexdigest(),
            "final_write_preappend_validated": True, "final_write_readback_validated": True,
            "production_submission_authorized_by_package": False,
        }
        atomic_json(output_root / "executions" / job_id / "execution_summary.json", summary)
        atomic_json(output_root / "latest_summary.json", summary)
        return summary


def run_production_shard(shard_id: str, fingerprint_path: Path, output_root: Path) -> dict[str, Any]:
    shard = load_shard_manifest(shard_id)
    verify_frozen_inputs(shard)
    verify_readiness_v1_2()
    require(os.environ.get("RESOURCE_PROFILE") == shard["resource_profile"], "resource profile mismatch")
    calls = legacy.hydrate_calls(shard, legacy.load_ledger_segment(shard))
    batch_size = int(shard["recommended_batch_size"])
    groups = [calls[index:index + batch_size] for index in range(0, len(calls), batch_size)]
    models = {row["backend_id"]: row for row in json.loads((RUNTIME / "model_contract.json").read_text())["models"]}
    namespace = f"{FUTURE_ATTEMPT}/{shard['output_namespace']}"
    return run_execution(
        calls=calls, groups=groups, backend=shard["judge_backend"], model=models[shard["judge_backend"]],
        fingerprint_path=fingerprint_path, output_root=output_root / namespace, namespace=namespace,
        shard_id=shard_id, expected_batches={"production": batch_size},
    )


def load_smoke_calls(backend: str) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]], dict[str, int]]:
    panel_path = SMOKE / "production_write_path_smoke_panel.jsonl"
    preflight = json.loads((SMOKE / "smoke_preflight_manifest.json").read_text())
    require(preflight["status"] == "FROZEN_SMOKE_ONLY", "smoke panel is not frozen")
    require(preflight["production_submission_authorized"] is False, "smoke authorizes production")
    require(preflight["production_runner_sha256"] == sha256_file(Path(__file__)), "smoke runner hash mismatch")
    require(preflight["smoke_panel_sha256"] == sha256_file(panel_path), "smoke panel hash mismatch")
    rows = [row for row in iter_jsonl(panel_path) if row["judge_backend"] == backend]
    calls: list[dict[str, Any]] = []
    for row in rows:
        source_path = ROOT / row["source_manifest_path"]
        with source_path.open("rb") as source:
            source.seek(row["source_byte_offset"])
            raw = source.read(row["source_byte_length"])
        require(hashlib.sha256(raw).hexdigest() == row["source_record_sha256"], "smoke source hash mismatch")
        call = json.loads(raw)
        require(call["request_id"] == row["request_id"], "smoke request mismatch")
        call["assigned_batch_size"] = row["recommended_batch_size"]
        call["canary_output_relative_path"] = row["smoke_output_relative_path"]
        calls.append(call)
    cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for call in calls:
        cells[f"{call['condition']}/{call['relationship_prompt_family']}"].append(call)
    batches = {key: int(group[0]["assigned_batch_size"]) for key, group in cells.items()}
    require(len(cells) == 4 and all(len(group) == batches[key] for key, group in cells.items()),
            "smoke backend does not contain four full production batches")
    return calls, [cells[key] for key in sorted(cells)], batches


def run_smoke_backend(backend: str, fingerprint_path: Path, resume_check: bool) -> dict[str, Any]:
    calls, groups, batches = load_smoke_calls(backend)
    models = {row["backend_id"]: row for row in json.loads((RUNTIME / "model_contract.json").read_text())["models"]}
    expected_profile = "pangea_128G_L40S" if backend == "pangea_7b" else "standard_64G_L40S"
    require(os.environ.get("RESOURCE_PROFILE") == expected_profile, "smoke resource profile mismatch")
    return run_execution(
        calls=calls, groups=groups, backend=backend, model=models[backend], fingerprint_path=fingerprint_path,
        output_root=SMOKE_OUTPUT / backend, namespace=f"smoke/{backend}", shard_id=None,
        expected_batches=batches, resume_check=resume_check,
    )


def fixture_executor(_adapter: Any, _torch: Any, model: Mapping[str, Any],
                     group: Sequence[Mapping[str, Any]], batch_size: int, job_id: str,
                     state: Mapping[str, tuple[str, int]], batch_index: int) -> list[dict[str, Any]]:
    rows = []
    for position, call in enumerate(group):
        raw = '{"label":"HUMAN"}' if call["condition"] == "FS_BINARY" else '{"confidence":0.5,"label":"HUMAN"}'
        rows.append({
            "schema_version": "maideup_few_shot_canary_attempt_v1",
            "attempt_id": f"dry_{call['request_id']}", "attempt_number": state[call["request_id"]][1],
            "slurm_job_id": job_id, "request_id": call["request_id"], "condition": call["condition"],
            "judge_backend": call["judge_backend"], "relationship_family": call["relationship_family"],
            "relationship_prompt_family": call["relationship_prompt_family"], "language": call["language"],
            "source_generator": call.get("source_generator"), "target_generator": call.get("target_generator"),
            "target_id": call["target_id"], "review_record_id": call["review_record_id"],
            "true_target_class": call["true_target_class"], "runtime_status": "completed_valid",
            "parser_status": "valid", "parse_error": None, "parsed_output": {"label": "HUMAN"},
            "serialization_form": "bare_json", "parsing_artifact_id": f"dry_parse_{position}",
            "raw_response": raw, "raw_response_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "generated_token_ids": [1, 2], "generated_token_count": 2, "input_token_count": 16,
            "native_eos_token_positions": [1], "terminated_by_native_eos": True,
            "reached_max_new_tokens": False, "output_truncated": False,
            "effective_eos_token_ids": [2], "effective_pad_token_id": 0,
            "batch_size_configured": batch_size, "batch_size_actual": len(group), "batch_position": position,
            "partial_batch": len(group) < batch_size, "batch_execution_id": f"dry_batch_{batch_index}",
            "request_output_alignment_verified": True, "rendered_prompt_sha256": call["rendered_prompt_sha256"],
            "prompt_template_sha256": call["prompt_template_sha256"], "demo_block_sha256": call["demo_block_sha256"],
            "target_text_sha256": call["target_text_sha256"],
            "decoding_contract_sha256": call["decoding_contract_sha256"],
            "parser_contract_sha256": call["parser_contract_sha256"], "model_entry_sha256": call["model_entry_sha256"],
            "canary_output_relative_path": call["canary_output_relative_path"],
            "native_chat_metadata": {}, "generation_kwargs": {"do_sample": False}, "batch_elapsed_seconds": 0.0,
        })
    return rows


def deep_final_write_dry_run(report_path: Path) -> dict[str, Any]:
    shards = list(iter_jsonl(ORIGINAL_READINESS / "production_shard_manifest.jsonl"))
    require(len(shards) == 106, "expected 106 production shards")
    results = []
    with tempfile.TemporaryDirectory(prefix="maideup_final_write_v1_2_") as temporary:
        root = Path(temporary)
        for shard in shards:
            verify_frozen_inputs(shard)
            calls = legacy.hydrate_calls(shard, legacy.load_ledger_segment(shard))
            batch_size = int(shard["recommended_batch_size"])
            group = calls[:batch_size]
            state = {call["request_id"]: ("run", 1) for call in group}
            namespace = f"{FUTURE_ATTEMPT}/{shard['output_namespace']}"
            path = root / shard["shard_id"] / "attempts.jsonl"
            path.parent.mkdir(parents=True)
            written = execute_finalize_persist(
                adapter=None, torch=None, model={"backend_id": shard["judge_backend"]}, group=group,
                batch_size=batch_size, job_id="DEEP_DRY_RUN", state=state, batch_index=0,
                attempts_path=path, shard_id=shard["shard_id"], namespace=namespace,
                executor=fixture_executor,
            )
            expected_ids = [call["request_id"] for call in group]
            written_ids = [row["request_id"] for row in written]
            require(written_ids == expected_ids, "deep dry-run request membership/order mismatch")
            results.append({
                "shard_id": shard["shard_id"], "cell": f"{shard['judge_backend']}/{shard['condition']}/{shard['prompt_family']}",
                "batch_size": batch_size, "records_written": len(written), "schema_version": FINAL_SCHEMA,
                "preappend_validated": True, "readback_validated": True, "sha256": sha256_file(path),
            })
    report = {
        "schema_version": "maideup_few_shot_deep_final_write_dry_run_v1_2", "status": "PASS",
        "shards_expected": 106, "shards_passed": len(results), "model_loaded": False, "gpu_used": False,
        "same_finalization_function": "execute_finalize_persist", "results": results,
        "schema_mismatches": 0, "condition_pair_id_leaks": 0,
        "prohibited_canary_field_leaks": 0, "membership_errors": 0,
        "unexpected_post_delegation_mutations": 0, "exceptions": 0,
    }
    atomic_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-id")
    parser.add_argument("--smoke-backend")
    parser.add_argument("--deep-final-write-dry-run", type=Path)
    parser.add_argument("--print-shell-fields", action="store_true")
    parser.add_argument("--resume-check", action="store_true")
    parser.add_argument("--fingerprint-record", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        selected = sum(bool(value) for value in (args.shard_id, args.smoke_backend, args.deep_final_write_dry_run))
        require(selected == 1, "select exactly one shard, smoke backend, or deep dry-run")
        if args.deep_final_write_dry_run:
            report = deep_final_write_dry_run(args.deep_final_write_dry_run)
        elif args.print_shell_fields:
            require(args.shard_id is not None, "shell fields require a shard")
            shard = load_shard_manifest(args.shard_id)
            verify_frozen_inputs(shard)
            verify_readiness_v1_2()
            namespace = f"{FUTURE_ATTEMPT}/{shard['output_namespace']}"
            print("\t".join((shard["judge_backend"], shard["condition"], shard["prompt_family"],
                              shard["resource_profile"], namespace)))
            return 0
        elif args.smoke_backend:
            require(args.fingerprint_record is not None, "smoke fingerprint is required")
            report = run_smoke_backend(args.smoke_backend, args.fingerprint_record, args.resume_check)
        else:
            require(args.fingerprint_record is not None and not args.resume_check, "production fingerprint is required")
            report = run_production_shard(args.shard_id, args.fingerprint_record, args.output_root)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] in {"PASS", "COMPLETE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
