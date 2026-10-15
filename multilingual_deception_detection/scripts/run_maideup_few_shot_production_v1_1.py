#!/usr/bin/env python3
"""Run, deeply validate, or smoke-qualify the amended few-shot production path."""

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

import run_maideup_few_shot_production_v1 as legacy
from run_maideup_few_shot_qualification_canary_v1 import (
    append_rows,
    execute_group as qualified_execute_group,
    load_adapter,
    load_state,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/maideup_llm_judge_final_v1"
ORIGINAL_READINESS = BASE / "few_shot_production_readiness_v1"
AMENDMENT = BASE / "few_shot_production_readiness_v1_1"
RUNTIME = BASE / "few_shot_runtime_bundle_v1"
SMOKE = BASE / "few_shot_production_runner_smoke_v1"
DEFAULT_OUTPUT = BASE / "few_shot_production_v1_1"
SMOKE_OUTPUT = SMOKE / "runtime"
MODEL_SHA = "c83cfc3dc5f3c453a0cb809adb093c287609bacd898c952fb99f27ccc8deb794"
DECODING_SHA = "c961e97a3d77ceea325efe246091763463810b47a46a944d55fb5d2fdb18a275"
PARSER_SHA = "ea4f1624fce63949fad4bed0885590b7130b60ab8b1526af1baa86d89b144afc"
ORIGINAL_READINESS_SHA = "1be9b214e53a674ec1179daa08f00c1ba13ddf6a2535ba6bcf81465360230a31"
SOURCE_NAMES = legacy.SOURCE_NAMES

PRODUCTION_CALL_REQUIRED_FIELDS = frozenset({
    "request_id", "condition", "judge_backend", "relationship_family",
    "relationship_prompt_family", "language", "target_id", "review_record_id",
    "true_target_class", "rendered_messages", "rendered_prompt_sha256",
    "prompt_template_sha256", "demo_block_sha256", "target_text_sha256",
    "decoding_contract_sha256", "parser_contract_sha256", "model_entry_sha256",
    "assigned_batch_size", "canary_output_relative_path",
})
PRODUCTION_CALL_OPTIONAL_FIELDS = frozenset({
    "condition_pair_id", "source_generator", "target_generator",
})
ATTEMPT_REQUIRED_FIELDS = frozenset({
    "schema_version", "attempt_id", "attempt_number", "slurm_job_id",
    "request_id", "condition", "judge_backend", "relationship_family",
    "relationship_prompt_family", "language", "target_id", "review_record_id",
    "true_target_class", "runtime_status", "parser_status", "raw_response",
    "rendered_prompt_sha256", "demo_block_sha256", "target_text_sha256",
    "decoding_contract_sha256", "parser_contract_sha256", "model_entry_sha256",
    "batch_size_configured", "batch_size_actual", "batch_execution_id",
    "request_output_alignment_verified",
})


class ProductionRuntimeAmendmentError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise ProductionRuntimeAmendmentError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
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
    matches = [row for row in iter_jsonl(ORIGINAL_READINESS / "production_shard_manifest.jsonl") if row["shard_id"] == shard_id]
    require(len(matches) == 1, f"unknown or duplicate shard ID: {shard_id}")
    return matches[0]


def verify_original_readiness(shard: Mapping[str, Any]) -> None:
    legacy.verify_core(shard, final_required=False)
    require(sha256_file(ORIGINAL_READINESS / "readiness_manifest.json") == ORIGINAL_READINESS_SHA, "original readiness hash mismatch")


def verify_amendment_for_production() -> None:
    path = AMENDMENT / "amendment_manifest.json"
    sidecar = AMENDMENT / "amendment_manifest.sha256"
    require(path.exists() and sidecar.exists(), "final readiness amendment is absent")
    expected = sidecar.read_text().split()[0]
    require(sha256_file(path) == expected, "readiness amendment sidecar mismatch")
    manifest = json.loads(path.read_text())
    require(manifest["status"] == "PASS", "readiness amendment is not PASS")
    require(manifest["production_resubmission_authorized"] is False, "unexpected embedded production authorization")
    require(manifest["parents"]["original_readiness_v1"] == ORIGINAL_READINESS_SHA, "original readiness parent mismatch")
    require(manifest["implementation"]["production_runner_sha256"] == sha256_file(Path(__file__)), "amended runner hash mismatch")


def normalize_production_call(call: Mapping[str, Any]) -> dict[str, Any]:
    missing = sorted(PRODUCTION_CALL_REQUIRED_FIELDS - set(call))
    require(not missing, f"production call missing required fields: {missing}")
    require(call["decoding_contract_sha256"] == DECODING_SHA, "request decoding contract mismatch")
    require(call["parser_contract_sha256"] == PARSER_SHA, "request parser contract mismatch")
    normalized = dict(call)
    # Canary condition-pair IDs are audit-only.  The frozen production request
    # schema has no pairing field, so None is supplied only to the qualified
    # Canary executor compatibility boundary and removed from its output.
    normalized.setdefault("condition_pair_id", None)
    return normalized


def attempt_schema_skeleton(call: Mapping[str, Any], batch_size: int, namespace: str) -> dict[str, Any]:
    normalized = normalize_production_call(call)
    skeleton = {
        "schema_version": "maideup_few_shot_production_attempt_v1_1",
        "attempt_id": "STATIC_NOT_EXECUTED", "attempt_number": 1,
        "slurm_job_id": "STATIC_NOT_EXECUTED", "request_id": normalized["request_id"],
        "condition": normalized["condition"], "judge_backend": normalized["judge_backend"],
        "relationship_family": normalized["relationship_family"],
        "relationship_prompt_family": normalized["relationship_prompt_family"],
        "language": normalized["language"], "source_generator": normalized.get("source_generator"),
        "target_generator": normalized.get("target_generator"), "target_id": normalized["target_id"],
        "review_record_id": normalized["review_record_id"], "true_target_class": normalized["true_target_class"],
        "runtime_status": "STATIC_NOT_EXECUTED", "parser_status": "not_run", "raw_response": None,
        "rendered_prompt_sha256": normalized["rendered_prompt_sha256"],
        "demo_block_sha256": normalized["demo_block_sha256"], "target_text_sha256": normalized["target_text_sha256"],
        "decoding_contract_sha256": normalized["decoding_contract_sha256"],
        "parser_contract_sha256": normalized["parser_contract_sha256"],
        "model_entry_sha256": normalized["model_entry_sha256"],
        "batch_size_configured": batch_size, "batch_size_actual": None,
        "batch_execution_id": "STATIC_NOT_EXECUTED", "request_output_alignment_verified": False,
        "production_output_namespace": namespace,
    }
    require(not (ATTEMPT_REQUIRED_FIELDS - set(skeleton)), "attempt skeleton schema is incomplete")
    require("condition_pair_id" not in skeleton, "Canary-only condition pair leaked into production schema")
    return skeleton


def execute_production_group(
    adapter: Any, torch: Any, model: Mapping[str, Any], group: Sequence[Mapping[str, Any]],
    batch_size: int, job_id: str, state: Mapping[str, tuple[str, int]], batch_index: int,
) -> list[dict[str, Any]]:
    normalized = [normalize_production_call(call) for call in group]
    rows = qualified_execute_group(adapter, torch, model, normalized, batch_size, job_id, state, batch_index)
    require(len(rows) == len(group), "qualified executor output cardinality mismatch")
    for row in rows:
        row.pop("condition_pair_id", None)
        row["schema_version"] = "maideup_few_shot_production_attempt_v1_1"
        missing = sorted(ATTEMPT_REQUIRED_FIELDS - set(row))
        require(not missing, f"production attempt missing required fields: {missing}")
    return rows


def deep_dry_run_shard(shard_id: str) -> dict[str, Any]:
    shard = load_shard_manifest(shard_id)
    verify_original_readiness(shard)
    ledger_rows = legacy.load_ledger_segment(shard)
    calls = legacy.hydrate_calls(shard, ledger_rows)
    expected_cell = f"{shard['judge_backend']}/{shard['condition']}/{shard['prompt_family']}"
    namespace = f"execution_attempt_v2/{shard['output_namespace']}"
    request_ids: set[str] = set()
    languages: Counter[str] = Counter()
    for call in calls:
        normalized = normalize_production_call(call)
        require(f"{normalized['judge_backend']}/{normalized['condition']}/{normalized['relationship_prompt_family']}" == expected_cell, "mixed batching cell")
        require(normalized["assigned_batch_size"] == shard["recommended_batch_size"], "wrong batch assignment")
        skeleton = attempt_schema_skeleton(normalized, shard["recommended_batch_size"], namespace)
        require(skeleton["request_id"] == normalized["request_id"], "resume/terminal key mismatch")
        require(normalized["request_id"] not in request_ids, "duplicate request ID")
        request_ids.add(normalized["request_id"])
        languages[normalized["language"]] += 1
    shard_root = DEFAULT_OUTPUT / namespace
    require(shard_root / "attempts.jsonl" != shard_root / ".writer.lock", "writer path collision")
    return {
        "schema_version": "maideup_few_shot_production_deep_dry_run_v1_1",
        "status": "PASS", "shard_id": shard_id, "request_count": len(calls),
        "normalized_requests": len(calls), "attempt_skeletons": len(calls),
        "condition_pair_id_source_status": "ABSENT_AS_EXPECTED_CANARY_ONLY",
        "condition_pair_id_compatibility_value": None,
        "required_missing_fields": 0, "batch_size": shard["recommended_batch_size"],
        "cell_key": expected_cell, "output_namespace": namespace,
        "attempt_path": str(shard_root / "attempts.jsonl"), "lock_path": str(shard_root / ".writer.lock"),
        "resume_key": "request_id", "terminal_record_key": "request_id",
        "languages": dict(sorted(languages.items())), "model_loaded": False, "gpu_used": False,
    }


def validate_model_specials(backend: str, model: Mapping[str, Any]) -> None:
    if backend == "phi_4":
        require([int(value) for value in model["native_eos_token_ids"]] == [100257, 100265], "Phi EOS mismatch")
    if backend == "pangea_7b":
        require(model.get("text_only") is True and model["handler"] == "processor_text_only", "Pangea text-only mismatch")


def run_production_shard(shard_id: str, fingerprint_path: Path, output_root: Path) -> dict[str, Any]:
    shard = load_shard_manifest(shard_id)
    verify_original_readiness(shard)
    verify_amendment_for_production()
    # Delegate shard iteration, batching, append durability, and resume behavior
    # unchanged to the frozen v1 runner.  Only the executor compatibility
    # boundary is replaced, and a new attempt root isolates failed-v1 locks.
    original_executor = legacy.execute_group
    legacy.execute_group = execute_production_group
    try:
        return legacy.run_shard(shard_id, fingerprint_path, output_root / "execution_attempt_v2")
    finally:
        legacy.execute_group = original_executor


def load_smoke_calls(backend: str) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]], dict[str, int]]:
    panel_path = SMOKE / "production_runner_smoke_panel.jsonl"
    preflight = json.loads((SMOKE / "smoke_preflight_manifest.json").read_text())
    require(preflight["status"] == "FROZEN_SMOKE_ONLY", "smoke panel is not frozen")
    require(preflight["production_resubmission_authorized"] is False, "smoke package unexpectedly authorizes production")
    require(preflight["production_runner_sha256"] == sha256_file(Path(__file__)), "smoke runner hash mismatch")
    require(preflight["smoke_panel_sha256"] == sha256_file(panel_path), "smoke panel hash mismatch")
    rows = [row for row in iter_jsonl(panel_path) if row["judge_backend"] == backend]
    require(rows, f"backend absent from smoke panel: {backend}")
    calls: list[dict[str, Any]] = []
    for row in rows:
        source_path = ROOT / row["source_manifest_path"]
        with source_path.open("rb") as source:
            source.seek(row["source_byte_offset"])
            raw = source.read(row["source_byte_length"])
        require(hashlib.sha256(raw).hexdigest() == row["source_record_sha256"], "smoke source record hash mismatch")
        call = json.loads(raw)
        require(call["request_id"] == row["request_id"], "smoke request identity mismatch")
        call["assigned_batch_size"] = row["recommended_batch_size"]
        call["canary_output_relative_path"] = row["smoke_output_relative_path"]
        calls.append(call)
    cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for call in calls:
        cells[f"{call['condition']}/{call['relationship_prompt_family']}"].append(call)
    batches = {key: int(group[0]["assigned_batch_size"]) for key, group in cells.items()}
    require(all(len(group) == batches[key] for key, group in cells.items()), "smoke cell is not exactly one full production batch")
    ordered_groups = [cells[key] for key in sorted(cells)]
    require(len(ordered_groups) == 4, "smoke backend must cover four cells")
    return calls, ordered_groups, batches


def run_groups(
    *, calls: list[dict[str, Any]], groups: list[list[dict[str, Any]]], backend: str,
    model: Mapping[str, Any], fingerprint_path: Path, output_root: Path, namespace: str,
    mode: str, shard_id: str | None, expected_batches: Mapping[str, int], resume_check: bool = False,
) -> dict[str, Any]:
    job_id = os.environ.get("SLURM_JOB_ID")
    require(job_id is not None, "SLURM allocation required")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") not in {None, "", "NoDevFiles"}, "GPU allocation required")
    legacy.validate_fingerprint(fingerprint_path, backend, job_id, model["model_fingerprint_sha256"])
    validate_model_specials(backend, model)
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
            raise ProductionRuntimeAmendmentError("another writer owns this execution namespace") from exc
        recovered = legacy.recover_final_partial_line(attempts_path, output_root / "recovered_partial_tails")
        before_hash = sha256_file(attempts_path) if attempts_path.exists() else hashlib.sha256(b"").hexdigest()
        old_rows = list(iter_jsonl(attempts_path)) if attempts_path.exists() else []
        state, terminals = load_state(old_rows, expected, backend)
        pending_ids = {key for key, (action, _number) in state.items() if action == "run"}
        if resume_check:
            after_hash = sha256_file(attempts_path) if attempts_path.exists() else hashlib.sha256(b"").hexdigest()
            report = {
                "schema_version": "maideup_few_shot_production_smoke_resume_audit_v1_1",
                "status": "PASS" if not pending_ids and len(terminals) == len(calls) and before_hash == after_hash else "FAIL",
                "backend": backend, "slurm_job_id": job_id, "valid_before_resume": len(terminals),
                "skipped_valid": len(terminals), "resubmitted": 0, "duplicates": len(old_rows) - len({row["request_id"] for row in old_rows}),
                "pending": len(pending_ids), "before_sha256": before_hash, "after_sha256": after_hash,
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
                batch_index = 0
                for group in groups:
                    pending_group = [call for call in group if call["request_id"] in pending_ids]
                    if not pending_group:
                        continue
                    batch_size = int(group[0]["assigned_batch_size"])
                    require(len(pending_group) == batch_size, "resume would create a partial qualified smoke batch")
                    rows = execute_production_group(adapter, torch, model, pending_group, batch_size, job_id, state, batch_index)
                    for row in rows:
                        row["production_shard_id"] = shard_id
                        row["production_output_namespace"] = namespace
                        row["execution_mode"] = mode
                    append_rows(attempts_path, rows)
                    written += len(rows)
                    batch_index += 1
            finally:
                adapter.unload()
        current_rows = list(iter_jsonl(attempts_path)) if attempts_path.exists() else []
        state, terminals = load_state(current_rows, expected, backend)
        terminal_counts = Counter(row["runtime_status"] for row in terminals.values())
        all_counts = Counter(row["runtime_status"] for row in current_rows)
        pending_after = sum(action == "run" for action, _number in state.values())
        summary = {
            "schema_version": "maideup_few_shot_production_execution_v1_1",
            "status": "COMPLETE" if pending_after == 0 and len(terminals) == len(calls) else "INCOMPLETE_RETRYABLE",
            "execution_mode": mode, "slurm_job_id": job_id, "shard_id": shard_id,
            "judge_backend": backend, "expected_requests": len(calls), "terminal_records": len(terminals),
            "terminal_status_counts": dict(sorted(terminal_counts.items())),
            "all_attempt_status_counts": dict(sorted(all_counts.items())),
            "pending_requests": pending_after, "attempts_written_this_invocation": written,
            "skipped_terminal": len(calls) - len(pending_ids), "expected_batches": dict(sorted(expected_batches.items())),
            "model_load_seconds": load_seconds, "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "gpu_name": None if torch is None else torch.cuda.get_device_name(0),
            "recovered_partial_tail_bytes": recovered,
            "attempts_sha256": sha256_file(attempts_path) if attempts_path.exists() else hashlib.sha256(b"").hexdigest(),
            "condition_pair_id_policy": "CANARY_ONLY_OPTIONAL_INTERNAL_NONE_NOT_EMITTED",
            "production_resubmission_authorized_by_package": False,
        }
        atomic_json(output_root / "executions" / job_id / "execution_summary.json", summary)
        atomic_json(output_root / "latest_summary.json", summary)
        return summary


def run_smoke_backend(backend: str, fingerprint_path: Path, resume_check: bool) -> dict[str, Any]:
    calls, groups, batches = load_smoke_calls(backend)
    models = {row["backend_id"]: row for row in json.loads((RUNTIME / "model_contract.json").read_text())["models"]}
    model = models[backend]
    expected_profile = "pangea_128G_L40S" if backend == "pangea_7b" else "standard_64G_L40S"
    require(os.environ.get("RESOURCE_PROFILE") == expected_profile, "smoke resource profile mismatch")
    return run_groups(
        calls=calls, groups=groups, backend=backend, model=model, fingerprint_path=fingerprint_path,
        output_root=SMOKE_OUTPUT / backend, namespace=f"smoke/{backend}", mode="smoke_qualification",
        shard_id=None, expected_batches=batches, resume_check=resume_check,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-id")
    parser.add_argument("--smoke-backend")
    parser.add_argument("--deep-dry-run", action="store_true")
    parser.add_argument("--print-shell-fields", action="store_true")
    parser.add_argument("--resume-check", action="store_true")
    parser.add_argument("--fingerprint-record", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        require(bool(args.shard_id) != bool(args.smoke_backend), "select exactly one shard or smoke backend")
        if args.deep_dry_run:
            require(args.shard_id is not None and not args.resume_check, "deep dry-run requires a production shard")
            report = deep_dry_run_shard(args.shard_id)
        elif args.print_shell_fields:
            require(args.shard_id is not None, "shell fields require a production shard")
            shard = load_shard_manifest(args.shard_id)
            verify_original_readiness(shard)
            verify_amendment_for_production()
            namespace = f"execution_attempt_v2/{shard['output_namespace']}"
            print("\t".join((shard["judge_backend"], shard["condition"], shard["prompt_family"], shard["resource_profile"], namespace)))
            return 0
        elif args.smoke_backend:
            require(args.fingerprint_record is not None, "smoke fingerprint record is required")
            report = run_smoke_backend(args.smoke_backend, args.fingerprint_record, args.resume_check)
        else:
            require(args.fingerprint_record is not None and not args.resume_check, "production fingerprint record is required")
            report = run_production_shard(args.shard_id, args.fingerprint_record, args.output_root)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] in {"PASS", "COMPLETE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
