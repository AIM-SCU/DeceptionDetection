#!/usr/bin/env python3
"""Run or statically validate one frozen few-shot production shard."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import resource
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from run_maideup_few_shot_qualification_canary_v1 import (
    append_rows,
    canonical,
    execute_group,
    load_adapter,
    load_state,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]
READINESS = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_production_readiness_v1"
RUNTIME = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_runtime_bundle_v1"
OUTPUT = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_production_v1"
MODEL_SHA = "c83cfc3dc5f3c453a0cb809adb093c287609bacd898c952fb99f27ccc8deb794"
DECODING_SHA = "c961e97a3d77ceea325efe246091763463810b47a46a944d55fb5d2fdb18a275"
PARSER_SHA = "ea4f1624fce63949fad4bed0885590b7130b60ab8b1526af1baa86d89b144afc"
SOURCE_HASHES = {
    "FS_BINARY": "f79bcfb13bb2d0e52220dd4063c259b0c72072bd9e4bd2aa2993cc5a6d194e9a",
    "FS_CONFIDENCE": "4af5e3e1bf15b9eb4d9431b8e7808d8b315ae922deff5f017b40864ae007b14b",
}
SOURCE_NAMES = {
    "FS_BINARY": "fs_binary_requests.jsonl",
    "FS_CONFIDENCE": "fs_confidence_requests.jsonl",
}


class ProductionRuntimeError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise ProductionRuntimeError(message)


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
    matches = [row for row in iter_jsonl(READINESS / "production_shard_manifest.jsonl") if row["shard_id"] == shard_id]
    require(len(matches) == 1, f"unknown or duplicate shard ID: {shard_id}")
    return matches[0]


def verify_core(shard: Mapping[str, Any], final_required: bool) -> None:
    core_path = READINESS / "readiness_core_manifest.json"
    core = json.loads(core_path.read_text())
    require(core["status"] == "FROZEN_PRE_SUBMISSION_VALIDATION", "readiness core is not frozen")
    require((READINESS / "production_work_ledger.jsonl").stat().st_size == core["artifacts"]["production_work_ledger.jsonl"]["bytes"], "work ledger size mismatch")
    require(sha256_file(READINESS / "production_shard_manifest.jsonl") == core["artifacts"]["production_shard_manifest.jsonl"]["sha256"], "shard manifest hash mismatch")
    require(sha256_file(RUNTIME / "model_contract.json") == MODEL_SHA, "model contract mismatch")
    require(sha256_file(RUNTIME / "decoding_contract.json") == DECODING_SHA, "decoding contract mismatch")
    require(sha256_file(RUNTIME / "parser_contract.json") == PARSER_SHA, "parser contract mismatch")
    source = RUNTIME / SOURCE_NAMES[shard["condition"]]
    receipt = core["source_manifests"][shard["condition"]]
    require(receipt["sha256"] == SOURCE_HASHES[shard["condition"]], "source manifest receipt mismatch")
    require(source.stat().st_size == receipt["bytes"], "source manifest size changed")
    if final_required:
        top_path = READINESS / "readiness_manifest.json"
        sidecar = (READINESS / "readiness_manifest.sha256").read_text().split()[0]
        require(sha256_file(top_path) == sidecar, "readiness top manifest sidecar mismatch")
        top = json.loads(top_path.read_text())
        require(top["status"] == "PASS" and top["production_authorized"] is False, "production readiness is not PASS/unsubmitted")
        require(top["artifacts"]["readiness_core_manifest.json"]["sha256"] == sha256_file(core_path), "readiness core not pinned by top manifest")
        require(top["production_implementation"]["scripts/run_maideup_few_shot_production_v1.py"] == sha256_file(Path(__file__)), "production runner differs from frozen readiness package")


def load_ledger_segment(shard: Mapping[str, Any]) -> list[dict[str, Any]]:
    ledger = READINESS / "production_work_ledger.jsonl"
    start, end = shard["ledger_byte_start"], shard["ledger_byte_end"]
    rows: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    with ledger.open("rb") as stream:
        stream.seek(start)
        while stream.tell() < end:
            raw = stream.readline()
            require(raw and stream.tell() <= end, "ledger segment boundary failure")
            digest.update(raw)
            rows.append(json.loads(raw))
        require(stream.tell() == end, "ledger segment did not end on a line boundary")
    require(digest.hexdigest() == shard["ledger_segment_sha256"], "ledger segment hash mismatch")
    require(len(rows) == shard["request_count"], "ledger segment request count mismatch")
    require([row["position_within_shard"] for row in rows] == list(range(len(rows))), "ledger positions are not contiguous")
    require(all(row["shard_id"] == shard["shard_id"] for row in rows), "ledger shard identity mismatch")
    return rows


def hydrate_calls(shard: Mapping[str, Any], ledger_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    source_path = RUNTIME / SOURCE_NAMES[shard["condition"]]
    calls: list[dict[str, Any]] = []
    with source_path.open("rb") as source:
        previous = -1
        for ledger in ledger_rows:
            offset = ledger["source_byte_offset"]
            require(offset > previous, "source offsets are not strictly increasing within shard")
            previous = offset
            source.seek(offset)
            raw = source.read(ledger["source_byte_length"])
            require(len(raw) == ledger["source_byte_length"], "short source record read")
            require(hashlib.sha256(raw).hexdigest() == ledger["source_record_sha256"], "source record hash mismatch")
            request = json.loads(raw)
            for key in (
                "request_id", "condition", "relationship_family", "relationship_prompt_family",
                "judge_backend", "language", "source_generator", "target_id",
                "true_target_class", "rendered_prompt_sha256", "demo_block_sha256",
            ):
                require(request.get(key) == ledger.get(key), f"source/ledger field mismatch: {key}")
            require(request["decoding_contract_sha256"] == DECODING_SHA, "request decoding contract mismatch")
            require(request["parser_contract_sha256"] == PARSER_SHA, "request parser contract mismatch")
            request["assigned_batch_size"] = ledger["recommended_batch_size"]
            request["canary_output_relative_path"] = ledger["expected_output_namespace"] + "/canonical/" + request["request_id"] + ".json"
            calls.append(request)
    return calls


def dry_run_shard(shard_id: str) -> dict[str, Any]:
    shard = load_shard_manifest(shard_id)
    verify_core(shard, final_required=False)
    ledger_rows = load_ledger_segment(shard)
    calls = hydrate_calls(shard, ledger_rows)
    expected_cell = f"{shard['judge_backend']}/{shard['condition']}/{shard['prompt_family']}"
    require(all(f"{call['judge_backend']}/{call['condition']}/{call['relationship_prompt_family']}" == expected_cell for call in calls), "mixed batching cell in shard")
    require(all(call["assigned_batch_size"] == shard["recommended_batch_size"] for call in calls), "batch assignment mismatch")
    require(len({call["request_id"] for call in calls}) == len(calls), "duplicate request within shard")
    return {
        "schema_version": "maideup_few_shot_production_shard_dry_run_v1",
        "status": "PASS", "shard_id": shard_id,
        "judge_backend": shard["judge_backend"], "condition": shard["condition"],
        "prompt_family": shard["prompt_family"], "request_count": len(calls),
        "recommended_batch_size": shard["recommended_batch_size"],
        "output_namespace": shard["output_namespace"],
        "model_loaded": False, "inference_run": False,
    }


def recover_final_partial_line(path: Path, recovery_root: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with path.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) == b"\n":
            return 0
        stream.seek(0)
        payload = stream.read()
        boundary = payload.rfind(b"\n") + 1
        tail = payload[boundary:]
        require(tail, "partial-line recovery found no tail")
        recovery_root.mkdir(parents=True, exist_ok=True)
        receipt = recovery_root / f"partial_tail_{int(time.time())}_{os.getpid()}.bin"
        with receipt.open("xb") as output:
            output.write(tail)
            output.flush()
            os.fsync(output.fileno())
        stream.truncate(boundary)
        stream.flush()
        os.fsync(stream.fileno())
        return len(tail)


def validate_fingerprint(path: Path, backend: str, job_id: str, expected: str) -> None:
    record = json.loads(path.read_text())
    require(record.get("verified_this_job") is True, "same-job fingerprint verification absent")
    require(record.get("backend_key") == backend and record.get("slurm_job_id") == job_id, "fingerprint identity mismatch")
    require(record.get("backend_fingerprint_sha256") == expected, "checkpoint fingerprint mismatch")


def run_shard(shard_id: str, fingerprint_path: Path, output_root: Path) -> dict[str, Any]:
    job_id = os.environ.get("SLURM_JOB_ID")
    require(job_id is not None, "SLURM allocation required")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") not in {None, "", "NoDevFiles"}, "GPU allocation required")
    shard = load_shard_manifest(shard_id)
    verify_core(shard, final_required=True)
    require(os.environ.get("RESOURCE_PROFILE") == shard["resource_profile"], "SLURM resource profile mismatch")
    models = {row["backend_id"]: row for row in json.loads((RUNTIME / "model_contract.json").read_text())["models"]}
    model = models[shard["judge_backend"]]
    validate_fingerprint(fingerprint_path, shard["judge_backend"], job_id, model["model_fingerprint_sha256"])
    if shard["judge_backend"] == "phi_4":
        require([int(value) for value in model["native_eos_token_ids"]] == [100257, 100265], "Phi EOS contract mismatch")
    if shard["judge_backend"] == "pangea_7b":
        require(model.get("text_only") is True and model["handler"] == "processor_text_only", "Pangea text-only contract mismatch")

    ledger_rows = load_ledger_segment(shard)
    calls = hydrate_calls(shard, ledger_rows)
    expected = {call["request_id"] for call in calls}
    shard_root = output_root / shard["output_namespace"]
    shard_root.mkdir(parents=True, exist_ok=True)
    attempts_path = shard_root / "attempts.jsonl"
    lock_path = shard_root / ".writer.lock"
    started = time.monotonic()
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ProductionRuntimeError("another writer owns this shard") from exc
        recovered_tail_bytes = recover_final_partial_line(attempts_path, shard_root / "recovered_partial_tails")
        old_rows = list(iter_jsonl(attempts_path)) if attempts_path.exists() else []
        state, terminals = load_state(old_rows, expected, shard["judge_backend"])
        pending_ids = {request_id for request_id, (action, _number) in state.items() if action == "run"}
        adapter = torch = None
        load_seconds = 0.0
        written = 0
        if pending_ids:
            adapter, torch, load_seconds = load_adapter(shard["judge_backend"], model)
            try:
                pending_calls = [call for call in calls if call["request_id"] in pending_ids]
                batch_size = shard["recommended_batch_size"]
                for batch_index, start in enumerate(range(0, len(pending_calls), batch_size)):
                    group = pending_calls[start:start + batch_size]
                    rows = execute_group(adapter, torch, model, group, batch_size, job_id, state, batch_index)
                    for row in rows:
                        row["schema_version"] = "maideup_few_shot_production_attempt_v1"
                        row["production_shard_id"] = shard_id
                        row["production_output_namespace"] = shard["output_namespace"]
                    append_rows(attempts_path, rows)
                    written += len(rows)
            finally:
                adapter.unload()
        current_rows = list(iter_jsonl(attempts_path)) if attempts_path.exists() else []
        state, terminals = load_state(current_rows, expected, shard["judge_backend"])
        terminal_counts = Counter(row["runtime_status"] for row in terminals.values())
        all_counts = Counter(row["runtime_status"] for row in current_rows)
        pending_after = sum(action == "run" for action, _number in state.values())
        summary = {
            "schema_version": "maideup_few_shot_production_shard_execution_v1",
            "status": "COMPLETE" if pending_after == 0 and len(terminals) == len(calls) else "INCOMPLETE_RETRYABLE",
            "slurm_job_id": job_id, "shard_id": shard_id,
            "judge_backend": shard["judge_backend"], "condition": shard["condition"],
            "prompt_family": shard["prompt_family"],
            "expected_requests": len(calls), "terminal_records": len(terminals),
            "terminal_status_counts": dict(sorted(terminal_counts.items())),
            "all_attempt_status_counts": dict(sorted(all_counts.items())),
            "pending_requests": pending_after, "attempts_written_this_invocation": written,
            "skipped_terminal": len(calls) - len(pending_ids),
            "recommended_batch_size": shard["recommended_batch_size"],
            "model_load_seconds": load_seconds,
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "gpu_name": None if torch is None else torch.cuda.get_device_name(0),
            "recovered_partial_tail_bytes": recovered_tail_bytes,
            "attempts_sha256": sha256_file(attempts_path) if attempts_path.exists() else hashlib.sha256(b"").hexdigest(),
            "production_authorized_by_package": False,
        }
        execution_root = shard_root / "executions" / job_id
        atomic_json(execution_root / "execution_summary.json", summary)
        atomic_json(shard_root / "latest_summary.json", summary)
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-id", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-shell-fields", action="store_true")
    parser.add_argument("--fingerprint-record", type=Path)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        if args.print_shell_fields:
            shard = load_shard_manifest(args.shard_id)
            verify_core(shard, final_required=True)
            print("\t".join((shard["judge_backend"], shard["condition"], shard["prompt_family"], shard["resource_profile"], shard["output_namespace"])))
            return 0
        if args.dry_run:
            report = dry_run_shard(args.shard_id)
        else:
            require(args.fingerprint_record is not None, "--fingerprint-record is required")
            report = run_shard(args.shard_id, args.fingerprint_record, args.output_root)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] in {"PASS", "COMPLETE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
