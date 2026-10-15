#!/usr/bin/env python3
"""Reconcile mixed original batch-1 and qualified batched production attempts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import reconcile_maideup_zero_shot_production_v1 as v1
import run_maideup_zero_shot_production_batched_v2 as runtime
import run_maideup_zero_shot_production_shard_v1 as runtime_v1
from maideup_llm_judge_protocol_v1 import canonical_json_bytes


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports/maideup_llm_judge_zero_shot_production_v1"
FINAL_BATCH_SIZES = {
    "qwen35_9b": 1,
    "gemma3_12b": 1,
    "llama31_8b_instruct": 8,
    "ministral_8b": 8,
    "aya_expanse_8b": 2,
    "command_r7b": 1,
    "phi_4": 1,
    "pangea_7b": 8,
}

ProductionReconcileError = v1.ProductionReconcileError
require = v1.require
reconciliation_arithmetic = v1.reconciliation_arithmetic


def validate_attempt_execution_provenance(
    row: Mapping[str, Any],
    backend: str,
    registry: Mapping[str, Any],
) -> str:
    schema = row.get("schema_version")
    if schema == "maideup_zero_shot_production_attempt_v1":
        require(
            row.get("attempt_id")
            == runtime_v1.attempt_id(
                row["scientific_call_id"],
                row["attempt_number"],
                row["slurm_job_id"],
            ),
            "invalid original batch-1 attempt identity",
        )
        return "original_batch_1_v1"
    require(
        schema == "maideup_zero_shot_production_attempt_v2",
        "unknown attempt schema",
    )
    require(
        row.get("execution_layer_version") == runtime.EXECUTION_LAYER_VERSION,
        "wrong v2 execution layer",
    )
    configured = row.get("configured_batch_size")
    require(type(configured) is int, "v2 attempt lacks configured batch size")
    runtime.validate_configured_batch_size(registry, backend, configured)
    actual = row.get("actual_batch_size")
    require(
        type(actual) is int and 1 <= actual <= configured,
        "invalid actual batch size",
    )
    batch_call_ids = row.get("batch_scientific_call_ids")
    require(
        isinstance(batch_call_ids, list)
        and len(batch_call_ids) == actual
        and len(set(batch_call_ids)) == actual,
        "invalid batch scientific-call mapping",
    )
    member = row.get("batch_member_index")
    require(
        type(member) is int
        and 0 <= member < actual
        and batch_call_ids[member] == row.get("scientific_call_id"),
        "invalid batch member mapping",
    )
    ordinal = row.get("batch_ordinal")
    require(type(ordinal) is int and ordinal >= 1, "invalid batch ordinal")
    expected_execution = runtime.execution_id(
        backend,
        row["condition"],
        row["shard_id"],
        row["slurm_job_id"],
    )
    require(row.get("execution_id") == expected_execution, "invalid execution identity")
    require(
        row.get("attempt_id")
        == runtime.attempt_id(
            row["scientific_call_id"], row["attempt_number"], expected_execution
        ),
        "invalid v2 attempt identity",
    )
    require(
        row.get("batch_execution_id")
        == runtime.batch_execution_id(
            expected_execution, ordinal, batch_call_ids
        ),
        "invalid batch execution identity",
    )
    require(
        row.get("batch_registry_sha256") == runtime.sha256_file(runtime.BATCH_REGISTRY),
        "wrong batch registry hash",
    )
    protocol = json.loads(runtime.PROTOCOL.read_text())
    require(
        row.get("batching_implementation_sha256")
        == protocol["qualified_batching_implementation"]["sha256"],
        "wrong batching implementation hash",
    )
    require(
        row.get("production_runner_sha256")
        == protocol["production_runner"]["sha256"],
        "wrong production runner hash",
    )
    return "qualified_execution_v2"


def reconcile(
    output_root: Path,
    final: bool,
    *,
    write_report: bool = True,
) -> dict[str, Any]:
    index = v1.validate(v1.INDEX_ROOT)
    protocol = json.loads(runtime.PROTOCOL.read_text())
    for key in (
        "base_scientific_protocol",
        "original_production_runner",
        "batch_registry",
        "qualified_batching_implementation",
        "production_runner",
        "canonical_index",
        "pre_batching_checkpoint",
    ):
        record = protocol[key]
        require(
            runtime.sha256_file(ROOT / record["path"]) == record["sha256"],
            f"frozen v2 protocol asset mismatch: {key}",
        )
    registry = runtime.load_batch_registry()
    require(
        {
            backend: runtime.qualified_batch_size(registry, backend)
            for backend in v1.BACKENDS
        }
        == FINAL_BATCH_SIZES,
        "final batch registry differs",
    )
    science_config = json.loads(v1.CONFIG.read_text())
    model_hashes = {
        row["backend_id"]: row["model_fingerprint_sha256"]
        for row in json.loads(
            (ROOT / science_config["frozen_inputs"]["judge_registry"]["path"]).read_text()
        )["models"]
    }
    execution_counts = Counter()
    batch_signatures: dict[str, tuple[Any, ...]] = {}
    batch_members: dict[str, set[int]] = {}
    execution_metadata: dict[Path, Mapping[str, Any]] = {}
    with tempfile.TemporaryDirectory(
        prefix="maideup_judge_reconcile_v2_", dir="/tmp"
    ) as temporary:
        database = sqlite3.connect(Path(temporary) / "reconcile.sqlite3")
        database.execute("PRAGMA journal_mode=OFF")
        database.execute("PRAGMA synchronous=OFF")
        v1._build_expected(database)
        database.execute(
            "CREATE TABLE attempts(attempt_id TEXT PRIMARY KEY, call_id TEXT, attempt_number INTEGER, status TEXT)"
        )
        database.execute(
            "CREATE TABLE state(call_id TEXT PRIMARY KEY, attempt_count INTEGER, terminal_count INTEGER, last_status TEXT)"
        )
        status_counts = Counter()
        attempt_rows = 0
        for condition, backend, shard_id, path in v1._attempt_files(output_root):
            for row in v1.jsonl(path):
                attempt_rows += 1
                expected = database.execute(
                    "SELECT condition,backend,shard_id FROM expected WHERE call_id=?",
                    (row.get("scientific_call_id"),),
                ).fetchone()
                require(
                    expected == (condition, backend, shard_id),
                    f"unexpected/wrong-topology call: {row.get('scientific_call_id')}",
                )
                require(
                    row.get("condition") == condition
                    and row.get("backend") == backend
                    and row.get("shard_id") == shard_id,
                    "attempt path/topology mismatch",
                )
                require(
                    row.get("prompt_sha256")
                    == science_config["frozen_inputs"][f"{condition}_prompt_sha256"],
                    "wrong prompt hash",
                )
                require(
                    row.get("serialization_contract_sha256")
                    == science_config["serialization_v2"][
                        "serialization_contract_sha256"
                    ],
                    "wrong serialization-contract hash",
                )
                require(
                    row.get("parser_contract_sha256")
                    == science_config["serialization_v2"]["parser_contract_sha256"],
                    "wrong parser-contract hash",
                )
                require(
                    row.get("model_fingerprint_sha256") == model_hashes[backend],
                    "wrong backend fingerprint",
                )
                provenance = validate_attempt_execution_provenance(
                    row, backend, registry
                )
                execution_counts[provenance] += 1
                if provenance == "qualified_execution_v2":
                    metadata_path = (
                        path.parent
                        / "executions"
                        / row["slurm_job_id"]
                        / "run_metadata.json"
                    )
                    require(metadata_path.exists(), "v2 execution metadata is missing")
                    metadata = execution_metadata.setdefault(
                        metadata_path, json.loads(metadata_path.read_text())
                    )
                    runtime.validate_run_metadata(
                        metadata,
                        backend,
                        condition,
                        shard_id,
                        row["slurm_job_id"],
                        model_hashes[backend],
                        science_config,
                        registry,
                    )
                    require(
                        metadata["execution_id"] == row["execution_id"]
                        and metadata["batch_registry_sha256"]
                        == row["batch_registry_sha256"]
                        and metadata["batching_implementation_sha256"]
                        == row["batching_implementation_sha256"]
                        and metadata["production_runner_sha256"]
                        == row["production_runner_sha256"],
                        "attempt/execution metadata mismatch",
                    )
                    batch_id = row["batch_execution_id"]
                    signature = (
                        row["execution_id"],
                        row["batch_ordinal"],
                        tuple(row["batch_scientific_call_ids"]),
                        row["configured_batch_size"],
                        row["actual_batch_size"],
                    )
                    require(
                        batch_signatures.setdefault(batch_id, signature) == signature,
                        "conflicting batch provenance",
                    )
                    members = batch_members.setdefault(batch_id, set())
                    require(
                        row["batch_member_index"] not in members,
                        "duplicate persisted batch member",
                    )
                    members.add(row["batch_member_index"])
                if row.get("raw_response") is not None:
                    require(
                        hashlib.sha256(row["raw_response"].encode()).hexdigest()
                        == row.get("raw_response_sha256"),
                        "raw response hash mismatch",
                    )
                try:
                    database.execute(
                        "INSERT INTO attempts VALUES (?,?,?,?)",
                        (
                            row["attempt_id"],
                            row["scientific_call_id"],
                            row["attempt_number"],
                            row["status"],
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise ProductionReconcileError("duplicate attempt ID") from exc
                prior = database.execute(
                    "SELECT attempt_count,terminal_count,last_status FROM state WHERE call_id=?",
                    (row["scientific_call_id"],),
                ).fetchone()
                count, terminals = (0, 0) if prior is None else prior[:2]
                require(
                    row["attempt_number"] == count + 1,
                    "non-contiguous attempt sequence",
                )
                require(terminals == 0, "conflicting attempt after terminal result")
                terminal = int(
                    row["status"] in {"completed_valid", "model_invalid"}
                )
                require(
                    row["status"]
                    in {"completed_valid", "model_invalid", "infrastructure_failure"},
                    "unknown status",
                )
                if row["status"] == "completed_valid":
                    require(
                        isinstance(row.get("parsed_response"), dict)
                        and row.get("parsing_artifact_id"),
                        "valid attempt lacks parser artifact",
                    )
                if row["status"] == "model_invalid":
                    require(
                        row.get("raw_response") is not None
                        and row.get("parsed_response") is None,
                        "model-invalid attempt is malformed",
                    )
                database.execute(
                    "INSERT OR REPLACE INTO state VALUES (?,?,?,?)",
                    (
                        row["scientific_call_id"],
                        count + 1,
                        terminals + terminal,
                        row["status"],
                    ),
                )
                status_counts[row["status"]] += 1
        database.commit()
        latest = dict(
            database.execute(
                "SELECT last_status,COUNT(*) FROM state GROUP BY last_status"
            )
        )
        attempted_calls = database.execute("SELECT COUNT(*) FROM state").fetchone()[0]
        valid = latest.get("completed_valid", 0)
        invalid = latest.get("model_invalid", 0)
        infrastructure = latest.get("infrastructure_failure", 0)
        never = 1_382_256 - attempted_calls
        arithmetic = reconciliation_arithmetic(
            1_382_256, valid, invalid, infrastructure, never
        )
        by_condition = {}
        for condition in v1.ZERO_SHOT_CONDITIONS:
            values = dict(
                database.execute(
                    "SELECT s.last_status,COUNT(*) FROM state s JOIN expected e ON e.call_id=s.call_id WHERE e.condition=? GROUP BY s.last_status",
                    (condition,),
                )
            )
            attempted = sum(values.values())
            by_condition[condition] = reconciliation_arithmetic(
                691_128,
                values.get("completed_valid", 0),
                values.get("model_invalid", 0),
                values.get("infrastructure_failure", 0),
                691_128 - attempted,
            )
        database.close()
    complete_shards = 0
    for condition in v1.ZERO_SHOT_CONDITIONS:
        for backend in v1.BACKENDS:
            for shard_id in range(8):
                summary = (
                    output_root
                    / condition
                    / backend
                    / f"shard_{shard_id:02d}"
                    / "shard_summary.json"
                )
                if summary.exists() and json.loads(summary.read_text()).get("status") == "COMPLETE":
                    complete_shards += 1
    is_complete = arithmetic["pending"] == 0 and complete_shards == 128
    if final:
        require(
            is_complete,
            "final reconciliation requested with pending calls or incomplete shards",
        )
    report = {
        "schema_version": "maideup_zero_shot_production_reconciliation_v2",
        "mode": "FINAL" if final else "INCREMENTAL",
        "index_manifest_sha256": runtime.sha256_file(v1.INDEX_ROOT / "production_index_manifest_v1.json"),
        "batch_registry_sha256": runtime.sha256_file(runtime.BATCH_REGISTRY),
        "qualified_batch_sizes": FINAL_BATCH_SIZES,
        **arithmetic,
        "missing": never,
        "attempted_call_ids": attempted_calls,
        "attempt_rows": attempt_rows,
        "attempt_status_counts": dict(sorted(status_counts.items())),
        "execution_layer_attempt_counts": dict(sorted(execution_counts.items())),
        "by_condition": by_condition,
        "unique_expected_call_ids": index["call_universe"]["total"],
        "duplicate_call_ids": 0,
        "conflicting_attempts": 0,
        "wrong_backend": 0,
        "wrong_condition": 0,
        "wrong_prompt_hash": 0,
        "wrong_parser_hash": 0,
        "wrong_model_fingerprint": 0,
        "wrong_batch_size": 0,
        "wrong_execution_identity": 0,
        "complete_shards": complete_shards,
        "total_shards": 128,
        "performance_metrics_computed": False,
        "verdict": "PASS" if is_complete else "INCOMPLETE",
    }
    if write_report:
        destination = output_root / (
            "final_reconciliation_batched_v2.json"
            if final
            else "incremental_reconciliation_batched_v2.json"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if final:
            with destination.open("xb") as stream:
                stream.write(canonical_json_bytes(report))
                stream.flush()
                os.fsync(stream.fileno())
        else:
            temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
            temporary.write_bytes(canonical_json_bytes(report))
            os.replace(temporary, destination)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        report = reconcile(
            args.output_root, args.final, write_report=not args.check_only
        )
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
