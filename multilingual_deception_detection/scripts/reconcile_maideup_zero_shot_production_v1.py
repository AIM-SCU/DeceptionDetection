#!/usr/bin/env python3
"""Incrementally or finally reconcile the 1,382,256-call production universe."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from build_maideup_zero_shot_production_index_v1 import (
    BACKENDS,
    CONFIG,
    DEFAULT_OUTPUT as INDEX_ROOT,
    ZERO_SHOT_CONDITIONS,
    call_record,
    jsonl,
    load_context,
    shard_for_call,
    validate,
)
from maideup_llm_judge_protocol_v1 import canonical_json_bytes


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports/maideup_llm_judge_zero_shot_production_v1"


class ProductionReconcileError(ValueError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise ProductionReconcileError(message)


def reconciliation_arithmetic(expected: int, valid: int, invalid: int, infrastructure_failed: int, never_attempted: int) -> dict[str, int]:
    terminal = valid + invalid
    pending = infrastructure_failed + never_attempted
    require(terminal + pending == expected, "reconciliation arithmetic does not close")
    return {"expected":expected,"completed_valid":valid,"model_invalid":invalid,"infrastructure_failed":infrastructure_failed,"never_attempted":never_attempted,"pending":pending,"accounted_for":terminal+pending}


def _build_expected(database: sqlite3.Connection) -> None:
    config = json.loads(CONFIG.read_text())
    models, prompts, decoding = load_context(config)
    database.execute("CREATE TABLE expected(call_id TEXT PRIMARY KEY, condition TEXT, backend TEXT, shard_id INTEGER)")
    batch = []
    for review in jsonl(INDEX_ROOT / "canonical_review_index_v1.jsonl"):
        for backend in BACKENDS:
            for condition in ZERO_SHOT_CONDITIONS:
                call = call_record(review, backend, condition, models, prompts, decoding)
                batch.append((call["call_id"], condition, backend, shard_for_call(call["call_id"], 8)))
                if len(batch) == 10_000:
                    database.executemany("INSERT INTO expected VALUES (?,?,?,?)", batch)
                    batch.clear()
    if batch:
        database.executemany("INSERT INTO expected VALUES (?,?,?,?)", batch)
    require(database.execute("SELECT COUNT(*) FROM expected").fetchone()[0] == 1382256, "expected call database count mismatch")


def _attempt_files(output_root: Path) -> Iterable[tuple[str, str, int, Path]]:
    for condition in ZERO_SHOT_CONDITIONS:
        for backend in BACKENDS:
            for shard_id in range(8):
                path = output_root / condition / backend / f"shard_{shard_id:02d}" / "attempts.jsonl"
                if path.exists():
                    yield condition, backend, shard_id, path


def reconcile(output_root: Path, final: bool) -> dict[str, Any]:
    index = validate(INDEX_ROOT)
    config = json.loads(CONFIG.read_text())
    model_hashes = {row["backend_id"]: row["model_fingerprint_sha256"] for row in json.loads((ROOT / config["frozen_inputs"]["judge_registry"]["path"]).read_text())["models"]}
    with tempfile.TemporaryDirectory(prefix="maideup_judge_reconcile_", dir="/tmp") as temporary:
        database = sqlite3.connect(Path(temporary) / "reconcile.sqlite3")
        database.execute("PRAGMA journal_mode=OFF")
        database.execute("PRAGMA synchronous=OFF")
        _build_expected(database)
        database.execute("CREATE TABLE attempts(attempt_id TEXT PRIMARY KEY, call_id TEXT, attempt_number INTEGER, status TEXT)")
        database.execute("CREATE TABLE state(call_id TEXT PRIMARY KEY, attempt_count INTEGER, terminal_count INTEGER, last_status TEXT)")
        status_counts = Counter()
        attempt_rows = 0
        for condition, backend, shard_id, path in _attempt_files(output_root):
            for row in jsonl(path):
                attempt_rows += 1
                expected = database.execute("SELECT condition,backend,shard_id FROM expected WHERE call_id=?", (row.get("scientific_call_id"),)).fetchone()
                require(expected == (condition, backend, shard_id), f"unexpected/wrong-topology call: {row.get('scientific_call_id')}")
                require(row.get("condition") == condition and row.get("backend") == backend and row.get("shard_id") == shard_id, "attempt path/topology mismatch")
                require(row.get("prompt_sha256") == config["frozen_inputs"][f"{condition}_prompt_sha256"], "wrong prompt hash")
                require(row.get("serialization_contract_sha256") == config["serialization_v2"]["serialization_contract_sha256"], "wrong serialization-contract hash")
                require(row.get("parser_contract_sha256") == config["serialization_v2"]["parser_contract_sha256"], "wrong parser-contract hash")
                require(row.get("model_fingerprint_sha256") == model_hashes[backend], "wrong backend fingerprint")
                if row.get("raw_response") is not None:
                    require(hashlib.sha256(row["raw_response"].encode()).hexdigest() == row.get("raw_response_sha256"), "raw response hash mismatch")
                try:
                    database.execute("INSERT INTO attempts VALUES (?,?,?,?)", (row["attempt_id"], row["scientific_call_id"], row["attempt_number"], row["status"]))
                except sqlite3.IntegrityError as exc:
                    raise ProductionReconcileError("duplicate attempt ID") from exc
                prior = database.execute("SELECT attempt_count,terminal_count,last_status FROM state WHERE call_id=?", (row["scientific_call_id"],)).fetchone()
                count, terminals = (0, 0) if prior is None else prior[:2]
                require(row["attempt_number"] == count + 1, "non-contiguous attempt sequence")
                require(terminals == 0, "conflicting attempt after terminal result")
                terminal = int(row["status"] in {"completed_valid", "model_invalid"})
                require(row["status"] in {"completed_valid", "model_invalid", "infrastructure_failure"}, "unknown status")
                if row["status"] == "completed_valid":
                    require(isinstance(row.get("parsed_response"), dict) and row.get("parsing_artifact_id"), "valid attempt lacks parser artifact")
                if row["status"] == "model_invalid":
                    require(row.get("raw_response") is not None and row.get("parsed_response") is None, "model-invalid attempt is malformed")
                database.execute("INSERT OR REPLACE INTO state VALUES (?,?,?,?)", (row["scientific_call_id"], count + 1, terminals + terminal, row["status"]))
                status_counts[row["status"]] += 1
        database.commit()
        latest = dict(database.execute("SELECT last_status,COUNT(*) FROM state GROUP BY last_status"))
        attempted_calls = database.execute("SELECT COUNT(*) FROM state").fetchone()[0]
        valid = latest.get("completed_valid", 0)
        invalid = latest.get("model_invalid", 0)
        infrastructure = latest.get("infrastructure_failure", 0)
        never = 1382256 - attempted_calls
        arithmetic = reconciliation_arithmetic(1382256, valid, invalid, infrastructure, never)
        by_condition = {}
        for condition in ZERO_SHOT_CONDITIONS:
            values = dict(database.execute("SELECT s.last_status,COUNT(*) FROM state s JOIN expected e ON e.call_id=s.call_id WHERE e.condition=? GROUP BY s.last_status", (condition,)))
            attempted = sum(values.values())
            by_condition[condition] = reconciliation_arithmetic(691128, values.get("completed_valid",0), values.get("model_invalid",0), values.get("infrastructure_failure",0), 691128-attempted)
        database.close()
    complete_shards = 0
    for condition in ZERO_SHOT_CONDITIONS:
        for backend in BACKENDS:
            for shard_id in range(8):
                summary = output_root / condition / backend / f"shard_{shard_id:02d}" / "shard_summary.json"
                if summary.exists() and json.loads(summary.read_text()).get("status") == "COMPLETE":
                    complete_shards += 1
    is_complete = arithmetic["pending"] == 0 and complete_shards == 128
    if final:
        require(is_complete, "final reconciliation requested with pending calls or incomplete shards")
    report = {"schema_version":"maideup_zero_shot_production_reconciliation_v1","mode":"FINAL" if final else "INCREMENTAL","index_manifest_sha256":hashlib.sha256((INDEX_ROOT/"production_index_manifest_v1.json").read_bytes()).hexdigest(),**arithmetic,"missing":never,"attempted_call_ids":attempted_calls,"attempt_rows":attempt_rows,"attempt_status_counts":dict(sorted(status_counts.items())),"by_condition":by_condition,"unique_expected_call_ids":index["call_universe"]["total"],"duplicate_call_ids":0,"conflicting_attempts":0,"wrong_backend":0,"wrong_condition":0,"wrong_prompt_hash":0,"wrong_parser_hash":0,"wrong_model_fingerprint":0,"complete_shards":complete_shards,"total_shards":128,"performance_metrics_computed":False,"verdict":"PASS" if is_complete else "INCOMPLETE"}
    destination = output_root / ("final_reconciliation_v1.json" if final else "incremental_reconciliation_v1.json")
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
    args = parser.parse_args()
    try:
        report = reconcile(args.output_root, args.final)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
