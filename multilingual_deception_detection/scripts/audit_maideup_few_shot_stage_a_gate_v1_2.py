#!/usr/bin/env python3
"""Validate genuine attempt-v3 lane-root records before Stage B can be submitted."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import run_maideup_few_shot_production_v1 as legacy
import run_maideup_few_shot_production_v1_2 as repaired
from run_maideup_few_shot_qualification_canary_v1 import load_state


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/maideup_llm_judge_final_v1"
READINESS = BASE / "few_shot_production_readiness_v1"
PRODUCTION = BASE / "few_shot_production_v1_2"


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def main() -> int:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Stage A gate must run in a SLURM compute allocation")
    schedule = json.loads((READINESS / "production_schedule_plan.json").read_text())
    roots = [(lane["lane_id"], lane["shards"][0]["shard_id"]) for lane in schedule["lanes"]]
    receipt_path = PRODUCTION / "submission/stage_a_jobs.tsv"
    receipt = {}
    for line in receipt_path.read_text().splitlines():
        shard_id, job_id, lane_id = line.split("\t")
        receipt[shard_id] = (job_id, int(lane_id))
    errors: list[str] = []
    details: dict[str, Any] = {}
    for lane_id, shard_id in roots:
        if receipt.get(shard_id, (None, None))[1] != lane_id:
            errors.append(f"receipt:{shard_id}")
            continue
        shard = repaired.load_shard_manifest(shard_id)
        repaired.verify_frozen_inputs(shard)
        calls = legacy.hydrate_calls(shard, legacy.load_ledger_segment(shard))
        call_by_id = {call["request_id"]: repaired.normalize_call(call) for call in calls}
        namespace = f"{repaired.FUTURE_ATTEMPT}/{shard['output_namespace']}"
        root = PRODUCTION / namespace
        attempts_path = root / "attempts.jsonl"
        rows = list(repaired.iter_jsonl(attempts_path)) if attempts_path.exists() else []
        for row in rows:
            call = call_by_id.get(row.get("request_id"))
            if call is None:
                errors.append(f"unknown_request:{shard_id}")
                continue
            repaired.validate_final_record(row, call, shard_id=shard_id, namespace=namespace)
        state, terminals = load_state(rows, set(call_by_id), shard["judge_backend"])
        summary_path = root / "latest_summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        pending = sum(action == "run" for action, _number in state.values())
        duplicate_attempt_ids = len(rows) - len({row.get("attempt_id") for row in rows})
        passed = (
            len(terminals) == len(calls) and pending == 0 and duplicate_attempt_ids == 0
            and summary.get("status") == "COMPLETE"
            and str(summary.get("slurm_job_id")) == receipt[shard_id][0]
            and summary.get("final_write_preappend_validated") is True
            and summary.get("final_write_readback_validated") is True
        )
        if not passed:
            errors.append(f"root_incomplete:{shard_id}")
        details[shard_id] = {
            "lane_id": lane_id, "slurm_job_id": receipt[shard_id][0],
            "expected_requests": len(calls), "terminal_requests": len(terminals),
            "attempt_records": len(rows), "pending_requests": pending,
            "duplicate_attempt_ids": duplicate_attempt_ids, "status": "PASS" if passed else "FAIL",
        }
    report = {
        "schema_version": "maideup_few_shot_attempt_v3_stage_a_gate_v1_2",
        "status": "PASS" if not errors and len(details) == 4 else "FAIL",
        "namespace": "few_shot_production_v1_2/execution_attempt_v3",
        "roots_expected": 4, "roots_passed": sum(row["status"] == "PASS" for row in details.values()),
        "stage_b_jobs": 102, "stage_b_submission_authorized": False,
        "errors": errors, "roots": details,
    }
    output = PRODUCTION / "submission/stage_a_gate.json"
    output.write_bytes(canonical(report))
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
