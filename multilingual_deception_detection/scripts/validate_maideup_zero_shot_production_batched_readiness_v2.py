#!/usr/bin/env python3
"""Static readiness gate for resuming production with qualified batching."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import reconcile_maideup_zero_shot_production_batched_v2 as reconciler
import run_maideup_zero_shot_production_batched_v2 as runtime
from maideup_llm_judge_protocol_v1 import canonical_json_bytes


ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = runtime.CONFIG_ROOT
OUTPUT_ROOT = runtime.OUTPUT_ROOT
REPORT = OUTPUT_ROOT / "static_resume_readiness_batched_v2.json"
ORIGINAL_RUNNER = ROOT / "scripts/run_maideup_zero_shot_production_shard_v1.py"
ORIGINAL_RUNNER_SHA256 = "0c8696e7af9f78cea02cafd0c0dbef643f5ee4e06aa9c7dcaeb845167dff112f"
EXPECTED_BATCH_SIZES = reconciler.FINAL_BATCH_SIZES


def _directives(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        if line.startswith("#SBATCH --"):
            key, _, value = line[len("#SBATCH --") :].partition("=")
            result[key] = value
    return result


def check(
    reconciliation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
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
        runtime.require(
            runtime.sha256_file(ROOT / record["path"]) == record["sha256"],
            f"frozen v2 protocol asset mismatch: {key}",
        )
    runtime.require(
        runtime.sha256_file(ORIGINAL_RUNNER) == ORIGINAL_RUNNER_SHA256,
        "original production runner changed",
    )
    registry = runtime.load_batch_registry()
    actual_batches = {
        backend: runtime.qualified_batch_size(registry, backend)
        for backend in runtime.BACKENDS
    }
    runtime.require(actual_batches == EXPECTED_BATCH_SIZES, "batch registry differs")
    checkpoint = json.loads(
        (ROOT / protocol["pre_batching_checkpoint"]["path"]).read_text()
    )
    runtime.require(
        checkpoint["completed_valid"] == 14_007
        and checkpoint["model_invalid"] == 0
        and checkpoint["infrastructure_failed"] == 0
        and checkpoint["pending"] == 1_368_249
        and checkpoint["standard_production_inference_observed"] is False,
        "pre-batching checkpoint state differs",
    )
    runtime.require(
        sum(
            record["completed_valid"]
            for record in checkpoint["pangea_binary_shards_00_through_03"].values()
        )
        == 14_007,
        "preserved Pangea checkpoint counts differ",
    )
    resources = json.loads((CONFIG_ROOT / "backend_resource_plan_v2.json").read_text())
    wrappers = (
        (
            ROOT / "slurm/run_maideup_zero_shot_production_batched_standard_v2.sbatch",
            "64G",
            "0-111%4",
        ),
        (
            ROOT / "slurm/run_maideup_zero_shot_production_batched_pangea_v2.sbatch",
            "128G",
            "0-15%4",
        ),
    )
    for wrapper, memory, array in wrappers:
        directives = _directives(wrapper)
        expected = {
            "account": "student",
            "partition": "oignat_lab",
            "nodelist": "oignat01",
            "gres": "gpu:ada:1",
            "cpus-per-task": "16",
            "mem": memory,
            "time": "24:00:00",
            "array": array,
        }
        runtime.require(
            all(directives.get(key) == value for key, value in expected.items()),
            f"SLURM resource mismatch: {wrapper.name}",
        )
    runtime.require(
        resources["common"]["maximum_total_concurrent_gpu_tasks"] == 4,
        "wrong concurrency cap",
    )
    current = (
        dict(reconciliation)
        if reconciliation is not None
        else reconciler.reconcile(OUTPUT_ROOT, False, write_report=False)
    )
    runtime.require(
        current["expected"] == 1_382_256
        and current["completed_valid"] == 14_007
        and current["model_invalid"] == 0
        and current["infrastructure_failed"] == 0
        and current["pending"] == 1_368_249
        and current["duplicate_call_ids"] == 0
        and current["conflicting_attempts"] == 0
        and current["execution_layer_attempt_counts"]
        == {"original_batch_1_v1": 14_007},
        "live resume state differs from the preserved checkpoint",
    )
    estimate = json.loads((CONFIG_ROOT / "throughput_estimate_v2.json").read_text())
    runtime.require(
        estimate["remaining_calls"] == current["pending"]
        and estimate["totals"]["conservative_four_gpu_wall_hours"] < 120
        and estimate["maximum_conservative_shard_hours_including_one_model_load"]
        < 12,
        "throughput estimate mismatch",
    )
    return {
        "schema_version": "maideup_zero_shot_production_batched_static_readiness_v2",
        "verdict": "PASS",
        "canonical_index_sha256": protocol["canonical_index"]["sha256"],
        "pre_batching_checkpoint_sha256": protocol["pre_batching_checkpoint"][
            "sha256"
        ],
        "original_runner_sha256": hashlib.sha256(ORIGINAL_RUNNER.read_bytes()).hexdigest(),
        "batch_registry_sha256": runtime.sha256_file(runtime.BATCH_REGISTRY),
        "qualified_batch_sizes": actual_batches,
        "expected": current["expected"],
        "completed_valid_preserved": current["completed_valid"],
        "pending": current["pending"],
        "original_batch_1_attempts_preserved": current[
            "execution_layer_attempt_counts"
        ]["original_batch_1_v1"],
        "standard_backend_completed_calls": 0,
        "production_output_root_reused": True,
        "scientific_call_identity_unchanged": True,
        "shard_membership_unchanged": True,
        "model_weights_loaded": False,
        "inference_run": False,
        "slurm_jobs_submitted": False,
        "maximum_total_concurrent_gpu_tasks": 4,
        "submission_policy": resources["submission_policy"],
        "estimated_remaining_gpu_hours": estimate["totals"][
            "point_total_gpu_hours"
        ],
        "estimated_four_gpu_wall_hours": estimate["totals"][
            "ideal_four_gpu_wall_hours"
        ],
        "conservative_four_gpu_wall_hours": estimate["totals"][
            "conservative_four_gpu_wall_hours"
        ],
        "maximum_conservative_shard_hours": estimate[
            "maximum_conservative_shard_hours_including_one_model_load"
        ],
        "tiny_integration_canary_required": False,
    }


def main() -> int:
    try:
        report = check()
        temporary = REPORT.with_name(f".{REPORT.name}.{os.getpid()}.tmp")
        with temporary.open("wb") as stream:
            stream.write(canonical_json_bytes(report))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, REPORT)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
