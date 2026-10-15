#!/usr/bin/env python3
"""Verify frozen scientific and qualified-batching assets for one v2 shard job."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import verify_maideup_zero_shot_production_assets_v1 as v1
from build_maideup_zero_shot_production_index_v1 import (
    BACKENDS,
    ZERO_SHOT_CONDITIONS,
    write_exclusive,
)
from maideup_llm_judge_protocol_v1 import canonical_json_bytes
from run_maideup_zero_shot_production_batched_v2 import (
    BATCH_REGISTRY,
    EXECUTION_LAYER_VERSION,
    PROTOCOL,
    execution_id,
    load_batch_registry,
    qualified_batch_size,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]


def verify(
    backend: str,
    condition: str,
    shard_id: int,
    job_id: str,
    fingerprint: dict,
) -> dict:
    protocol = json.loads(PROTOCOL.read_text())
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
        v1.require(
            sha256_file(ROOT / record["path"]) == record["sha256"],
            f"v2 frozen asset mismatch: {key}",
        )
    registry = load_batch_registry()
    base = v1.verify(backend, condition, shard_id, job_id, fingerprint)
    selected = qualified_batch_size(registry, backend)
    return {
        **base,
        "schema_version": "maideup_zero_shot_production_run_metadata_v2",
        "execution_layer_version": EXECUTION_LAYER_VERSION,
        "execution_id": execution_id(backend, condition, shard_id, job_id),
        "qualified_batching_execution_layer": True,
        "configured_batch_size": selected,
        "batch_registry_sha256": sha256_file(BATCH_REGISTRY),
        "batching_implementation_sha256": protocol[
            "qualified_batching_implementation"
        ]["sha256"],
        "production_runner_sha256": protocol["production_runner"]["sha256"],
        "single_example_inference": selected == 1,
        "batching": selected > 1,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--condition", choices=ZERO_SHOT_CONDITIONS, required=True)
    parser.add_argument("--shard-id", type=int, choices=range(8), required=True)
    parser.add_argument("--fingerprint-record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    if job_id is None:
        print("[FAIL] production asset verification is SLURM-only")
        return 2
    try:
        report = verify(
            args.backend,
            args.condition,
            args.shard_id,
            job_id,
            json.loads(args.fingerprint_record.read_text()),
        )
        write_exclusive(args.output, canonical_json_bytes(report))
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
