#!/usr/bin/env python3
"""Verify one production shard and all frozen assets inside its SLURM job."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from build_maideup_zero_shot_production_index_v1 import (
    BACKENDS,
    CONFIG,
    DEFAULT_OUTPUT,
    ZERO_SHOT_CONDITIONS,
    validate,
    verify_frozen,
    write_exclusive,
)
from maideup_llm_judge_protocol_v1 import canonical_json_bytes, sha256_file


ROOT = Path(__file__).resolve().parents[1]
JUDGE_REGISTRY = ROOT / "configs/judge/maideup_llm_judge_final_v1/judge_registry_v1.json"


class ProductionAssetError(ValueError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise ProductionAssetError(message)


def verify(backend: str, condition: str, shard_id: int, job_id: str, fingerprint: dict) -> dict:
    config = json.loads(CONFIG.read_text())
    verify_frozen(config)
    index = validate(DEFAULT_OUTPUT)
    shard_relative = Path("shards") / condition / backend / f"shard_{shard_id:02d}.json"
    shard_path = DEFAULT_OUTPUT / shard_relative
    shard = json.loads(shard_path.read_text())
    record = next(row for row in index["sharding"]["shards"] if row["path"] == shard_relative.as_posix())
    require(sha256_file(shard_path) == record["sha256"], "shard manifest hash mismatch")
    model = next(row for row in json.loads(JUDGE_REGISTRY.read_text())["models"] if row["backend_id"] == backend)
    require(fingerprint.get("backend_key") == backend, "fingerprint backend mismatch")
    require(fingerprint.get("slurm_job_id") == job_id and fingerprint.get("verified_this_job") is True, "fingerprint not verified in this job")
    require(fingerprint.get("backend_fingerprint_sha256") == model["model_fingerprint_sha256"], "backend fingerprint mismatch")
    return {
        "schema_version": "maideup_zero_shot_production_run_metadata_v1",
        "slurm_job_id": job_id,
        "backend": backend,
        "condition": condition,
        "shard_id": shard_id,
        "shard_count": shard["shard_count"],
        "expected_calls": shard["expected_call_count"],
        "ordered_call_ids_sha256": shard["ordered_call_ids_sha256"],
        "shard_manifest_sha256": record["sha256"],
        "production_index_manifest_sha256": sha256_file(DEFAULT_OUTPUT / "production_index_manifest_v1.json"),
        "model_fingerprint_sha256": model["model_fingerprint_sha256"],
        "prompt_sha256": config["frozen_inputs"][f"{condition}_prompt_sha256"],
        "decoding_contract_sha256": config["frozen_inputs"]["decoding_contract"]["sha256"],
        **config["serialization_v2"],
        "single_example_inference": True,
        "batching": False,
        "all_assets_verified_this_job": True,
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
        report = verify(args.backend, args.condition, args.shard_id, job_id, json.loads(args.fingerprint_record.read_text()))
        write_exclusive(args.output, canonical_json_bytes(report))
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
