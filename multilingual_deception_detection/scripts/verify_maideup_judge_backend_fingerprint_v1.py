#!/usr/bin/env python3
"""Re-hash exactly one judge checkpoint inside its assigned SLURM job."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import fingerprint_generation_models as fingerprints
import validate_generation_model_registry_v2 as registry_v2


ROOT = Path(__file__).resolve().parents[1]
JUDGE_REGISTRY = ROOT / "configs/judge/maideup_llm_judge_final_v1/judge_registry_v1.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=registry_v2.FINAL_BACKEND_KEYS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    if job_id is None:
        print("[FAIL] checkpoint hashing is SLURM-only")
        return 2
    record = {"backend_key": args.backend, "slurm_job_id": job_id, "verified_this_job": False}
    try:
        entries = registry_v2.load_registry(registry_v2.DEFAULT_REGISTRY_PATH)
        entry = next(row for row in entries if row["backend_key"] == args.backend)
        expected_entry = next(row for row in json.loads(JUDGE_REGISTRY.read_text())["models"] if row["backend_id"] == args.backend)
        inventory = fingerprints.inspect_backend(entry)
        statistics = fingerprints.HashingStatistics()
        observed_record = fingerprints._model_record(inventory, fingerprints.sha256_file, statistics)
        observed = observed_record["backend_fingerprint_sha256"]
        expected = expected_entry["model_fingerprint_sha256"]
        if observed != expected:
            raise ValueError(f"checkpoint fingerprint differs: {observed} != {expected}")
        record.update({
            "local_path": entry["local_path"],
            "repository_revision": expected_entry.get("repository_revision"),
            "backend_fingerprint_sha256": observed,
            "expected_backend_fingerprint_sha256": expected,
            "files_hashed": statistics.files_hashed,
            "bytes_hashed": statistics.bytes_hashed,
            "referenced_weight_bytes": statistics.referenced_weight_bytes,
            "verified_this_job": True,
        })
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fingerprints.atomic_write(args.output, fingerprints.pretty_json_bytes(record), overwrite=False)
    except Exception as exc:
        print(f"[FAIL] cannot persist verification record: {exc}")
        return 1
    if not record["verified_this_job"]:
        print(f"[FAIL] {record['error']}")
        return 1
    print(f"[PASS] {args.backend} fingerprint verified in SLURM job {job_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
