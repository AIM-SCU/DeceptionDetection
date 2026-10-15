#!/usr/bin/env python3
"""Validate canonical MAIDE-UP Stage-M2 artifacts without interpretation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "data/evaluation/maideup_multigen_v2/detector_production_analysis_v1"
EXECUTION_ID = "maideup-detector-prod-v1-20260908T195121Z-fccfd8e24292466b8d9417dc6439cc06"
ANALYSIS_CONTRACT_SHA256 = "8441efde6294cfef58a2593d949001ba9075963a064d03c4066987ef00521d5e"
METRIC_SPECIFICATION_SHA256 = "13bca81a00e784bb7d857eb71c189f844e687204761f94f3bc44f720bc1980bf"
METRIC_RECONCILIATION_SHA256 = "4c7096f5ddbbf9f3478c265d48dc185edb6411796f9a9dd00090973d7e3f1789"
PREDICTION_RECONCILIATION_SHA256 = "282a2bd77740d1267cdecff275a5c5598f4a9603f7ab9aa4177a0dc9233b3841"
EXPECTED_JSON_COUNTS = {
    "observed_regime_summaries_v1.json": 54,
    "language_summaries_v1.json": 540,
    "generator_summaries_v1.json": 1584,
    "primary_regime_bootstrap_cis_v1.json": 12,
    "classifier_paired_comparisons_v1.json": 6,
    "logo_seen_paired_comparisons_v1.json": 4,
    "cross_seen_paired_comparisons_v1.json": 4,
}
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_STATISTICS = 26


class AnalysisReconciliationError(RuntimeError):
    """A Stage-M2 output invariant failed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AnalysisReconciliationError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scientific_hash(value: Any) -> str:
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_payload(value: Mapping[str, Any]) -> None:
    payload = dict(value); claimed = payload.pop("payload_sha256", None)
    require(isinstance(claimed, str) and claimed == scientific_hash(payload), "Stage-M2 JSON payload hash mismatch")


def _nested_keys(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        return {str(key).lower() for key in value} | set().union(*(_nested_keys(child) for child in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_nested_keys(child) for child in value), set())
    return set()


def validate_provenance(provenance: Mapping[str, Any], expected_implementation_sha256: str) -> None:
    require(provenance.get("production_execution_id") == EXECUTION_ID, "Stage-M2 execution identity mismatch")
    require(provenance.get("analysis_contract_sha256") == ANALYSIS_CONTRACT_SHA256, "Stage-M2 analysis contract mismatch")
    require(provenance.get("metric_specification_sha256") == METRIC_SPECIFICATION_SHA256, "Stage-M2 metric specification mismatch")
    require(provenance.get("metric_reconciliation_sha256") == METRIC_RECONCILIATION_SHA256, "Stage-M2 metric reconciliation mismatch")
    require(provenance.get("prediction_reconciliation_sha256") == PREDICTION_RECONCILIATION_SHA256, "Stage-M2 prediction reconciliation mismatch")
    require(provenance.get("analysis_implementation_sha256") == expected_implementation_sha256, "Stage-M2 implementation mismatch")


def _finite_records(records: list[Mapping[str, Any]]) -> None:
    for record in records:
        for key, value in record.items():
            if key in {"value", "observed", "ci_lower", "ci_upper"}:
                require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value), f"nonfinite Stage-M2 output: {key}")


def reconcile_stage_m2_directory(output_root: Path, expected_implementation_sha256: str) -> dict[str, Any]:
    require(re.fullmatch(r"[0-9a-f]{64}", expected_implementation_sha256) is not None, "invalid expected implementation hash")
    expected_files = set(EXPECTED_JSON_COUNTS) | {"bootstrap_provenance_v1.json", "bootstrap_replicates_v1.npz"}
    observed_files = {path.name for path in output_root.iterdir() if path.is_file() and path.name != "analysis_reconciliation_v1.json"}
    require(observed_files == expected_files, f"wrong Stage-M2 artifact inventory: {sorted(observed_files ^ expected_files)}")
    artifact_manifest = []
    ci_by_id: dict[str, Mapping[str, Any]] = {}
    for filename, expected_count in EXPECTED_JSON_COUNTS.items():
        path = output_root / filename
        require((path.stat().st_mode & 0o777) == 0o444, f"mutable Stage-M2 artifact: {path}")
        value = json.loads(path.read_text(encoding="utf-8")); _validate_payload(value)
        require(value.get("status") == "COMPLETED", f"Stage-M2 artifact not completed: {path}")
        validate_provenance(value.get("provenance", {}), expected_implementation_sha256)
        records = value.get("records")
        require(isinstance(records, list) and len(records) == expected_count, f"wrong Stage-M2 record count: {path}")
        identities = [record.get("identity_sha256") for record in records]
        require(all(isinstance(item, str) and re.fullmatch(r"[0-9a-f]{64}", item) for item in identities), f"invalid Stage-M2 record identity: {path}")
        require(len(set(identities)) == len(identities), f"duplicate Stage-M2 record identity: {path}")
        _finite_records(records)
        forbidden = _nested_keys(value) & {"p_value", "p_values", "significant", "significance", "multiplicity_adjustment", "bonferroni", "fdr", "holm"}
        require(not forbidden, f"forbidden NHST/multiplicity output: {forbidden}")
        if filename.endswith("_cis_v1.json") or "paired_comparisons" in filename:
            for record in records:
                require(record["ci_lower"] <= record["ci_upper"], "reversed confidence interval")
                ci_by_id[record["identity_sha256"]] = record
        artifact_manifest.append({"path": filename, "sha256": sha256_file(path), "records": expected_count})
    replicate_path = output_root / "bootstrap_replicates_v1.npz"
    require((replicate_path.stat().st_mode & 0o777) == 0o444, "mutable bootstrap replicate artifact")
    with np.load(replicate_path, allow_pickle=False) as archive:
        require(set(archive.files) == {"replicates", "statistic_identity_sha256", "replicate_index"}, "wrong bootstrap NPZ schema")
        replicates = archive["replicates"]
        statistic_ids = [str(item) for item in archive["statistic_identity_sha256"]]
        replicate_index = archive["replicate_index"]
        require(replicates.shape == (BOOTSTRAP_STATISTICS, BOOTSTRAP_REPLICATES), "wrong bootstrap replicate matrix shape")
        require(np.isfinite(replicates).all(), "nonfinite bootstrap replicate")
        require(len(statistic_ids) == len(set(statistic_ids)) == BOOTSTRAP_STATISTICS, "invalid bootstrap statistic identities")
        require(np.array_equal(replicate_index, np.arange(BOOTSTRAP_REPLICATES)), "bootstrap replicate order mismatch")
        require(set(statistic_ids) == set(ci_by_id), "CI and replicate identities differ")
        for index, statistic_id in enumerate(statistic_ids):
            lower, upper = np.percentile(replicates[index], [2.5, 97.5], method="linear")
            record = ci_by_id[statistic_id]
            require(math.isclose(float(lower), record["ci_lower"], rel_tol=0.0, abs_tol=1e-12), "bootstrap lower endpoint mismatch")
            require(math.isclose(float(upper), record["ci_upper"], rel_tol=0.0, abs_tol=1e-12), "bootstrap upper endpoint mismatch")
    artifact_manifest.append({"path": replicate_path.name, "sha256": sha256_file(replicate_path), "statistics": BOOTSTRAP_STATISTICS, "replicates": BOOTSTRAP_REPLICATES})
    bootstrap_path = output_root / "bootstrap_provenance_v1.json"
    require((bootstrap_path.stat().st_mode & 0o777) == 0o444, "mutable bootstrap provenance")
    bootstrap = json.loads(bootstrap_path.read_text(encoding="utf-8")); _validate_payload(bootstrap)
    validate_provenance(bootstrap.get("provenance", {}), expected_implementation_sha256)
    require(bootstrap.get("configuration") == {
        "cluster": "target_id", "stratification": "language", "replicates": 10000,
        "seed": 12345, "rng": "numpy.random.Generator(numpy.random.PCG64(seed))",
        "confidence_level": 0.95, "interval_method": "percentile",
        "percentiles": [2.5, 97.5], "numpy_percentile_method": "linear",
        "common_resample": True,
    }, "bootstrap provenance configuration mismatch")
    require(bootstrap.get("replicate_artifact", {}).get("sha256") == sha256_file(replicate_path), "bootstrap provenance NPZ hash mismatch")
    require(bootstrap.get("replicate_artifact", {}).get("statistic_count") == 26, "bootstrap provenance statistic count mismatch")
    artifact_manifest.append({"path": bootstrap_path.name, "sha256": sha256_file(bootstrap_path)})
    return {
        "schema_version": "maideup_detector_stage_m2_reconciliation_v1",
        "status": "PASS",
        "artifacts": sorted(artifact_manifest, key=lambda item: item["path"]),
        "observed_regime_summary_records": 54,
        "language_summary_records": 540,
        "generator_summary_records": 1584,
        "primary_regime_ci_records": 12,
        "classifier_paired_records": 6,
        "logo_seen_paired_records": 4,
        "cross_seen_paired_records": 4,
        "bootstrap_statistics": 26,
        "bootstrap_replicates": 10000,
        "missing_artifacts": [],
        "invalid_artifacts": [],
        "duplicate_identities": [],
        "performance_interpreted": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--implementation-sha256", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = reconcile_stage_m2_directory(args.output_root, args.implementation_sha256)
    print(json.dumps({key: result[key] for key in (
        "status", "observed_regime_summary_records", "language_summary_records",
        "generator_summary_records", "primary_regime_ci_records",
        "classifier_paired_records", "logo_seen_paired_records",
        "cross_seen_paired_records", "bootstrap_statistics", "bootstrap_replicates",
    )}, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
