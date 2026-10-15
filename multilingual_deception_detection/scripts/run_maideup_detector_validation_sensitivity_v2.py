#!/usr/bin/env python3
"""Prepared-only runner for Stage-2 LR-C and Stage-3 LinearSVC sensitivity.

Execution melt-locks unless an explicit lowercase freeze exists. It loads the
selected immutable Stage-1 TF-IDF cache and never opens a test artifact.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from maideup_detector_protocol_v2 import scientific_hash, sha256_file, validate_fit_convergence
from maideup_detector_validation_stage1_contract_v2 import (
    compute_validation_metrics,
    expected_population_provenance,
    load_completed_result,
    result_payload_sha256,
    write_json_exclusive,
)
from maideup_detector_validation_sensitivity_contract_v2 import (
    RESULT_SCHEMA_VERSION,
    SensitivityHashes,
    expected_identity,
    load_explicit_lr_c_freeze,
    load_explicit_lowercase_freeze,
    selected_stage1_index,
    sensitivity_cell,
    sensitivity_configuration,
)


ROOT = Path(__file__).resolve().parents[1]
RUNNER = Path(__file__).resolve()
CONTRACT = ROOT / "scripts/maideup_detector_validation_sensitivity_contract_v2.py"
STAGE1_CONTRACT = ROOT / "scripts/maideup_detector_validation_stage1_contract_v2.py"
STAGE1_RUNNER = ROOT / "scripts/run_maideup_detector_validation_stage1_v2.py"
PROTOCOL_MODULE = ROOT / "scripts/maideup_detector_protocol_v2.py"
STAGE_WRAPPERS = {
    2: ROOT / "slurm/run_maideup_detector_validation_stage2_lr_c_v2.sbatch",
    3: ROOT / "slurm/run_maideup_detector_validation_stage3_linearsvc_c_v2.sbatch",
}


def _artifact(path: Path) -> dict[str, Any]:
    return {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}


def _peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def _validate_implementation_hashes(stage: int, hashes: SensitivityHashes, protocol: Path) -> None:
    pairs = (
        (protocol, hashes.protocol_config_sha256),
        (PROTOCOL_MODULE, hashes.protocol_module_sha256),
        (STAGE1_RUNNER, hashes.stage1_runner_sha256),
        (STAGE1_CONTRACT, hashes.stage1_contract_sha256),
        (RUNNER, hashes.sensitivity_runner_sha256),
        (CONTRACT, hashes.sensitivity_contract_sha256),
        (STAGE_WRAPPERS[stage], hashes.slurm_wrapper_sha256),
    )
    for path, expected in pairs:
        if sha256_file(path) != expected:
            raise RuntimeError(f"implementation/config hash mismatch: {path}")


def run_sensitivity(
    stage: int,
    task_index: int,
    bundle_dir: Path,
    stage1_root: Path,
    freeze_path: Path,
    lr_c_freeze_path: Path | None,
    protocol_path: Path,
    release_manifest: Path,
    eligibility_overlay: Path,
    matched_population: Path,
    hashes: SensitivityHashes,
    slurm_job_id: str,
    slurm_array_job_id: str,
    slurm_array_task_id: str,
) -> dict[str, Any]:
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    _validate_implementation_hashes(stage, hashes, protocol_path)
    for path, expected in (
        (release_manifest, hashes.release_manifest_sha256),
        (eligibility_overlay, hashes.eligibility_overlay_sha256),
        (matched_population, hashes.matched_population_sha256),
    ):
        if sha256_file(path) != expected:
            raise RuntimeError(f"scientific input hash mismatch: {path}")
    freeze = load_explicit_lowercase_freeze(freeze_path, hashes.protocol_config_sha256)
    lr_c_freeze = None
    if stage == 3:
        if lr_c_freeze_path is None:
            raise RuntimeError("Stage-3 requires explicit LR C freeze")
        lr_c_freeze = load_explicit_lr_c_freeze(
            lr_c_freeze_path, hashes.protocol_config_sha256, sha256_file(freeze_path),
            freeze["freeze_payload_sha256"],
        )
    language, backend, classifier, c_value = sensitivity_cell(stage, task_index)
    source_index = selected_stage1_index(stage, task_index, freeze["selected_lowercase"])
    source_bundle = stage1_root / f"cell_{source_index:03d}"
    source = load_completed_result(
        source_bundle,
        source_index,
        hashes.stage1(),
        expected_population_provenance(release_manifest, matched_population, language, backend),
    )
    train_matrix = sparse.load_npz(source_bundle / "train_tfidf.npz")
    validation_matrix = sparse.load_npz(source_bundle / "validation_tfidf.npz")
    y_train = np.load(source_bundle / "train_labels.npy", allow_pickle=False)
    y_validation = np.load(source_bundle / "validation_labels.npy", allow_pickle=False)
    configuration = sensitivity_configuration(stage, c_value)
    metadata = {
        "classifier", "decision_rule", "threshold", "generated_boundary",
        "probability_calibration", "C_status", "sample_weight",
    }
    estimator_arguments = {key: value for key, value in configuration.items() if key not in metadata}
    model = LogisticRegression(**estimator_arguments) if stage == 2 else LinearSVC(**estimator_arguments)
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        fit_started = time.monotonic()
        model.fit(train_matrix, y_train)
        fit_seconds = time.monotonic() - fit_started
    warning_records = [
        {"warning_class": f"{item.category.__module__}.{item.category.__name__}", "warning_text": str(item.message)}
        for item in observed
    ]
    n_iter = [int(value) for value in np.atleast_1d(model.n_iter_)]
    validate_fit_convergence(n_iter, int(configuration["max_iter"]), warning_records)
    if stage == 2:
        classes = [int(value) for value in model.classes_]
        ranking_scores = np.asarray(model.predict_proba(validation_matrix)[:, classes.index(1)], dtype=float)
        predicted = (ranking_scores >= float(configuration["threshold"])).astype(np.int8)
    else:
        ranking_scores = np.asarray(model.decision_function(validation_matrix), dtype=float)
        predicted = (ranking_scores >= float(configuration["threshold"])).astype(np.int8)
    metrics, counts = compute_validation_metrics(y_validation, predicted, ranking_scores)
    bundle_dir.mkdir(parents=True, exist_ok=False)
    np.save(bundle_dir / "validation_predictions.npy", predicted, allow_pickle=False)
    np.save(bundle_dir / "validation_generated_scores.npy", ranking_scores, allow_pickle=False)
    execution_identity = {
        "slurm_job_id": slurm_job_id,
        "slurm_array_job_id": slurm_array_job_id,
        "slurm_array_task_id": slurm_array_task_id,
        "started_at_utc": started_at,
    }
    identity = expected_identity(
        stage,
        task_index,
        freeze,
        sha256_file(freeze_path),
        source,
        scientific_hash(configuration),
        scientific_hash(execution_identity),
        hashes,
        lr_c_freeze,
        sha256_file(lr_c_freeze_path) if lr_c_freeze_path is not None else None,
    )
    representation_reuse = {
        "stage1_bundle": source_bundle.name,
        "stage1_identity_sha256": source["identity_sha256"],
        "stage1_result_payload_sha256": source["result_payload_sha256"],
        "source_lowercase": True,
        "tfidf_refit": False,
        "vocabulary_recreated": False,
        "source_cache_artifacts": [
            item for item in source["cache_artifacts"]
            if item["path"] in {
                "train_tfidf.npz", "validation_tfidf.npz", "train_labels.npy",
                "validation_labels.npy", "vocabulary.json",
            }
        ],
    }
    result: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": "completed",
        "identity": identity,
        "identity_sha256": scientific_hash(identity),
        "classifier_configuration": configuration,
        "representation_reuse": representation_reuse,
        "execution_identity": execution_identity,
        "fit_provenance": {
            "fit_status": "converged",
            "convergence_state": "valid",
            "n_iter_": n_iter,
            "warnings": warning_records,
            "fit_time_seconds": fit_seconds,
        },
        "validation_metrics": metrics,
        "confusion_matrix_counts": counts,
        "cache_artifacts": [
            _artifact(bundle_dir / "validation_predictions.npy"),
            _artifact(bundle_dir / "validation_generated_scores.npy"),
        ],
        "execution": {
            **execution_identity,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_seconds": time.monotonic() - started,
            "peak_rss_bytes": _peak_rss_bytes(),
            "test_text_loaded": False,
            "test_labels_loaded": False,
            "test_features_calculated": False,
            "test_predictions_created": False,
            "test_metrics_computed": False,
        },
        "valid_for_aggregation": True,
        "result_payload_sha256": "",
    }
    result["result_payload_sha256"] = result_payload_sha256(result)
    write_json_exclusive(bundle_dir / "result.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(2, 3), required=True)
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--failure-output", type=Path, required=True)
    parser.add_argument("--stage1-root", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--lr-c-freeze", type=Path)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--release-manifest", type=Path, required=True)
    parser.add_argument("--eligibility-overlay", type=Path, required=True)
    parser.add_argument("--matched-population", type=Path, required=True)
    parser.add_argument("--slurm-job-id", default="")
    parser.add_argument("--slurm-array-job-id", default="")
    parser.add_argument("--slurm-array-task-id", default="")
    for name in SensitivityHashes.__dataclass_fields__:
        parser.add_argument(f"--expected-{name.replace('_', '-')}", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    hashes = SensitivityHashes(**{
        name: getattr(args, f"expected_{name}") for name in SensitivityHashes.__dataclass_fields__
    })
    try:
        result = run_sensitivity(
            args.stage, args.task_index, args.bundle_dir, args.stage1_root, args.freeze, args.lr_c_freeze,
            args.protocol, args.release_manifest, args.eligibility_overlay, args.matched_population, hashes,
            args.slurm_job_id, args.slurm_array_job_id, args.slurm_array_task_id,
        )
    except Exception as exc:
        write_json_exclusive(args.failure_output, {
            "schema_version": "maideup_detector_validation_sensitivity_failure_v2",
            "status": "failed",
            "stage": args.stage,
            "array_index": args.task_index,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "traceback_text": traceback.format_exc()[-32768:],
            "hashes": hashes.as_dict(),
        })
        return 1
    print(json.dumps({"status": "completed", "identity_sha256": result["identity_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
