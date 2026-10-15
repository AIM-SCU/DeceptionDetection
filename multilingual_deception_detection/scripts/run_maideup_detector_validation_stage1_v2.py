#!/usr/bin/env python3
"""Run one immutable Stage-1 lowercase-validation cell under protocol v2.

The runner reads only train and validation artifacts, fits one train-only
TF-IDF vocabulary and one logistic-regression model at C=1, and emits a local
bundle for independent validation and atomic promotion by the contract.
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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import scipy
import sklearn
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from diagnose_maideup_feature_cap_v1 import make_vectorizer
from maideup_detector_protocol_v2 import (
    LABELS,
    LOGISTIC_REGRESSION_CONFIG,
    VECTORIZER_CONFIG,
    detector_text,
    iter_jsonl,
    population_hash,
    scientific_hash,
    sha256_file,
    validate_fit_convergence,
    validate_input_hashes,
)
from maideup_detector_validation_stage1_contract_v2 import (
    FAILURE_SCHEMA_VERSION,
    SCHEMA_VERSION,
    SCIENTIFIC_METRICS,
    ExpectedHashes,
    compute_validation_metrics,
    expected_static_identity,
    generated_ranking_scores,
    release_split_artifact,
    result_payload_sha256,
    stage1_cell,
    write_json_exclusive,
)


ROOT = Path(__file__).resolve().parents[1]
RELEASE_MANIFEST = ROOT / "data/releases/maideup_multigen_v2_final_v1/maideup_multigen_v2_final_release_manifest_v1.json"
ELIGIBILITY_OVERLAY = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_eligibility_overlay_v1.jsonl"
MATCHED_POPULATION = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_matched_population_v1.jsonl"
PROTOCOL_CONFIG = ROOT / "configs/maideup_detector_validation_protocol_v2.json"
PROTOCOL_MODULE = ROOT / "scripts/maideup_detector_protocol_v2.py"
RUNNER = Path(__file__).resolve()
RESULT_CONTRACT = ROOT / "scripts/maideup_detector_validation_stage1_contract_v2.py"
SLURM_WRAPPER = ROOT / "slurm/run_maideup_detector_validation_stage1_v2.sbatch"


def load_train_validation_targets(path: Path, language: str) -> dict[str, set[str]]:
    targets = {"train": set(), "validation": set()}
    seen: set[str] = set()
    for row in iter_jsonl(path):
        target = str(row["target_id"])
        if target in seen:
            raise RuntimeError(f"duplicate matched target: {target}")
        seen.add(target)
        split = str(row["original_split"])
        if row["language"] == language and split in targets:
            targets[split].add(target)
    if not targets["train"] or not targets["validation"] or targets["train"] & targets["validation"]:
        raise RuntimeError(f"invalid train/validation target partition: {language}")
    return targets


def load_train_validation_rows(
    split_paths: Mapping[str, Path],
    language: str,
    backend: str,
    targets: Mapping[str, set[str]],
) -> dict[str, dict[str, list[Any]]]:
    data = {
        split: {"texts": [], "labels": [], "record_ids": [], "target_ids": []}
        for split in ("train", "validation")
    }
    sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    for split in ("train", "validation"):
        for row in iter_jsonl(split_paths[split]):
            if row.get("original_split") != split:
                raise RuntimeError(f"wrong row split in Stage-1 input: {split_paths[split]}")
            if row.get("language") != language:
                continue
            target = str(row["target_id"])
            if target not in targets[split]:
                continue
            source = "human" if row.get("backend") is None else str(row["backend"])
            if source not in {"human", backend}:
                raise RuntimeError(f"unexpected source in split file: {source}")
            key = (split, target)
            if source in sources[key]:
                raise RuntimeError(f"duplicate source row: {split}/{target}/{source}")
            sources[key].add(source)
            label_name = str(row["detector_label"])
            if label_name not in LABELS:
                raise RuntimeError(f"invalid label: {label_name}")
            data[split]["texts"].append(detector_text(row, "unmasked_primary"))
            data[split]["labels"].append(LABELS[label_name])
            data[split]["record_ids"].append(str(row["record_id"]))
            data[split]["target_ids"].append(target)
    for split in data:
        for target in targets[split]:
            if sources[(split, target)] != {"human", backend}:
                raise RuntimeError(f"incomplete matched source population: {split}/{target}")
        if len(data[split]["texts"]) != 2 * len(targets[split]):
            raise RuntimeError(f"wrong row count: {split}")
    return data


def _artifact(path: Path) -> dict[str, Any]:
    return {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}


def _peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _validate_protocol(protocol: Mapping[str, Any], hashes: ExpectedHashes) -> None:
    if protocol.get("schema_version") != "maideup_detector_validation_protocol_v2":
        raise RuntimeError("unexpected validation protocol schema")
    if protocol["scientific_inputs"]["target_population_sha256"] != hashes.scientific_population_sha256:
        raise RuntimeError("scientific population hash mismatch")
    staged = protocol["staged_design"]
    expected_counts = {
        "tfidf_fits": 160,
        "unique_logistic_regression_fits": 480,
        "linear_svc_fits": 240,
        "total_classifier_fits": 720,
    }
    if any(staged.get(key) != value for key, value in expected_counts.items()):
        raise RuntimeError("unexpected staged fit-count contract")
    if staged["stage1"].get("cells") != 160 or staged["stage1"].get("C") != 1.0:
        raise RuntimeError("unexpected Stage-1 grid")
    if protocol["validation_metrics"].get("ordered") != list(SCIENTIFIC_METRICS):
        raise RuntimeError("unexpected validation metric schema")
    if protocol["validation_metrics"].get("primary_selection") != ["f1_generated", "balanced_accuracy"]:
        raise RuntimeError("unexpected primary selection metrics")
    if protocol["feature_cap"] != {
        "max_features": 200000,
        "status": "FROZEN_VALIDATED_NON_BINDING_GLOBAL_CEILING",
        "authoritative_execution_protocol_sha256": "2901f33d77cc162d0286ddd3f76dfe2d99d47d25a93c683023620cb5fcd76534",
        "reconciliation_sha256": "6026ad6667393492a95ebb8ca4a3b69dba420245d406f477da9169b35798ff86",
    }:
        raise RuntimeError("feature-cap authority changed")
    firewall = protocol["test_firewall"]
    if any(firewall[key] is not False for key in (
        "test_review_text_loaded", "test_labels_loaded", "test_transformed", "test_predictions", "test_metrics"
    )):
        raise RuntimeError("test firewall is not closed")


def run_stage1(
    task_index: int,
    bundle_dir: Path,
    hashes: ExpectedHashes,
    release_manifest: Path,
    protocol_config: Path,
    eligibility_overlay: Path,
    matched_population: Path,
    output_root: Path,
    slurm_job_id: str,
    slurm_array_job_id: str,
    slurm_array_task_id: str,
) -> dict[str, Any]:
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    language, backend, lowercase = stage1_cell(task_index)
    validate_input_hashes(
        release_manifest,
        eligibility_overlay,
        matched_population,
        hashes.release_manifest_sha256,
        hashes.eligibility_overlay_sha256,
        hashes.matched_population_sha256,
    )
    for path, expected in (
        (protocol_config, hashes.protocol_config_sha256),
        (PROTOCOL_MODULE, hashes.protocol_module_sha256),
        (RUNNER, hashes.validation_runner_sha256),
        (RESULT_CONTRACT, hashes.result_contract_sha256),
        (SLURM_WRAPPER, hashes.slurm_wrapper_sha256),
    ):
        if sha256_file(path) != expected:
            raise RuntimeError(f"implementation/config hash mismatch: {path}")
    _validate_protocol(json.loads(protocol_config.read_text(encoding="utf-8")), hashes)
    split_artifacts = {
        split: release_split_artifact(release_manifest, backend, split)
        for split in ("train", "validation")
    }
    split_paths = {split: value[0] for split, value in split_artifacts.items()}
    split_hashes = {split: value[1] for split, value in split_artifacts.items()}
    targets = load_train_validation_targets(matched_population, language)
    rows = load_train_validation_rows(split_paths, language, backend, targets)
    y_train = np.asarray(rows["train"]["labels"], dtype=np.int8)
    y_validation = np.asarray(rows["validation"]["labels"], dtype=np.int8)
    if (
        set(np.unique(y_train)) != {0, 1}
        or set(np.unique(y_validation)) != {0, 1}
        or np.count_nonzero(y_train == 0) != np.count_nonzero(y_train == 1)
        or np.count_nonzero(y_validation == 0) != np.count_nonzero(y_validation == 1)
    ):
        raise RuntimeError("balanced HUMAN=0 and GENERATED=1 populations are required")
    vectorizer_configuration = dict(VECTORIZER_CONFIG)
    vectorizer_configuration["lowercase"] = lowercase
    vectorizer = make_vectorizer(int(VECTORIZER_CONFIG["max_features"]), lowercase=lowercase)
    train_matrix = vectorizer.fit_transform(rows["train"]["texts"]).tocsr()
    validation_matrix = vectorizer.transform(rows["validation"]["texts"]).tocsr()
    classifier_configuration = dict(LOGISTIC_REGRESSION_CONFIG)
    estimator_metadata = {"decision_rule", "threshold", "C_status"}
    model = LogisticRegression(**{
        key: value for key, value in classifier_configuration.items() if key not in estimator_metadata
    })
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
    validate_fit_convergence(n_iter, int(classifier_configuration["max_iter"]), warning_records)
    ranking_scores = generated_ranking_scores(model, validation_matrix)
    predicted = (ranking_scores >= float(classifier_configuration["threshold"])).astype(np.int8)
    metrics, counts = compute_validation_metrics(y_validation, predicted, ranking_scores)
    bundle_dir.mkdir(parents=True, exist_ok=False)
    sparse.save_npz(bundle_dir / "train_tfidf.npz", train_matrix, compressed=True)
    sparse.save_npz(bundle_dir / "validation_tfidf.npz", validation_matrix, compressed=True)
    np.save(bundle_dir / "train_labels.npy", y_train, allow_pickle=False)
    np.save(bundle_dir / "validation_labels.npy", y_validation, allow_pickle=False)
    np.save(bundle_dir / "validation_predictions.npy", predicted, allow_pickle=False)
    np.save(bundle_dir / "validation_generated_scores.npy", ranking_scores, allow_pickle=False)
    vocabulary = {
        "canonical_form": "sorted_feature_index_pairs_v1",
        "vocabulary": sorted((feature, int(index)) for feature, index in vectorizer.vocabulary_.items()),
    }
    write_json_exclusive(bundle_dir / "vocabulary.json", vocabulary)
    identity = {
        **expected_static_identity(task_index, hashes),
        "backend_train_split_sha256": split_hashes["train"],
        "backend_validation_split_sha256": split_hashes["validation"],
        "vectorizer_configuration_sha256": scientific_hash(vectorizer_configuration),
        "classifier_configuration_sha256": scientific_hash(classifier_configuration),
        "training_population_sha256": population_hash(targets["train"]),
        "validation_population_sha256": population_hash(targets["validation"]),
        "vocabulary_sha256": scientific_hash(vocabulary),
        "training_record_identity_sha256": scientific_hash({"record_ids": rows["train"]["record_ids"]}),
        "validation_record_identity_sha256": scientific_hash({"record_ids": rows["validation"]["record_ids"]}),
    }
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "identity": identity,
        "identity_sha256": scientific_hash(identity),
        "population": {
            "train_targets": len(targets["train"]),
            "validation_targets": len(targets["validation"]),
            "train_rows": len(y_train),
            "validation_rows": len(y_validation),
        },
        "vectorizer_configuration": vectorizer_configuration,
        "feature_count": int(train_matrix.shape[1]),
        "classifier_configuration": classifier_configuration,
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
            _artifact(bundle_dir / name)
            for name in (
                "train_tfidf.npz", "validation_tfidf.npz", "train_labels.npy", "validation_labels.npy",
                "validation_predictions.npy", "validation_generated_scores.npy", "vocabulary.json",
            )
        ],
        "execution": {
            "output_root": str(output_root),
            "started_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_seconds": time.monotonic() - started,
            "peak_rss_bytes": _peak_rss_bytes(),
            "slurm_job_id": slurm_job_id,
            "slurm_array_job_id": slurm_array_job_id,
            "slurm_array_task_id": slurm_array_task_id,
            "software_versions": _versions(),
            "numerical_thread_configuration": {
                name: os.environ.get(name)
                for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
            },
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
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--failure-output", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--release-manifest", type=Path, default=RELEASE_MANIFEST)
    parser.add_argument("--protocol-config", type=Path, default=PROTOCOL_CONFIG)
    parser.add_argument("--eligibility-overlay", type=Path, default=ELIGIBILITY_OVERLAY)
    parser.add_argument("--matched-population", type=Path, default=MATCHED_POPULATION)
    for name in ExpectedHashes.__dataclass_fields__:
        parser.add_argument(f"--expected-{name.replace('_', '-')}", required=True)
    parser.add_argument("--slurm-job-id", default="")
    parser.add_argument("--slurm-array-job-id", default="")
    parser.add_argument("--slurm-array-task-id", default="")
    parser.add_argument("--describe-task", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    language, backend, lowercase = stage1_cell(args.task_index)
    if args.describe_task:
        print(json.dumps({
            "task_index": args.task_index,
            "language": language,
            "source_generator": backend,
            "lowercase": lowercase,
        }, sort_keys=True))
        return 0
    if args.bundle_dir is None or args.failure_output is None:
        raise RuntimeError("--bundle-dir and --failure-output are required for execution")
    hashes = ExpectedHashes(**{
        name: getattr(args, f"expected_{name}") for name in ExpectedHashes.__dataclass_fields__
    })
    try:
        result = run_stage1(
            args.task_index,
            args.bundle_dir,
            hashes,
            args.release_manifest,
            args.protocol_config,
            args.eligibility_overlay,
            args.matched_population,
            args.output_root,
            args.slurm_job_id,
            args.slurm_array_job_id,
            args.slurm_array_task_id,
        )
    except Exception as exc:
        failure = {
            "schema_version": FAILURE_SCHEMA_VERSION,
            "status": "failed",
            "array_index": args.task_index,
            "language": language,
            "source_generator": backend,
            "lowercase": lowercase,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "traceback_text": traceback.format_exc()[-32768:],
            "scientific_and_implementation_hashes": hashes.as_dict(),
            "execution": {
                "output_root": str(args.output_root),
                "slurm_job_id": args.slurm_job_id,
                "slurm_array_job_id": args.slurm_array_job_id,
                "slurm_array_task_id": args.slurm_array_task_id,
            },
        }
        write_json_exclusive(args.failure_output, failure)
        print(json.dumps({"status": "failed", "failure_output": str(args.failure_output), "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps({"status": result["status"], "identity_sha256": result["identity_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
