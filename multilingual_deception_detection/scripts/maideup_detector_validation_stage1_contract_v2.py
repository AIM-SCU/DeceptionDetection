#!/usr/bin/env python3
"""Versioned Stage-1 validation contract for the expanded metric schema.

This module never fits TF-IDF or a classifier. It validates immutable bundles,
reconciles the 160-cell lowercase grid, and builds a review-only aggregate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from maideup_detector_protocol_v2 import (
    BACKENDS,
    LANGUAGES,
    LABELS,
    LOGISTIC_REGRESSION_CONFIG,
    VECTORIZER_CONFIG,
    iter_jsonl,
    population_hash,
    scientific_hash,
    sha256_file,
)


SCHEMA_VERSION = "maideup_detector_validation_stage1_result_v2"
FAILURE_SCHEMA_VERSION = "maideup_detector_validation_stage1_failure_v2"
RECONCILIATION_SCHEMA_VERSION = "maideup_detector_validation_stage1_reconciliation_v2"
AGGREGATE_SCHEMA_VERSION = "maideup_detector_lowercase_review_v2"
SCIENTIFIC_METRICS = (
    "f1_generated",
    "balanced_accuracy",
    "accuracy",
    "macro_f1",
    "roc_auc",
    "average_precision",
    "precision_generated",
    "recall_generated",
    "predicted_generated_rate",
)
CONFUSION_COUNTS = ("TP", "FP", "TN", "FN")
BALANCED_ACCURACY_TOLERANCE = 1e-12


class ValidationContractError(RuntimeError):
    """Raised when a Stage-1 v2 artifact violates its frozen contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationContractError(message)


def _sha(value: Any, name: str) -> None:
    require(isinstance(value, str) and len(value) == 64, f"{name} must be SHA-256")
    require(all(character in "0123456789abcdef" for character in value), f"{name} must be lowercase hex")


def stage1_cell(task_index: int) -> tuple[str, str, bool]:
    require(isinstance(task_index, int) and not isinstance(task_index, bool), "task index must be an integer")
    require(0 <= task_index < 160, "Stage-1 task index must be in [0, 159]")
    base = task_index % 80
    return LANGUAGES[base // len(BACKENDS)], BACKENDS[base % len(BACKENDS)], task_index < 80


def compute_validation_metrics(
    y_true: Sequence[int], predicted: Sequence[int], generated_ranking_score: Sequence[float]
) -> tuple[dict[str, float], dict[str, int]]:
    truth = np.asarray(y_true)
    labels = np.asarray(predicted)
    scores = np.asarray(generated_ranking_score, dtype=float)
    require(truth.ndim == labels.ndim == scores.ndim == 1, "metric arrays must be one-dimensional")
    require(len(truth) == len(labels) == len(scores) and len(truth) > 0, "metric array length mismatch")
    require(set(np.unique(truth)) == {0, 1}, "validation truth must contain both classes")
    require(set(np.unique(labels)).issubset({0, 1}), "predictions must be binary")
    require(int(np.count_nonzero(truth == 0)) == int(np.count_nonzero(truth == 1)), "validation classes must be balanced")
    require(np.isfinite(scores).all(), "ranking scores must be finite")
    tn, fp, fn, tp = confusion_matrix(truth, labels, labels=[0, 1]).ravel()
    metrics = {
        "f1_generated": float(f1_score(truth, labels, pos_label=LABELS["GENERATED"], zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, labels)),
        "accuracy": float(accuracy_score(truth, labels)),
        "macro_f1": float(f1_score(truth, labels, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, scores)),
        "average_precision": float(average_precision_score(truth, scores)),
        "precision_generated": float(precision_score(truth, labels, pos_label=1, zero_division=0)),
        "recall_generated": float(recall_score(truth, labels, pos_label=1, zero_division=0)),
        "predicted_generated_rate": float(np.mean(labels == 1)),
    }
    require(
        math.isclose(metrics["balanced_accuracy"], metrics["accuracy"], abs_tol=BALANCED_ACCURACY_TOLERANCE),
        "balanced validation classes require balanced_accuracy == accuracy",
    )
    return metrics, {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


def generated_ranking_scores(fitted_model: Any, matrix: Any) -> np.ndarray:
    classes = [int(value) for value in fitted_model.classes_]
    require(classes == [LABELS["HUMAN"], LABELS["GENERATED"]], "unexpected classifier class order")
    probabilities = np.asarray(fitted_model.predict_proba(matrix), dtype=float)
    require(probabilities.ndim == 2 and probabilities.shape[1] == 2, "invalid probability output")
    scores = probabilities[:, classes.index(LABELS["GENERATED"])]
    require(np.isfinite(scores).all(), "non-finite generated ranking score")
    return scores


def release_split_artifact(release_manifest: Path, backend: str, split: str) -> tuple[Path, str]:
    require(split in {"train", "validation"}, "Stage 1 permits train/validation split artifacts only")
    manifest = json.loads(release_manifest.read_text(encoding="utf-8"))
    relative = f"benchmarks/per_backend_splits/{backend}_{split}_benchmark_clean_v1.jsonl"
    matches = [item for item in manifest["release_artifacts"] if item["path"] == relative]
    require(len(matches) == 1, f"release split artifact is not unique: {backend}/{split}")
    path = release_manifest.parent / relative
    expected = str(matches[0]["sha256"])
    require(sha256_file(path) == expected, f"release split artifact hash mismatch: {backend}/{split}")
    return path, expected


def expected_population_provenance(
    release_manifest: Path,
    matched_population: Path,
    language: str,
    backend: str,
) -> dict[str, Any]:
    targets = {"train": set(), "validation": set()}
    seen_targets: set[str] = set()
    for row in iter_jsonl(matched_population):
        target = str(row["target_id"])
        require(target not in seen_targets, f"duplicate matched target: {target}")
        seen_targets.add(target)
        split = str(row["original_split"])
        if row["language"] == language and split in targets:
            targets[split].add(target)
    require(targets["train"] and targets["validation"], f"empty matched population: {language}")
    require(not targets["train"] & targets["validation"], "train/validation target overlap")
    record_ids: dict[str, list[str]] = {"train": [], "validation": []}
    labels: dict[str, list[int]] = {"train": [], "validation": []}
    split_hashes: dict[str, str] = {}
    for split in ("train", "validation"):
        path, split_hashes[split] = release_split_artifact(release_manifest, backend, split)
        sources: dict[str, set[str]] = {}
        for row in iter_jsonl(path):
            require(row["original_split"] == split, f"wrong row split in {path}")
            if row["language"] != language or str(row["target_id"]) not in targets[split]:
                continue
            target = str(row["target_id"])
            source = "human" if row.get("backend") is None else str(row["backend"])
            require(source in {"human", backend}, f"wrong source in {path}")
            require(source not in sources.setdefault(target, set()), f"duplicate source: {target}/{source}")
            sources[target].add(source)
            record_ids[split].append(str(row["record_id"]))
            labels[split].append(LABELS[str(row["detector_label"])])
        require(all(sources.get(target) == {"human", backend} for target in targets[split]), f"incomplete population: {language}/{backend}/{split}")
        require(len(record_ids[split]) == 2 * len(targets[split]), f"wrong population rows: {split}")
    return {
        "backend_train_split_sha256": split_hashes["train"],
        "backend_validation_split_sha256": split_hashes["validation"],
        "training_population_sha256": population_hash(targets["train"]),
        "validation_population_sha256": population_hash(targets["validation"]),
        "training_record_identity_sha256": scientific_hash({"record_ids": record_ids["train"]}),
        "validation_record_identity_sha256": scientific_hash({"record_ids": record_ids["validation"]}),
        "train_targets": len(targets["train"]),
        "validation_targets": len(targets["validation"]),
        "train_rows": len(record_ids["train"]),
        "validation_rows": len(record_ids["validation"]),
        "train_labels": labels["train"],
        "validation_labels": labels["validation"],
    }


def write_json_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=False, indent=2) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


@dataclass(frozen=True)
class ExpectedHashes:
    release_manifest_sha256: str
    protocol_config_sha256: str
    eligibility_overlay_sha256: str
    matched_population_sha256: str
    scientific_population_sha256: str
    protocol_module_sha256: str
    validation_runner_sha256: str
    result_contract_sha256: str
    slurm_wrapper_sha256: str

    def as_dict(self) -> dict[str, str]:
        return dict(self.__dict__)


def expected_static_identity(task_index: int, hashes: ExpectedHashes) -> dict[str, Any]:
    language, source, lowercase = stage1_cell(task_index)
    return {
        "stage": "global_lowercase_selection_lr_C_1_v2",
        "array_index": task_index,
        "language": language,
        "source_generator": source,
        "representation": "unmasked_primary",
        "lowercase": lowercase,
        "classifier": "logistic_regression",
        "C": 1.0,
        "seed": 12345,
        "split": "validation",
        **hashes.as_dict(),
    }


def result_payload_sha256(result: Mapping[str, Any]) -> str:
    payload = dict(result)
    payload.pop("result_payload_sha256", None)
    return scientific_hash(payload)


def _validate_metrics(metrics: Any, counts: Any) -> None:
    require(isinstance(metrics, dict) and tuple(metrics) == SCIENTIFIC_METRICS, "wrong validation metric schema")
    require(all(isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1 for value in metrics.values()), "invalid validation metric")
    require(math.isclose(metrics["balanced_accuracy"], metrics["accuracy"], abs_tol=BALANCED_ACCURACY_TOLERANCE), "balanced_accuracy/accuracy mismatch")
    require(isinstance(counts, dict) and tuple(counts) == CONFUSION_COUNTS, "wrong confusion count schema")
    require(all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in counts.values()), "invalid confusion count")


def validate_completed_result(
    result: Any,
    task_index: int,
    hashes: ExpectedHashes,
    bundle_dir: Path,
    expected_population: Mapping[str, Any],
) -> dict[str, Any]:
    require(isinstance(result, dict), "result must be an object")
    required = {
        "schema_version", "status", "identity", "identity_sha256", "population",
        "vectorizer_configuration", "feature_count", "classifier_configuration", "fit_provenance",
        "validation_metrics", "confusion_matrix_counts", "cache_artifacts", "execution",
        "valid_for_aggregation", "result_payload_sha256",
    }
    require(set(result) == required, "wrong result fields")
    require(result["schema_version"] == SCHEMA_VERSION and result["status"] == "completed", "wrong result schema/status")
    identity = result["identity"]
    static = expected_static_identity(task_index, hashes)
    require(isinstance(identity, dict), "identity must be an object")
    require(all(identity.get(key) == value for key, value in static.items()), "static/scientific identity mismatch")
    dynamic_hashes = (
        "backend_train_split_sha256", "backend_validation_split_sha256",
        "vectorizer_configuration_sha256", "classifier_configuration_sha256",
        "training_population_sha256", "validation_population_sha256", "vocabulary_sha256",
        "training_record_identity_sha256", "validation_record_identity_sha256",
    )
    for key in dynamic_hashes:
        _sha(identity.get(key), key)
    require(result["identity_sha256"] == scientific_hash(identity), "identity hash mismatch")
    vectorizer = dict(VECTORIZER_CONFIG)
    vectorizer["lowercase"] = stage1_cell(task_index)[2]
    require(result["vectorizer_configuration"] == vectorizer, "vectorizer configuration mismatch")
    require(identity["vectorizer_configuration_sha256"] == scientific_hash(vectorizer), "vectorizer configuration hash mismatch")
    require(result["classifier_configuration"] == LOGISTIC_REGRESSION_CONFIG, "LR configuration mismatch")
    require(identity["classifier_configuration_sha256"] == scientific_hash(LOGISTIC_REGRESSION_CONFIG), "LR configuration hash mismatch")
    for key in (
        "backend_train_split_sha256", "backend_validation_split_sha256", "training_population_sha256",
        "validation_population_sha256", "training_record_identity_sha256", "validation_record_identity_sha256",
    ):
        require(identity[key] == expected_population[key], f"population identity mismatch: {key}")
    population = result["population"]
    require(population == {key: expected_population[key] for key in ("train_targets", "validation_targets", "train_rows", "validation_rows")}, "population count mismatch")
    require(population["train_rows"] == 2 * population["train_targets"], "unbalanced train population")
    require(population["validation_rows"] == 2 * population["validation_targets"], "unbalanced validation population")
    fit = result["fit_provenance"]
    require(isinstance(fit, dict) and fit.get("fit_status") == "converged" and fit.get("convergence_state") == "valid", "invalid convergence state")
    iterations = fit.get("n_iter_")
    require(isinstance(iterations, list) and iterations and all(isinstance(value, int) for value in iterations), "missing n_iter_ evidence")
    require(max(iterations) < result["classifier_configuration"]["max_iter"], "LR reached max_iter")
    warnings = fit.get("warnings")
    require(isinstance(warnings, list), "warnings must be persisted")
    require(not any("ConvergenceWarning" in str(item.get("warning_class", "")) for item in warnings if isinstance(item, dict)), "ConvergenceWarning in completed result")
    _validate_metrics(result["validation_metrics"], result["confusion_matrix_counts"])
    require(result["valid_for_aggregation"] is True, "invalid result marked aggregatable")
    expected_names = (
        "train_tfidf.npz", "validation_tfidf.npz", "train_labels.npy", "validation_labels.npy",
        "validation_predictions.npy", "validation_generated_scores.npy", "vocabulary.json",
    )
    artifacts = result["cache_artifacts"]
    require(isinstance(artifacts, list) and tuple(item.get("path") for item in artifacts) == expected_names, "wrong cache artifact set")
    require({path.name for path in bundle_dir.iterdir()} == {*expected_names, "result.json"}, "unexpected bundle artifact")
    for item in artifacts:
        path = bundle_dir / item["path"]
        require(path.is_file() and path.stat().st_size == item["bytes"], f"missing/wrong cache artifact: {path.name}")
        require(sha256_file(path) == item["sha256"], f"cache hash mismatch: {path.name}")
    train_matrix = sparse.load_npz(bundle_dir / "train_tfidf.npz")
    validation_matrix = sparse.load_npz(bundle_dir / "validation_tfidf.npz")
    train_labels = np.load(bundle_dir / "train_labels.npy", allow_pickle=False)
    validation_labels = np.load(bundle_dir / "validation_labels.npy", allow_pickle=False)
    predictions = np.load(bundle_dir / "validation_predictions.npy", allow_pickle=False)
    scores = np.load(bundle_dir / "validation_generated_scores.npy", allow_pickle=False)
    require(train_matrix.shape[0] == len(train_labels) == population["train_rows"], "train cache shape mismatch")
    require(validation_matrix.shape[0] == len(validation_labels) == population["validation_rows"], "validation cache shape mismatch")
    require(train_matrix.shape[1] == validation_matrix.shape[1] and train_matrix.shape[1] > 0, "feature-space mismatch")
    require(
        isinstance(result["feature_count"], int)
        and not isinstance(result["feature_count"], bool)
        and result["feature_count"] == train_matrix.shape[1],
        "feature count mismatch",
    )
    require(train_labels.tolist() == expected_population["train_labels"], "train label/order mismatch")
    require(validation_labels.tolist() == expected_population["validation_labels"], "validation label/order mismatch")
    recomputed_metrics, recomputed_counts = compute_validation_metrics(validation_labels, predictions, scores)
    require(recomputed_counts == result["confusion_matrix_counts"], "prediction/count mismatch")
    require(all(math.isclose(recomputed_metrics[key], result["validation_metrics"][key], abs_tol=1e-12) for key in SCIENTIFIC_METRICS), "persisted metric mismatch")
    vocabulary = json.loads((bundle_dir / "vocabulary.json").read_text(encoding="utf-8"))
    require(isinstance(vocabulary, dict) and vocabulary.get("canonical_form") == "sorted_feature_index_pairs_v1", "invalid vocabulary")
    require(len(vocabulary.get("vocabulary", [])) == result["feature_count"], "vocabulary size mismatch")
    require(scientific_hash(vocabulary) == identity["vocabulary_sha256"], "vocabulary hash mismatch")
    execution = result["execution"]
    require(all(execution.get(key) is False for key in ("test_text_loaded", "test_labels_loaded", "test_features_calculated", "test_predictions_created", "test_metrics_computed")), "test firewall failed")
    require(isinstance(execution.get("peak_rss_bytes"), int) and execution["peak_rss_bytes"] >= 0, "missing peak RSS")
    require(result["result_payload_sha256"] == result_payload_sha256(result), "result payload hash mismatch")
    return result


def load_completed_result(bundle_dir: Path, task_index: int, hashes: ExpectedHashes, expected_population: Mapping[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads((bundle_dir / "result.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValidationContractError(f"malformed result bundle: {bundle_dir}") from exc
    return validate_completed_result(value, task_index, hashes, bundle_dir, expected_population)


def promote_bundle(source_dir: Path, final_dir: Path, task_index: int, hashes: ExpectedHashes, expected_population: Mapping[str, Any]) -> None:
    load_completed_result(source_dir, task_index, hashes, expected_population)
    require(not final_dir.exists(), f"final bundle exists: {final_dir}")
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".validated_stage1_v2.", dir=final_dir.parent))
    try:
        for source in source_dir.iterdir():
            require(source.is_file(), "bundle may contain files only")
            shutil.copy2(source, temporary / source.name)
        load_completed_result(temporary, task_index, hashes, expected_population)
        for path in temporary.iterdir():
            path.chmod(0o444)
        os.rename(temporary, final_dir)
        descriptor = os.open(final_dir.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def reconcile_namespace(output_root: Path, hashes: ExpectedHashes, population_for_task: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    valid: list[dict[str, Any]] = []
    missing: list[int] = []
    malformed: list[str] = []
    scientific_hash_mismatches: list[str] = []
    implementation_hash_mismatches: list[str] = []
    cache_mismatches: list[str] = []
    invalid_convergence: list[str] = []
    identities: list[str] = []
    for task_index in range(160):
        bundle = output_root / f"cell_{task_index:03d}"
        if not bundle.exists():
            missing.append(task_index)
            continue
        try:
            result = load_completed_result(bundle, task_index, hashes, population_for_task(task_index))
        except ValidationContractError as exc:
            message = str(exc).lower()
            if "converg" in message or "n_iter" in message:
                invalid_convergence.append(bundle.name)
            elif "cache" in message or "vocabulary" in message or "persisted metric" in message:
                cache_mismatches.append(bundle.name)
            elif "implementation" in message or "static/scientific identity" in message:
                implementation_hash_mismatches.append(bundle.name)
            elif "population" in message or "split" in message or "scientific" in message:
                scientific_hash_mismatches.append(bundle.name)
            else:
                malformed.append(f"{bundle.name}: {exc}")
            continue
        valid.append(result)
        identities.append(result["identity_sha256"])
    expected = {f"cell_{index:03d}" for index in range(160)} | {"failures", "reconciliation"}
    unexpected = sorted(path.name for path in output_root.iterdir() if path.name not in expected) if output_root.exists() else []
    failures = sorted(str(path.relative_to(output_root)) for path in (output_root / "failures").glob("*.json")) if (output_root / "failures").exists() else []
    duplicates = sorted(key for key, count in Counter(identities).items() if count > 1)
    passed = len(valid) == 160 and not any((
        missing, malformed, scientific_hash_mismatches, implementation_hash_mismatches,
        cache_mismatches, invalid_convergence, unexpected, failures, duplicates,
    ))
    return {
        "schema_version": RECONCILIATION_SCHEMA_VERSION,
        "status": "PASS" if passed else "FAIL",
        "expected_cells": 160,
        "completed_valid_cells": len(valid),
        "missing_cells": missing,
        "malformed_cells": malformed,
        "scientific_hash_mismatches": scientific_hash_mismatches,
        "implementation_hash_mismatches": implementation_hash_mismatches,
        "cache_mismatches": cache_mismatches,
        "invalid_convergence_cells": invalid_convergence,
        "unexpected_entries": unexpected,
        "failure_artifacts": failures,
        "duplicate_identities": duplicates,
    }, valid


def build_lowercase_review(results: Sequence[Mapping[str, Any]], protocol_sha256: str) -> dict[str, Any]:
    require(len(results) == 160, "lowercase review requires 160 results")
    paired: dict[tuple[str, str], dict[bool, Mapping[str, Any]]] = {}
    for result in results:
        identity = result["identity"]
        pair = paired.setdefault((identity["language"], identity["source_generator"]), {})
        require(identity["lowercase"] not in pair, "duplicate lowercase result")
        pair[identity["lowercase"]] = result
    require(len(paired) == 80 and all(set(value) == {True, False} for value in paired.values()), "incomplete paired grid")
    keys = sorted(paired)
    def summary(lowercase: bool) -> dict[str, Any]:
        rows = [paired[key][lowercase] for key in keys]
        return {
            "metric_macro_mean": {metric: float(np.mean([row["validation_metrics"][metric] for row in rows])) for metric in SCIENTIFIC_METRICS},
            "metric_macro_median": {metric: float(np.median([row["validation_metrics"][metric] for row in rows])) for metric in SCIENTIFIC_METRICS},
            "minimum_cell": {metric: float(min(row["validation_metrics"][metric] for row in rows)) for metric in ("f1_generated", "balanced_accuracy")},
            "vocabulary_dimension_mean": float(np.mean([row["feature_count"] for row in rows])),
            "vocabulary_dimension_median": float(np.median([row["feature_count"] for row in rows])),
            "vocabulary_dimension_min": int(min(row["feature_count"] for row in rows)),
            "vocabulary_dimension_max": int(max(row["feature_count"] for row in rows)),
            "confusion_counts_sum": {
                name: int(sum(row["confusion_matrix_counts"][name] for row in rows))
                for name in CONFUSION_COUNTS
            },
            "by_language_metric_mean": {
                language: {
                    metric: float(np.mean([
                        paired[(language, backend)][lowercase]["validation_metrics"][metric]
                        for backend in BACKENDS
                    ]))
                    for metric in SCIENTIFIC_METRICS
                }
                for language in LANGUAGES
            },
            "by_generator_metric_mean": {
                backend: {
                    metric: float(np.mean([
                        paired[(language, backend)][lowercase]["validation_metrics"][metric]
                        for language in LANGUAGES
                    ]))
                    for metric in SCIENTIFIC_METRICS
                }
                for backend in BACKENDS
            },
        }
    f1_delta = {key: paired[key][False]["validation_metrics"]["f1_generated"] - paired[key][True]["validation_metrics"]["f1_generated"] for key in keys}
    balanced_delta = {key: paired[key][False]["validation_metrics"]["balanced_accuracy"] - paired[key][True]["validation_metrics"]["balanced_accuracy"] for key in keys}
    vocabulary_delta = {key: paired[key][False]["feature_count"] - paired[key][True]["feature_count"] for key in keys}
    language_f1 = {language: float(np.mean([f1_delta[(language, backend)] for backend in BACKENDS])) for language in LANGUAGES}
    criteria = {
        "mean_f1_delta_at_least_0_005": Decimal(str(np.mean(list(f1_delta.values())))) >= Decimal("0.005"),
        "mean_balanced_accuracy_delta_at_least_minus_0_005": Decimal(str(np.mean(list(balanced_delta.values())))) >= Decimal("-0.005"),
        "positive_language_f1_delta_at_least_6_of_10": sum(value > 0 for value in language_f1.values()) >= 6,
        "no_language_f1_delta_below_minus_0_01": min(Decimal(str(value)) for value in language_f1.values()) >= Decimal("-0.01"),
    }
    report = {
        "schema_version": AGGREGATE_SCHEMA_VERSION,
        "status": "READY_FOR_EXPLICIT_SCIENTIFIC_REVIEW",
        "protocol_config_sha256": protocol_sha256,
        "cell_pairs": 80,
        "lowercase_true": summary(True),
        "lowercase_false": summary(False),
        "false_minus_true": {
            "mean_f1_generated": float(np.mean(list(f1_delta.values()))),
            "median_f1_generated": float(np.median(list(f1_delta.values()))),
            "mean_balanced_accuracy": float(np.mean(list(balanced_delta.values()))),
            "median_balanced_accuracy": float(np.median(list(balanced_delta.values()))),
            "cells_favoring_false_f1": sum(value > 0 for value in f1_delta.values()),
            "cells_favoring_true_f1": sum(value < 0 for value in f1_delta.values()),
            "cells_tied_f1": sum(value == 0 for value in f1_delta.values()),
            "by_language_mean_f1": language_f1,
            "by_generator_mean_f1": {backend: float(np.mean([f1_delta[(language, backend)] for language in LANGUAGES])) for backend in BACKENDS},
            "turkish_cells": {backend: f1_delta[("Turkish", backend)] for backend in BACKENDS},
            "by_language_mean_balanced_accuracy": {
                language: float(np.mean([balanced_delta[(language, backend)] for backend in BACKENDS]))
                for language in LANGUAGES
            },
            "by_generator_mean_balanced_accuracy": {
                backend: float(np.mean([balanced_delta[(language, backend)] for language in LANGUAGES]))
                for backend in BACKENDS
            },
            "paired_primary_metric_cells": [
                {
                    "language": language,
                    "source_generator": backend,
                    "f1_generated": f1_delta[(language, backend)],
                    "balanced_accuracy": balanced_delta[(language, backend)],
                    "vocabulary_dimension": vocabulary_delta[(language, backend)],
                }
                for language, backend in keys
            ],
            "vocabulary_dimension": {
                "mean": float(np.mean(list(vocabulary_delta.values()))),
                "median": float(np.median(list(vocabulary_delta.values()))),
                "min": int(min(vocabulary_delta.values())),
                "max": int(max(vocabulary_delta.values())),
            },
            "instability_indicators": {
                "f1_delta_standard_deviation": float(np.std(list(f1_delta.values()))),
                "balanced_accuracy_delta_standard_deviation": float(np.std(list(balanced_delta.values()))),
                "f1_delta_min": float(min(f1_delta.values())),
                "f1_delta_max": float(max(f1_delta.values())),
                "balanced_accuracy_delta_min": float(min(balanced_delta.values())),
                "balanced_accuracy_delta_max": float(max(balanced_delta.values())),
            },
        },
        "replacement_criteria": criteria,
        "provisional_default_policy_result": "false_qualifies" if all(criteria.values()) else "retain_true",
        "selected_lowercase": None,
        "explicit_scientific_freeze_required": True,
        "stage2_or_stage3_authorized": False,
    }
    report["review_payload_sha256"] = scientific_hash(report)
    return report


def _hash_args(parser: argparse.ArgumentParser) -> None:
    for field in ExpectedHashes.__dataclass_fields__:
        parser.add_argument(f"--expected-{field.replace('_', '-')}", required=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate-result", "promote-result"):
        child = commands.add_parser(name)
        child.add_argument("--bundle-dir" if name == "validate-result" else "--source-dir", type=Path, required=True)
        child.add_argument("--task-index", type=int, required=True)
        child.add_argument("--release-manifest", type=Path, required=True)
        child.add_argument("--matched-population", type=Path, required=True)
        if name == "promote-result":
            child.add_argument("--final-dir", type=Path, required=True)
        _hash_args(child)
    reconcile = commands.add_parser("reconcile")
    reconcile.add_argument("--output-root", type=Path, required=True)
    reconcile.add_argument("--release-manifest", type=Path, required=True)
    reconcile.add_argument("--matched-population", type=Path, required=True)
    reconcile.add_argument("--reconciliation-output", type=Path)
    reconcile.add_argument("--review-output", type=Path)
    _hash_args(reconcile)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    hashes = ExpectedHashes(**{field: getattr(args, f"expected_{field}") for field in ExpectedHashes.__dataclass_fields__})
    for name, value in hashes.as_dict().items():
        _sha(value, name)
    require(sha256_file(args.release_manifest) == hashes.release_manifest_sha256, "release manifest hash mismatch")
    require(sha256_file(args.matched_population) == hashes.matched_population_sha256, "matched population hash mismatch")
    population_cache: dict[tuple[str, str], dict[str, Any]] = {}
    def population(task_index: int) -> dict[str, Any]:
        language, backend, _ = stage1_cell(task_index)
        key = (language, backend)
        if key not in population_cache:
            population_cache[key] = expected_population_provenance(args.release_manifest, args.matched_population, language, backend)
        return population_cache[key]
    if args.command == "validate-result":
        load_completed_result(args.bundle_dir, args.task_index, hashes, population(args.task_index))
        print(json.dumps({"status": "valid_completed_bundle", "bundle": str(args.bundle_dir)}, sort_keys=True))
        return 0
    if args.command == "promote-result":
        promote_bundle(args.source_dir, args.final_dir, args.task_index, hashes, population(args.task_index))
        print(json.dumps({"status": "validated_bundle_promoted", "path": str(args.final_dir)}, sort_keys=True))
        return 0
    report, results = reconcile_namespace(args.output_root, hashes, population)
    if args.reconciliation_output is not None:
        write_json_exclusive(args.reconciliation_output, report)
    if report["status"] == "PASS" and args.review_output is not None:
        review = build_lowercase_review(results, hashes.protocol_config_sha256)
        write_json_exclusive(args.review_output, review)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
