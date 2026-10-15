#!/usr/bin/env python3
"""Fail-closed contracts for MAIDE-UP V2 validation-only detector selection.

This module can validate/promote Stage-1 bundles, reconcile the 160-cell
namespace, compute the frozen five-metric contract, and deterministically
select or retain the global lowercase setting. It never fits a model.
"""

from __future__ import annotations

import argparse
import inspect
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from maideup_detector_protocol_v2 import (
    BACKENDS,
    LABELS,
    LANGUAGES,
    LOGISTIC_REGRESSION_CONFIG,
    VECTORIZER_CONFIG,
    iter_jsonl,
    population_hash,
    scientific_hash,
    sha256_file,
)


SCHEMA_VERSION = "maideup_detector_validation_stage1_result_v1"
FAILURE_SCHEMA_VERSION = "maideup_detector_validation_stage1_failure_v1"
RECONCILIATION_SCHEMA_VERSION = "maideup_detector_validation_stage1_reconciliation_v1"
DECISION_SCHEMA_VERSION = "maideup_detector_lowercase_decision_v1"
SCIENTIFIC_METRICS = (
    "f1_generated",
    "accuracy",
    "roc_auc",
    "precision_generated",
    "recall_generated",
)
CONFUSION_COUNTS = ("TP", "FP", "TN", "FN")
F1_IMPROVEMENT_MINIMUM = 0.005
ACCURACY_DELTA_MINIMUM = -0.005
POSITIVE_LANGUAGE_MINIMUM = 6
LANGUAGE_F1_DELTA_MINIMUM = -0.01
F1_TIE_TOLERANCE = 0.001


class ValidationContractError(RuntimeError):
    """Raised when a validation artifact violates the prospective contract."""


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
    """Compute exactly the five frozen metrics with GENERATED (1) positive."""

    truth = np.asarray(y_true)
    labels = np.asarray(predicted)
    scores = np.asarray(generated_ranking_score, dtype=float)
    require(truth.ndim == labels.ndim == scores.ndim == 1, "metric inputs must be one-dimensional")
    require(len(truth) == len(labels) == len(scores) and len(truth) > 0, "metric input length mismatch")
    require(set(np.unique(truth)).issubset({LABELS["HUMAN"], LABELS["GENERATED"]}), "invalid true label")
    require(set(np.unique(labels)).issubset({LABELS["HUMAN"], LABELS["GENERATED"]}), "invalid predicted label")
    require(set(np.unique(truth)) == {0, 1}, "ROC-AUC requires both classes")
    require(np.isfinite(scores).all(), "non-finite ranking score")
    tn, fp, fn, tp = confusion_matrix(truth, labels, labels=[0, 1]).ravel()
    metrics = {
        "f1_generated": float(f1_score(truth, labels, pos_label=LABELS["GENERATED"], zero_division=0)),
        "accuracy": float(accuracy_score(truth, labels)),
        "roc_auc": float(roc_auc_score(truth, scores)),
        "precision_generated": float(precision_score(truth, labels, pos_label=LABELS["GENERATED"], zero_division=0)),
        "recall_generated": float(recall_score(truth, labels, pos_label=LABELS["GENERATED"], zero_division=0)),
    }
    return metrics, {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


def generated_ranking_scores(classifier: str, fitted_model: Any, matrix: Any) -> np.ndarray:
    """Return the prospectively frozen, uncalibrated ranking score."""

    if classifier == "logistic_regression":
        classes = list(fitted_model.classes_)
        require(LABELS["GENERATED"] in classes, "LR classes_ lacks GENERATED")
        return np.asarray(fitted_model.predict_proba(matrix)[:, classes.index(LABELS["GENERATED"])], dtype=float)
    require(classifier == "linear_svc", "unknown classifier")
    return np.asarray(fitted_model.decision_function(matrix), dtype=float)


@dataclass(frozen=True)
class CandidateComparison:
    candidate: float | bool
    mean_f1_generated_delta: float
    mean_accuracy_delta: float
    language_mean_f1_deltas: tuple[float, ...]

    def validated(self) -> "CandidateComparison":
        require(len(self.language_mean_f1_deltas) == 10, "selection requires exactly 10 language deltas")
        values = (self.mean_f1_generated_delta, self.mean_accuracy_delta, *self.language_mean_f1_deltas)
        require(all(isinstance(value, (int, float)) and math.isfinite(value) for value in values), "non-finite selection statistic")
        return self


def replacement_criteria(comparison: CandidateComparison) -> dict[str, bool]:
    comparison.validated()
    return {
        "mean_f1_generated_delta_at_least_0_005": Decimal(str(comparison.mean_f1_generated_delta)) >= Decimal("0.005"),
        "mean_accuracy_delta_at_least_minus_0_005": Decimal(str(comparison.mean_accuracy_delta)) >= Decimal("-0.005"),
        "positive_language_mean_f1_delta_at_least_6_of_10": sum(value > 0 for value in comparison.language_mean_f1_deltas) >= POSITIVE_LANGUAGE_MINIMUM,
        "no_language_mean_f1_delta_below_minus_0_01": min(Decimal(str(value)) for value in comparison.language_mean_f1_deltas) >= Decimal("-0.01"),
    }


def qualifies_for_replacement(comparison: CandidateComparison) -> bool:
    return all(replacement_criteria(comparison).values())


def choose_c(default_c: float, comparisons: Sequence[CandidateComparison]) -> float:
    """Apply the frozen replacement and C tie rules; no other metric is accepted."""

    require(default_c > 0, "default C must be positive")
    validated = [item.validated() for item in comparisons]
    require(all(isinstance(item.candidate, (int, float)) and not isinstance(item.candidate, bool) and item.candidate > 0 for item in validated), "C candidates must be positive")
    require(len({float(item.candidate) for item in validated}) == len(validated), "duplicate C candidate")
    require(all(float(item.candidate) != default_c for item in validated), "default C is not an alternative")
    qualifying = [item for item in validated if qualifies_for_replacement(item)]
    if not qualifying:
        return float(default_c)
    best_f1 = max(item.mean_f1_generated_delta for item in qualifying)
    tied = [
        item for item in qualifying
        if Decimal(str(best_f1)) - Decimal(str(item.mean_f1_generated_delta)) < Decimal("0.001")
    ]
    tied.sort(key=lambda item: (abs(math.log10(float(item.candidate)) - math.log10(default_c)), float(item.candidate)))
    return float(tied[0].candidate)


def choose_lowercase(default: bool, alternative: CandidateComparison) -> bool:
    require(isinstance(alternative.candidate, bool) and alternative.candidate is not default, "invalid lowercase alternative")
    return bool(alternative.candidate) if qualifies_for_replacement(alternative) else default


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


def result_payload_sha256(result: Mapping[str, Any]) -> str:
    payload = dict(result)
    payload.pop("result_payload_sha256", None)
    return scientific_hash(payload)


def expected_static_identity(task_index: int, hashes: ExpectedHashes) -> dict[str, Any]:
    language, source, lowercase = stage1_cell(task_index)
    return {
        "stage": "lowercase_selection_lr_C_1",
        "array_index": task_index,
        "language": language,
        "source_generator": source,
        "representation": "unmasked_primary",
        "lowercase": lowercase,
        "classifier": "logistic_regression",
        "C": 1.0,
        "seed": 12345,
        **hashes.as_dict(),
    }


def release_split_artifact(release_manifest: Path, backend: str, split: str) -> tuple[Path, str]:
    require(split in {"train", "validation"}, "Stage 1 permits train/validation split artifacts only")
    manifest = json.loads(release_manifest.read_text(encoding="utf-8"))
    relative = f"benchmarks/per_backend_splits/{backend}_{split}_benchmark_clean_v1.jsonl"
    matches = [item for item in manifest["release_artifacts"] if item["path"] == relative]
    require(len(matches) == 1, f"release split artifact is not unique: {backend}/{split}")
    path = release_manifest.parent / relative
    expected_sha256 = str(matches[0]["sha256"])
    require(sha256_file(path) == expected_sha256, f"release split artifact hash mismatch: {backend}/{split}")
    return path, expected_sha256


def expected_population_provenance(
    release_manifest: Path,
    matched_population: Path,
    language: str,
    backend: str,
) -> dict[str, Any]:
    targets = {"train": set(), "validation": set()}
    seen_targets: set[str] = set()
    split_by_target: dict[str, str] = {}
    for row in iter_jsonl(matched_population):
        target = str(row["target_id"])
        require(target not in seen_targets, f"duplicate matched target: {target}")
        seen_targets.add(target)
        split = str(row["original_split"])
        prior = split_by_target.setdefault(target, split)
        require(prior == split, f"split disagreement: {target}")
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
            if row["language"] != language or row["target_id"] not in targets[split]:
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


def _validate_metrics(metrics: Any, counts: Any) -> None:
    require(isinstance(metrics, dict) and tuple(metrics) == SCIENTIFIC_METRICS, "validation metrics must be exactly the frozen five in order")
    require(all(isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1 for value in metrics.values()), "invalid metric value")
    require(isinstance(counts, dict) and tuple(counts) == CONFUSION_COUNTS, "wrong confusion-matrix count contract")
    require(all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in counts.values()), "invalid confusion count")
    tp, fp, tn, fn = (counts[key] for key in CONFUSION_COUNTS)
    total = tp + fp + tn + fn
    require(total > 0, "empty confusion matrix")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    require(math.isclose(metrics["accuracy"], (tp + tn) / total, abs_tol=1e-12), "accuracy/count mismatch")
    require(math.isclose(metrics["precision_generated"], precision, abs_tol=1e-12), "precision/count mismatch")
    require(math.isclose(metrics["recall_generated"], recall, abs_tol=1e-12), "recall/count mismatch")
    require(math.isclose(metrics["f1_generated"], f1, abs_tol=1e-12), "F1/count mismatch")


def validate_completed_result(
    result: Any,
    task_index: int,
    hashes: ExpectedHashes,
    bundle_dir: Path,
    expected_population: Mapping[str, Any],
) -> dict[str, Any]:
    require(isinstance(result, dict), "result must be an object")
    required = (
        "schema_version", "status", "identity", "identity_sha256", "population", "vectorizer_configuration",
        "classifier_configuration", "fit_provenance", "validation_metrics", "confusion_matrix_counts",
        "cache_artifacts", "execution", "valid_for_aggregation", "result_payload_sha256",
    )
    require(tuple(result) == required, "wrong result fields or field order")
    require(result["schema_version"] == SCHEMA_VERSION and result["status"] == "completed", "wrong result status/schema")
    identity = result["identity"]
    require(isinstance(identity, dict), "identity must be an object")
    static = expected_static_identity(task_index, hashes)
    implementation_keys = {
        "protocol_module_sha256", "validation_runner_sha256", "result_contract_sha256", "slurm_wrapper_sha256"
    }
    scientific_hash_keys = {
        "release_manifest_sha256", "protocol_config_sha256", "eligibility_overlay_sha256",
        "matched_population_sha256", "scientific_population_sha256",
    }
    for key, value in static.items():
        if key in implementation_keys:
            require(identity.get(key) == value, f"implementation hash mismatch: {key}")
        elif key in scientific_hash_keys:
            require(identity.get(key) == value, f"scientific hash mismatch: {key}")
        else:
            require(identity.get(key) == value, f"task mapping/configuration mismatch: {key}")
    dynamic_hashes = (
        "backend_train_split_sha256", "backend_validation_split_sha256",
        "vectorizer_configuration_sha256", "classifier_configuration_sha256",
        "training_population_sha256", "validation_population_sha256", "vocabulary_sha256",
        "training_record_identity_sha256", "validation_record_identity_sha256",
    )
    for name in dynamic_hashes:
        _sha(identity.get(name), f"identity.{name}")
    require(result["identity_sha256"] == scientific_hash(identity), "identity hash mismatch")
    expected_vectorizer = dict(VECTORIZER_CONFIG)
    expected_vectorizer["lowercase"] = stage1_cell(task_index)[2]
    require(result["vectorizer_configuration"] == expected_vectorizer, "effective vectorizer configuration mismatch")
    require(scientific_hash(expected_vectorizer) == identity["vectorizer_configuration_sha256"], "vectorizer hash mismatch")
    require(result["classifier_configuration"] == LOGISTIC_REGRESSION_CONFIG, "effective classifier configuration mismatch")
    require(scientific_hash(LOGISTIC_REGRESSION_CONFIG) == identity["classifier_configuration_sha256"], "classifier hash mismatch")
    for name in (
        "backend_train_split_sha256", "backend_validation_split_sha256", "training_population_sha256",
        "validation_population_sha256", "training_record_identity_sha256", "validation_record_identity_sha256",
    ):
        require(identity[name] == expected_population[name], f"scientific population identity mismatch: {name}")
    population = result["population"]
    require(isinstance(population, dict) and set(population) == {"train_targets", "validation_targets", "train_rows", "validation_rows"}, "wrong population summary")
    require(population == {key: expected_population[key] for key in population}, "population count mismatch")
    require(population["train_rows"] == 2 * population["train_targets"], "wrong train population")
    require(population["validation_rows"] == 2 * population["validation_targets"], "wrong validation population")
    fit = result["fit_provenance"]
    require(isinstance(fit, dict), "fit provenance missing")
    require(fit.get("fit_status") == "converged" and fit.get("convergence_state") == "valid", "unconverged fit")
    iterations = fit.get("n_iter_")
    require(isinstance(iterations, list) and iterations and all(isinstance(value, int) for value in iterations), "missing n_iter_ evidence")
    require(max(iterations) < result["classifier_configuration"]["max_iter"], "n_iter_ reached max_iter")
    warnings = fit.get("warnings")
    require(isinstance(warnings, list), "warnings must be persisted")
    require(not any("ConvergenceWarning" in str(item.get("warning_class", "")) for item in warnings if isinstance(item, dict)), "ConvergenceWarning persisted in completed result")
    _validate_metrics(result["validation_metrics"], result["confusion_matrix_counts"])
    require(result["valid_for_aggregation"] is True, "invalid result cannot aggregate")
    artifacts = result["cache_artifacts"]
    expected_names = (
        "train_tfidf.npz", "validation_tfidf.npz", "train_labels.npy", "validation_labels.npy",
        "validation_predictions.npy", "validation_generated_scores.npy", "vocabulary.json",
    )
    require(isinstance(artifacts, list) and tuple(item.get("path") for item in artifacts) == expected_names, "wrong cache artifact set")
    require({path.name for path in bundle_dir.iterdir()} == {*expected_names, "result.json"}, "unexpected bundle artifact")
    for item in artifacts:
        path = bundle_dir / item["path"]
        require(path.is_file(), f"missing cache artifact: {item['path']}")
        require(path.stat().st_size == item["bytes"], f"cache byte mismatch: {item['path']}")
        require(sha256_file(path) == item["sha256"], f"cache hash mismatch: {item['path']}")
    train_matrix = sparse.load_npz(bundle_dir / "train_tfidf.npz")
    validation_matrix = sparse.load_npz(bundle_dir / "validation_tfidf.npz")
    train_labels = np.load(bundle_dir / "train_labels.npy", allow_pickle=False)
    validation_labels = np.load(bundle_dir / "validation_labels.npy", allow_pickle=False)
    validation_predictions = np.load(bundle_dir / "validation_predictions.npy", allow_pickle=False)
    validation_scores = np.load(bundle_dir / "validation_generated_scores.npy", allow_pickle=False)
    require(train_matrix.shape[0] == population["train_rows"] == len(train_labels), "train cache shape mismatch")
    require(validation_matrix.shape[0] == population["validation_rows"] == len(validation_labels), "validation cache shape mismatch")
    require(train_matrix.shape[1] == validation_matrix.shape[1] and train_matrix.shape[1] > 0, "cache feature-space mismatch")
    require(set(np.unique(train_labels)) == {0, 1} and set(np.unique(validation_labels)) == {0, 1}, "cache label mapping mismatch")
    require(train_labels.tolist() == expected_population["train_labels"], "train label/order mismatch")
    require(validation_labels.tolist() == expected_population["validation_labels"], "validation label/order mismatch")
    recomputed_metrics, recomputed_counts = compute_validation_metrics(
        validation_labels, validation_predictions, validation_scores
    )
    require(recomputed_counts == result["confusion_matrix_counts"], "persisted prediction/count mismatch")
    require(all(math.isclose(recomputed_metrics[name], result["validation_metrics"][name], abs_tol=1e-12) for name in SCIENTIFIC_METRICS), "persisted score/metric mismatch")
    vocabulary = json.loads((bundle_dir / "vocabulary.json").read_text(encoding="utf-8"))
    require(
        isinstance(vocabulary, dict)
        and vocabulary.get("canonical_form") == "sorted_feature_index_pairs_v1"
        and isinstance(vocabulary.get("vocabulary"), list),
        "invalid vocabulary artifact",
    )
    require(scientific_hash(vocabulary) == identity["vocabulary_sha256"], "vocabulary identity mismatch")
    execution = result["execution"]
    require(isinstance(execution, dict), "execution provenance missing")
    require(execution.get("test_text_loaded") is False and execution.get("test_labels_loaded") is False, "test firewall provenance failed")
    require(execution.get("test_features_calculated") is False and execution.get("test_metrics_computed") is False, "test firewall provenance failed")
    require(isinstance(fit.get("fit_time_seconds"), (int, float)) and fit["fit_time_seconds"] >= 0, "fit wall time missing")
    require(isinstance(execution.get("peak_rss_bytes"), int) and execution["peak_rss_bytes"] >= 0, "peak RSS missing")
    forbidden = {"test_metrics", "test_labels", "balanced_accuracy", "macro_f1", "average_precision", "log_loss", "brier_score"}
    require(not forbidden.intersection(_walk_keys(result)), "forbidden performance field")
    require(result["result_payload_sha256"] == result_payload_sha256(result), "result payload hash mismatch")
    return result


def _walk_keys(value: Any) -> set[str]:
    result: set[str] = set()
    if isinstance(value, dict):
        for key, nested in value.items():
            result.add(str(key))
            result.update(_walk_keys(nested))
    elif isinstance(value, list):
        for nested in value:
            result.update(_walk_keys(nested))
    return result


def load_completed_result(
    bundle_dir: Path,
    task_index: int,
    hashes: ExpectedHashes,
    expected_population: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        result = json.loads((bundle_dir / "result.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValidationContractError(f"malformed result bundle: {bundle_dir}") from exc
    return validate_completed_result(result, task_index, hashes, bundle_dir, expected_population)


def promote_bundle(
    source_dir: Path,
    final_dir: Path,
    task_index: int,
    hashes: ExpectedHashes,
    expected_population: Mapping[str, Any],
) -> None:
    load_completed_result(source_dir, task_index, hashes, expected_population)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    require(not final_dir.exists(), f"final bundle exists: {final_dir}")
    temporary = Path(tempfile.mkdtemp(prefix=".validated_stage1.", dir=final_dir.parent))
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


def reconcile_namespace(
    output_root: Path,
    hashes: ExpectedHashes,
    expected_population_for_task: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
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
            result = load_completed_result(bundle, task_index, hashes, expected_population_for_task(task_index))
        except ValidationContractError as exc:
            message = str(exc).lower()
            if "implementation" in message or "static identity" in message:
                implementation_hash_mismatches.append(bundle.name)
            elif "population" in message or "split_sha256" in message or "scientific" in message:
                scientific_hash_mismatches.append(bundle.name)
            elif "cache" in message or "vocabulary" in message or "persisted" in message:
                cache_mismatches.append(bundle.name)
            elif "converg" in message or "n_iter" in message:
                invalid_convergence.append(bundle.name)
            else:
                malformed.append(bundle.name)
            continue
        valid.append(result)
        identities.append(result["identity_sha256"])
    expected_names = {f"cell_{index:03d}" for index in range(160)} | {"failures", "reconciliation"}
    extras = sorted(path.name for path in output_root.iterdir() if path.name not in expected_names) if output_root.exists() else []
    failures = sorted(str(path.relative_to(output_root)) for path in (output_root / "failures").glob("*.json")) if (output_root / "failures").exists() else []
    duplicates = sorted(identity for identity, count in Counter(identities).items() if count > 1)
    passed = len(valid) == 160 and not any((
        missing, malformed, scientific_hash_mismatches, implementation_hash_mismatches,
        cache_mismatches, invalid_convergence, extras, failures, duplicates,
    ))
    report = {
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
        "unexpected_entries": extras,
        "failure_artifacts": failures,
        "duplicate_identities": duplicates,
    }
    return report, valid


def build_lowercase_decision(results: Sequence[Mapping[str, Any]], protocol_config_sha256: str) -> dict[str, Any]:
    require(len(results) == 160, "lowercase decision requires 160 valid results")
    by_cell: dict[tuple[str, str], dict[bool, Mapping[str, Any]]] = {}
    for result in results:
        identity = result["identity"]
        key = (identity["language"], identity["source_generator"])
        lower = identity["lowercase"]
        require(lower not in by_cell.setdefault(key, {}), "duplicate lowercase result")
        by_cell[key][lower] = result
    require(len(by_cell) == 80 and all(set(pair) == {True, False} for pair in by_cell.values()), "incomplete paired lowercase grid")
    ordered_keys = sorted(by_cell)
    summaries: dict[str, dict[str, float]] = {}
    for lower in (True, False):
        selected = [by_cell[key][lower] for key in ordered_keys]
        summaries[str(lower).lower()] = {
            metric: float(np.mean([row["validation_metrics"][metric] for row in selected]))
            for metric in SCIENTIFIC_METRICS
        }
    cell_f1_deltas = {
        key: pair[False]["validation_metrics"]["f1_generated"] - pair[True]["validation_metrics"]["f1_generated"]
        for key, pair in by_cell.items()
    }
    cell_accuracy_deltas = {
        key: pair[False]["validation_metrics"]["accuracy"] - pair[True]["validation_metrics"]["accuracy"]
        for key, pair in by_cell.items()
    }
    language_deltas = tuple(
        float(np.mean([cell_f1_deltas[(language, backend)] for backend in BACKENDS]))
        for language in LANGUAGES
    )
    comparison = CandidateComparison(
        candidate=False,
        mean_f1_generated_delta=float(np.mean([cell_f1_deltas[key] for key in ordered_keys])),
        mean_accuracy_delta=float(np.mean([cell_accuracy_deltas[key] for key in ordered_keys])),
        language_mean_f1_deltas=language_deltas,
    )
    selected = choose_lowercase(True, comparison)
    decision = {
        "schema_version": DECISION_SCHEMA_VERSION,
        "status": "completed",
        "protocol_config_sha256": protocol_config_sha256,
        "default_lowercase": True,
        "alternative_lowercase": False,
        "selected_lowercase": selected,
        "action": "replace_default" if selected is False else "retain_default",
        "unweighted_cell_count": 80,
        "language_count": 10,
        "source_generators_per_language": 8,
        "scientific_metric_means": summaries,
        "alternative_minus_default": {
            "mean_f1_generated_delta": comparison.mean_f1_generated_delta,
            "mean_accuracy_delta": comparison.mean_accuracy_delta,
            "language_mean_f1_deltas": dict(zip(LANGUAGES, language_deltas)),
        },
        "replacement_criteria": replacement_criteria(comparison),
        "selection_uses_only": ["mean_f1_generated", "mean_accuracy", "language_mean_f1_generated_delta"],
        "reported_but_non_selecting": ["roc_auc", "precision_generated", "recall_generated"],
        "decision_payload_sha256": "",
    }
    decision["decision_payload_sha256"] = scientific_hash({key: value for key, value in decision.items() if key != "decision_payload_sha256"})
    return decision


def validate_lowercase_decision(
    decision: Any,
    results: Sequence[Mapping[str, Any]],
    protocol_config_sha256: str,
) -> dict[str, Any]:
    require(isinstance(decision, dict), "lowercase decision must be an object")
    expected = build_lowercase_decision(results, protocol_config_sha256)
    require(decision == expected, "lowercase decision mismatch, manual override, or invalid payload hash")
    return decision


def load_required_lowercase_decision(
    path: Path,
    results: Sequence[Mapping[str, Any]],
    protocol_config_sha256: str,
) -> dict[str, Any]:
    """Mandatory Stage-2/3 gate: load and reproduce the Stage-1 decision."""

    require(path.is_file(), "Stage 2/3 requires a lowercase decision artifact")
    try:
        decision = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValidationContractError("malformed lowercase decision artifact") from exc
    return validate_lowercase_decision(decision, results, protocol_config_sha256)


def write_json_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=False, indent=2) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _add_hash_args(parser: argparse.ArgumentParser) -> None:
    for name in ExpectedHashes.__dataclass_fields__:
        parser.add_argument(f"--expected-{name.replace('_', '-')}", required=True)


def _hashes(args: argparse.Namespace) -> ExpectedHashes:
    return ExpectedHashes(**{name: getattr(args, f"expected_{name}") for name in ExpectedHashes.__dataclass_fields__})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-result")
    validate.add_argument("--bundle-dir", type=Path, required=True)
    validate.add_argument("--task-index", type=int, required=True)
    validate.add_argument("--release-manifest", type=Path, required=True)
    validate.add_argument("--matched-population", type=Path, required=True)
    _add_hash_args(validate)
    promote = commands.add_parser("promote-result")
    promote.add_argument("--source-dir", type=Path, required=True)
    promote.add_argument("--final-dir", type=Path, required=True)
    promote.add_argument("--task-index", type=int, required=True)
    promote.add_argument("--release-manifest", type=Path, required=True)
    promote.add_argument("--matched-population", type=Path, required=True)
    _add_hash_args(promote)
    reconcile = commands.add_parser("reconcile")
    reconcile.add_argument("--output-root", type=Path, required=True)
    reconcile.add_argument("--report", type=Path, required=True)
    reconcile.add_argument("--release-manifest", type=Path, required=True)
    reconcile.add_argument("--matched-population", type=Path, required=True)
    _add_hash_args(reconcile)
    decide = commands.add_parser("decide-lowercase")
    decide.add_argument("--output-root", type=Path, required=True)
    decide.add_argument("--decision", type=Path, required=True)
    decide.add_argument("--release-manifest", type=Path, required=True)
    decide.add_argument("--matched-population", type=Path, required=True)
    _add_hash_args(decide)
    commands.add_parser("describe-selection-api")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "describe-selection-api":
        print(json.dumps({"choose_c_signature": str(inspect.signature(choose_c)), "metrics": SCIENTIFIC_METRICS}))
        return 0
    hashes = _hashes(args)
    for name, value in hashes.as_dict().items():
        _sha(value, name)
    require(sha256_file(args.release_manifest) == hashes.release_manifest_sha256, "release manifest scientific hash mismatch")
    require(sha256_file(args.matched_population) == hashes.matched_population_sha256, "matched population scientific hash mismatch")
    population_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def population_for_task(task_index: int) -> dict[str, Any]:
        language, backend, _ = stage1_cell(task_index)
        key = (language, backend)
        if key not in population_cache:
            population_cache[key] = expected_population_provenance(
                args.release_manifest, args.matched_population, language, backend
            )
        return population_cache[key]

    if args.command == "validate-result":
        result = load_completed_result(
            args.bundle_dir, args.task_index, hashes, population_for_task(args.task_index)
        )
        print(json.dumps({"status": "valid_completed_bundle", "identity_sha256": result["identity_sha256"]}, sort_keys=True))
        return 0
    if args.command == "promote-result":
        promote_bundle(args.source_dir, args.final_dir, args.task_index, hashes, population_for_task(args.task_index))
        print(json.dumps({"status": "validated_bundle_promoted", "path": str(args.final_dir)}, sort_keys=True))
        return 0
    report, results = reconcile_namespace(args.output_root, hashes, population_for_task)
    if args.command == "reconcile":
        write_json_exclusive(args.report, report)
        print(json.dumps(report, sort_keys=True))
        return 0 if report["status"] == "PASS" else 1
    require(report["status"] == "PASS", "cannot decide lowercase before reconciliation PASS")
    decision = build_lowercase_decision(results, hashes.protocol_config_sha256)
    write_json_exclusive(args.decision, decision)
    print(json.dumps({"status": "decision_written", "selected_lowercase": decision["selected_lowercase"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
