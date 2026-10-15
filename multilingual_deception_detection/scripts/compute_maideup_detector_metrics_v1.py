#!/usr/bin/env python3
"""Compute immutable per-group MAIDE-UP detector point metrics.

The canonical command consumes frozen prediction JSON only. It cannot load raw
review text, fit or transform features, regenerate predictions, tune a
threshold, or aggregate performance across scientific groups.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from maideup_detector_metrics_contract_v1 import (
    METRIC_OUTPUT_ROOT,
    METRIC_SCHEMA_VERSION,
    METRIC_SPECIFICATION,
    PREDICTION_RECONCILIATION_SHA256,
    PREDICTION_ROOT,
    PRODUCTION_EXECUTION_ID,
    MetricContractError,
    canonical_payload_sha256,
    enumerate_canonical_prediction_descriptors,
    metric_identity_from_prediction,
    promote_metric_record,
    reconcile_metric_artifacts,
    require,
    scientific_hash,
    sha256_file,
    validate_metric_record,
    validate_metric_specification,
    write_json_exclusive_read_only,
)
from maideup_detector_prediction_only_contract_v1 import (
    LR_ROW_FIELDS,
    SCHEMA_VERSION as PREDICTION_SCHEMA_VERSION,
    SVC_ROW_FIELDS,
    prediction_payload_sha256,
    validate_group_identity,
)


ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = Path(__file__).resolve()
METRICS_AUTHORIZATION_ENV = "MAIDEUP_DETECTOR_METRICS_AUTHORIZED"
METRICS_AUTHORIZATION_VALUE = "YES"
RECONCILIATION_PATH = PREDICTION_ROOT / "prediction_reconciliation_v1.json"


def require_canonical_authorization(environment: Mapping[str, str] | None = None) -> None:
    env = os.environ if environment is None else environment
    require(env.get(METRICS_AUTHORIZATION_ENV) == METRICS_AUTHORIZATION_VALUE, f"canonical metrics denied: set {METRICS_AUTHORIZATION_ENV}={METRICS_AUTHORIZATION_VALUE} only after explicit authorization")


def verify_canonical_authorities() -> None:
    validate_metric_specification(METRIC_SPECIFICATION)
    require(sha256_file(RECONCILIATION_PATH) == PREDICTION_RECONCILIATION_SHA256, "prediction reconciliation file hash mismatch")
    reconciliation = json.loads(RECONCILIATION_PATH.read_text(encoding="utf-8"))
    require(reconciliation.get("status") == "PASS", "prediction reconciliation did not pass")
    require(reconciliation.get("expected_groups") == 1440 and reconciliation.get("completed_valid_groups") == 1440, "prediction reconciliation is not 1,440/1,440")
    require(not any(reconciliation.get(field) for field in ("missing_group_identities", "extra_group_identities", "invalid_group_identities", "duplicate_group_identities")), "prediction reconciliation contains exceptions")
    require(reconciliation.get("performance_calculated") is False, "prediction stage crossed the metric firewall")


def _finite_number(value: Any, message: str) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool), message)
    result = float(value)
    require(math.isfinite(result), message)
    return result


def validate_prediction_for_metrics(
    payload: Mapping[str, Any],
    descriptor: Mapping[str, Any],
    *,
    expected_record_ids: Sequence[str] | None = None,
    artifact_path: Path | None = None,
) -> tuple[list[int], list[int], list[float]]:
    required = {"schema_version", "status", "group_identity", "group_identity_sha256", "row_count", "rows", "prediction_payload_sha256"}
    require(isinstance(payload, Mapping) and set(payload) == required, "wrong prediction payload schema")
    require(payload["schema_version"] == PREDICTION_SCHEMA_VERSION and payload["status"] == "completed_prediction_only", "wrong prediction payload status")
    identity = validate_group_identity(payload["group_identity"])
    require(identity == descriptor["group_identity"], "prediction scientific identity mismatch")
    group_sha = scientific_hash(identity)
    require(payload["group_identity_sha256"] == group_sha == descriptor["prediction_group_identity_sha256"], "prediction group hash mismatch")
    require(payload["prediction_payload_sha256"] == descriptor["prediction_payload_sha256"] == prediction_payload_sha256(payload), "prediction payload hash mismatch")
    if artifact_path is not None:
        require(not artifact_path.stat().st_mode & 0o222, "mutable canonical prediction artifact")
        require(sha256_file(artifact_path) == descriptor["prediction_artifact_sha256"], "prediction artifact hash mismatch")
    rows = payload["rows"]
    require(isinstance(rows, list) and isinstance(payload["row_count"], int) and payload["row_count"] == len(rows) and rows, "missing prediction rows")
    expected_fields = LR_ROW_FIELDS if identity["classifier"] == "logistic_regression" else SVC_ROW_FIELDS
    labels: list[int] = []; predictions: list[int] = []; scores: list[float] = []; record_ids: list[str] = []
    for row in rows:
        require(isinstance(row, Mapping) and set(row) == expected_fields, "wrong prediction row schema or score masquerading")
        require(row["group_identity_sha256"] == group_sha, "prediction row group mismatch")
        label = row["true_label"]; predicted = row["predicted_class"]
        require(label in (0, 1) and not isinstance(label, bool), "invalid true label")
        require(predicted in (0, 1) and not isinstance(predicted, bool), "invalid predicted class")
        record_id = row["canonical_test_record_id"]
        require(isinstance(record_id, str) and record_id, "invalid prediction record identity")
        record_ids.append(record_id); labels.append(label); predictions.append(predicted)
        if identity["classifier"] == "logistic_regression":
            score = _finite_number(row["probability_generated"], "nonfinite LR probability")
            require(0.0 <= score <= 1.0, "LR probability outside [0,1]")
            require(row["classifier_class_ordering"] == [0, 1], "invalid LR class ordering")
            require(row["decision_rule"] == "GENERATED if P(GENERATED) >= 0.5", "invalid LR decision rule")
            require(predicted == int(score >= 0.5), "LR frozen threshold violation")
        else:
            score = _finite_number(row["decision_function_score"], "nonfinite SVC decision score")
            require(row["decision_rule"] == "GENERATED if decision_function >= 0", "invalid SVC decision rule")
            require(predicted == int(score >= 0.0), "SVC frozen boundary violation")
        scores.append(score)
    require(len(set(record_ids)) == len(record_ids), "duplicate prediction record")
    if expected_record_ids is not None:
        require(len(set(expected_record_ids)) == len(expected_record_ids), "duplicate expected record identity")
        require(record_ids == list(expected_record_ids), "missing, extra, or reordered prediction record")
    counts = Counter(labels)
    require(set(counts) == {0, 1}, "one-class-only true-label group")
    require(counts[0] == counts[1], "unbalanced HUMAN/GENERATED prediction population")
    return labels, predictions, scores


def _divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Mann-Whitney AUC with average ranks for deterministic tie handling."""
    ordered = sorted(zip(scores, labels), key=lambda item: item[0])
    positive_rank_sum = 0.0; index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2.0
        positive_rank_sum += average_rank * sum(label == 1 for _, label in ordered[index:end])
        index = end
    n_positive = sum(labels); n_negative = len(labels) - n_positive
    require(n_positive > 0 and n_negative > 0, "ROC-AUC requires both true classes")
    return (positive_rank_sum - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative)


def _average_precision(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Non-interpolated AP: precision weighted by recall increments."""
    ordered = sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)
    n_positive = sum(labels)
    require(n_positive > 0 and n_positive < len(labels), "average precision requires both true classes")
    true_positive = 0; false_positive = 0; previous_recall = 0.0; result = 0.0; index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        true_positive += sum(label == 1 for _, label in ordered[index:end])
        false_positive += sum(label == 0 for _, label in ordered[index:end])
        recall = true_positive / n_positive
        precision = true_positive / (true_positive + false_positive)
        result += (recall - previous_recall) * precision
        previous_recall = recall; index = end
    return result


def calculate_point_metrics(labels: Sequence[int], predictions: Sequence[int], scores: Sequence[float]) -> tuple[dict[str, float], dict[str, float | int]]:
    require(len(labels) == len(predictions) == len(scores) and len(labels) > 0, "metric vector length mismatch")
    tn = sum(label == 0 and predicted == 0 for label, predicted in zip(labels, predictions))
    fp = sum(label == 0 and predicted == 1 for label, predicted in zip(labels, predictions))
    fn = sum(label == 1 and predicted == 0 for label, predicted in zip(labels, predictions))
    tp = sum(label == 1 and predicted == 1 for label, predicted in zip(labels, predictions))
    require(tn + fp == fn + tp and tn + fp > 0, "point metric input is not balanced")
    generated_precision = _divide(tp, tp + fp); generated_recall = _divide(tp, tp + fn)
    generated_f1 = _divide(2 * tp, 2 * tp + fp + fn); human_f1 = _divide(2 * tn, 2 * tn + fp + fn)
    accuracy = _divide(tn + tp, len(labels))
    balanced_accuracy = 0.5 * (_divide(tn, tn + fp) + _divide(tp, tp + fn))
    primary = {"generated_f1": generated_f1, "balanced_accuracy": balanced_accuracy}
    secondary: dict[str, float | int] = {
        "accuracy": accuracy,
        "macro_f1": 0.5 * (human_f1 + generated_f1),
        "roc_auc": _roc_auc(labels, scores),
        "average_precision": _average_precision(labels, scores),
        "generated_precision": generated_precision,
        "generated_recall": generated_recall,
        "predicted_generated_rate": _divide(tp + fp, len(labels)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    require(math.isclose(balanced_accuracy, accuracy, rel_tol=0.0, abs_tol=1e-12), "balanced accuracy differs from accuracy on balanced population")
    return primary, secondary


def compute_metric_record(
    payload: Mapping[str, Any],
    descriptor: Mapping[str, Any],
    metric_implementation_sha256: str,
    *,
    expected_record_ids: Sequence[str] | None = None,
    artifact_path: Path | None = None,
) -> dict[str, Any]:
    labels, predictions, scores = validate_prediction_for_metrics(payload, descriptor, expected_record_ids=expected_record_ids, artifact_path=artifact_path)
    identity = metric_identity_from_prediction(descriptor, metric_implementation_sha256, len(labels))
    primary, secondary = calculate_point_metrics(labels, predictions, scores)
    result: dict[str, Any] = {
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "status": "completed_point_metrics_only",
        "identity": identity,
        "metric_identity_sha256": scientific_hash(identity),
        "primary": primary,
        "secondary": secondary,
        "metric_payload_sha256": "",
    }
    result["metric_payload_sha256"] = canonical_payload_sha256(result, "metric_payload_sha256")
    return validate_metric_record(result, identity)


def canonical_run(prediction_root: Path, output_root: Path) -> dict[str, Any]:
    require_canonical_authorization()
    verify_canonical_authorities()
    require(prediction_root.resolve() == PREDICTION_ROOT.resolve(), "canonical metrics require the authoritative prediction root")
    require(not output_root.exists(), f"canonical metric output already exists: {output_root}")
    descriptors = enumerate_canonical_prediction_descriptors(prediction_root)
    implementation_sha = sha256_file(IMPLEMENTATION)
    expected_identities = []
    for descriptor in descriptors:
        path = descriptor["path"]
        payload = json.loads(path.read_text(encoding="utf-8"))
        record = compute_metric_record(payload, descriptor, implementation_sha, artifact_path=path)
        identity = record["identity"]; expected_identities.append(identity)
        output = output_root / identity["classifier"] / identity["regime"] / f'{record["metric_identity_sha256"]}.json'
        promote_metric_record(record, identity, output)
    inventory = {}
    for path in sorted(output_root.glob("*/*/*.json")):
        value = json.loads(path.read_text(encoding="utf-8")); digest = value["metric_identity_sha256"]
        require(digest not in inventory, "duplicate produced metric identity")
        inventory[digest] = path
    reconciliation = reconcile_metric_artifacts(expected_identities, inventory)
    write_json_exclusive_read_only(output_root / "metric_reconciliation_v1.json", reconciliation)
    return reconciliation


def static_identity_summary(prediction_root: Path) -> dict[str, Any]:
    verify_canonical_authorities()
    descriptors = enumerate_canonical_prediction_descriptors(prediction_root)
    counts = Counter((item["group_identity"]["classifier"], item["group_identity"]["regime"]) for item in descriptors)
    return {
        "status": "PASS",
        "canonical_prediction_values_read": False,
        "canonical_metrics_calculated": False,
        "duplicate_metric_identities": 0,
        "counts": {f"{classifier}:{regime}": counts[(classifier, regime)] for classifier in ("logistic_regression", "linear_svc") for regime in ("seen", "cross_generator", "logo")},
        "combined": len(descriptors),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    static = subparsers.add_parser("static-enumerate")
    static.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    canonical = subparsers.add_parser("canonical")
    canonical.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    canonical.add_argument("--output-root", type=Path, default=METRIC_OUTPUT_ROOT)
    canonical.add_argument("--execution-id", default=PRODUCTION_EXECUTION_ID)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "static-enumerate":
            result = static_identity_summary(args.prediction_root)
        else:
            require(args.execution_id == PRODUCTION_EXECUTION_ID, "canonical execution ID mismatch")
            result = canonical_run(args.prediction_root, args.output_root)
    except (MetricContractError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
