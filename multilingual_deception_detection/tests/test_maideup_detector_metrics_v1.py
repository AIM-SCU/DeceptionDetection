from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compute_maideup_detector_metrics_v1 import (  # noqa: E402
    calculate_point_metrics,
    compute_metric_record,
    require_canonical_authorization,
    validate_prediction_for_metrics,
)
from maideup_detector_metrics_contract_v1 import (  # noqa: E402
    FINAL_METHODOLOGY_FREEZE_SHA256,
    METRIC_SPECIFICATION_SHA256,
    PREDICTION_RECONCILIATION_SHA256,
    PRODUCTION_EXECUTION_ID,
    MetricContractError,
    promote_metric_record,
    reconcile_metric_artifacts,
    scientific_hash,
    sha256_file,
    validate_metric_identity,
    validate_metric_record,
    validate_metric_specification,
)
from maideup_detector_prediction_only_contract_v1 import (  # noqa: E402
    HASH_FIELDS,
    build_prediction_payload,
    prediction_payload_sha256,
)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


EXAMPLES = [
    {"target_id": "t1", "canonical_test_record_id": "h1", "true_label": 0},
    {"target_id": "t1", "canonical_test_record_id": "g1", "true_label": 1},
    {"target_id": "t2", "canonical_test_record_id": "h2", "true_label": 0},
    {"target_id": "t2", "canonical_test_record_id": "g2", "true_label": 1},
]
RECORD_IDS = [item["canonical_test_record_id"] for item in EXAMPLES]
IMPLEMENTATION_SHA = digest("synthetic-metric-implementation")


def group_identity(classifier: str = "logistic_regression", regime: str = "seen") -> dict[str, object]:
    result: dict[str, object] = {field: digest(field) for field in HASH_FIELDS}
    result.update({
        "final_methodology_freeze_sha256": FINAL_METHODOLOGY_FREEZE_SHA256,
        "language": "Chinese",
        "regime": regime,
        "source_generator": "qwen35_9b",
        "target_generator": "qwen35_9b",
        "heldout_generator": None,
        "classifier": classifier,
        "representation": "unmasked_primary",
        "split": "test",
        "execution_run_id": PRODUCTION_EXECUTION_ID,
        "model_identity": "synthetic-model",
    })
    if regime == "cross_generator":
        result["target_generator"] = "gemma3_12b"
    elif regime == "logo":
        result["source_generator"] = None
        result["target_generator"] = "qwen35_9b"
        result["heldout_generator"] = "qwen35_9b"
    return result


def prediction(classifier: str, scores: list[float], regime: str = "seen") -> dict[str, object]:
    return build_prediction_payload(group_identity(classifier, regime), EXAMPLES, scores, [0, 1] if classifier == "logistic_regression" else None)


def descriptor(payload: dict[str, object], artifact_sha: str | None = None) -> dict[str, object]:
    identity = payload["group_identity"]
    return {
        "path": Path("synthetic.json"),
        "group_identity": identity,
        "prediction_group_identity_sha256": payload["group_identity_sha256"],
        "prediction_artifact_sha256": artifact_sha or digest("synthetic-artifact"),
        "prediction_payload_sha256": payload["prediction_payload_sha256"],
    }


def rehash(payload: dict[str, object]) -> None:
    payload["prediction_payload_sha256"] = prediction_payload_sha256(payload)


def metric_record(classifier: str = "logistic_regression", scores: list[float] | None = None, regime: str = "seen") -> dict[str, object]:
    value = prediction(classifier, scores or [0.1, 0.9, 0.2, 0.8], regime)
    return compute_metric_record(value, descriptor(value), IMPLEMENTATION_SHA, expected_record_ids=RECORD_IDS)


class PointMetricArithmeticTests(unittest.TestCase):
    def test_perfect_classification(self) -> None:
        record = metric_record()
        self.assertEqual(record["primary"], {"generated_f1": 1.0, "balanced_accuracy": 1.0})
        for field in ("accuracy", "macro_f1", "roc_auc", "average_precision", "generated_precision", "generated_recall"):
            self.assertEqual(record["secondary"][field], 1.0)
        self.assertEqual({key: record["secondary"][key] for key in ("tn", "fp", "fn", "tp")}, {"tn": 2, "fp": 0, "fn": 0, "tp": 2})

    def test_all_human_predictions_zero_division(self) -> None:
        record = metric_record(scores=[0.1, 0.3, 0.2, 0.4])
        self.assertEqual(record["primary"]["generated_f1"], 0.0)
        self.assertEqual(record["secondary"]["generated_precision"], 0.0)
        self.assertEqual(record["secondary"]["generated_recall"], 0.0)
        self.assertEqual(record["secondary"]["predicted_generated_rate"], 0.0)
        self.assertEqual((record["secondary"]["tn"], record["secondary"]["fp"], record["secondary"]["fn"], record["secondary"]["tp"]), (2, 0, 2, 0))

    def test_all_generated_predictions(self) -> None:
        record = metric_record(scores=[0.6, 0.8, 0.7, 0.9])
        self.assertAlmostEqual(record["primary"]["generated_f1"], 2 / 3)
        self.assertEqual(record["secondary"]["generated_precision"], 0.5)
        self.assertEqual(record["secondary"]["generated_recall"], 1.0)
        self.assertEqual(record["secondary"]["predicted_generated_rate"], 1.0)
        self.assertEqual((record["secondary"]["tn"], record["secondary"]["fp"], record["secondary"]["fn"], record["secondary"]["tp"]), (0, 2, 0, 2))

    def test_mixed_errors_all_metrics(self) -> None:
        record = metric_record(scores=[0.1, 0.2, 0.8, 0.9])
        self.assertEqual(record["primary"], {"generated_f1": 0.5, "balanced_accuracy": 0.5})
        self.assertEqual(record["secondary"]["accuracy"], 0.5)
        self.assertEqual(record["secondary"]["macro_f1"], 0.5)
        self.assertEqual(record["secondary"]["roc_auc"], 0.75)
        self.assertAlmostEqual(record["secondary"]["average_precision"], 5 / 6)
        self.assertEqual(record["secondary"]["generated_precision"], 0.5)
        self.assertEqual(record["secondary"]["generated_recall"], 0.5)
        self.assertEqual(record["secondary"]["predicted_generated_rate"], 0.5)
        self.assertEqual((record["secondary"]["tn"], record["secondary"]["fp"], record["secondary"]["fn"], record["secondary"]["tp"]), (1, 1, 1, 1))

    def test_ranking_uses_scores_not_identical_predictions(self) -> None:
        good = metric_record(scores=[0.1, 0.3, 0.2, 0.4])
        bad = metric_record(scores=[0.3, 0.1, 0.4, 0.2])
        self.assertEqual(good["secondary"]["predicted_generated_rate"], bad["secondary"]["predicted_generated_rate"])
        self.assertGreater(good["secondary"]["roc_auc"], bad["secondary"]["roc_auc"])
        self.assertGreater(good["secondary"]["average_precision"], bad["secondary"]["average_precision"])

    def test_lr_probability_is_ranking_score(self) -> None:
        record = metric_record(scores=[0.1, 0.2, 0.3, 0.4])
        self.assertEqual(record["secondary"]["roc_auc"], 0.75)

    def test_svc_raw_decision_function_is_ranking_score(self) -> None:
        record = metric_record("linear_svc", [-4.0, -3.0, -2.0, -1.0])
        self.assertEqual(record["secondary"]["roc_auc"], 0.75)

    def test_auc_ties_receive_average_rank(self) -> None:
        primary, secondary = calculate_point_metrics([0, 1, 0, 1], [0, 0, 0, 0], [-1.0, -1.0, -1.0, -1.0])
        self.assertEqual(primary["balanced_accuracy"], 0.5)
        self.assertEqual(secondary["roc_auc"], 0.5)
        self.assertEqual(secondary["average_precision"], 0.5)

    def test_balanced_accuracy_equals_accuracy(self) -> None:
        record = metric_record(scores=[0.1, 0.2, 0.8, 0.9])
        self.assertEqual(record["primary"]["balanced_accuracy"], record["secondary"]["accuracy"])

    def test_confusion_count_sum(self) -> None:
        record = metric_record(scores=[0.1, 0.2, 0.8, 0.9])
        self.assertEqual(sum(record["secondary"][key] for key in ("tn", "fp", "fn", "tp")), record["identity"]["n_rows"])


class FailClosedPredictionTests(unittest.TestCase):
    def assert_rejected(self, payload: dict[str, object], expected_ids: list[str] | None = None) -> None:
        with self.assertRaises(MetricContractError):
            validate_prediction_for_metrics(payload, descriptor(payload), expected_record_ids=expected_ids)

    def test_missing_prediction_rows(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8]); value["rows"] = value["rows"][:-2]; value["row_count"] = 2; rehash(value)
        self.assert_rejected(value, RECORD_IDS)

    def test_extra_prediction_rows(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8]); extra = copy.deepcopy(value["rows"][0]); extra["canonical_test_record_id"] = "extra"; value["rows"].append(extra); value["row_count"] = 5; rehash(value)
        self.assert_rejected(value, RECORD_IDS)

    def test_duplicate_prediction_record(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8]); value["rows"][1]["canonical_test_record_id"] = value["rows"][0]["canonical_test_record_id"]; rehash(value)
        self.assert_rejected(value)

    def test_invalid_true_label(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8]); value["rows"][0]["true_label"] = 2; rehash(value)
        self.assert_rejected(value)

    def test_invalid_predicted_class(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8]); value["rows"][0]["predicted_class"] = 2; rehash(value)
        self.assert_rejected(value)

    def test_missing_lr_probability(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8]); del value["rows"][0]["probability_generated"]; rehash(value)
        self.assert_rejected(value)

    def test_lr_probability_outside_range(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8]); value["rows"][0]["probability_generated"] = -0.1; rehash(value)
        self.assert_rejected(value)

    def test_nonfinite_lr_probability(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8]); value["rows"][0]["probability_generated"] = math.inf; rehash(value)
        self.assert_rejected(value)

    def test_invalid_lr_class_order(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8]); value["rows"][0]["classifier_class_ordering"] = [1, 0]; rehash(value)
        self.assert_rejected(value)

    def test_missing_svc_score(self) -> None:
        value = prediction("linear_svc", [-1.0, 1.0, -2.0, 2.0]); del value["rows"][0]["decision_function_score"]; rehash(value)
        self.assert_rejected(value)

    def test_nonfinite_svc_score(self) -> None:
        value = prediction("linear_svc", [-1.0, 1.0, -2.0, 2.0]); value["rows"][0]["decision_function_score"] = math.nan; rehash(value)
        self.assert_rejected(value)

    def test_svc_probability_masquerade(self) -> None:
        value = prediction("linear_svc", [-1.0, 1.0, -2.0, 2.0]); value["rows"][0]["probability_generated"] = 0.2; rehash(value)
        self.assert_rejected(value)

    def test_one_class_only_group(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8])
        for row in value["rows"]: row["true_label"] = 0
        rehash(value); self.assert_rejected(value)

    def test_payload_hash_mismatch(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8]); value["prediction_payload_sha256"] = digest("wrong")
        self.assert_rejected(value)

    def test_prediction_artifact_hash_mismatch(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.json"; path.write_text(json.dumps(value) + "\n"); path.chmod(0o444)
            with self.assertRaises(MetricContractError):
                validate_prediction_for_metrics(value, descriptor(value, digest("wrong")), artifact_path=path)

    def test_mutable_prediction_artifact(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.json"; path.write_text(json.dumps(value) + "\n"); path.chmod(0o644)
            with self.assertRaises(MetricContractError):
                validate_prediction_for_metrics(value, descriptor(value, sha256_file(path)), artifact_path=path)


class IdentityAndImmutabilityTests(unittest.TestCase):
    def test_metric_specification_reproduces(self) -> None:
        self.assertEqual(validate_metric_specification()["specification_payload_sha256"], "4b7b6b5776f76b86544257fa6d8a44e262bf8a5c5edb8acdd513beb5482805d0")

    def test_human_generated_class_order_is_explicit(self) -> None:
        value = prediction("logistic_regression", [0.1, 0.9, 0.2, 0.8])
        self.assertTrue(all(row["classifier_class_ordering"] == [0, 1] for row in value["rows"]))

    def test_wrong_execution_id_rejected(self) -> None:
        identity = copy.deepcopy(metric_record()["identity"]); identity["production_execution_id"] = "wrong"
        with self.assertRaises(MetricContractError): validate_metric_identity(identity)

    def test_wrong_prediction_hash_rejected(self) -> None:
        identity = copy.deepcopy(metric_record()["identity"]); identity["prediction_artifact_sha256"] = "wrong"
        with self.assertRaises(MetricContractError): validate_metric_identity(identity)

    def test_wrong_methodology_freeze_rejected(self) -> None:
        identity = copy.deepcopy(metric_record()["identity"]); identity["final_methodology_freeze_sha256"] = digest("wrong")
        with self.assertRaises(MetricContractError): validate_metric_identity(identity)

    def test_wrong_classifier_rejected(self) -> None:
        identity = copy.deepcopy(metric_record()["identity"]); identity["classifier"] = "random_forest"
        with self.assertRaises(MetricContractError): validate_metric_identity(identity)

    def test_inconsistent_seen_regime_rejected(self) -> None:
        identity = copy.deepcopy(metric_record()["identity"]); identity["target_generator"] = "gemma3_12b"
        with self.assertRaises(MetricContractError): validate_metric_identity(identity)

    def test_inconsistent_cross_generator_regime_rejected(self) -> None:
        identity = copy.deepcopy(metric_record(regime="cross_generator")["identity"]); identity["target_generator"] = identity["source_generator"]
        with self.assertRaises(MetricContractError): validate_metric_identity(identity)

    def test_invalid_logo_heldout_identity_rejected(self) -> None:
        identity = copy.deepcopy(metric_record(regime="logo")["identity"]); identity["source_generator"] = "qwen35_9b"
        with self.assertRaises(MetricContractError): validate_metric_identity(identity)

    def test_duplicate_metric_identity_rejected(self) -> None:
        identity = metric_record()["identity"]
        with self.assertRaises(MetricContractError): reconcile_metric_artifacts([identity] * 1440, {})

    def test_nonfinite_metric_rejected(self) -> None:
        record = metric_record(); record["primary"]["generated_f1"] = math.nan
        with self.assertRaises(MetricContractError): validate_metric_record(record)

    def test_out_of_range_metric_rejected(self) -> None:
        record = metric_record(); record["secondary"]["roc_auc"] = 1.1
        with self.assertRaises(MetricContractError): validate_metric_record(record)

    def test_confusion_inconsistency_rejected(self) -> None:
        record = metric_record(); record["secondary"]["tp"] += 1
        with self.assertRaises(MetricContractError): validate_metric_record(record)

    def test_atomic_read_only_promotion_and_no_overwrite(self) -> None:
        record = metric_record(); identity = record["identity"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f'{record["metric_identity_sha256"]}.json'
            promote_metric_record(record, identity, path)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o444)
            with self.assertRaises(MetricContractError): promote_metric_record(record, identity, path)

    def test_canonical_authorization_fails_closed(self) -> None:
        with self.assertRaises(MetricContractError): require_canonical_authorization({})
        require_canonical_authorization({"MAIDEUP_DETECTOR_METRICS_AUTHORIZED": "YES"})

    def test_metric_modules_have_no_fit_transform_or_raw_test_loader_calls(self) -> None:
        forbidden = {"fit", "fit_transform", "transform", "load_test_input", "infer_prediction_group", "predict", "predict_proba", "decision_function"}
        for filename in ("compute_maideup_detector_metrics_v1.py", "maideup_detector_metrics_contract_v1.py", "reconcile_maideup_detector_metrics_v1.py"):
            tree = ast.parse((ROOT / "scripts" / filename).read_text(encoding="utf-8"))
            calls = {ast.unparse(node.func).split(".")[-1] for node in ast.walk(tree) if isinstance(node, ast.Call)}
            self.assertFalse(calls & forbidden, (filename, calls & forbidden))

if __name__ == "__main__":
    unittest.main()
