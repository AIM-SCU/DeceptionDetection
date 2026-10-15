from __future__ import annotations

import ast
import copy
import hashlib
import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from maideup_detector_prediction_only_contract_v1 import (  # noqa: E402
    BACKENDS,
    CLASSIFIERS,
    LANGUAGES,
    PredictionContractError,
    build_expected_group_identities,
    promote_prediction_payload,
    reconcile_prediction_artifacts,
    scientific_hash,
    validate_prediction_payload,
)
from run_maideup_detector_prediction_only_v1 import infer_prediction_group  # noqa: E402


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def nested_keys(value: object) -> set[str]:
    """Collect schema keys without interpreting opaque string values."""
    if isinstance(value, dict):
        result = {str(key).lower() for key in value}
        for child in value.values():
            result.update(nested_keys(child))
        return result
    if isinstance(value, list):
        result: set[str] = set()
        for child in value:
            result.update(nested_keys(child))
        return result
    return set()


def bindings() -> tuple[dict[str, str], dict[tuple[str, str, str], dict[str, str]], dict[tuple[str, str], dict[str, str]]]:
    common = {
        "final_methodology_freeze_sha256": digest("methodology"),
        "release_manifest_sha256": digest("release"),
        "eligibility_overlay_sha256": digest("overlay"),
        "matched_population_sha256": digest("matched"),
        "target_population_sha256": digest("target"),
        "runner_sha256": digest("runner"),
        "validator_sha256": digest("validator"),
        "inference_adapter_sha256": digest("inference-adapter"),
        "production_contract_sha256": digest("production-contract"),
    }
    models = {}
    for classifier in CLASSIFIERS:
        for language in LANGUAGES:
            for source in BACKENDS:
                for key in (f"source:{source}", f"logo:{source}"):
                    prefix = f"{classifier}:{language}:{key}"
                    models[(classifier, language, key)] = {
                        "training_population_sha256": digest(prefix + ":training"),
                        "model_artifact_sha256": digest(prefix + ":model"),
                        "vectorizer_artifact_sha256": digest(prefix + ":vectorizer"),
                        "vectorizer_configuration_sha256": digest(prefix + ":vectorizer-config"),
                        "classifier_configuration_sha256": digest(prefix + ":classifier-config"),
                    }
    tests = {
        (language, target): {
            "test_split_identity_sha256": digest(f"{language}:{target}:split"),
            "test_population_sha256": digest(f"{language}:{target}:population"),
            "test_record_order_sha256": digest(f"{language}:{target}:record-order"),
            "test_target_order_sha256": digest(f"{language}:{target}:target-order"),
        }
        for language in LANGUAGES for target in BACKENDS
    }
    return common, models, tests


def identity(classifier: str) -> dict[str, object]:
    common, models, tests = bindings()
    return next(
        item for item in build_expected_group_identities(common, models, tests, "synthetic-run")
        if item["classifier"] == classifier and item["language"] == "Chinese"
        and item["regime"] == "seen" and item["source_generator"] == "qwen35_9b"
    )


EXAMPLES = [
    {"target_id": "target-1", "canonical_test_record_id": "human-1", "true_label": 0},
    {"target_id": "target-1", "canonical_test_record_id": "generated-1", "true_label": 1},
]


class DummyLR:
    classes_ = np.asarray([0, 1])

    def predict_proba(self, matrix):  # type: ignore[no-untyped-def]
        return np.asarray([[0.1, 0.9], [0.9, 0.1]])


class DummySVC:
    def decision_function(self, matrix):  # type: ignore[no-untyped-def]
        return np.asarray([2.5, -0.75])


class PredictionOnlyContractTests(unittest.TestCase):
    def test_exact_group_grid_is_1440_with_seen_not_additional(self) -> None:
        common, models, tests = bindings()
        rows = build_expected_group_identities(common, models, tests, "synthetic-run")
        self.assertEqual(len(rows), 1440)
        self.assertEqual(len({scientific_hash(row) for row in rows}), 1440)
        for classifier in CLASSIFIERS:
            selected = [row for row in rows if row["classifier"] == classifier]
            self.assertEqual(len(selected), 720)
            self.assertEqual(sum(row["regime"] == "seen" for row in selected), 80)
            self.assertEqual(sum(row["regime"] == "cross_generator" for row in selected), 560)
            self.assertEqual(sum(row["regime"] == "logo" for row in selected), 80)

    def test_inference_runner_imports_no_performance_helpers(self) -> None:
        path = ROOT / "scripts/run_maideup_detector_prediction_only_v1.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imports = []
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.Call):
                calls.append(ast.unparse(node.func))
        self.assertFalse(any("metric" in name.lower() for name in imports + calls))

    def test_lr_persists_raw_probability_ordering_and_never_compares_label(self) -> None:
        payload = infer_prediction_group(DummyLR(), object(), identity("logistic_regression"), EXAMPLES)
        rows = payload["rows"]
        self.assertEqual([row["probability_generated"] for row in rows], [0.9, 0.1])
        self.assertTrue(all(row["classifier_class_ordering"] == [0, 1] for row in rows))
        self.assertEqual([row["predicted_class"] for row in rows], [1, 0])
        self.assertEqual([row["true_label"] for row in rows], [0, 1])
        validate_prediction_payload(payload, identity("logistic_regression"), EXAMPLES)
        observed_keys = nested_keys(payload)
        for forbidden in ("is_correct", "confusion", "accuracy", "f1", "roc_auc", '"tp"', '"fp"', '"tn"', '"fn"'):
            self.assertNotIn(forbidden.strip('"'), observed_keys)

    def test_svc_persists_raw_decision_scores_without_probability(self) -> None:
        payload = infer_prediction_group(DummySVC(), object(), identity("linear_svc"), EXAMPLES)
        rows = payload["rows"]
        self.assertEqual([row["decision_function_score"] for row in rows], [2.5, -0.75])
        self.assertEqual([row["predicted_class"] for row in rows], [1, 0])
        self.assertNotIn("probability", json.dumps(payload).lower())
        self.assertNotIn("calibrat", json.dumps(payload).lower())
        validate_prediction_payload(payload, identity("linear_svc"), EXAMPLES)

    def test_payload_contains_complete_later_analysis_inputs_without_summary(self) -> None:
        for classifier, model in (("logistic_regression", DummyLR()), ("linear_svc", DummySVC())):
            payload = infer_prediction_group(model, object(), identity(classifier), EXAMPLES)
            for row in payload["rows"]:
                self.assertIn("canonical_test_record_id", row)
                self.assertIn("target_id", row)
                self.assertIn("true_label", row)
                self.assertIn("predicted_class", row)
                self.assertTrue("probability_generated" in row or "decision_function_score" in row)

    def test_static_forbidden_field_validator_rejects_performance_output(self) -> None:
        expected = identity("logistic_regression")
        payload = infer_prediction_group(DummyLR(), object(), expected, EXAMPLES)
        for field in ("is_correct", "accuracy", "f1_generated", "confusion_matrix_counts", "tp"):
            altered = copy.deepcopy(payload)
            altered["rows"][0][field] = 1
            with self.subTest(field=field), self.assertRaisesRegex(PredictionContractError, "forbidden performance field"):
                validate_prediction_payload(altered, expected, EXAMPLES)

    def test_frozen_threshold_and_boundary_fail_closed(self) -> None:
        for classifier, model in (("logistic_regression", DummyLR()), ("linear_svc", DummySVC())):
            expected = identity(classifier)
            payload = infer_prediction_group(model, object(), expected, EXAMPLES)
            payload["rows"][0]["predicted_class"] = 0
            payload["prediction_payload_sha256"] = "0" * 64
            with self.subTest(classifier=classifier), self.assertRaises(PredictionContractError):
                validate_prediction_payload(payload, expected, EXAMPLES)

    def test_atomic_promotion_is_read_only_and_refuses_overwrite(self) -> None:
        expected = identity("linear_svc")
        payload = infer_prediction_group(DummySVC(), object(), expected, EXAMPLES)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "prediction.json"
            promote_prediction_payload(payload, expected, EXAMPLES, path)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o444)
            with self.assertRaises(PredictionContractError):
                promote_prediction_payload(payload, expected, EXAMPLES, path)

    def test_reconciliation_checks_completeness_without_performance(self) -> None:
        common, models, tests = bindings()
        identities = build_expected_group_identities(common, models, tests, "synthetic-run")
        expected = [(item, EXAMPLES) for item in identities]
        report = reconcile_prediction_artifacts(expected, {})
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(len(report["missing_group_identities"]), 1440)
        self.assertEqual(report["completed_valid_groups"], 0)
        self.assertFalse(report["performance_calculated"])
        observed_keys = nested_keys(report)
        for forbidden in ("f1", "accuracy", "auc", "precision", "recall", "confusion"):
            self.assertNotIn(forbidden, observed_keys)


if __name__ == "__main__":
    unittest.main()
