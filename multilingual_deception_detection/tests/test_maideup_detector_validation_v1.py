from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from maideup_detector_protocol_v2 import (  # noqa: E402
    LABELS,
    LOGISTIC_REGRESSION_CONFIG,
    VECTORIZER_CONFIG,
    scientific_hash,
)
from maideup_detector_validation_contract_v1 import (  # noqa: E402
    CandidateComparison,
    ExpectedHashes,
    SCHEMA_VERSION,
    SCIENTIFIC_METRICS,
    build_lowercase_decision,
    choose_c,
    choose_lowercase,
    compute_validation_metrics,
    expected_static_identity,
    generated_ranking_scores,
    load_required_lowercase_decision,
    promote_bundle,
    qualifies_for_replacement,
    reconcile_namespace,
    replacement_criteria,
    result_payload_sha256,
    stage1_cell,
    validate_completed_result,
    validate_lowercase_decision,
)


def comparison(
    candidate: float | bool = 0.1,
    f1: float = 0.005,
    accuracy: float = -0.005,
    languages: tuple[float, ...] = (0.001,) * 6 + (0.0,) * 4,
) -> CandidateComparison:
    return CandidateComparison(candidate, f1, accuracy, languages)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


HASHES = ExpectedHashes(*[digest(f"hash-{index}") for index in range(9)])


def fixture_population(task_index: int) -> dict[str, object]:
    return {
        "backend_train_split_sha256": digest(f"train-split-{task_index % 80}"),
        "backend_validation_split_sha256": digest(f"validation-split-{task_index % 80}"),
        "training_population_sha256": digest(f"train-pop-{task_index % 80}"),
        "validation_population_sha256": digest(f"validation-pop-{task_index % 80}"),
        "training_record_identity_sha256": digest(f"train-records-{task_index % 80}"),
        "validation_record_identity_sha256": digest(f"validation-records-{task_index % 80}"),
        "train_targets": 1,
        "validation_targets": 1,
        "train_rows": 2,
        "validation_rows": 2,
        "train_labels": [0, 1],
        "validation_labels": [0, 1],
    }


def write_fixture_bundle(bundle: Path, task_index: int) -> dict[str, object]:
    bundle.mkdir(parents=True)
    train = sparse.csr_matrix([[1.0, 0.0], [0.0, 1.0]])
    validation = sparse.csr_matrix([[1.0, 0.0], [0.0, 1.0]])
    sparse.save_npz(bundle / "train_tfidf.npz", train)
    sparse.save_npz(bundle / "validation_tfidf.npz", validation)
    np.save(bundle / "train_labels.npy", np.asarray([0, 1], dtype=np.int8), allow_pickle=False)
    np.save(bundle / "validation_labels.npy", np.asarray([0, 1], dtype=np.int8), allow_pickle=False)
    np.save(bundle / "validation_predictions.npy", np.asarray([0, 1], dtype=np.int8), allow_pickle=False)
    np.save(bundle / "validation_generated_scores.npy", np.asarray([0.1, 0.9]), allow_pickle=False)
    vocabulary = {"canonical_form": "sorted_feature_index_pairs_v1", "vocabulary": [["abc", 0], ["bcd", 1]]}
    (bundle / "vocabulary.json").write_text(json.dumps(vocabulary), encoding="utf-8")
    vectorizer = dict(VECTORIZER_CONFIG)
    vectorizer["lowercase"] = stage1_cell(task_index)[2]
    classifier = dict(LOGISTIC_REGRESSION_CONFIG)
    population = fixture_population(task_index)
    identity = {
        **expected_static_identity(task_index, HASHES),
        "backend_train_split_sha256": population["backend_train_split_sha256"],
        "backend_validation_split_sha256": population["backend_validation_split_sha256"],
        "vectorizer_configuration_sha256": digest("unused"),
        "classifier_configuration_sha256": digest("unused"),
        "training_population_sha256": population["training_population_sha256"],
        "validation_population_sha256": population["validation_population_sha256"],
        "vocabulary_sha256": scientific_hash(vocabulary),
        "training_record_identity_sha256": population["training_record_identity_sha256"],
        "validation_record_identity_sha256": population["validation_record_identity_sha256"],
    }
    identity["vectorizer_configuration_sha256"] = scientific_hash(vectorizer)
    identity["classifier_configuration_sha256"] = scientific_hash(classifier)
    metrics, counts = compute_validation_metrics([0, 1], [0, 1], [0.1, 0.9])
    artifacts = []
    for name in (
        "train_tfidf.npz", "validation_tfidf.npz", "train_labels.npy", "validation_labels.npy",
        "validation_predictions.npy", "validation_generated_scores.npy", "vocabulary.json",
    ):
        path = bundle / name
        artifacts.append({"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size})
    result: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "identity": identity,
        "identity_sha256": scientific_hash(identity),
        "population": {"train_targets": 1, "validation_targets": 1, "train_rows": 2, "validation_rows": 2},
        "vectorizer_configuration": vectorizer,
        "classifier_configuration": classifier,
        "fit_provenance": {
            "fit_status": "converged",
            "convergence_state": "valid",
            "n_iter_": [4],
            "warnings": [],
            "fit_time_seconds": 0.01,
        },
        "validation_metrics": metrics,
        "confusion_matrix_counts": counts,
        "cache_artifacts": artifacts,
        "execution": {
            "peak_rss_bytes": 1024,
            "test_text_loaded": False,
            "test_labels_loaded": False,
            "test_features_calculated": False,
            "test_metrics_computed": False,
        },
        "valid_for_aggregation": True,
        "result_payload_sha256": "",
    }
    result["result_payload_sha256"] = result_payload_sha256(result)
    (bundle / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return result


class MetricContractTests(unittest.TestCase):
    def test_generated_is_positive_class(self) -> None:
        self.assertEqual(LABELS, {"HUMAN": 0, "GENERATED": 1})

    def test_generated_f1_precision_recall_and_accuracy(self) -> None:
        metrics, counts = compute_validation_metrics(
            [0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.7, 0.8, 0.9]
        )
        self.assertEqual(counts, {"TP": 2, "FP": 1, "TN": 1, "FN": 0})
        self.assertAlmostEqual(metrics["f1_generated"], 0.8)
        self.assertAlmostEqual(metrics["precision_generated"], 2 / 3)
        self.assertAlmostEqual(metrics["recall_generated"], 1.0)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertEqual(tuple(metrics), SCIENTIFIC_METRICS)

    def test_lr_roc_auc_uses_generated_probability(self) -> None:
        class FakeLR:
            classes_ = np.asarray([1, 0])

            def predict_proba(self, matrix):  # type: ignore[no-untyped-def]
                return np.asarray([[0.1, 0.9], [0.2, 0.8], [0.8, 0.2], [0.9, 0.1]])

        scores = generated_ranking_scores("logistic_regression", FakeLR(), None)
        self.assertEqual(scores.tolist(), [0.1, 0.2, 0.8, 0.9])
        metrics, _ = compute_validation_metrics([0, 0, 1, 1], scores >= 0.5, scores)
        self.assertEqual(metrics["roc_auc"], 1.0)

    def test_svc_roc_auc_uses_uncalibrated_decision_function(self) -> None:
        class FakeSVC:
            def decision_function(self, matrix):  # type: ignore[no-untyped-def]
                return np.asarray([-2.0, -1.0, 1.0, 2.0])

            def predict_proba(self, matrix):  # pragma: no cover
                raise AssertionError("SVC probability calibration is forbidden")

        scores = generated_ranking_scores("linear_svc", FakeSVC(), None)
        metrics, _ = compute_validation_metrics([0, 0, 1, 1], scores >= 0, scores)
        self.assertEqual(scores.tolist(), [-2.0, -1.0, 1.0, 2.0])
        self.assertEqual(metrics["roc_auc"], 1.0)


class ProspectiveSelectionRuleTests(unittest.TestCase):
    def test_f1_improvement_boundary_is_inclusive(self) -> None:
        self.assertTrue(qualifies_for_replacement(comparison(f1=0.005)))
        self.assertFalse(qualifies_for_replacement(comparison(f1=0.005 - 1e-12)))

    def test_accuracy_guardrail_boundary_is_inclusive(self) -> None:
        self.assertTrue(qualifies_for_replacement(comparison(accuracy=-0.005)))
        self.assertFalse(qualifies_for_replacement(comparison(accuracy=-0.005 - 1e-12)))

    def test_six_of_ten_positive_language_boundary(self) -> None:
        six = (0.001,) * 6 + (0.0,) * 4
        five = (0.001,) * 5 + (0.0,) * 5
        self.assertTrue(qualifies_for_replacement(comparison(languages=six)))
        self.assertFalse(qualifies_for_replacement(comparison(languages=five)))

    def test_language_degradation_boundary_is_inclusive(self) -> None:
        boundary = (0.01,) * 6 + (0.0,) * 3 + (-0.01,)
        below = (0.01,) * 6 + (0.0,) * 3 + (-0.010000000001,)
        self.assertTrue(qualifies_for_replacement(comparison(languages=boundary)))
        self.assertFalse(qualifies_for_replacement(comparison(languages=below)))

    def test_lowercase_default_retained_if_any_criterion_fails(self) -> None:
        self.assertTrue(choose_lowercase(True, comparison(candidate=False, f1=0.0049)))
        self.assertFalse(choose_lowercase(True, comparison(candidate=False)))

    def test_c_f1_tie_below_0_001_uses_distance_then_smaller_c(self) -> None:
        candidates = [comparison(candidate=0.1, f1=0.0100), comparison(candidate=10.0, f1=0.0105)]
        self.assertEqual(choose_c(1.0, candidates), 0.1)

    def test_c_f1_difference_exactly_0_001_is_not_a_tie(self) -> None:
        candidates = [comparison(candidate=0.1, f1=0.0100), comparison(candidate=10.0, f1=0.0110)]
        self.assertEqual(choose_c(1.0, candidates), 10.0)

    def test_default_c_retained_when_no_alternative_qualifies(self) -> None:
        self.assertEqual(choose_c(1.0, [comparison(candidate=0.1, accuracy=-0.006)]), 1.0)

    def test_balanced_accuracy_is_not_accepted_by_decision_api(self) -> None:
        self.assertNotIn("balanced", str(inspect.signature(CandidateComparison)))
        with self.assertRaises(TypeError):
            CandidateComparison(  # type: ignore[call-arg]
                candidate=0.1,
                mean_f1_generated_delta=0.01,
                mean_accuracy_delta=0.0,
                language_mean_f1_deltas=(0.01,) * 10,
                balanced_accuracy_delta=1.0,
            )

    def test_no_unlisted_metric_can_affect_selection(self) -> None:
        criteria = replacement_criteria(comparison())
        self.assertEqual(
            set(criteria),
            {
                "mean_f1_generated_delta_at_least_0_005",
                "mean_accuracy_delta_at_least_minus_0_005",
                "positive_language_mean_f1_delta_at_least_6_of_10",
                "no_language_mean_f1_delta_below_minus_0_01",
            },
        )


class StageDesignTests(unittest.TestCase):
    def test_stage1_grid_endpoints_and_lowercase_blocks(self) -> None:
        self.assertEqual(stage1_cell(0), ("Chinese", "qwen35_9b", True))
        self.assertEqual(stage1_cell(79), ("Turkish", "pangea_7b", True))
        self.assertEqual(stage1_cell(80), ("Chinese", "qwen35_9b", False))
        self.assertEqual(stage1_cell(159), ("Turkish", "pangea_7b", False))
        with self.assertRaises(Exception):
            stage1_cell(160)

    def test_stage1_grid_is_complete_unique_and_paired(self) -> None:
        cells = [stage1_cell(index) for index in range(160)]
        self.assertEqual(len(cells), len(set(cells)), 160)
        pairs = {(language, source) for language, source, _ in cells}
        self.assertEqual(len(pairs), 80)
        for pair in pairs:
            self.assertEqual(
                {lowercase for language, source, lowercase in cells if (language, source) == pair},
                {True, False},
            )
        self.assertEqual(cells, [stage1_cell(index) for index in range(160)])

    def test_canary_index_and_task_mapping_are_environment_independent(self) -> None:
        expected = ("Russian", "command_r7b", False)
        self.assertEqual(stage1_cell(141), expected)
        prior = os.environ.get("SLURM_ARRAY_TASK_ID")
        os.environ["SLURM_ARRAY_TASK_ID"] = "0"
        try:
            self.assertEqual(stage1_cell(141), expected)
        finally:
            if prior is None:
                os.environ.pop("SLURM_ARRAY_TASK_ID", None)
            else:
                os.environ["SLURM_ARRAY_TASK_ID"] = prior

    def test_lowercase_cache_identities_cannot_collide(self) -> None:
        true_identity = expected_static_identity(61, HASHES)
        false_identity = expected_static_identity(141, HASHES)
        self.assertEqual((true_identity["language"], true_identity["source_generator"]), ("Russian", "command_r7b"))
        self.assertEqual((false_identity["language"], false_identity["source_generator"]), ("Russian", "command_r7b"))
        self.assertNotEqual(scientific_hash(true_identity), scientific_hash(false_identity))

    def test_machine_protocol_freezes_staged_counts_metrics_and_rule(self) -> None:
        protocol = json.loads((ROOT / "configs/maideup_detector_final_protocol_v1.json").read_text())
        design = protocol["validation_only_methodology"]["staged_smallest_sufficient_design"]
        self.assertEqual(
            {key: design[key] for key in ("tfidf_fits", "total_unique_logistic_regression_fits", "linear_svc_fits", "total_classifier_fits", "validation_evaluation_cells")},
            {
                "tfidf_fits": 160,
                "total_unique_logistic_regression_fits": 480,
                "linear_svc_fits": 240,
                "total_classifier_fits": 720,
                "validation_evaluation_cells": 720,
            },
        )
        self.assertEqual(tuple(protocol["metrics"]["scientific_reporting_metrics_exactly"]), SCIENTIFIC_METRICS)
        self.assertFalse(protocol["metrics"]["balanced_accuracy_in_selection_or_five_metric_contract"])
        self.assertEqual(protocol["validation_only_methodology"]["selection_rule_status"], "FROZEN_PROSPECTIVE_BEFORE_EXECUTION")

    def test_stage1_wrapper_is_guarded_unsubmitted_and_hash_bound(self) -> None:
        wrapper = (ROOT / "slurm/run_maideup_detector_validation_stage1_v1.sbatch").read_text()
        self.assertIn("#SBATCH --array=0-159%8", wrapper)
        self.assertIn("#SBATCH --cpus-per-task=1", wrapper)
        self.assertIn("#SBATCH --mem=8G", wrapper)
        self.assertIn("#SBATCH --time=01:00:00", wrapper)
        self.assertIn('MAIDEUP_VALIDATION_STAGE1_AUTHORIZED:-}', wrapper)
        self.assertIn("MAIDEUP_VALIDATION_STAGE1_OUTPUT_ROOT", wrapper)
        self.assertNotIn("sbatch ", wrapper)
        bindings = {
            "EXPECTED_PROTOCOL_CONFIG_SHA256": ROOT / "configs/maideup_detector_final_protocol_v1.json",
            "EXPECTED_PROTOCOL_MODULE_SHA256": ROOT / "scripts/maideup_detector_protocol_v2.py",
            "EXPECTED_VALIDATION_RUNNER_SHA256": ROOT / "scripts/run_maideup_detector_validation_stage1_v1.py",
            "EXPECTED_RESULT_CONTRACT_SHA256": ROOT / "scripts/maideup_detector_validation_contract_v1.py",
        }
        for variable, path in bindings.items():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertIn(f"{variable}={digest}", wrapper)


class BundleAndReconciliationTests(unittest.TestCase):
    def test_validated_bundle_promotes_atomically_and_corruption_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            result = write_fixture_bundle(source, 0)
            expected = fixture_population(0)
            self.assertEqual(validate_completed_result(result, 0, HASHES, source, expected)["status"], "completed")
            final = root / "output" / "cell_000"
            promote_bundle(source, final, 0, HASHES, expected)
            self.assertTrue((final / "result.json").is_file())
            (source / "train_labels.npy").write_bytes(b"corrupt")
            with self.assertRaises(Exception):
                validate_completed_result(result, 0, HASHES, source, expected)

    def test_validator_rejects_effective_config_and_convergence_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle"
            result = write_fixture_bundle(bundle, 0)
            expected = fixture_population(0)
            wrong_classifier = copy.deepcopy(result)
            wrong_classifier["classifier_configuration"]["C"] = 10.0
            wrong_classifier["identity"]["classifier_configuration_sha256"] = scientific_hash(
                wrong_classifier["classifier_configuration"]
            )
            wrong_classifier["identity_sha256"] = scientific_hash(wrong_classifier["identity"])
            wrong_classifier["result_payload_sha256"] = result_payload_sha256(wrong_classifier)
            with self.assertRaises(Exception):
                validate_completed_result(wrong_classifier, 0, HASHES, bundle, expected)
            unconverged = copy.deepcopy(result)
            unconverged["fit_provenance"]["n_iter_"] = [2000]
            unconverged["result_payload_sha256"] = result_payload_sha256(unconverged)
            with self.assertRaises(Exception):
                validate_completed_result(unconverged, 0, HASHES, bundle, expected)

    def test_160_cell_reconciliation_and_decision_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for task_index in range(160):
                write_fixture_bundle(root / f"cell_{task_index:03d}", task_index)
            report, results = reconcile_namespace(root, HASHES, fixture_population)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["completed_valid_cells"], 160)
            for key in (
                "missing_cells", "malformed_cells", "scientific_hash_mismatches",
                "implementation_hash_mismatches", "cache_mismatches", "invalid_convergence_cells",
                "unexpected_entries", "failure_artifacts", "duplicate_identities",
            ):
                self.assertEqual(report[key], [])
            first = build_lowercase_decision(results, HASHES.protocol_config_sha256)
            second = build_lowercase_decision(list(reversed(results)), HASHES.protocol_config_sha256)
            self.assertTrue(first["selected_lowercase"])
            self.assertEqual(first, second)
            self.assertEqual(
                validate_lowercase_decision(first, results, HASHES.protocol_config_sha256),
                first,
            )
            decision_path = root / "lowercase_decision.json"
            decision_path.write_text(json.dumps(first), encoding="utf-8")
            self.assertEqual(
                load_required_lowercase_decision(decision_path, results, HASHES.protocol_config_sha256),
                first,
            )
            first["selected_lowercase"] = False
            with self.assertRaises(Exception):
                validate_lowercase_decision(first, results, HASHES.protocol_config_sha256)
            with self.assertRaises(Exception):
                build_lowercase_decision(results[:-1], HASHES.protocol_config_sha256)
            with self.assertRaises(Exception):
                load_required_lowercase_decision(root / "missing.json", results, HASHES.protocol_config_sha256)

    def test_runner_opens_no_combined_pair_or_test_split_artifact(self) -> None:
        runner = (ROOT / "scripts/run_maideup_detector_validation_stage1_v1.py").read_text()
        self.assertIn("benchmarks/per_backend_splits", (ROOT / "scripts/maideup_detector_validation_contract_v1.py").read_text())
        self.assertNotIn("PAIR_TEMPLATE", runner)
        self.assertNotIn("matched_core/pairs", runner)
        self.assertNotIn("test_benchmark_clean", runner)


if __name__ == "__main__":
    unittest.main()
