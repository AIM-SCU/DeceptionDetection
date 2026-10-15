from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from maideup_detector_protocol_v2 import (  # noqa: E402
    BACKENDS,
    LANGUAGES,
    LOGISTIC_REGRESSION_CONFIG,
    VECTORIZER_CONFIG,
    scientific_hash,
    validate_fit_convergence,
)
from maideup_detector_validation_stage1_contract_v2 import (  # noqa: E402
    AGGREGATE_SCHEMA_VERSION,
    SCHEMA_VERSION,
    SCIENTIFIC_METRICS,
    ExpectedHashes,
    ValidationContractError,
    build_lowercase_review,
    compute_validation_metrics,
    expected_static_identity,
    result_payload_sha256,
    stage1_cell,
    validate_completed_result,
)
from maideup_detector_validation_sensitivity_contract_v2 import (  # noqa: E402
    RESULT_SCHEMA_VERSION,
    SensitivityHashes,
    SensitivityContractError,
    build_stage3_comparison,
    build_stage2_comparison,
    expected_identity as expected_sensitivity_identity,
    freeze_payload_sha256,
    load_explicit_lr_c_freeze,
    lr_c_freeze_payload_sha256,
    reconcile_stage3,
    load_explicit_lowercase_freeze,
    selected_stage1_index,
    sensitivity_configuration,
    sensitivity_cell,
    validate_sensitivity_result,
)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


HASHES = ExpectedHashes(*[digest(f"stage1-v2-hash-{index}") for index in range(9)])


def population(task_index: int) -> dict[str, object]:
    base = task_index % 80
    return {
        "backend_train_split_sha256": digest(f"train-split-{base}"),
        "backend_validation_split_sha256": digest(f"validation-split-{base}"),
        "training_population_sha256": digest(f"train-pop-{base}"),
        "validation_population_sha256": digest(f"validation-pop-{base}"),
        "training_record_identity_sha256": digest(f"train-records-{base}"),
        "validation_record_identity_sha256": digest(f"validation-records-{base}"),
        "train_targets": 2,
        "validation_targets": 2,
        "train_rows": 4,
        "validation_rows": 4,
        "train_labels": [0, 1, 0, 1],
        "validation_labels": [0, 1, 0, 1],
    }


def write_bundle(bundle: Path, task_index: int) -> dict[str, object]:
    bundle.mkdir(parents=True)
    matrix = sparse.csr_matrix([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0],
    ])
    sparse.save_npz(bundle / "train_tfidf.npz", matrix)
    sparse.save_npz(bundle / "validation_tfidf.npz", matrix)
    labels = np.asarray([0, 1, 0, 1], dtype=np.int8)
    predictions = np.asarray([0, 1, 0, 1], dtype=np.int8)
    scores = np.asarray([0.1, 0.9, 0.2, 0.8])
    np.save(bundle / "train_labels.npy", labels, allow_pickle=False)
    np.save(bundle / "validation_labels.npy", labels, allow_pickle=False)
    np.save(bundle / "validation_predictions.npy", predictions, allow_pickle=False)
    np.save(bundle / "validation_generated_scores.npy", scores, allow_pickle=False)
    vocabulary = {
        "canonical_form": "sorted_feature_index_pairs_v1",
        "vocabulary": [["abc", 0], ["bcd", 1], ["cde", 2]],
    }
    (bundle / "vocabulary.json").write_text(json.dumps(vocabulary), encoding="utf-8")
    expected_population = population(task_index)
    vectorizer = dict(VECTORIZER_CONFIG)
    vectorizer["lowercase"] = stage1_cell(task_index)[2]
    identity = {
        **expected_static_identity(task_index, HASHES),
        "backend_train_split_sha256": expected_population["backend_train_split_sha256"],
        "backend_validation_split_sha256": expected_population["backend_validation_split_sha256"],
        "vectorizer_configuration_sha256": scientific_hash(vectorizer),
        "classifier_configuration_sha256": scientific_hash(LOGISTIC_REGRESSION_CONFIG),
        "training_population_sha256": expected_population["training_population_sha256"],
        "validation_population_sha256": expected_population["validation_population_sha256"],
        "vocabulary_sha256": scientific_hash(vocabulary),
        "training_record_identity_sha256": expected_population["training_record_identity_sha256"],
        "validation_record_identity_sha256": expected_population["validation_record_identity_sha256"],
    }
    metrics, counts = compute_validation_metrics(labels, predictions, scores)
    artifact_names = (
        "train_tfidf.npz", "validation_tfidf.npz", "train_labels.npy", "validation_labels.npy",
        "validation_predictions.npy", "validation_generated_scores.npy", "vocabulary.json",
    )
    result: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "identity": identity,
        "identity_sha256": scientific_hash(identity),
        "population": {key: expected_population[key] for key in (
            "train_targets", "validation_targets", "train_rows", "validation_rows"
        )},
        "vectorizer_configuration": vectorizer,
        "feature_count": 3,
        "classifier_configuration": dict(LOGISTIC_REGRESSION_CONFIG),
        "fit_provenance": {
            "fit_status": "converged", "convergence_state": "valid",
            "n_iter_": [4], "warnings": [], "fit_time_seconds": 0.1,
        },
        "validation_metrics": metrics,
        "confusion_matrix_counts": counts,
        "cache_artifacts": [
            {"path": name, "sha256": hashlib.sha256((bundle / name).read_bytes()).hexdigest(), "bytes": (bundle / name).stat().st_size}
            for name in artifact_names
        ],
        "execution": {
            "output_root": "/irrelevant",
            "peak_rss_bytes": 1,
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
    (bundle / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def write_sensitivity_bundle(
    bundle: Path,
    source: dict[str, object],
    freeze: dict[str, object],
    freeze_path: Path,
    hashes: SensitivityHashes,
    stage: int = 2,
    lr_c_freeze: dict[str, object] | None = None,
    lr_c_freeze_path: Path | None = None,
) -> dict[str, object]:
    bundle.mkdir(parents=True)
    predictions = np.asarray([0, 1, 0, 1], dtype=np.int8)
    scores = np.asarray([0.1, 0.9, 0.2, 0.8])
    np.save(bundle / "validation_predictions.npy", predictions, allow_pickle=False)
    np.save(bundle / "validation_generated_scores.npy", scores, allow_pickle=False)
    configuration = sensitivity_configuration(stage, 0.01 if stage == 2 else 0.1)
    execution_identity = {
        "slurm_job_id": "1001",
        "slurm_array_job_id": "1000",
        "slurm_array_task_id": "0",
        "started_at_utc": "2026-09-08T00:00:00Z",
    }
    identity = expected_sensitivity_identity(
        stage,
        0,
        freeze,
        hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
        source,
        scientific_hash(configuration),
        scientific_hash(execution_identity),
        hashes,
        lr_c_freeze,
        hashlib.sha256(lr_c_freeze_path.read_bytes()).hexdigest() if lr_c_freeze_path else None,
    )
    source_artifacts = [
        item for item in source["cache_artifacts"]
        if item["path"] in {
            "train_tfidf.npz", "validation_tfidf.npz", "train_labels.npy",
            "validation_labels.npy", "vocabulary.json",
        }
    ]
    metrics, counts = compute_validation_metrics([0, 1, 0, 1], predictions, scores)
    result: dict[str, object] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": "completed",
        "identity": identity,
        "identity_sha256": scientific_hash(identity),
        "classifier_configuration": configuration,
        "representation_reuse": {
            "stage1_bundle": "cell_000",
            "stage1_identity_sha256": source["identity_sha256"],
            "stage1_result_payload_sha256": source["result_payload_sha256"],
            "source_lowercase": True,
            "tfidf_refit": False,
            "vocabulary_recreated": False,
            "source_cache_artifacts": source_artifacts,
        },
        "execution_identity": execution_identity,
        "fit_provenance": {
            "fit_status": "converged", "convergence_state": "valid", "n_iter_": [4],
            "warnings": [], "fit_time_seconds": 0.01,
        },
        "validation_metrics": metrics,
        "confusion_matrix_counts": counts,
        "cache_artifacts": [
            {"path": name, "sha256": hashlib.sha256((bundle / name).read_bytes()).hexdigest(), "bytes": (bundle / name).stat().st_size}
            for name in ("validation_predictions.npy", "validation_generated_scores.npy")
        ],
        "execution": {
            **execution_identity,
            "completed_at_utc": "2026-09-08T00:00:01Z",
            "wall_seconds": 1.0,
            "peak_rss_bytes": 1024,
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
    (bundle / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return result


class MetricSchemaTests(unittest.TestCase):
    def test_expanded_ordered_schema_and_balanced_equality(self) -> None:
        metrics, counts = compute_validation_metrics(
            [0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.7, 0.8, 0.9]
        )
        self.assertEqual(tuple(metrics), SCIENTIFIC_METRICS)
        self.assertEqual(metrics["balanced_accuracy"], metrics["accuracy"])
        self.assertEqual(metrics["predicted_generated_rate"], 0.75)
        self.assertEqual(counts, {"TP": 2, "FP": 1, "TN": 1, "FN": 0})

    def test_unbalanced_validation_population_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationContractError, "balanced"):
            compute_validation_metrics([0, 1, 1], [0, 1, 1], [0.1, 0.8, 0.9])


class GridAndProtocolTests(unittest.TestCase):
    def test_grid_has_exactly_160_unique_stage1_identities(self) -> None:
        identities = [expected_static_identity(index, HASHES) for index in range(160)]
        self.assertEqual(len({scientific_hash(value) for value in identities}), 160)
        self.assertEqual(stage1_cell(0), ("Chinese", "qwen35_9b", True))
        self.assertEqual(stage1_cell(79), ("Turkish", "pangea_7b", True))
        self.assertEqual(stage1_cell(80), ("Chinese", "qwen35_9b", False))
        self.assertEqual(stage1_cell(159), ("Turkish", "pangea_7b", False))

    def test_protocol_preserves_staged_720_fit_design(self) -> None:
        protocol = json.loads((ROOT / "configs/maideup_detector_validation_protocol_v2.json").read_text())
        staged = protocol["staged_design"]
        self.assertEqual(staged["tfidf_fits"], 160)
        self.assertEqual(staged["stage2"]["reused_stage1_C_1_fits"], 80)
        self.assertEqual(staged["stage2"]["new_fits"], 320)
        self.assertEqual(staged["stage3"]["fits"], 240)
        self.assertEqual(staged["total_classifier_fits"], 720)
        self.assertEqual(protocol["validation_metrics"]["ordered"], list(SCIENTIFIC_METRICS))
        self.assertEqual(protocol["validation_metrics"]["primary_selection"], ["f1_generated", "balanced_accuracy"])
        self.assertFalse(staged["stage2_or_stage3_before_explicit_lowercase_freeze"])

    def test_historical_protocol_identity_is_unchanged(self) -> None:
        self.assertEqual(
            hashlib.sha256((ROOT / "configs/maideup_detector_final_protocol_v1.json").read_bytes()).hexdigest(),
            "9285e557c50501b5b61a627b65fb760eb92f81d4fcb98f3ce2603527d17d3b86",
        )


class BundleContractTests(unittest.TestCase):
    def test_valid_bundle_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "bundle"
            result = write_bundle(bundle, 0)
            self.assertEqual(validate_completed_result(result, 0, HASHES, bundle, population(0)), result)

    def test_metric_tampering_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "bundle"
            result = write_bundle(bundle, 0)
            altered = copy.deepcopy(result)
            altered["validation_metrics"]["balanced_accuracy"] = 0.5
            altered["result_payload_sha256"] = result_payload_sha256(altered)
            with self.assertRaises(ValidationContractError):
                validate_completed_result(altered, 0, HASHES, bundle, population(0))

    def test_test_firewall_tampering_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "bundle"
            result = write_bundle(bundle, 0)
            altered = copy.deepcopy(result)
            altered["execution"]["test_text_loaded"] = True
            altered["result_payload_sha256"] = result_payload_sha256(altered)
            with self.assertRaisesRegex(ValidationContractError, "firewall"):
                validate_completed_result(altered, 0, HASHES, bundle, population(0))

    def test_review_never_freezes_lowercase(self) -> None:
        results = []
        for index in range(160):
            identity = expected_static_identity(index, HASHES)
            results.append({
                "identity": identity,
                "validation_metrics": {metric: 0.75 for metric in SCIENTIFIC_METRICS},
                "confusion_matrix_counts": {"TP": 1, "FP": 0, "TN": 1, "FN": 0},
                "feature_count": 1000 + (index >= 80),
            })
        review = build_lowercase_review(results, HASHES.protocol_config_sha256)
        self.assertEqual(review["schema_version"], AGGREGATE_SCHEMA_VERSION)
        self.assertIsNone(review["selected_lowercase"])
        self.assertTrue(review["explicit_scientific_freeze_required"])
        self.assertFalse(review["stage2_or_stage3_authorized"])


class StaticFirewallTests(unittest.TestCase):
    def test_runner_has_no_test_artifact_path_or_stage2_classifier(self) -> None:
        runner = (ROOT / "scripts/run_maideup_detector_validation_stage1_v2.py").read_text()
        self.assertNotIn("test_benchmark", runner)
        self.assertNotIn("LinearSVC", runner)
        self.assertNotIn("stage2", runner.lower())

    def test_wrapper_resources_and_exact_array(self) -> None:
        wrapper = (ROOT / "slurm/run_maideup_detector_validation_stage1_v2.sbatch").read_text()
        for required in (
            "#SBATCH --partition=oignat_lab", "#SBATCH --array=0-159%8",
            "#SBATCH --cpus-per-task=1", "#SBATCH --mem=8G", "#SBATCH --time=01:00:00",
        ):
            self.assertIn(required, wrapper)
        self.assertNotIn("--gres", wrapper)

    def test_stage1_wrapper_hash_bindings_match_files(self) -> None:
        wrapper = (ROOT / "slurm/run_maideup_detector_validation_stage1_v2.sbatch").read_text()
        bindings = {}
        for line in wrapper.splitlines():
            if line.startswith("EXPECTED_") and "=" in line:
                key, value = line.split("=", 1)
                bindings[key] = value
        expected = {
            "EXPECTED_PROTOCOL_CONFIG_SHA256": ROOT / "configs/maideup_detector_validation_protocol_v2.json",
            "EXPECTED_VALIDATION_RUNNER_SHA256": ROOT / "scripts/run_maideup_detector_validation_stage1_v2.py",
            "EXPECTED_RESULT_CONTRACT_SHA256": ROOT / "scripts/maideup_detector_validation_stage1_contract_v2.py",
        }
        for name, path in expected.items():
            self.assertEqual(bindings[name], hashlib.sha256(path.read_bytes()).hexdigest())


class FutureStagePreparationTests(unittest.TestCase):
    def test_stage2_excludes_C_1_and_has_320_exact_cells(self) -> None:
        cells = [sensitivity_cell(2, index) for index in range(320)]
        self.assertEqual(len(set(cells)), 320)
        self.assertEqual({cell[3] for cell in cells}, {0.01, 0.1, 10.0, 100.0})
        self.assertTrue(all(cell[2] == "logistic_regression" for cell in cells))

    def test_stage3_has_240_exact_cells(self) -> None:
        cells = [sensitivity_cell(3, index) for index in range(240)]
        self.assertEqual(len(set(cells)), 240)
        self.assertEqual({cell[3] for cell in cells}, {0.1, 1.0, 10.0})
        self.assertTrue(all(cell[2] == "linear_svc" for cell in cells))

    def test_selected_representation_reuses_stage1_identity(self) -> None:
        self.assertEqual(selected_stage1_index(2, 79, True), 79)
        self.assertEqual(selected_stage1_index(2, 79, False), 159)
        self.assertEqual(selected_stage1_index(3, 239, False), 159)

    def test_freeze_gate_fails_closed_and_accepts_explicit_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "freeze.json"
            with self.assertRaises(SensitivityContractError):
                load_explicit_lowercase_freeze(path, "2df92e34df611bcc2327096053ac3854f8dcdfe70c9666794866f515d3078210")
            canonical = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage1_v2/reconciliation/lowercase_freeze_v2.json"
            self.assertTrue(load_explicit_lowercase_freeze(
                canonical, "2df92e34df611bcc2327096053ac3854f8dcdfe70c9666794866f515d3078210"
            )["selected_lowercase"])
            freeze = json.loads(canonical.read_text())
            freeze["selected_lowercase"] = False
            freeze["frozen_representation"]["lowercase"] = False
            freeze["freeze_payload_sha256"] = freeze_payload_sha256(freeze)
            path.write_text(json.dumps(freeze), encoding="utf-8")
            with self.assertRaisesRegex(SensitivityContractError, "selected_lowercase=true"):
                load_explicit_lowercase_freeze(
                    path, "2df92e34df611bcc2327096053ac3854f8dcdfe70c9666794866f515d3078210"
                )

    def test_stage2_comparison_has_400_unique_identities_and_C1_references(self) -> None:
        metrics = {metric: 0.8 for metric in SCIENTIFIC_METRICS}
        c1 = []
        new = []
        for index in range(80):
            language = LANGUAGES[index // len(BACKENDS)]
            backend = BACKENDS[index % len(BACKENDS)]
            c1.append({
                "identity": {"array_index": index, "language": language, "source_generator": backend, "C": 1.0},
                "identity_sha256": digest(f"c1-{index}"),
                "result_payload_sha256": digest(f"c1-payload-{index}"),
                "validation_metrics": dict(metrics),
            })
        for c_value in (0.01, 0.1, 10.0, 100.0):
            for index in range(80):
                language = LANGUAGES[index // len(BACKENDS)]
                backend = BACKENDS[index % len(BACKENDS)]
                new.append({
                    "identity": {"array_index": len(new), "language": language, "source_generator": backend, "C": c_value},
                    "identity_sha256": digest(f"new-{c_value}-{index}"),
                    "validation_metrics": dict(metrics),
                })
        hashes = SensitivityHashes(*[digest(f"sensitivity-{index}") for index in range(12)])
        freeze = {"freeze_payload_sha256": digest("freeze")}
        with patch(
            "maideup_detector_validation_sensitivity_contract_v2.load_completed_result",
            side_effect=lambda bundle, *_: c1[int(bundle.name.removeprefix("cell_"))],
        ), patch(
            "maideup_detector_validation_sensitivity_contract_v2.expected_population_provenance",
            return_value={},
        ):
            review = build_stage2_comparison(new, Path("/unused"), hashes, Path("/unused"), Path("/unused"), freeze)
        self.assertEqual(review["new_fit_count"], 320)
        self.assertEqual(review["reused_stage1_C_1_count"], 80)
        self.assertEqual(review["total_comparison_results"], 400)
        self.assertEqual(len(review["C_1_references"]), 80)
        self.assertIsNone(review["selected_C"])
        duplicate = copy.deepcopy(new)
        duplicate[-1]["identity_sha256"] = duplicate[0]["identity_sha256"]
        with patch(
            "maideup_detector_validation_sensitivity_contract_v2.load_completed_result",
            side_effect=lambda bundle, *_: c1[int(bundle.name.removeprefix("cell_"))],
        ), patch(
            "maideup_detector_validation_sensitivity_contract_v2.expected_population_provenance",
            return_value={},
        ), self.assertRaisesRegex(SensitivityContractError, "400 unique"):
            build_stage2_comparison(duplicate, Path("/unused"), hashes, Path("/unused"), Path("/unused"), freeze)

    def test_stage2_validator_rejects_cache_convergence_and_firewall_failures(self) -> None:
        freeze_path = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage1_v2/reconciliation/lowercase_freeze_v2.json"
        freeze = json.loads(freeze_path.read_text())
        hashes = SensitivityHashes(*[digest(f"validator-{index}") for index in range(12)])
        for failure in ("cache", "convergence", "firewall"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                stage1_bundle = root / "cell_000"
                source = write_bundle(stage1_bundle, 0)
                bundle = root / "stage2"
                result = write_sensitivity_bundle(bundle, source, freeze, freeze_path, hashes)
                if failure == "cache":
                    (bundle / "validation_predictions.npy").write_bytes(b"tampered")
                elif failure == "convergence":
                    result["fit_provenance"]["n_iter_"] = [2000]
                    result["result_payload_sha256"] = result_payload_sha256(result)
                else:
                    result["execution"]["test_predictions_created"] = True
                    result["result_payload_sha256"] = result_payload_sha256(result)
                with patch(
                    "maideup_detector_validation_sensitivity_contract_v2.load_completed_result",
                    return_value=source,
                ), patch(
                    "maideup_detector_validation_sensitivity_contract_v2.expected_population_provenance",
                    return_value=population(0),
                ), self.assertRaises(SensitivityContractError):
                    validate_sensitivity_result(
                        result, 2, 0, freeze, freeze_path, hashes, bundle, stage1_bundle,
                        Path("/unused"), Path("/unused"),
                    )

    def test_lr_c_freeze_is_valid_selects_100_and_tampering_fails(self) -> None:
        lowercase_path = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage1_v2/reconciliation/lowercase_freeze_v2.json"
        lr_path = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage2_lr_c_v2/reconciliation/lr_c_freeze_v2.json"
        lowercase = json.loads(lowercase_path.read_text())
        value = load_explicit_lr_c_freeze(
            lr_path,
            "2df92e34df611bcc2327096053ac3854f8dcdfe70c9666794866f515d3078210",
            hashlib.sha256(lowercase_path.read_bytes()).hexdigest(),
            lowercase["freeze_payload_sha256"],
        )
        self.assertEqual(value["selected_C"], 100.0)
        self.assertEqual(value["passing_C_values"], [10.0, 100.0])
        self.assertFalse(value["test_data_used"])
        with tempfile.TemporaryDirectory() as temporary:
            altered = copy.deepcopy(value)
            altered["selected_C"] = 10.0
            altered["freeze_payload_sha256"] = lr_c_freeze_payload_sha256(altered)
            path = Path(temporary) / "altered_lr_freeze.json"
            path.write_text(json.dumps(altered), encoding="utf-8")
            with self.assertRaises(SensitivityContractError):
                load_explicit_lr_c_freeze(
                    path, value["protocol_config_sha256"],
                    hashlib.sha256(lowercase_path.read_bytes()).hexdigest(),
                    lowercase["freeze_payload_sha256"],
                )

    def test_stage3_identity_requires_both_freezes_and_binds_primary_lr(self) -> None:
        lowercase_path = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage1_v2/reconciliation/lowercase_freeze_v2.json"
        lr_path = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage2_lr_c_v2/reconciliation/lr_c_freeze_v2.json"
        lowercase = json.loads(lowercase_path.read_text())
        lr_c = json.loads(lr_path.read_text())
        hashes = SensitivityHashes(*[digest(f"stage3-{index}") for index in range(12)])
        with tempfile.TemporaryDirectory() as temporary:
            source = write_bundle(Path(temporary) / "cell_000", 0)
            configuration = sensitivity_configuration(3, 0.1)
            execution = {
                "slurm_job_id": "2", "slurm_array_job_id": "1",
                "slurm_array_task_id": "0", "started_at_utc": "2026-09-08T00:00:00Z",
            }
            with self.assertRaisesRegex(SensitivityContractError, "LR C freeze"):
                expected_sensitivity_identity(
                    3, 0, lowercase, hashlib.sha256(lowercase_path.read_bytes()).hexdigest(),
                    source, scientific_hash(configuration), scientific_hash(execution), hashes,
                )
            identity = expected_sensitivity_identity(
                3, 0, lowercase, hashlib.sha256(lowercase_path.read_bytes()).hexdigest(), source,
                scientific_hash(configuration), scientific_hash(execution), hashes, lr_c,
                hashlib.sha256(lr_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(identity["classifier"], "linear_svc")
            self.assertEqual(identity["frozen_primary_classifier"], "logistic_regression")
            self.assertEqual(identity["frozen_primary_classifier_C"], 100.0)
            self.assertTrue(identity["lowercase"])

    def test_stage3_configuration_boundary_calibration_and_convergence_contract(self) -> None:
        configuration = sensitivity_configuration(3, 10.0)
        self.assertEqual(configuration["threshold"], 0.0)
        self.assertEqual(configuration["decision_rule"], "predict GENERATED iff decision_function >= 0")
        self.assertFalse(configuration["probability_calibration"])
        self.assertEqual(configuration["max_iter"], 20000)
        validate_fit_convergence([17], 20000, [])
        with self.assertRaises(Exception):
            validate_fit_convergence([20000], 20000, [])
        with self.assertRaises(Exception):
            validate_fit_convergence(
                [17], 20000,
                [{"warning_class": "sklearn.exceptions.ConvergenceWarning", "warning_text": "failed"}],
            )

    def test_stage3_result_schema_reuse_firewall_hash_and_convergence_fail_closed(self) -> None:
        lowercase_path = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage1_v2/reconciliation/lowercase_freeze_v2.json"
        lr_path = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage2_lr_c_v2/reconciliation/lr_c_freeze_v2.json"
        lowercase = json.loads(lowercase_path.read_text())
        lr_c = json.loads(lr_path.read_text())
        hashes = SensitivityHashes(*[digest(f"stage3-validator-{index}") for index in range(12)])
        mutations = {
            "tfidf_refit": lambda x: x["representation_reuse"].update(tfidf_refit=True),
            "vocabulary_recreated": lambda x: x["representation_reuse"].update(vocabulary_recreated=True),
            "test_artifact_access": lambda x: x["execution"].update(test_text_loaded=True),
            "max_iteration": lambda x: x["fit_provenance"].update(n_iter_=[20000]),
            "convergence_warning": lambda x: x["fit_provenance"].update(warnings=[{
                "warning_class": "sklearn.exceptions.ConvergenceWarning", "warning_text": "failed",
            }]),
            "scientific_hash": lambda x: x["identity"].update(scientific_population_sha256=digest("altered")),
            "classifier": lambda x: x["classifier_configuration"].update(classifier="logistic_regression"),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage1_bundle = root / "cell_000"
            source = write_bundle(stage1_bundle, 0)
            bundle = root / "stage3"
            result = write_sensitivity_bundle(
                bundle, source, lowercase, lowercase_path, hashes, 3, lr_c, lr_path,
            )
            with patch(
                "maideup_detector_validation_sensitivity_contract_v2.load_completed_result",
                return_value=source,
            ), patch(
                "maideup_detector_validation_sensitivity_contract_v2.expected_population_provenance",
                return_value=population(0),
            ):
                validated = validate_sensitivity_result(
                    result, 3, 0, lowercase, lowercase_path, hashes, bundle, stage1_bundle,
                    Path("/unused"), Path("/unused"), lr_c, lr_path,
                )
                self.assertEqual(validated["identity"]["classifier"], "linear_svc")
                for name, mutate in mutations.items():
                    altered = copy.deepcopy(result)
                    mutate(altered)
                    altered["identity_sha256"] = scientific_hash(altered["identity"])
                    altered["result_payload_sha256"] = result_payload_sha256(altered)
                    with self.subTest(name=name), self.assertRaises(SensitivityContractError):
                        validate_sensitivity_result(
                            altered, 3, 0, lowercase, lowercase_path, hashes, bundle, stage1_bundle,
                            Path("/unused"), Path("/unused"), lr_c, lr_path,
                        )

    def test_stage3_comparison_requires_exact_unique_240_grid(self) -> None:
        metrics = {metric: 0.8 for metric in SCIENTIFIC_METRICS}
        rows = []
        for task_index in range(240):
            language, backend, classifier, c_value = sensitivity_cell(3, task_index)
            rows.append({
                "identity": {"language": language, "source_generator": backend, "classifier": classifier, "C": c_value},
                "identity_sha256": digest(f"stage3-result-{task_index}"),
                "validation_metrics": dict(metrics),
            })
        hashes = SensitivityHashes(*[digest(f"comparison-{index}") for index in range(12)])
        report = build_stage3_comparison(
            rows, hashes, {"freeze_payload_sha256": digest("lowercase")},
            {"freeze_payload_sha256": digest("lr-c")},
        )
        self.assertEqual(report["result_count"], 240)
        self.assertEqual(set(report["per_C"]), {"0.1", "1.0", "10.0"})
        self.assertEqual(report["classifier"], "linear_svc")
        duplicate = copy.deepcopy(rows)
        duplicate[-1]["identity_sha256"] = duplicate[0]["identity_sha256"]
        with self.assertRaisesRegex(SensitivityContractError, "240 unique"):
            build_stage3_comparison(
                duplicate, hashes, {"freeze_payload_sha256": digest("lowercase")},
                {"freeze_payload_sha256": digest("lr-c")},
            )
        with self.assertRaisesRegex(SensitivityContractError, "exactly 240"):
            build_stage3_comparison(
                rows[:-1], hashes, {"freeze_payload_sha256": digest("lowercase")},
                {"freeze_payload_sha256": digest("lr-c")},
            )

    def test_stage3_reconciliation_reports_missing_extra_and_failures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "extra").write_text("unexpected", encoding="utf-8")
            (root / "failures").mkdir()
            (root / "failures/failure.json").write_text("{}", encoding="utf-8")
            hashes = SensitivityHashes(*[digest(f"reconcile-{index}") for index in range(12)])
            report, results = reconcile_stage3(
                root, hashes, {}, Path("/unused"), {}, Path("/unused"), Path("/unused"),
                Path("/unused"), Path("/unused"),
            )
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(len(report["missing_cells"]), 240)
            self.assertEqual(report["unexpected_entries"], ["extra"])
            self.assertEqual(report["failure_artifacts"], ["failures/failure.json"])
            self.assertEqual(results, [])

    def test_future_wrappers_are_distinct_and_not_stage1_authorized(self) -> None:
        stage2 = (ROOT / "slurm/run_maideup_detector_validation_stage2_lr_c_v2.sbatch").read_text()
        stage3 = (ROOT / "slurm/run_maideup_detector_validation_stage3_linearsvc_c_v2.sbatch").read_text()
        self.assertIn("#SBATCH --array=0-319%8", stage2)
        self.assertIn("#SBATCH --array=0-239%8", stage3)
        self.assertIn("MAIDEUP_VALIDATION_STAGE2_V2_AUTHORIZED", stage2)
        self.assertIn("MAIDEUP_VALIDATION_STAGE3_V2_AUTHORIZED", stage3)
        self.assertNotIn("MAIDEUP_VALIDATION_STAGE1_V2_AUTHORIZED", stage2 + stage3)
        self.assertNotIn("PLACEHOLDER", stage2 + stage3)
        for path in (
            ROOT / "scripts/run_maideup_detector_validation_sensitivity_v2.py",
            ROOT / "scripts/maideup_detector_validation_sensitivity_contract_v2.py",
        ):
            self.assertIn(hashlib.sha256(path.read_bytes()).hexdigest(), stage3)
        self.assertIn("--lr-c-freeze", stage3)


if __name__ == "__main__":
    unittest.main()
