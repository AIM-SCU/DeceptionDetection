from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_maideup_detector_population_v2 import build_detector_population  # noqa: E402
from diagnose_maideup_feature_cap_v1 import make_vectorizer, task_cell  # noqa: E402
from maideup_detector_protocol_v2 import (  # noqa: E402
    BACKENDS,
    CLASSIFIERS,
    LINEAR_SVC_CONFIG,
    LOGISTIC_REGRESSION_CONFIG,
    DetectorProtocolError,
    IdentityRegistry,
    ScientificIdentity,
    VECTORIZER_CONFIG,
    build_evaluation_identities,
    build_logo_identities,
    build_logo_population,
    build_seen_population,
    detector_text,
    mask_hotel_city,
    nfc_text,
    scientific_hash,
    validate_fit_convergence,
    validate_input_hashes,
    validate_matched_core_rows,
    validate_train_only_vectorizer_contract,
)


SHA = "a" * 64


def release_row(target: str, split: str, source: str, text: str = "A review") -> dict[str, object]:
    human = source == "human"
    backend = None if human else source
    return {
        "schema_version": "maideup_multigen_v2_final_review_row_v1",
        "record_id": f"human::{target}" if human else f"generated::{source}::{target}",
        "target_id": target,
        "detector_label": "HUMAN" if human else "GENERATED",
        "backend": backend,
        "language": "English",
        "sentiment": "POS",
        "original_split": split,
        "hotel_name": "Metadata Hotel",
        "city_name": "Metadata City",
        "review_score": 10,
        "source_file": "must_not_leak.csv",
        "rendered_review_text": text,
        "terminal_generation_status": None if human else "accepted",
    }


def fixture_rows() -> tuple[list[dict[str, object]], set[str]]:
    rows: list[dict[str, object]] = []
    targets = set()
    for split, suffix in (("train", "001"), ("validation", "002"), ("test", "003")):
        target = f"target_{suffix}"
        targets.add(target)
        rows.append(release_row(target, split, "human", f"Human {split}"))
        rows.extend(release_row(target, split, backend, f"Generated {backend} {split}") for backend in BACKENDS)
    return rows, targets


def identity(**changes: object) -> ScientificIdentity:
    values: dict[str, object] = {
        "release_manifest_sha256": SHA,
        "detector_eligibility_overlay_sha256": "b" * 64,
        "detector_matched_population_sha256": "c" * 64,
        "language": "English",
        "regime": "seen",
        "source_generator": BACKENDS[0],
        "target_generator": BACKENDS[0],
        "heldout_generator": None,
        "representation": "unmasked_primary",
        "vectorizer_configuration_sha256": "d" * 64,
        "classifier": "logistic_regression",
        "classifier_configuration_sha256": "e" * 64,
        "seed": 12345,
        "split": "test",
        "run_id": "run_1",
        "attempt_id": "attempt_0",
        "model_identity": "English::source::qwen::lr",
    }
    values.update(changes)
    return ScientificIdentity(**values)  # type: ignore[arg-type]


class RepresentationTests(unittest.TestCase):
    def test_nfc_canonical_equivalence(self) -> None:
        decomposed = "Cafe\u0301"
        composed = "Caf\u00e9"
        self.assertEqual(nfc_text(decomposed), composed)
        self.assertEqual(
            hashlib.sha256(nfc_text(decomposed).encode()).hexdigest(),
            hashlib.sha256(nfc_text(composed).encode()).hexdigest(),
        )
        self.assertNotEqual(unicodedata.normalize("NFKC", "\uff21"), nfc_text("\uff21"))

    def test_unmasked_primary_preserves_entities(self) -> None:
        row = release_row("target", "train", "human", "Metadata Hotel in Metadata City")
        self.assertEqual(detector_text(row, "unmasked_primary"), "Metadata Hotel in Metadata City")

    def test_masking_exact_casefold_removes_spans_without_sentinel(self) -> None:
        text = "STRASSE Hotel, Berlin\n welcomes Straße Hotel visitors in BERLIN."
        masked = mask_hotel_city(text, "Straße Hotel", "Berlin")
        self.assertEqual(masked, ", welcomes visitors in .")
        self.assertNotIn("<HOTEL>", masked)
        self.assertNotIn("<CITY>", masked)

    def test_detector_text_does_not_append_metadata(self) -> None:
        row = release_row("target", "train", "human", "Only canonical body")
        text = detector_text(row, "unmasked_primary")
        self.assertEqual(text, "Only canonical body")
        for leaked in ("Metadata Hotel", "Metadata City", "must_not_leak.csv", "10", "POS"):
            self.assertNotIn(leaked, text)

    def test_vectorizer_applies_nfc_symmetrically_before_lowercasing(self) -> None:
        vectorizer = make_vectorizer(None, lowercase=True)
        matrix = vectorizer.fit_transform(["CAF\u00c9 HOTEL", "Cafe\u0301 hotel"])
        self.assertEqual(matrix.shape[0], 2)
        self.assertTrue((matrix[0] != matrix[1]).nnz == 0)


class PopulationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows, self.targets = fixture_rows()
        self.by_target = validate_matched_core_rows(self.rows, self.targets)

    def test_identical_target_ids_across_seen_generators_and_disjoint_splits(self) -> None:
        split_targets: dict[str, set[str]] = {}
        for split in ("train", "validation", "test"):
            expected = None
            for backend in BACKENDS:
                population = build_seen_population(self.by_target, "English", backend, split)
                observed = {row["target_id"] for row in population}
                expected = observed if expected is None else expected
                self.assertEqual(observed, expected)
            split_targets[split] = expected or set()
        self.assertFalse(split_targets["train"] & split_targets["validation"])
        self.assertFalse(split_targets["train"] & split_targets["test"])
        self.assertFalse(split_targets["validation"] & split_targets["test"])

    def test_logo_train_human_once_seven_generated_and_heldout_absent(self) -> None:
        heldout = BACKENDS[0]
        rows = build_logo_population(self.by_target, "English", heldout, "train")
        self.assertEqual(sum(row["label"] == 0 for row in rows), 1)
        self.assertEqual(sum(row["label"] == 1 for row in rows), 7)
        self.assertNotIn(heldout, {row["backend"] for row in rows})

    def test_logo_validation_and_test_contracts(self) -> None:
        heldout = BACKENDS[1]
        validation = build_logo_population(self.by_target, "English", heldout, "validation")
        test = build_logo_population(self.by_target, "English", heldout, "test")
        self.assertEqual(len(validation), 8)
        self.assertNotIn(heldout, {row["backend"] for row in validation})
        self.assertEqual(len(test), 2)
        self.assertEqual({row["backend"] for row in test}, {None, heldout})

    def test_incomplete_backend_core_fails(self) -> None:
        with self.assertRaises(DetectorProtocolError):
            validate_matched_core_rows(self.rows[:-1], self.targets)


class IdentityAndConfigurationTests(unittest.TestCase):
    def test_seen_models_and_source_target_cells_per_classifier(self) -> None:
        for classifier in CLASSIFIERS:
            rows = build_evaluation_identities(classifier, SHA, "b" * 64, "c" * 64)
            self.assertEqual(len(rows), 640)
            self.assertEqual(sum(row.regime == "seen" for row in rows), 80)
            self.assertEqual(sum(row.regime == "cross_generator" for row in rows), 560)
            self.assertEqual(len({row.model_identity for row in rows}), 80)

    def test_cross_generator_reuses_source_model_identity(self) -> None:
        rows = build_evaluation_identities("logistic_regression", SHA, "b" * 64, "c" * 64)
        selected = [row for row in rows if row.language == "English" and row.source_generator == BACKENDS[0]]
        self.assertEqual(len({row.model_identity for row in selected}), 1)
        self.assertEqual(len({row.target_generator for row in selected}), 8)

    def test_logo_model_identities_per_classifier(self) -> None:
        for classifier in CLASSIFIERS:
            rows = build_logo_identities(classifier, SHA, "b" * 64, "c" * 64)
            self.assertEqual(len(rows), 80)
            self.assertEqual(len({row.model_identity for row in rows}), 80)
            for row in rows:
                row.validated()

    def test_thresholds_and_shared_vectorizer_identity(self) -> None:
        self.assertEqual(LOGISTIC_REGRESSION_CONFIG["threshold"], 0.5)
        self.assertEqual(LINEAR_SVC_CONFIG["threshold"], 0.0)
        lr = build_evaluation_identities("logistic_regression", SHA, "b" * 64, "c" * 64)[0]
        svc = build_evaluation_identities("linear_svc", SHA, "b" * 64, "c" * 64)[0]
        self.assertEqual(lr.vectorizer_configuration_sha256, svc.vectorizer_configuration_sha256)

    def test_configurations_are_valid_for_installed_sklearn(self) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC

        lr_metadata = {"decision_rule", "threshold", "C_status"}
        svc_metadata = {"decision_rule", "threshold", "probability_calibration", "C_status"}
        LogisticRegression(**{key: value for key, value in LOGISTIC_REGRESSION_CONFIG.items() if key not in lr_metadata})
        LinearSVC(**{key: value for key, value in LINEAR_SVC_CONFIG.items() if key not in svc_metadata})
        vectorizer = make_vectorizer(200000)
        self.assertEqual(vectorizer.get_params()["ngram_range"], (3, 5))
        self.assertEqual(vectorizer.get_params()["dtype"], __import__("numpy").float64)

    def test_duplicate_scientific_identity_fails(self) -> None:
        registry = IdentityRegistry()
        registry.add(identity())
        with self.assertRaises(DetectorProtocolError):
            registry.add(identity())

    def test_incomplete_or_legacy_style_identity_fails(self) -> None:
        with self.assertRaises(DetectorProtocolError):
            identity(run_id="").validated()

    def test_train_only_vectorizer_contract(self) -> None:
        validate_train_only_vectorizer_contract("train", ("train", "validation", "test"))
        with self.assertRaises(DetectorProtocolError):
            validate_train_only_vectorizer_contract("validation", ("test",))

    def test_fail_closed_convergence_contract(self) -> None:
        validate_fit_convergence([4], 100, [])
        with self.assertRaises(DetectorProtocolError):
            validate_fit_convergence([100], 100, [])
        with self.assertRaises(DetectorProtocolError):
            validate_fit_convergence([4], 100, [{"warning_class": "sklearn.exceptions.ConvergenceWarning"}])

    def test_task_grid_endpoints(self) -> None:
        self.assertEqual(task_cell(0), ("Chinese", BACKENDS[0]))
        self.assertEqual(task_cell(79), ("Turkish", BACKENDS[-1]))
        with self.assertRaises(DetectorProtocolError):
            task_cell(80)

    def test_hash_linkage_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("release", "overlay", "population")]
            for index, path in enumerate(paths):
                path.write_text(str(index), encoding="utf-8")
            hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
            validate_input_hashes(*paths, *hashes)
            for index in range(3):
                bad = hashes.copy()
                bad[index] = "0" * 64
                with self.assertRaises(DetectorProtocolError):
                    validate_input_hashes(*paths, *bad)


class OverlayBuilderTests(unittest.TestCase):
    def test_u_fffd_exclusion_propagates_and_sources_remain_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / "release.json"
            targets_path = root / "targets.jsonl"
            rows_path = root / "rows.jsonl"
            output = root / "output"
            targets = []
            rows = []
            for split, suffix in (("train", "1"), ("validation", "2"), ("test", "3")):
                target = f"target_{suffix}"
                targets.append(
                    {
                        "target_id": target,
                        "language": "English",
                        "original_split": split,
                        "human_record_identity": f"human::{target}",
                        "generated_record_identities": {
                            backend: f"generated::{backend}::{target}" for backend in BACKENDS
                        },
                    }
                )
                rows.append(release_row(target, split, "human"))
                for backend in BACKENDS:
                    text = "corrupt \ufffd row" if target == "target_1" and backend == BACKENDS[3] else "clean"
                    rows.append(release_row(target, split, backend, text))
            release.write_text(json.dumps({"final_dataset_release_frozen": True, "matched_core": {"target_count": 3}}), encoding="utf-8")
            targets_path.write_text("".join(json.dumps(row) + "\n" for row in targets), encoding="utf-8")
            rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (release, targets_path, rows_path)}
            result = build_detector_population(release, targets_path, rows_path, output)
            after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before}
            self.assertEqual(before, after)
            self.assertTrue(result["source_hashes_unchanged"])
            overlay = [json.loads(line) for line in (output / "detector_eligibility_overlay_v1.jsonl").read_text().splitlines()]
            corrupt = next(row for row in overlay if row["target_id"] == "target_1")
            self.assertFalse(corrupt["detector_eligible"])
            self.assertEqual(corrupt["propagation_scope"], "human_and_all_eight_generators_all_regimes_original_split")
            population = [json.loads(line) for line in (output / "detector_matched_population_v1.jsonl").read_text().splitlines()]
            self.assertEqual({row["target_id"] for row in population}, {"target_2", "target_3"})
            self.assertEqual(result["counts"]["detector_eligible_targets"], 2)
            self.assertEqual(result["counts"]["detector_eligible_generated_rows"], 16)


class StaticWorkflowTests(unittest.TestCase):
    def test_historical_feature_cap_slurm_is_content_addressed_and_has_no_classifier_command(self) -> None:
        text = (ROOT / "slurm/run_maideup_feature_cap_diagnostic_v1.sbatch").read_text()
        self.assertIn("#SBATCH --array=0-79%4", text)
        self.assertIn("#SBATCH --mem=96G", text)
        historical_protocol_sha256 = "2901f33d77cc162d0286ddd3f76dfe2d99d47d25a93c683023620cb5fcd76534"
        self.assertIn(historical_protocol_sha256, text)
        for path in (
            ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_eligibility_overlay_v1.jsonl",
            ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_matched_population_v1.jsonl",
        ):
            self.assertIn(hashlib.sha256(path.read_bytes()).hexdigest(), text)
        self.assertNotIn("sbatch ", text)
        self.assertNotIn("LogisticRegression", text)
        self.assertNotIn("LinearSVC", text)

    def test_machine_spec_hashes_deterministically(self) -> None:
        spec = json.loads((ROOT / "configs/maideup_detector_final_protocol_v1.json").read_text())
        self.assertEqual(spec["vectorizer"]["unicode_normalization"], "NFC")
        self.assertEqual(spec["regimes"]["cross_generator"]["evaluation_cells_per_classifier_including_seen_diagonal"], 640)
        for key, value in VECTORIZER_CONFIG.items():
            if key not in {"input_field", "max_features_status"}:
                self.assertEqual(spec["vectorizer"][key], value)
        for key, value in LOGISTIC_REGRESSION_CONFIG.items():
            mapping = {"threshold": "generated_threshold"}
            if key not in {"decision_rule", "C_status"}:
                self.assertEqual(spec["classifiers"]["logistic_regression"][mapping.get(key, key)], value)
        for key, value in LINEAR_SVC_CONFIG.items():
            mapping = {"threshold": "generated_boundary", "probability_calibration": "probability_calibration"}
            if key not in {"decision_rule", "C_status"}:
                self.assertEqual(spec["classifiers"]["linear_svc"][mapping.get(key, key)], value)
        self.assertEqual(len(scientific_hash(spec)), 64)

    def test_feature_cap_is_frozen_from_content_addressed_production_evidence(self) -> None:
        spec = json.loads((ROOT / "configs/maideup_detector_final_protocol_v1.json").read_text())
        diagnostic = spec["feature_cap_diagnostic"]
        self.assertEqual(spec["vectorizer"]["max_features"], 200000)
        self.assertEqual(spec["vectorizer"]["max_features_status"], "FROZEN_VALIDATED_NON_BINDING_GLOBAL_CEILING")
        self.assertEqual(diagnostic["status"], "COMPLETED_RECONCILED_PASS")
        for path_key, hash_key in (
            ("production_reconciliation_path", "production_reconciliation_sha256"),
            ("slurm_accounting_overlay_path", "slurm_accounting_overlay_sha256"),
        ):
            path = ROOT / diagnostic[path_key]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), diagnostic[hash_key])
        evidence = diagnostic["evidence"]
        self.assertEqual(evidence["valid_cells"], 80)
        self.assertTrue(evidence["all_candidate_vocabularies_below_cap"])
        self.assertEqual(evidence["cells_above_cap"], 0)
        self.assertFalse(diagnostic["detector_performance_used_for_decision"])

    def test_validation_design_counts_and_provisional_parameters(self) -> None:
        spec = json.loads((ROOT / "configs/maideup_detector_final_protocol_v1.json").read_text())
        methodology = spec["validation_only_methodology"]
        design = methodology["staged_smallest_sufficient_design"]
        self.assertFalse(methodology["execute_now"])
        self.assertEqual(methodology["selection_rule_status"], "FROZEN_PROSPECTIVE_BEFORE_EXECUTION")
        self.assertEqual(design["tfidf_fits"], 80 * 2)
        self.assertEqual(design["total_unique_logistic_regression_fits"], 480)
        self.assertEqual(design["linear_svc_fits"], 240)
        self.assertEqual(design["total_classifier_fits"], 720)
        self.assertEqual(design["validation_evaluation_cells"], 720)
        self.assertNotIn("balanced_accuracy", spec["metrics"]["scientific_reporting_metrics_exactly"])
        self.assertEqual(spec["vectorizer"]["lowercase_status"], "PROVISIONAL_PENDING_VALIDATION_ONLY_SENSITIVITY")
        self.assertEqual(spec["classifiers"]["logistic_regression"]["C_status"], "PROVISIONAL_PENDING_VALIDATION_ONLY_SENSITIVITY")
        self.assertEqual(spec["classifiers"]["linear_svc"]["C_status"], "PROVISIONAL_PENDING_VALIDATION_ONLY_SENSITIVITY")

    def test_frozen_detector_population_artifact_identities(self) -> None:
        spec = json.loads((ROOT / "configs/maideup_detector_final_protocol_v1.json").read_text())
        population = spec["population"]
        overlay_path = ROOT / population["eligibility_overlay_path"]
        matched_path = ROOT / population["matched_population_path"]
        self.assertEqual(hashlib.sha256(overlay_path.read_bytes()).hexdigest(), population["eligibility_overlay_sha256"])
        self.assertEqual(hashlib.sha256(matched_path.read_bytes()).hexdigest(), population["matched_population_sha256"])
        manifest = json.loads(
            (ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_population_manifest_v1.json").read_text()
        )
        self.assertEqual(manifest["verdict"], "PASS")
        self.assertEqual(manifest["counts"]["detector_eligible_targets"], 9599)
        self.assertEqual(manifest["counts"]["by_split"]["train"]["eligible"], 7679)
        self.assertEqual(manifest["counts"]["by_split"]["validation"]["eligible"], 954)
        self.assertEqual(manifest["counts"]["by_split"]["test"]["eligible"], 966)

    def test_scientific_record_schema_requires_complete_identity(self) -> None:
        schema = json.loads((ROOT / "configs/maideup_detector_scientific_record_schema_v1.json").read_text())
        required = set(schema["$defs"]["scientific_identity"]["required"])
        self.assertTrue({"source_generator", "target_generator", "heldout_generator", "model_identity"} <= required)
        self.assertTrue({"release_manifest_sha256", "detector_eligibility_overlay_sha256", "detector_matched_population_sha256"} <= required)


if __name__ == "__main__":
    unittest.main()
