from __future__ import annotations

import ast
import copy
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from maideup_detector_final_freeze_v1 import (  # noqa: E402
    FINAL_FREEZE_PATH,
    LR_FILE_SHA256,
    LR_PAYLOAD_SHA256,
    LOWERCASE_FILE_SHA256,
    LOWERCASE_PAYLOAD_SHA256,
    SVC_FREEZE_PATH,
    FinalFreezeError,
    validate_final_methodology_freeze,
    validate_svc_freeze,
)
from maideup_detector_prediction_only_contract_v1 import (  # noqa: E402
    build_expected_group_identities,
    build_prediction_payload,
    reconcile_prediction_artifacts,
    scientific_hash,
    validate_prediction_payload,
)
from maideup_detector_production_contract_v1 import (  # noqa: E402
    TEST_AUTHORIZATION_ENV,
    ProductionContractError,
    _ordered_input,
    build_bundle_identity,
    fit_model_bundle,
    model_bundle_payload_sha256,
    phase_a_topology,
    phase_b_topology,
    reconcile_model_bundles,
    require_test_authorization,
    validate_model_bundle,
    validate_training_population,
)
from run_maideup_detector_production_v1 import WRAPPERS, static_gate  # noqa: E402
from tests.test_maideup_detector_prediction_only_v1 import EXAMPLES, bindings  # noqa: E402


def source_input(source: str = "qwen35_9b", language: str = "Chinese") -> dict[str, object]:
    rows = []
    for index in range(3):
        target = f"synthetic-target-{index}"
        rows.extend((
            {
                "target_id": target,
                "canonical_record_id": f"human-{index}",
                "true_label": 0,
                "source_generator": None,
                "text": f"pleasant clean hotel room human account {index}",
            },
            {
                "target_id": target,
                "canonical_record_id": f"generated-{index}",
                "true_label": 1,
                "source_generator": source,
                "text": f"synthetic generated hotel review machine account {index}",
            },
        ))
    return _ordered_input(rows, language, "train", "source")


def logo_input(heldout: str = "qwen35_9b", language: str = "Chinese") -> dict[str, object]:
    rows = [{
        "target_id": "logo-target", "canonical_record_id": "logo-human",
        "true_label": 0, "source_generator": None,
        "text": "pleasant clean hotel room human account",
    }]
    for backend in (
        "qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b",
        "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b",
    ):
        if backend != heldout:
            rows.append({
                "target_id": "logo-target", "canonical_record_id": f"logo-{backend}",
                "true_label": 1, "source_generator": backend,
                "text": f"synthetic generated hotel review from {backend}",
            })
    return _ordered_input(rows, language, "train", "logo")


def make_writable_tree(path: Path) -> None:
    for child in path.iterdir():
        child.chmod(0o644)
    path.chmod(0o755)


class FreezeTests(unittest.TestCase):
    def test_svc_c_1_freeze_is_valid_and_read_only(self) -> None:
        value = validate_svc_freeze(SVC_FREEZE_PATH)
        self.assertEqual(value["selected_C"], 1.0)
        self.assertTrue(value["default_retained"])
        self.assertEqual(value["rejected_C_values"], [0.1, 10.0])
        self.assertEqual(stat.S_IMODE(SVC_FREEZE_PATH.stat().st_mode), 0o444)

    def test_wrong_svc_c_is_rejected(self) -> None:
        value = validate_svc_freeze(SVC_FREEZE_PATH)
        value["selected_C"] = 10.0
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad-freeze.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(FinalFreezeError):
                validate_svc_freeze(path)

    def test_final_methodology_freeze_binds_every_prior_freeze(self) -> None:
        value = validate_final_methodology_freeze(FINAL_FREEZE_PATH)
        self.assertEqual(value["prior_freezes"]["lowercase"]["file_sha256"], LOWERCASE_FILE_SHA256)
        self.assertEqual(value["prior_freezes"]["lowercase"]["payload_sha256"], LOWERCASE_PAYLOAD_SHA256)
        self.assertEqual(value["prior_freezes"]["logistic_regression_C"]["file_sha256"], LR_FILE_SHA256)
        self.assertEqual(value["prior_freezes"]["logistic_regression_C"]["payload_sha256"], LR_PAYLOAD_SHA256)
        self.assertEqual(value["classifiers"]["primary"]["C"], 100.0)
        self.assertEqual(value["classifiers"]["sensitivity"]["C"], 1.0)
        self.assertEqual(stat.S_IMODE(FINAL_FREEZE_PATH.stat().st_mode), 0o444)


class TopologyAndPopulationTests(unittest.TestCase):
    def test_phase_a_has_80_source_and_80_logo_shared_bundles(self) -> None:
        topology = phase_a_topology()
        self.assertEqual(len(topology), 160)
        self.assertEqual(sum(item["training_regime"] == "source" for item in topology), 80)
        self.assertEqual(sum(item["training_regime"] == "logo" for item in topology), 80)
        self.assertEqual(len({scientific_hash(item) for item in topology}), 160)

    def test_phase_b_counts_and_source_reuse(self) -> None:
        topology = phase_b_topology()
        self.assertEqual(len(topology), 1440)
        for classifier in ("logistic_regression", "linear_svc"):
            selected = [item for item in topology if item["classifier"] == classifier]
            self.assertEqual(len(selected), 720)
            self.assertEqual(sum(item["regime"] == "seen" for item in selected), 80)
            self.assertEqual(sum(item["regime"] == "cross_generator" for item in selected), 560)
            self.assertEqual(sum(item["regime"] == "logo" for item in selected), 80)
            source = [item for item in selected if item["language"] == "Chinese" and item["source_generator"] == "qwen35_9b"]
            self.assertEqual(len(source), 8)
            self.assertEqual(len({item["phase_a_topology_sha256"] for item in source}), 1)

    def test_source_and_logo_population_multiplicities(self) -> None:
        source_topology = next(item for item in phase_a_topology() if item["training_regime"] == "source")
        logo_topology = next(item for item in phase_a_topology() if item["training_regime"] == "logo")
        validate_training_population(source_topology, source_input(source_topology["source_generator"]))
        validate_training_population(logo_topology, logo_input(logo_topology["heldout_generator"]))
        bad = copy.deepcopy(logo_input(logo_topology["heldout_generator"]))
        bad["rows"][1]["source_generator"] = logo_topology["heldout_generator"]
        with self.assertRaises(ProductionContractError):
            validate_training_population(logo_topology, bad)


class SerializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.topology = next(
            item for item in phase_a_topology()
            if item["training_regime"] == "source" and item["language"] == "Chinese"
            and item["source_generator"] == "qwen35_9b"
        )
        cls.bundle = fit_model_bundle(cls.topology, source_input(), "synthetic-fixture", cls.root)

    @classmethod
    def tearDownClass(cls) -> None:
        make_writable_tree(cls.bundle)
        cls.temporary.cleanup()

    def test_bundle_is_content_addressed_immutable_and_shared(self) -> None:
        manifest = validate_model_bundle(self.bundle, load_objects=True, require_read_only=True)
        self.assertEqual(self.bundle.name, manifest["identity_sha256"])
        self.assertEqual(manifest["vectorizer_fit_count"], 1)
        self.assertEqual(manifest["classifier_fit_counts"], {"logistic_regression": 1, "linear_svc": 1})
        self.assertTrue(manifest["shared_representation_between_classifiers"])
        self.assertEqual(stat.S_IMODE(self.bundle.stat().st_mode), 0o555)

    def test_hash_mismatch_is_rejected_before_load(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / self.bundle.name
            shutil.copytree(self.bundle, target)
            (target / "linear_svc.joblib").chmod(0o644)
            with (target / "linear_svc.joblib").open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(ProductionContractError, "artifact hash mismatch"):
                validate_model_bundle(target, load_objects=True)

    def test_convergence_invalid_bundle_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / self.bundle.name
            shutil.copytree(self.bundle, target)
            target.chmod(0o755)
            manifest_path = target / "manifest.json"
            manifest_path.chmod(0o644)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["fit_provenance"]["linear_svc"]["convergence_state"] = "invalid"
            manifest["bundle_payload_sha256"] = model_bundle_payload_sha256(manifest)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ProductionContractError, "convergence-invalid"):
                validate_model_bundle(target)

    def test_perfect_160_bundle_structural_fixture_reconciles(self) -> None:
        base = validate_model_bundle(self.bundle)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle_dirs = []
            for topology in phase_a_topology():
                data = (
                    source_input(topology["source_generator"], topology["language"])
                    if topology["training_regime"] == "source"
                    else logo_input(topology["heldout_generator"], topology["language"])
                )
                identity = build_bundle_identity(topology, data, "synthetic-reconciliation")
                manifest = copy.deepcopy(base)
                manifest["identity"] = identity
                manifest["identity_sha256"] = scientific_hash(identity)
                manifest["population"] = {"targets": data["target_count"], "rows": data["row_count"]}
                manifest["bundle_payload_sha256"] = model_bundle_payload_sha256(manifest)
                bundle = root / manifest["identity_sha256"]
                bundle.mkdir()
                for record in manifest["artifacts"].values():
                    os.link(self.bundle / record["path"], bundle / record["path"])
                manifest_path = bundle / "manifest.json"
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                manifest_path.chmod(0o444)
                bundle.chmod(0o555)
                bundle_dirs.append(bundle)
            report = reconcile_model_bundles(bundle_dirs)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["completed_valid_bundles"], 160)
            self.assertEqual(report["expected_classifier_fits"], 320)
            for bundle in bundle_dirs:
                bundle.chmod(0o755)
                for path in bundle.iterdir():
                    path.chmod(0o644)


class FirewallAndStaticGateTests(unittest.TestCase):
    def test_test_gate_fails_closed_and_synthetic_authorization_value_succeeds(self) -> None:
        with self.assertRaisesRegex(ProductionContractError, "TEST access denied"):
            require_test_authorization({})
        require_test_authorization({TEST_AUTHORIZATION_ENV: "YES"})

    def test_production_modules_import_no_performance_helpers(self) -> None:
        forbidden = {"sklearn.metrics", "f1_score", "accuracy_score", "roc_auc_score", "confusion_matrix"}
        for path in (
            ROOT / "scripts/maideup_detector_production_contract_v1.py",
            ROOT / "scripts/run_maideup_detector_production_v1.py",
            ROOT / "scripts/maideup_detector_prediction_only_contract_v1.py",
            ROOT / "scripts/run_maideup_detector_prediction_only_v1.py",
        ):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            imports = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    imports.add(node.module or "")
                    imports.update(alias.name for alias in node.names)
            self.assertTrue(imports.isdisjoint(forbidden), path)

    def test_prediction_commands_contain_no_fit_call(self) -> None:
        path = ROOT / "scripts/run_maideup_detector_production_v1.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = {
            node.name: node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for name in ("predict_source_target", "predict_logo"):
            calls = [ast.unparse(node.func) for node in ast.walk(functions[name]) if isinstance(node, ast.Call)]
            self.assertFalse(any(call == "fit" or call.endswith(".fit") or "fit_model_bundle" in call for call in calls))

    def test_slurm_wrappers_are_syntax_valid_non_submitting_and_gated(self) -> None:
        for path in WRAPPERS:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("sbatch ", text)
        for path in WRAPPERS[2:4]:
            self.assertIn("${MAIDEUP_DETECTOR_PRODUCTION_TEST_AUTHORIZED:-}", path.read_text(encoding="utf-8"))

    def test_phase_c_wrapper_runs_prediction_reconciliation_only(self) -> None:
        text = WRAPPERS[4].read_text(encoding="utf-8")
        executable_lines = [
            line.strip() for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        executable_text = "\n".join(executable_lines)
        self.assertNotIn("reconcile-models", executable_text)
        self.assertEqual(executable_text.count("reconcile-predictions"), 1)

    def test_static_gate_passes_without_production_namespace_creation(self) -> None:
        report = static_gate()
        self.assertEqual(report["status"], "PASS")
        self.assertFalse(report["canonical_test_review_content_opened"])
        self.assertFalse(report["production_performance_calculated"])
        self.assertEqual(report["phase_a_classifier_fits"], 320)
        self.assertEqual(sum(report["phase_b_per_classifier"].values()), 1440)


class PredictionReconciliationTests(unittest.TestCase):
    def test_perfect_1440_group_fixture_passes_without_performance(self) -> None:
        common, models, tests = bindings()
        identities = build_expected_group_identities(common, models, tests, "synthetic-perfect")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = {}
            expected = []
            for identity in identities:
                scores = [0.25, 0.75] if identity["classifier"] == "logistic_regression" else [-0.25, 0.75]
                ordering = [0, 1] if identity["classifier"] == "logistic_regression" else None
                payload = build_prediction_payload(identity, EXAMPLES, scores, ordering)
                digest = scientific_hash(identity)
                path = root / f"{digest}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                paths[digest] = path
                expected.append((identity, EXAMPLES))
            report = reconcile_prediction_artifacts(expected, paths)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["completed_valid_groups"], 1440)
        self.assertFalse(report["performance_calculated"])

    def test_duplicate_extra_malformed_and_wrong_identity_fail(self) -> None:
        common, models, tests = bindings()
        identities = build_expected_group_identities(common, models, tests, "synthetic-fail")
        report = reconcile_prediction_artifacts(
            [(identity, EXAMPLES) for identity in identities],
            {"extra": Path("does-not-exist")},
            duplicate_group_identities=["duplicate"],
            malformed_artifacts=["malformed"],
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["duplicate_group_identities"], ["duplicate"])
        identity = identities[0]
        payload = build_prediction_payload(identity, EXAMPLES, [0.25, 0.75], [0, 1])
        wrong = copy.deepcopy(identity)
        wrong["model_artifact_sha256"] = "0" * 64
        with self.assertRaises(Exception):
            validate_prediction_payload(payload, wrong, EXAMPLES)
        wrong = copy.deepcopy(identity)
        wrong["test_population_sha256"] = "0" * 64
        with self.assertRaises(Exception):
            validate_prediction_payload(payload, wrong, EXAMPLES)


if __name__ == "__main__":
    unittest.main()
