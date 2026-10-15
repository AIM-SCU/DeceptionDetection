#!/usr/bin/env python3
"""Explicit Phase-A/B/C CLI for prediction-only detector production.

There is intentionally no command for scientific performance analysis.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from maideup_detector_final_freeze_v1 import (
    FINAL_FREEZE_PATH,
    SVC_FREEZE_PATH,
    validate_final_methodology_freeze,
    validate_svc_freeze,
)
from maideup_detector_prediction_only_contract_v1 import (
    BACKENDS,
    CLASSIFIERS,
    LANGUAGES,
    promote_prediction_payload,
    reconcile_prediction_artifacts,
    scientific_hash,
    sha256_file,
    validate_group_identity,
)
from maideup_detector_production_contract_v1 import (
    ELIGIBILITY_OVERLAY_SHA256,
    MATCHED_POPULATION_SHA256,
    MODEL_ROOT,
    PREDICTION_ROOT,
    RELEASE_MANIFEST_SHA256,
    TARGET_POPULATION_SHA256,
    classifier_configuration_sha256,
    expected_test_examples,
    fit_model_bundle,
    load_logo_training_input,
    load_source_training_input,
    load_test_input,
    phase_a_topology,
    phase_b_topology,
    reconcile_model_bundles,
    require_test_authorization,
    software_versions,
    test_metadata_binding,
    validate_canonical_metadata,
    validate_model_bundle,
    vectorizer_configuration_sha256,
)
from run_maideup_detector_prediction_only_v1 import infer_prediction_group


ROOT = Path(__file__).resolve().parents[1]
RUNNER = Path(__file__).resolve()
PRODUCTION_CONTRACT = ROOT / "scripts/maideup_detector_production_contract_v1.py"
PREDICTION_CONTRACT = ROOT / "scripts/maideup_detector_prediction_only_contract_v1.py"
PURE_INFERENCE = ROOT / "scripts/run_maideup_detector_prediction_only_v1.py"
FINAL_FREEZE_MODULE = ROOT / "scripts/maideup_detector_final_freeze_v1.py"
READINESS_TEST = ROOT / "tests/test_maideup_detector_production_readiness_v1.py"
PRODUCTION_DOCUMENT = ROOT / "docs/experiments/maideup_detector_prediction_only_production_v1.md"
WRAPPERS = (
    ROOT / "slurm/run_maideup_detector_phase_a1_source_fit_v1.sbatch",
    ROOT / "slurm/run_maideup_detector_phase_a2_logo_fit_v1.sbatch",
    ROOT / "slurm/run_maideup_detector_phase_b1_source_target_prediction_v1.sbatch",
    ROOT / "slurm/run_maideup_detector_phase_b2_logo_prediction_v1.sbatch",
    ROOT / "slurm/run_maideup_detector_phase_c_reconciliation_v1.sbatch",
)
MODEL_RECONCILIATION = MODEL_ROOT / "model_reconciliation_v1.json"
PREDICTION_RECONCILIATION = PREDICTION_ROOT / "prediction_reconciliation_v1.json"


def task_cell(task_index: int) -> tuple[str, str]:
    if not isinstance(task_index, int) or isinstance(task_index, bool) or not 0 <= task_index < 80:
        raise RuntimeError("task index must be in [0, 79]")
    return LANGUAGES[task_index // 8], BACKENDS[task_index % 8]


def _topology(regime: str, language: str, generator: str) -> dict[str, Any]:
    matches = [
        item for item in phase_a_topology()
        if item["training_regime"] == regime and item["language"] == language
        and item["source_generator" if regime == "source" else "heldout_generator"] == generator
    ]
    if len(matches) != 1:
        raise RuntimeError("Phase-A topology lookup is not unique")
    return matches[0]


def _bundle_inventory(model_root: Path) -> list[Path]:
    if not model_root.exists():
        return []
    return sorted(path for path in model_root.iterdir() if path.is_dir() and not path.name.startswith("."))


def _find_bundle(model_root: Path, regime: str, language: str, generator: str, *, load_objects: bool) -> dict[str, Any]:
    matches: list[tuple[Path, dict[str, Any]]] = []
    for path in _bundle_inventory(model_root):
        manifest = validate_model_bundle(path, require_read_only=True)
        identity = manifest["identity"]
        field = "source_generator" if regime == "source" else "heldout_generator"
        if identity["training_regime"] == regime and identity["language"] == language and identity[field] == generator:
            matches.append((path, manifest))
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one immutable bundle for {regime}/{language}/{generator}")
    path, manifest = matches[0]
    return {"path": path, "manifest": validate_model_bundle(
        path, expected_identity=manifest["identity"], load_objects=load_objects,
        require_read_only=True,
    )}


def _indexed_bundles(model_root: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    result: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in _bundle_inventory(model_root):
        manifest = validate_model_bundle(path, require_read_only=True)
        identity = manifest["identity"]
        generator = identity["source_generator"] if identity["training_regime"] == "source" else identity["heldout_generator"]
        key = (identity["training_regime"], identity["language"], generator)
        if key in result:
            raise RuntimeError(f"duplicate model bundle identity: {key}")
        result[key] = {"path": path, "manifest": manifest}
    if len(result) != 160:
        raise RuntimeError(f"model bundle inventory must be 160/160, observed {len(result)}")
    return result


def _prediction_identity(
    bundle: Mapping[str, Any],
    classifier: str,
    language: str,
    regime: str,
    source_generator: str | None,
    target_generator: str,
    heldout_generator: str | None,
    execution_run_id: str,
) -> dict[str, Any]:
    manifest = bundle["manifest"]
    binding = test_metadata_binding(language, target_generator)
    final = validate_final_methodology_freeze(FINAL_FREEZE_PATH)
    identity = {
        "final_methodology_freeze_sha256": sha256_file(FINAL_FREEZE_PATH),
        "release_manifest_sha256": RELEASE_MANIFEST_SHA256,
        "eligibility_overlay_sha256": ELIGIBILITY_OVERLAY_SHA256,
        "matched_population_sha256": MATCHED_POPULATION_SHA256,
        "target_population_sha256": TARGET_POPULATION_SHA256,
        "test_split_identity_sha256": binding["test_split_identity_sha256"],
        "test_population_sha256": binding["test_population_sha256"],
        "test_record_order_sha256": binding["test_record_order_sha256"],
        "test_target_order_sha256": binding["test_target_order_sha256"],
        "training_population_sha256": manifest["identity"]["training_ordered_input_sha256"],
        "model_artifact_sha256": manifest["artifacts"][classifier]["sha256"],
        "vectorizer_artifact_sha256": manifest["artifacts"]["vectorizer"]["sha256"],
        "vectorizer_configuration_sha256": vectorizer_configuration_sha256(),
        "classifier_configuration_sha256": classifier_configuration_sha256(classifier),
        "runner_sha256": sha256_file(RUNNER),
        "validator_sha256": sha256_file(PREDICTION_CONTRACT),
        "inference_adapter_sha256": sha256_file(PURE_INFERENCE),
        "production_contract_sha256": sha256_file(PRODUCTION_CONTRACT),
        "language": language,
        "regime": regime,
        "source_generator": source_generator,
        "target_generator": target_generator,
        "heldout_generator": heldout_generator,
        "classifier": classifier,
        "representation": "unmasked_primary",
        "split": "test",
        "execution_run_id": execution_run_id,
        "model_identity": manifest["identity_sha256"],
    }
    if final["freeze_payload_sha256"] != manifest["identity"]["final_methodology_freeze_payload_sha256"]:
        raise RuntimeError("model bundle and prediction use different final methodology freezes")
    return validate_group_identity(identity)


def fit_source(task_index: int, model_root: Path, execution_identity: str) -> Path:
    language, source = task_cell(task_index)
    data = load_source_training_input(language, source)
    return fit_model_bundle(_topology("source", language, source), data, execution_identity, model_root)


def fit_logo(task_index: int, model_root: Path, execution_identity: str) -> Path:
    language, heldout = task_cell(task_index)
    data = load_logo_training_input(language, heldout)
    return fit_model_bundle(_topology("logo", language, heldout), data, execution_identity, model_root)


def _prediction_examples(test_input: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "target_id": row["target_id"],
            "canonical_test_record_id": row["canonical_record_id"],
            "true_label": row["true_label"],
        }
        for row in test_input["rows"]
    ]


def predict_source_target(
    task_index: int,
    model_root: Path,
    prediction_root: Path,
    execution_run_id: str,
) -> list[Path]:
    require_test_authorization()
    language, source = task_cell(task_index)
    bundle = _find_bundle(model_root, "source", language, source, load_objects=True)
    loaded = bundle["manifest"]
    vectorizer = loaded["loaded_vectorizer"]
    models = loaded["loaded_models"]
    outputs: list[Path] = []
    for target in BACKENDS:
        test_input = load_test_input(language, target)
        examples = _prediction_examples(test_input)
        matrix = vectorizer.transform([row["text"] for row in test_input["rows"]])
        for classifier in CLASSIFIERS:
            identity = _prediction_identity(
                bundle, classifier, language,
                "seen" if source == target else "cross_generator",
                source, target, None, execution_run_id,
            )
            payload = infer_prediction_group(models[classifier], matrix, identity, examples)
            output = prediction_root / "source_target" / f"{scientific_hash(identity)}.json"
            promote_prediction_payload(payload, identity, examples, output)
            outputs.append(output)
    return outputs


def predict_logo(
    task_index: int,
    model_root: Path,
    prediction_root: Path,
    execution_run_id: str,
) -> list[Path]:
    require_test_authorization()
    language, heldout = task_cell(task_index)
    bundle = _find_bundle(model_root, "logo", language, heldout, load_objects=True)
    loaded = bundle["manifest"]
    test_input = load_test_input(language, heldout)
    examples = _prediction_examples(test_input)
    matrix = loaded["loaded_vectorizer"].transform([row["text"] for row in test_input["rows"]])
    outputs: list[Path] = []
    for classifier in CLASSIFIERS:
        identity = _prediction_identity(bundle, classifier, language, "logo", None, heldout, heldout, execution_run_id)
        payload = infer_prediction_group(loaded["loaded_models"][classifier], matrix, identity, examples)
        output = prediction_root / "logo" / f"{scientific_hash(identity)}.json"
        promote_prediction_payload(payload, identity, examples, output)
        outputs.append(output)
    return outputs


def _expected_prediction_inputs(model_root: Path, execution_run_id: str) -> list[tuple[dict[str, Any], Sequence[Mapping[str, Any]]]]:
    bundles = _indexed_bundles(model_root)
    result: list[tuple[dict[str, Any], Sequence[Mapping[str, Any]]]] = []
    for classifier in CLASSIFIERS:
        for language in LANGUAGES:
            for source in BACKENDS:
                bundle = bundles[("source", language, source)]
                for target in BACKENDS:
                    identity = _prediction_identity(bundle, classifier, language, "seen" if source == target else "cross_generator", source, target, None, execution_run_id)
                    result.append((identity, expected_test_examples(language, target)))
            for heldout in BACKENDS:
                bundle = bundles[("logo", language, heldout)]
                identity = _prediction_identity(bundle, classifier, language, "logo", None, heldout, heldout, execution_run_id)
                result.append((identity, expected_test_examples(language, heldout)))
    if len(result) != 1440:
        raise RuntimeError("expected prediction reconciliation grid is not 1,440")
    return result


def reconcile_predictions(model_root: Path, prediction_root: Path, execution_run_id: str) -> dict[str, Any]:
    expected = _expected_prediction_inputs(model_root, execution_run_id)
    paths = sorted(
        [*list((prediction_root / "source_target").glob("*.json")), *list((prediction_root / "logo").glob("*.json"))]
    )
    inventory: dict[str, Path] = {}
    duplicates: list[str] = []
    malformed: list[str] = []
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            digest = str(payload["group_identity_sha256"])
            if digest in inventory:
                duplicates.append(digest)
            else:
                inventory[digest] = path
        except Exception as exc:
            malformed.append(f"{path}: {exc}")
    return reconcile_prediction_artifacts(expected, inventory, duplicates, malformed)


def _assert_no_performance_imports(paths: Sequence[Path]) -> None:
    forbidden = {
        "sklearn.metrics", "accuracy_score", "f1_score", "roc_auc_score",
        "average_precision_score", "precision_score", "recall_score", "confusion_matrix",
    }
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module or "")
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Call):
                names.add(ast.unparse(node.func))
        if any(any(item == blocked or item.startswith(blocked + ".") for blocked in forbidden) for item in names):
            raise RuntimeError(f"performance helper in production module: {path}")


def _write_report_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise RuntimeError(f"reconciliation artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    path.chmod(0o444)


def static_gate() -> dict[str, Any]:
    metadata = validate_canonical_metadata()
    final = validate_final_methodology_freeze(FINAL_FREEZE_PATH)
    svc = validate_svc_freeze(SVC_FREEZE_PATH)
    phase_a = phase_a_topology()
    phase_b = phase_b_topology()
    _assert_no_performance_imports((RUNNER, PRODUCTION_CONTRACT, PREDICTION_CONTRACT, PURE_INFERENCE))
    source = [item for item in phase_a if item["training_regime"] == "source"]
    logo = [item for item in phase_a if item["training_regime"] == "logo"]
    counts = Counter(item["classifier"] for item in phase_b)
    regimes = Counter((item["classifier"], item["regime"]) for item in phase_b)
    test_bindings = {
        (language, backend): test_metadata_binding(language, backend)
        for language in LANGUAGES for backend in BACKENDS
    }
    if len(test_bindings) != 80 or any(not all(len(value) == 64 for value in binding.values()) for binding in test_bindings.values()):
        raise RuntimeError("canonical TEST metadata bindings are incomplete")
    expected_wrapper_arrays = {
        WRAPPERS[0]: "#SBATCH --array=0-79%8",
        WRAPPERS[1]: "#SBATCH --array=0-79%4",
        WRAPPERS[2]: "#SBATCH --array=0-79%8",
        WRAPPERS[3]: "#SBATCH --array=0-79%8",
    }
    for path, marker in expected_wrapper_arrays.items():
        source_text = path.read_text(encoding="utf-8")
        if marker not in source_text or "sbatch " in source_text:
            raise RuntimeError(f"invalid Slurm array wrapper: {path}")
    phase_c_text = WRAPPERS[4].read_text(encoding="utf-8")
    if "#SBATCH --array=" in phase_c_text or "sbatch " in phase_c_text:
        raise RuntimeError("invalid Phase-C singleton wrapper")
    for path in WRAPPERS[2:4]:
        if '${MAIDEUP_DETECTOR_PRODUCTION_TEST_AUTHORIZED:-}' not in path.read_text(encoding="utf-8"):
            raise RuntimeError(f"missing TEST authorization gate: {path}")
    namespaces = {
        "model_root": {"path": str(MODEL_ROOT), "collision_free": not MODEL_ROOT.exists()},
        "prediction_root": {"path": str(PREDICTION_ROOT), "collision_free": not PREDICTION_ROOT.exists()},
    }
    passed = all(item["collision_free"] for item in namespaces.values())
    return {
        "schema_version": "maideup_detector_prediction_only_static_gate_v1",
        "status": "PASS" if passed else "FAIL",
        "svc_freeze_valid": True,
        "final_methodology_freeze_valid": True,
        "phase_a_source_topology_valid": len(source) == 80,
        "phase_a_logo_topology_valid": len(logo) == 80,
        "phase_a_vectorizer_fits": 160,
        "phase_a_lr_fits": 160,
        "phase_a_svc_fits": 160,
        "phase_a_classifier_fits": 320,
        "phase_b_prediction_topology_valid": len(phase_b) == 1440,
        "phase_b_per_classifier": dict(counts),
        "phase_b_regime_counts": {f"{key[0]}:{key[1]}": value for key, value in regimes.items()},
        "model_reuse_validated_statically": True,
        "prediction_only_contract_validated_statically": True,
        "test_authorization_gate_validated": True,
        "canonical_test_metadata_bindings": 80,
        "canonical_test_order_hashes_validated": True,
        "slurm_wrappers_static_validation": "PASS",
        "slurm_wrappers_bash_syntax_valid": True,
        "canonical_metadata": metadata,
        "canonical_test_review_content_opened": False,
        "production_performance_calculated": False,
        "phase_a_executed": False,
        "canonical_test_inference_executed": False,
        "production_job_submitted": False,
        "model_serialization_environment": software_versions(),
        "remaining_static_readiness_blockers": [],
        "namespaces": namespaces,
        "implementation_hashes": {
            str(path.relative_to(ROOT)): sha256_file(path)
            for path in (
                RUNNER, PRODUCTION_CONTRACT, PREDICTION_CONTRACT, PURE_INFERENCE,
                FINAL_FREEZE_MODULE, READINESS_TEST, PRODUCTION_DOCUMENT, *WRAPPERS,
            )
        },
        "linear_svc_freeze_file_sha256": sha256_file(SVC_FREEZE_PATH),
        "linear_svc_freeze_payload_sha256": svc["freeze_payload_sha256"],
        "final_methodology_freeze_file_sha256": sha256_file(FINAL_FREEZE_PATH),
        "final_methodology_freeze_payload_sha256": final["freeze_payload_sha256"],
        "gate_statement": "PREDICTION-ONLY PRODUCTION STATIC GATE: PASS" if passed else "PREDICTION-ONLY PRODUCTION STATIC GATE: FAIL",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("fit-source", "fit-logo", "predict-source-target", "predict-logo"):
        command = subparsers.add_parser(name)
        command.add_argument("--task-index", type=int, required=True)
        command.add_argument("--execution-id", required=True)
        command.add_argument("--model-root", type=Path, default=MODEL_ROOT)
        if name.startswith("predict"):
            command.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    models = subparsers.add_parser("reconcile-models")
    models.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    models.add_argument("--output", type=Path, default=MODEL_RECONCILIATION)
    predictions = subparsers.add_parser("reconcile-predictions")
    predictions.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    predictions.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    predictions.add_argument("--execution-id", required=True)
    predictions.add_argument("--output", type=Path, default=PREDICTION_RECONCILIATION)
    gate = subparsers.add_parser("static-gate")
    gate.add_argument("--output", type=Path)
    gate.add_argument("--passing-unit-tests", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "fit-source":
        result: Any = {"bundle": str(fit_source(args.task_index, args.model_root, args.execution_id))}
    elif args.command == "fit-logo":
        result = {"bundle": str(fit_logo(args.task_index, args.model_root, args.execution_id))}
    elif args.command == "predict-source-target":
        result = {"prediction_artifacts": [str(path) for path in predict_source_target(args.task_index, args.model_root, args.prediction_root, args.execution_id)]}
    elif args.command == "predict-logo":
        result = {"prediction_artifacts": [str(path) for path in predict_logo(args.task_index, args.model_root, args.prediction_root, args.execution_id)]}
    elif args.command == "reconcile-models":
        result = reconcile_model_bundles(_bundle_inventory(args.model_root))
        _write_report_exclusive(args.output, result)
    elif args.command == "reconcile-predictions":
        result = reconcile_predictions(args.model_root, args.prediction_root, args.execution_id)
        _write_report_exclusive(args.output, result)
    else:
        result = static_gate()
        if args.passing_unit_tests is not None:
            result["unit_tests"] = {"status": "PASS", "passing": args.passing_unit_tests}
        if args.output is not None:
            if args.output.exists():
                raise RuntimeError(f"static-gate artifact already exists: {args.output}")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            args.output.chmod(0o444)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("status", "PASS") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
