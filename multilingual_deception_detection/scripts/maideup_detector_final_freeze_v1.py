#!/usr/bin/env python3
"""Create and validate the final MAIDE-UP classical-detector freezes.

This readiness utility reads scientific metadata only. It never opens review
text, fits a model, performs inference, or computes a performance statistic.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping

from maideup_detector_protocol_v2 import scientific_hash, sha256_file


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs/maideup_detector_validation_protocol_v2.json"
LOWERCASE_FREEZE_PATH = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage1_v2/reconciliation/lowercase_freeze_v2.json"
LR_FREEZE_PATH = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage2_lr_c_v2/reconciliation/lr_c_freeze_v2.json"
STAGE3_RECONCILIATION_PATH = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage3_linearsvc_c_v2/reconciliation/stage3_reconciliation_v2.json"
STAGE3_REVIEW_PATH = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage3_linearsvc_c_v2/reconciliation/linearsvc_c_review_v2.json"
SVC_FREEZE_PATH = ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage3_linearsvc_c_v2/reconciliation/linearsvc_c_freeze_v2.json"
FINAL_FREEZE_PATH = ROOT / "data/evaluation/maideup_multigen_v2/detector_final_methodology_v1/final_detector_methodology_freeze_v1.json"

PROTOCOL_SHA256 = "2df92e34df611bcc2327096053ac3854f8dcdfe70c9666794866f515d3078210"
LOWERCASE_FILE_SHA256 = "7bc28549f235af851da3f58f681fd3182fb4feec2f7ce40580deb9d7dbe9ca00"
LOWERCASE_PAYLOAD_SHA256 = "d5c5495bdd1e80fa3633105a2e56b84ac3619727086e70ff6c7d89c1e952a3f6"
LR_FILE_SHA256 = "b2d5be5180023e8f4fb3dc239a25c6e7d81f321df4a34a376d19289e0a83efc0"
LR_PAYLOAD_SHA256 = "db483a56f0a004d45defe5c33cf3507bf022338030a9dbac0752b2210884c1e0"
STAGE3_RECONCILIATION_SHA256 = "8ce175eef4b1ca31a39f8aa2219cd2836a20312c399bb292c9b21bff9bcc1fa8"
STAGE3_REVIEW_SHA256 = "5a40e4f36fb349b0d4f2b117e9139c9c73fa4ae40c9a95bf634323cd0b5292a0"
STAGE3_REVIEW_PAYLOAD_SHA256 = "db5acaf97a4ef2a36a10f630f448a9e3894aa12fde22347347055e003528ea1d"
FEATURE_CAP_RECONCILIATION_SHA256 = "6026ad6667393492a95ebb8ca4a3b69dba420245d406f477da9169b35798ff86"

SVC_FREEZE_SCHEMA = "maideup_detector_linearsvc_c_freeze_v2"
FINAL_FREEZE_SCHEMA = "maideup_detector_final_methodology_freeze_v1"

VECTORIZER_CONFIGURATION = {
    "implementation": "NFCCharTfidfVectorizer_v1",
    "input_field": "rendered_review_text",
    "unicode_normalization": "NFC",
    "compatibility_normalization": None,
    "language_specific_preprocessing": False,
    "lowercase": True,
    "strip_accents": None,
    "analyzer": "char",
    "ngram_range": [3, 5],
    "min_df": 2,
    "max_df": 1.0,
    "max_features": 200000,
    "max_features_status": "FROZEN_VALIDATED_NON_BINDING_GLOBAL_CEILING",
    "binary": False,
    "dtype": "float64",
    "norm": "l2",
    "use_idf": True,
    "smooth_idf": True,
    "sublinear_tf": False,
}

LR_CONFIGURATION = {
    "classifier": "logistic_regression",
    "role": "PRIMARY",
    "penalty": "l2",
    "solver": "lbfgs",
    "dual": False,
    "tol": 1e-4,
    "C": 100.0,
    "fit_intercept": True,
    "class_weight": "balanced",
    "random_state": 12345,
    "max_iter": 2000,
    "verbose": 0,
    "warm_start": False,
    "sample_weight": None,
    "decision_rule": "GENERATED if P(GENERATED) >= 0.5",
    "threshold": 0.5,
}

SVC_CONFIGURATION = {
    "classifier": "linear_svc",
    "role": "SENSITIVITY",
    "penalty": "l2",
    "loss": "squared_hinge",
    "dual": True,
    "tol": 1e-4,
    "C": 1.0,
    "fit_intercept": True,
    "intercept_scaling": 1,
    "class_weight": "balanced",
    "max_iter": 20000,
    "random_state": 12345,
    "sample_weight": None,
    "decision_rule": "GENERATED if decision_function >= 0",
    "decision_boundary": 0.0,
    "probability_calibration": False,
}


class FinalFreezeError(RuntimeError):
    """A final scientific freeze invariant failed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise FinalFreezeError(message)


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FinalFreezeError(f"missing or malformed artifact: {path}") from exc
    require(isinstance(value, dict), f"artifact is not an object: {path}")
    return value


def _payload_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("freeze_payload_sha256", None)
    return scientific_hash(payload)


def validate_prior_freezes() -> tuple[dict[str, Any], dict[str, Any]]:
    for path, expected in (
        (PROTOCOL_PATH, PROTOCOL_SHA256),
        (LOWERCASE_FREEZE_PATH, LOWERCASE_FILE_SHA256),
        (LR_FREEZE_PATH, LR_FILE_SHA256),
        (STAGE3_RECONCILIATION_PATH, STAGE3_RECONCILIATION_SHA256),
        (STAGE3_REVIEW_PATH, STAGE3_REVIEW_SHA256),
    ):
        require(sha256_file(path) == expected, f"frozen file hash mismatch: {path}")
    lowercase = _load_json(LOWERCASE_FREEZE_PATH)
    lr = _load_json(LR_FREEZE_PATH)
    require(lowercase.get("selected_lowercase") is True, "lowercase=True is not frozen")
    require(lowercase.get("freeze_payload_sha256") == LOWERCASE_PAYLOAD_SHA256, "lowercase payload mismatch")
    require(lr.get("selected_C") == 100.0 and lr.get("role") == "PRIMARY", "LR C=100 PRIMARY is not frozen")
    require(lr.get("freeze_payload_sha256") == LR_PAYLOAD_SHA256, "LR payload mismatch")
    require(lowercase.get("test_data_used") is False and lr.get("test_data_used") is False, "prior freeze reports test use")
    return lowercase, lr


def build_svc_freeze(decision_timestamp_utc: str, scientific_approver: str) -> dict[str, Any]:
    require(decision_timestamp_utc.endswith("Z") and scientific_approver.strip(), "SVC freeze requires UTC timestamp and approver")
    lowercase, lr = validate_prior_freezes()
    reconciliation = _load_json(STAGE3_RECONCILIATION_PATH)
    review = _load_json(STAGE3_REVIEW_PATH)
    require(reconciliation.get("status") == "PASS", "Stage-3 reconciliation did not pass")
    require(reconciliation.get("completed_valid_results") == 240, "Stage-3 reconciliation is not 240/240")
    require(not any(reconciliation.get(name) for name in (
        "missing_cells", "malformed_cells", "scientific_hash_mismatches",
        "implementation_hash_mismatches", "cache_hash_mismatches",
        "invalid_convergence_cells", "unexpected_entries", "failure_artifacts",
        "duplicate_identities",
    )), "Stage-3 reconciliation contains failures")
    require(review.get("comparison_payload_sha256") == STAGE3_REVIEW_PAYLOAD_SHA256, "Stage-3 review payload mismatch")
    require(review.get("recommended_C") == 1.0 and review.get("result_count") == 240, "Stage-3 review does not support C=1")
    require(review.get("primary_classifier_remains_logistic_regression") is True, "Stage-3 changed the primary classifier")
    require(review.get("test_data_used") is False, "Stage-3 review reports test use")
    criteria = review.get("replacement_criteria", {})
    require(set(criteria) == {"0.1", "10.0"} and not any(all(item.values()) for item in criteria.values()), "unexpected Stage-3 replacement result")
    value: dict[str, Any] = {
        "schema_version": SVC_FREEZE_SCHEMA,
        "status": "FROZEN_AFTER_STAGE3_VALIDATION",
        "classifier": "linear_svc",
        "role": "SENSITIVITY",
        "selected_C": 1.0,
        "default_C": 1.0,
        "evaluated_C_values": [0.1, 1.0, 10.0],
        "rejected_C_values": [0.1, 10.0],
        "default_retained": True,
        "frozen_classifier_configuration": SVC_CONFIGURATION,
        "protocol_config_path": _relative(PROTOCOL_PATH),
        "protocol_config_sha256": PROTOCOL_SHA256,
        "lowercase_freeze_path": _relative(LOWERCASE_FREEZE_PATH),
        "lowercase_freeze_file_sha256": LOWERCASE_FILE_SHA256,
        "lowercase_freeze_payload_sha256": lowercase["freeze_payload_sha256"],
        "lr_c_freeze_path": _relative(LR_FREEZE_PATH),
        "lr_c_freeze_file_sha256": LR_FILE_SHA256,
        "lr_c_freeze_payload_sha256": lr["freeze_payload_sha256"],
        "stage3_reconciliation_path": _relative(STAGE3_RECONCILIATION_PATH),
        "stage3_reconciliation_sha256": STAGE3_RECONCILIATION_SHA256,
        "stage3_comparison_path": _relative(STAGE3_REVIEW_PATH),
        "stage3_comparison_file_sha256": STAGE3_REVIEW_SHA256,
        "stage3_comparison_payload_sha256": STAGE3_REVIEW_PAYLOAD_SHA256,
        "replacement_criteria_results": criteria,
        "decision_statement": "Retain default LinearSVC C=1; neither C=0.1 nor C=10 satisfied the prospective replacement rule.",
        "per_language_C_allowed": False,
        "per_generator_C_allowed": False,
        "probability_calibration_allowed": False,
        "test_data_used": False,
        "stage3_results_rewritten": False,
        "further_svc_hyperparameter_exploration_authorized": False,
        "decision_timestamp_utc": decision_timestamp_utc,
        "scientific_approver": scientific_approver,
        "freeze_payload_sha256": "",
    }
    value["freeze_payload_sha256"] = _payload_sha256(value)
    return value


def validate_svc_freeze(path: Path = SVC_FREEZE_PATH) -> dict[str, Any]:
    value = _load_json(path)
    expected = build_svc_freeze(value.get("decision_timestamp_utc", ""), value.get("scientific_approver", ""))
    require(value == expected, "SVC freeze payload does not reproduce")
    require(value.get("freeze_payload_sha256") == _payload_sha256(value), "SVC freeze payload SHA-256 mismatch")
    require(value["selected_C"] == 1.0 and value["default_retained"] is True, "SVC freeze does not retain C=1")
    return value


def build_final_methodology_freeze(
    svc_freeze_path: Path,
    decision_timestamp_utc: str,
    scientific_approver: str,
) -> dict[str, Any]:
    require(decision_timestamp_utc.endswith("Z") and scientific_approver.strip(), "final freeze requires UTC timestamp and approver")
    lowercase, lr = validate_prior_freezes()
    svc = validate_svc_freeze(svc_freeze_path)
    value: dict[str, Any] = {
        "schema_version": FINAL_FREEZE_SCHEMA,
        "status": "FINAL_DETECTOR_METHODOLOGY_FROZEN",
        "scientific_scope": "canonical_primary_unmasked_classical_detector",
        "prior_freezes": {
            "lowercase": {
                "path": _relative(LOWERCASE_FREEZE_PATH),
                "file_sha256": LOWERCASE_FILE_SHA256,
                "payload_sha256": lowercase["freeze_payload_sha256"],
            },
            "logistic_regression_C": {
                "path": _relative(LR_FREEZE_PATH),
                "file_sha256": LR_FILE_SHA256,
                "payload_sha256": lr["freeze_payload_sha256"],
            },
            "linear_svc_C": {
                "path": _relative(svc_freeze_path),
                "file_sha256": sha256_file(svc_freeze_path),
                "payload_sha256": svc["freeze_payload_sha256"],
            },
            "feature_cap": {
                "max_features": 200000,
                "status": "FROZEN_VALIDATED_NON_BINDING_GLOBAL_CEILING",
                "reconciliation_path": "data/evaluation/maideup_multigen_v2/feature_cap_diagnostic_v1/reconciliation/production_reconciliation_v1.json",
                "reconciliation_sha256": FEATURE_CAP_RECONCILIATION_SHA256,
            },
        },
        "text": {
            "input": "canonical rendered review text",
            "representation": "unmasked_primary",
            "unicode_normalization": "NFC",
            "NFKC": False,
            "language_specific_preprocessing": False,
        },
        "vectorizer": VECTORIZER_CONFIGURATION,
        "classifiers": {
            "primary": LR_CONFIGURATION,
            "sensitivity": SVC_CONFIGURATION,
        },
        "population": {
            "detector_eligible_matched_targets": 9599,
            "train_targets": 7679,
            "validation_targets": 954,
            "test_targets": 966,
            "target_split_preserved": True,
        },
        "training_policy": {
            "fit_split": "train",
            "validation_role": "methodology_selection_only",
            "train_plus_validation_refit": False,
            "post_selection_refit": False,
            "test_enters_fitting": False,
        },
        "production_topology": {
            "source_vectorizer_fits": 80,
            "logo_vectorizer_fits": 80,
            "total_vectorizer_fits": 160,
            "source_lr_fits": 80,
            "logo_lr_fits": 80,
            "total_lr_fits": 160,
            "source_svc_fits": 80,
            "logo_svc_fits": 80,
            "total_svc_fits": 160,
            "total_classifier_fits": 320,
            "source_target_prediction_groups_per_classifier": 640,
            "logo_prediction_groups_per_classifier": 80,
            "prediction_groups_per_classifier": 720,
            "total_prediction_groups": 1440,
            "shared_vectorizer_between_classifiers": True,
            "refit_during_prediction": False,
        },
        "prediction_only_boundary": {
            "row_level_outputs_only": True,
            "true_label_role": "provenance_only",
            "prediction_label_comparison": False,
            "performance_calculation": False,
            "future_analysis_requires_separate_authorization": True,
        },
        "further_detector_hyperparameter_selection_permitted": False,
        "test_data_used_for_freeze": False,
        "decision_timestamp_utc": decision_timestamp_utc,
        "scientific_approver": scientific_approver,
        "freeze_payload_sha256": "",
    }
    value["freeze_payload_sha256"] = _payload_sha256(value)
    return value


def validate_final_methodology_freeze(path: Path = FINAL_FREEZE_PATH) -> dict[str, Any]:
    value = _load_json(path)
    svc_path = ROOT / value.get("prior_freezes", {}).get("linear_svc_C", {}).get("path", "missing")
    expected = build_final_methodology_freeze(
        svc_path,
        value.get("decision_timestamp_utc", ""),
        value.get("scientific_approver", ""),
    )
    require(value == expected, "final methodology freeze payload does not reproduce")
    require(value.get("freeze_payload_sha256") == _payload_sha256(value), "final methodology payload SHA-256 mismatch")
    return value


def _write_read_only(path: Path, value: Mapping[str, Any]) -> None:
    require(not path.exists(), f"freeze artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o444)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision-timestamp-utc", required=True)
    parser.add_argument("--scientific-approver", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    svc = build_svc_freeze(args.decision_timestamp_utc, args.scientific_approver)
    _write_read_only(SVC_FREEZE_PATH, svc)
    validate_svc_freeze(SVC_FREEZE_PATH)
    final = build_final_methodology_freeze(SVC_FREEZE_PATH, args.decision_timestamp_utc, args.scientific_approver)
    _write_read_only(FINAL_FREEZE_PATH, final)
    validate_final_methodology_freeze(FINAL_FREEZE_PATH)
    print(json.dumps({
        "status": "PASS",
        "svc_freeze": {
            "path": _relative(SVC_FREEZE_PATH),
            "file_sha256": sha256_file(SVC_FREEZE_PATH),
            "payload_sha256": svc["freeze_payload_sha256"],
        },
        "final_methodology_freeze": {
            "path": _relative(FINAL_FREEZE_PATH),
            "file_sha256": sha256_file(FINAL_FREEZE_PATH),
            "payload_sha256": final["freeze_payload_sha256"],
        },
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def _write_read_only_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o444)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision-timestamp-utc", required=True)
    parser.add_argument("--scientific-approver", required=True)
    parser.add_argument("--svc-output", type=Path, default=SVC_FREEZE_PATH)
    parser.add_argument("--final-output", type=Path, default=FINAL_FREEZE_PATH)
    args = parser.parse_args()
    svc = build_svc_freeze(args.decision_timestamp_utc, args.scientific_approver)
    _write_read_only_exclusive(args.svc_output, svc)
    validate_svc_freeze(args.svc_output)
    final = build_final_methodology_freeze(
        args.svc_output, args.decision_timestamp_utc, args.scientific_approver
    )
    _write_read_only_exclusive(args.final_output, final)
    validate_final_methodology_freeze(args.final_output)
    print(json.dumps({
        "status": "PASS",
        "svc_freeze_path": _relative(args.svc_output),
        "svc_freeze_file_sha256": sha256_file(args.svc_output),
        "svc_freeze_payload_sha256": svc["freeze_payload_sha256"],
        "final_freeze_path": _relative(args.final_output),
        "final_freeze_file_sha256": sha256_file(args.final_output),
        "final_freeze_payload_sha256": final["freeze_payload_sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
