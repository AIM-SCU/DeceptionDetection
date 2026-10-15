#!/usr/bin/env python3
"""Prediction-only MAIDE-UP detector artifact and completeness contracts.

This module deliberately contains no performance calculations. True labels are
carried as immutable row provenance for a separately authorized later analysis.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = "maideup_detector_prediction_group_v1"
RECONCILIATION_SCHEMA_VERSION = "maideup_detector_prediction_reconciliation_v1"
CLASSIFIERS = ("logistic_regression", "linear_svc")
REGIMES = ("seen", "cross_generator", "logo")
BACKENDS = (
    "qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b",
    "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b",
)
LANGUAGES = (
    "Chinese", "English", "French", "German", "Italian",
    "Korean", "Romanian", "Russian", "Spanish", "Turkish",
)
HASH_FIELDS = (
    "final_methodology_freeze_sha256",
    "release_manifest_sha256",
    "eligibility_overlay_sha256",
    "matched_population_sha256",
    "target_population_sha256",
    "test_split_identity_sha256",
    "test_population_sha256",
    "test_record_order_sha256",
    "test_target_order_sha256",
    "training_population_sha256",
    "model_artifact_sha256",
    "vectorizer_artifact_sha256",
    "vectorizer_configuration_sha256",
    "classifier_configuration_sha256",
    "runner_sha256",
    "validator_sha256",
    "inference_adapter_sha256",
    "production_contract_sha256",
)
IDENTITY_FIELDS = {
    *HASH_FIELDS,
    "language", "regime", "source_generator", "target_generator",
    "heldout_generator", "classifier", "representation", "split",
    "execution_run_id", "model_identity",
}
EXAMPLE_FIELDS = {"target_id", "canonical_test_record_id", "true_label"}
COMMON_ROW_FIELDS = {
    "group_identity_sha256", "target_id", "canonical_test_record_id",
    "true_label", "predicted_class", "score_direction", "decision_rule",
}
LR_ROW_FIELDS = COMMON_ROW_FIELDS | {"probability_generated", "classifier_class_ordering"}
SVC_ROW_FIELDS = COMMON_ROW_FIELDS | {"decision_function_score"}
FORBIDDEN_ARTIFACT_FIELDS = {
    "is_correct", "correct", "incorrect", "f1", "f1_generated",
    "balanced_accuracy", "accuracy", "macro_f1", "roc_auc", "auc",
    "average_precision", "pr_auc", "precision", "precision_generated",
    "recall", "recall_generated", "predicted_generated_rate",
    "confusion_matrix", "confusion_matrix_counts", "tp", "fp", "tn", "fn",
    "brier_score", "log_loss", "ece", "confidence_interval", "bootstrap",
    "p_value", "hypothesis_test",
}


class PredictionContractError(RuntimeError):
    """A prediction identity, row, payload, or completeness invariant failed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PredictionContractError(message)


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def scientific_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def reject_forbidden_fields(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            require(str(key).lower() not in FORBIDDEN_ARTIFACT_FIELDS, f"forbidden performance field: {key}")
            reject_forbidden_fields(child)
    elif isinstance(value, list):
        for child in value:
            reject_forbidden_fields(child)


def validate_group_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    require(isinstance(identity, Mapping) and set(identity) == IDENTITY_FIELDS, "wrong prediction group identity schema")
    value = dict(identity)
    for field in HASH_FIELDS:
        require(_is_sha256(value[field]), f"invalid identity hash: {field}")
    require(value["language"] in LANGUAGES, "invalid language")
    require(value["regime"] in REGIMES, "invalid regime")
    require(value["classifier"] in CLASSIFIERS, "invalid classifier")
    require(value["representation"] == "unmasked_primary", "invalid representation")
    require(value["split"] == "test", "production predictions must use test split")
    require(isinstance(value["execution_run_id"], str) and value["execution_run_id"], "missing execution run identity")
    require(isinstance(value["model_identity"], str) and value["model_identity"], "missing model identity")
    source, target, heldout = value["source_generator"], value["target_generator"], value["heldout_generator"]
    if value["regime"] == "seen":
        require(source in BACKENDS and target == source and heldout is None, "invalid seen identity")
    elif value["regime"] == "cross_generator":
        require(source in BACKENDS and target in BACKENDS and source != target and heldout is None, "invalid cross-generator identity")
    else:
        require(source is None and heldout in BACKENDS and target == heldout, "invalid LOGO identity")
    return value


def build_expected_group_identities(
    common_hashes: Mapping[str, str],
    model_bindings: Mapping[tuple[str, str, str], Mapping[str, str]],
    test_bindings: Mapping[tuple[str, str], Mapping[str, str]],
    execution_run_id: str,
) -> list[dict[str, Any]]:
    common_required = {
        "final_methodology_freeze_sha256", "release_manifest_sha256", "eligibility_overlay_sha256",
        "matched_population_sha256", "target_population_sha256", "runner_sha256", "validator_sha256",
        "inference_adapter_sha256", "production_contract_sha256",
    }
    require(set(common_hashes) == common_required, "wrong common production hash bindings")
    result: list[dict[str, Any]] = []
    for classifier in CLASSIFIERS:
        for language in LANGUAGES:
            for source in BACKENDS:
                model = model_bindings[(classifier, language, f"source:{source}")]
                for target in BACKENDS:
                    test = test_bindings[(language, target)]
                    result.append(validate_group_identity({
                        **common_hashes,
                        **model,
                        **test,
                        "language": language,
                        "regime": "seen" if source == target else "cross_generator",
                        "source_generator": source,
                        "target_generator": target,
                        "heldout_generator": None,
                        "classifier": classifier,
                        "representation": "unmasked_primary",
                        "split": "test",
                        "execution_run_id": execution_run_id,
                        "model_identity": f"{language}::source::{source}::unmasked_primary::{classifier}",
                    }))
            for heldout in BACKENDS:
                model = model_bindings[(classifier, language, f"logo:{heldout}")]
                test = test_bindings[(language, heldout)]
                result.append(validate_group_identity({
                    **common_hashes,
                    **model,
                    **test,
                    "language": language,
                    "regime": "logo",
                    "source_generator": None,
                    "target_generator": heldout,
                    "heldout_generator": heldout,
                    "classifier": classifier,
                    "representation": "unmasked_primary",
                    "split": "test",
                    "execution_run_id": execution_run_id,
                    "model_identity": f"{language}::logo::all_except_{heldout}::unmasked_primary::{classifier}",
                }))
    identities = [scientific_hash(item) for item in result]
    require(len(result) == 1440 and len(set(identities)) == 1440, "prediction group grid is not exactly 1,440 unique identities")
    return result


def build_prediction_payload(
    identity: Mapping[str, Any],
    examples: Sequence[Mapping[str, Any]],
    generated_scores: Sequence[float],
    classifier_class_ordering: Sequence[int] | None = None,
) -> dict[str, Any]:
    group = validate_group_identity(identity)
    require(len(examples) == len(generated_scores) and len(examples) > 0, "prediction row count mismatch")
    group_sha = scientific_hash(group)
    rows: list[dict[str, Any]] = []
    for example, raw_score in zip(examples, generated_scores):
        require(isinstance(example, Mapping) and set(example) == EXAMPLE_FIELDS, "wrong test example identity schema")
        require(example["true_label"] in (0, 1) and not isinstance(example["true_label"], bool), "invalid true label")
        require(isinstance(example["target_id"], str) and example["target_id"], "invalid target ID")
        require(isinstance(example["canonical_test_record_id"], str) and example["canonical_test_record_id"], "invalid record ID")
        score = float(raw_score)
        require(math.isfinite(score), "non-finite prediction score")
        common = {
            "group_identity_sha256": group_sha,
            "target_id": example["target_id"],
            "canonical_test_record_id": example["canonical_test_record_id"],
            "true_label": int(example["true_label"]),
            "score_direction": "larger values indicate GENERATED",
        }
        if group["classifier"] == "logistic_regression":
            ordering = list(classifier_class_ordering or ())
            require(ordering == [0, 1], "LR classifier class ordering must be explicit [0, 1]")
            require(0.0 <= score <= 1.0, "LR generated probability outside [0,1]")
            row = {
                **common,
                "predicted_class": int(score >= 0.5),
                "probability_generated": score,
                "classifier_class_ordering": ordering,
                "decision_rule": "GENERATED if P(GENERATED) >= 0.5",
            }
        else:
            require(classifier_class_ordering is None, "LinearSVC must not persist probability class ordering")
            row = {
                **common,
                "predicted_class": int(score >= 0.0),
                "decision_function_score": score,
                "decision_rule": "GENERATED if decision_function >= 0",
            }
        rows.append(row)
    require(len({row["canonical_test_record_id"] for row in rows}) == len(rows), "duplicate record prediction")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed_prediction_only",
        "group_identity": group,
        "group_identity_sha256": group_sha,
        "row_count": len(rows),
        "rows": rows,
        "prediction_payload_sha256": "",
    }
    reject_forbidden_fields(payload)
    payload["prediction_payload_sha256"] = prediction_payload_sha256(payload)
    return payload


def prediction_payload_sha256(payload: Mapping[str, Any]) -> str:
    value = dict(payload)
    value.pop("prediction_payload_sha256", None)
    return scientific_hash(value)


def validate_prediction_payload(
    payload: Mapping[str, Any],
    expected_identity: Mapping[str, Any],
    expected_examples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    reject_forbidden_fields(payload)
    required = {
        "schema_version", "status", "group_identity", "group_identity_sha256",
        "row_count", "rows", "prediction_payload_sha256",
    }
    require(isinstance(payload, Mapping) and set(payload) == required, "wrong prediction payload schema")
    identity = validate_group_identity(payload["group_identity"])
    expected = validate_group_identity(expected_identity)
    require(identity == expected, "prediction group identity mismatch")
    identity_sha = scientific_hash(identity)
    require(payload["group_identity_sha256"] == identity_sha, "prediction group hash mismatch")
    require(payload["schema_version"] == SCHEMA_VERSION and payload["status"] == "completed_prediction_only", "wrong prediction payload status")
    require(payload["prediction_payload_sha256"] == prediction_payload_sha256(payload), "prediction payload hash mismatch")
    expected_by_id = {item["canonical_test_record_id"]: item for item in expected_examples}
    require(len(expected_by_id) == len(expected_examples), "duplicate expected test record")
    rows = payload["rows"]
    require(isinstance(rows, list) and payload["row_count"] == len(rows) == len(expected_examples), "prediction completeness count mismatch")
    observed: dict[str, Mapping[str, Any]] = {}
    expected_fields = LR_ROW_FIELDS if identity["classifier"] == "logistic_regression" else SVC_ROW_FIELDS
    for row in rows:
        require(isinstance(row, Mapping) and set(row) == expected_fields, "wrong prediction row schema")
        record_id = row["canonical_test_record_id"]
        require(record_id not in observed, "duplicate record prediction")
        require(record_id in expected_by_id, "extra record prediction")
        example = expected_by_id[record_id]
        require(row["target_id"] == example["target_id"] and row["true_label"] == example["true_label"], "test example identity mismatch")
        require(row["group_identity_sha256"] == identity_sha and row["predicted_class"] in (0, 1), "invalid row identity or predicted class")
        if identity["classifier"] == "logistic_regression":
            score = row["probability_generated"]
            require(isinstance(score, (int, float)) and math.isfinite(score) and 0 <= score <= 1, "invalid LR probability")
            require(row["classifier_class_ordering"] == [0, 1], "invalid LR class ordering")
            require(row["predicted_class"] == int(score >= 0.5), "LR frozen threshold violation")
        else:
            score = row["decision_function_score"]
            require(isinstance(score, (int, float)) and math.isfinite(score), "invalid LinearSVC score")
            require(row["predicted_class"] == int(score >= 0), "LinearSVC frozen boundary violation")
        observed[record_id] = row
    require(set(observed) == set(expected_by_id), "missing record prediction")
    return dict(payload)


def promote_prediction_payload(
    payload: Mapping[str, Any],
    expected_identity: Mapping[str, Any],
    expected_examples: Sequence[Mapping[str, Any]],
    final_path: Path,
) -> None:
    validate_prediction_payload(payload, expected_identity, expected_examples)
    require(not final_path.exists(), f"prediction artifact already exists: {final_path}")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=".prediction-promotion-", dir=final_path.parent))
    temporary = temporary_dir / final_path.name
    try:
        with temporary.open("xb") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        reloaded = json.loads(temporary.read_text(encoding="utf-8"))
        validate_prediction_payload(reloaded, expected_identity, expected_examples)
        temporary.chmod(0o444)
        try:
            # A hard-link publication is atomic and fails if another worker won
            # the same scientific identity race; unlike rename, it cannot
            # replace an artifact created after the initial existence check.
            os.link(temporary, final_path)
        except FileExistsError as exc:
            raise PredictionContractError(f"prediction artifact already exists: {final_path}") from exc
        temporary.unlink()
    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)


def reconcile_prediction_artifacts(
    expected: Sequence[tuple[Mapping[str, Any], Sequence[Mapping[str, Any]]]],
    artifact_paths: Mapping[str, Path],
    duplicate_group_identities: Sequence[str] = (),
    malformed_artifacts: Sequence[str] = (),
) -> dict[str, Any]:
    expected_by_sha: dict[str, tuple[Mapping[str, Any], Sequence[Mapping[str, Any]]]] = {}
    for identity, examples in expected:
        digest = scientific_hash(validate_group_identity(identity))
        require(digest not in expected_by_sha, "duplicate expected prediction identity")
        expected_by_sha[digest] = (identity, examples)
    require(len(expected_by_sha) == 1440, "reconciliation requires exactly 1,440 expected groups")
    missing = sorted(set(expected_by_sha) - set(artifact_paths))
    extra = sorted(set(artifact_paths) - set(expected_by_sha))
    invalid: list[str] = list(malformed_artifacts)
    valid: list[str] = []
    for digest in sorted(set(expected_by_sha) & set(artifact_paths)):
        try:
            payload = json.loads(artifact_paths[digest].read_text(encoding="utf-8"))
            identity, examples = expected_by_sha[digest]
            validate_prediction_payload(payload, identity, examples)
        except Exception as exc:
            invalid.append(f"{digest}: {exc}")
        else:
            valid.append(digest)
    by_classifier = Counter(expected_by_sha[digest][0]["classifier"] for digest in valid)
    by_regime = Counter((expected_by_sha[digest][0]["classifier"], expected_by_sha[digest][0]["regime"]) for digest in valid)
    duplicates = sorted(duplicate_group_identities)
    passed = len(valid) == 1440 and not missing and not extra and not invalid and not duplicates
    return {
        "schema_version": RECONCILIATION_SCHEMA_VERSION,
        "status": "PASS" if passed else "FAIL",
        "expected_groups": 1440,
        "completed_valid_groups": len(valid),
        "missing_group_identities": missing,
        "extra_group_identities": extra,
        "invalid_group_identities": invalid,
        "duplicate_group_identities": duplicates,
        "per_classifier": {
            classifier: {
                "source_target_valid": by_regime[(classifier, "seen")] + by_regime[(classifier, "cross_generator")],
                "logo_valid": by_regime[(classifier, "logo")],
                "combined_valid": by_classifier[classifier],
            }
            for classifier in CLASSIFIERS
        },
        "performance_calculated": False,
    }
