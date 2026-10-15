#!/usr/bin/env python3
"""Contracts for immutable MAIDE-UP detector point-metric records.

Static enumeration reads only prediction identity/provenance metadata. Metric
calculation is deliberately implemented in a separate module and requires an
explicit canonical authorization gate.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from maideup_detector_prediction_only_contract_v1 import (
    BACKENDS,
    CLASSIFIERS,
    LANGUAGES,
    scientific_hash,
    sha256_file,
    validate_group_identity,
)


ROOT = Path(__file__).resolve().parents[1]
PREDICTION_ROOT = ROOT / "data/evaluation/maideup_multigen_v2/detector_production_predictions_v1"
METRIC_SPECIFICATION = ROOT / "data/evaluation/maideup_multigen_v2/detector_metrics_v1/metric_specification_v1.json"
METRIC_OUTPUT_ROOT = ROOT / "data/evaluation/maideup_multigen_v2/detector_production_metrics_v1"

PRODUCTION_EXECUTION_ID = "maideup-detector-prod-v1-20260908T195121Z-fccfd8e24292466b8d9417dc6439cc06"
FINAL_METHODOLOGY_FREEZE_SHA256 = "587f75a22c02b12999cf0ff3be8468846a0ae18798d56ffa82334619749c6612"
PREDICTION_RECONCILIATION_SHA256 = "282a2bd77740d1267cdecff275a5c5598f4a9603f7ab9aa4177a0dc9233b3841"
METRIC_SPECIFICATION_SHA256 = "13bca81a00e784bb7d857eb71c189f844e687204761f94f3bc44f720bc1980bf"

METRIC_SCHEMA_VERSION = "maideup_detector_metric_record_v1"
METRIC_RECONCILIATION_SCHEMA_VERSION = "maideup_detector_metric_reconciliation_v1"
METRIC_IDENTITY_FIELDS = {
    "production_execution_id", "prediction_reconciliation_sha256",
    "final_methodology_freeze_sha256", "metric_specification_sha256",
    "metric_implementation_version", "metric_implementation_sha256", "prediction_artifact_sha256",
    "prediction_payload_sha256", "prediction_group_identity_sha256",
    "classifier", "representation", "language", "regime",
    "source_generator", "target_generator", "heldout_generator",
    "test_population_sha256", "model_artifact_sha256",
    "vectorizer_artifact_sha256", "classifier_configuration_sha256",
    "decision_rule", "frozen_threshold_or_boundary", "n_rows",
}
PRIMARY_FIELDS = {"generated_f1", "balanced_accuracy"}
SECONDARY_FLOAT_FIELDS = {
    "accuracy", "macro_f1", "roc_auc", "average_precision",
    "generated_precision", "generated_recall", "predicted_generated_rate",
}
CONFUSION_FIELDS = {"tn", "fp", "fn", "tp"}
SHA_FIELDS = {
    "prediction_reconciliation_sha256", "final_methodology_freeze_sha256",
    "metric_specification_sha256", "metric_implementation_sha256",
    "prediction_artifact_sha256", "prediction_payload_sha256",
    "prediction_group_identity_sha256", "test_population_sha256",
    "model_artifact_sha256", "vectorizer_artifact_sha256",
    "classifier_configuration_sha256",
}


class MetricContractError(RuntimeError):
    """A metric input, identity, record, or reconciliation invariant failed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise MetricContractError(message)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def canonical_payload_sha256(value: Mapping[str, Any], hash_field: str) -> str:
    payload = dict(value)
    payload.pop(hash_field, None)
    return scientific_hash(payload)


def validate_metric_specification(path: Path = METRIC_SPECIFICATION) -> dict[str, Any]:
    require(not path.stat().st_mode & 0o222, "metric specification is mutable")
    require(sha256_file(path) == METRIC_SPECIFICATION_SHA256, "metric specification file hash mismatch")
    value = json.loads(path.read_text(encoding="utf-8"))
    require(value.get("schema_version") == "maideup_detector_metric_specification_v1", "wrong metric specification schema")
    require(value.get("specification_payload_sha256") == canonical_payload_sha256(value, "specification_payload_sha256"), "metric specification payload hash mismatch")
    authorities = value.get("authorities", {})
    require(authorities.get("production_execution_id") == PRODUCTION_EXECUTION_ID, "metric specification execution mismatch")
    require(authorities.get("final_methodology_freeze_file_sha256") == FINAL_METHODOLOGY_FREEZE_SHA256, "metric specification methodology mismatch")
    require(authorities.get("prediction_reconciliation_file_sha256") == PREDICTION_RECONCILIATION_SHA256, "metric specification reconciliation mismatch")
    require(value.get("labels") == {"HUMAN": 0, "GENERATED": 1, "positive_class": "GENERATED"}, "metric label semantics mismatch")
    require(set(value.get("metrics", {}).get("primary", ())) == PRIMARY_FIELDS, "primary metric contract mismatch")
    require(set(value.get("metrics", {}).get("secondary", ())) == SECONDARY_FLOAT_FIELDS | CONFUSION_FIELDS, "secondary metric contract mismatch")
    require(value["metrics"].get("zero_division") == 0, "zero-division policy mismatch")
    return value


def _read_group_identity_prefix(path: Path) -> dict[str, Any]:
    """Read exactly the top-level group_identity object, stopping before rows."""
    marker = '"group_identity"'
    with path.open("r", encoding="utf-8") as stream:
        prefix = ""
        while marker not in prefix:
            char = stream.read(1)
            require(char != "", f"missing group identity: {path}")
            prefix += char
        while True:
            char = stream.read(1)
            require(char != "", f"missing group identity value: {path}")
            if char == "{":
                break
        raw = "{"; depth = 1; quoted = False; escaped = False
        while depth:
            char = stream.read(1)
            require(char != "", f"unterminated group identity: {path}")
            raw += char
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
    return validate_group_identity(json.loads(raw))


def _read_prediction_payload_hash_tail(path: Path) -> str:
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - 512))
        tail = stream.read().decode("utf-8")
    matches = re.findall(r'"prediction_payload_sha256"\s*:\s*"([0-9a-f]{64})"', tail)
    require(len(matches) == 1, f"missing or ambiguous prediction payload hash: {path}")
    return matches[0]


def prediction_descriptor(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"missing prediction artifact: {path}")
    require(not path.stat().st_mode & 0o222, f"mutable prediction artifact: {path}")
    identity = _read_group_identity_prefix(path)
    group_sha = scientific_hash(identity)
    require(path.stem == group_sha, f"prediction filename is not content-addressed by identity: {path}")
    require(identity["execution_run_id"] == PRODUCTION_EXECUTION_ID, f"prediction execution mismatch: {path}")
    require(identity["final_methodology_freeze_sha256"] == FINAL_METHODOLOGY_FREEZE_SHA256, f"prediction methodology mismatch: {path}")
    return {
        "path": path,
        "group_identity": identity,
        "prediction_group_identity_sha256": group_sha,
        "prediction_artifact_sha256": sha256_file(path),
        "prediction_payload_sha256": _read_prediction_payload_hash_tail(path),
    }


def enumerate_canonical_prediction_descriptors(prediction_root: Path = PREDICTION_ROOT) -> list[dict[str, Any]]:
    paths = sorted((prediction_root / "source_target").glob("*.json")) + sorted((prediction_root / "logo").glob("*.json"))
    require(len(paths) == 1440, f"canonical prediction inventory is not 1,440: {len(paths)}")
    result = [prediction_descriptor(path) for path in paths]
    identities = [item["prediction_group_identity_sha256"] for item in result]
    require(len(set(identities)) == 1440, "duplicate canonical prediction identity")
    observed = Counter((item["group_identity"]["classifier"], item["group_identity"]["regime"]) for item in result)
    expected = Counter({
        ("logistic_regression", "seen"): 80,
        ("logistic_regression", "cross_generator"): 560,
        ("logistic_regression", "logo"): 80,
        ("linear_svc", "seen"): 80,
        ("linear_svc", "cross_generator"): 560,
        ("linear_svc", "logo"): 80,
    })
    require(observed == expected, f"canonical metric grid mismatch: {observed}")
    source_cells = {
        (g["classifier"], g["language"], g["source_generator"], g["target_generator"])
        for item in result if (g := item["group_identity"])["regime"] != "logo"
    }
    logo_cells = {
        (g["classifier"], g["language"], g["heldout_generator"])
        for item in result if (g := item["group_identity"])["regime"] == "logo"
    }
    require(len(source_cells) == 1280 and len(logo_cells) == 160, "canonical cell identities are incomplete")
    return result


def metric_identity_from_prediction(descriptor: Mapping[str, Any], metric_implementation_sha256: str, n_rows: int) -> dict[str, Any]:
    require(_is_sha256(metric_implementation_sha256), "invalid metric implementation hash")
    group = descriptor["group_identity"]
    classifier = group["classifier"]
    return validate_metric_identity({
        "production_execution_id": group["execution_run_id"],
        "prediction_reconciliation_sha256": PREDICTION_RECONCILIATION_SHA256,
        "final_methodology_freeze_sha256": group["final_methodology_freeze_sha256"],
        "metric_specification_sha256": METRIC_SPECIFICATION_SHA256,
        "metric_implementation_version": "compute_maideup_detector_metrics_v1",
        "metric_implementation_sha256": metric_implementation_sha256,
        "prediction_artifact_sha256": descriptor["prediction_artifact_sha256"],
        "prediction_payload_sha256": descriptor["prediction_payload_sha256"],
        "prediction_group_identity_sha256": descriptor["prediction_group_identity_sha256"],
        "classifier": classifier,
        "representation": group["representation"],
        "language": group["language"],
        "regime": group["regime"],
        "source_generator": group["source_generator"],
        "target_generator": group["target_generator"],
        "heldout_generator": group["heldout_generator"],
        "test_population_sha256": group["test_population_sha256"],
        "model_artifact_sha256": group["model_artifact_sha256"],
        "vectorizer_artifact_sha256": group["vectorizer_artifact_sha256"],
        "classifier_configuration_sha256": group["classifier_configuration_sha256"],
        "decision_rule": "GENERATED if P(GENERATED) >= 0.5" if classifier == "logistic_regression" else "GENERATED if decision_function >= 0",
        "frozen_threshold_or_boundary": 0.5 if classifier == "logistic_regression" else 0.0,
        "n_rows": n_rows,
    })


def validate_metric_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    require(isinstance(identity, Mapping) and set(identity) == METRIC_IDENTITY_FIELDS, "wrong metric identity schema")
    value = dict(identity)
    for field in SHA_FIELDS:
        require(_is_sha256(value[field]), f"invalid metric identity hash: {field}")
    require(value["production_execution_id"] == PRODUCTION_EXECUTION_ID, "metric execution mismatch")
    require(value["prediction_reconciliation_sha256"] == PREDICTION_RECONCILIATION_SHA256, "metric reconciliation authority mismatch")
    require(value["final_methodology_freeze_sha256"] == FINAL_METHODOLOGY_FREEZE_SHA256, "metric methodology mismatch")
    require(value["metric_specification_sha256"] == METRIC_SPECIFICATION_SHA256, "metric specification mismatch")
    require(value["metric_implementation_version"] == "compute_maideup_detector_metrics_v1", "metric implementation version mismatch")
    require(value["classifier"] in CLASSIFIERS and value["language"] in LANGUAGES, "invalid metric classifier or language")
    require(value["representation"] == "unmasked_primary", "invalid metric representation")
    require(isinstance(value["n_rows"], int) and not isinstance(value["n_rows"], bool) and value["n_rows"] > 0, "invalid metric row count")
    source, target, heldout, regime = value["source_generator"], value["target_generator"], value["heldout_generator"], value["regime"]
    if regime == "seen":
        require(source in BACKENDS and target == source and heldout is None, "invalid Seen metric identity")
    elif regime == "cross_generator":
        require(source in BACKENDS and target in BACKENDS and source != target and heldout is None, "invalid cross-generator metric identity")
    elif regime == "logo":
        require(source is None and heldout in BACKENDS and target == heldout, "invalid LOGO metric identity")
    else:
        raise MetricContractError("invalid metric regime")
    if value["classifier"] == "logistic_regression":
        require(value["decision_rule"] == "GENERATED if P(GENERATED) >= 0.5" and value["frozen_threshold_or_boundary"] == 0.5, "invalid LR metric threshold")
    else:
        require(value["decision_rule"] == "GENERATED if decision_function >= 0" and value["frozen_threshold_or_boundary"] == 0.0, "invalid SVC metric boundary")
    return value


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def validate_metric_record(record: Mapping[str, Any], expected_identity: Mapping[str, Any] | None = None) -> dict[str, Any]:
    required = {"metric_schema_version", "status", "identity", "metric_identity_sha256", "primary", "secondary", "metric_payload_sha256"}
    require(isinstance(record, Mapping) and set(record) == required, "wrong metric record schema")
    require(record["metric_schema_version"] == METRIC_SCHEMA_VERSION and record["status"] == "completed_point_metrics_only", "wrong metric record status")
    identity = validate_metric_identity(record["identity"])
    if expected_identity is not None:
        require(identity == validate_metric_identity(expected_identity), "metric scientific identity mismatch")
    identity_sha = scientific_hash(identity)
    require(record["metric_identity_sha256"] == identity_sha, "metric identity hash mismatch")
    require(isinstance(record["primary"], Mapping) and set(record["primary"]) == PRIMARY_FIELDS, "wrong primary metric schema")
    require(isinstance(record["secondary"], Mapping) and set(record["secondary"]) == SECONDARY_FLOAT_FIELDS | CONFUSION_FIELDS, "wrong secondary metric schema")
    floats = {**record["primary"], **{key: record["secondary"][key] for key in SECONDARY_FLOAT_FIELDS}}
    for name, value in floats.items():
        require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value), f"nonfinite metric: {name}")
        require(0.0 <= value <= 1.0, f"out-of-range metric: {name}")
    counts = {key: record["secondary"][key] for key in CONFUSION_FIELDS}
    require(all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in counts.values()), "invalid confusion count")
    tn, fp, fn, tp = (counts[key] for key in ("tn", "fp", "fn", "tp"))
    require(tn + fp + fn + tp == identity["n_rows"], "confusion counts do not sum to n_rows")
    require(tn + fp == fn + tp and tn + fp > 0, "metric population is not balanced")
    generated_precision = _ratio(tp, tp + fp); generated_recall = _ratio(tp, tp + fn)
    generated_f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    human_f1 = _ratio(2 * tn, 2 * tn + fp + fn)
    accuracy = _ratio(tp + tn, identity["n_rows"])
    balanced_accuracy = 0.5 * (_ratio(tn, tn + fp) + _ratio(tp, tp + fn))
    expected = {
        "generated_f1": generated_f1, "generated_precision": generated_precision,
        "generated_recall": generated_recall, "macro_f1": 0.5 * (human_f1 + generated_f1),
        "accuracy": accuracy, "balanced_accuracy": balanced_accuracy,
        "predicted_generated_rate": _ratio(tp + fp, identity["n_rows"]),
    }
    for name, value in expected.items():
        observed = record["primary"].get(name, record["secondary"].get(name))
        require(math.isclose(observed, value, rel_tol=0.0, abs_tol=1e-12), f"metric/confusion inconsistency: {name}")
    require(math.isclose(record["primary"]["balanced_accuracy"], record["secondary"]["accuracy"], rel_tol=0.0, abs_tol=1e-12), "balanced accuracy differs from accuracy")
    require(record["metric_payload_sha256"] == canonical_payload_sha256(record, "metric_payload_sha256"), "metric payload hash mismatch")
    return dict(record)


def promote_metric_record(record: Mapping[str, Any], expected_identity: Mapping[str, Any], final_path: Path) -> None:
    value = validate_metric_record(record, expected_identity)
    require(final_path.name == f'{value["metric_identity_sha256"]}.json', "metric path is not content-addressed")
    require(not final_path.exists(), f"metric artifact already exists: {final_path}")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=".metric-promotion-", dir=final_path.parent))
    temporary = temporary_dir / final_path.name
    try:
        with temporary.open("xb") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
            stream.flush(); os.fsync(stream.fileno())
        validate_metric_record(json.loads(temporary.read_text(encoding="utf-8")), expected_identity)
        temporary.chmod(0o444)
        try:
            os.link(temporary, final_path)
        except FileExistsError as exc:
            raise MetricContractError(f"metric artifact already exists: {final_path}") from exc
        temporary.unlink()
    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)


def reconcile_metric_artifacts(expected_identities: Sequence[Mapping[str, Any]], artifact_paths: Mapping[str, Path], duplicates: Sequence[str] = (), malformed: Sequence[str] = ()) -> dict[str, Any]:
    expected = {scientific_hash(validate_metric_identity(identity)): identity for identity in expected_identities}
    require(len(expected) == 1440, "metric reconciliation requires 1,440 unique expected identities")
    missing = sorted(set(expected) - set(artifact_paths)); extra = sorted(set(artifact_paths) - set(expected))
    invalid = list(malformed); valid = []
    for digest in sorted(set(expected) & set(artifact_paths)):
        try:
            path = artifact_paths[digest]
            require(not path.stat().st_mode & 0o222, f"mutable metric artifact: {path}")
            validate_metric_record(json.loads(path.read_text(encoding="utf-8")), expected[digest])
        except Exception as exc:
            invalid.append(f"{digest}: {exc}")
        else:
            valid.append(digest)
    by_regime = Counter((expected[d]["classifier"], expected[d]["regime"]) for d in valid)
    duplicate_values = sorted(duplicates)
    passed = len(valid) == 1440 and not missing and not extra and not invalid and not duplicate_values
    return {
        "schema_version": METRIC_RECONCILIATION_SCHEMA_VERSION,
        "status": "PASS" if passed else "FAIL",
        "expected_metric_records": 1440,
        "completed_valid_metric_records": len(valid),
        "missing_metric_identities": missing,
        "extra_metric_identities": extra,
        "invalid_metric_identities": invalid,
        "duplicate_metric_identities": duplicate_values,
        "per_classifier": {
            classifier: {
                "seen_valid": by_regime[(classifier, "seen")],
                "cross_generator_valid": by_regime[(classifier, "cross_generator")],
                "logo_valid": by_regime[(classifier, "logo")],
                "combined_valid": sum(by_regime[(classifier, regime)] for regime in ("seen", "cross_generator", "logo")),
            } for classifier in CLASSIFIERS
        },
        "performance_interpreted": False,
    }


def write_json_exclusive_read_only(path: Path, value: Mapping[str, Any]) -> None:
    require(not path.exists(), f"artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=".report-promotion-", dir=path.parent))
    temporary = temporary_dir / path.name
    try:
        with temporary.open("xb") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
            stream.flush(); os.fsync(stream.fileno())
        temporary.chmod(0o444)
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise MetricContractError(f"artifact already exists: {path}") from exc
        temporary.unlink()
    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
