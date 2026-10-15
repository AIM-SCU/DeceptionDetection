#!/usr/bin/env python3
"""Fail-closed result contract for the MAIDE-UP V2 feature-cap diagnostic.

This module performs no TF-IDF fitting.  It defines completed/failure artifact
validation, deterministic cell identities, output namespace resolution, and
lightweight reconciliation of the canonical 80 completed cells.
"""

from __future__ import annotations

import json
import math
import os
import argparse
import shutil
import tempfile
import traceback
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from maideup_detector_protocol_v2 import (
    BACKENDS,
    LANGUAGES,
    SPLITS,
    population_hash,
    scientific_hash,
)


SCHEMA_VERSION = "maideup_feature_cap_result_v2"
FAILURE_SCHEMA_VERSION = "maideup_feature_cap_failure_v1"
RECONCILIATION_SCHEMA_VERSION = "maideup_feature_cap_reconciliation_v1"
DEFAULT_PRODUCTION_OUTPUT_RELATIVE = Path(
    "data/evaluation/maideup_multigen_v2/feature_cap_diagnostic_v1"
)
DESCRIPTIVE_LOW_COVERAGE_NOTE = (
    "This is a descriptive diagnostic threshold only and is not an exclusion, "
    "selection, or scientific validity criterion."
)


class FeatureCapContractError(RuntimeError):
    """Raised when an artifact violates the feature-cap result contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise FeatureCapContractError(message)


def canonical_cell(task_index: int) -> tuple[str, str]:
    require(isinstance(task_index, int) and not isinstance(task_index, bool), "array index must be an integer")
    require(0 <= task_index < 80, "array index must be in [0, 79]")
    return LANGUAGES[task_index // len(BACKENDS)], BACKENDS[task_index % len(BACKENDS)]


def resolve_output_root(project_root: Path, override: str | None) -> Path:
    """Resolve an explicit canary override without changing scientific identity."""

    default = project_root / DEFAULT_PRODUCTION_OUTPUT_RELATIVE
    if override is None or override == "":
        return default
    candidate = Path(override)
    require(candidate.is_absolute(), "MAIDEUP_FEATURE_CAP_OUTPUT_ROOT must be absolute")
    require("\x00" not in override and "\n" not in override and "\r" not in override, "invalid output root")
    return candidate


def completed_output_path(output_root: Path, task_index: int) -> Path:
    canonical_cell(task_index)
    return output_root / f"cell_{task_index:02d}.json"


def scientific_cell_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """Return only scientific fields; execution paths/job IDs are excluded."""

    keys = (
        "array_index",
        "language",
        "source_generator",
        "release_manifest_sha256",
        "protocol_config_sha256",
        "eligibility_overlay_sha256",
        "matched_population_sha256",
        "scientific_population_sha256",
        "vectorizer_config_sha256",
        "diagnostic_script_sha256",
        "protocol_module_sha256",
        "result_validator_sha256",
        "slurm_wrapper_sha256",
    )
    return {key: identity[key] for key in keys}


def cell_identity_sha256(identity: Mapping[str, Any]) -> str:
    return scientific_hash({"schema": "maideup_feature_cap_cell_identity_v1", **scientific_cell_identity(identity)})


def result_payload_sha256(result: Mapping[str, Any]) -> str:
    payload = dict(result)
    payload.pop("result_payload_sha256", None)
    return scientific_hash(payload)


def feature_space_summary(candidate_count: int, capped_count: int, max_features: int) -> dict[str, Any]:
    for name, value in (
        ("candidate_feature_count", candidate_count),
        ("capped_feature_count", capped_count),
        ("max_features", max_features),
    ):
        require(isinstance(value, int) and not isinstance(value, bool) and value >= 0, f"invalid {name}")
    require(max_features > 0, "max_features must be positive")
    require(capped_count <= candidate_count, "capped feature count exceeds candidate count")
    require(capped_count <= max_features, "capped feature count exceeds max_features")
    return {
        "candidate_feature_count": candidate_count,
        "capped_feature_count": capped_count,
        "max_features": max_features,
        "cap_exceeded": candidate_count > max_features,
        "truncation_occurred": candidate_count > capped_count,
        "retained_fraction": float(capped_count / candidate_count) if candidate_count else 0.0,
    }


@dataclass(frozen=True)
class ExpectedHashes:
    release_manifest_sha256: str
    protocol_config_sha256: str
    eligibility_overlay_sha256: str
    matched_population_sha256: str
    scientific_population_sha256: str
    vectorizer_config_sha256: str
    diagnostic_script_sha256: str
    protocol_module_sha256: str
    result_validator_sha256: str
    slurm_wrapper_sha256: str

    def as_dict(self) -> dict[str, str]:
        return dict(self.__dict__)


def expected_identity(task_index: int, hashes: ExpectedHashes) -> dict[str, Any]:
    language, backend = canonical_cell(task_index)
    identity: dict[str, Any] = {
        "array_index": task_index,
        "language": language,
        "source_generator": backend,
        **hashes.as_dict(),
    }
    identity["cell_identity_sha256"] = cell_identity_sha256(identity)
    return identity


def _require_sha256(value: Any, name: str) -> None:
    require(isinstance(value, str) and len(value) == 64, f"{name} must be a SHA-256 hex string")
    require(all(character in "0123456789abcdef" for character in value), f"{name} is not lowercase hexadecimal")


def _require_exact_keys(container: Mapping[str, Any], keys: tuple[str, ...], context: str) -> None:
    for key in keys:
        require(key in container, f"missing {context}.{key}")


def _validate_matrix(summary: Any, expected_rows: int, expected_columns: int, split: str) -> None:
    require(isinstance(summary, dict), f"matrices.{split} must be an object")
    required = (
        "shape", "nnz", "density", "csr_data_bytes", "csr_indices_bytes",
        "csr_indptr_bytes", "csr_total_bytes", "row_nnz_min", "row_nnz_quantiles",
        "row_nnz_median", "row_nnz_max", "zero_feature_rows",
        "descriptive_rows_nnz_le_5", "descriptive_threshold_note",
    )
    _require_exact_keys(summary, required, f"matrices.{split}")
    require(summary["shape"] == [expected_rows, expected_columns], f"wrong matrices.{split}.shape")
    for key in ("nnz", "csr_data_bytes", "csr_indices_bytes", "csr_indptr_bytes", "csr_total_bytes",
                "row_nnz_min", "row_nnz_max", "zero_feature_rows", "descriptive_rows_nnz_le_5"):
        require(isinstance(summary[key], int) and not isinstance(summary[key], bool) and summary[key] >= 0,
                f"invalid matrices.{split}.{key}")
    require(summary["csr_total_bytes"] == summary["csr_data_bytes"] + summary["csr_indices_bytes"] + summary["csr_indptr_bytes"],
            f"inconsistent matrices.{split} CSR byte arithmetic")
    require(isinstance(summary["density"], (int, float)) and math.isfinite(summary["density"]), f"invalid matrices.{split}.density")
    require(0.0 <= summary["density"] <= 1.0, f"invalid matrices.{split}.density")
    require(isinstance(summary["row_nnz_quantiles"], dict), f"invalid matrices.{split}.row_nnz_quantiles")
    expected_quantiles = {"p00", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "p100"}
    require(set(summary["row_nnz_quantiles"]) == expected_quantiles, f"wrong matrices.{split}.row_nnz_quantiles")
    require(all(isinstance(value, (int, float)) and math.isfinite(value)
                for value in summary["row_nnz_quantiles"].values()),
            f"invalid matrices.{split} quantile value")
    require(isinstance(summary["row_nnz_median"], (int, float)) and math.isfinite(summary["row_nnz_median"]),
            f"invalid matrices.{split}.row_nnz_median")
    require(summary["descriptive_threshold_note"] == DESCRIPTIVE_LOW_COVERAGE_NOTE,
            f"wrong matrices.{split}.descriptive_threshold_note")


def _walk_keys(value: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(value, dict):
        for key, nested in value.items():
            keys.append(str(key).lower())
            keys.extend(_walk_keys(nested))
    elif isinstance(value, list):
        for nested in value:
            keys.extend(_walk_keys(nested))
    return keys


def validate_completed_result(
    result: Any,
    task_index: int,
    hashes: ExpectedHashes,
    expected_target_counts: Mapping[str, int],
) -> dict[str, Any]:
    """Validate every required completed-result invariant or raise."""

    require(isinstance(result, dict), "completed result must be a JSON object")
    _require_exact_keys(
        result,
        ("schema_version", "status", "identity", "fit_contract", "vectorizer_configuration",
         "population", "feature_space", "matrices", "warnings", "execution",
         "vocabulary_sha256", "result_payload_sha256"),
        "result",
    )
    require(result["schema_version"] == SCHEMA_VERSION, "wrong result schema_version")
    require(result["status"] == "completed", "completed result status must equal completed")
    require(isinstance(result["vectorizer_configuration"], dict), "vectorizer_configuration must be an object")
    expected = expected_identity(task_index, hashes)
    require(result["identity"] == expected, "wrong cell identity or scientific hash binding")
    require(scientific_hash(result["vectorizer_configuration"]) == hashes.vectorizer_config_sha256,
            "wrong effective vectorizer configuration hash")
    for key, value in hashes.as_dict().items():
        _require_sha256(value, key)
    fit = result["fit_contract"]
    require(isinstance(fit, dict), "fit_contract must be an object")
    require(fit.get("fit_split") == "train", "fit split must be train")
    require(fit.get("validation_role") == "transform_only_representation_coverage", "wrong validation role")
    require(fit.get("test_role") == "transform_only_representation_coverage_no_labels_used", "wrong test role")
    require(fit.get("classifier_fitted") is False, "classifier fitting is forbidden")
    require(fit.get("detector_metrics_computed") is False, "detector metrics are forbidden")

    population = result["population"]
    require(isinstance(population, dict), "population must be an object")
    _require_exact_keys(population, ("scientific_population_sha256", "cell_target_population_sha256",
                                     "by_split_target_sha256", "target_counts", "row_counts",
                                     "record_identity_sha256"), "population")
    require(population["scientific_population_sha256"] == hashes.scientific_population_sha256,
            "wrong scientific population hash")
    require(isinstance(population["target_counts"], dict), "target_counts must be an object")
    require(isinstance(population["row_counts"], dict), "row_counts must be an object")
    require(population["target_counts"] == dict(expected_target_counts), "wrong split target counts")
    expected_rows = {split: 2 * int(expected_target_counts[split]) for split in SPLITS}
    require(population["row_counts"] == expected_rows, "wrong split row counts")
    for name in ("cell_target_population_sha256",):
        _require_sha256(population[name], f"population.{name}")
    for group in ("by_split_target_sha256", "record_identity_sha256"):
        require(isinstance(population[group], dict) and set(population[group]) == set(SPLITS), f"wrong population.{group}")
        for split, value in population[group].items():
            _require_sha256(value, f"population.{group}.{split}")

    feature = result["feature_space"]
    require(isinstance(feature, dict), "feature_space must be an object")
    expected_feature = feature_space_summary(
        feature.get("candidate_feature_count"), feature.get("capped_feature_count"), feature.get("max_features")
    )
    require(feature == expected_feature, "inconsistent feature-space statistics")
    capped_count = feature["capped_feature_count"]
    require(isinstance(result["matrices"], dict), "matrices must be an object")
    require(set(result["matrices"]) == set(SPLITS), "matrices must contain exactly train/validation/test")
    for split in SPLITS:
        _validate_matrix(result["matrices"][split], expected_rows[split], capped_count, split)

    require(isinstance(result["warnings"], list), "warnings must be a list")
    for warning in result["warnings"]:
        require(isinstance(warning, dict) and set(warning) == {"category", "message"}, "invalid warning record")
        require(all(isinstance(warning[key], str) for key in warning), "warning fields must be strings")
    execution = result["execution"]
    require(isinstance(execution, dict), "execution must be an object")
    _require_exact_keys(execution, ("output_root", "started_at_utc", "completed_at_utc", "wall_seconds",
                                    "process_peak_rss_bytes", "slurm_job_id", "slurm_array_job_id",
                                    "slurm_array_task_id", "package_versions", "numerical_thread_configuration"), "execution")
    require(isinstance(execution["output_root"], str) and Path(execution["output_root"]).is_absolute(), "output_root must be absolute")
    for key in ("started_at_utc", "completed_at_utc", "slurm_job_id", "slurm_array_job_id", "slurm_array_task_id"):
        require(isinstance(execution[key], str), f"execution.{key} must be a string")
    require(str(execution["slurm_array_task_id"]) == str(task_index), "wrong SLURM array task identity")
    require(isinstance(execution["process_peak_rss_bytes"], int) and execution["process_peak_rss_bytes"] >= 0,
            "invalid process_peak_rss_bytes")
    require(isinstance(execution["wall_seconds"], (int, float)) and execution["wall_seconds"] >= 0,
            "invalid wall_seconds")
    require(isinstance(execution["package_versions"], dict) and "scikit_learn" in execution["package_versions"],
            "missing scikit-learn version")
    require(isinstance(execution["numerical_thread_configuration"], dict), "missing thread configuration")
    _require_sha256(result["vocabulary_sha256"], "vocabulary_sha256")

    forbidden_metric_keys = {
        "accuracy", "f1", "f1_score", "roc_auc", "average_precision", "precision", "recall",
        "brier_score", "log_loss", "predictions", "predicted_labels", "test_labels",
    }
    observed_keys = set(_walk_keys(result))
    require(not (observed_keys & forbidden_metric_keys), "detector metric or prediction field is forbidden")
    require(result["result_payload_sha256"] == result_payload_sha256(result), "wrong result payload hash")
    return result


def load_and_validate_completed_result(
    path: Path,
    task_index: int,
    hashes: ExpectedHashes,
    expected_target_counts: Mapping[str, int],
) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FeatureCapContractError(f"malformed completed result: {path}") from exc
    return validate_completed_result(result, task_index, hashes, expected_target_counts)


def validate_and_promote_completed_result(
    source: Path,
    final_path: Path,
    task_index: int,
    hashes: ExpectedHashes,
    expected_target_counts: Mapping[str, int],
) -> None:
    """Validate, stage on the destination filesystem, and atomically link."""

    load_and_validate_completed_result(source, task_index, hashes, expected_target_counts)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    require(not final_path.exists(), f"completed output already exists: {final_path}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=".validated_feature_cap.", dir=final_path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with source.open("rb") as input_stream, temporary.open("wb") as output_stream:
            shutil.copyfileobj(input_stream, output_stream)
            output_stream.flush()
            os.fsync(output_stream.fileno())
        temporary.chmod(0o444)
        os.link(temporary, final_path)
        directory_descriptor = os.open(final_path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def validate_failure_artifact(value: Any, task_index: int) -> dict[str, Any]:
    require(isinstance(value, dict), "failure artifact must be an object")
    required = ("schema_version", "status", "array_index", "language", "source_generator",
                "timestamp_utc", "exception_type", "exception_message", "traceback_text",
                "input_scientific_hashes", "implementation_hashes", "execution")
    _require_exact_keys(value, required, "failure")
    require(value["schema_version"] == FAILURE_SCHEMA_VERSION, "wrong failure schema")
    require(value["status"] == "failed", "failure status must equal failed")
    language, backend = canonical_cell(task_index)
    require(value["array_index"] == task_index and value["language"] == language and value["source_generator"] == backend,
            "wrong failure cell identity")
    require(isinstance(value["exception_type"], str) and value["exception_type"], "missing exception type")
    require(isinstance(value["exception_message"], str), "invalid exception message")
    require(isinstance(value["traceback_text"], str) and len(value["traceback_text"]) <= 32768, "invalid bounded traceback")
    require(isinstance(value["input_scientific_hashes"], dict), "missing failure scientific hashes")
    require(isinstance(value["implementation_hashes"], dict), "missing failure implementation hashes")
    return value


def load_and_validate_failure(path: Path, task_index: int) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FeatureCapContractError(f"malformed failure artifact: {path}") from exc
    return validate_failure_artifact(value, task_index)


def reconcile_namespace(
    output_root: Path,
    hashes: ExpectedHashes,
    expected_counts_for_task: Callable[[int], Mapping[str, int]],
) -> dict[str, Any]:
    """Reconcile a namespace without fitting or transforming any text."""

    expected_names = {f"cell_{index:02d}.json": index for index in range(80)}
    completed: dict[int, Path] = {}
    identities: list[str] = []
    malformed: list[str] = []
    hash_mismatches: list[str] = []
    status_mismatches: list[str] = []
    unexpected: list[str] = []

    for path in sorted(output_root.glob("*.json")) if output_root.exists() else []:
        task_index = expected_names.get(path.name)
        if task_index is None:
            unexpected.append(path.name)
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("identity"), dict):
                    identity_hash = raw["identity"].get("cell_identity_sha256")
                    if isinstance(identity_hash, str):
                        identities.append(identity_hash)
            except Exception:
                malformed.append(path.name)
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            malformed.append(path.name)
            continue
        if not isinstance(raw, dict) or raw.get("status") != "completed":
            status_mismatches.append(path.name)
            continue
        try:
            validate_completed_result(raw, task_index, hashes, expected_counts_for_task(task_index))
        except FeatureCapContractError as exc:
            if "hash" in str(exc).lower() or "identity" in str(exc).lower():
                hash_mismatches.append(path.name)
            else:
                malformed.append(path.name)
            continue
        completed[task_index] = path
        identities.append(raw["identity"]["cell_identity_sha256"])

    identity_counts = Counter(identities)
    duplicates = sorted(identity for identity, count in identity_counts.items() if count > 1)
    failed: list[str] = []
    failure_root = output_root / "failures"
    for path in sorted(failure_root.glob("*.failed.json")) if failure_root.exists() else []:
        failed.append(str(path.relative_to(output_root)))
    missing = [index for index in range(80) if index not in completed]
    passed = not any((missing, duplicates, unexpected, malformed, failed, hash_mismatches, status_mismatches)) and len(completed) == 80
    return {
        "schema_version": RECONCILIATION_SCHEMA_VERSION,
        "status": "PASS" if passed else "FAIL",
        "expected_cells": 80,
        "completed_valid_cells": len(completed),
        "missing_cells": missing,
        "duplicate_identities": duplicates,
        "unexpected_extra_cells": unexpected,
        "malformed_cells": sorted(set(malformed)),
        "failed_cells": failed,
        "hash_mismatches": hash_mismatches,
        "status_mismatches": status_mismatches,
    }


def write_json_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def load_population_contract(path: Path, expected_population_sha256: str) -> dict[str, dict[str, int]]:
    """Read the small target manifest and return canonical per-language counts."""

    counts = {language: {split: 0 for split in SPLITS} for language in LANGUAGES}
    target_ids: list[str] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                language = row["language"]
                split = row["original_split"]
                target = str(row["target_id"])
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise FeatureCapContractError(f"malformed matched population at line {line_number}") from exc
            require(language in counts and split in SPLITS, f"invalid matched-population identity at line {line_number}")
            require(target not in seen, f"duplicate matched-population target at line {line_number}")
            seen.add(target)
            target_ids.append(target)
            counts[language][split] += 1
    require(population_hash(target_ids) == expected_population_sha256, "wrong scientific population hash")
    require(all(counts[language][split] > 0 for language in LANGUAGES for split in SPLITS), "empty expected cell population")
    return counts


def _hash_args(parser: argparse.ArgumentParser) -> None:
    for option in (
        "release-manifest", "protocol-config", "eligibility-overlay", "matched-population",
        "scientific-population", "vectorizer-config", "diagnostic-script", "protocol-module",
        "result-validator", "slurm-wrapper",
    ):
        parser.add_argument(f"--expected-{option}-sha256", required=True)


def _hashes_from_args(args: argparse.Namespace) -> ExpectedHashes:
    return ExpectedHashes(
        release_manifest_sha256=args.expected_release_manifest_sha256,
        protocol_config_sha256=args.expected_protocol_config_sha256,
        eligibility_overlay_sha256=args.expected_eligibility_overlay_sha256,
        matched_population_sha256=args.expected_matched_population_sha256,
        scientific_population_sha256=args.expected_scientific_population_sha256,
        vectorizer_config_sha256=args.expected_vectorizer_config_sha256,
        diagnostic_script_sha256=args.expected_diagnostic_script_sha256,
        protocol_module_sha256=args.expected_protocol_module_sha256,
        result_validator_sha256=args.expected_result_validator_sha256,
        slurm_wrapper_sha256=args.expected_slurm_wrapper_sha256,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    completed = subparsers.add_parser("validate-result")
    completed.add_argument("--path", type=Path, required=True)
    completed.add_argument("--task-index", type=int, required=True)
    completed.add_argument("--matched-population-path", type=Path, required=True)
    _hash_args(completed)
    promotion = subparsers.add_parser("promote-result")
    promotion.add_argument("--path", type=Path, required=True)
    promotion.add_argument("--final-path", type=Path, required=True)
    promotion.add_argument("--task-index", type=int, required=True)
    promotion.add_argument("--matched-population-path", type=Path, required=True)
    promotion.add_argument("--validation-failure-path", type=Path, required=True)
    _hash_args(promotion)
    failure = subparsers.add_parser("validate-failure")
    failure.add_argument("--path", type=Path, required=True)
    failure.add_argument("--task-index", type=int, required=True)
    reconciliation = subparsers.add_parser("reconcile")
    reconciliation.add_argument("--output-root", type=Path, required=True)
    reconciliation.add_argument("--matched-population-path", type=Path, required=True)
    reconciliation.add_argument("--report", type=Path)
    _hash_args(reconciliation)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "validate-failure":
        load_and_validate_failure(args.path, args.task_index)
        print(json.dumps({"status": "valid_failed_artifact", "path": str(args.path)}, sort_keys=True))
        return 0
    hashes = _hashes_from_args(args)
    counts = load_population_contract(args.matched_population_path, hashes.scientific_population_sha256)
    if args.command in {"validate-result", "promote-result"}:
        language, _ = canonical_cell(args.task_index)
        if args.command == "validate-result":
            load_and_validate_completed_result(args.path, args.task_index, hashes, counts[language])
            status = "valid_completed_result"
        else:
            try:
                validate_and_promote_completed_result(
                    args.path, args.final_path, args.task_index, hashes, counts[language]
                )
            except Exception as exc:
                _, backend = canonical_cell(args.task_index)
                failure = {
                    "schema_version": FAILURE_SCHEMA_VERSION,
                    "status": "failed",
                    "array_index": args.task_index,
                    "language": language,
                    "source_generator": backend,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "traceback_text": traceback.format_exc()[-32768:],
                    "input_scientific_hashes": {
                        key: value for key, value in hashes.as_dict().items()
                        if key not in {"diagnostic_script_sha256", "protocol_module_sha256",
                                       "result_validator_sha256", "slurm_wrapper_sha256"}
                    },
                    "implementation_hashes": {
                        key: value for key, value in hashes.as_dict().items()
                        if key in {"diagnostic_script_sha256", "protocol_module_sha256",
                                   "result_validator_sha256", "slurm_wrapper_sha256"}
                    },
                    "execution": {"output_root": str(args.final_path.parent)},
                }
                write_json_exclusive(args.validation_failure_path, failure)
                print(json.dumps({"status": "failed", "failure_output": str(args.validation_failure_path),
                                  "error": str(exc)}, sort_keys=True))
                return 1
            status = "validated_completed_result_promoted"
        print(json.dumps({"status": status, "path": str(args.path)}, sort_keys=True))
        return 0
    report = reconcile_namespace(
        args.output_root,
        hashes,
        lambda task_index: counts[canonical_cell(task_index)[0]],
    )
    if args.report is not None:
        write_json_exclusive(args.report, report)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
