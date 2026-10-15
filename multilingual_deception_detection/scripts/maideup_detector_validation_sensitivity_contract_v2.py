#!/usr/bin/env python3
"""Fail-closed contracts for the frozen-lowercase Stage-2/3 sensitivities.

This module defines future execution identities and reconciliation. It cannot
select lowercase: both stages require a separately authored, content-addressed
scientific freeze artifact based on a passing Stage-1 reconciliation/review.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from maideup_detector_protocol_v2 import (
    BACKENDS,
    LANGUAGES,
    LINEAR_SVC_CONFIG,
    LOGISTIC_REGRESSION_CONFIG,
    scientific_hash,
    sha256_file,
)
from maideup_detector_validation_stage1_contract_v2 import (
    ExpectedHashes,
    compute_validation_metrics,
    expected_population_provenance,
    load_completed_result,
    require,
    result_payload_sha256,
)


FREEZE_SCHEMA_VERSION = "maideup_detector_lowercase_freeze_v2"
LR_C_FREEZE_SCHEMA_VERSION = "maideup_detector_lr_c_freeze_v2"
RESULT_SCHEMA_VERSION = "maideup_detector_validation_sensitivity_result_v2"
RECONCILIATION_SCHEMA_VERSION = "maideup_detector_validation_staged_reconciliation_v2"
STAGE2_RECONCILIATION_SCHEMA_VERSION = "maideup_detector_validation_stage2_reconciliation_v2"
STAGE2_COMPARISON_SCHEMA_VERSION = "maideup_detector_validation_stage2_lr_c_review_v2"
STAGE3_RECONCILIATION_SCHEMA_VERSION = "maideup_detector_validation_stage3_reconciliation_v2"
STAGE3_COMPARISON_SCHEMA_VERSION = "maideup_detector_validation_stage3_linearsvc_c_review_v2"
STAGE2_C_VALUES = (0.01, 0.1, 10.0, 100.0)
STAGE3_C_VALUES = (0.1, 1.0, 10.0)
ALL_STAGE2_C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)
ROOT = Path(__file__).resolve().parents[1]
STAGE1_RECONCILIATION_RELATIVE = "data/evaluation/maideup_multigen_v2/detector_validation_stage1_v2/reconciliation/stage1_reconciliation_v2.json"
STAGE1_REVIEW_RELATIVE = "data/evaluation/maideup_multigen_v2/detector_validation_stage1_v2/reconciliation/lowercase_review_v2.json"
STAGE1_RECONCILIATION_SHA256 = "ef553c5190cd77ecacbad76b3b1d5396236a12be5e292647f9dd0a9e3ba46e4f"
STAGE1_REVIEW_SHA256 = "73fa33034aa44fcf80668e4a6845e4ad6d59f5e9dd84ff7992cf8837a768c135"
STAGE2_RECONCILIATION_RELATIVE = "data/evaluation/maideup_multigen_v2/detector_validation_stage2_lr_c_v2/reconciliation/stage2_reconciliation_v2.json"
STAGE2_RECONCILIATION_SHA256 = "46eb1f16a7b15c093ed5759df462d83a74d877a7e1b4f06ea40a021b10f0a8da"
STAGE2_COMPARISON_RELATIVE = "data/evaluation/maideup_multigen_v2/detector_validation_stage2_lr_c_v2/reconciliation/lr_c_review_v2.json"
STAGE2_COMPARISON_SHA256 = "209649c1f1855767f65d011c6bc9f7fac9a77854ea674a0d70f9b76892c484ce"
STAGE2_COMPARISON_PAYLOAD_SHA256 = "bad1264c44a281b0804c29edd8d544a3270996afd8b7edd5cdcb957ef5e7d255"


class SensitivityContractError(RuntimeError):
    """Raised for a Stage-2/3 freeze, identity, or bundle violation."""


@dataclass(frozen=True)
class SensitivityHashes:
    release_manifest_sha256: str
    protocol_config_sha256: str
    eligibility_overlay_sha256: str
    matched_population_sha256: str
    scientific_population_sha256: str
    protocol_module_sha256: str
    stage1_runner_sha256: str
    stage1_contract_sha256: str
    stage1_wrapper_sha256: str
    sensitivity_runner_sha256: str
    sensitivity_contract_sha256: str
    slurm_wrapper_sha256: str

    def stage1(self) -> ExpectedHashes:
        return ExpectedHashes(
            self.release_manifest_sha256,
            self.protocol_config_sha256,
            self.eligibility_overlay_sha256,
            self.matched_population_sha256,
            self.scientific_population_sha256,
            self.protocol_module_sha256,
            self.stage1_runner_sha256,
            self.stage1_contract_sha256,
            self.stage1_wrapper_sha256,
        )

    def as_dict(self) -> dict[str, str]:
        return dict(self.__dict__)


def freeze_payload_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("freeze_payload_sha256", None)
    return scientific_hash(payload)


def lr_c_freeze_payload_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("freeze_payload_sha256", None)
    return scientific_hash(payload)


def load_explicit_lowercase_freeze(path: Path, protocol_sha256: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SensitivityContractError("missing or malformed explicit lowercase freeze")
    required = {
        "schema_version", "status", "protocol_config_path", "protocol_config_sha256",
        "stage1_reconciliation_path", "stage1_reconciliation_sha256",
        "stage1_review_path", "stage1_review_sha256", "selected_lowercase",
        "frozen_representation", "decision_timestamp_utc", "stage1_aggregate_primary_metrics",
        "predeclared_decision_criteria", "observed_criteria_values", "decision_statement",
        "test_data_used", "per_language_casing_policy_allowed", "stage1_results_rewritten",
        "scientific_approver", "freeze_payload_sha256",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise SensitivityContractError("invalid lowercase freeze schema")
    if value["schema_version"] != FREEZE_SCHEMA_VERSION or value["status"] != "FROZEN_AFTER_STAGE1_VALIDATION":
        raise SensitivityContractError("lowercase is not explicitly frozen")
    if value["protocol_config_sha256"] != protocol_sha256:
        raise SensitivityContractError("freeze protocol hash mismatch")
    if value["protocol_config_path"] != "configs/maideup_detector_validation_protocol_v2.json" or sha256_file(ROOT / value["protocol_config_path"]) != protocol_sha256:
        raise SensitivityContractError("freeze protocol path/hash mismatch")
    if value["selected_lowercase"] is not True:
        raise SensitivityContractError("Stage-2 freeze requires selected_lowercase=true")
    if value["stage1_reconciliation_path"] != STAGE1_RECONCILIATION_RELATIVE or value["stage1_reconciliation_sha256"] != STAGE1_RECONCILIATION_SHA256:
        raise SensitivityContractError("Stage-1 reconciliation reference mismatch")
    if value["stage1_review_path"] != STAGE1_REVIEW_RELATIVE or value["stage1_review_sha256"] != STAGE1_REVIEW_SHA256:
        raise SensitivityContractError("Stage-1 review reference mismatch")
    if sha256_file(ROOT / value["stage1_reconciliation_path"]) != value["stage1_reconciliation_sha256"]:
        raise SensitivityContractError("Stage-1 reconciliation file hash mismatch")
    if sha256_file(ROOT / value["stage1_review_path"]) != value["stage1_review_sha256"]:
        raise SensitivityContractError("Stage-1 review file hash mismatch")
    review = json.loads((ROOT / value["stage1_review_path"]).read_text(encoding="utf-8"))
    reconciliation = json.loads((ROOT / value["stage1_reconciliation_path"]).read_text(encoding="utf-8"))
    if reconciliation.get("status") != "PASS" or reconciliation.get("completed_valid_cells") != 160:
        raise SensitivityContractError("freeze requires passing 160-cell Stage-1 reconciliation")
    expected_metrics = {
        "lowercase_true_mean_f1_generated": review["lowercase_true"]["metric_macro_mean"]["f1_generated"],
        "lowercase_true_mean_balanced_accuracy": review["lowercase_true"]["metric_macro_mean"]["balanced_accuracy"],
        "lowercase_false_mean_f1_generated": review["lowercase_false"]["metric_macro_mean"]["f1_generated"],
        "lowercase_false_mean_balanced_accuracy": review["lowercase_false"]["metric_macro_mean"]["balanced_accuracy"],
        "false_minus_true_mean_f1_generated": review["false_minus_true"]["mean_f1_generated"],
        "false_minus_true_mean_balanced_accuracy": review["false_minus_true"]["mean_balanced_accuracy"],
    }
    if value["stage1_aggregate_primary_metrics"] != expected_metrics:
        raise SensitivityContractError("freeze aggregate metrics do not reproduce Stage-1 review")
    if value["predeclared_decision_criteria"] != {
        "minimum_mean_f1_generated_delta": 0.005,
        "minimum_languages_with_positive_mean_f1_delta": 6,
    }:
        raise SensitivityContractError("freeze decision criteria mismatch")
    if value["observed_criteria_values"] != {
        "mean_f1_generated_delta": review["false_minus_true"]["mean_f1_generated"],
        "mean_balanced_accuracy_delta": review["false_minus_true"]["mean_balanced_accuracy"],
        "languages_with_positive_mean_f1_delta": sum(
            item > 0 for item in review["false_minus_true"]["by_language_mean_f1"].values()
        ),
    }:
        raise SensitivityContractError("freeze observed criteria mismatch")
    if value["test_data_used"] is not False or value["per_language_casing_policy_allowed"] is not False or value["stage1_results_rewritten"] is not False:
        raise SensitivityContractError("freeze safety statements mismatch")
    expected_statement = "lowercase=False showed a small numerical aggregate advantage, but it did not meet the prospectively specified magnitude and consistency criteria required to replace the default lowercase=True representation."
    if value["decision_statement"] != expected_statement:
        raise SensitivityContractError("freeze scientific decision statement mismatch")
    if not isinstance(value["decision_timestamp_utc"], str) or not value["decision_timestamp_utc"].endswith("Z"):
        raise SensitivityContractError("freeze decision timestamp mismatch")
    representation = value["frozen_representation"]
    expected_representation = {
        "input_field": "rendered_review_text", "unicode_normalization": "NFC", "lowercase": True,
        "analyzer": "char", "ngram_range": [3, 5], "min_df": 2, "max_df": 1.0,
        "max_features": 200000, "max_features_status": "FROZEN_VALIDATED_NON_BINDING_GLOBAL_CEILING",
        "binary": False, "dtype": "float64", "norm": "l2", "use_idf": True,
        "smooth_idf": True, "sublinear_tf": False,
    }
    if representation != expected_representation:
        raise SensitivityContractError("frozen representation mismatch")
    if not isinstance(value["scientific_approver"], str) or not value["scientific_approver"].strip():
        raise SensitivityContractError("freeze requires a scientific approver")
    if value["freeze_payload_sha256"] != freeze_payload_sha256(value):
        raise SensitivityContractError("freeze payload hash mismatch")
    return value


def _frozen_lr_configuration() -> dict[str, Any]:
    value = {"classifier": "logistic_regression", **LOGISTIC_REGRESSION_CONFIG}
    value.update({"C": 100.0, "C_status": "FROZEN_AFTER_STAGE2_VALIDATION", "sample_weight": None})
    return value


def build_lr_c_freeze(
    lowercase_freeze_path: Path,
    stage2_reconciliation_path: Path,
    stage2_comparison_path: Path,
    decision_timestamp_utc: str,
    scientific_approver: str,
) -> dict[str, Any]:
    if not decision_timestamp_utc.endswith("Z") or not scientific_approver.strip():
        raise SensitivityContractError("LR C freeze requires timestamp and scientific approver")
    lowercase = load_explicit_lowercase_freeze(
        lowercase_freeze_path, "2df92e34df611bcc2327096053ac3854f8dcdfe70c9666794866f515d3078210"
    )
    if sha256_file(stage2_reconciliation_path) != STAGE2_RECONCILIATION_SHA256:
        raise SensitivityContractError("Stage-2 reconciliation file hash mismatch")
    if sha256_file(stage2_comparison_path) != STAGE2_COMPARISON_SHA256:
        raise SensitivityContractError("Stage-2 comparison file hash mismatch")
    reconciliation = json.loads(stage2_reconciliation_path.read_text(encoding="utf-8"))
    comparison = json.loads(stage2_comparison_path.read_text(encoding="utf-8"))
    if reconciliation.get("status") != "PASS" or reconciliation.get("completed_valid_results") != 320:
        raise SensitivityContractError("LR C freeze requires passing Stage-2 reconciliation")
    if comparison.get("comparison_payload_sha256") != STAGE2_COMPARISON_PAYLOAD_SHA256:
        raise SensitivityContractError("Stage-2 comparison payload hash mismatch")
    if comparison.get("recommended_C") != 100.0 or comparison.get("total_comparison_results") != 400:
        raise SensitivityContractError("Stage-2 comparison does not support selected C=100")
    passing = [float(c) for c, checks in comparison["replacement_criteria"].items() if all(checks.values())]
    if passing != [10.0, 100.0]:
        raise SensitivityContractError("unexpected Stage-2 passing C values")
    primary_names = (
        "mean_f1_generated", "median_f1_generated",
        "mean_balanced_accuracy", "median_balanced_accuracy",
    )
    value: dict[str, Any] = {
        "schema_version": LR_C_FREEZE_SCHEMA_VERSION,
        "status": "FROZEN_AFTER_STAGE2_VALIDATION",
        "classifier": "logistic_regression",
        "role": "PRIMARY",
        "selected_C": 100.0,
        "default_C": 1.0,
        "evaluated_C_values": [0.01, 0.1, 1.0, 10.0, 100.0],
        "passing_C_values": passing,
        "frozen_classifier_configuration": _frozen_lr_configuration(),
        "prediction_rule": "P(GENERATED) >= 0.5",
        "protocol_config_path": "configs/maideup_detector_validation_protocol_v2.json",
        "protocol_config_sha256": "2df92e34df611bcc2327096053ac3854f8dcdfe70c9666794866f515d3078210",
        "lowercase_freeze_path": str(lowercase_freeze_path.resolve().relative_to(ROOT)),
        "lowercase_freeze_file_sha256": sha256_file(lowercase_freeze_path),
        "lowercase_freeze_payload_sha256": lowercase["freeze_payload_sha256"],
        "stage2_reconciliation_path": str(stage2_reconciliation_path.resolve().relative_to(ROOT)),
        "stage2_reconciliation_sha256": STAGE2_RECONCILIATION_SHA256,
        "stage2_comparison_path": str(stage2_comparison_path.resolve().relative_to(ROOT)),
        "stage2_comparison_file_sha256": STAGE2_COMPARISON_SHA256,
        "stage2_comparison_payload_sha256": STAGE2_COMPARISON_PAYLOAD_SHA256,
        "predeclared_replacement_criteria": {
            "minimum_mean_f1_generated_delta": 0.005,
            "minimum_mean_balanced_accuracy_delta": 0.005,
            "minimum_languages_with_positive_mean_f1_delta": 6,
            "minimum_allowed_language_mean_f1_delta": -0.01,
            "selection_among_qualifying_C_values": "maximum_mean_delta_f1_generated",
        },
        "replacement_criteria_results": comparison["replacement_criteria"],
        "per_C_primary_metrics": {
            c: {name: comparison["per_C"][c][name] for name in primary_names}
            for c in ("0.01", "0.1", "1.0", "10.0", "100.0")
        },
        "paired_vs_C_1": comparison["paired_vs_C_1"],
        "decision_statement": (
            "Both C=10 and C=100 produced substantial, broadly consistent improvements over C=1 "
            "and passed the prospective replacement criteria. They form a near-identical performance "
            "plateau; the prospectively encoded selection rule selected C=100 without post-hoc substitution."
        ),
        "per_language_C_allowed": False,
        "per_generator_C_allowed": False,
        "test_data_used": False,
        "stage2_results_rewritten": False,
        "further_lr_hyperparameter_exploration_authorized": False,
        "decision_timestamp_utc": decision_timestamp_utc,
        "scientific_approver": scientific_approver,
        "freeze_payload_sha256": "",
    }
    value["freeze_payload_sha256"] = lr_c_freeze_payload_sha256(value)
    return value


def load_explicit_lr_c_freeze(
    path: Path,
    protocol_sha256: str,
    lowercase_freeze_file_sha256: str,
    lowercase_freeze_payload_sha256: str,
) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SensitivityContractError("missing or malformed explicit LR C freeze") from exc
    required = set(build_lr_c_freeze(
        ROOT / "data/evaluation/maideup_multigen_v2/detector_validation_stage1_v2/reconciliation/lowercase_freeze_v2.json",
        ROOT / STAGE2_RECONCILIATION_RELATIVE,
        ROOT / STAGE2_COMPARISON_RELATIVE,
        "1970-01-01T00:00:00Z",
        "schema-validation",
    ))
    if not isinstance(value, dict) or set(value) != required:
        raise SensitivityContractError("invalid LR C freeze schema")
    if value["schema_version"] != LR_C_FREEZE_SCHEMA_VERSION or value["status"] != "FROZEN_AFTER_STAGE2_VALIDATION":
        raise SensitivityContractError("LR C is not explicitly frozen")
    if value["classifier"] != "logistic_regression" or value["role"] != "PRIMARY" or value["selected_C"] != 100.0:
        raise SensitivityContractError("LR C freeze must select primary logistic_regression C=100")
    if value["protocol_config_sha256"] != protocol_sha256 or sha256_file(ROOT / value["protocol_config_path"]) != protocol_sha256:
        raise SensitivityContractError("LR C freeze protocol hash mismatch")
    if value["lowercase_freeze_file_sha256"] != lowercase_freeze_file_sha256:
        raise SensitivityContractError("LR C freeze lowercase file hash mismatch")
    if value["lowercase_freeze_payload_sha256"] != lowercase_freeze_payload_sha256:
        raise SensitivityContractError("LR C freeze lowercase payload hash mismatch")
    if sha256_file(ROOT / value["lowercase_freeze_path"]) != lowercase_freeze_file_sha256:
        raise SensitivityContractError("LR C freeze lowercase artifact mismatch")
    if value["stage2_reconciliation_sha256"] != STAGE2_RECONCILIATION_SHA256 or sha256_file(ROOT / value["stage2_reconciliation_path"]) != STAGE2_RECONCILIATION_SHA256:
        raise SensitivityContractError("LR C freeze reconciliation hash mismatch")
    if value["stage2_comparison_file_sha256"] != STAGE2_COMPARISON_SHA256 or sha256_file(ROOT / value["stage2_comparison_path"]) != STAGE2_COMPARISON_SHA256:
        raise SensitivityContractError("LR C freeze comparison hash mismatch")
    expected = build_lr_c_freeze(
        ROOT / value["lowercase_freeze_path"], ROOT / value["stage2_reconciliation_path"],
        ROOT / value["stage2_comparison_path"], value["decision_timestamp_utc"], value["scientific_approver"],
    )
    if value != expected or value["freeze_payload_sha256"] != lr_c_freeze_payload_sha256(value):
        raise SensitivityContractError("LR C freeze payload mismatch")
    return value


def sensitivity_cell(stage: int, task_index: int) -> tuple[str, str, str, float]:
    if stage == 2:
        values, count, classifier = STAGE2_C_VALUES, 320, "logistic_regression"
    elif stage == 3:
        values, count, classifier = STAGE3_C_VALUES, 240, "linear_svc"
    else:
        raise SensitivityContractError("stage must be 2 or 3")
    if not isinstance(task_index, int) or isinstance(task_index, bool) or not 0 <= task_index < count:
        raise SensitivityContractError(f"Stage-{stage} task index out of range")
    base = task_index % 80
    return LANGUAGES[base // len(BACKENDS)], BACKENDS[base % len(BACKENDS)], classifier, values[task_index // 80]


def selected_stage1_index(stage: int, task_index: int, lowercase: bool) -> int:
    sensitivity_cell(stage, task_index)
    return task_index % 80 + (0 if lowercase else 80)


def sensitivity_configuration(stage: int, c_value: float) -> dict[str, Any]:
    if stage == 2:
        value = {"classifier": "logistic_regression", **LOGISTIC_REGRESSION_CONFIG}
    elif stage == 3:
        value = {"classifier": "linear_svc", **LINEAR_SVC_CONFIG}
    else:
        raise SensitivityContractError("stage must be 2 or 3")
    value["C"] = c_value
    value["C_status"] = "FIXED_VALIDATION_SENSITIVITY_GRID"
    value["sample_weight"] = None
    return value


def expected_identity(
    stage: int,
    task_index: int,
    freeze: Mapping[str, Any],
    freeze_file_sha256: str,
    stage1_result: Mapping[str, Any],
    classifier_configuration_sha256: str,
    execution_identity_sha256: str,
    hashes: SensitivityHashes,
    lr_c_freeze: Mapping[str, Any] | None = None,
    lr_c_freeze_file_sha256: str | None = None,
) -> dict[str, Any]:
    language, backend, classifier, c_value = sensitivity_cell(stage, task_index)
    identity = {
        "stage": stage,
        "array_index": task_index,
        "language": language,
        "source_generator": backend,
        "representation": "unmasked_primary",
        "lowercase": freeze["selected_lowercase"],
        "classifier": classifier,
        "C": c_value,
        "seed": 12345,
        "split": "validation",
        "lowercase_freeze_sha256": freeze["freeze_payload_sha256"],
        "lowercase_freeze_file_sha256": freeze_file_sha256,
        "stage1_result_identity_sha256": stage1_result["identity_sha256"],
        "stage1_result_payload_sha256": stage1_result["result_payload_sha256"],
        "stage1_array_index": stage1_result["identity"]["array_index"],
        "vectorizer_configuration_sha256": stage1_result["identity"]["vectorizer_configuration_sha256"],
        "vocabulary_sha256": stage1_result["identity"]["vocabulary_sha256"],
        "training_population_sha256": stage1_result["identity"]["training_population_sha256"],
        "validation_population_sha256": stage1_result["identity"]["validation_population_sha256"],
        "classifier_configuration_sha256": classifier_configuration_sha256,
        "execution_identity_sha256": execution_identity_sha256,
        **hashes.as_dict(),
    }
    if stage == 3:
        if lr_c_freeze is None or lr_c_freeze_file_sha256 is None:
            raise SensitivityContractError("Stage-3 identity requires explicit LR C freeze")
        identity.update({
            "lr_c_freeze_sha256": lr_c_freeze["freeze_payload_sha256"],
            "lr_c_freeze_file_sha256": lr_c_freeze_file_sha256,
            "frozen_primary_classifier": "logistic_regression",
            "frozen_primary_classifier_C": 100.0,
        })
    return identity


def validate_sensitivity_result(
    result: Any,
    stage: int,
    task_index: int,
    freeze: Mapping[str, Any],
    freeze_path: Path,
    hashes: SensitivityHashes,
    bundle_dir: Path,
    stage1_bundle: Path,
    release_manifest: Path,
    matched_population: Path,
    lr_c_freeze: Mapping[str, Any] | None = None,
    lr_c_freeze_path: Path | None = None,
) -> dict[str, Any]:
    language, backend, classifier, c_value = sensitivity_cell(stage, task_index)
    expected_population = expected_population_provenance(release_manifest, matched_population, language, backend)
    source = load_completed_result(
        stage1_bundle,
        selected_stage1_index(stage, task_index, freeze["selected_lowercase"]),
        hashes.stage1(),
        expected_population,
    )
    required = {
        "schema_version", "status", "identity", "identity_sha256", "classifier_configuration",
        "representation_reuse", "execution_identity", "fit_provenance", "validation_metrics",
        "confusion_matrix_counts", "cache_artifacts", "execution", "valid_for_aggregation",
        "result_payload_sha256",
    }
    if not isinstance(result, dict) or set(result) != required:
        raise SensitivityContractError("wrong sensitivity result fields")
    if result["schema_version"] != RESULT_SCHEMA_VERSION or result["status"] != "completed":
        raise SensitivityContractError("wrong sensitivity result schema/status")
    configuration = result["classifier_configuration"]
    execution_identity = result["execution_identity"]
    expected_execution_identity = {
        "slurm_job_id": result["execution"].get("slurm_job_id"),
        "slurm_array_job_id": result["execution"].get("slurm_array_job_id"),
        "slurm_array_task_id": result["execution"].get("slurm_array_task_id"),
        "started_at_utc": result["execution"].get("started_at_utc"),
    }
    if execution_identity != expected_execution_identity:
        raise SensitivityContractError("execution identity mismatch")
    if execution_identity["slurm_array_task_id"] != str(task_index):
        raise SensitivityContractError("execution task identity mismatch")
    if not execution_identity["slurm_job_id"] or not execution_identity["slurm_array_job_id"]:
        raise SensitivityContractError("missing Slurm execution identity")
    expected = expected_identity(
        stage,
        task_index,
        freeze,
        sha256_file(freeze_path),
        source,
        scientific_hash(configuration),
        scientific_hash(execution_identity),
        hashes,
        lr_c_freeze,
        sha256_file(lr_c_freeze_path) if lr_c_freeze_path is not None else None,
    )
    if result["identity"] != expected or result["identity_sha256"] != scientific_hash(expected):
        raise SensitivityContractError("sensitivity identity mismatch")
    if configuration != sensitivity_configuration(stage, c_value):
        raise SensitivityContractError("classifier configuration mismatch")
    expected_reuse = {
        "stage1_bundle": f"cell_{source['identity']['array_index']:03d}",
        "stage1_identity_sha256": source["identity_sha256"],
        "stage1_result_payload_sha256": source["result_payload_sha256"],
        "source_lowercase": True,
        "tfidf_refit": False,
        "vocabulary_recreated": False,
        "source_cache_artifacts": [
            item for item in source["cache_artifacts"]
            if item["path"] in {
                "train_tfidf.npz", "validation_tfidf.npz", "train_labels.npy",
                "validation_labels.npy", "vocabulary.json",
            }
        ],
    }
    if result["representation_reuse"] != expected_reuse:
        raise SensitivityContractError("Stage-1 representation reuse mismatch")
    fit = result["fit_provenance"]
    if fit.get("fit_status") != "converged" or fit.get("convergence_state") != "valid":
        raise SensitivityContractError("invalid sensitivity convergence")
    if not isinstance(fit.get("n_iter_"), list) or not fit["n_iter_"]:
        raise SensitivityContractError("missing sensitivity iterations")
    if max(fit["n_iter_"]) >= configuration["max_iter"]:
        raise SensitivityContractError("sensitivity classifier reached max_iter")
    warnings = fit.get("warnings")
    if not isinstance(warnings, list) or any(
        "ConvergenceWarning" in str(item.get("warning_class", ""))
        for item in warnings if isinstance(item, dict)
    ):
        raise SensitivityContractError("sensitivity ConvergenceWarning")
    names = ("validation_predictions.npy", "validation_generated_scores.npy")
    if tuple(item.get("path") for item in result["cache_artifacts"]) != names:
        raise SensitivityContractError("wrong sensitivity artifacts")
    if {path.name for path in bundle_dir.iterdir()} != {*names, "result.json"}:
        raise SensitivityContractError("unexpected sensitivity bundle artifact")
    for item in result["cache_artifacts"]:
        path = bundle_dir / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise SensitivityContractError(f"sensitivity cache mismatch: {item['path']}")
    labels = np.load(stage1_bundle / "validation_labels.npy", allow_pickle=False)
    predictions = np.load(bundle_dir / names[0], allow_pickle=False)
    scores = np.load(bundle_dir / names[1], allow_pickle=False)
    metrics, counts = compute_validation_metrics(labels, predictions, scores)
    if counts != result["confusion_matrix_counts"]:
        raise SensitivityContractError("sensitivity confusion counts mismatch")
    if tuple(result["validation_metrics"]) != tuple(metrics) or any(
        not math.isclose(result["validation_metrics"][key], metrics[key], abs_tol=1e-12) for key in metrics
    ):
        raise SensitivityContractError("sensitivity metrics mismatch")
    if stage == 3 and not math.isclose(
        result["validation_metrics"]["balanced_accuracy"],
        result["validation_metrics"]["accuracy"],
        abs_tol=1e-12,
    ):
        raise SensitivityContractError("balanced Stage-3 validation requires balanced_accuracy == accuracy")
    firewall = ("test_text_loaded", "test_labels_loaded", "test_features_calculated", "test_predictions_created", "test_metrics_computed")
    if any(result["execution"].get(key) is not False for key in firewall):
        raise SensitivityContractError("sensitivity test firewall failed")
    if not isinstance(result["execution"].get("peak_rss_bytes"), int) or result["execution"]["peak_rss_bytes"] < 0:
        raise SensitivityContractError("missing sensitivity peak RSS")
    if result["valid_for_aggregation"] is not True or result["result_payload_sha256"] != result_payload_sha256(result):
        raise SensitivityContractError("invalid sensitivity payload")
    return result


def promote_sensitivity_bundle(
    source_dir: Path,
    final_dir: Path,
    stage: int,
    task_index: int,
    freeze: Mapping[str, Any],
    freeze_path: Path,
    hashes: SensitivityHashes,
    stage1_bundle: Path,
    release_manifest: Path,
    matched_population: Path,
    lr_c_freeze: Mapping[str, Any] | None = None,
    lr_c_freeze_path: Path | None = None,
) -> None:
    validate_sensitivity_result(
        json.loads((source_dir / "result.json").read_text(encoding="utf-8")),
        stage,
        task_index,
        freeze,
        freeze_path,
        hashes,
        source_dir,
        stage1_bundle,
        release_manifest,
        matched_population,
        lr_c_freeze,
        lr_c_freeze_path,
    )
    if final_dir.exists():
        raise SensitivityContractError(f"final sensitivity bundle exists: {final_dir}")
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".validated_stage{stage}_v2.", dir=final_dir.parent))
    try:
        for source in source_dir.iterdir():
            if not source.is_file():
                raise SensitivityContractError("sensitivity bundle may contain files only")
            shutil.copy2(source, temporary / source.name)
        validate_sensitivity_result(
            json.loads((temporary / "result.json").read_text(encoding="utf-8")),
            stage,
            task_index,
            freeze,
            freeze_path,
            hashes,
            temporary,
            stage1_bundle,
            release_manifest,
            matched_population,
            lr_c_freeze,
            lr_c_freeze_path,
        )
        for path in temporary.iterdir():
            path.chmod(0o444)
        os.rename(temporary, final_dir)
        descriptor = os.open(final_dir.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def reconcile_stage2(
    output_root: Path,
    hashes: SensitivityHashes,
    freeze: Mapping[str, Any],
    freeze_path: Path,
    stage1_root: Path,
    release_manifest: Path,
    matched_population: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    valid: list[dict[str, Any]] = []
    missing: list[int] = []
    malformed: list[str] = []
    hash_mismatches: list[str] = []
    invalid_convergence: list[str] = []
    identities: list[str] = []
    for task_index in range(320):
        bundle = output_root / f"cell_{task_index:03d}"
        if not bundle.exists():
            missing.append(task_index)
            continue
        source_index = selected_stage1_index(2, task_index, True)
        try:
            result = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
            validate_sensitivity_result(
                result, 2, task_index, freeze, freeze_path, hashes, bundle,
                stage1_root / f"cell_{source_index:03d}", release_manifest, matched_population,
            )
        except Exception as exc:
            message = str(exc).lower()
            if "converg" in message or "n_iter" in message:
                invalid_convergence.append(f"cell_{task_index:03d}: {exc}")
            elif "hash" in message or "cache" in message or "identity" in message or "reuse" in message:
                hash_mismatches.append(f"cell_{task_index:03d}: {exc}")
            else:
                malformed.append(f"cell_{task_index:03d}: {exc}")
            continue
        valid.append(result)
        identities.append(result["identity_sha256"])
    allowed = {f"cell_{index:03d}" for index in range(320)} | {"failures", "reconciliation"}
    unexpected = sorted(path.name for path in output_root.iterdir() if path.name not in allowed) if output_root.exists() else []
    failures = sorted(str(path.relative_to(output_root)) for path in (output_root / "failures").glob("*.json")) if (output_root / "failures").exists() else []
    duplicates = sorted(value for value, count in Counter(identities).items() if count > 1)
    passed = len(valid) == 320 and not any((
        missing, malformed, hash_mismatches, invalid_convergence, unexpected, failures, duplicates,
    ))
    return {
        "schema_version": STAGE2_RECONCILIATION_SCHEMA_VERSION,
        "status": "PASS" if passed else "FAIL",
        "expected_new_results": 320,
        "completed_valid_results": len(valid),
        "missing_cells": missing,
        "malformed_cells": malformed,
        "hash_mismatches": hash_mismatches,
        "invalid_convergence_cells": invalid_convergence,
        "unexpected_entries": unexpected,
        "failure_artifacts": failures,
        "duplicate_identities": duplicates,
    }, valid


def _metric_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def values(metric: str) -> list[float]:
        return [float(row["validation_metrics"][metric]) for row in rows]

    def grouped(field: str, names: Sequence[str]) -> dict[str, Any]:
        return {
            name: {
                metric: float(np.mean([
                    row["validation_metrics"][metric] for row in rows if row["identity"][field] == name
                ]))
                for metric in ("f1_generated", "balanced_accuracy")
            }
            for name in names
        }

    f1 = values("f1_generated")
    balanced = values("balanced_accuracy")
    worst = min(rows, key=lambda row: row["validation_metrics"]["f1_generated"])
    return {
        "mean_f1_generated": float(np.mean(f1)),
        "median_f1_generated": float(np.median(f1)),
        "mean_balanced_accuracy": float(np.mean(balanced)),
        "median_balanced_accuracy": float(np.median(balanced)),
        "mean_macro_f1": float(np.mean(values("macro_f1"))),
        "f1_generated_standard_deviation": float(np.std(f1)),
        "balanced_accuracy_standard_deviation": float(np.std(balanced)),
        "f1_generated_iqr": float(np.percentile(f1, 75) - np.percentile(f1, 25)),
        "balanced_accuracy_iqr": float(np.percentile(balanced, 75) - np.percentile(balanced, 25)),
        "minimum_f1_generated": float(min(f1)),
        "maximum_f1_generated": float(max(f1)),
        "minimum_balanced_accuracy": float(min(balanced)),
        "maximum_balanced_accuracy": float(max(balanced)),
        "secondary_metric_means": {
            metric: float(np.mean(values(metric)))
            for metric in (
                "accuracy", "roc_auc", "average_precision", "precision_generated",
                "recall_generated", "predicted_generated_rate",
            )
        },
        "worst_f1_cell": {
            "language": worst["identity"]["language"],
            "source_generator": worst["identity"]["source_generator"],
            "f1_generated": worst["validation_metrics"]["f1_generated"],
            "balanced_accuracy": worst["validation_metrics"]["balanced_accuracy"],
            "identity_sha256": worst["identity_sha256"],
        },
        "by_language_primary_metrics": grouped("language", LANGUAGES),
        "by_generator_primary_metrics": grouped("source_generator", BACKENDS),
    }


def _paired_delta(candidate: Sequence[Mapping[str, Any]], baseline: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def keyed(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], Mapping[str, Any]]:
        return {(row["identity"]["language"], row["identity"]["source_generator"]): row for row in rows}

    candidate_by = keyed(candidate)
    baseline_by = keyed(baseline)
    if set(candidate_by) != set(baseline_by) or len(candidate_by) != 80:
        raise SensitivityContractError("paired Stage-2 comparison is incomplete")
    keys = sorted(candidate_by)
    f1 = {
        key: candidate_by[key]["validation_metrics"]["f1_generated"] - baseline_by[key]["validation_metrics"]["f1_generated"]
        for key in keys
    }
    balanced = {
        key: candidate_by[key]["validation_metrics"]["balanced_accuracy"] - baseline_by[key]["validation_metrics"]["balanced_accuracy"]
        for key in keys
    }
    language_f1 = {
        language: float(np.mean([f1[(language, backend)] for backend in BACKENDS]))
        for language in LANGUAGES
    }
    generator_f1 = {
        backend: float(np.mean([f1[(language, backend)] for language in LANGUAGES]))
        for backend in BACKENDS
    }
    largest = max(keys, key=f1.get)
    smallest = min(keys, key=f1.get)
    tolerance = 1e-12
    return {
        "mean_delta_f1_generated": float(np.mean(list(f1.values()))),
        "median_delta_f1_generated": float(np.median(list(f1.values()))),
        "mean_delta_balanced_accuracy": float(np.mean(list(balanced.values()))),
        "median_delta_balanced_accuracy": float(np.median(list(balanced.values()))),
        "cells_improved_f1": sum(value > tolerance for value in f1.values()),
        "cells_degraded_f1": sum(value < -tolerance for value in f1.values()),
        "cells_tied_f1": sum(abs(value) <= tolerance for value in f1.values()),
        "languages_with_positive_mean_f1_delta": sum(value > tolerance for value in language_f1.values()),
        "generators_with_positive_mean_f1_delta": sum(value > tolerance for value in generator_f1.values()),
        "by_language_mean_f1_delta": language_f1,
        "by_generator_mean_f1_delta": generator_f1,
        "largest_positive_cell_delta": {
            "language": largest[0], "source_generator": largest[1], "f1_generated": f1[largest],
            "balanced_accuracy": balanced[largest],
        },
        "largest_negative_cell_delta": {
            "language": smallest[0], "source_generator": smallest[1], "f1_generated": f1[smallest],
            "balanced_accuracy": balanced[smallest],
        },
    }


def build_stage2_comparison(
    new_results: Sequence[Mapping[str, Any]],
    stage1_root: Path,
    hashes: SensitivityHashes,
    release_manifest: Path,
    matched_population: Path,
    freeze: Mapping[str, Any],
) -> dict[str, Any]:
    if len(new_results) != 320:
        raise SensitivityContractError("Stage-2 comparison requires exactly 320 new results")
    by_c: dict[float, list[Mapping[str, Any]]] = {value: [] for value in ALL_STAGE2_C_VALUES}
    for result in new_results:
        by_c[float(result["identity"]["C"])].append(result)
    c1_references = []
    for index in range(80):
        language = LANGUAGES[index // len(BACKENDS)]
        backend = BACKENDS[index % len(BACKENDS)]
        c1_references.append(load_completed_result(
            stage1_root / f"cell_{index:03d}", index, hashes.stage1(),
            expected_population_provenance(release_manifest, matched_population, language, backend),
        ))
    by_c[1.0] = c1_references
    if any(len(rows) != 80 for rows in by_c.values()):
        raise SensitivityContractError("Stage-2 comparison requires 80 results per C")
    comparison_identities = [row["identity_sha256"] for rows in by_c.values() for row in rows]
    if len(comparison_identities) != 400 or len(set(comparison_identities)) != 400:
        raise SensitivityContractError("Stage-2 comparison identities are not exactly 400 unique values")
    deltas = {str(c): _paired_delta(by_c[c], by_c[1.0]) for c in STAGE2_C_VALUES}
    criteria = {
        str(c): {
            "mean_f1_delta_at_least_0_005": deltas[str(c)]["mean_delta_f1_generated"] >= 0.005,
            "mean_balanced_accuracy_delta_at_least_0_005": deltas[str(c)]["mean_delta_balanced_accuracy"] >= 0.005,
            "positive_language_f1_delta_at_least_6_of_10": deltas[str(c)]["languages_with_positive_mean_f1_delta"] >= 6,
            "no_language_mean_f1_delta_below_minus_0_01": min(deltas[str(c)]["by_language_mean_f1_delta"].values()) >= -0.01,
        }
        for c in STAGE2_C_VALUES
    }
    qualifying = [c for c in STAGE2_C_VALUES if all(criteria[str(c)].values())]
    recommended = max(qualifying, key=lambda c: deltas[str(c)]["mean_delta_f1_generated"]) if qualifying else 1.0
    report = {
        "schema_version": STAGE2_COMPARISON_SCHEMA_VERSION,
        "status": "READY_FOR_EXPLICIT_C_REVIEW",
        "protocol_config_sha256": hashes.protocol_config_sha256,
        "lowercase_freeze_sha256": freeze["freeze_payload_sha256"],
        "selected_lowercase": True,
        "new_fit_count": 320,
        "reused_stage1_C_1_count": 80,
        "total_comparison_results": 400,
        "per_C": {str(c): _metric_summary(by_c[c]) for c in ALL_STAGE2_C_VALUES},
        "paired_vs_C_1": deltas,
        "replacement_criteria": criteria,
        "recommended_C": recommended,
        "selected_C": None,
        "explicit_scientific_freeze_required": True,
        "stage3_authorized": False,
        "C_1_references": [
            {
                "stage1_bundle": f"cell_{row['identity']['array_index']:03d}",
                "identity_sha256": row["identity_sha256"],
                "result_payload_sha256": row["result_payload_sha256"],
            }
            for row in c1_references
        ],
    }
    report["comparison_payload_sha256"] = scientific_hash(report)
    return report


def reconcile_stage3(
    output_root: Path,
    hashes: SensitivityHashes,
    lowercase_freeze: Mapping[str, Any],
    lowercase_freeze_path: Path,
    lr_c_freeze: Mapping[str, Any],
    lr_c_freeze_path: Path,
    stage1_root: Path,
    release_manifest: Path,
    matched_population: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    valid: list[dict[str, Any]] = []
    problems: dict[str, list[Any]] = {
        "missing_cells": [], "malformed_cells": [], "scientific_hash_mismatches": [],
        "implementation_hash_mismatches": [], "cache_hash_mismatches": [],
        "invalid_convergence_cells": [],
    }
    identities: list[str] = []
    for task_index in range(240):
        bundle = output_root / f"cell_{task_index:03d}"
        if not bundle.exists():
            problems["missing_cells"].append(task_index)
            continue
        source_index = selected_stage1_index(3, task_index, True)
        try:
            result = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
            validate_sensitivity_result(
                result, 3, task_index, lowercase_freeze, lowercase_freeze_path, hashes, bundle,
                stage1_root / f"cell_{source_index:03d}", release_manifest, matched_population,
                lr_c_freeze, lr_c_freeze_path,
            )
        except Exception as exc:
            message = str(exc).lower()
            item = f"cell_{task_index:03d}: {exc}"
            if "converg" in message or "n_iter" in message or "max_iter" in message:
                problems["invalid_convergence_cells"].append(item)
            elif "implementation/config" in message:
                problems["implementation_hash_mismatches"].append(item)
            elif any(term in message for term in ("cache", "artifact", "reuse", "vocabulary")):
                problems["cache_hash_mismatches"].append(item)
            elif any(term in message for term in ("hash", "identity", "freeze", "population", "classifier configuration")):
                problems["scientific_hash_mismatches"].append(item)
            else:
                problems["malformed_cells"].append(item)
            continue
        valid.append(result)
        identities.append(result["identity_sha256"])
    allowed = {f"cell_{index:03d}" for index in range(240)} | {"failures", "reconciliation"}
    unexpected = sorted(path.name for path in output_root.iterdir() if path.name not in allowed) if output_root.exists() else []
    failures = sorted(str(path.relative_to(output_root)) for path in (output_root / "failures").glob("*.json")) if (output_root / "failures").exists() else []
    duplicates = sorted(value for value, count in Counter(identities).items() if count > 1)
    passed = len(valid) == 240 and not any((*problems.values(), unexpected, failures, duplicates))
    return {
        "schema_version": STAGE3_RECONCILIATION_SCHEMA_VERSION,
        "status": "PASS" if passed else "FAIL",
        "expected_results": 240,
        "completed_valid_results": len(valid),
        **problems,
        "unexpected_entries": unexpected,
        "failure_artifacts": failures,
        "duplicate_identities": duplicates,
    }, valid


def build_stage3_comparison(
    results: Sequence[Mapping[str, Any]],
    hashes: SensitivityHashes,
    lowercase_freeze: Mapping[str, Any],
    lr_c_freeze: Mapping[str, Any],
) -> dict[str, Any]:
    if len(results) != 240:
        raise SensitivityContractError("Stage-3 comparison requires exactly 240 results")
    by_c: dict[float, list[Mapping[str, Any]]] = {value: [] for value in STAGE3_C_VALUES}
    for result in results:
        c_value = float(result["identity"]["C"])
        if c_value not in by_c:
            raise SensitivityContractError("unexpected Stage-3 C value")
        by_c[c_value].append(result)
    if any(len(rows) != 80 for rows in by_c.values()):
        raise SensitivityContractError("Stage-3 comparison requires 80 results per C")
    identities = [row["identity_sha256"] for rows in by_c.values() for row in rows]
    if len(identities) != 240 or len(set(identities)) != 240:
        raise SensitivityContractError("Stage-3 comparison identities are not exactly 240 unique values")
    deltas = {str(c): _paired_delta(by_c[c], by_c[1.0]) for c in (0.1, 10.0)}
    criteria = {
        str(c): {
            "mean_f1_delta_at_least_0_005": deltas[str(c)]["mean_delta_f1_generated"] >= 0.005,
            "mean_balanced_accuracy_delta_at_least_0_005": deltas[str(c)]["mean_delta_balanced_accuracy"] >= 0.005,
            "positive_language_f1_delta_at_least_6_of_10": deltas[str(c)]["languages_with_positive_mean_f1_delta"] >= 6,
            "no_language_mean_f1_delta_below_minus_0_01": min(deltas[str(c)]["by_language_mean_f1_delta"].values()) >= -0.01,
        }
        for c in (0.1, 10.0)
    }
    qualifying = [c for c in (0.1, 10.0) if all(criteria[str(c)].values())]
    recommended = max(qualifying, key=lambda c: deltas[str(c)]["mean_delta_f1_generated"]) if qualifying else 1.0
    report = {
        "schema_version": STAGE3_COMPARISON_SCHEMA_VERSION,
        "status": "READY_FOR_EXPLICIT_SVC_C_REVIEW",
        "classifier": "linear_svc",
        "role": "SENSITIVITY",
        "protocol_config_sha256": hashes.protocol_config_sha256,
        "lowercase_freeze_sha256": lowercase_freeze["freeze_payload_sha256"],
        "lr_c_freeze_sha256": lr_c_freeze["freeze_payload_sha256"],
        "result_count": 240,
        "per_C": {str(c): _metric_summary(by_c[c]) for c in STAGE3_C_VALUES},
        "paired_vs_C_1": deltas,
        "replacement_criteria": criteria,
        "recommended_C": recommended,
        "selected_C": None,
        "explicit_scientific_freeze_required": True,
        "primary_classifier_remains_logistic_regression": True,
        "test_data_used": False,
    }
    report["comparison_payload_sha256"] = scientific_hash(report)
    return report


def reconcile_staged(
    stage2_root: Path,
    stage3_root: Path,
    validate_stage2: Any,
    validate_stage3: Any,
) -> dict[str, Any]:
    sections: dict[str, Any] = {}
    all_identities: list[str] = []
    for stage, root, expected_count, validator in (
        (2, stage2_root, 320, validate_stage2),
        (3, stage3_root, 240, validate_stage3),
    ):
        missing, invalid, identities = [], [], []
        for task_index in range(expected_count):
            bundle = root / f"cell_{task_index:03d}"
            if not bundle.exists():
                missing.append(task_index)
                continue
            try:
                result = validator(bundle, task_index)
            except Exception as exc:  # fail closed and preserve per-cell reason
                invalid.append(f"cell_{task_index:03d}: {exc}")
                continue
            identities.append(result["identity_sha256"])
        allowed = {f"cell_{index:03d}" for index in range(expected_count)} | {"failures", "reconciliation"}
        unexpected = sorted(path.name for path in root.iterdir() if path.name not in allowed) if root.exists() else []
        failures = sorted(path.name for path in (root / "failures").glob("*.json")) if (root / "failures").exists() else []
        duplicates = sorted(value for value, count in Counter(identities).items() if count > 1)
        sections[f"stage{stage}"] = {
            "expected_new_fits": expected_count,
            "completed_valid": len(identities),
            "missing": missing,
            "invalid": invalid,
            "unexpected": unexpected,
            "failures": failures,
            "duplicates": duplicates,
        }
        all_identities.extend(identities)
    passed = all(
        value["completed_valid"] == value["expected_new_fits"]
        and not any((value["missing"], value["invalid"], value["unexpected"], value["failures"], value["duplicates"]))
        for value in sections.values()
    ) and len(set(all_identities)) == 560
    return {
        "schema_version": RECONCILIATION_SCHEMA_VERSION,
        "status": "PASS" if passed else "FAIL",
        "stage1_lr_fits": 160,
        "stage2_new_lr_fits": 320,
        "stage2_reused_lr_C_1_fits": 80,
        "stage3_linear_svc_fits": 240,
        "total_unique_classifier_fits": 720,
        **sections,
    }


def _hashes_from_args(args: argparse.Namespace) -> SensitivityHashes:
    return SensitivityHashes(**{
        name: getattr(args, f"expected_{name}") for name in SensitivityHashes.__dataclass_fields__
    })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(2, 3), required=True)
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--final-dir", type=Path)
    parser.add_argument("--stage1-root", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--lr-c-freeze", type=Path)
    parser.add_argument("--release-manifest", type=Path, required=True)
    parser.add_argument("--matched-population", type=Path, required=True)
    for name in SensitivityHashes.__dataclass_fields__:
        parser.add_argument(f"--expected-{name.replace('_', '-')}", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    hashes = _hashes_from_args(args)
    freeze = load_explicit_lowercase_freeze(args.freeze, hashes.protocol_config_sha256)
    lr_c_freeze = None
    if args.stage == 3:
        if args.lr_c_freeze is None:
            raise SensitivityContractError("Stage-3 requires --lr-c-freeze")
        lr_c_freeze = load_explicit_lr_c_freeze(
            args.lr_c_freeze, hashes.protocol_config_sha256, sha256_file(args.freeze),
            freeze["freeze_payload_sha256"],
        )
    source_index = selected_stage1_index(args.stage, args.task_index, freeze["selected_lowercase"])
    stage1_bundle = args.stage1_root / f"cell_{source_index:03d}"
    if args.final_dir is not None:
        promote_sensitivity_bundle(
            args.bundle_dir,
            args.final_dir,
            args.stage,
            args.task_index,
            freeze,
            args.freeze,
            hashes,
            stage1_bundle,
            args.release_manifest,
            args.matched_population,
            lr_c_freeze,
            args.lr_c_freeze,
        )
        print(json.dumps({"status": "promoted_sensitivity_bundle", "path": str(args.final_dir)}, sort_keys=True))
        return 0
    result = json.loads((args.bundle_dir / "result.json").read_text(encoding="utf-8"))
    validate_sensitivity_result(
        result,
        args.stage,
        args.task_index,
        freeze,
        args.freeze,
        hashes,
        args.bundle_dir,
        stage1_bundle,
        args.release_manifest,
        args.matched_population,
        lr_c_freeze,
        args.lr_c_freeze,
    )
    print(json.dumps({"status": "valid_sensitivity_bundle", "identity_sha256": result["identity_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
