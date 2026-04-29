from __future__ import annotations

import os
import platform
import socket
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from statistics import mean
from typing import Any

from ..run_context import RunContext
from .io_utils import flatten_summary_row, load_csv_rows, load_first_csv_row, load_mapping_artifact

SUMMARY_SECTION_ORDER: tuple[str, ...] = (
    "config",
    "stages",
    "splits",
    "generation",
    "integrity",
    "detector",
    "single_judge",
    "pairwise",
    "pairwise_reliability",
    "pairwise_control",
    "runtime",
    "aggregate",
)

PRIMARY_METRICS_COLUMNS: tuple[str, ...] = (
    "run_id",
    "generator_backend",
    "judge_backend",
    "prompt_language",
    "default_f1",
    "fewshot_f1",
    "pairwise_H",
    "pairwise_W",
    "pairwise_T",
    "ai_prob_gen",
    "ai_prob_human",
    "judge_f1",
    "judge_ece",
    "detector_xlmr_f1",
    "detector_tfidf_word_f1",
    "detector_tfidf_char_f1",
    "detector_length_only_f1",
    "detector_xlmr_accuracy",
    "detector_tfidf_word_accuracy",
    "detector_tfidf_char_accuracy",
    "detector_length_only_accuracy",
    "detector_xlmr_roc_auc",
    "detector_tfidf_word_roc_auc",
    "detector_tfidf_char_roc_auc",
    "detector_length_only_roc_auc",
)

SPLIT_SUMMARY_FIELDS: tuple[str, ...] = (
    "total_human_rows_loaded",
    "total_human_rows_normalized",
    "dropped_row_count",
    "exemplar_count",
    "train_count",
    "test_count",
    "unassigned_count",
    "language",
    "domain",
    "manifest_path",
    "human_dataset_path",
)

GENERATION_SUMMARY_FIELDS: tuple[str, ...] = (
    "generator_backend",
    "generation_mode",
    "prompt_name",
    "prompt_version",
    "num_exemplars",
    "train_target_count",
    "test_target_count",
    "train_raw_count",
    "train_clean_count",
    "test_raw_count",
    "test_clean_count",
    "train_parse_success_rate",
    "test_parse_success_rate",
    "prompt_config_path",
    "prompt_generation_params",
    "split_artifacts",
    "generation_artifacts",
)

INTEGRITY_METRIC_SUFFIXES: tuple[str, ...] = (
    "has_required_fields_count",
    "has_required_fields_rate",
    "usable_count",
    "usable_rate",
    "blank_count",
    "blank_rate",
    "dup_exact_within_split_count",
    "dup_exact_within_split_rate",
    "dup_exact_global_count",
    "dup_exact_global_rate",
    "matches_exemplar_exact_count",
    "matches_human_train_exact_count",
    "matches_human_test_exact_count",
    "matches_any_human_exact_count",
    "language_check_pass_count",
    "language_check_pass_rate",
)

SINGLE_JUDGE_SUMMARY_FIELDS: tuple[str, ...] = (
    "judge_backend",
    "judge_prompt_name",
    "judge_prompt_version",
    "judge_test_row_count",
    "judge_human_test_count",
    "judge_generated_test_count",
    "judge_parse_success_count",
    "judge_parse_success_rate",
    "judge_scored_row_count",
    "judge_dropped_parse_failure_count",
    "judge_threshold_used",
    "judge_auroc",
    "judge_auroc_note",
    "judge_accuracy",
    "judge_precision",
    "judge_recall",
    "judge_f1",
    "judge_brier_score",
    "judge_ece",
    "judge_metrics_note",
    "ai_prob_gen",
    "ai_prob_human",
)

PAIRWISE_SUMMARY_FIELDS: tuple[str, ...] = (
    "judge_backend",
    "judge_prompt_name",
    "judge_prompt_version",
    "pairwise_W",
    "pairwise_T",
    "pairwise_H",
    "primary_raw_row_count",
    "primary_logical_comparison_count",
    "primary_valid_comparison_count",
    "primary_parse_success_count",
    "primary_parse_success_rate",
    "primary_swap_consistency_eligible_count",
    "primary_swap_consistency_consistent_count",
    "primary_swap_consistency_rate",
    "primary_generated_win_count",
    "primary_human_win_count",
    "primary_tie_count",
    "primary_tie_rate",
)

PAIRWISE_SWAP_CONSISTENCY_FIELDS: tuple[str, ...] = (
    "logical_comparison_count",
    "eligible_logical_comparison_count",
    "consistent_logical_comparison_count",
    "inconsistent_logical_comparison_count",
    "swap_consistency_rate",
)

POSITION_BIAS_FIELDS: tuple[str, ...] = (
    "parseable_raw_row_count",
    "decisive_raw_row_count",
    "left_choice_count",
    "right_choice_count",
    "tie_choice_count",
    "left_choice_rate_among_parseable",
    "right_choice_rate_among_parseable",
    "left_choice_rate_among_decisive",
    "right_choice_rate_among_decisive",
)

TEST_RETEST_FIELDS: tuple[str, ...] = (
    "requested_fraction",
    "selected_logical_comparison_count",
    "compared_logical_comparison_count",
    "agreement_count",
    "disagreement_count",
    "agreement_rate",
    "initial_invalid_or_missing_count",
    "retest_invalid_or_missing_count",
)

TIE_RATE_FIELDS: tuple[str, ...] = (
    "valid_logical_comparison_count",
    "tie_count",
    "tie_rate",
)

CLUSTER_AWARE_FIELDS: tuple[str, ...] = (
    "cluster_unit",
    "cluster_count",
    "valid_cluster_count",
    "clusters_without_valid_comparisons_count",
    "total_valid_logical_comparison_count",
    "min_valid_comparisons_per_cluster",
    "mean_valid_comparisons_per_cluster",
    "max_valid_comparisons_per_cluster",
    "cluster_level_mean_W",
    "cluster_level_mean_T",
    "cluster_level_mean_H",
)

PAIRWISE_CONTROL_FIELDS: tuple[str, ...] = (
    "pair_family",
    "unit_definitions",
    "raw_row_count",
    "logical_comparison_count",
    "valid_logical_comparison_count",
    "parse_success_count",
    "parse_success_rate",
    "swap_consistency_eligible_count",
    "swap_consistency_consistent_count",
    "swap_consistency_rate",
    "tie_count",
    "tie_rate",
    "first_review_win_count",
    "second_review_win_count",
    "position_bias_summary",
)

DETECTOR_BACKEND_PREFIXES: dict[str, str] = {
    "xlmr": "detector_xlmr",
    "tfidf_lr_word": "detector_tfidf_word",
    "tfidf_lr_char": "detector_tfidf_char",
    "length_only_lr": "detector_length_only",
}


@dataclass(frozen=True, slots=True)
class AggregateSummaryResult:
    summary: dict[str, Any]
    run_summary_fieldnames: tuple[str, ...]
    run_summary_row: dict[str, Any]
    primary_metrics_fieldnames: tuple[str, ...]
    primary_metrics_row: dict[str, Any]
    selected_detector_source: str | None
    selected_detector_f1: Any | None
    selected_detector_metrics: dict[str, Any] | None


def build_aggregate_summary(context: RunContext) -> AggregateSummaryResult:
    artifacts = context.artifacts
    config_payload = _load_required_mapping(artifacts.resolved_config)

    generation_payload = load_mapping_artifact(artifacts.generation_summary)
    integrity_payload = load_mapping_artifact(artifacts.integrity_summary)
    split_payload = load_mapping_artifact(artifacts.split_summary)
    detector_payload = load_mapping_artifact(artifacts.detector_metrics)
    backend_detector_payloads = _load_backend_detector_payloads(artifacts, detector_payload)
    single_judge_metrics_payload = load_mapping_artifact(artifacts.single_judge_metrics)
    single_judge_prediction_rows = load_csv_rows(artifacts.single_judge_predictions)
    pairwise_primary_payload = load_mapping_artifact(artifacts.pairwise_primary_metrics)
    pairwise_reliability_payload = load_mapping_artifact(artifacts.pairwise_reliability)
    pairwise_control_payload = load_mapping_artifact(artifacts.pairwise_control_metrics)
    single_judge_first_row = load_first_csv_row(artifacts.single_judge_predictions)
    pairwise_first_row = load_first_csv_row(artifacts.pairwise_raw_decisions)

    generation_meta = _build_generation_metadata(generation_payload)
    single_judge_meta = _build_single_judge_metadata(single_judge_first_row)
    pairwise_meta = _build_pairwise_metadata(pairwise_first_row)

    config_section = _build_config_section(
        config_payload=config_payload,
        artifacts=artifacts,
        generation_meta=generation_meta,
        single_judge_meta=single_judge_meta,
        pairwise_meta=pairwise_meta,
    )
    stages_section = _build_stages_section(context, artifacts)
    splits_section = _build_splits_section(artifacts, split_payload)
    generation_section = _build_generation_section(artifacts, generation_payload)
    integrity_section = _build_integrity_section(artifacts, integrity_payload)
    detector_section, selected_detector_source, selected_detector_metrics = _build_detector_section(
        artifacts,
        detector_payload,
        backend_detector_payloads,
    )
    single_judge_section, _, _ = _build_single_judge_section(
        artifacts,
        single_judge_metrics_payload,
        single_judge_prediction_rows,
        single_judge_meta,
    )
    pairwise_section = _build_pairwise_section(artifacts, pairwise_primary_payload, pairwise_meta)
    pairwise_reliability_section = _build_pairwise_reliability_section(
        artifacts,
        pairwise_reliability_payload,
    )
    pairwise_control_section = _build_pairwise_control_section(
        artifacts,
        pairwise_control_payload,
    )
    runtime_section = _build_runtime_section()

    aggregate_section = {
        "present": True,
        "status": "complete",
        "run_summary_yaml_path": str(artifacts.run_summary),
        "run_summary_json_path": str(artifacts.run_summary_json),
        "run_summary_row_path": str(artifacts.run_summary_row),
        "primary_metrics_row_path": str(artifacts.primary_metrics_row),
        "selected_detector_source": selected_detector_source,
        "selected_detector_f1": selected_detector_metrics.get("f1") if selected_detector_metrics else None,
    }

    summary = {
        "config": config_section,
        "stages": stages_section,
        "splits": splits_section,
        "generation": generation_section,
        "integrity": integrity_section,
        "detector": detector_section,
        "single_judge": single_judge_section,
        "pairwise": pairwise_section,
        "pairwise_reliability": pairwise_reliability_section,
        "pairwise_control": pairwise_control_section,
        "runtime": runtime_section,
        "aggregate": aggregate_section,
    }

    run_summary_fieldnames, run_summary_row = flatten_summary_row(summary, section_order=SUMMARY_SECTION_ORDER)
    primary_metrics_row = _build_primary_metrics_row(summary)

    return AggregateSummaryResult(
        summary=summary,
        run_summary_fieldnames=run_summary_fieldnames,
        run_summary_row=run_summary_row,
        primary_metrics_fieldnames=PRIMARY_METRICS_COLUMNS,
        primary_metrics_row=primary_metrics_row,
        selected_detector_source=selected_detector_source,
        selected_detector_f1=selected_detector_metrics.get("f1") if selected_detector_metrics else None,
        selected_detector_metrics=selected_detector_metrics,
    )


def _load_required_mapping(path: Path) -> dict[str, Any]:
    payload = load_mapping_artifact(path)
    if payload is None:
        raise FileNotFoundError(f"missing required aggregate artifact: {path}")
    return payload


def _build_config_section(
    *,
    config_payload: dict[str, Any],
    artifacts,
    generation_meta: dict[str, str | None],
    single_judge_meta: dict[str, str | None],
    pairwise_meta: dict[str, str | None],
) -> dict[str, Any]:
    section = dict(config_payload)
    section["resolved_config_path"] = str(artifacts.resolved_config)
    section["cli_command_path"] = str(artifacts.cli_command)
    section["prompt_language"] = _infer_prompt_language(
        fallback=str(config_payload.get("language") or ""),
        *(
            generation_meta.get("prompt_name"),
            generation_meta.get("prompt_version"),
            single_judge_meta.get("judge_prompt_name"),
            single_judge_meta.get("judge_prompt_version"),
            pairwise_meta.get("judge_prompt_name"),
            pairwise_meta.get("judge_prompt_version"),
        ),
    )
    section["generation_prompt_name"] = generation_meta.get("prompt_name")
    section["generation_prompt_version"] = generation_meta.get("prompt_version")
    section["single_judge_prompt_name"] = single_judge_meta.get("judge_prompt_name")
    section["single_judge_prompt_version"] = single_judge_meta.get("judge_prompt_version")
    section["pairwise_prompt_name"] = pairwise_meta.get("judge_prompt_name")
    section["pairwise_prompt_version"] = pairwise_meta.get("judge_prompt_version")
    return section


def _build_stages_section(context: RunContext, artifacts) -> dict[str, Any]:
    return {
        "load_and_split": _build_stage_presence(
            context,
            stage_status_name="load_and_split",
            required_paths=(
                artifacts.exemplar_split,
                artifacts.train_split,
                artifacts.test_split,
                artifacts.split_summary,
            ),
        ),
        "generation": _build_stage_presence(
            context,
            stage_status_name="generate",
            required_paths=(
                artifacts.generated_train_raw,
                artifacts.generated_train_clean,
                artifacts.generated_test_raw,
                artifacts.generated_test_clean,
                artifacts.generation_summary,
            ),
        ),
        "integrity": _build_stage_presence(
            context,
            stage_status_name="integrity",
            required_paths=(
                artifacts.generated_train_flags,
                artifacts.generated_test_flags,
                artifacts.integrity_summary,
            ),
        ),
        "sanity": _build_stage_presence(
            context,
            stage_status_name="sanity",
            required_paths=(
                artifacts.sanity_summary_json,
                artifacts.sanity_summary_md,
                artifacts.sanity_word_count_summary,
            ),
        ),
        "eval_inputs": _build_stage_presence(
            context,
            stage_status_name="build_eval_inputs",
            required_paths=(
                artifacts.detector_train,
                artifacts.detector_test,
                artifacts.single_judge_test,
                artifacts.pairwise_test_pairs,
                artifacts.pairwise_control_real_vs_real,
                artifacts.pairwise_control_generated_vs_generated,
            ),
        ),
        "detector": _build_stage_presence(
            context,
            stage_status_name="detector",
            required_paths=(
                artifacts.detector_predictions,
                artifacts.detector_metrics,
            ),
        ),
        "single_judge": _build_stage_presence(
            context,
            stage_status_name="single_judge",
            required_paths=(
                artifacts.single_judge_predictions,
                artifacts.single_judge_metrics,
            ),
        ),
        "pairwise": _build_stage_presence(
            context,
            stage_status_name="pairwise",
            required_paths=(
                artifacts.pairwise_raw_decisions,
                artifacts.pairwise_normalized_decisions,
                artifacts.pairwise_primary_metrics,
                artifacts.pairwise_reliability,
                artifacts.pairwise_control_metrics,
            ),
        ),
        "aggregate": {
            "present": True,
            "status": "complete",
        },
    }


def _build_stage_presence(
    context: RunContext,
    *,
    stage_status_name: str,
    required_paths: tuple[Path, ...],
) -> dict[str, Any]:
    status = context.stage_status(stage_status_name)
    any_present = any(path.exists() for path in required_paths)
    all_present = all(path.exists() for path in required_paths)

    if status == "skipped":
        return {"present": False, "status": "skipped"}
    if all_present:
        return {"present": True, "status": "complete"}
    if any_present:
        return {"present": True, "status": "partial"}
    return {"present": False, "status": status or "absent"}


def _build_splits_section(artifacts, payload: dict[str, Any] | None) -> dict[str, Any]:
    section = _build_section_with_template(
        present=payload is not None,
        summary_path=artifacts.split_summary,
        payload=payload,
        field_order=SPLIT_SUMMARY_FIELDS,
    )
    return section


def _build_generation_section(artifacts, payload: dict[str, Any] | None) -> dict[str, Any]:
    section = _build_section_with_template(
        present=payload is not None,
        summary_path=artifacts.generation_summary,
        payload=payload,
        field_order=GENERATION_SUMMARY_FIELDS,
    )
    section["split_artifacts"] = _template_nested_mapping(
        payload.get("split_artifacts") if payload else None,
        ("exemplar", "train", "test"),
    )
    section["generation_artifacts"] = _template_nested_mapping(
        payload.get("generation_artifacts") if payload else None,
        ("train_raw", "train_clean", "test_raw", "test_clean"),
    )
    section["prompt_generation_params"] = _template_nested_mapping(
        payload.get("prompt_generation_params") if payload else None,
        ("temperature", "top_p", "max_new_tokens"),
    )
    return section


def _build_integrity_section(artifacts, payload: dict[str, Any] | None) -> dict[str, Any]:
    base = {
        "language": None,
        "domain": None,
        "train_row_count": None,
        "test_row_count": None,
    }
    for split_prefix in ("train", "test"):
        for suffix in INTEGRITY_METRIC_SUFFIXES:
            base[f"{split_prefix}_{suffix}"] = None

    if payload is not None:
        for key in base:
            if key in payload:
                base[key] = payload.get(key)

    base["present"] = payload is not None
    base["status"] = "complete" if payload is not None else "absent"
    base["summary_path"] = str(artifacts.integrity_summary)
    base["generation_artifacts"] = _template_nested_mapping(
        payload.get("generation_artifacts") if payload else None,
        ("generated_train_clean", "generated_test_clean"),
    )
    base["split_artifacts"] = _template_nested_mapping(
        payload.get("split_artifacts") if payload else None,
        ("exemplar", "train", "test", "split_summary"),
    )
    return base


def _build_detector_section(
    artifacts,
    payload: dict[str, Any] | None,
    backend_payloads: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], str | None, dict[str, Any] | None]:
    default_payload = _extract_detector_variant_payload(payload, "default")
    fewshot_payload = _extract_detector_variant_payload(payload, "fewshot")
    selected_source, selected_metrics = _select_detector_metrics(default_payload, fewshot_payload)

    section = {
        "present": payload is not None,
        "status": "complete" if payload is not None else "absent",
        "summary_path": str(artifacts.detector_metrics),
        "model_name_or_path": None,
        "selected_source": selected_source,
        "selected_test_row_count": None,
        "selected_human_test_count": None,
        "selected_generated_test_count": None,
        "selected_accuracy": None,
        "selected_precision": None,
        "selected_recall": None,
        "selected_f1": None,
        "selected_auroc": None,
        "selected_auroc_note": None,
        "selected_metrics_note": None,
        "scoreboard_path": str(artifacts.detector_scoreboard),
    }

    if payload is not None:
        section["model_name_or_path"] = payload.get("model_name_or_path")

    for prefix, variant_payload in (("default", default_payload), ("fewshot", fewshot_payload)):
        section.update(_build_detector_variant_fields(prefix, variant_payload))

    section["backend_metrics"] = {}
    for backend_name, backend_prefix in DETECTOR_BACKEND_PREFIXES.items():
        backend_payload = backend_payloads.get(backend_name)
        section["backend_metrics"][backend_name] = _canonicalize_detector_backend_payload(backend_payload)
        for metric_name in ("f1", "accuracy", "roc_auc"):
            section[f"{backend_prefix}_{metric_name}"] = _detector_metric(backend_payload, metric_name)

    if selected_metrics is not None:
        section["selected_test_row_count"] = selected_metrics.get("test_row_count")
        section["selected_human_test_count"] = selected_metrics.get("human_test_count")
        section["selected_generated_test_count"] = selected_metrics.get("generated_test_count")
        section["selected_accuracy"] = selected_metrics.get("accuracy")
        section["selected_precision"] = selected_metrics.get("precision")
        section["selected_recall"] = selected_metrics.get("recall")
        section["selected_f1"] = selected_metrics.get("f1")
        section["selected_auroc"] = selected_metrics.get("auroc")
        section["selected_auroc_note"] = selected_metrics.get("auroc_note")
        section["selected_metrics_note"] = selected_metrics.get("metrics_note")

    return section, selected_source, selected_metrics


def _load_backend_detector_payloads(artifacts, legacy_payload: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    payloads: dict[str, dict[str, Any]] = {}
    for backend_name in DETECTOR_BACKEND_PREFIXES:
        path = artifacts.detector_dir / backend_name / "metrics.yaml"
        payload = load_mapping_artifact(path)
        if payload is not None:
            payloads[backend_name] = payload
    if legacy_payload is not None:
        backend_name = str(legacy_payload.get("detector_backend") or "")
        if backend_name in DETECTOR_BACKEND_PREFIXES and backend_name not in payloads:
            payloads[backend_name] = legacy_payload
        elif not payloads and backend_name == "":
            payloads["xlmr"] = legacy_payload
    return payloads


def _canonicalize_detector_backend_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "present": payload is not None,
        "detector_backend": payload.get("detector_backend") if payload else None,
        "detector_backend_family": payload.get("detector_backend_family") if payload else None,
        "analyzer": payload.get("analyzer") if payload else None,
        "accuracy": payload.get("accuracy") if payload else None,
        "precision": payload.get("precision") if payload else None,
        "recall": payload.get("recall") if payload else None,
        "f1": payload.get("f1") if payload else None,
        "roc_auc": _detector_metric(payload, "roc_auc"),
        "pr_auc": payload.get("pr_auc") if payload else None,
        "n_train": payload.get("n_train") if payload else None,
        "n_test": payload.get("n_test") if payload else None,
    }


def _detector_metric(payload: dict[str, Any] | None, metric_name: str) -> Any:
    if payload is None:
        return None
    if metric_name == "roc_auc":
        return payload.get("roc_auc", payload.get("auroc"))
    return payload.get(metric_name)


def _build_detector_variant_fields(prefix: str, payload: dict[str, Any] | None) -> dict[str, Any]:
    fields = {
        f"{prefix}_test_row_count": None,
        f"{prefix}_human_test_count": None,
        f"{prefix}_generated_test_count": None,
        f"{prefix}_accuracy": None,
        f"{prefix}_precision": None,
        f"{prefix}_recall": None,
        f"{prefix}_f1": None,
        f"{prefix}_auroc": None,
        f"{prefix}_auroc_note": None,
        f"{prefix}_metrics_note": None,
    }
    if payload is None:
        return fields
    for key in tuple(fields):
        short_key = key[len(prefix) + 1 :]
        if short_key in payload:
            fields[key] = payload.get(short_key)
    return fields


def _build_single_judge_section(
    artifacts,
    payload: dict[str, Any] | None,
    prediction_rows: tuple[dict[str, Any], ...] | None,
    meta: dict[str, str | None],
) -> tuple[dict[str, Any], float | None, float | None]:
    section = {
        "present": payload is not None,
        "status": "complete" if payload is not None else "absent",
        "summary_path": str(artifacts.single_judge_metrics),
        "judge_backend": meta.get("judge_backend"),
        "judge_prompt_name": meta.get("judge_prompt_name"),
        "judge_prompt_version": meta.get("judge_prompt_version"),
        "judge_test_row_count": None,
        "judge_human_test_count": None,
        "judge_generated_test_count": None,
        "judge_parse_success_count": None,
        "judge_parse_success_rate": None,
        "judge_scored_row_count": None,
        "judge_dropped_parse_failure_count": None,
        "judge_threshold_used": None,
        "judge_auroc": None,
        "judge_auroc_note": None,
        "judge_accuracy": None,
        "judge_precision": None,
        "judge_recall": None,
        "judge_f1": None,
        "judge_brier_score": None,
        "judge_ece": None,
        "judge_metrics_note": None,
        "ai_prob_gen": None,
        "ai_prob_human": None,
    }

    if payload is not None:
        section["judge_test_row_count"] = payload.get("test_row_count")
        section["judge_human_test_count"] = payload.get("human_test_count")
        section["judge_generated_test_count"] = payload.get("generated_test_count")
        section["judge_parse_success_count"] = payload.get("parse_success_count")
        section["judge_parse_success_rate"] = payload.get("parse_success_rate")
        section["judge_scored_row_count"] = payload.get("scored_row_count")
        section["judge_dropped_parse_failure_count"] = payload.get("dropped_parse_failure_count")
        section["judge_threshold_used"] = payload.get("threshold_used")
        section["judge_auroc"] = payload.get("auroc")
        section["judge_auroc_note"] = payload.get("auroc_note")
        section["judge_accuracy"] = payload.get("accuracy")
        section["judge_precision"] = payload.get("precision")
        section["judge_recall"] = payload.get("recall")
        section["judge_f1"] = payload.get("f1")
        section["judge_brier_score"] = payload.get("brier_score")
        section["judge_ece"] = payload.get("ece")
        section["judge_metrics_note"] = payload.get("metrics_note")

    if prediction_rows:
        ai_prob_gen, ai_prob_human = _compute_single_judge_group_means(prediction_rows)
    else:
        ai_prob_gen = None
        ai_prob_human = None

    if ai_prob_gen is None and payload is not None:
        ai_prob_gen = payload.get("ai_prob_gen")
    if ai_prob_human is None and payload is not None:
        ai_prob_human = payload.get("ai_prob_human")

    section["ai_prob_gen"] = ai_prob_gen
    section["ai_prob_human"] = ai_prob_human
    return section, ai_prob_gen, ai_prob_human


def _build_pairwise_section(
    artifacts,
    payload: dict[str, Any] | None,
    meta: dict[str, str | None],
) -> dict[str, Any]:
    section = {
        "present": payload is not None,
        "status": "complete" if payload is not None else "absent",
        "summary_path": str(artifacts.pairwise_primary_metrics),
        "judge_backend": meta.get("judge_backend"),
        "judge_prompt_name": meta.get("judge_prompt_name"),
        "judge_prompt_version": meta.get("judge_prompt_version"),
        "pairwise_W": None,
        "pairwise_T": None,
        "pairwise_H": None,
        "primary_raw_row_count": None,
        "primary_logical_comparison_count": None,
        "primary_valid_comparison_count": None,
        "primary_parse_success_count": None,
        "primary_parse_success_rate": None,
        "primary_swap_consistency_eligible_count": None,
        "primary_swap_consistency_consistent_count": None,
        "primary_swap_consistency_rate": None,
        "primary_generated_win_count": None,
        "primary_human_win_count": None,
        "primary_tie_count": None,
        "primary_tie_rate": None,
    }
    if payload is None:
        return section

    section["pairwise_W"] = payload.get("W")
    section["pairwise_T"] = payload.get("T")
    section["pairwise_H"] = payload.get("H")
    section["primary_raw_row_count"] = payload.get("primary_raw_row_count")
    section["primary_logical_comparison_count"] = payload.get("primary_logical_comparison_count")
    section["primary_valid_comparison_count"] = payload.get("primary_valid_comparison_count")
    section["primary_parse_success_count"] = payload.get("primary_parse_success_count")
    section["primary_parse_success_rate"] = payload.get("primary_parse_success_rate")
    section["primary_swap_consistency_eligible_count"] = payload.get("primary_swap_consistency_eligible_count")
    section["primary_swap_consistency_consistent_count"] = payload.get("primary_swap_consistency_consistent_count")
    section["primary_swap_consistency_rate"] = payload.get("primary_swap_consistency_rate")
    section["primary_generated_win_count"] = payload.get("primary_generated_win_count")
    section["primary_human_win_count"] = payload.get("primary_human_win_count")
    section["primary_tie_count"] = payload.get("primary_tie_count")
    section["primary_tie_rate"] = payload.get("primary_tie_rate")
    return section


def _build_pairwise_reliability_section(artifacts, payload: dict[str, Any] | None) -> dict[str, Any]:
    section = {
        "present": payload is not None,
        "status": "complete" if payload is not None else "absent",
        "summary_path": str(artifacts.pairwise_reliability),
        "swap_consistency_rate": None,
        "overall_initial_parseable_raw_row_count": None,
        "overall_initial_left_choice_rate_among_parseable": None,
        "overall_initial_right_choice_rate_among_parseable": None,
        "test_retest_selected_logical_comparison_count": None,
        "test_retest_compared_logical_comparison_count": None,
        "test_retest_agreement_rate": None,
        "primary_tie_rate": None,
        "control_real_vs_real_tie_rate": None,
        "control_generated_vs_generated_tie_rate": None,
        "cluster_aware_primary_cluster_count": None,
        "cluster_aware_primary_valid_cluster_count": None,
        "cluster_aware_primary_cluster_level_mean_H": None,
        "unit_definitions": None,
        "swap_consistency_primary": None,
        "position_bias": None,
        "test_retest": None,
        "tie_rate_reporting": None,
        "cluster_aware_primary": None,
    }
    if payload is None:
        return section

    section["unit_definitions"] = _template_nested_mapping(
        payload.get("unit_definitions"),
        ("raw_row", "logical_comparison", "cluster_unit"),
    )
    section["swap_consistency_primary"] = _template_nested_mapping(
        payload.get("swap_consistency_primary"),
        PAIRWISE_SWAP_CONSISTENCY_FIELDS,
    )
    position_bias_payload = payload.get("position_bias") if isinstance(payload.get("position_bias"), dict) else None
    section["position_bias"] = {
        "overall_initial": _template_nested_mapping(
            position_bias_payload.get("overall_initial") if position_bias_payload else None,
            POSITION_BIAS_FIELDS,
        ),
        "by_family": {
            family_name: _template_nested_mapping(
                (position_bias_payload.get("by_family") or {}).get(family_name)
                if position_bias_payload
                else None,
                POSITION_BIAS_FIELDS,
            )
            for family_name in ("primary", "control_real_vs_real", "control_generated_vs_generated")
        },
    }
    test_retest_payload = payload.get("test_retest") if isinstance(payload.get("test_retest"), dict) else None
    section["test_retest"] = _template_nested_mapping(test_retest_payload, TEST_RETEST_FIELDS)
    tie_rate_payload = payload.get("tie_rate_reporting") if isinstance(payload.get("tie_rate_reporting"), dict) else None
    section["tie_rate_reporting"] = {
        family_name: _template_nested_mapping(
            tie_rate_payload.get(family_name) if tie_rate_payload else None,
            TIE_RATE_FIELDS,
        )
        for family_name in ("primary", "control_real_vs_real", "control_generated_vs_generated")
    }
    section["cluster_aware_primary"] = _template_nested_mapping(
        payload.get("cluster_aware_primary"),
        CLUSTER_AWARE_FIELDS,
    )

    section["swap_consistency_rate"] = _get_nested_value(
        section["swap_consistency_primary"], "swap_consistency_rate"
    )
    section["overall_initial_parseable_raw_row_count"] = _get_nested_value(
        section["position_bias"], "overall_initial", "parseable_raw_row_count"
    )
    section["overall_initial_left_choice_rate_among_parseable"] = _get_nested_value(
        section["position_bias"], "overall_initial", "left_choice_rate_among_parseable"
    )
    section["overall_initial_right_choice_rate_among_parseable"] = _get_nested_value(
        section["position_bias"], "overall_initial", "right_choice_rate_among_parseable"
    )
    section["test_retest_selected_logical_comparison_count"] = _get_nested_value(
        section["test_retest"], "selected_logical_comparison_count"
    )
    section["test_retest_compared_logical_comparison_count"] = _get_nested_value(
        section["test_retest"], "compared_logical_comparison_count"
    )
    section["test_retest_agreement_rate"] = _get_nested_value(section["test_retest"], "agreement_rate")
    section["primary_tie_rate"] = _get_nested_value(section["tie_rate_reporting"], "primary", "tie_rate")
    section["control_real_vs_real_tie_rate"] = _get_nested_value(
        section["tie_rate_reporting"], "control_real_vs_real", "tie_rate"
    )
    section["control_generated_vs_generated_tie_rate"] = _get_nested_value(
        section["tie_rate_reporting"], "control_generated_vs_generated", "tie_rate"
    )
    section["cluster_aware_primary_cluster_count"] = _get_nested_value(
        section["cluster_aware_primary"], "cluster_count"
    )
    section["cluster_aware_primary_valid_cluster_count"] = _get_nested_value(
        section["cluster_aware_primary"], "valid_cluster_count"
    )
    section["cluster_aware_primary_cluster_level_mean_H"] = _get_nested_value(
        section["cluster_aware_primary"], "cluster_level_mean_H"
    )
    return section


def _build_pairwise_control_section(artifacts, payload: dict[str, Any] | None) -> dict[str, Any]:
    section = {
        "present": payload is not None,
        "status": "complete" if payload is not None else "absent",
        "summary_path": str(artifacts.pairwise_control_metrics),
        "unit_definitions": None,
        "control_real_vs_real": None,
        "control_generated_vs_generated": None,
    }
    if payload is None:
        return section

    section["unit_definitions"] = _template_nested_mapping(
        payload.get("unit_definitions"),
        ("raw_row", "logical_comparison"),
    )
    for family_name in ("control_real_vs_real", "control_generated_vs_generated"):
        family_payload = payload.get(family_name) if isinstance(payload.get(family_name), dict) else None
        section[family_name] = _template_nested_mapping(family_payload, PAIRWISE_CONTROL_FIELDS)
        section[family_name]["position_bias_summary"] = _template_nested_mapping(
            family_payload.get("position_bias_summary") if family_payload else None,
            POSITION_BIAS_FIELDS,
        )
    return section


def _build_runtime_section() -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "transformers_version": _package_version("transformers"),
        "torch_version": _package_version("torch"),
        "hostname": _safe_hostname(),
        "conda_env_name": _conda_env_name(),
    }


def _build_primary_metrics_row(summary: dict[str, Any]) -> dict[str, Any]:
    config = summary["config"]
    detector = summary["detector"]
    pairwise = summary["pairwise"]
    single_judge = summary["single_judge"]

    judge_backend = _build_judge_backend_value(
        str(config.get("single_judge_backend") or ""),
        str(config.get("pairwise_judge_backend") or ""),
    )

    return {
        "run_id": config.get("run_id"),
        "generator_backend": config.get("generator_backend"),
        "judge_backend": judge_backend,
        "prompt_language": config.get("prompt_language") or config.get("language"),
        "default_f1": detector.get("default_f1"),
        "fewshot_f1": detector.get("fewshot_f1"),
        "pairwise_H": pairwise.get("pairwise_H"),
        "pairwise_W": pairwise.get("pairwise_W"),
        "pairwise_T": pairwise.get("pairwise_T"),
        "ai_prob_gen": single_judge.get("ai_prob_gen"),
        "ai_prob_human": single_judge.get("ai_prob_human"),
        "judge_f1": single_judge.get("judge_f1"),
        "judge_ece": single_judge.get("judge_ece"),
        "detector_xlmr_f1": detector.get("detector_xlmr_f1"),
        "detector_tfidf_word_f1": detector.get("detector_tfidf_word_f1"),
        "detector_tfidf_char_f1": detector.get("detector_tfidf_char_f1"),
        "detector_length_only_f1": detector.get("detector_length_only_f1"),
        "detector_xlmr_accuracy": detector.get("detector_xlmr_accuracy"),
        "detector_tfidf_word_accuracy": detector.get("detector_tfidf_word_accuracy"),
        "detector_tfidf_char_accuracy": detector.get("detector_tfidf_char_accuracy"),
        "detector_length_only_accuracy": detector.get("detector_length_only_accuracy"),
        "detector_xlmr_roc_auc": detector.get("detector_xlmr_roc_auc"),
        "detector_tfidf_word_roc_auc": detector.get("detector_tfidf_word_roc_auc"),
        "detector_tfidf_char_roc_auc": detector.get("detector_tfidf_char_roc_auc"),
        "detector_length_only_roc_auc": detector.get("detector_length_only_roc_auc"),
    }


def _build_single_judge_metadata(row: dict[str, Any] | None) -> dict[str, str | None]:
    if row is None:
        return {"judge_backend": None, "judge_prompt_name": None, "judge_prompt_version": None}
    return {
        "judge_backend": _optional_string(row.get("judge_backend")),
        "judge_prompt_name": _optional_string(row.get("judge_prompt_name")),
        "judge_prompt_version": _optional_string(row.get("judge_prompt_version")),
    }


def _build_pairwise_metadata(row: dict[str, Any] | None) -> dict[str, str | None]:
    if row is None:
        return {"judge_backend": None, "judge_prompt_name": None, "judge_prompt_version": None}
    return {
        "judge_backend": _optional_string(row.get("judge_backend")),
        "judge_prompt_name": _optional_string(row.get("judge_prompt_name")),
        "judge_prompt_version": _optional_string(row.get("judge_prompt_version")),
    }


def _build_generation_metadata(payload: dict[str, Any] | None) -> dict[str, str | None]:
    if payload is None:
        return {"prompt_name": None, "prompt_version": None}
    return {
        "prompt_name": _optional_string(payload.get("prompt_name")),
        "prompt_version": _optional_string(payload.get("prompt_version")),
    }


def _build_section_with_template(
    *,
    present: bool,
    summary_path: Path,
    payload: dict[str, Any] | None,
    field_order: tuple[str, ...],
) -> dict[str, Any]:
    section = {
        "present": present,
        "status": "complete" if present else "absent",
        "summary_path": str(summary_path),
    }
    for field in field_order:
        section[field] = payload.get(field) if payload is not None else None
    return section


def _template_nested_mapping(payload: dict[str, Any] | None, field_order: tuple[str, ...]) -> dict[str, Any]:
    section = {field: None for field in field_order}
    if payload is None:
        return section
    for field in field_order:
        if field in payload:
            section[field] = payload.get(field)
    return section


def _extract_detector_variant_payload(
    payload: dict[str, Any] | None,
    variant_name: str,
) -> dict[str, Any] | None:
    if payload is None:
        return None
    nested = payload.get(variant_name)
    if isinstance(nested, dict):
        return {str(key): value for key, value in nested.items()}
    prefix = f"{variant_name}_"
    prefixed = {
        str(key)[len(prefix) :]: value
        for key, value in payload.items()
        if isinstance(key, str) and key.startswith(prefix)
    }
    if prefixed:
        return prefixed
    if variant_name == "default":
        return {str(key): value for key, value in payload.items()}
    return None


def _select_detector_metrics(
    default_payload: dict[str, Any] | None,
    fewshot_payload: dict[str, Any] | None,
) -> tuple[str | None, dict[str, Any] | None]:
    fewshot_metrics = _canonicalize_detector_variant(fewshot_payload)
    default_metrics = _canonicalize_detector_variant(default_payload)

    if _has_detector_metrics(fewshot_metrics):
        return "fewshot", fewshot_metrics
    if _has_detector_metrics(default_metrics):
        return "default", default_metrics
    return None, None


def _canonicalize_detector_variant(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if payload is None:
        return None
    canonical = {
        "test_row_count": payload.get("test_row_count"),
        "human_test_count": payload.get("human_test_count"),
        "generated_test_count": payload.get("generated_test_count"),
        "accuracy": payload.get("accuracy"),
        "precision": payload.get("precision"),
        "recall": payload.get("recall"),
        "f1": payload.get("f1"),
        "auroc": payload.get("auroc"),
        "auroc_note": payload.get("auroc_note"),
        "metrics_note": payload.get("metrics_note"),
    }
    if all(value is None for value in canonical.values()):
        return None
    return canonical


def _has_detector_metrics(payload: dict[str, Any] | None) -> bool:
    if payload is None:
        return False
    return any(value is not None for value in payload.values())


def _compute_single_judge_group_means(rows: tuple[dict[str, Any], ...]) -> tuple[float | None, float | None]:
    generated_probs: list[float] = []
    human_probs: list[float] = []
    for row in rows:
        if not _bool_from_csv(row.get("parse_success"), default=False):
            continue
        probability = _coerce_probability(row.get("prob_generated"))
        if probability is None:
            continue
        label = _optional_string(row.get("label"))
        if label == "generated":
            generated_probs.append(probability)
        elif label == "human":
            human_probs.append(probability)

    return (
        mean(generated_probs) if generated_probs else None,
        mean(human_probs) if human_probs else None,
    )


def _build_judge_backend_value(single_backend: str, pairwise_backend: str) -> str | None:
    if not single_backend and not pairwise_backend:
        return None
    if single_backend == pairwise_backend:
        return single_backend
    if not single_backend:
        return pairwise_backend
    if not pairwise_backend:
        return single_backend
    return f"{single_backend}|{pairwise_backend}"


def _infer_prompt_language(*candidates: str | None, fallback: str) -> str:
    joined = " ".join(value for value in candidates if value).casefold()
    if "nepali" in joined or "nepal" in joined:
        return "nepali"
    if "english" in joined or "maideup" in joined:
        return "english"
    return fallback


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _coerce_probability(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bool_from_csv(value: Any, *, default: bool) -> bool:
    text = _optional_string(value)
    if text is None:
        return default
    lowered = text.casefold()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    return default


def _get_nested_value(mapping: dict[str, Any] | None, *path: str) -> Any:
    current: Any = mapping
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _package_version(package_name: str) -> str | None:
    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return None
    except Exception:  # pragma: no cover - defensive fallback.
        return None


def _safe_hostname() -> str | None:
    try:
        return socket.gethostname()
    except Exception:  # pragma: no cover - defensive fallback.
        return None


def _conda_env_name() -> str | None:
    value = os.environ.get("CONDA_DEFAULT_ENV")
    if value:
        return value
    prefix = os.environ.get("CONDA_PREFIX")
    if not prefix:
        return None
    return Path(prefix).name or None
