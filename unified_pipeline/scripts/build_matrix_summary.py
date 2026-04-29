#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.aggregate.io_utils import (  # noqa: E402
    load_csv_rows,
    load_first_csv_row,
    load_mapping_artifact,
    write_csv_file,
)


MISSING = "MISSING"

DEFAULT_RULES: dict[str, float] = {
    "catastrophic_dup_exact_global_rate_gte": 0.95,
    "catastrophic_unique_count_lte": 2,
    "warning_dup_exact_global_rate_gte": 0.10,
    "blank_rate_fail_gte": 0.05,
    "blank_rate_warning_gte": 0.01,
    "min_usable_rate_for_pass": 0.99,
    "min_usable_rate_for_warning": 0.95,
    "min_language_check_pass_rate_for_pass": 0.99,
    "min_language_check_pass_rate_for_warning": 0.95,
    "single_judge_midpoint_low": 0.45,
    "single_judge_midpoint_high": 0.55,
    "single_judge_low_std_lte": 0.05,
}

FULL_RUN_FIELDNAMES: tuple[str, ...] = (
    "condition_group",
    "matrix_root",
    "run_id",
    "run_root",
    "generator_backend",
    "judge_backend",
    "prompt_language",
    "prompt_style",
    "split",
    "result_type",
    "pipeline_status",
    "stage_generate_done",
    "stage_integrity_done",
    "stage_detector_done",
    "stage_single_judge_done",
    "stage_pairwise_done",
    "stage_aggregate_done",
    "usable_rate",
    "blank_rate",
    "blank_count",
    "dup_exact_rate",
    "dup_exact_global_rate",
    "unique_count",
    "language_check_pass_rate",
    "latin_contamination_count",
    "parse_failure_count",
    "detector_accuracy",
    "detector_precision",
    "detector_recall",
    "detector_f1",
    "detector_auc",
    "detector_xlmr_accuracy",
    "detector_xlmr_f1",
    "detector_xlmr_roc_auc",
    "detector_tfidf_word_accuracy",
    "detector_tfidf_word_f1",
    "detector_tfidf_word_roc_auc",
    "detector_tfidf_char_accuracy",
    "detector_tfidf_char_f1",
    "detector_tfidf_char_roc_auc",
    "detector_length_only_accuracy",
    "detector_length_only_f1",
    "detector_length_only_roc_auc",
    "sanity_status",
    "sanity_warning_count",
    "sanity_non_blocking",
    "sanity_test_ai_length_within_target_rate",
    "single_judge_mean",
    "single_judge_std",
    "pairwise_h",
    "pairwise_win_rate",
    "pairwise_tie_rate",
    "integrity_status",
    "scientific_usability",
    "warning_flags",
    "primary_red_flag",
    "notes",
    "primary_metrics_path",
    "run_summary_json_path",
)

CONDITION_SUMMARY_FIELDNAMES: tuple[str, ...] = (
    "condition_group",
    "discovered_run_count",
    "judged_run_count",
    "usable_run_count",
    "caution_run_count",
    "unusable_run_count",
    "overall_condition_usability",
    "main_warning",
    "best_generator_backend_by_integrity",
    "notes",
)

FLAG_PRIORITY: tuple[str, ...] = (
    "catastrophic_duplication",
    "blank_or_unusable_rows",
    "language_check_warning",
    "latin_script_contamination",
    "high_duplication",
    "single_judge_midpoint_collapse",
    "prep_only_result",
)

EMPTY_ALLOWED_FIELDS = {"warning_flags", "primary_red_flag", "notes"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_matrix_summary.py",
        description="Post-hoc reducer for unified pipeline matrix roots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--matrix-root",
        dest="matrix_roots",
        action="append",
        type=Path,
        required=True,
        help="Matrix root to scan recursively for concrete run roots.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where the four matrix summary artifacts will be written.",
    )
    parser.add_argument(
        "--rules-config",
        type=Path,
        required=True,
        help="JSON file containing health-label threshold rules.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print discovery and write progress.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    rules = load_rules_config(args.rules_config)
    discovered = discover_run_roots(args.matrix_roots)

    if args.verbose:
        print(f"[matrix-summary] discovered {len(discovered)} concrete run roots")

    inventory_rows = [
        build_inventory_row(matrix_root=matrix_root, run_root=run_root, rules=rules, verbose=args.verbose)
        for matrix_root, run_root in discovered
    ]
    judged_rows = [row for row in inventory_rows if row["result_type"] == "judged"]
    condition_rows = build_condition_summary_rows(inventory_rows)
    executive_summary = build_executive_summary(inventory_rows, condition_rows)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    full_run_inventory_path = output_dir / "full_run_inventory.csv"
    judged_scoreboard_path = output_dir / "judged_scoreboard.csv"
    condition_summary_path = output_dir / "condition_summary.csv"
    executive_summary_path = output_dir / "executive_summary.md"

    write_csv_file(full_run_inventory_path, fieldnames=FULL_RUN_FIELDNAMES, rows=finalize_rows(inventory_rows, FULL_RUN_FIELDNAMES))
    write_csv_file(judged_scoreboard_path, fieldnames=FULL_RUN_FIELDNAMES, rows=finalize_rows(judged_rows, FULL_RUN_FIELDNAMES))
    write_csv_file(
        condition_summary_path,
        fieldnames=CONDITION_SUMMARY_FIELDNAMES,
        rows=finalize_rows(condition_rows, CONDITION_SUMMARY_FIELDNAMES),
    )
    executive_summary_path.write_text(executive_summary, encoding="utf-8")

    if args.verbose:
        print(f"[matrix-summary] wrote {full_run_inventory_path}")
        print(f"[matrix-summary] wrote {judged_scoreboard_path}")
        print(f"[matrix-summary] wrote {condition_summary_path}")
        print(f"[matrix-summary] wrote {executive_summary_path}")

    return 0


def load_rules_config(path: Path) -> dict[str, float]:
    payload = load_mapping_artifact(path)
    if payload is None:
        raise FileNotFoundError(f"missing rules config: {path}")

    rules = dict(DEFAULT_RULES)
    for key, default_value in DEFAULT_RULES.items():
        raw_value = payload.get(key, default_value)
        parsed_value = parse_float(raw_value)
        if parsed_value is None:
            raise ValueError(f"invalid numeric rule for {key}: {raw_value!r}")
        rules[key] = parsed_value
    return rules


def discover_run_roots(matrix_roots: Iterable[Path]) -> list[tuple[Path, Path]]:
    discovered: dict[tuple[str, str], tuple[Path, Path]] = {}
    for raw_matrix_root in matrix_roots:
        matrix_root = raw_matrix_root.resolve()
        if not matrix_root.exists():
            raise FileNotFoundError(f"matrix root does not exist: {matrix_root}")
        for resolved_config in sorted(matrix_root.rglob("config/resolved_config.yaml")):
            run_root = resolved_config.parent.parent.resolve()
            discovered[(str(matrix_root), str(run_root))] = (matrix_root, run_root)
    return [discovered[key] for key in sorted(discovered)]


def build_inventory_row(*, matrix_root: Path, run_root: Path, rules: Mapping[str, float], verbose: bool) -> dict[str, Any]:
    if verbose:
        print(f"[matrix-summary] scanning {run_root}")

    config_path = run_root / "config" / "resolved_config.yaml"
    generation_summary_path = run_root / "generation" / "generation_summary.yaml"
    integrity_summary_path = run_root / "integrity" / "integrity_summary.yaml"
    detector_metrics_path = run_root / "detector" / "metrics.yaml"
    sanity_summary_path = run_root / "analysis" / "sanity_v2" / "sanity_summary.json"
    single_judge_metrics_path = run_root / "single_judge" / "metrics.yaml"
    single_judge_predictions_path = run_root / "single_judge" / "predictions.csv"
    pairwise_primary_metrics_path = run_root / "pairwise" / "primary_metrics.yaml"
    generated_test_clean_path = run_root / "generation" / "generated_test_clean.csv"
    generated_test_flags_path = run_root / "integrity" / "generated_test_flags.csv"
    primary_metrics_path = run_root / "aggregate" / "primary_metrics_row.csv"
    run_summary_json_path = run_root / "aggregate" / "run_summary.json"

    config_payload = load_mapping_artifact(config_path) or {}
    generation_summary = load_mapping_artifact(generation_summary_path) or {}
    integrity_summary = load_mapping_artifact(integrity_summary_path) or {}
    detector_metrics = load_mapping_artifact(detector_metrics_path) or {}
    backend_detector_metrics = load_backend_detector_metrics(run_root, detector_metrics)
    sanity_summary = load_mapping_artifact(sanity_summary_path) or {}
    single_judge_metrics = load_mapping_artifact(single_judge_metrics_path) or {}
    pairwise_primary_metrics = load_mapping_artifact(pairwise_primary_metrics_path) or {}
    primary_metrics_row = load_first_csv_row(primary_metrics_path) or {}
    run_summary = load_mapping_artifact(run_summary_json_path) or {}
    generated_test_rows = load_csv_rows(generated_test_clean_path) or ()
    generated_test_flag_rows = load_csv_rows(generated_test_flags_path) or ()
    single_judge_prediction_rows = load_csv_rows(single_judge_predictions_path) or ()

    stage_generate_done = stage_done(
        run_root=run_root,
        stage_status_name="generate",
        required_paths=(generated_test_clean_path, generation_summary_path),
    )
    stage_integrity_done = stage_done(
        run_root=run_root,
        stage_status_name="integrity",
        required_paths=(generated_test_flags_path, integrity_summary_path),
    )
    stage_detector_done = stage_done(
        run_root=run_root,
        stage_status_name="detector",
        required_paths=(detector_metrics_path,),
    )
    stage_single_judge_done = stage_done(
        run_root=run_root,
        stage_status_name="single_judge",
        required_paths=(single_judge_metrics_path, single_judge_predictions_path),
    )
    stage_pairwise_done = stage_done(
        run_root=run_root,
        stage_status_name="pairwise",
        required_paths=(pairwise_primary_metrics_path,),
    )
    stage_aggregate_done = primary_metrics_path.exists() or run_summary_json_path.exists()

    result_type = "judged" if stage_single_judge_done and stage_pairwise_done else "prep_only"
    pipeline_status = derive_pipeline_status(
        stage_generate_done=stage_generate_done,
        stage_integrity_done=stage_integrity_done,
        stage_detector_done=stage_detector_done,
        stage_single_judge_done=stage_single_judge_done,
        stage_pairwise_done=stage_pairwise_done,
        stage_aggregate_done=stage_aggregate_done,
    )

    prompt_style = infer_prompt_style(config_payload, run_summary, generation_summary)
    split = infer_split(config_payload, run_summary, generation_summary, prompt_style)

    usable_rate = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "integrity", "test_usable_rate"),
            integrity_summary.get("test_usable_rate"),
        ),
    )
    blank_rate = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "integrity", "test_blank_rate"),
            integrity_summary.get("test_blank_rate"),
        ),
    )
    blank_count = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "integrity", "test_blank_count"),
            integrity_summary.get("test_blank_count"),
        ),
        parse_as_int=True,
    )
    dup_exact_rate = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "integrity", "test_dup_exact_within_split_rate"),
            integrity_summary.get("test_dup_exact_within_split_rate"),
        ),
    )
    dup_exact_global_rate = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "integrity", "test_dup_exact_global_rate"),
            integrity_summary.get("test_dup_exact_global_rate"),
        ),
    )
    language_check_pass_rate = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "integrity", "test_language_check_pass_rate"),
            integrity_summary.get("test_language_check_pass_rate"),
        ),
    )

    unique_count = compute_unique_count(generated_test_rows)
    latin_contamination_count = compute_true_count(generated_test_flag_rows, "unexpected_script_present")
    parse_failure_count = compute_parse_failure_count(
        generated_test_rows=generated_test_rows,
        generation_summary=generation_summary,
        run_summary=run_summary,
    )

    detector_accuracy = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "detector", "selected_accuracy"),
            detector_metrics.get("accuracy"),
        ),
    )
    detector_precision = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "detector", "selected_precision"),
            detector_metrics.get("precision"),
        ),
    )
    detector_recall = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "detector", "selected_recall"),
            detector_metrics.get("recall"),
        ),
    )
    detector_f1 = first_number(
        primary_value=primary_metrics_row.get("default_f1"),
        fallback_values=(
            nested_get(run_summary, "detector", "selected_f1"),
            detector_metrics.get("f1"),
        ),
    )
    detector_auc = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "detector", "selected_auroc"),
            detector_metrics.get("auroc"),
        ),
    )
    detector_backend_values = {
        backend_name: {
            "accuracy": first_number(
                primary_value=nested_get(run_summary, "detector", f"{prefix}_accuracy"),
                fallback_values=(payload.get("accuracy"),),
            ),
            "f1": first_number(
                primary_value=nested_get(run_summary, "detector", f"{prefix}_f1"),
                fallback_values=(payload.get("f1"),),
            ),
            "roc_auc": first_number(
                primary_value=nested_get(run_summary, "detector", f"{prefix}_roc_auc"),
                fallback_values=(payload.get("roc_auc"), payload.get("auroc")),
            ),
        }
        for backend_name, prefix, payload in (
            ("xlmr", "detector_xlmr", backend_detector_metrics.get("xlmr", {})),
            ("tfidf_word", "detector_tfidf_word", backend_detector_metrics.get("tfidf_lr_word", {})),
            ("tfidf_char", "detector_tfidf_char", backend_detector_metrics.get("tfidf_lr_char", {})),
            ("length_only", "detector_length_only", backend_detector_metrics.get("length_only_lr", {})),
        )
    }
    sanity_status = pick_first_nonempty(sanity_summary.get("status"))
    sanity_warning_count = len(sanity_summary.get("warnings") or ()) if sanity_summary else MISSING
    sanity_non_blocking = sanity_summary.get("non_blocking", MISSING) if sanity_summary else MISSING
    sanity_test_ai_length_within_target_rate = extract_sanity_word_count_value(
        sanity_summary,
        split="test",
        source_type="ai_generated",
        field="length_within_target_range_rate",
    )

    single_judge_mean, single_judge_std = compute_single_judge_stats(single_judge_prediction_rows)

    pairwise_h = first_number(
        primary_value=primary_metrics_row.get("pairwise_H"),
        fallback_values=(
            nested_get(run_summary, "pairwise", "pairwise_H"),
            pairwise_primary_metrics.get("H"),
        ),
    )
    pairwise_win_rate = first_number(
        primary_value=primary_metrics_row.get("pairwise_W"),
        fallback_values=(
            nested_get(run_summary, "pairwise", "pairwise_W"),
            pairwise_primary_metrics.get("W"),
        ),
    )
    pairwise_tie_rate = first_number(
        primary_value=primary_metrics_row.get("pairwise_T"),
        fallback_values=(
            nested_get(run_summary, "pairwise", "pairwise_T"),
            pairwise_primary_metrics.get("T"),
        ),
    )

    integrity_status, scientific_usability, warning_flags = derive_health_semantics(
        result_type=result_type,
        usable_rate=usable_rate,
        blank_rate=blank_rate,
        dup_exact_global_rate=dup_exact_global_rate,
        unique_count=unique_count,
        language_check_pass_rate=language_check_pass_rate,
        latin_contamination_count=latin_contamination_count,
        single_judge_mean=single_judge_mean,
        single_judge_std=single_judge_std,
        rules=rules,
    )

    notes = build_row_notes(
        result_type=result_type,
        config_payload=config_payload,
        missing_metric_fields=missing_metric_fields(
            detector_accuracy=detector_accuracy,
            detector_precision=detector_precision,
            detector_recall=detector_recall,
            detector_f1=detector_f1,
            detector_auc=detector_auc,
            single_judge_mean=single_judge_mean,
            single_judge_std=single_judge_std,
            pairwise_h=pairwise_h,
            pairwise_win_rate=pairwise_win_rate,
            pairwise_tie_rate=pairwise_tie_rate,
        ),
    )

    condition_group = normalize_condition_group(matrix_root)
    prompt_language = pick_first_nonempty(
        primary_metrics_row.get("prompt_language"),
        nested_get(run_summary, "config", "prompt_language"),
        config_payload.get("language"),
    )

    row = {
        "condition_group": condition_group,
        "matrix_root": str(matrix_root),
        "run_id": pick_first_nonempty(primary_metrics_row.get("run_id"), config_payload.get("run_id"), run_root.name),
        "run_root": str(run_root),
        "generator_backend": pick_first_nonempty(
            primary_metrics_row.get("generator_backend"),
            nested_get(run_summary, "config", "generator_backend"),
            config_payload.get("generator_backend"),
            generation_summary.get("generator_backend"),
        ),
        "judge_backend": pick_first_nonempty(
            primary_metrics_row.get("judge_backend"),
            nested_get(run_summary, "config", "judge_backend"),
            config_payload.get("judge_backend"),
        ),
        "prompt_language": prompt_language,
        "prompt_style": prompt_style,
        "split": split,
        "result_type": result_type,
        "pipeline_status": pipeline_status,
        "stage_generate_done": stage_generate_done,
        "stage_integrity_done": stage_integrity_done,
        "stage_detector_done": stage_detector_done,
        "stage_single_judge_done": stage_single_judge_done,
        "stage_pairwise_done": stage_pairwise_done,
        "stage_aggregate_done": stage_aggregate_done,
        "usable_rate": usable_rate,
        "blank_rate": blank_rate,
        "blank_count": blank_count,
        "dup_exact_rate": dup_exact_rate,
        "dup_exact_global_rate": dup_exact_global_rate,
        "unique_count": unique_count,
        "language_check_pass_rate": language_check_pass_rate,
        "latin_contamination_count": latin_contamination_count,
        "parse_failure_count": parse_failure_count,
        "detector_accuracy": detector_accuracy,
        "detector_precision": detector_precision,
        "detector_recall": detector_recall,
        "detector_f1": detector_f1,
        "detector_auc": detector_auc,
        "detector_xlmr_accuracy": detector_backend_values["xlmr"]["accuracy"],
        "detector_xlmr_f1": detector_backend_values["xlmr"]["f1"],
        "detector_xlmr_roc_auc": detector_backend_values["xlmr"]["roc_auc"],
        "detector_tfidf_word_accuracy": detector_backend_values["tfidf_word"]["accuracy"],
        "detector_tfidf_word_f1": detector_backend_values["tfidf_word"]["f1"],
        "detector_tfidf_word_roc_auc": detector_backend_values["tfidf_word"]["roc_auc"],
        "detector_tfidf_char_accuracy": detector_backend_values["tfidf_char"]["accuracy"],
        "detector_tfidf_char_f1": detector_backend_values["tfidf_char"]["f1"],
        "detector_tfidf_char_roc_auc": detector_backend_values["tfidf_char"]["roc_auc"],
        "detector_length_only_accuracy": detector_backend_values["length_only"]["accuracy"],
        "detector_length_only_f1": detector_backend_values["length_only"]["f1"],
        "detector_length_only_roc_auc": detector_backend_values["length_only"]["roc_auc"],
        "sanity_status": sanity_status,
        "sanity_warning_count": sanity_warning_count,
        "sanity_non_blocking": sanity_non_blocking,
        "sanity_test_ai_length_within_target_rate": sanity_test_ai_length_within_target_rate,
        "single_judge_mean": single_judge_mean,
        "single_judge_std": single_judge_std,
        "pairwise_h": pairwise_h,
        "pairwise_win_rate": pairwise_win_rate,
        "pairwise_tie_rate": pairwise_tie_rate,
        "integrity_status": integrity_status,
        "scientific_usability": scientific_usability,
        "warning_flags": ";".join(warning_flags),
        "primary_red_flag": primary_red_flag(warning_flags),
        "notes": notes,
        "primary_metrics_path": str(primary_metrics_path) if primary_metrics_path.exists() else MISSING,
        "run_summary_json_path": str(run_summary_json_path) if run_summary_json_path.exists() else MISSING,
    }
    return row


def stage_done(*, run_root: Path, stage_status_name: str, required_paths: tuple[Path, ...]) -> bool:
    status_path = run_root / "stages" / stage_status_name / "status.txt"
    status_text = status_path.read_text(encoding="utf-8").strip().lower() if status_path.exists() else ""
    status_complete = "complete" in status_text
    artifacts_complete = all(path.exists() for path in required_paths)
    return status_complete or artifacts_complete


def load_backend_detector_metrics(run_root: Path, legacy_metrics: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    payloads: dict[str, dict[str, Any]] = {}
    for backend_name in ("xlmr", "tfidf_lr_word", "tfidf_lr_char", "length_only_lr"):
        payload = load_mapping_artifact(run_root / "detector" / backend_name / "metrics.yaml")
        if payload is not None:
            payloads[backend_name] = payload
    legacy_backend = str(legacy_metrics.get("detector_backend") or "")
    if legacy_backend in {"xlmr", "tfidf_lr_word", "tfidf_lr_char", "length_only_lr"}:
        payloads.setdefault(legacy_backend, dict(legacy_metrics))
    elif legacy_metrics and not payloads:
        payloads["xlmr"] = dict(legacy_metrics)
    return payloads


def extract_sanity_word_count_value(
    sanity_summary: Mapping[str, Any],
    *,
    split: str,
    source_type: str,
    field: str,
) -> Any:
    rows = sanity_summary.get("word_count_summary")
    if not isinstance(rows, list):
        return MISSING
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if row.get("split") == split and row.get("source_type") == source_type:
            value = row.get(field)
            return value if value is not None else MISSING
    return MISSING


def derive_pipeline_status(
    *,
    stage_generate_done: bool,
    stage_integrity_done: bool,
    stage_detector_done: bool,
    stage_single_judge_done: bool,
    stage_pairwise_done: bool,
    stage_aggregate_done: bool,
) -> str:
    if stage_aggregate_done:
        return "complete"
    if any((stage_generate_done, stage_integrity_done, stage_detector_done, stage_single_judge_done, stage_pairwise_done)):
        return "partial"
    return "failed"


def infer_prompt_style(
    config_payload: Mapping[str, Any],
    run_summary: Mapping[str, Any],
    generation_summary: Mapping[str, Any],
) -> str:
    value = pick_first_nonempty(
        nested_get(run_summary, "config", "generation_prompt_version"),
        nested_get(run_summary, "generation", "prompt_version"),
        nested_get(run_summary, "config", "generation_prompt_name"),
        nested_get(run_summary, "generation", "prompt_name"),
        generation_summary.get("prompt_version"),
        generation_summary.get("prompt_name"),
    )
    if value != MISSING:
        return value

    prompt_config_path = pick_first_nonempty(
        config_payload.get("gen_prompt_config"),
        generation_summary.get("prompt_config_path"),
    )
    if prompt_config_path == MISSING:
        return MISSING
    return Path(str(prompt_config_path)).stem


def infer_split(
    config_payload: Mapping[str, Any],
    run_summary: Mapping[str, Any],
    generation_summary: Mapping[str, Any],
    prompt_style: str,
) -> str:
    exemplar_count = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "generation", "num_exemplars"),
            generation_summary.get("num_exemplars"),
        ),
        parse_as_int=True,
    )
    if isinstance(exemplar_count, int):
        return "FS2" if exemplar_count > 0 else "ZS"

    search_space = " ".join(
        str(item).lower()
        for item in (
            prompt_style,
            config_payload.get("run_id"),
            config_payload.get("gen_prompt_config"),
        )
        if item not in (None, "", MISSING)
    )
    if "zs" in search_space or "zero-shot" in search_space or "zeroshot" in search_space:
        return "ZS"
    if "fs2" in search_space or "fewshot" in search_space or "few-shot" in search_space or "2shot" in search_space:
        return "FS2"
    return MISSING


def compute_unique_count(rows: Iterable[Mapping[str, Any]]) -> int | str:
    texts = {
        normalize_text(row.get("text"))
        for row in rows
        if normalize_text(row.get("text")) is not None
    }
    return len(texts) if texts else MISSING


def compute_true_count(rows: Iterable[Mapping[str, Any]], key: str) -> int | str:
    row_list = list(rows)
    if not row_list:
        return MISSING
    return sum(1 for row in row_list if parse_bool(row.get(key)) is True)


def compute_parse_failure_count(
    *,
    generated_test_rows: Iterable[Mapping[str, Any]],
    generation_summary: Mapping[str, Any],
    run_summary: Mapping[str, Any],
) -> int | str:
    row_list = list(generated_test_rows)
    if row_list:
        return sum(1 for row in row_list if parse_bool(row.get("parsed_ok")) is False)

    parse_success_rate = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "generation", "test_parse_success_rate"),
            generation_summary.get("test_parse_success_rate"),
        ),
    )
    target_count = first_number(
        primary_value=None,
        fallback_values=(
            nested_get(run_summary, "generation", "test_target_count"),
            nested_get(run_summary, "generation", "test_raw_count"),
            generation_summary.get("test_target_count"),
            generation_summary.get("test_raw_count"),
        ),
        parse_as_int=True,
    )
    if parse_success_rate is None or not isinstance(target_count, int):
        return MISSING
    return max(int(round((1.0 - parse_success_rate) * target_count)), 0)


def compute_single_judge_stats(rows: Iterable[Mapping[str, Any]]) -> tuple[float | str, float | str]:
    values = []
    for row in rows:
        parse_success = parse_bool(row.get("parse_success"))
        prob_generated = parse_float(row.get("prob_generated"))
        if prob_generated is None:
            continue
        if parse_success is False:
            continue
        values.append(prob_generated)

    if not values:
        return MISSING, MISSING
    if len(values) == 1:
        return values[0], 0.0
    return mean(values), pstdev(values)


def derive_health_semantics(
    *,
    result_type: str,
    usable_rate: float | int | str | None,
    blank_rate: float | int | str | None,
    dup_exact_global_rate: float | int | str | None,
    unique_count: int | str,
    language_check_pass_rate: float | int | str | None,
    latin_contamination_count: int | str,
    single_judge_mean: float | str,
    single_judge_std: float | str,
    rules: Mapping[str, float],
) -> tuple[str, str, list[str]]:
    warning_flags: list[str] = []

    usable_rate_value = parse_float(usable_rate)
    blank_rate_value = parse_float(blank_rate)
    dup_global_value = parse_float(dup_exact_global_rate)
    unique_count_value = parse_int(unique_count)
    language_pass_value = parse_float(language_check_pass_rate)
    latin_count_value = parse_int(latin_contamination_count)
    single_judge_mean_value = parse_float(single_judge_mean)
    single_judge_std_value = parse_float(single_judge_std)

    catastrophic_duplication = (
        (dup_global_value is not None and dup_global_value >= rules["catastrophic_dup_exact_global_rate_gte"])
        or (
            unique_count_value is not None
            and unique_count_value <= int(rules["catastrophic_unique_count_lte"])
        )
    )
    high_duplication = (
        not catastrophic_duplication
        and dup_global_value is not None
        and dup_global_value >= rules["warning_dup_exact_global_rate_gte"]
    )
    unusable_generation = (
        usable_rate_value is not None
        and usable_rate_value < rules["min_usable_rate_for_warning"]
    )
    blank_failure = blank_rate_value is not None and blank_rate_value >= rules["blank_rate_fail_gte"]
    blank_warning = (
        (blank_rate_value is not None and blank_rate_value >= rules["blank_rate_warning_gte"])
        or (usable_rate_value is not None and usable_rate_value < rules["min_usable_rate_for_pass"])
    )
    language_failure = (
        language_pass_value is not None
        and language_pass_value < rules["min_language_check_pass_rate_for_warning"]
    )
    language_warning = (
        (language_pass_value is not None and language_pass_value < rules["min_language_check_pass_rate_for_pass"])
        or ((latin_count_value or 0) > 0)
    )
    midpoint_collapse = (
        single_judge_mean_value is not None
        and single_judge_std_value is not None
        and rules["single_judge_midpoint_low"] <= single_judge_mean_value <= rules["single_judge_midpoint_high"]
        and single_judge_std_value <= rules["single_judge_low_std_lte"]
    )

    if result_type == "prep_only":
        warning_flags.append("prep_only_result")
    if catastrophic_duplication:
        warning_flags.append("catastrophic_duplication")
    elif high_duplication:
        warning_flags.append("high_duplication")
    if blank_failure or blank_warning or unusable_generation:
        warning_flags.append("blank_or_unusable_rows")
    if language_failure or language_warning:
        warning_flags.append("language_check_warning")
    if (latin_count_value or 0) > 0:
        warning_flags.append("latin_script_contamination")
    if midpoint_collapse:
        warning_flags.append("single_judge_midpoint_collapse")

    if catastrophic_duplication or blank_failure or unusable_generation or language_failure:
        integrity_status = "fail"
        scientific_usability = "unusable"
    elif high_duplication or blank_warning or language_warning:
        integrity_status = "warning"
        scientific_usability = "caution"
    else:
        integrity_status = "pass"
        scientific_usability = "usable"

    if result_type == "prep_only" and scientific_usability == "usable":
        scientific_usability = "caution"

    ordered_flags = [flag for flag in FLAG_PRIORITY if flag in warning_flags]
    return integrity_status, scientific_usability, ordered_flags


def primary_red_flag(warning_flags: list[str]) -> str:
    for flag in FLAG_PRIORITY:
        if flag in warning_flags:
            return flag
    return ""


def build_row_notes(
    *,
    result_type: str,
    config_payload: Mapping[str, Any],
    missing_metric_fields: list[str],
) -> str:
    notes: list[str] = []
    if result_type == "prep_only":
        stop_after = pick_first_nonempty(config_payload.get("stop_after"))
        if stop_after != MISSING:
            notes.append(f"prep-only result; configured stop_after={stop_after}")
        else:
            notes.append("prep-only result; aggregate artifacts not present")
    if missing_metric_fields:
        notes.append("missing metrics: " + ", ".join(missing_metric_fields))
    return "; ".join(notes)


def missing_metric_fields(**metrics: Any) -> list[str]:
    missing = [name for name, value in metrics.items() if value == MISSING]
    return sorted(missing)


def build_condition_summary_rows(inventory_rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in inventory_rows:
        grouped[str(row["condition_group"])].append(row)

    condition_rows: list[dict[str, Any]] = []
    for condition_group in sorted(grouped):
        rows = grouped[condition_group]
        judged_rows = [row for row in rows if row["result_type"] == "judged"]
        usable_count = sum(1 for row in judged_rows if row["scientific_usability"] == "usable")
        caution_count = sum(1 for row in judged_rows if row["scientific_usability"] == "caution")
        unusable_count = sum(1 for row in judged_rows if row["scientific_usability"] == "unusable")

        overall_condition_usability = derive_condition_usability(
            judged_run_count=len(judged_rows),
            usable_count=usable_count,
            caution_count=caution_count,
            unusable_count=unusable_count,
        )
        main_warning = most_common_flag(judged_rows)
        best_generator_backend = pick_best_generator_backend(judged_rows or rows)
        prep_only_count = sum(1 for row in rows if row["result_type"] == "prep_only")

        notes = [f"based on judged rows only ({len(judged_rows)})"]
        if prep_only_count:
            notes.append(f"{prep_only_count} prep-only rows retained in full inventory")
        if not judged_rows:
            notes.append("no judged rows discovered")

        condition_rows.append(
            {
                "condition_group": condition_group,
                "discovered_run_count": len(rows),
                "judged_run_count": len(judged_rows),
                "usable_run_count": usable_count,
                "caution_run_count": caution_count,
                "unusable_run_count": unusable_count,
                "overall_condition_usability": overall_condition_usability,
                "main_warning": main_warning,
                "best_generator_backend_by_integrity": best_generator_backend,
                "notes": "; ".join(notes),
            }
        )
    return condition_rows


def derive_condition_usability(
    *,
    judged_run_count: int,
    usable_count: int,
    caution_count: int,
    unusable_count: int,
) -> str:
    if judged_run_count == 0:
        return "unusable"
    if unusable_count == judged_run_count:
        return "unusable"
    if unusable_count > 0 or caution_count > usable_count:
        return "caution"
    return "usable"


def most_common_flag(rows: Iterable[Mapping[str, Any]]) -> str:
    counter: Counter[str] = Counter()
    for row in rows:
        flags = [flag for flag in str(row.get("warning_flags", "")).split(";") if flag]
        counter.update(flag for flag in flags if flag != "prep_only_result")
    if not counter:
        return ""
    for flag in FLAG_PRIORITY:
        if flag in counter and counter[flag] == max(counter.values()):
            return flag
    return counter.most_common(1)[0][0]


def pick_best_generator_backend(rows: Iterable[Mapping[str, Any]]) -> str:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        generator_backend = str(row.get("generator_backend") or "")
        if not generator_backend or generator_backend == MISSING:
            continue
        grouped[generator_backend].append(row)

    if not grouped:
        return MISSING

    def generator_score(item: tuple[str, list[Mapping[str, Any]]]) -> tuple[Any, ...]:
        backend, backend_rows = item
        dup_rates = [parse_float(row.get("dup_exact_global_rate")) for row in backend_rows]
        dup_values = [value for value in dup_rates if value is not None]
        unique_counts = [parse_int(row.get("unique_count")) for row in backend_rows]
        unique_values = [value for value in unique_counts if value is not None]
        usable_rates = [parse_float(row.get("usable_rate")) for row in backend_rows]
        usable_values = [value for value in usable_rates if value is not None]
        language_rates = [parse_float(row.get("language_check_pass_rate")) for row in backend_rows]
        language_values = [value for value in language_rates if value is not None]
        usability_rank = max(scientific_usability_rank(str(row.get("scientific_usability", ""))) for row in backend_rows)
        return (
            usability_rank,
            -(mean(dup_values) if dup_values else 1.0),
            mean(usable_values) if usable_values else 0.0,
            mean(language_values) if language_values else 0.0,
            mean(unique_values) if unique_values else 0.0,
            backend,
        )

    return max(grouped.items(), key=generator_score)[0]


def scientific_usability_rank(value: str) -> int:
    return {"unusable": 0, "caution": 1, "usable": 2}.get(value, -1)


def build_executive_summary(
    inventory_rows: list[Mapping[str, Any]],
    condition_rows: list[Mapping[str, Any]],
) -> str:
    judged_rows = [row for row in inventory_rows if row["result_type"] == "judged"]
    prep_rows = [row for row in inventory_rows if row["result_type"] == "prep_only"]
    usable_judged = sum(1 for row in judged_rows if row["scientific_usability"] == "usable")
    caution_judged = sum(1 for row in judged_rows if row["scientific_usability"] == "caution")
    unusable_judged = sum(1 for row in judged_rows if row["scientific_usability"] == "unusable")

    headline = "# Matrix Summary V1"
    bluf = (
        f"{len(inventory_rows)} concrete run roots were discovered across {len(condition_rows)} condition groups. "
        f"Judged evidence covers {len(judged_rows)} aggregate-level rows, while {len(prep_rows)} rows remain prep-only "
        f"and are excluded from the scoreboard. Based on judged rows only, the current matrices separate into "
        f"{usable_judged} usable, {caution_judged} caution, and {unusable_judged} unusable judged results."
    )

    condition_lines = ["## Condition Summary"]
    for row in condition_rows:
        condition_lines.append(
            "- "
            + f"`{row['condition_group']}`: overall `{row['overall_condition_usability']}` based on judged rows only "
            + f"({row['judged_run_count']} judged / {row['discovered_run_count']} discovered). "
            + f"Usable={row['usable_run_count']}, caution={row['caution_run_count']}, unusable={row['unusable_run_count']}. "
            + (f"Main warning: `{row['main_warning']}`. " if row["main_warning"] else "")
            + f"Best generator by integrity: `{row['best_generator_backend_by_integrity']}`."
        )

    flag_counter: Counter[str] = Counter()
    for row in inventory_rows:
        flags = [flag for flag in str(row.get("warning_flags", "")).split(";") if flag]
        flag_counter.update(flags)
    top_flag_lines = ["## Top Red Flags"]
    if flag_counter:
        for flag, count in flag_counter.most_common(5):
            top_flag_lines.append(f"- `{flag}` appears on {count} discovered rows.")
    else:
        top_flag_lines.append("- No derived red flags were triggered.")

    operational_lines = [
        "## Operational vs Scientific",
        f"- Operationally complete rows: {sum(1 for row in inventory_rows if row['pipeline_status'] == 'complete')} / {len(inventory_rows)}.",
        f"- Prep-only partial rows retained for upstream sanity checks: {len(prep_rows)}.",
        f"- Scientifically usable judged rows: {usable_judged} / {len(judged_rows)}.",
        f"- Judged rows requiring caution: {caution_judged} / {len(judged_rows)}.",
        f"- Judged rows currently unusable: {unusable_judged} / {len(judged_rows)}.",
    ]

    return "\n\n".join(
        [
            headline,
            bluf,
            "\n".join(condition_lines),
            "\n".join(top_flag_lines),
            "\n".join(operational_lines),
        ]
    ) + "\n"


def finalize_rows(rows: Iterable[Mapping[str, Any]], fieldnames: Iterable[str]) -> list[dict[str, Any]]:
    finalized: list[dict[str, Any]] = []
    for row in rows:
        output_row: dict[str, Any] = {}
        for field in fieldnames:
            value = row.get(field)
            if value is None:
                output_row[field] = "" if field in EMPTY_ALLOWED_FIELDS else MISSING
            elif value == MISSING and field in EMPTY_ALLOWED_FIELDS:
                output_row[field] = ""
            else:
                output_row[field] = value
        finalized.append(output_row)
    return finalized


def normalize_condition_group(matrix_root: Path) -> str:
    name = matrix_root.name.lower()
    for suffix in ("_matrix", "_runs"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    if name.endswith("_baseline"):
        name = name[: -len("_baseline")]
    return name.strip("_") or matrix_root.name.lower()


def nested_get(mapping: Mapping[str, Any], *path: str) -> Any | None:
    current: Any = mapping
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return None
        current = current[key]
    return current


def first_number(
    *,
    primary_value: Any,
    fallback_values: Iterable[Any],
    parse_as_int: bool = False,
) -> float | int | str:
    candidates = [primary_value, *list(fallback_values)]
    for value in candidates:
        parsed = parse_int(value) if parse_as_int else parse_float(value)
        if parsed is not None:
            return parsed
    return MISSING


def pick_first_nonempty(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return str(value)
    return MISSING


def normalize_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def parse_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    return None


def parse_int(value: Any) -> int | None:
    if value is None or value == "" or value == MISSING:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def parse_float(value: Any) -> float | None:
    if value is None or value == "" or value == MISSING:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
