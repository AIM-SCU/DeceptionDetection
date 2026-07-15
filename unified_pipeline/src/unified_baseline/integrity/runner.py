from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..data.schema import (
    GeneratedReviewRow,
    load_canonical_rows,
    load_generated_rows,
    write_integrity_flags_csv,
)
from ..run_context import RunContext
from .detector_gate import (
    apply_detector_status_to_flag_rows,
    evaluate_detector_gate,
    gate_input_rows_from_generated_results,
    write_detector_leakage_report,
)
from .duplicate_checks import DuplicateCheckResult, check_duplicate_rows
from .generated_text_wrappers import (
    build_generated_text_wrapper_report,
    write_generated_text_wrapper_report,
)
from .language_checks import LanguageCheckResult, check_language_rows
from .leakage_checks import LeakageCheckResult, check_leakage_rows
from .schema_checks import SchemaCheckResult, check_generated_row_schema


@dataclass(frozen=True, slots=True)
class IntegrityRunResult:
    train_rows: tuple[GeneratedReviewRow, ...]
    test_rows: tuple[GeneratedReviewRow, ...]
    summary: dict[str, Any]


def run_integrity_stage(context: RunContext) -> IntegrityRunResult:
    logger = context.logger
    artifacts = context.artifacts
    config = context.config

    logger.info("Stage integrity: verifying input artifacts")
    _ensure_integrity_inputs_exist(artifacts)

    exemplar_rows = load_canonical_rows(artifacts.exemplar_split, expected_split="exemplar", expected_label="human")
    human_train_rows = load_canonical_rows(artifacts.train_split, expected_split="train", expected_label="human")
    human_test_rows = load_canonical_rows(artifacts.test_split, expected_split="test", expected_label="human")
    train_rows = load_generated_rows(artifacts.generated_train_clean, allow_blank_text=True)
    test_rows = load_generated_rows(artifacts.generated_test_clean, allow_blank_text=True)

    generated_text_wrapper_report = build_generated_text_wrapper_report(
        train_rows=train_rows,
        test_rows=test_rows,
        policy=config.generated_text_wrapper_policy,
        run_id=config.run_id,
        run_root=context.run_root,
        language=config.language,
        generator_backend=config.generator_backend,
        generated_train_clean_path=artifacts.generated_train_clean,
        generated_test_clean_path=artifacts.generated_test_clean,
    )
    write_generated_text_wrapper_report(
        artifacts.generated_text_wrapper_report,
        generated_text_wrapper_report,
    )
    if generated_text_wrapper_report.get("status") == "fail":
        raise ValueError(
            "generated clean text wrapper leakage detected; see "
            f"{artifacts.generated_text_wrapper_report}"
        )

    train_schema_results = tuple(check_generated_row_schema(row) for row in train_rows)
    test_schema_results = tuple(check_generated_row_schema(row) for row in test_rows)
    train_duplicate_results, test_duplicate_results = check_duplicate_rows(train_rows, test_rows)
    train_leakage_results, test_leakage_results = check_leakage_rows(
        train_rows,
        test_rows,
        exemplar_rows,
        human_train_rows,
        human_test_rows,
    )
    train_language_results = check_language_rows(train_rows, language=config.language)
    test_language_results = check_language_rows(test_rows, language=config.language)

    detector_gate_result = evaluate_detector_gate(
        train_rows=gate_input_rows_from_generated_results(
            train_rows,
            train_schema_results,
            train_language_results,
        ),
        test_rows=gate_input_rows_from_generated_results(
            test_rows,
            test_schema_results,
            test_language_results,
        ),
        exemplar_rows=exemplar_rows,
        human_train_rows=human_train_rows,
        human_test_rows=human_test_rows,
        run_id=config.run_id,
        run_root=context.run_root,
        language=config.language,
        generator_backend=config.generator_backend,
    )

    train_flag_rows = tuple(
        _build_flagged_row(
            row=row,
            schema_result=schema_result,
            duplicate_result=duplicate_result,
            leakage_result=leakage_result,
            language_result=language_result,
        )
        for row, schema_result, duplicate_result, leakage_result, language_result in zip(
            train_rows,
            train_schema_results,
            train_duplicate_results,
            train_leakage_results,
            train_language_results,
        )
    )
    test_flag_rows = tuple(
        _build_flagged_row(
            row=row,
            schema_result=schema_result,
            duplicate_result=duplicate_result,
            leakage_result=leakage_result,
            language_result=language_result,
        )
        for row, schema_result, duplicate_result, leakage_result, language_result in zip(
            test_rows,
            test_schema_results,
            test_duplicate_results,
            test_leakage_results,
            test_language_results,
        )
    )
    train_flag_rows = apply_detector_status_to_flag_rows(
        train_flag_rows,
        detector_gate_result.train_statuses,
    )
    test_flag_rows = apply_detector_status_to_flag_rows(
        test_flag_rows,
        detector_gate_result.test_statuses,
    )

    write_integrity_flags_csv(artifacts.generated_train_flags, train_flag_rows)
    write_integrity_flags_csv(artifacts.generated_test_flags, test_flag_rows)
    write_detector_leakage_report(artifacts.detector_leakage_report, detector_gate_result.report)

    summary = _build_summary(
        config_language=config.language,
        config_domain=config.domain,
        artifacts=artifacts,
        train_rows=train_rows,
        test_rows=test_rows,
        train_schema_results=train_schema_results,
        test_schema_results=test_schema_results,
        train_duplicate_results=train_duplicate_results,
        test_duplicate_results=test_duplicate_results,
        train_leakage_results=train_leakage_results,
        test_leakage_results=test_leakage_results,
        train_language_results=train_language_results,
        test_language_results=test_language_results,
        detector_gate_report=detector_gate_result.report,
        generated_text_wrapper_report=generated_text_wrapper_report,
    )
    context.write_yaml_file(artifacts.integrity_summary, summary)

    logger.info(
        "Stage integrity: wrote %d train flags and %d test flags",
        len(train_flag_rows),
        len(test_flag_rows),
    )
    return IntegrityRunResult(train_rows=train_rows, test_rows=test_rows, summary=summary)


def _ensure_integrity_inputs_exist(artifacts) -> None:
    required_paths = (
        artifacts.generated_train_clean,
        artifacts.generated_test_clean,
        artifacts.exemplar_split,
        artifacts.train_split,
        artifacts.test_split,
    )
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "missing integrity input artifacts: " + ", ".join(str(path) for path in missing)
        )


def _build_flagged_row(
    *,
    row: GeneratedReviewRow,
    schema_result: SchemaCheckResult,
    duplicate_result: DuplicateCheckResult,
    leakage_result: LeakageCheckResult,
    language_result: LanguageCheckResult,
) -> dict[str, Any]:
    flagged_row = dict(row.to_dict())
    flagged_row.update(
        {
            "has_required_fields": _bool_to_csv(schema_result.has_required_fields),
            "is_blank_text": _bool_to_csv(schema_result.is_blank_text),
            "usable": _bool_to_csv(schema_result.usable),
            "dup_exact_within_split": _bool_to_csv(duplicate_result.dup_exact_within_split),
            "dup_exact_global": _bool_to_csv(duplicate_result.dup_exact_global),
            "matches_exemplar_exact": _bool_to_csv(leakage_result.matches_exemplar_exact),
            "matches_human_train_exact": _bool_to_csv(leakage_result.matches_human_train_exact),
            "matches_human_test_exact": _bool_to_csv(leakage_result.matches_human_test_exact),
            "matches_any_human_exact": _bool_to_csv(leakage_result.matches_any_human_exact),
            "language_check_applied": _bool_to_csv(language_result.language_check_applied),
            "expected_script_present": _bool_to_csv(language_result.expected_script_present),
            "unexpected_script_present": _bool_to_csv(language_result.unexpected_script_present),
            "language_check_pass": _bool_to_csv(language_result.language_check_pass),
        }
    )
    return flagged_row


def _bool_to_csv(value: bool | None) -> str | None:
    if value is None:
        return None
    return "true" if value else "false"


def _build_summary(
    *,
    config_language: str,
    config_domain: str,
    artifacts,
    train_rows: tuple[GeneratedReviewRow, ...],
    test_rows: tuple[GeneratedReviewRow, ...],
    train_schema_results: tuple[SchemaCheckResult, ...],
    test_schema_results: tuple[SchemaCheckResult, ...],
    train_duplicate_results: tuple[DuplicateCheckResult, ...],
    test_duplicate_results: tuple[DuplicateCheckResult, ...],
    train_leakage_results: tuple[LeakageCheckResult, ...],
    test_leakage_results: tuple[LeakageCheckResult, ...],
    train_language_results: tuple[LanguageCheckResult, ...],
    test_language_results: tuple[LanguageCheckResult, ...],
    detector_gate_report: dict[str, Any],
    generated_text_wrapper_report: dict[str, Any],
) -> dict[str, Any]:
    train_row_count = len(train_rows)
    test_row_count = len(test_rows)

    train_summary = _split_summary(
        prefix="train",
        row_count=train_row_count,
        schema_results=train_schema_results,
        duplicate_results=train_duplicate_results,
        leakage_results=train_leakage_results,
        language_results=train_language_results,
    )
    test_summary = _split_summary(
        prefix="test",
        row_count=test_row_count,
        schema_results=test_schema_results,
        duplicate_results=test_duplicate_results,
        leakage_results=test_leakage_results,
        language_results=test_language_results,
    )

    return {
        "language": config_language,
        "domain": config_domain,
        "train_row_count": train_row_count,
        "test_row_count": test_row_count,
        **train_summary,
        **test_summary,
        "detector_gate": {
            "report_path": artifacts.detector_leakage_report,
            "detector_validity_status": detector_gate_report.get("detector_validity_status"),
            "detector_validity_reasons": detector_gate_report.get("detector_validity_reasons"),
            "excluded_from_detector_train_count": detector_gate_report.get("excluded_from_detector_train_count"),
            "excluded_from_detector_test_count": detector_gate_report.get("excluded_from_detector_test_count"),
            "unique_generated_test_ratio": detector_gate_report.get("unique_generated_test_ratio"),
            "unique_generated_test_count": detector_gate_report.get("unique_generated_test_count"),
        },
        "generated_text_wrapper": {
            "report_path": artifacts.generated_text_wrapper_report,
            "policy": generated_text_wrapper_report.get("policy"),
            "status": generated_text_wrapper_report.get("status"),
            "suspicious_wrapper_count": generated_text_wrapper_report.get("suspicious_wrapper_count"),
            "train_suspicious_wrapper_count": generated_text_wrapper_report.get("train_suspicious_wrapper_count"),
            "test_suspicious_wrapper_count": generated_text_wrapper_report.get("test_suspicious_wrapper_count"),
        },
        "generation_artifacts": {
            "generated_train_clean": artifacts.generated_train_clean,
            "generated_test_clean": artifacts.generated_test_clean,
        },
        "split_artifacts": {
            "exemplar": artifacts.exemplar_split,
            "train": artifacts.train_split,
            "test": artifacts.test_split,
            "split_summary": artifacts.split_summary,
        },
    }


def _split_summary(
    *,
    prefix: str,
    row_count: int,
    schema_results: tuple[SchemaCheckResult, ...],
    duplicate_results: tuple[DuplicateCheckResult, ...],
    leakage_results: tuple[LeakageCheckResult, ...],
    language_results: tuple[LanguageCheckResult, ...],
) -> dict[str, Any]:
    has_required_fields_count = _count_true(schema_results, "has_required_fields")
    is_blank_count = _count_true(schema_results, "is_blank_text")
    usable_count = _count_true(schema_results, "usable")
    dup_within_count = _count_true(duplicate_results, "dup_exact_within_split")
    dup_global_count = _count_true(duplicate_results, "dup_exact_global")
    matches_exemplar_count = _count_true(leakage_results, "matches_exemplar_exact")
    matches_human_train_count = _count_true(leakage_results, "matches_human_train_exact")
    matches_human_test_count = _count_true(leakage_results, "matches_human_test_exact")
    matches_any_human_count = _count_true(leakage_results, "matches_any_human_exact")
    language_pass_count = _count_true(language_results, "language_check_pass")

    return {
        f"{prefix}_has_required_fields_count": has_required_fields_count,
        f"{prefix}_has_required_fields_rate": _rate(has_required_fields_count, row_count),
        f"{prefix}_usable_count": usable_count,
        f"{prefix}_usable_rate": _rate(usable_count, row_count),
        f"{prefix}_blank_count": is_blank_count,
        f"{prefix}_blank_rate": _rate(is_blank_count, row_count),
        f"{prefix}_dup_exact_within_split_count": dup_within_count,
        f"{prefix}_dup_exact_within_split_rate": _rate(dup_within_count, row_count),
        f"{prefix}_dup_exact_global_count": dup_global_count,
        f"{prefix}_dup_exact_global_rate": _rate(dup_global_count, row_count),
        f"{prefix}_matches_exemplar_exact_count": matches_exemplar_count,
        f"{prefix}_matches_human_train_exact_count": matches_human_train_count,
        f"{prefix}_matches_human_test_exact_count": matches_human_test_count,
        f"{prefix}_matches_any_human_exact_count": matches_any_human_count,
        f"{prefix}_language_check_pass_count": language_pass_count,
        f"{prefix}_language_check_pass_rate": _rate(language_pass_count, row_count),
    }


def _count_true(results: tuple[Any, ...], attr_name: str) -> int:
    return sum(1 for result in results if getattr(result, attr_name) is True)


def _rate(count: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return count / total
