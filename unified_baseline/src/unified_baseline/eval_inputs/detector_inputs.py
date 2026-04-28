from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..data.schema import (
    CanonicalReviewRow,
    EvalInputReviewRow,
    GeneratedIntegrityRow,
    load_canonical_rows,
    load_generated_integrity_rows,
    write_eval_input_review_csv,
)
from ..integrity.detector_gate import (
    DetectorGateRowStatus,
    evaluate_detector_gate,
    gate_input_rows_from_integrity_rows,
    write_detector_leakage_report,
)
from ..run_context import RunContext


@dataclass(frozen=True, slots=True)
class DetectorInputResult:
    train_row_count: int
    test_row_count: int
    usable_generated_train_count: int
    usable_generated_test_count: int


def build_detector_inputs(context: RunContext) -> DetectorInputResult:
    logger = context.logger
    artifacts = context.artifacts
    config = context.config

    logger.info("Stage build_eval_inputs: building detector inputs")
    exemplar_rows = load_canonical_rows(artifacts.exemplar_split, expected_split="exemplar", expected_label="human")
    human_train_rows = load_canonical_rows(artifacts.train_split, expected_split="train", expected_label="human")
    human_test_rows = load_canonical_rows(artifacts.test_split, expected_split="test", expected_label="human")
    generated_train_flag_rows = load_generated_integrity_rows(artifacts.generated_train_flags)
    generated_test_flag_rows = load_generated_integrity_rows(artifacts.generated_test_flags)

    detector_gate_result = evaluate_detector_gate(
        train_rows=gate_input_rows_from_integrity_rows(generated_train_flag_rows),
        test_rows=gate_input_rows_from_integrity_rows(generated_test_flag_rows),
        exemplar_rows=exemplar_rows,
        human_train_rows=human_train_rows,
        human_test_rows=human_test_rows,
        run_id=config.run_id,
        run_root=context.run_root,
        language=config.language,
        generator_backend=config.generator_backend,
    )
    write_detector_leakage_report(artifacts.detector_leakage_report, detector_gate_result.report)
    if detector_gate_result.detector_validity_status == "invalid":
        reasons = ", ".join(detector_gate_result.report.get("detector_validity_reasons", ()))
        raise ValueError(
            "detector inputs are scientifically invalid under the detector integrity gate"
            + (f": {reasons}" if reasons else "")
        )

    train_statuses = detector_gate_result.train_statuses
    test_statuses = detector_gate_result.test_statuses
    generated_train_rows = _usable_generated_rows_for_detector(generated_train_flag_rows, train_statuses)
    generated_test_rows = _usable_generated_rows_for_detector(generated_test_flag_rows, test_statuses)

    detector_train_rows = tuple(_human_to_eval_row(row) for row in human_train_rows) + tuple(
        _generated_to_eval_row(row) for row in generated_train_rows
    )
    detector_test_rows = tuple(_human_to_eval_row(row) for row in human_test_rows) + tuple(
        _generated_to_eval_row(row) for row in generated_test_rows
    )

    write_eval_input_review_csv(artifacts.detector_train, detector_train_rows)
    write_eval_input_review_csv(artifacts.detector_test, detector_test_rows)

    logger.info(
        "Stage build_eval_inputs: wrote detector inputs with %d train rows and %d test rows",
        len(detector_train_rows),
        len(detector_test_rows),
    )
    return DetectorInputResult(
        train_row_count=len(detector_train_rows),
        test_row_count=len(detector_test_rows),
        usable_generated_train_count=len(generated_train_rows),
        usable_generated_test_count=len(generated_test_rows),
    )


def _human_to_eval_row(row: CanonicalReviewRow) -> EvalInputReviewRow:
    if row.split is None:
        raise ValueError(f"human split row is missing split value for review_id {row.review_id}")
    return EvalInputReviewRow(
        review_id=row.review_id,
        text=row.text,
        label=row.label,
        split=row.split,
        language=row.language,
        domain=row.domain,
        sentiment=row.sentiment,
        source=row.source,
        metadata_json=row.metadata_json,
        source_human_review_id=None,
        generator_backend=None,
        prompt_name=None,
        prompt_version=None,
    )


def _generated_to_eval_row(row: GeneratedIntegrityRow) -> EvalInputReviewRow:
    return EvalInputReviewRow(
        review_id=row.review_id,
        text=row.text,
        label=row.label,
        split=row.split,
        language=row.language,
        domain=row.domain,
        sentiment=row.sentiment,
        source=row.source,
        metadata_json=row.metadata_json,
        source_human_review_id=row.source_human_review_id,
        generator_backend=row.generator_backend,
        prompt_name=row.prompt_name,
        prompt_version=row.prompt_version,
    )


def _usable_generated_rows_for_detector(
    rows: tuple[GeneratedIntegrityRow, ...],
    statuses: Sequence[DetectorGateRowStatus],
) -> tuple[GeneratedIntegrityRow, ...]:
    if len(rows) != len(statuses):
        raise ValueError("generated integrity rows and detector gate statuses must have the same length")
    return tuple(row for row, status in zip(rows, statuses) if status.usable_for_detector)
