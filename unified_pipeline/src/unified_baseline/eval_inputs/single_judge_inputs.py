from __future__ import annotations

from dataclasses import dataclass

from ..data.schema import (
    CanonicalReviewRow,
    EvalInputReviewRow,
    GeneratedIntegrityRow,
    load_canonical_rows,
    load_generated_integrity_rows,
    write_eval_input_review_csv,
)
from ..run_context import RunContext


@dataclass(frozen=True, slots=True)
class SingleJudgeInputResult:
    row_count: int
    usable_generated_count: int


def build_single_judge_inputs(context: RunContext) -> SingleJudgeInputResult:
    logger = context.logger
    artifacts = context.artifacts

    logger.info("Stage build_eval_inputs: building single-judge inputs")
    human_test_rows = load_canonical_rows(artifacts.test_split, expected_split="test", expected_label="human")
    generated_test_rows = _usable_generated_rows(load_generated_integrity_rows(artifacts.generated_test_flags))

    single_judge_rows = tuple(_human_to_eval_row(row) for row in human_test_rows) + tuple(
        _generated_to_eval_row(row) for row in generated_test_rows
    )
    write_eval_input_review_csv(artifacts.single_judge_test, single_judge_rows)

    logger.info(
        "Stage build_eval_inputs: wrote single-judge input with %d rows",
        len(single_judge_rows),
    )
    return SingleJudgeInputResult(
        row_count=len(single_judge_rows),
        usable_generated_count=len(generated_test_rows),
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


def _usable_generated_rows(rows: tuple[GeneratedIntegrityRow, ...]) -> tuple[GeneratedIntegrityRow, ...]:
    return tuple(row for row in rows if row.usable)
