from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

from ..data.schema import (
    GeneratedIntegrityRow,
    PairwiseEvalInputRow,
    load_canonical_rows,
    load_generated_integrity_rows,
    write_pairwise_eval_input_csv,
)
from ..run_context import RunContext
from .control_sampling import (
    ControlLogicalComparison,
    build_control_logical_comparisons,
    select_capped_control_logical_comparisons,
)
from .matching import build_comparison_group_id, build_swap_balanced_pair_rows


@dataclass(frozen=True, slots=True)
class PairwiseControlInputResult:
    real_vs_real_row_count: int
    generated_vs_generated_row_count: int
    real_vs_real_comparison_count: int
    generated_vs_generated_comparison_count: int
    usable_generated_count: int


def build_pairwise_control_inputs(context: RunContext) -> PairwiseControlInputResult:
    logger = context.logger
    artifacts = context.artifacts
    config = context.config

    logger.info("Stage build_eval_inputs: building pairwise control inputs")
    human_test_rows = load_canonical_rows(artifacts.test_split, expected_split="test", expected_label="human")
    generated_test_rows = _usable_generated_rows(load_generated_integrity_rows(artifacts.generated_test_flags))
    if config.pairwise_control_max_logical is not None:
        logger.info(
            "Stage build_eval_inputs: applying pairwise control cap of %d logical comparisons per family",
            config.pairwise_control_max_logical,
        )

    real_vs_real_logical_comparisons = select_capped_control_logical_comparisons(
        build_control_logical_comparisons(
            anchor_rows=human_test_rows,
            candidate_rows=human_test_rows,
            global_seed=config.seed,
            k_match=config.k_match,
            exclude_self=True,
        ),
        max_logical=config.pairwise_control_max_logical,
    )
    generated_vs_generated_logical_comparisons = select_capped_control_logical_comparisons(
        build_control_logical_comparisons(
            anchor_rows=generated_test_rows,
            candidate_rows=generated_test_rows,
            global_seed=config.seed,
            k_match=config.k_match,
            exclude_self=True,
        ),
        max_logical=config.pairwise_control_max_logical,
    )

    real_vs_real_rows = _materialize_control_rows(
        pair_family="control_real_vs_real",
        logical_comparisons=real_vs_real_logical_comparisons,
    )
    generated_vs_generated_rows = _materialize_control_rows(
        pair_family="control_generated_vs_generated",
        logical_comparisons=generated_vs_generated_logical_comparisons,
    )

    write_pairwise_eval_input_csv(artifacts.pairwise_control_real_vs_real, real_vs_real_rows)
    write_pairwise_eval_input_csv(artifacts.pairwise_control_generated_vs_generated, generated_vs_generated_rows)

    logger.info(
        "Stage build_eval_inputs: wrote %d real-vs-real control rows and %d generated-vs-generated control rows",
        len(real_vs_real_rows),
        len(generated_vs_generated_rows),
    )
    return PairwiseControlInputResult(
        real_vs_real_row_count=len(real_vs_real_rows),
        generated_vs_generated_row_count=len(generated_vs_generated_rows),
        real_vs_real_comparison_count=len(real_vs_real_logical_comparisons),
        generated_vs_generated_comparison_count=len(generated_vs_generated_logical_comparisons),
        usable_generated_count=len(generated_test_rows),
    )


def _materialize_control_rows(
    *,
    pair_family: str,
    logical_comparisons: Sequence[ControlLogicalComparison],
) -> tuple[PairwiseEvalInputRow, ...]:
    pair_rows: list[PairwiseEvalInputRow] = []
    for comparison in logical_comparisons:
        anchor_row = comparison.anchor_row
        counterpart_row = comparison.counterpart_row
        comparison_group_id = build_comparison_group_id(
            pair_family,
            anchor_row.review_id,
            counterpart_row.review_id,
            comparison.k_index,
        )
        unswapped_row, swapped_row = build_swap_balanced_pair_rows(
            pair_family=pair_family,
            anchor_row=anchor_row,
            counterpart_row=counterpart_row,
            comparison_group_id=comparison_group_id,
            k_index=comparison.k_index,
            generated_review_id=anchor_row.review_id,
            human_review_id=counterpart_row.review_id,
        )
        pair_rows.extend((unswapped_row, swapped_row))
    return tuple(pair_rows)


def _usable_generated_rows(rows: tuple[GeneratedIntegrityRow, ...]) -> tuple[GeneratedIntegrityRow, ...]:
    return tuple(row for row in rows if row.usable)
