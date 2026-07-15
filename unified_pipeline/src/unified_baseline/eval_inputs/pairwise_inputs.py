from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

from ..data.schema import (
    GeneratedIntegrityRow,
    load_canonical_rows,
    load_generated_integrity_rows,
    write_pairwise_eval_input_csv,
)
from ..run_context import RunContext
from .matching import (
    build_comparison_group_id,
    build_swap_balanced_pair_rows,
    select_matched_rows,
)


@dataclass(frozen=True, slots=True)
class PairwisePrimaryInputResult:
    comparison_count: int
    row_count: int
    usable_generated_count: int


def build_pairwise_primary_inputs(context: RunContext) -> PairwisePrimaryInputResult:
    logger = context.logger
    artifacts = context.artifacts
    config = context.config

    logger.info("Stage build_eval_inputs: building primary pairwise inputs")
    human_test_rows = load_canonical_rows(artifacts.test_split, expected_split="test", expected_label="human")
    generated_test_rows = _usable_generated_rows(load_generated_integrity_rows(artifacts.generated_test_flags))

    pair_rows = []
    comparison_count = 0
    for anchor_row in sorted(generated_test_rows, key=lambda row: row.review_id):
        matched_rows = select_matched_rows(
            anchor_row,
            human_test_rows,
            global_seed=config.seed,
            k_match=config.k_match,
        )
        for k_index, counterpart_row in enumerate(matched_rows):
            comparison_group_id = build_comparison_group_id(
                "primary",
                anchor_row.review_id,
                counterpart_row.review_id,
                k_index,
            )
            unswapped_row, swapped_row = build_swap_balanced_pair_rows(
                pair_family="primary",
                anchor_row=anchor_row,
                counterpart_row=counterpart_row,
                comparison_group_id=comparison_group_id,
                k_index=k_index,
                generated_review_id=anchor_row.review_id,
                human_review_id=counterpart_row.review_id,
            )
            pair_rows.extend((unswapped_row, swapped_row))
            comparison_count += 1

    write_pairwise_eval_input_csv(artifacts.pairwise_test_pairs, pair_rows)
    logger.info(
        "Stage build_eval_inputs: wrote %d primary pair rows (%d logical comparisons)",
        len(pair_rows),
        comparison_count,
    )
    return PairwisePrimaryInputResult(
        comparison_count=comparison_count,
        row_count=len(pair_rows),
        usable_generated_count=len(generated_test_rows),
    )


def _usable_generated_rows(rows: Sequence[GeneratedIntegrityRow]) -> tuple[GeneratedIntegrityRow, ...]:
    return tuple(row for row in rows if row.usable)
