from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..data.preprocess import normalize_token
from .matching import PairwiseSourceRow, select_matched_rows


@dataclass(frozen=True, slots=True)
class ControlLogicalComparison:
    anchor_row: PairwiseSourceRow
    counterpart_row: PairwiseSourceRow
    k_index: int


def build_control_logical_comparisons(
    *,
    anchor_rows: Sequence[PairwiseSourceRow],
    candidate_rows: Sequence[PairwiseSourceRow],
    global_seed: int,
    k_match: int,
    exclude_self: bool,
) -> tuple[ControlLogicalComparison, ...]:
    logical_comparisons: list[ControlLogicalComparison] = []
    for anchor_row in sorted(anchor_rows, key=lambda row: row.review_id):
        matched_rows = select_matched_rows(
            anchor_row,
            candidate_rows,
            global_seed=global_seed,
            k_match=k_match,
            exclude_self=exclude_self,
        )
        for k_index, counterpart_row in enumerate(matched_rows):
            logical_comparisons.append(
                ControlLogicalComparison(
                    anchor_row=anchor_row,
                    counterpart_row=counterpart_row,
                    k_index=k_index,
                )
            )
    return tuple(logical_comparisons)


def select_capped_control_logical_comparisons(
    logical_comparisons: Sequence[ControlLogicalComparison],
    *,
    max_logical: int | None,
) -> tuple[ControlLogicalComparison, ...]:
    """Return a deterministic subset of logical control comparisons.

    The cap is applied at the logical-comparison level, then each retained
    comparison is later expanded into its swap-balanced raw rows.
    """
    comparisons = tuple(logical_comparisons)
    if max_logical is None or max_logical >= len(comparisons):
        return comparisons
    if max_logical < 0:
        raise ValueError("pairwise control cap must be greater than or equal to 0")
    if max_logical == 0:
        return tuple()

    bucketed_comparisons: dict[tuple[str, str], list[ControlLogicalComparison]] = {}
    for comparison in comparisons:
        bucketed_comparisons.setdefault(_comparison_bucket_key(comparison), []).append(comparison)

    for bucket in bucketed_comparisons.values():
        bucket.sort(key=_comparison_sort_key)

    ordered_bucket_keys = sorted(bucketed_comparisons)
    selected: list[ControlLogicalComparison] = []
    while len(selected) < max_logical:
        progressed = False
        for bucket_key in ordered_bucket_keys:
            bucket = bucketed_comparisons[bucket_key]
            if not bucket:
                continue
            selected.append(bucket.pop(0))
            progressed = True
            if len(selected) >= max_logical:
                break
        if not progressed:
            break
    return tuple(selected)


def _comparison_bucket_key(comparison: ControlLogicalComparison) -> tuple[str, str]:
    return (
        normalize_token(comparison.anchor_row.sentiment) or "",
        normalize_token(comparison.counterpart_row.sentiment) or "",
    )


def _comparison_sort_key(comparison: ControlLogicalComparison) -> tuple[str, str, int]:
    return (
        comparison.anchor_row.review_id,
        comparison.counterpart_row.review_id,
        comparison.k_index,
    )
