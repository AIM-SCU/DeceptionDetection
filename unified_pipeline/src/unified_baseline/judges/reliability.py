from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from statistics import mean
from typing import Any, Sequence

from ..data.schema import PairwiseEvalInputRow
from .metrics import compute_pairwise_h
from .pairwise_aggregate import PairwiseNormalizedDecisionRow, PairwiseRawDecisionRow, ROW_SIDE_TIE


def select_test_retest_comparison_group_ids(
    primary_rows: Sequence[PairwiseEvalInputRow],
    *,
    global_seed: int,
    fraction: float,
) -> tuple[str, ...]:
    if fraction <= 0.0:
        return tuple()

    comparison_group_ids = sorted({row.comparison_group_id for row in primary_rows})
    if not comparison_group_ids:
        return tuple()

    if fraction >= 1.0:
        return tuple(comparison_group_ids)

    requested_count = min(
        len(comparison_group_ids),
        max(1, math.ceil(len(comparison_group_ids) * fraction)),
    )
    ranked_ids = sorted(
        comparison_group_ids,
        key=lambda comparison_group_id: (_stable_group_rank(global_seed, comparison_group_id), comparison_group_id),
    )
    return tuple(sorted(ranked_ids[:requested_count]))


def build_pairwise_reliability_summary(
    *,
    raw_rows: Sequence[PairwiseRawDecisionRow],
    normalized_rows: Sequence[PairwiseNormalizedDecisionRow],
    selected_test_retest_group_ids: Sequence[str],
    requested_test_retest_fraction: float,
) -> dict[str, Any]:
    initial_raw_rows = tuple(row for row in raw_rows if row.evaluation_pass == "initial")
    initial_normalized_rows = tuple(row for row in normalized_rows if row.evaluation_pass == "initial")

    return {
        "unit_definitions": {
            "raw_row": "one executed judge input row",
            "logical_comparison": "one underlying matchup represented by one unswapped row and one swapped row",
            "cluster_unit": "generated_review_id",
        },
        "swap_consistency_primary": _swap_consistency_summary(initial_normalized_rows, pair_family="primary"),
        "position_bias": {
            "overall_initial": summarize_position_bias(initial_raw_rows),
            "by_family": {
                pair_family: summarize_position_bias(
                    tuple(row for row in initial_raw_rows if row.pair_family == pair_family)
                )
                for pair_family in ("primary", "control_real_vs_real", "control_generated_vs_generated")
            },
        },
        "test_retest": _test_retest_summary(
            normalized_rows=normalized_rows,
            selected_group_ids=tuple(selected_test_retest_group_ids),
            requested_fraction=requested_test_retest_fraction,
        ),
        "tie_rate_reporting": {
            pair_family: _logical_tie_rate_summary(initial_normalized_rows, pair_family=pair_family)
            for pair_family in ("primary", "control_real_vs_real", "control_generated_vs_generated")
        },
        "cluster_aware_primary": _cluster_aware_primary_summary(initial_normalized_rows),
    }


def summarize_position_bias(raw_rows: Sequence[PairwiseRawDecisionRow]) -> dict[str, Any]:
    parseable_rows = tuple(row for row in raw_rows if row.parse_success)
    left_choice_count = sum(1 for row in parseable_rows if row.decision_row_side == "left")
    right_choice_count = sum(1 for row in parseable_rows if row.decision_row_side == "right")
    tie_choice_count = sum(1 for row in parseable_rows if row.decision_row_side == ROW_SIDE_TIE)
    decisive_choice_count = left_choice_count + right_choice_count

    return {
        "parseable_raw_row_count": len(parseable_rows),
        "decisive_raw_row_count": decisive_choice_count,
        "left_choice_count": left_choice_count,
        "right_choice_count": right_choice_count,
        "tie_choice_count": tie_choice_count,
        "left_choice_rate_among_parseable": (
            left_choice_count / len(parseable_rows) if parseable_rows else None
        ),
        "right_choice_rate_among_parseable": (
            right_choice_count / len(parseable_rows) if parseable_rows else None
        ),
        "left_choice_rate_among_decisive": (
            left_choice_count / decisive_choice_count if decisive_choice_count > 0 else None
        ),
        "right_choice_rate_among_decisive": (
            right_choice_count / decisive_choice_count if decisive_choice_count > 0 else None
        ),
    }


def _swap_consistency_summary(
    normalized_rows: Sequence[PairwiseNormalizedDecisionRow],
    *,
    pair_family: str,
) -> dict[str, Any]:
    family_rows = tuple(row for row in normalized_rows if row.pair_family == pair_family)
    eligible_rows = tuple(row for row in family_rows if row.swap_eligible)
    consistent_count = sum(1 for row in eligible_rows if row.swap_consistent is True)
    inconsistent_count = sum(1 for row in eligible_rows if row.swap_consistent is False)
    return {
        "logical_comparison_count": len(family_rows),
        "eligible_logical_comparison_count": len(eligible_rows),
        "consistent_logical_comparison_count": consistent_count,
        "inconsistent_logical_comparison_count": inconsistent_count,
        "swap_consistency_rate": (
            consistent_count / len(eligible_rows) if eligible_rows else None
        ),
    }


def _logical_tie_rate_summary(
    normalized_rows: Sequence[PairwiseNormalizedDecisionRow],
    *,
    pair_family: str,
) -> dict[str, Any]:
    family_rows = tuple(row for row in normalized_rows if row.pair_family == pair_family)
    if pair_family == "primary":
        valid_rows = tuple(row for row in family_rows if row.valid_for_primary_metrics)
    else:
        valid_rows = tuple(row for row in family_rows if row.valid_for_control_metrics)
    tie_count = sum(1 for row in valid_rows if row.normalized_outcome == ROW_SIDE_TIE)
    return {
        "valid_logical_comparison_count": len(valid_rows),
        "tie_count": tie_count,
        "tie_rate": tie_count / len(valid_rows) if valid_rows else None,
    }


def _test_retest_summary(
    *,
    normalized_rows: Sequence[PairwiseNormalizedDecisionRow],
    selected_group_ids: Sequence[str],
    requested_fraction: float,
) -> dict[str, Any]:
    initial_map = {
        row.comparison_group_id: row
        for row in normalized_rows
        if row.pair_family == "primary" and row.evaluation_pass == "initial"
    }
    retest_map = {
        row.comparison_group_id: row
        for row in normalized_rows
        if row.pair_family == "primary" and row.evaluation_pass == "retest"
    }

    compared_count = 0
    agreement_count = 0
    initial_invalid_count = 0
    retest_invalid_count = 0
    for comparison_group_id in selected_group_ids:
        initial_row = initial_map.get(comparison_group_id)
        retest_row = retest_map.get(comparison_group_id)
        if initial_row is None or initial_row.normalized_outcome is None:
            initial_invalid_count += 1
            continue
        if retest_row is None or retest_row.normalized_outcome is None:
            retest_invalid_count += 1
            continue
        compared_count += 1
        if initial_row.normalized_outcome == retest_row.normalized_outcome:
            agreement_count += 1

    return {
        "requested_fraction": requested_fraction,
        "selected_logical_comparison_count": len(selected_group_ids),
        "compared_logical_comparison_count": compared_count,
        "agreement_count": agreement_count,
        "disagreement_count": compared_count - agreement_count,
        "agreement_rate": agreement_count / compared_count if compared_count > 0 else None,
        "initial_invalid_or_missing_count": initial_invalid_count,
        "retest_invalid_or_missing_count": retest_invalid_count,
    }


def _cluster_aware_primary_summary(
    normalized_rows: Sequence[PairwiseNormalizedDecisionRow],
) -> dict[str, Any]:
    primary_rows = tuple(
        row
        for row in normalized_rows
        if row.pair_family == "primary" and row.evaluation_pass == "initial"
    )
    cluster_ids = sorted({row.generated_review_id for row in primary_rows})

    valid_rows_by_cluster: dict[str, list[PairwiseNormalizedDecisionRow]] = defaultdict(list)
    for row in primary_rows:
        if row.valid_for_primary_metrics:
            valid_rows_by_cluster[row.generated_review_id].append(row)

    valid_cluster_ids = sorted(valid_rows_by_cluster)
    valid_counts = [len(rows) for rows in valid_rows_by_cluster.values()]
    cluster_level_w: list[float] = []
    cluster_level_t: list[float] = []
    cluster_level_h: list[float] = []
    for cluster_rows in valid_rows_by_cluster.values():
        valid_count = len(cluster_rows)
        generated_win_count = sum(1 for row in cluster_rows if row.normalized_outcome == "generated_win")
        tie_count = sum(1 for row in cluster_rows if row.normalized_outcome == ROW_SIDE_TIE)
        w = generated_win_count / valid_count
        t = tie_count / valid_count
        cluster_level_w.append(w)
        cluster_level_t.append(t)
        cluster_level_h.append(compute_pairwise_h(w, t) or 0.0)

    return {
        "cluster_unit": "generated_review_id",
        "cluster_count": len(cluster_ids),
        "valid_cluster_count": len(valid_cluster_ids),
        "clusters_without_valid_comparisons_count": len(cluster_ids) - len(valid_cluster_ids),
        "total_valid_logical_comparison_count": sum(valid_counts),
        "min_valid_comparisons_per_cluster": min(valid_counts) if valid_counts else 0,
        "mean_valid_comparisons_per_cluster": mean(valid_counts) if valid_counts else None,
        "max_valid_comparisons_per_cluster": max(valid_counts) if valid_counts else 0,
        "cluster_level_mean_W": mean(cluster_level_w) if cluster_level_w else None,
        "cluster_level_mean_T": mean(cluster_level_t) if cluster_level_t else None,
        "cluster_level_mean_H": mean(cluster_level_h) if cluster_level_h else None,
    }


def _stable_group_rank(global_seed: int, comparison_group_id: str) -> int:
    payload = f"{global_seed}:{comparison_group_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)
