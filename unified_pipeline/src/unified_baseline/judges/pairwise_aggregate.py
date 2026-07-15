from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


PAIRWISE_RAW_DECISION_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "comparison_group_id",
    "pair_family",
    "evaluation_pass",
    "swap_flag",
    "k_index",
    "anchor_review_id",
    "generated_review_id",
    "human_review_id",
    "left_review_id",
    "right_review_id",
    "left_label",
    "right_label",
    "raw_judge_output",
    "parse_success",
    "parse_error",
    "decision_raw",
    "decision_row_side",
    "decision_target_review_id",
    "ai_probability_a",
    "ai_probability_b",
    "confidence",
    "rationale",
    "judge_backend",
    "judge_prompt_name",
    "judge_prompt_version",
    "language",
    "domain",
    "sentiment",
)

PAIRWISE_NORMALIZED_DECISION_COLUMNS: tuple[str, ...] = (
    "comparison_group_id",
    "pair_family",
    "evaluation_pass",
    "generated_review_id",
    "human_review_id",
    "unswapped_first_review_id",
    "unswapped_second_review_id",
    "k_index",
    "raw_row_count",
    "parsed_row_count",
    "swap_eligible",
    "swap_consistent",
    "normalized_outcome",
    "valid_for_primary_metrics",
    "valid_for_control_metrics",
    "winner_review_id",
    "loser_review_id",
    "invalid_reason",
)

ROW_SIDE_LEFT = "left"
ROW_SIDE_RIGHT = "right"
ROW_SIDE_TIE = "tie"
UNSWAPPED_SIDE_FIRST = "first"
UNSWAPPED_SIDE_SECOND = "second"
UNSWAPPED_SIDE_TIE = "tie"
PRIMARY_GENERATED_WIN = "generated_win"
PRIMARY_HUMAN_WIN = "human_win"
CONTROL_FIRST_WIN = "first_review_win"
CONTROL_SECOND_WIN = "second_review_win"


@dataclass(frozen=True, slots=True)
class PairwiseRawDecisionRow:
    pair_id: str
    comparison_group_id: str
    pair_family: str
    evaluation_pass: str
    swap_flag: bool
    k_index: int
    anchor_review_id: str
    generated_review_id: str
    human_review_id: str
    left_review_id: str
    right_review_id: str
    left_label: str
    right_label: str
    raw_judge_output: str
    parse_success: bool
    parse_error: str | None
    decision_raw: str | None
    decision_row_side: str | None
    decision_target_review_id: str | None
    ai_probability_a: float | None
    ai_probability_b: float | None
    confidence: float | None
    rationale: str | None
    judge_backend: str
    judge_prompt_name: str
    judge_prompt_version: str
    language: str
    domain: str
    sentiment: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "comparison_group_id": self.comparison_group_id,
            "pair_family": self.pair_family,
            "evaluation_pass": self.evaluation_pass,
            "swap_flag": "true" if self.swap_flag else "false",
            "k_index": self.k_index,
            "anchor_review_id": self.anchor_review_id,
            "generated_review_id": self.generated_review_id,
            "human_review_id": self.human_review_id,
            "left_review_id": self.left_review_id,
            "right_review_id": self.right_review_id,
            "left_label": self.left_label,
            "right_label": self.right_label,
            "raw_judge_output": self.raw_judge_output,
            "parse_success": "true" if self.parse_success else "false",
            "parse_error": self.parse_error,
            "decision_raw": self.decision_raw,
            "decision_row_side": self.decision_row_side,
            "decision_target_review_id": self.decision_target_review_id,
            "ai_probability_a": self.ai_probability_a,
            "ai_probability_b": self.ai_probability_b,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "judge_backend": self.judge_backend,
            "judge_prompt_name": self.judge_prompt_name,
            "judge_prompt_version": self.judge_prompt_version,
            "language": self.language,
            "domain": self.domain,
            "sentiment": self.sentiment,
        }


@dataclass(frozen=True, slots=True)
class PairwiseNormalizedDecisionRow:
    comparison_group_id: str
    pair_family: str
    evaluation_pass: str
    generated_review_id: str
    human_review_id: str
    unswapped_first_review_id: str
    unswapped_second_review_id: str
    k_index: int
    raw_row_count: int
    parsed_row_count: int
    swap_eligible: bool
    swap_consistent: bool | None
    normalized_outcome: str | None
    valid_for_primary_metrics: bool
    valid_for_control_metrics: bool
    winner_review_id: str | None
    loser_review_id: str | None
    invalid_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_group_id": self.comparison_group_id,
            "pair_family": self.pair_family,
            "evaluation_pass": self.evaluation_pass,
            "generated_review_id": self.generated_review_id,
            "human_review_id": self.human_review_id,
            "unswapped_first_review_id": self.unswapped_first_review_id,
            "unswapped_second_review_id": self.unswapped_second_review_id,
            "k_index": self.k_index,
            "raw_row_count": self.raw_row_count,
            "parsed_row_count": self.parsed_row_count,
            "swap_eligible": "true" if self.swap_eligible else "false",
            "swap_consistent": (
                None
                if self.swap_consistent is None
                else ("true" if self.swap_consistent else "false")
            ),
            "normalized_outcome": self.normalized_outcome,
            "valid_for_primary_metrics": "true" if self.valid_for_primary_metrics else "false",
            "valid_for_control_metrics": "true" if self.valid_for_control_metrics else "false",
            "winner_review_id": self.winner_review_id,
            "loser_review_id": self.loser_review_id,
            "invalid_reason": self.invalid_reason,
        }


def write_pairwise_raw_decisions_csv(path: Path, rows: Iterable[PairwiseRawDecisionRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PAIRWISE_RAW_DECISION_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


def write_pairwise_normalized_decisions_csv(path: Path, rows: Iterable[PairwiseNormalizedDecisionRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PAIRWISE_NORMALIZED_DECISION_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


def aggregate_pairwise_decisions(
    raw_rows: Sequence[PairwiseRawDecisionRow],
) -> tuple[PairwiseNormalizedDecisionRow, ...]:
    grouped_rows: dict[tuple[str, str], list[PairwiseRawDecisionRow]] = defaultdict(list)
    for row in raw_rows:
        grouped_rows[(row.evaluation_pass, row.comparison_group_id)].append(row)

    normalized_rows: list[PairwiseNormalizedDecisionRow] = []
    for evaluation_pass, comparison_group_id in sorted(grouped_rows.keys()):
        group_rows = sorted(grouped_rows[(evaluation_pass, comparison_group_id)], key=lambda row: (row.swap_flag, row.pair_id))
        normalized_rows.append(_aggregate_one_group(group_rows))
    return tuple(normalized_rows)


def _aggregate_one_group(group_rows: Sequence[PairwiseRawDecisionRow]) -> PairwiseNormalizedDecisionRow:
    first_row = group_rows[0]
    unswapped_row = next((row for row in group_rows if not row.swap_flag), None)
    swapped_row = next((row for row in group_rows if row.swap_flag), None)
    raw_row_count = len(group_rows)
    parsed_row_count = sum(1 for row in group_rows if row.parse_success)

    swap_eligible = unswapped_row is not None and swapped_row is not None and unswapped_row.parse_success and swapped_row.parse_success
    swap_consistent: bool | None = None
    normalized_outcome: str | None = None
    winner_review_id: str | None = None
    loser_review_id: str | None = None
    invalid_reason: str | None = None

    if unswapped_row is None or swapped_row is None:
        invalid_reason = "missing_swapped_or_unswapped_row"
    elif not unswapped_row.parse_success or not swapped_row.parse_success:
        invalid_reason = "parse_failure_in_swap_pair"
    else:
        unswapped_side = _decision_to_unswapped_side(unswapped_row)
        swapped_side = _decision_to_unswapped_side(swapped_row)
        if unswapped_side is None or swapped_side is None:
            invalid_reason = "unrecognized_row_side"
        else:
            swap_consistent = unswapped_side == swapped_side
            if not swap_consistent:
                invalid_reason = "swap_inconsistent"
            else:
                winner_review_id, loser_review_id = _winner_and_loser_for_unswapped_side(
                    unswapped_side,
                    first_review_id=first_row.generated_review_id,
                    second_review_id=first_row.human_review_id,
                )
                normalized_outcome = _normalized_outcome_for_family(
                    pair_family=first_row.pair_family,
                    unswapped_side=unswapped_side,
                )

    valid_for_primary_metrics = first_row.pair_family == "primary" and normalized_outcome in {
        PRIMARY_GENERATED_WIN,
        PRIMARY_HUMAN_WIN,
        ROW_SIDE_TIE,
    }
    valid_for_control_metrics = first_row.pair_family.startswith("control_") and normalized_outcome in {
        CONTROL_FIRST_WIN,
        CONTROL_SECOND_WIN,
        ROW_SIDE_TIE,
    }

    return PairwiseNormalizedDecisionRow(
        comparison_group_id=first_row.comparison_group_id,
        pair_family=first_row.pair_family,
        evaluation_pass=first_row.evaluation_pass,
        generated_review_id=first_row.generated_review_id,
        human_review_id=first_row.human_review_id,
        unswapped_first_review_id=first_row.generated_review_id,
        unswapped_second_review_id=first_row.human_review_id,
        k_index=first_row.k_index,
        raw_row_count=raw_row_count,
        parsed_row_count=parsed_row_count,
        swap_eligible=swap_eligible,
        swap_consistent=swap_consistent,
        normalized_outcome=normalized_outcome,
        valid_for_primary_metrics=valid_for_primary_metrics,
        valid_for_control_metrics=valid_for_control_metrics,
        winner_review_id=winner_review_id,
        loser_review_id=loser_review_id,
        invalid_reason=invalid_reason,
    )


def _decision_to_unswapped_side(row: PairwiseRawDecisionRow) -> str | None:
    if not row.parse_success:
        return None
    if row.decision_row_side == ROW_SIDE_TIE:
        return UNSWAPPED_SIDE_TIE
    if row.decision_row_side == ROW_SIDE_LEFT:
        return UNSWAPPED_SIDE_SECOND if row.swap_flag else UNSWAPPED_SIDE_FIRST
    if row.decision_row_side == ROW_SIDE_RIGHT:
        return UNSWAPPED_SIDE_FIRST if row.swap_flag else UNSWAPPED_SIDE_SECOND
    return None


def _winner_and_loser_for_unswapped_side(
    unswapped_side: str,
    *,
    first_review_id: str,
    second_review_id: str,
) -> tuple[str | None, str | None]:
    if unswapped_side == UNSWAPPED_SIDE_FIRST:
        return first_review_id, second_review_id
    if unswapped_side == UNSWAPPED_SIDE_SECOND:
        return second_review_id, first_review_id
    return None, None


def _normalized_outcome_for_family(*, pair_family: str, unswapped_side: str) -> str | None:
    if unswapped_side == UNSWAPPED_SIDE_TIE:
        return ROW_SIDE_TIE
    if pair_family == "primary":
        if unswapped_side == UNSWAPPED_SIDE_FIRST:
            return PRIMARY_GENERATED_WIN
        if unswapped_side == UNSWAPPED_SIDE_SECOND:
            return PRIMARY_HUMAN_WIN
        return None
    if pair_family.startswith("control_"):
        if unswapped_side == UNSWAPPED_SIDE_FIRST:
            return CONTROL_FIRST_WIN
        if unswapped_side == UNSWAPPED_SIDE_SECOND:
            return CONTROL_SECOND_WIN
        return None
    return None
