from __future__ import annotations

from typing import Any, Sequence

DEFAULT_SINGLE_JUDGE_THRESHOLD = 0.5
DEFAULT_ECE_BIN_COUNT = 10
JUDGE_LABEL_TO_ID = {"human": 0, "generated": 1}
JUDGE_ID_TO_LABEL = {value: key for key, value in JUDGE_LABEL_TO_ID.items()}


def compute_single_judge_metrics(
    true_label_ids: Sequence[int],
    prob_generated: Sequence[float | None],
    *,
    threshold: float = DEFAULT_SINGLE_JUDGE_THRESHOLD,
    ece_bin_count: int = DEFAULT_ECE_BIN_COUNT,
) -> dict[str, Any]:
    if not true_label_ids:
        raise ValueError("single-judge metrics require at least one test example")
    if len(true_label_ids) != len(prob_generated):
        raise ValueError("single-judge metric inputs must have the same length")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("single-judge threshold must be between 0 and 1")
    if ece_bin_count <= 0:
        raise ValueError("single-judge ECE bin count must be positive")

    total_count = len(true_label_ids)
    human_test_count = sum(1 for label_id in true_label_ids if label_id == JUDGE_LABEL_TO_ID["human"])
    generated_test_count = sum(1 for label_id in true_label_ids if label_id == JUDGE_LABEL_TO_ID["generated"])
    parse_success_count = sum(1 for probability in prob_generated if probability is not None)

    valid_true_label_ids: list[int] = []
    valid_prob_generated: list[float] = []
    for label_id, probability in zip(true_label_ids, prob_generated):
        if probability is None:
            continue
        _validate_probability(probability, context="prob_generated")
        valid_true_label_ids.append(label_id)
        valid_prob_generated.append(probability)

    metrics: dict[str, Any] = {
        "label_mapping": dict(JUDGE_LABEL_TO_ID),
        "positive_label": JUDGE_ID_TO_LABEL[JUDGE_LABEL_TO_ID["generated"]],
        "test_row_count": total_count,
        "human_test_count": human_test_count,
        "generated_test_count": generated_test_count,
        "parse_success_count": parse_success_count,
        "parse_success_rate": _safe_divide(parse_success_count, total_count),
        "scored_row_count": len(valid_true_label_ids),
        "dropped_parse_failure_count": total_count - parse_success_count,
        "threshold_used": threshold,
        "ece_bin_count": ece_bin_count,
        "ece_empty_bin_policy": "ignored_with_zero_weight",
    }

    if not valid_true_label_ids:
        metrics.update(
            {
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "auroc": None,
                "auroc_note": "AUROC is undefined because no parseable single-judge probabilities were available.",
                "brier_score": None,
                "ece": None,
                "confusion_matrix": None,
                "metrics_note": (
                    "All single-judge rows failed parsing; thresholded and probabilistic metrics were not computed."
                ),
            }
        )
        return metrics

    positive_label_id = JUDGE_LABEL_TO_ID["generated"]
    negative_label_id = JUDGE_LABEL_TO_ID["human"]
    pred_label_ids = [
        positive_label_id if probability >= threshold else negative_label_id
        for probability in valid_prob_generated
    ]

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0
    for truth, prediction in zip(valid_true_label_ids, pred_label_ids):
        if truth == positive_label_id and prediction == positive_label_id:
            true_positive += 1
        elif truth == negative_label_id and prediction == negative_label_id:
            true_negative += 1
        elif truth == negative_label_id and prediction == positive_label_id:
            false_positive += 1
        elif truth == positive_label_id and prediction == negative_label_id:
            false_negative += 1
        else:
            raise ValueError(
                f"single-judge metrics received an unexpected label id pair: truth={truth}, prediction={prediction}"
            )

    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)
    accuracy = _safe_divide(true_positive + true_negative, len(valid_true_label_ids))
    auroc, auroc_note = _compute_binary_auroc(
        valid_true_label_ids,
        valid_prob_generated,
        positive_label_id=positive_label_id,
    )
    brier_score = sum(
        (probability - float(label_id)) ** 2
        for label_id, probability in zip(valid_true_label_ids, valid_prob_generated)
    ) / len(valid_true_label_ids)
    ece = compute_expected_calibration_error(
        valid_true_label_ids,
        valid_prob_generated,
        bin_count=ece_bin_count,
    )

    metrics.update(
        {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auroc": auroc,
            "auroc_note": auroc_note,
            "brier_score": brier_score,
            "ece": ece,
            "confusion_matrix": {
                "true_negative": true_negative,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "true_positive": true_positive,
            },
        }
    )
    if parse_success_count != total_count:
        metrics["metrics_note"] = (
            f"Thresholded and probabilistic metrics were computed on {len(valid_true_label_ids)} parseable rows; "
            f"{total_count - parse_success_count} rows were excluded because probability parsing failed."
        )
    else:
        metrics["metrics_note"] = None

    return metrics


def compute_expected_calibration_error(
    true_label_ids: Sequence[int],
    prob_generated: Sequence[float],
    *,
    bin_count: int = DEFAULT_ECE_BIN_COUNT,
) -> float:
    if not true_label_ids:
        raise ValueError("ECE requires at least one probability")
    if len(true_label_ids) != len(prob_generated):
        raise ValueError("ECE inputs must have the same length")
    if bin_count <= 0:
        raise ValueError("ECE bin count must be positive")

    total_count = len(true_label_ids)
    ece = 0.0
    for bin_index in range(bin_count):
        lower = bin_index / bin_count
        upper = (bin_index + 1) / bin_count
        in_bin: list[tuple[int, float]] = []
        for label_id, probability in zip(true_label_ids, prob_generated):
            _validate_probability(probability, context="prob_generated")
            upper_ok = probability <= upper if bin_index == bin_count - 1 else probability < upper
            if probability >= lower and upper_ok:
                in_bin.append((label_id, probability))
        if not in_bin:
            continue

        avg_probability = sum(probability for _, probability in in_bin) / len(in_bin)
        avg_label = sum(float(label_id) for label_id, _ in in_bin) / len(in_bin)
        ece += (len(in_bin) / total_count) * abs(avg_probability - avg_label)
    return ece


def compute_pairwise_h(win_rate: float | None, tie_rate: float | None) -> float | None:
    if win_rate is None or tie_rate is None:
        return None
    return win_rate + (0.5 * tie_rate)


def build_pairwise_primary_metrics(
    *,
    primary_raw_row_count: int,
    primary_logical_comparison_count: int,
    primary_parse_success_count: int,
    primary_swap_consistency_eligible_count: int,
    primary_swap_consistency_consistent_count: int,
    primary_valid_comparison_count: int,
    generated_win_count: int,
    human_win_count: int,
    tie_count: int,
) -> dict[str, Any]:
    valid_denominator = primary_valid_comparison_count
    win_rate = _safe_divide(generated_win_count, valid_denominator) if valid_denominator > 0 else None
    tie_rate = _safe_divide(tie_count, valid_denominator) if valid_denominator > 0 else None
    human_win_rate = _safe_divide(human_win_count, valid_denominator) if valid_denominator > 0 else None

    return {
        "unit_definitions": {
            "raw_row": "one executed judge input row",
            "logical_comparison": "one underlying matchup represented by one unswapped row and one swapped row",
        },
        "primary_raw_row_count": primary_raw_row_count,
        "primary_logical_comparison_count": primary_logical_comparison_count,
        "primary_valid_comparison_count": primary_valid_comparison_count,
        "primary_parse_success_count": primary_parse_success_count,
        "primary_parse_success_denominator": primary_raw_row_count,
        "primary_parse_success_rate": _safe_divide(primary_parse_success_count, primary_raw_row_count),
        "primary_swap_consistency_eligible_count": primary_swap_consistency_eligible_count,
        "primary_swap_consistency_consistent_count": primary_swap_consistency_consistent_count,
        "primary_swap_consistency_rate": (
            _safe_divide(primary_swap_consistency_consistent_count, primary_swap_consistency_eligible_count)
            if primary_swap_consistency_eligible_count > 0
            else None
        ),
        "primary_generated_win_count": generated_win_count,
        "primary_human_win_count": human_win_count,
        "primary_tie_count": tie_count,
        "primary_tie_rate_denominator": valid_denominator,
        "primary_tie_rate": tie_rate,
        "W_denominator": valid_denominator,
        "T_denominator": valid_denominator,
        "H_denominator": valid_denominator,
        "W": win_rate,
        "T": tie_rate,
        "H": compute_pairwise_h(win_rate, tie_rate),
        "human_win_rate": human_win_rate,
    }


def build_pairwise_control_family_metrics(
    *,
    family_name: str,
    raw_row_count: int,
    logical_comparison_count: int,
    parse_success_count: int,
    valid_comparison_count: int,
    swap_consistency_eligible_count: int,
    swap_consistency_consistent_count: int,
    tie_count: int,
    first_review_win_count: int,
    second_review_win_count: int,
    position_bias_summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "pair_family": family_name,
        "unit_definitions": {
            "raw_row": "one executed judge input row",
            "logical_comparison": "one underlying matchup represented by one unswapped row and one swapped row",
        },
        "raw_row_count": raw_row_count,
        "logical_comparison_count": logical_comparison_count,
        "valid_logical_comparison_count": valid_comparison_count,
        "parse_success_count": parse_success_count,
        "parse_success_denominator": raw_row_count,
        "parse_success_rate": _safe_divide(parse_success_count, raw_row_count),
        "swap_consistency_eligible_count": swap_consistency_eligible_count,
        "swap_consistency_consistent_count": swap_consistency_consistent_count,
        "swap_consistency_rate": (
            _safe_divide(swap_consistency_consistent_count, swap_consistency_eligible_count)
            if swap_consistency_eligible_count > 0
            else None
        ),
        "tie_count": tie_count,
        "tie_rate_denominator": valid_comparison_count,
        "tie_rate": _safe_divide(tie_count, valid_comparison_count) if valid_comparison_count > 0 else None,
        "first_review_win_count": first_review_win_count,
        "second_review_win_count": second_review_win_count,
        "position_bias": position_bias_summary,
    }


def _validate_probability(probability: float, *, context: str) -> None:
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"{context} must be between 0 and 1; found {probability!r}")


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _compute_binary_auroc(
    true_label_ids: Sequence[int],
    scores: Sequence[float],
    *,
    positive_label_id: int,
) -> tuple[float | None, str | None]:
    positive_count = sum(1 for label_id in true_label_ids if label_id == positive_label_id)
    negative_count = len(true_label_ids) - positive_count
    if positive_count == 0 or negative_count == 0:
        return None, "AUROC is undefined because the parseable prediction subset contains only one label class."

    indexed_scores = list(enumerate(scores))
    indexed_scores.sort(key=lambda item: item[1])

    ranks = [0.0] * len(scores)
    start = 0
    while start < len(indexed_scores):
        end = start + 1
        while end < len(indexed_scores) and indexed_scores[end][1] == indexed_scores[start][1]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        for position in range(start, end):
            original_index, _ = indexed_scores[position]
            ranks[original_index] = average_rank
        start = end

    positive_rank_sum = sum(
        ranks[index]
        for index, label_id in enumerate(true_label_ids)
        if label_id == positive_label_id
    )
    auc = (positive_rank_sum - (positive_count * (positive_count + 1) / 2.0)) / (positive_count * negative_count)
    return auc, None
