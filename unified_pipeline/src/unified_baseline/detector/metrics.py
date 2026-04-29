from __future__ import annotations

from typing import Any, Sequence

from .xlmr_model import DETECTOR_ID_TO_LABEL, DETECTOR_LABEL_TO_ID


def compute_detector_metrics(
    true_label_ids: Sequence[int],
    pred_label_ids: Sequence[int],
    prob_generated: Sequence[float],
) -> dict[str, Any]:
    if not true_label_ids:
        raise ValueError("detector metrics require at least one test example")
    if len(true_label_ids) != len(pred_label_ids) or len(true_label_ids) != len(prob_generated):
        raise ValueError("detector metric inputs must have the same length")

    positive_label_id = DETECTOR_LABEL_TO_ID["generated"]
    negative_label_id = DETECTOR_LABEL_TO_ID["human"]

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0

    for truth, prediction in zip(true_label_ids, pred_label_ids):
        if truth == positive_label_id and prediction == positive_label_id:
            true_positive += 1
        elif truth == negative_label_id and prediction == negative_label_id:
            true_negative += 1
        elif truth == negative_label_id and prediction == positive_label_id:
            false_positive += 1
        elif truth == positive_label_id and prediction == negative_label_id:
            false_negative += 1
        else:
            raise ValueError(f"detector metrics received an unexpected label id pair: truth={truth}, prediction={prediction}")

    total_count = len(true_label_ids)
    human_test_count = sum(1 for label_id in true_label_ids if label_id == negative_label_id)
    generated_test_count = sum(1 for label_id in true_label_ids if label_id == positive_label_id)

    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)
    accuracy = _safe_divide(true_positive + true_negative, total_count)
    auroc, auroc_note = _compute_binary_auroc(true_label_ids, prob_generated, positive_label_id=positive_label_id)
    pr_auc, pr_auc_note = _compute_binary_average_precision(
        true_label_ids,
        prob_generated,
        positive_label_id=positive_label_id,
    )

    return {
        "label_mapping": dict(DETECTOR_LABEL_TO_ID),
        "positive_label": DETECTOR_ID_TO_LABEL[positive_label_id],
        "test_row_count": total_count,
        "human_test_count": human_test_count,
        "generated_test_count": generated_test_count,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auroc": auroc,
        "auroc_note": auroc_note,
        "roc_auc": auroc,
        "roc_auc_note": auroc_note,
        "pr_auc": pr_auc,
        "pr_auc_note": pr_auc_note,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "confusion_matrix": {
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        },
    }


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
        return None, "AUROC is undefined because detector_test contains only one label class."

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


def _compute_binary_average_precision(
    true_label_ids: Sequence[int],
    scores: Sequence[float],
    *,
    positive_label_id: int,
) -> tuple[float | None, str | None]:
    positive_count = sum(1 for label_id in true_label_ids if label_id == positive_label_id)
    if positive_count == 0:
        return None, "PR AUC is undefined because detector_test contains no generated rows."

    ranked = sorted(zip(scores, true_label_ids), key=lambda item: item[0], reverse=True)
    true_positive_count = 0
    precision_sum = 0.0
    for rank, (_, label_id) in enumerate(ranked, start=1):
        if label_id == positive_label_id:
            true_positive_count += 1
            precision_sum += true_positive_count / rank
    return precision_sum / positive_count, None
