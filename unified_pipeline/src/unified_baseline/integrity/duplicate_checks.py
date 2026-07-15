from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from ..data.preprocess import normalize_text
from ..data.schema import GeneratedReviewRow


@dataclass(frozen=True, slots=True)
class DuplicateCheckResult:
    dup_exact_within_split: bool
    dup_exact_global: bool


def _normalized_exact_text(text: str | None) -> str:
    return normalize_text(text) or ""


def check_duplicate_rows(
    train_rows: Sequence[GeneratedReviewRow],
    test_rows: Sequence[GeneratedReviewRow],
) -> tuple[tuple[DuplicateCheckResult, ...], tuple[DuplicateCheckResult, ...]]:
    train_normalized = [_normalized_exact_text(row.text) for row in train_rows]
    test_normalized = [_normalized_exact_text(row.text) for row in test_rows]

    train_counts = Counter(train_normalized)
    test_counts = Counter(test_normalized)
    global_counts = Counter(train_normalized + test_normalized)

    train_results = tuple(
        DuplicateCheckResult(
            dup_exact_within_split=train_counts[text_key] > 1,
            dup_exact_global=global_counts[text_key] > 1,
        )
        for text_key in train_normalized
    )
    test_results = tuple(
        DuplicateCheckResult(
            dup_exact_within_split=test_counts[text_key] > 1,
            dup_exact_global=global_counts[text_key] > 1,
        )
        for text_key in test_normalized
    )
    return train_results, test_results
