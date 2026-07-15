from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..data.preprocess import normalize_text
from ..data.schema import CanonicalReviewRow, GeneratedReviewRow


@dataclass(frozen=True, slots=True)
class LeakageCheckResult:
    matches_exemplar_exact: bool
    matches_human_train_exact: bool
    matches_human_test_exact: bool
    matches_any_human_exact: bool


def _normalized_exact_text(text: str | None) -> str:
    return normalize_text(text) or ""


def _exact_text_set(rows: Sequence[CanonicalReviewRow]) -> set[str]:
    return {_normalized_exact_text(row.text) for row in rows}


def check_leakage_rows(
    train_rows: Sequence[GeneratedReviewRow],
    test_rows: Sequence[GeneratedReviewRow],
    exemplar_rows: Sequence[CanonicalReviewRow],
    human_train_rows: Sequence[CanonicalReviewRow],
    human_test_rows: Sequence[CanonicalReviewRow],
) -> tuple[tuple[LeakageCheckResult, ...], tuple[LeakageCheckResult, ...]]:
    exemplar_texts = _exact_text_set(exemplar_rows)
    human_train_texts = _exact_text_set(human_train_rows)
    human_test_texts = _exact_text_set(human_test_rows)

    train_results = tuple(
        _check_row_leakage(row.text, exemplar_texts, human_train_texts, human_test_texts)
        for row in train_rows
    )
    test_results = tuple(
        _check_row_leakage(row.text, exemplar_texts, human_train_texts, human_test_texts)
        for row in test_rows
    )
    return train_results, test_results


def _check_row_leakage(
    text: str | None,
    exemplar_texts: set[str],
    human_train_texts: set[str],
    human_test_texts: set[str],
) -> LeakageCheckResult:
    normalized = _normalized_exact_text(text)
    matches_exemplar_exact = normalized in exemplar_texts
    matches_human_train_exact = normalized in human_train_texts
    matches_human_test_exact = normalized in human_test_texts
    matches_any_human_exact = (
        matches_exemplar_exact or matches_human_train_exact or matches_human_test_exact
    )
    return LeakageCheckResult(
        matches_exemplar_exact=matches_exemplar_exact,
        matches_human_train_exact=matches_human_train_exact,
        matches_human_test_exact=matches_human_test_exact,
        matches_any_human_exact=matches_any_human_exact,
    )
