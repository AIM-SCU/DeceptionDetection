from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..data.schema import CanonicalReviewRow, GeneratedReviewRow
from .language_checks import LanguageCheckResult
from .schema_checks import SchemaCheckResult

MIN_UNIQUE_GENERATED_TEST_RATIO = 0.50
MIN_UNIQUE_GENERATED_TEST_COUNT = 25

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class DetectorGateInputRow:
    review_id: str
    text: str | None
    split: str
    usable: bool
    has_required_fields: bool
    is_blank_text: bool
    language_warning: bool = False


@dataclass(frozen=True, slots=True)
class DetectorGateRowStatus:
    review_id: str
    usable_for_detector: bool
    detector_exclusion_reason: str | None


@dataclass(frozen=True, slots=True)
class DetectorGateResult:
    train_statuses: tuple[DetectorGateRowStatus, ...]
    test_statuses: tuple[DetectorGateRowStatus, ...]
    report: dict[str, Any]

    @property
    def detector_validity_status(self) -> str:
        return str(self.report.get("detector_validity_status", "invalid"))

    def status_by_review_id(self, split: str) -> dict[str, DetectorGateRowStatus]:
        statuses = self.train_statuses if split == "train" else self.test_statuses
        return {status.review_id: status for status in statuses}


def detector_normalized_text(text: Any) -> str:
    normalized = "" if text is None else str(text).strip().casefold()
    return _WHITESPACE_RE.sub(" ", normalized)


def gate_input_rows_from_generated_results(
    rows: Sequence[GeneratedReviewRow],
    schema_results: Sequence[SchemaCheckResult],
    language_results: Sequence[LanguageCheckResult] | None = None,
) -> tuple[DetectorGateInputRow, ...]:
    if len(rows) != len(schema_results):
        raise ValueError("generated rows and schema results must have the same length")
    if language_results is not None and len(rows) != len(language_results):
        raise ValueError("generated rows and language results must have the same length")
    return tuple(
        DetectorGateInputRow(
            review_id=row.review_id,
            text=row.text,
            split=row.split,
            usable=schema_result.usable,
            has_required_fields=schema_result.has_required_fields,
            is_blank_text=schema_result.is_blank_text,
            language_warning=_language_warning(language_results[index]) if language_results is not None else False,
        )
        for index, (row, schema_result) in enumerate(zip(rows, schema_results))
    )


def gate_input_rows_from_integrity_rows(rows: Sequence[Any]) -> tuple[DetectorGateInputRow, ...]:
    return tuple(
        DetectorGateInputRow(
            review_id=str(row.review_id),
            text=row.text,
            split=str(row.split),
            usable=bool(row.usable),
            has_required_fields=bool(row.has_required_fields),
            is_blank_text=bool(row.is_blank_text),
            language_warning=bool(
                getattr(row, "unexpected_script_present", False)
                or (
                    getattr(row, "language_check_applied", False)
                    and getattr(row, "language_check_pass", True) is False
                )
            ),
        )
        for row in rows
    )


def evaluate_detector_gate(
    *,
    train_rows: Sequence[DetectorGateInputRow],
    test_rows: Sequence[DetectorGateInputRow],
    exemplar_rows: Sequence[CanonicalReviewRow],
    human_train_rows: Sequence[CanonicalReviewRow],
    human_test_rows: Sequence[CanonicalReviewRow],
    run_id: str | None = None,
    run_root: Path | str | None = None,
    language: str | None = None,
    generator_backend: str | None = None,
    min_unique_generated_test_ratio: float = MIN_UNIQUE_GENERATED_TEST_RATIO,
    min_unique_generated_test_count: int = MIN_UNIQUE_GENERATED_TEST_COUNT,
    timestamp: str | None = None,
) -> DetectorGateResult:
    train_texts = [_nonblank_normalized(row.text) for row in train_rows]
    test_texts = [_nonblank_normalized(row.text) for row in test_rows]
    train_counts = Counter(text for text in train_texts if text)
    test_counts = Counter(text for text in test_texts if text)
    train_test_overlap_texts = set(train_counts) & set(test_counts)

    human_train_texts = _canonical_text_set(human_train_rows)
    human_test_texts = _canonical_text_set(human_test_rows)
    exemplar_texts = _canonical_text_set(exemplar_rows)
    human_train_test_overlap_texts = human_train_texts & human_test_texts
    human_texts = human_train_texts | human_test_texts | exemplar_texts

    train_statuses = _build_split_statuses(
        rows=train_rows,
        normalized_texts=train_texts,
        split_counts=train_counts,
        train_test_overlap_texts=train_test_overlap_texts,
        human_texts=human_texts,
        exemplar_texts=exemplar_texts,
    )
    test_statuses = _build_split_statuses(
        rows=test_rows,
        normalized_texts=test_texts,
        split_counts=test_counts,
        train_test_overlap_texts=train_test_overlap_texts,
        human_texts=human_texts,
        exemplar_texts=exemplar_texts,
    )

    train_unique_count = len(train_counts)
    test_unique_count = len(test_counts)
    train_total = len(train_rows)
    test_total = len(test_rows)
    train_unique_ratio = _ratio(train_unique_count, train_total)
    test_unique_ratio = _ratio(test_unique_count, test_total)

    train_duplicate_count = sum(count - 1 for count in train_counts.values() if count > 1)
    test_duplicate_count = sum(count - 1 for count in test_counts.values() if count > 1)
    generated_vs_human_leakage_count = _count_generated_text_matches(train_texts + test_texts, human_texts)
    generated_vs_exemplar_leakage_count = _count_generated_text_matches(train_texts + test_texts, exemplar_texts)
    language_warning_count = sum(1 for row in tuple(train_rows) + tuple(test_rows) if row.language_warning)

    train_excluded_count = sum(1 for status in train_statuses if not status.usable_for_detector)
    test_excluded_count = sum(1 for status in test_statuses if not status.usable_for_detector)
    train_usable_count = len(train_statuses) - train_excluded_count
    test_usable_count = len(test_statuses) - test_excluded_count

    validity_reasons: list[str] = []
    caution_reasons: list[str] = []
    if human_train_test_overlap_texts:
        validity_reasons.append("human_train_test_overlap")
    if test_total > 0 and test_unique_ratio < min_unique_generated_test_ratio:
        validity_reasons.append("low_unique_generated_test_ratio")
    if test_total >= min_unique_generated_test_count and test_unique_count < min_unique_generated_test_count:
        validity_reasons.append("low_unique_generated_test_count")
    if train_usable_count == 0:
        validity_reasons.append("no_usable_generated_train_rows_for_detector")
    if test_usable_count == 0:
        validity_reasons.append("no_usable_generated_test_rows_for_detector")

    if train_duplicate_count or test_duplicate_count:
        caution_reasons.append("within_split_generated_duplicates_excluded")
    if train_test_overlap_texts:
        caution_reasons.append("generated_train_test_overlap_excluded")
    if generated_vs_human_leakage_count:
        caution_reasons.append("generated_human_exact_leakage_excluded")
    if generated_vs_exemplar_leakage_count:
        caution_reasons.append("generated_exemplar_exact_leakage_excluded")

    if validity_reasons:
        detector_validity_status = "invalid"
        detector_validity_reasons = validity_reasons
    elif caution_reasons:
        detector_validity_status = "caution"
        detector_validity_reasons = caution_reasons
    else:
        detector_validity_status = "valid"
        detector_validity_reasons = []

    report = {
        "run_id": run_id,
        "run_root": str(run_root) if run_root is not None else None,
        "language": language,
        "generator_backend": generator_backend,
        "split_names": {"train": "train", "test": "test", "exemplar": "exemplar"},
        "total_generated_train_rows": train_total,
        "total_generated_test_rows": test_total,
        "unique_generated_train_count": train_unique_count,
        "unique_generated_test_count": test_unique_count,
        "unique_generated_train_ratio": train_unique_ratio,
        "unique_generated_test_ratio": test_unique_ratio,
        "generated_train_duplicate_count": train_duplicate_count,
        "generated_test_duplicate_count": test_duplicate_count,
        "generated_train_test_overlap_count": len(train_test_overlap_texts),
        "generated_train_test_overlap_row_count": _overlap_row_count(train_texts, train_test_overlap_texts)
        + _overlap_row_count(test_texts, train_test_overlap_texts),
        "generated_vs_human_exact_leakage_count": generated_vs_human_leakage_count,
        "generated_vs_exemplar_exact_leakage_count": generated_vs_exemplar_leakage_count,
        "human_train_test_overlap_count": len(human_train_test_overlap_texts),
        "excluded_from_detector_train_count": train_excluded_count,
        "excluded_from_detector_test_count": test_excluded_count,
        "usable_generated_train_for_detector_count": train_usable_count,
        "usable_generated_test_for_detector_count": test_usable_count,
        "language_warning_count": language_warning_count,
        "detector_validity_status": detector_validity_status,
        "detector_validity_reasons": detector_validity_reasons,
        "thresholds": {
            "min_unique_generated_test_ratio": min_unique_generated_test_ratio,
            "min_unique_generated_test_count": min_unique_generated_test_count,
        },
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
    }
    return DetectorGateResult(train_statuses=train_statuses, test_statuses=test_statuses, report=report)


def apply_detector_status_to_flag_rows(
    flag_rows: Sequence[Mapping[str, Any]],
    statuses: Sequence[DetectorGateRowStatus],
) -> tuple[dict[str, Any], ...]:
    if len(flag_rows) != len(statuses):
        raise ValueError("flag rows and detector gate statuses must have the same length")
    updated_rows: list[dict[str, Any]] = []
    for flag_row, status in zip(flag_rows, statuses):
        updated = dict(flag_row)
        updated["usable_for_detector"] = "true" if status.usable_for_detector else "false"
        updated["detector_exclusion_reason"] = status.detector_exclusion_reason
        updated_rows.append(updated)
    return tuple(updated_rows)


def write_detector_leakage_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _build_split_statuses(
    *,
    rows: Sequence[DetectorGateInputRow],
    normalized_texts: Sequence[str],
    split_counts: Counter[str],
    train_test_overlap_texts: set[str],
    human_texts: set[str],
    exemplar_texts: set[str],
) -> tuple[DetectorGateRowStatus, ...]:
    seen_by_split: set[str] = set()
    statuses: list[DetectorGateRowStatus] = []
    for row, normalized_text in zip(rows, normalized_texts):
        reasons: list[str] = []
        if not row.has_required_fields:
            reasons.append("missing_required_fields")
        if row.is_blank_text or not normalized_text:
            reasons.append("blank_text")
        if not row.usable and not reasons:
            reasons.append("not_usable")
        if normalized_text:
            if normalized_text in train_test_overlap_texts:
                reasons.append("generated_train_test_overlap")
            if normalized_text in human_texts:
                reasons.append("generated_human_exact_leakage")
            if normalized_text in exemplar_texts:
                reasons.append("generated_exemplar_exact_leakage")
            if split_counts[normalized_text] > 1:
                if normalized_text in seen_by_split:
                    reasons.append("within_split_generated_duplicate")
                else:
                    seen_by_split.add(normalized_text)

        usable_for_detector = row.usable and not reasons
        statuses.append(
            DetectorGateRowStatus(
                review_id=row.review_id,
                usable_for_detector=usable_for_detector,
                detector_exclusion_reason=";".join(reasons) if reasons else None,
            )
        )
    return tuple(statuses)


def _nonblank_normalized(text: Any) -> str:
    normalized = detector_normalized_text(text)
    return normalized if normalized else ""


def _canonical_text_set(rows: Sequence[CanonicalReviewRow]) -> set[str]:
    return {normalized for row in rows if (normalized := _nonblank_normalized(row.text))}


def _count_generated_text_matches(texts: Sequence[str], reference_texts: set[str]) -> int:
    return sum(1 for text in texts if text and text in reference_texts)


def _overlap_row_count(texts: Sequence[str], overlap_texts: set[str]) -> int:
    return sum(1 for text in texts if text and text in overlap_texts)


def _ratio(count: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return count / total


def _language_warning(result: LanguageCheckResult) -> bool:
    if result.unexpected_script_present is True:
        return True
    return result.language_check_applied and result.language_check_pass is False
