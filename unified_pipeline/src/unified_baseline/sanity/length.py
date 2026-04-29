from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any

from ..generation.length_matching import count_chars, count_words


@dataclass(frozen=True, slots=True)
class LengthObservation:
    text: str
    language: str | None = None
    metadata: dict[str, Any] | None = None


WORD_COUNT_SUMMARY_COLUMNS: tuple[str, ...] = (
    "source_type",
    "split",
    "n",
    "mean_words",
    "median_words",
    "min_words",
    "max_words",
    "mean_chars",
    "median_chars",
    "min_chars",
    "max_chars",
    "length_within_target_range_rate",
    "accepted_by_length_match_rate",
    "accepted_best_out_of_range_count",
    "accepted_best_out_of_range_rate",
    "no_parsed_attempt_count",
    "no_parsed_attempt_rate",
    "mean_length_match_distance_to_range",
)


def summarize_length_observations(
    *,
    source_type: str,
    split: str,
    observations: tuple[LengthObservation, ...],
) -> dict[str, Any]:
    word_counts = [count_words(item.text, language=item.language) for item in observations]
    char_counts = [count_chars(item.text) for item in observations]
    metadata_items = [item.metadata or {} for item in observations]

    summary: dict[str, Any] = {
        "source_type": source_type,
        "split": split,
        "n": len(observations),
        "mean_words": _mean(word_counts),
        "median_words": _median(word_counts),
        "min_words": min(word_counts) if word_counts else None,
        "max_words": max(word_counts) if word_counts else None,
        "mean_chars": _mean(char_counts),
        "median_chars": _median(char_counts),
        "min_chars": min(char_counts) if char_counts else None,
        "max_chars": max(char_counts) if char_counts else None,
        "length_within_target_range_rate": None,
        "accepted_by_length_match_rate": None,
        "accepted_best_out_of_range_count": None,
        "accepted_best_out_of_range_rate": None,
        "no_parsed_attempt_count": None,
        "no_parsed_attempt_rate": None,
        "mean_length_match_distance_to_range": None,
    }

    if source_type != "ai_generated" or not observations:
        return summary

    summary["length_within_target_range_rate"] = _bool_rate(
        metadata_items,
        "length_within_target_range",
    )
    summary["accepted_by_length_match_rate"] = _bool_rate(
        metadata_items,
        "accepted_by_length_match",
    )

    statuses = [
        str(metadata.get("length_match_final_status"))
        for metadata in metadata_items
        if metadata.get("length_match_final_status") is not None
    ]
    if statuses:
        accepted_best_count = sum(1 for status in statuses if status == "accepted_best_out_of_range")
        no_parsed_count = sum(1 for status in statuses if status == "no_parsed_attempt")
        summary["accepted_best_out_of_range_count"] = accepted_best_count
        summary["accepted_best_out_of_range_rate"] = _rate(accepted_best_count, len(statuses))
        summary["no_parsed_attempt_count"] = no_parsed_count
        summary["no_parsed_attempt_rate"] = _rate(no_parsed_count, len(statuses))

    distances = [
        float(metadata["length_match_distance_to_range"])
        for metadata in metadata_items
        if _is_number(metadata.get("length_match_distance_to_range"))
    ]
    if distances:
        summary["mean_length_match_distance_to_range"] = _round(sum(distances) / len(distances))

    return summary


def serialise_csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _bool_rate(metadata_items: list[dict[str, Any]], key: str) -> float | None:
    values = [
        _coerce_bool(metadata[key])
        for metadata in metadata_items
        if key in metadata and _coerce_bool(metadata[key]) is not None
    ]
    if not values:
        return None
    return _rate(sum(1 for value in values if value), len(values))


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().casefold()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def _mean(values: list[int]) -> float | None:
    if not values:
        return None
    return _round(sum(values) / len(values))


def _median(values: list[int]) -> float | None:
    if not values:
        return None
    return _round(float(statistics.median(values)))


def _rate(count: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return _round(count / denominator)


def _round(value: float) -> float:
    return round(float(value), 6)


def _is_number(value: Any) -> bool:
    if value is None:
        return False
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True
