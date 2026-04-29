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
    "std_words",
    "min_words",
    "p05_words",
    "p10_words",
    "p25_words",
    "p50_words",
    "p75_words",
    "p90_words",
    "p95_words",
    "max_words",
    "mean_chars",
    "median_chars",
    "std_chars",
    "min_chars",
    "p05_chars",
    "p10_chars",
    "p25_chars",
    "p50_chars",
    "p75_chars",
    "p90_chars",
    "p95_chars",
    "max_chars",
    "length_within_target_range_rate",
    "accepted_by_length_match_rate",
    "accepted_best_out_of_range_count",
    "accepted_best_out_of_range_rate",
    "no_parsed_attempt_count",
    "no_parsed_attempt_rate",
    "mean_length_match_distance_to_range",
    "median_length_match_distance_to_range",
)

WORD_COUNT_DISTRIBUTION_TEST_COLUMNS: tuple[str, ...] = (
    "split",
    "n_real",
    "n_ai",
    "median_words_real",
    "median_words_ai",
    "median_word_ratio_ai_vs_real",
    "median_chars_real",
    "median_chars_ai",
    "median_char_ratio_ai_vs_real",
    "word_ks_statistic",
    "word_ks_pvalue",
    "word_wasserstein_distance",
    "char_ks_statistic",
    "char_ks_pvalue",
    "char_wasserstein_distance",
    "scipy_available",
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
        "std_words": _std(word_counts),
        "min_words": min(word_counts) if word_counts else None,
        "p05_words": _percentile(word_counts, 5),
        "p10_words": _percentile(word_counts, 10),
        "p25_words": _percentile(word_counts, 25),
        "p50_words": _percentile(word_counts, 50),
        "p75_words": _percentile(word_counts, 75),
        "p90_words": _percentile(word_counts, 90),
        "p95_words": _percentile(word_counts, 95),
        "max_words": max(word_counts) if word_counts else None,
        "mean_chars": _mean(char_counts),
        "median_chars": _median(char_counts),
        "std_chars": _std(char_counts),
        "min_chars": min(char_counts) if char_counts else None,
        "p05_chars": _percentile(char_counts, 5),
        "p10_chars": _percentile(char_counts, 10),
        "p25_chars": _percentile(char_counts, 25),
        "p50_chars": _percentile(char_counts, 50),
        "p75_chars": _percentile(char_counts, 75),
        "p90_chars": _percentile(char_counts, 90),
        "p95_chars": _percentile(char_counts, 95),
        "max_chars": max(char_counts) if char_counts else None,
        "length_within_target_range_rate": None,
        "accepted_by_length_match_rate": None,
        "accepted_best_out_of_range_count": None,
        "accepted_best_out_of_range_rate": None,
        "no_parsed_attempt_count": None,
        "no_parsed_attempt_rate": None,
        "mean_length_match_distance_to_range": None,
        "median_length_match_distance_to_range": None,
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
        summary["median_length_match_distance_to_range"] = _median_float(distances)

    return summary


def build_distribution_test_row(
    *,
    split: str,
    real_observations: tuple[LengthObservation, ...],
    ai_observations: tuple[LengthObservation, ...],
) -> tuple[dict[str, Any], str | None]:
    real_words = [count_words(item.text, language=item.language) for item in real_observations]
    ai_words = [count_words(item.text, language=item.language) for item in ai_observations]
    real_chars = [count_chars(item.text) for item in real_observations]
    ai_chars = [count_chars(item.text) for item in ai_observations]

    scipy_warning = None
    scipy_available = False
    word_ks_statistic = word_ks_pvalue = word_wasserstein_distance = None
    char_ks_statistic = char_ks_pvalue = char_wasserstein_distance = None
    if real_words and ai_words:
        try:
            from scipy.stats import ks_2samp, wasserstein_distance

            scipy_available = True
            word_ks = ks_2samp(real_words, ai_words)
            char_ks = ks_2samp(real_chars, ai_chars)
            word_ks_statistic = _round(word_ks.statistic)
            word_ks_pvalue = _round(word_ks.pvalue)
            word_wasserstein_distance = _round(wasserstein_distance(real_words, ai_words))
            char_ks_statistic = _round(char_ks.statistic)
            char_ks_pvalue = _round(char_ks.pvalue)
            char_wasserstein_distance = _round(wasserstein_distance(real_chars, ai_chars))
        except Exception as exc:  # pragma: no cover - depends on optional scipy.
            scipy_warning = f"scipy unavailable for distribution tests on split={split}: {exc}"
    elif not real_words or not ai_words:
        scipy_warning = f"not enough real/AI rows for distribution tests on split={split}"

    row = {
        "split": split,
        "n_real": len(real_observations),
        "n_ai": len(ai_observations),
        "median_words_real": _median(real_words),
        "median_words_ai": _median(ai_words),
        "median_word_ratio_ai_vs_real": _safe_ratio(_median(ai_words), _median(real_words)),
        "median_chars_real": _median(real_chars),
        "median_chars_ai": _median(ai_chars),
        "median_char_ratio_ai_vs_real": _safe_ratio(_median(ai_chars), _median(real_chars)),
        "word_ks_statistic": word_ks_statistic,
        "word_ks_pvalue": word_ks_pvalue,
        "word_wasserstein_distance": word_wasserstein_distance,
        "char_ks_statistic": char_ks_statistic,
        "char_ks_pvalue": char_ks_pvalue,
        "char_wasserstein_distance": char_wasserstein_distance,
        "scipy_available": scipy_available,
    }
    return row, scipy_warning


def observation_word_counts(observations: tuple[LengthObservation, ...]) -> list[int]:
    return [count_words(item.text, language=item.language) for item in observations]


def observation_char_counts(observations: tuple[LengthObservation, ...]) -> list[int]:
    return [count_chars(item.text) for item in observations]


def serialise_csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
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


def _std(values: list[int]) -> float | None:
    if len(values) < 2:
        return 0.0 if values else None
    return _round(statistics.pstdev(values))


def _median(values: list[int]) -> float | None:
    if not values:
        return None
    return _round(float(statistics.median(values)))


def _median_float(values: list[float]) -> float | None:
    if not values:
        return None
    return _round(float(statistics.median(values)))


def _percentile(values: list[int], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * (percentile / 100)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return _round(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return _round(numerator / denominator)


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
