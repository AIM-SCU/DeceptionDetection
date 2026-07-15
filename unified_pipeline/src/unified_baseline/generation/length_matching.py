from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


DEFAULT_GROUP_BY: tuple[str, ...] = ("language", "sentiment")
DEFAULT_MINIMUM_GROUP_SIZE = 5
GLOBAL_PROFILE_KEY = "__global__"
PROFILE_SCHEMA_VERSION = 1
EMPIRICAL_DISTRIBUTION_MODE = "empirical_distribution"
DEFAULT_DISTRIBUTION_WORD_ABS_TOLERANCE = 5
DEFAULT_DISTRIBUTION_WORD_REL_TOLERANCE = 0.25
DEFAULT_DISTRIBUTION_CHAR_ABS_TOLERANCE = 30
DEFAULT_DISTRIBUTION_CHAR_REL_TOLERANCE = 0.25
DEFAULT_DISTRIBUTION_SENTENCE_TOLERANCE = 1

_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?।]+")
_NULLISH_TEXT_VALUES = {"", "nan", "none", "null", "<na>", "nat"}
_UPSIDE_FIELD_ALIASES = (
    "upside",
    "upside_raw",
    "positive_section",
    "positive_text",
    "pros",
    "Review_Upside",
)
_DOWNSIDE_FIELD_ALIASES = (
    "downside",
    "downside_raw",
    "negative_section",
    "negative_text",
    "cons",
    "Review_Downside",
)
_SCORE_FIELD_ALIASES = ("review_score", "Review_Score", "score", "rating")


@dataclass(frozen=True, slots=True)
class LengthTarget:
    target_word_count: int
    target_word_count_min: int
    target_word_count_max: int
    target_char_count: int
    target_length_bucket: str
    length_match_mode: str
    length_match_reference_split: str
    length_match_profile_key: str
    source_distribution_group: str
    row_generation_seed: int


@dataclass(frozen=True, slots=True)
class DistributionMatchTolerances:
    word_abs_tolerance: int = DEFAULT_DISTRIBUTION_WORD_ABS_TOLERANCE
    word_rel_tolerance: float = DEFAULT_DISTRIBUTION_WORD_REL_TOLERANCE
    char_abs_tolerance: int = DEFAULT_DISTRIBUTION_CHAR_ABS_TOLERANCE
    char_rel_tolerance: float = DEFAULT_DISTRIBUTION_CHAR_REL_TOLERANCE
    sentence_tolerance: int = DEFAULT_DISTRIBUTION_SENTENCE_TOLERANCE
    require_section_presence: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "word_abs_tolerance": self.word_abs_tolerance,
            "word_rel_tolerance": self.word_rel_tolerance,
            "char_abs_tolerance": self.char_abs_tolerance,
            "char_rel_tolerance": self.char_rel_tolerance,
            "sentence_tolerance": self.sentence_tolerance,
            "require_section_presence": self.require_section_presence,
        }


@dataclass(frozen=True, slots=True)
class DistributionTargetProfile:
    target_real_id: str | None
    target_language: str | None
    target_sentiment: str | None
    target_char_count: int
    target_word_count: int
    target_sentence_count: int
    target_review_score: float | None
    target_score_bucket: str | None
    target_upside_present: bool | None
    target_downside_present: bool | None
    target_upside_char_count: int | None
    target_downside_char_count: int | None
    target_upside_word_count: int | None
    target_downside_word_count: int | None
    distribution_match_mode: str
    distribution_profile_id: str | None
    length_match_reference_split: str
    length_match_profile_key: str
    source_distribution_group: str
    row_generation_seed: int
    tolerances: DistributionMatchTolerances

    @property
    def target_word_count_min(self) -> int:
        return max(1, self.target_word_count - _word_tolerance(self.target_word_count, self.tolerances))

    @property
    def target_word_count_max(self) -> int:
        return max(self.target_word_count_min, self.target_word_count + _word_tolerance(self.target_word_count, self.tolerances))

    @property
    def target_char_count_min(self) -> int:
        return max(0, self.target_char_count - _char_tolerance(self.target_char_count, self.tolerances))

    @property
    def target_char_count_max(self) -> int:
        return max(self.target_char_count_min, self.target_char_count + _char_tolerance(self.target_char_count, self.tolerances))


@dataclass(frozen=True, slots=True)
class DistributionGateResult:
    passed: bool
    reason: str
    distance: int
    metadata: dict[str, Any]


def count_words(text: object, language: str | None = None) -> int:
    del language
    clean_text = _safe_text(text)
    if not clean_text:
        return 0
    return len(clean_text.split())


def count_chars(text: object) -> int:
    return len(_safe_text(text))


def count_sentences(text: object) -> int:
    clean_text = _safe_text(text)
    if not clean_text:
        return 0
    parts = [part.strip() for part in _SENTENCE_BOUNDARY_RE.split(clean_text)]
    return sum(1 for part in parts if part)


def compute_length_bucket(word_count: int) -> str:
    if word_count <= 0:
        return "blank"
    if word_count <= 10:
        return "very_short"
    if word_count <= 25:
        return "short"
    if word_count <= 60:
        return "medium"
    if word_count <= 120:
        return "long"
    return "very_long"


def compute_target_word_range(target_word_count: int) -> tuple[int, int]:
    target = max(1, int(target_word_count))
    if target <= 20:
        delta = 5
    elif target <= 60:
        delta = max(1, int(round(target * 0.25)))
    else:
        delta = max(1, int(round(target * 0.20)))
    minimum = max(1, target - delta)
    maximum = max(minimum, target + delta)
    return minimum, maximum


def build_length_profile(
    reference_rows: Sequence[Any],
    group_by: Sequence[str] = DEFAULT_GROUP_BY,
    *,
    reference_split: str = "train",
) -> dict[str, Any]:
    """Build a serializable empirical length profile.

    The returned dict stores observations under exact group keys, language-only
    fallback keys, and a global fallback key. Each observation preserves paired
    word and character counts from one reference row so target assignment can
    sample an empirical real-review length without requiring the original row.
    """

    group_fields = tuple(str(field) for field in group_by)
    profile: dict[str, Any] = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "group_by": list(group_fields),
        "reference_split": str(reference_split),
        "groups": {},
    }
    groups: dict[str, dict[str, Any]] = profile["groups"]

    for row in reference_rows:
        text = _row_value(row, "text")
        language = _normalize_group_value(_row_value(row, "language"))
        word_count = count_words(text, language=language)
        char_count = count_chars(text)
        target_profile = _build_real_review_observation(row, text=text, language=language)
        observation = {
            "review_id": _normalise_optional_text(_row_value(row, "review_id")),
            "word_count": word_count,
            "char_count": char_count,
            "sentence_count": count_sentences(text),
            "length_bucket": compute_length_bucket(word_count),
            **target_profile,
        }

        _append_observation(
            groups,
            GLOBAL_PROFILE_KEY,
            observation,
            group_type="global",
            group_values={},
        )

        if language is not None:
            language_key = _profile_key((("language", language),))
            _append_observation(
                groups,
                language_key,
                observation,
                group_type="language",
                group_values={"language": language},
            )

        exact_values = tuple(
            (field, _normalize_group_value(_row_value(row, field)))
            for field in group_fields
        )
        if all(value is not None for _, value in exact_values):
            exact_key = _profile_key(exact_values)
            _append_observation(
                groups,
                exact_key,
                observation,
                group_type="exact",
                group_values={field: value for field, value in exact_values if value is not None},
            )

    for group in groups.values():
        observations = group["observations"]
        group["row_count"] = len(observations)
        group["word_counts"] = [item["word_count"] for item in observations]
        group["char_counts"] = [item["char_count"] for item in observations]
        group["length_buckets"] = [item["length_bucket"] for item in observations]

    return profile


def assign_target_length(
    target_row: Any,
    profile: Mapping[str, Any],
    seed: int,
    split_name: str,
    group_by: Sequence[str] = DEFAULT_GROUP_BY,
    *,
    minimum_group_size: int = DEFAULT_MINIMUM_GROUP_SIZE,
    length_match_mode: str = "word_count",
) -> LengthTarget:
    groups = profile.get("groups")
    if not isinstance(groups, Mapping):
        raise ValueError("length profile must contain a 'groups' mapping")

    selected_key = _select_profile_key(
        target_row,
        groups,
        group_by=group_by,
        minimum_group_size=minimum_group_size,
    )
    group = groups[selected_key]
    observations = group.get("observations")
    if not isinstance(observations, Sequence) or not observations:
        raise ValueError(f"length profile group has no observations: {selected_key}")

    row_generation_seed = _stable_int(
        "row_generation_seed",
        seed,
        split_name,
        _row_identity(target_row),
        selected_key,
    )
    sample_index = _stable_int(
        "length_target_index",
        seed,
        split_name,
        _row_identity(target_row),
        selected_key,
        len(observations),
    ) % len(observations)
    sampled = observations[sample_index]
    target_word_count = max(0, int(sampled.get("word_count", 0)))
    target_word_count_min, target_word_count_max = compute_target_word_range(target_word_count)
    target_char_count = max(0, int(sampled.get("char_count", 0)))
    target_length_bucket = compute_length_bucket(target_word_count)
    reference_split = str(profile.get("reference_split", "train"))

    return LengthTarget(
        target_word_count=target_word_count,
        target_word_count_min=target_word_count_min,
        target_word_count_max=target_word_count_max,
        target_char_count=target_char_count,
        target_length_bucket=target_length_bucket,
        length_match_mode=length_match_mode,
        length_match_reference_split=reference_split,
        length_match_profile_key=selected_key,
        source_distribution_group=str(group.get("group_type", selected_key)),
        row_generation_seed=row_generation_seed,
    )


def assign_distribution_target_profile(
    target_row: Any,
    profile: Mapping[str, Any],
    seed: int,
    split_name: str,
    group_by: Sequence[str] = DEFAULT_GROUP_BY,
    *,
    minimum_group_size: int = DEFAULT_MINIMUM_GROUP_SIZE,
    tolerances: DistributionMatchTolerances | None = None,
    distribution_match_mode: str = EMPIRICAL_DISTRIBUTION_MODE,
) -> DistributionTargetProfile:
    groups = profile.get("groups")
    if not isinstance(groups, Mapping):
        raise ValueError("length profile must contain a 'groups' mapping")

    selected_key = _select_profile_key(
        target_row,
        groups,
        group_by=group_by,
        minimum_group_size=minimum_group_size,
    )
    group = groups[selected_key]
    observations = group.get("observations")
    if not isinstance(observations, Sequence) or not observations:
        raise ValueError(f"distribution profile group has no observations: {selected_key}")

    row_generation_seed = _stable_int(
        "distribution_row_generation_seed",
        seed,
        split_name,
        _row_identity(target_row),
        selected_key,
    )
    sample_index = _stable_int(
        "distribution_target_index",
        seed,
        split_name,
        _row_identity(target_row),
        selected_key,
        len(observations),
    ) % len(observations)
    sampled = observations[sample_index]
    reference_split = str(profile.get("reference_split", "train"))
    target_real_id = _normalise_optional_text(sampled.get("target_real_id") or sampled.get("review_id"))
    target_word_count = max(0, int(sampled.get("target_word_count", sampled.get("word_count", 0)) or 0))
    target_char_count = max(0, int(sampled.get("target_char_count", sampled.get("char_count", 0)) or 0))
    target_sentence_count = max(0, int(sampled.get("target_sentence_count", sampled.get("sentence_count", 0)) or 0))

    return DistributionTargetProfile(
        target_real_id=target_real_id,
        target_language=_normalise_optional_text(sampled.get("target_language")),
        target_sentiment=_normalise_optional_text(sampled.get("target_sentiment")),
        target_char_count=target_char_count,
        target_word_count=target_word_count,
        target_sentence_count=target_sentence_count,
        target_review_score=_optional_float(sampled.get("target_review_score")),
        target_score_bucket=_normalise_optional_text(sampled.get("target_score_bucket")),
        target_upside_present=_optional_bool(sampled.get("target_upside_present")),
        target_downside_present=_optional_bool(sampled.get("target_downside_present")),
        target_upside_char_count=_optional_int(sampled.get("target_upside_char_count")),
        target_downside_char_count=_optional_int(sampled.get("target_downside_char_count")),
        target_upside_word_count=_optional_int(sampled.get("target_upside_word_count")),
        target_downside_word_count=_optional_int(sampled.get("target_downside_word_count")),
        distribution_match_mode=distribution_match_mode,
        distribution_profile_id=target_real_id,
        length_match_reference_split=reference_split,
        length_match_profile_key=selected_key,
        source_distribution_group=str(group.get("group_type", selected_key)),
        row_generation_seed=row_generation_seed,
        tolerances=tolerances or DistributionMatchTolerances(),
    )


def build_length_prompt_values(target: LengthTarget) -> dict[str, Any]:
    return {
        "target_word_count": target.target_word_count,
        "target_word_count_min": target.target_word_count_min,
        "target_word_count_max": target.target_word_count_max,
        "target_char_count": target.target_char_count,
        "target_length_bucket": target.target_length_bucket,
        "length_instruction": (
            "Keep the review roughly within this natural length range: "
            f"{target.target_word_count_min}-{target.target_word_count_max} words."
        ),
        "row_generation_seed": target.row_generation_seed,
    }


def build_distribution_prompt_values(target: DistributionTargetProfile) -> dict[str, Any]:
    sentence_hint = ""
    if target.target_sentence_count > 0:
        low = max(1, target.target_sentence_count - target.tolerances.sentence_tolerance)
        high = max(low, target.target_sentence_count + target.tolerances.sentence_tolerance)
        sentence_hint = f" Aim for about {target.target_sentence_count} sentence(s), roughly {low}-{high}."

    section_hint = ""
    if target.target_upside_present is not None or target.target_downside_present is not None:
        if target.target_upside_present and target.target_downside_present:
            section_hint = " Let the review naturally include both something that worked well and something that did not."
        elif target.target_upside_present:
            section_hint = " Keep the focus on what worked well."
        elif target.target_downside_present:
            section_hint = " Keep the focus on what did not work well."

    length_instruction = (
        "Write with a natural shape similar to a real review: "
        f"roughly {target.target_word_count_min}-{target.target_word_count_max} words"
        f" and about {target.target_char_count} characters."
        f"{sentence_hint}{section_hint}"
    )
    return {
        "target_word_count": target.target_word_count,
        "target_word_count_min": target.target_word_count_min,
        "target_word_count_max": target.target_word_count_max,
        "target_char_count": target.target_char_count,
        "target_char_count_min": target.target_char_count_min,
        "target_char_count_max": target.target_char_count_max,
        "target_sentence_count": target.target_sentence_count,
        "target_length_bucket": compute_length_bucket(target.target_word_count),
        "target_real_id": target.target_real_id,
        "distribution_profile_id": target.distribution_profile_id,
        "distribution_instruction": length_instruction,
        "length_instruction": length_instruction,
        "row_generation_seed": target.row_generation_seed,
    }


def evaluate_distribution_gate(
    target: DistributionTargetProfile,
    *,
    generated_text: object,
    generated_sentiment: object = None,
    generated_payload: Mapping[str, Any] | None = None,
) -> DistributionGateResult:
    payload = generated_payload or {}
    generated_word_count = count_words(generated_text, language=target.target_language)
    generated_char_count = count_chars(generated_text)
    generated_sentence_count = count_sentences(generated_text)
    generated_score = _first_optional_float(payload, _SCORE_FIELD_ALIASES)
    generated_upside = _first_text(payload, _UPSIDE_FIELD_ALIASES)
    generated_downside = _first_text(payload, _DOWNSIDE_FIELD_ALIASES)
    generated_has_sections = generated_upside is not None or generated_downside is not None
    generated_upside_present = _section_present(generated_upside) if generated_has_sections else None
    generated_downside_present = _section_present(generated_downside) if generated_has_sections else None

    word_delta = abs(generated_word_count - target.target_word_count)
    char_delta = abs(generated_char_count - target.target_char_count)
    sentence_delta = abs(generated_sentence_count - target.target_sentence_count)
    word_tolerance = _word_tolerance(target.target_word_count, target.tolerances)
    char_tolerance = _char_tolerance(target.target_char_count, target.tolerances)
    sentence_tolerance = max(0, int(target.tolerances.sentence_tolerance))

    failures: list[str] = []
    if word_delta > word_tolerance:
        failures.append("word_count")
    if char_delta > char_tolerance:
        failures.append("char_count")
    if target.target_sentence_count > 0 and sentence_delta > sentence_tolerance:
        failures.append("sentence_count")
    target_sentiment = _normalize_group_value(target.target_sentiment)
    actual_sentiment = _normalize_group_value(generated_sentiment)
    if target_sentiment is not None and actual_sentiment is not None and target_sentiment != actual_sentiment:
        failures.append("sentiment")
    section_presence_checked = False
    if (
        target.tolerances.require_section_presence
        and generated_has_sections
        and (target.target_upside_present is not None or target.target_downside_present is not None)
    ):
        section_presence_checked = True
        if target.target_upside_present != generated_upside_present:
            failures.append("upside_presence")
        if target.target_downside_present != generated_downside_present:
            failures.append("downside_presence")

    distance = 0
    if word_delta > word_tolerance:
        distance += word_delta - word_tolerance
    if char_delta > char_tolerance:
        distance += char_delta - char_tolerance
    if target.target_sentence_count > 0 and sentence_delta > sentence_tolerance:
        distance += sentence_delta - sentence_tolerance
    if "sentiment" in failures:
        distance += 10
    if "upside_presence" in failures or "downside_presence" in failures:
        distance += 10

    generated_upside_char_count = count_chars(generated_upside) if generated_upside is not None else None
    generated_downside_char_count = count_chars(generated_downside) if generated_downside is not None else None
    generated_upside_word_count = count_words(generated_upside) if generated_upside is not None else None
    generated_downside_word_count = count_words(generated_downside) if generated_downside is not None else None
    metadata = {
        **distribution_target_metadata(target),
        "generated_char_count": generated_char_count,
        "generated_word_count": generated_word_count,
        "generated_sentence_count": generated_sentence_count,
        "generated_review_score": generated_score,
        "generated_score_bucket": _score_bucket(generated_score, generated_sentiment),
        "generated_upside_present": generated_upside_present,
        "generated_downside_present": generated_downside_present,
        "generated_upside_char_count": generated_upside_char_count,
        "generated_downside_char_count": generated_downside_char_count,
        "generated_upside_word_count": generated_upside_word_count,
        "generated_downside_word_count": generated_downside_word_count,
        "distribution_gate_word_delta": word_delta,
        "distribution_gate_word_tolerance": word_tolerance,
        "distribution_gate_char_delta": char_delta,
        "distribution_gate_char_tolerance": char_tolerance,
        "distribution_gate_sentence_delta": sentence_delta,
        "distribution_gate_sentence_tolerance": sentence_tolerance,
        "distribution_gate_section_presence_checked": section_presence_checked,
        "distribution_gate_distance": distance,
        "distribution_gate_tolerances": target.tolerances.to_dict(),
    }
    passed = not failures
    reason = "pass" if passed else ",".join(failures)
    metadata["distribution_gate_pass"] = passed
    metadata["distribution_gate_reason"] = reason
    return DistributionGateResult(passed=passed, reason=reason, distance=distance, metadata=metadata)


def distribution_target_metadata(target: DistributionTargetProfile) -> dict[str, Any]:
    return {
        "distribution_match_mode": target.distribution_match_mode,
        "distribution_profile_id": target.distribution_profile_id,
        "target_real_id": target.target_real_id,
        "target_language": target.target_language,
        "target_sentiment": target.target_sentiment,
        "target_char_count": target.target_char_count,
        "target_word_count": target.target_word_count,
        "target_sentence_count": target.target_sentence_count,
        "target_review_score": target.target_review_score,
        "target_score_bucket": target.target_score_bucket,
        "target_upside_present": target.target_upside_present,
        "target_downside_present": target.target_downside_present,
        "target_upside_char_count": target.target_upside_char_count,
        "target_downside_char_count": target.target_downside_char_count,
        "target_upside_word_count": target.target_upside_word_count,
        "target_downside_word_count": target.target_downside_word_count,
        "target_word_count_min": target.target_word_count_min,
        "target_word_count_max": target.target_word_count_max,
        "target_char_count_min": target.target_char_count_min,
        "target_char_count_max": target.target_char_count_max,
        "length_match_reference_split": target.length_match_reference_split,
        "length_match_profile_key": target.length_match_profile_key,
        "source_distribution_group": target.source_distribution_group,
        "row_generation_seed": target.row_generation_seed,
    }


def _safe_text(value: object) -> str:
    if _is_nullish(value):
        return ""
    text = str(value)
    if text.strip().lower() in _NULLISH_TEXT_VALUES:
        return ""
    return text.strip()


def _is_nullish(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    try:
        return bool(value != value)
    except Exception:
        return False


def _row_value(row: Any, field: str) -> Any:
    if isinstance(row, Mapping):
        if field in row:
            return row.get(field)
        metadata = _metadata_mapping(row.get("metadata_json"))
        return metadata.get(field)
    value = getattr(row, field, None)
    if value is not None:
        return value
    metadata = _metadata_mapping(getattr(row, "metadata_json", None))
    return metadata.get(field)


def _metadata_mapping(raw_metadata: Any) -> Mapping[str, Any]:
    if _normalise_optional_text(raw_metadata) is None:
        return {}
    try:
        payload = json.loads(str(raw_metadata))
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, Mapping):
        return {}
    return {str(key): value for key, value in payload.items()}


def _normalise_optional_text(value: Any) -> str | None:
    text = _safe_text(value)
    return text or None


def _normalize_group_value(value: Any) -> str | None:
    text = _normalise_optional_text(value)
    if text is None:
        return None
    return text.strip().lower()


def _build_real_review_observation(row: Any, *, text: object, language: str | None) -> dict[str, Any]:
    upside_text = _first_text_from_row(row, _UPSIDE_FIELD_ALIASES)
    downside_text = _first_text_from_row(row, _DOWNSIDE_FIELD_ALIASES)
    review_score = _first_optional_float_from_row(row, _SCORE_FIELD_ALIASES)
    sentiment = _normalise_optional_text(_row_value(row, "sentiment"))
    return {
        "target_real_id": _normalise_optional_text(_row_value(row, "review_id")),
        "target_language": language,
        "target_sentiment": sentiment,
        "target_char_count": count_chars(text),
        "target_word_count": count_words(text, language=language),
        "target_sentence_count": count_sentences(text),
        "target_review_score": review_score,
        "target_score_bucket": _score_bucket(review_score, sentiment),
        "target_upside_present": _section_present(upside_text) if upside_text is not None else None,
        "target_downside_present": _section_present(downside_text) if downside_text is not None else None,
        "target_upside_char_count": count_chars(upside_text) if upside_text is not None else None,
        "target_downside_char_count": count_chars(downside_text) if downside_text is not None else None,
        "target_upside_word_count": count_words(upside_text, language=language) if upside_text is not None else None,
        "target_downside_word_count": count_words(downside_text, language=language) if downside_text is not None else None,
    }


def _first_text_from_row(row: Any, aliases: Sequence[str]) -> str | None:
    for alias in aliases:
        text = _normalise_optional_text(_row_value(row, alias))
        if text is not None:
            return text
    return None


def _first_text(payload: Mapping[str, Any], aliases: Sequence[str]) -> str | None:
    for alias in aliases:
        text = _normalise_optional_text(payload.get(alias))
        if text is not None:
            return text
    return None


def _first_optional_float_from_row(row: Any, aliases: Sequence[str]) -> float | None:
    for alias in aliases:
        value = _optional_float(_row_value(row, alias))
        if value is not None:
            return value
    return None


def _first_optional_float(payload: Mapping[str, Any], aliases: Sequence[str]) -> float | None:
    for alias in aliases:
        value = _optional_float(payload.get(alias))
        if value is not None:
            return value
    return None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def _section_present(value: object) -> bool:
    return bool(_normalise_optional_text(value))


def _score_bucket(score: float | None, sentiment: object = None) -> str | None:
    if score is not None:
        if score >= 7:
            return "positive"
        if score <= 6:
            return "negative"
        return "neutral"
    normalized = _normalize_group_value(sentiment)
    if normalized in {"pos", "positive", "1"}:
        return "positive"
    if normalized in {"neg", "negative", "0"}:
        return "negative"
    return normalized


def _word_tolerance(target_word_count: int, tolerances: DistributionMatchTolerances) -> int:
    return max(int(tolerances.word_abs_tolerance), int(round(max(0, target_word_count) * tolerances.word_rel_tolerance)))


def _char_tolerance(target_char_count: int, tolerances: DistributionMatchTolerances) -> int:
    return max(int(tolerances.char_abs_tolerance), int(round(max(0, target_char_count) * tolerances.char_rel_tolerance)))


def _profile_key(items: Sequence[tuple[str, str]]) -> str:
    return "|".join(f"{field}={value}" for field, value in items)


def _append_observation(
    groups: dict[str, dict[str, Any]],
    key: str,
    observation: dict[str, Any],
    *,
    group_type: str,
    group_values: dict[str, str],
) -> None:
    group = groups.setdefault(
        key,
        {
            "group_type": group_type,
            "group_values": dict(group_values),
            "observations": [],
        },
    )
    group["observations"].append(dict(observation))


def _select_profile_key(
    target_row: Any,
    groups: Mapping[str, Any],
    *,
    group_by: Sequence[str],
    minimum_group_size: int,
) -> str:
    exact_values = tuple(
        (str(field), _normalize_group_value(_row_value(target_row, str(field))))
        for field in group_by
    )
    if all(value is not None for _, value in exact_values):
        exact_key = _profile_key(
            tuple((field, value) for field, value in exact_values if value is not None)
        )
        if _group_has_minimum_size(groups.get(exact_key), minimum_group_size):
            return exact_key

    language = _normalize_group_value(_row_value(target_row, "language"))
    if language is not None:
        language_key = _profile_key((("language", language),))
        if _group_has_minimum_size(groups.get(language_key), minimum_group_size):
            return language_key

    if _group_has_any_rows(groups.get(GLOBAL_PROFILE_KEY)):
        return GLOBAL_PROFILE_KEY

    raise ValueError("length profile has no usable global fallback group")


def _group_has_minimum_size(group: Any, minimum_group_size: int) -> bool:
    if not isinstance(group, Mapping):
        return False
    row_count = int(group.get("row_count", len(group.get("observations", ()))))
    return row_count >= max(1, int(minimum_group_size))


def _group_has_any_rows(group: Any) -> bool:
    if not isinstance(group, Mapping):
        return False
    row_count = int(group.get("row_count", len(group.get("observations", ()))))
    return row_count > 0


def _row_identity(row: Any) -> str:
    identity_parts = [
        _normalise_optional_text(_row_value(row, "review_id")),
        _normalise_optional_text(_row_value(row, "source_human_review_id")),
        _normalise_optional_text(_row_value(row, "id")),
        _normalise_optional_text(_row_value(row, "text")),
    ]
    return "|".join(part for part in identity_parts if part) or "<unknown-row>"


def _stable_int(*parts: Any) -> int:
    payload = json.dumps([_stable_json_value(part) for part in parts], sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _stable_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _stable_json_value(item)
            for key, item in sorted(value.items(), key=lambda entry: str(entry[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_stable_json_value(item) for item in value]
    return value
