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

_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?।]+")
_NULLISH_TEXT_VALUES = {"", "nan", "none", "null", "<na>", "nat"}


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
        observation = {
            "review_id": _normalise_optional_text(_row_value(row, "review_id")),
            "word_count": word_count,
            "char_count": char_count,
            "sentence_count": count_sentences(text),
            "length_bucket": compute_length_bucket(word_count),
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


def build_length_prompt_values(target: LengthTarget) -> dict[str, Any]:
    return {
        "target_word_count": target.target_word_count,
        "target_word_count_min": target.target_word_count_min,
        "target_word_count_max": target.target_word_count_max,
        "target_char_count": target.target_char_count,
        "target_length_bucket": target.target_length_bucket,
        "length_instruction": (
            "Write approximately "
            f"{target.target_word_count} words, between "
            f"{target.target_word_count_min} and {target.target_word_count_max} words."
        ),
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
        return row.get(field)
    return getattr(row, field, None)


def _normalise_optional_text(value: Any) -> str | None:
    text = _safe_text(value)
    return text or None


def _normalize_group_value(value: Any) -> str | None:
    text = _normalise_optional_text(value)
    if text is None:
        return None
    return text.strip().lower()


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
