from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..data.preprocess import normalize_optional_string, normalize_token

_JSON_FIELD_RE = re.compile(r'"([A-Za-z_][A-Za-z0-9_]*)"\s*:')
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True, slots=True)
class PromptMessage:
    role: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True, slots=True)
class LoadedSingleJudgePrompt:
    source_path: Path
    prompt_name: str
    prompt_version: str
    language: str
    system_prompt: str
    user_prompt_template: str
    output_format: str
    probability_field_name: str
    prediction_field_name: str | None
    confidence_field_name: str | None
    rationale_field_name: str | None
    expected_output_fields: tuple[str, ...]
    default_threshold: float
    generation_params: dict[str, Any]
    raw_config: dict[str, Any]

    def render_messages(self, *, row_values: Mapping[str, Any]) -> tuple[PromptMessage, ...]:
        values = dict(row_values)
        values.setdefault("language", self.language)
        return (
            PromptMessage(role="system", content=self.system_prompt),
            PromptMessage(role="user", content=_safe_format(self.user_prompt_template, **values)),
        )


@dataclass(frozen=True, slots=True)
class LoadedPairwiseJudgePrompt:
    source_path: Path
    prompt_name: str
    prompt_version: str
    language: str
    system_prompt: str
    user_prompt_template: str
    output_format: str
    decision_field_name: str
    decision_a_token: str
    decision_b_token: str
    decision_tie_token: str
    pick_if_given_field_name: str | None
    pick_if_swapped_field_name: str | None
    ai_probability_a_field_name: str | None
    ai_probability_b_field_name: str | None
    confidence_field_name: str | None
    rationale_field_name: str | None
    expected_output_fields: tuple[str, ...]
    generation_params: dict[str, Any]
    raw_config: dict[str, Any]

    def render_messages(self, *, row_values: Mapping[str, Any]) -> tuple[PromptMessage, ...]:
        values = dict(row_values)
        values.setdefault("language", self.language)
        return (
            PromptMessage(role="system", content=self.system_prompt),
            PromptMessage(role="user", content=_safe_format(self.user_prompt_template, **values)),
        )


def _safe_format(template: str, **kwargs: Any) -> str:
    left_sentinel = "__UNIFIED_BASELINE_LEFT_BRACE__"
    right_sentinel = "__UNIFIED_BASELINE_RIGHT_BRACE__"
    working = template.replace("{{", left_sentinel).replace("}}", right_sentinel)

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        value = kwargs.get(key)
        if value is None:
            return "{" + key + "}"
        return str(value)

    working = _PLACEHOLDER_RE.sub(_replace, working)
    return working.replace(left_sentinel, "{").replace(right_sentinel, "}")


def _select_mapping_value(mapping: Mapping[str, Any], *, language: str, context: str) -> str:
    normalized_requested = normalize_token(language)
    normalized_lookup = {
        normalize_token(str(key)) or str(key).casefold(): str(key)
        for key in mapping.keys()
    }
    chosen_key = normalized_lookup.get(normalized_requested or "")
    if chosen_key is None:
        available = ", ".join(sorted(str(key) for key in mapping.keys()))
        raise ValueError(f"{context} does not contain a prompt for language {language!r}; available keys: {available}")

    value = mapping[chosen_key]
    if not isinstance(value, str):
        raise ValueError(f"{context}[{chosen_key!r}] must be a string")
    return value


def _extract_output_fields(user_prompt_template: str) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _JSON_FIELD_RE.finditer(user_prompt_template):
        field_name = match.group(1)
        if field_name not in seen:
            seen.add(field_name)
            ordered.append(field_name)
    return tuple(ordered)


def _parse_generation_params(raw_config: Mapping[str, Any], *, prompt_kind: str) -> dict[str, Any]:
    params = raw_config.get("generation_params")
    if params is None:
        return {}
    if not isinstance(params, Mapping):
        raise ValueError(f"{prompt_kind} prompt generation_params must be a mapping when present")
    return dict(params)


def _parse_output_format(raw_config: Mapping[str, Any], *, prompt_kind: str) -> str:
    raw_output_format = normalize_token(raw_config.get("output_format"))
    if raw_output_format is None:
        return "json"
    if raw_output_format != "json":
        raise ValueError(f"{prompt_kind} prompt output_format must be 'json' for the preserved prompt family")
    return raw_output_format


def _parse_text_or_language_mapping(raw_value: Any, *, language: str, context: str) -> str:
    if isinstance(raw_value, str):
        return raw_value
    if isinstance(raw_value, Mapping):
        return _select_mapping_value(raw_value, language=language, context=context)
    raise ValueError(f"{context} must be a string or language-keyed mapping")


def _parse_optional_field_name(raw_config: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = normalize_optional_string(raw_config.get(key))
        if value is not None:
            return value
    return None


def _field_name_casefold_lookup(expected_output_fields: tuple[str, ...]) -> dict[str, str]:
    return {
        normalize_token(field_name) or field_name.casefold(): field_name
        for field_name in expected_output_fields
    }


def _find_expected_output_field(expected_output_fields: tuple[str, ...], *candidates: str) -> str | None:
    lookup = _field_name_casefold_lookup(expected_output_fields)
    for candidate in candidates:
        matched = lookup.get(normalize_token(candidate) or candidate.casefold())
        if matched is not None:
            return matched
    return None


def _parse_threshold(raw_config: Mapping[str, Any]) -> float:
    for key in ("classification_threshold", "prediction_threshold", "decision_threshold", "threshold"):
        raw_value = raw_config.get(key)
        if raw_value is None:
            continue
        value = float(raw_value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"single-judge prompt {key} must be between 0 and 1")
        return value
    return 0.5


def _infer_probability_field_name(
    raw_config: Mapping[str, Any],
    *,
    expected_output_fields: tuple[str, ...],
) -> str:
    explicit = _parse_optional_field_name(
        raw_config,
        "probability_field_name",
        "probability_field",
        "output_probability_field",
    )
    if explicit is not None:
        return explicit

    known_fields = ("ai_probability", "prob_generated")
    matched = _find_expected_output_field(expected_output_fields, *known_fields)
    if matched is not None:
        return matched

    probability_like = tuple(
        field_name
        for field_name in expected_output_fields
        if "prob" in field_name.casefold()
    )
    if len(probability_like) == 1:
        return probability_like[0]
    if len(probability_like) > 1:
        joined = ", ".join(probability_like)
        raise ValueError(
            "single-judge prompt exposes multiple probability-like JSON fields; "
            f"add an explicit probability field name in the config. Found: {joined}"
        )

    raise ValueError(
        "single-judge prompt does not expose a supported AI-probability JSON field; "
        "expected ai_probability, prob_generated, or one unambiguous probability-like key"
    )


def _infer_pairwise_decision_field_name(
    raw_config: Mapping[str, Any],
    *,
    expected_output_fields: tuple[str, ...],
) -> str:
    explicit = _parse_optional_field_name(raw_config, "decision_field_name", "decision_field")
    if explicit is not None:
        return explicit

    matched = _find_expected_output_field(expected_output_fields, "more_human", "decision", "winner")
    if matched is not None:
        return matched

    raise ValueError(
        "pairwise prompt does not expose a supported final decision field; "
        "expected a field such as 'more_human' or an explicit decision_field_name"
    )


def _infer_pairwise_decision_tokens(
    raw_config: Mapping[str, Any],
    *,
    user_prompt_template: str,
    decision_field_name: str,
) -> tuple[str, str, str]:
    explicit_a = _parse_optional_field_name(raw_config, "decision_a_token", "review_a_token", "a_token")
    explicit_b = _parse_optional_field_name(raw_config, "decision_b_token", "review_b_token", "b_token")
    explicit_tie = _parse_optional_field_name(raw_config, "decision_tie_token", "tie_token")
    if explicit_a is not None and explicit_b is not None and explicit_tie is not None:
        return explicit_a, explicit_b, explicit_tie

    field_pattern = re.compile(
        rf'"{re.escape(decision_field_name)}"\s*:\s*"([^"]+)"\s+or\s+"([^"]+)"\s+or\s+"([^"]+)"',
        re.DOTALL,
    )
    field_match = field_pattern.search(user_prompt_template)
    if field_match is not None:
        return field_match.group(1), field_match.group(2), field_match.group(3)

    if all(token in user_prompt_template for token in ('"A"', '"B"', '"TIE"')):
        return "A", "B", "TIE"

    raise ValueError(
        "pairwise prompt does not expose recognizable prompt-native decision tokens; "
        "expected A/B/TIE-style tokens or explicit overrides in the config"
    )


def _infer_pairwise_probability_field_name(
    raw_config: Mapping[str, Any],
    *,
    expected_output_fields: tuple[str, ...],
    side_name: str,
) -> str | None:
    explicit = _parse_optional_field_name(
        raw_config,
        f"ai_probability_{side_name}_field_name",
        f"ai_probability_{side_name}_field",
        f"probability_{side_name}_field_name",
        f"probability_{side_name}_field",
    )
    if explicit is not None:
        return explicit

    return _find_expected_output_field(
        expected_output_fields,
        f"ai_probability_{side_name}",
        f"probability_{side_name}",
    )


def load_single_judge_prompt(path: Path, *, language: str) -> LoadedSingleJudgePrompt:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"single-judge prompt config does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"single-judge prompt config is not a file: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"single-judge prompt config must be a JSON object: {path}")

    prompt_version = normalize_optional_string(raw.get("prompt_version"))
    if prompt_version is None:
        raise ValueError("single-judge prompt config must define a string prompt_version")
    if "system_prompt" not in raw:
        raise ValueError("single-judge prompt config is missing system_prompt")
    if "user_prompt_template" not in raw:
        raise ValueError("single-judge prompt config is missing user_prompt_template")

    system_prompt = _parse_text_or_language_mapping(raw["system_prompt"], language=language, context="system_prompt")
    user_prompt_template = _parse_text_or_language_mapping(
        raw["user_prompt_template"],
        language=language,
        context="user_prompt_template",
    )
    output_format = _parse_output_format(raw, prompt_kind="single-judge")
    expected_output_fields = _extract_output_fields(user_prompt_template)
    probability_field_name = _infer_probability_field_name(raw, expected_output_fields=expected_output_fields)
    prediction_field_name = _parse_optional_field_name(raw, "prediction_field_name", "prediction_field")
    confidence_field_name = _parse_optional_field_name(raw, "confidence_field_name", "confidence_field")
    rationale_field_name = _parse_optional_field_name(raw, "rationale_field_name", "rationale_field")

    if prediction_field_name is None:
        prediction_field_name = _find_expected_output_field(expected_output_fields, "prediction")
    if confidence_field_name is None:
        confidence_field_name = _find_expected_output_field(expected_output_fields, "confidence")
    if rationale_field_name is None:
        rationale_field_name = _find_expected_output_field(expected_output_fields, "rationale")

    normalized_expected_fields = list(expected_output_fields)
    for field_name in (
        probability_field_name,
        prediction_field_name,
        confidence_field_name,
        rationale_field_name,
    ):
        if field_name is not None and field_name not in normalized_expected_fields:
            normalized_expected_fields.append(field_name)

    if not normalized_expected_fields:
        raise ValueError("single-judge prompt config does not describe any structured JSON output fields")

    return LoadedSingleJudgePrompt(
        source_path=path,
        prompt_name=path.stem,
        prompt_version=prompt_version,
        language=language,
        system_prompt=system_prompt,
        user_prompt_template=user_prompt_template,
        output_format=output_format,
        probability_field_name=probability_field_name,
        prediction_field_name=prediction_field_name,
        confidence_field_name=confidence_field_name,
        rationale_field_name=rationale_field_name,
        expected_output_fields=tuple(normalized_expected_fields),
        default_threshold=_parse_threshold(raw),
        generation_params=_parse_generation_params(raw, prompt_kind="single-judge"),
        raw_config=dict(raw),
    )


def load_pairwise_judge_prompt(path: Path, *, language: str) -> LoadedPairwiseJudgePrompt:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"pairwise prompt config does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"pairwise prompt config is not a file: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"pairwise prompt config must be a JSON object: {path}")

    prompt_version = normalize_optional_string(raw.get("prompt_version"))
    if prompt_version is None:
        raise ValueError("pairwise prompt config must define a string prompt_version")
    if "system_prompt" not in raw:
        raise ValueError("pairwise prompt config is missing system_prompt")
    if "user_prompt_template" not in raw:
        raise ValueError("pairwise prompt config is missing user_prompt_template")

    system_prompt = _parse_text_or_language_mapping(raw["system_prompt"], language=language, context="system_prompt")
    user_prompt_template = _parse_text_or_language_mapping(
        raw["user_prompt_template"],
        language=language,
        context="user_prompt_template",
    )
    output_format = _parse_output_format(raw, prompt_kind="pairwise")
    expected_output_fields = _extract_output_fields(user_prompt_template)
    decision_field_name = _infer_pairwise_decision_field_name(raw, expected_output_fields=expected_output_fields)
    decision_a_token, decision_b_token, decision_tie_token = _infer_pairwise_decision_tokens(
        raw,
        user_prompt_template=user_prompt_template,
        decision_field_name=decision_field_name,
    )

    pick_if_given_field_name = _parse_optional_field_name(raw, "pick_if_given_field_name", "pick_if_given_field")
    pick_if_swapped_field_name = _parse_optional_field_name(raw, "pick_if_swapped_field_name", "pick_if_swapped_field")
    if pick_if_given_field_name is None:
        pick_if_given_field_name = _find_expected_output_field(expected_output_fields, "pick_if_given")
    if pick_if_swapped_field_name is None:
        pick_if_swapped_field_name = _find_expected_output_field(expected_output_fields, "pick_if_swapped")

    ai_probability_a_field_name = _infer_pairwise_probability_field_name(
        raw,
        expected_output_fields=expected_output_fields,
        side_name="A",
    )
    ai_probability_b_field_name = _infer_pairwise_probability_field_name(
        raw,
        expected_output_fields=expected_output_fields,
        side_name="B",
    )
    confidence_field_name = _parse_optional_field_name(raw, "confidence_field_name", "confidence_field")
    rationale_field_name = _parse_optional_field_name(raw, "rationale_field_name", "rationale_field")
    if confidence_field_name is None:
        confidence_field_name = _find_expected_output_field(expected_output_fields, "confidence")
    if rationale_field_name is None:
        rationale_field_name = _find_expected_output_field(expected_output_fields, "rationale")

    normalized_expected_fields = list(expected_output_fields)
    for field_name in (
        decision_field_name,
        pick_if_given_field_name,
        pick_if_swapped_field_name,
        ai_probability_a_field_name,
        ai_probability_b_field_name,
        confidence_field_name,
        rationale_field_name,
    ):
        if field_name is not None and field_name not in normalized_expected_fields:
            normalized_expected_fields.append(field_name)

    if not normalized_expected_fields:
        raise ValueError("pairwise prompt config does not describe any structured JSON output fields")

    return LoadedPairwiseJudgePrompt(
        source_path=path,
        prompt_name=path.stem,
        prompt_version=prompt_version,
        language=language,
        system_prompt=system_prompt,
        user_prompt_template=user_prompt_template,
        output_format=output_format,
        decision_field_name=decision_field_name,
        decision_a_token=decision_a_token,
        decision_b_token=decision_b_token,
        decision_tie_token=decision_tie_token,
        pick_if_given_field_name=pick_if_given_field_name,
        pick_if_swapped_field_name=pick_if_swapped_field_name,
        ai_probability_a_field_name=ai_probability_a_field_name,
        ai_probability_b_field_name=ai_probability_b_field_name,
        confidence_field_name=confidence_field_name,
        rationale_field_name=rationale_field_name,
        expected_output_fields=tuple(normalized_expected_fields),
        generation_params=_parse_generation_params(raw, prompt_kind="pairwise"),
        raw_config=dict(raw),
    )
