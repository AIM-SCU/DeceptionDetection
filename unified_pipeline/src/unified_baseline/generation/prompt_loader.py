from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..data.preprocess import normalize_optional_string, normalize_token


@dataclass(frozen=True, slots=True)
class PromptMessage:
    role: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True, slots=True)
class FewShotConfig:
    enabled: bool
    k: int
    selection_strategy: str
    exemplar_seed: int | None
    exemplar_pool_split: str
    train_csv: str | None
    text_col: str | None
    label_col: str | None
    match_sentiment: bool
    match_length_bin: bool
    match_topic_cluster: bool
    seed_offset: int
    pos_score_min: int | None
    pos_score_max: int | None
    neg_score_min: int | None
    neg_score_max: int | None
    max_exemplar_similarity_allowed: float | None
    log_exemplar_text: bool
    log_exemplar_ids: bool
    log_exemplar_metadata: bool
    prevent_eval_exemplar_overlap: bool


@dataclass(frozen=True, slots=True)
class LoadedGenerationPrompt:
    source_path: Path
    prompt_name: str
    prompt_version: str
    language: str
    system_prompt: str
    user_prompt_templates: dict[str, str]
    output_format: str
    assistant_payload_format: str
    review_field: str
    score_field: str
    fewshot: FewShotConfig
    generation_params: dict[str, Any]
    raw_config: dict[str, Any]

    @property
    def num_exemplars(self) -> int:
        return self.fewshot.k if self.fewshot.enabled else 0

    def user_prompt_for(self, sentiment: str | None, **template_values: Any) -> str:
        if sentiment is None:
            raise ValueError("target row is missing sentiment; cannot render the user prompt")

        key = normalize_token(sentiment)
        template = self.user_prompt_templates.get(key or "")
        if template is None:
            available = ", ".join(sorted(self.user_prompt_templates))
            raise ValueError(f"unsupported sentiment {sentiment!r}; available templates: {available}")

        values = dict(template_values)
        values.setdefault("language", self.language)
        values.setdefault("sentiment", sentiment)
        return _safe_format(
            template,
            **values,
        )

    def system_message(self) -> str:
        return self.system_prompt

    def format_assistant_payload(self, *, review_text: str, review_score: int | None = None) -> str:
        if self.assistant_payload_format == "plain_text":
            return review_text
        if self.assistant_payload_format == "json":
            if review_score is None:
                raise ValueError("JSON assistant payloads require a review score")
            return json.dumps(
                {self.review_field: review_text, self.score_field: review_score},
                ensure_ascii=False,
            )
        raise ValueError(f"unsupported assistant payload format: {self.assistant_payload_format!r}")

    def render_messages(
        self,
        *,
        target_values: Mapping[str, Any],
        selected_exemplars: Sequence[Mapping[str, Any]],
        target_split: str,
        target_review_id: str,
        source_human_review_id: str,
    ) -> tuple[PromptMessage, ...]:
        messages: list[PromptMessage] = [PromptMessage(role="system", content=self.system_message())]
        if self.num_exemplars > 0:
            for exemplar in selected_exemplars:
                exemplar_sentiment = normalize_optional_string(exemplar.get("sentiment"))
                exemplar_values = dict(exemplar)
                exemplar_values.pop("sentiment", None)
                exemplar_values.pop("score", None)
                exemplar_values.pop("text", None)
                exemplar_values.pop("review_text", None)
                exemplar_user = self.user_prompt_for(exemplar_sentiment, **exemplar_values)
                messages.append(PromptMessage(role="user", content=exemplar_user))
                messages.append(
                    PromptMessage(
                        role="assistant",
                        content=self.format_assistant_payload(
                            review_text=str(exemplar.get("text") or exemplar.get("review_text") or ""),
                            review_score=_coerce_optional_int(exemplar.get("score")),
                        ),
                    )
                )

        target_sentiment = normalize_optional_string(target_values.get("sentiment"))
        target_template_values = dict(target_values)
        target_template_values.pop("sentiment", None)
        final_user = _safe_format(
            self.user_prompt_for(target_sentiment, **target_template_values),
            split=target_split,
            review_id=target_review_id,
            source_human_review_id=source_human_review_id,
        )
        messages.append(PromptMessage(role="user", content=final_user))
        return tuple(messages)


def _safe_format(template: str, **kwargs: Any) -> str:
    class _SafeDict(dict[str, Any]):
        def __missing__(self, key: str) -> str:
            return "{" + key + "}"

    return template.format_map(_SafeDict(kwargs))


def _select_mapping_value(mapping: Mapping[str, Any], *, language: str, context: str) -> str:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{context} must be a mapping or string")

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


def _parse_generation_params(raw_config: Mapping[str, Any]) -> dict[str, Any]:
    params = raw_config.get("generation_params")
    if params is None:
        return {}
    if not isinstance(params, Mapping):
        raise ValueError("generation_params must be a mapping when present")
    return dict(params)


def _parse_mode_field(raw_config: Mapping[str, Any], key: str, *, fallback: str) -> str:
    raw_value = raw_config.get(key)
    if raw_value is None:
        return fallback
    value = normalize_token(raw_value)
    allowed = {"json", "plain_text"}
    if value not in allowed:
        raise ValueError(f"{key} must be one of: {', '.join(sorted(allowed))}")
    return value


def _infer_output_format(raw_config: Mapping[str, Any], *, path: Path) -> str:
    prompt_version = normalize_token(raw_config.get("prompt_version"))
    prompt_name = normalize_token(path.stem)
    if prompt_version is not None and "maideup_baseline" in prompt_version:
        return "plain_text"
    if prompt_name is not None and "maideup_baseline" in prompt_name:
        return "plain_text"
    return "json"


def _parse_field_name(raw_config: Mapping[str, Any], key: str, *, default: str) -> str:
    value = normalize_optional_string(raw_config.get(key))
    return value or default


def _parse_fewshot(raw_config: Mapping[str, Any]) -> FewShotConfig:
    fewshot = raw_config.get("fewshot")
    if not isinstance(fewshot, Mapping):
        raise ValueError("generation prompt is missing the fewshot mapping")

    enabled = bool(fewshot.get("enabled", False))
    k_value = fewshot.get("fewshot_k", fewshot.get("k", 2 if enabled else 0))
    k = int(k_value) if k_value is not None else (2 if enabled else 0)
    if k < 0:
        raise ValueError("fewshot.k/fewshot_k must be greater than or equal to 0")
    selection_strategy = normalize_optional_string(
        fewshot.get("exemplar_selection_strategy", fewshot.get("selection_strategy"))
    ) or "random_same_sentiment"
    allowed_strategies = {
        "random_same_sentiment",
        "length_matched",
        "topic_matched",
        "length_and_topic_matched",
    }
    if selection_strategy not in allowed_strategies:
        raise ValueError(
            "fewshot.exemplar_selection_strategy must be one of: "
            + ", ".join(sorted(allowed_strategies))
        )
    exemplar_seed_value = fewshot.get("exemplar_seed")
    exemplar_seed = int(exemplar_seed_value) if exemplar_seed_value is not None else None
    exemplar_pool_split = normalize_optional_string(fewshot.get("exemplar_pool_split")) or "exemplar"
    if exemplar_pool_split != "exemplar":
        raise ValueError("fewshot.exemplar_pool_split currently must be 'exemplar'")
    train_csv = normalize_optional_string(fewshot.get("train_csv"))
    text_col = normalize_optional_string(fewshot.get("text_col"))
    label_col = normalize_optional_string(fewshot.get("label_col"))
    match_sentiment = bool(fewshot.get("exemplar_match_sentiment", fewshot.get("match_sentiment", True)))
    match_length_bin = bool(fewshot.get("exemplar_match_length_bin", fewshot.get("match_length_bin", False)))
    match_topic_cluster = bool(fewshot.get("exemplar_match_topic_cluster", fewshot.get("match_topic_cluster", False)))
    seed_offset = int(fewshot.get("seed_offset", 0))
    pos_score_min = fewshot.get("pos_score_min")
    pos_score_max = fewshot.get("pos_score_max")
    neg_score_min = fewshot.get("neg_score_min")
    neg_score_max = fewshot.get("neg_score_max")
    max_similarity = fewshot.get("max_exemplar_similarity_allowed")

    return FewShotConfig(
        enabled=enabled,
        k=k,
        selection_strategy=selection_strategy,
        exemplar_seed=exemplar_seed,
        exemplar_pool_split=exemplar_pool_split,
        train_csv=train_csv,
        text_col=text_col,
        label_col=label_col,
        match_sentiment=match_sentiment,
        match_length_bin=match_length_bin,
        match_topic_cluster=match_topic_cluster,
        seed_offset=seed_offset,
        pos_score_min=int(pos_score_min) if pos_score_min is not None else None,
        pos_score_max=int(pos_score_max) if pos_score_max is not None else None,
        neg_score_min=int(neg_score_min) if neg_score_min is not None else None,
        neg_score_max=int(neg_score_max) if neg_score_max is not None else None,
        max_exemplar_similarity_allowed=float(max_similarity) if max_similarity is not None else None,
        log_exemplar_text=bool(fewshot.get("log_exemplar_text", False)),
        log_exemplar_ids=bool(fewshot.get("log_exemplar_ids", True)),
        log_exemplar_metadata=bool(fewshot.get("log_exemplar_metadata", True)),
        prevent_eval_exemplar_overlap=bool(fewshot.get("prevent_eval_exemplar_overlap", True)),
    )


def _coerce_optional_int(value: Any) -> int | None:
    text = normalize_optional_string(value)
    if text is None:
        return None
    return int(text)


def load_generation_prompt(path: Path, *, language: str) -> LoadedGenerationPrompt:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"generation prompt config does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"generation prompt config is not a file: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"generation prompt config must be a JSON object: {path}")

    if "prompt_version" not in raw or not isinstance(raw["prompt_version"], str):
        raise ValueError("generation prompt config must define a string prompt_version")
    if "system_prompt" not in raw:
        raise ValueError("generation prompt config is missing system_prompt")
    if "user_prompt_templates" not in raw:
        raise ValueError("generation prompt config is missing user_prompt_templates")

    system_prompt_raw = raw["system_prompt"]
    if isinstance(system_prompt_raw, str):
        system_prompt = system_prompt_raw
    elif isinstance(system_prompt_raw, Mapping):
        system_prompt = _select_mapping_value(system_prompt_raw, language=language, context="system_prompt")
    else:
        raise ValueError("system_prompt must be a string or mapping")

    user_prompt_templates_raw = raw["user_prompt_templates"]
    if not isinstance(user_prompt_templates_raw, Mapping):
        raise ValueError("user_prompt_templates must be a mapping")

    user_prompt_templates: dict[str, str] = {}
    for sentiment_key, value in user_prompt_templates_raw.items():
        normalized_key = normalize_token(str(sentiment_key))
        if normalized_key is None:
            raise ValueError("user_prompt_templates contains an empty sentiment key")
        if isinstance(value, str):
            user_prompt_templates[normalized_key] = value
        elif isinstance(value, Mapping):
            user_prompt_templates[normalized_key] = _select_mapping_value(
                value,
                language=language,
                context=f"user_prompt_templates[{sentiment_key!r}]",
            )
        else:
            raise ValueError(f"user_prompt_templates[{sentiment_key!r}] must be a string or mapping")

    if not user_prompt_templates:
        raise ValueError("generation prompt config does not contain any user prompt templates")

    fewshot = _parse_fewshot(raw)
    generation_params = _parse_generation_params(raw)
    output_format = _parse_mode_field(raw, "output_format", fallback=_infer_output_format(raw, path=path))
    assistant_payload_format = _parse_mode_field(
        raw,
        "assistant_payload_format",
        fallback=output_format,
    )
    review_field = _parse_field_name(raw, "review_field", default="Review")
    score_field = _parse_field_name(raw, "score_field", default="Review_Score")

    return LoadedGenerationPrompt(
        source_path=path,
        prompt_name=path.stem,
        prompt_version=raw["prompt_version"],
        language=language,
        system_prompt=system_prompt,
        user_prompt_templates=user_prompt_templates,
        output_format=output_format,
        assistant_payload_format=assistant_payload_format,
        review_field=review_field,
        score_field=score_field,
        fewshot=fewshot,
        generation_params=generation_params,
        raw_config=dict(raw),
    )
