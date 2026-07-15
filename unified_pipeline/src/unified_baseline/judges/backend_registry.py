from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..data.preprocess import normalize_token
from ..data.schema import EvalInputReviewRow, PairwiseEvalInputRow
from ..runtime.local_generation import get_local_chat_runtime
from ..runtime.model_registry import (
    ResolvedLocalModel,
    available_real_local_backends,
    normalize_backend_name,
    resolve_local_model,
)
from .prompt_loader import LoadedPairwiseJudgePrompt, LoadedSingleJudgePrompt, PromptMessage


@dataclass(frozen=True, slots=True)
class SingleJudgeRequest:
    prompt: LoadedSingleJudgePrompt
    messages: tuple[PromptMessage, ...]
    row: EvalInputReviewRow
    judge_backend: str
    seed: int
    temperature: float
    top_p: float
    max_new_tokens: int
    thinking_enabled: bool = False
    structured_output: bool = False
    extra_generation_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PairwiseJudgeRequest:
    prompt: LoadedPairwiseJudgePrompt
    messages: tuple[PromptMessage, ...]
    row: PairwiseEvalInputRow
    judge_backend: str
    seed: int
    temperature: float
    top_p: float
    max_new_tokens: int
    evaluation_pass: str
    thinking_enabled: bool = False
    structured_output: bool = False
    extra_generation_params: dict[str, Any] = field(default_factory=dict)


class SingleJudgeBackend(Protocol):
    name: str
    mode: str

    def judge(self, request: SingleJudgeRequest) -> str:
        ...


class PairwiseJudgeBackend(Protocol):
    name: str
    mode: str

    def judge_pairwise(self, request: PairwiseJudgeRequest) -> str:
        ...


@dataclass(frozen=True, slots=True)
class MockJudgeBackend:
    name: str = "mock_judge"
    mode: str = "mock"

    def judge(self, request: SingleJudgeRequest) -> str:
        probability = _deterministic_generated_probability(request)
        payload: dict[str, object] = {
            request.prompt.probability_field_name: probability,
        }
        if request.prompt.prediction_field_name is not None:
            payload[request.prompt.prediction_field_name] = (
                "AI" if probability >= request.prompt.default_threshold else "HUMAN"
            )
        if request.prompt.confidence_field_name is not None:
            payload[request.prompt.confidence_field_name] = _deterministic_confidence(
                abs(probability - request.prompt.default_threshold)
            )
        if request.prompt.rationale_field_name is not None:
            payload[request.prompt.rationale_field_name] = _single_rationale(request, probability)
        return json.dumps(payload, ensure_ascii=False)

    def judge_pairwise(self, request: PairwiseJudgeRequest) -> str:
        probability_a = _deterministic_pairwise_ai_probability(
            seed=request.seed,
            prompt_version=request.prompt.prompt_version,
            review_id=request.row.left_review_id,
            review_text=request.row.left_text,
            label=request.row.left_label,
            language=request.row.language,
            domain=request.row.domain,
            sentiment=request.row.sentiment,
        )
        probability_b = _deterministic_pairwise_ai_probability(
            seed=request.seed,
            prompt_version=request.prompt.prompt_version,
            review_id=request.row.right_review_id,
            review_text=request.row.right_text,
            label=request.row.right_label,
            language=request.row.language,
            domain=request.row.domain,
            sentiment=request.row.sentiment,
        )

        difference = probability_b - probability_a
        tie_margin = 0.06
        if abs(difference) <= tie_margin:
            decision_token = request.prompt.decision_tie_token
        elif probability_a < probability_b:
            decision_token = request.prompt.decision_a_token
        else:
            decision_token = request.prompt.decision_b_token

        payload: dict[str, object] = {
            request.prompt.decision_field_name: decision_token,
        }
        if request.prompt.pick_if_given_field_name is not None:
            payload[request.prompt.pick_if_given_field_name] = decision_token
        if request.prompt.pick_if_swapped_field_name is not None:
            payload[request.prompt.pick_if_swapped_field_name] = _mirror_pairwise_decision_token(
                decision_token,
                prompt=request.prompt,
            )
        if request.prompt.ai_probability_a_field_name is not None:
            payload[request.prompt.ai_probability_a_field_name] = probability_a
        if request.prompt.ai_probability_b_field_name is not None:
            payload[request.prompt.ai_probability_b_field_name] = probability_b
        if request.prompt.confidence_field_name is not None:
            payload[request.prompt.confidence_field_name] = _deterministic_confidence(abs(difference))
        if request.prompt.rationale_field_name is not None:
            payload[request.prompt.rationale_field_name] = _pairwise_rationale(request, probability_a, probability_b)
        return json.dumps(payload, ensure_ascii=False)


@dataclass(slots=True)
class LocalJudgeBackend:
    resolved_model: ResolvedLocalModel
    device_preference: str | None = None
    mode: str = "local_transformers"

    @property
    def name(self) -> str:
        return self.resolved_model.spec.backend_name

    @property
    def model_path(self) -> Path:
        return self.resolved_model.model_path

    def judge(self, request: SingleJudgeRequest) -> str:
        runtime = get_local_chat_runtime(
            self.resolved_model,
            device_preference=self.device_preference,
        )
        return runtime.generate_text(
            request.messages,
            seed=request.seed,
            temperature=request.temperature,
            top_p=request.top_p,
            max_new_tokens=request.max_new_tokens,
            thinking_enabled=request.thinking_enabled,
            structured_output=request.structured_output,
            extra_generation_params=request.extra_generation_params,
            diagnostic_label="single_judge",
        )

    def judge_pairwise(self, request: PairwiseJudgeRequest) -> str:
        runtime = get_local_chat_runtime(
            self.resolved_model,
            device_preference=self.device_preference,
        )
        return runtime.generate_text(
            request.messages,
            seed=request.seed,
            temperature=request.temperature,
            top_p=request.top_p,
            max_new_tokens=request.max_new_tokens,
            thinking_enabled=request.thinking_enabled,
            structured_output=request.structured_output,
            extra_generation_params=request.extra_generation_params,
        )


def _deterministic_generated_probability(request: SingleJudgeRequest) -> float:
    row = request.row
    text = row.text.casefold()
    score = 0.5

    lexical_cues = (
        ("selected exemplars", 0.22),
        ("source human review", 0.20),
        ("review for the", 0.10),
        ("split in", 0.08),
        ("it carries a", 0.06),
    )
    for cue, delta in lexical_cues:
        if cue in text:
            score += delta

    if row.generator_backend is not None:
        score += 0.06

    source_key = normalize_token(row.source)
    if source_key not in {None, "human"}:
        score += 0.04

    sentiment_key = normalize_token(row.sentiment)
    if sentiment_key in {"neg", "negative"}:
        score += 0.02
    elif sentiment_key in {"pos", "positive"}:
        score -= 0.02

    word_count = len(text.split())
    if word_count <= 8:
        score += 0.03
    elif word_count >= 40:
        score -= 0.03

    score += _stable_jitter(
        payload=(
            f"{request.seed}:{request.prompt.prompt_version}:{request.row.review_id}:"
            f"{request.row.language}:{request.row.domain}:{request.row.text}"
        ),
        scale=0.12,
    )
    bounded = min(0.99, max(0.01, score))
    return round(bounded, 6)


def _deterministic_pairwise_ai_probability(
    *,
    seed: int,
    prompt_version: str,
    review_id: str,
    review_text: str,
    label: str,
    language: str,
    domain: str,
    sentiment: str | None,
) -> float:
    text = review_text.casefold()
    score = 0.48

    lexical_cues = (
        ("selected exemplars", 0.24),
        ("source human review", 0.18),
        ("review for the", 0.10),
        ("split in", 0.08),
        ("it carries a", 0.06),
        ("generated", 0.04),
    )
    for cue, delta in lexical_cues:
        if cue in text:
            score += delta

    word_count = len(text.split())
    if word_count <= 5:
        score += 0.05
    elif word_count >= 35:
        score -= 0.03

    label_key = normalize_token(label)
    if label_key == "generated":
        score += 0.04

    sentiment_key = normalize_token(sentiment)
    if sentiment_key in {"neg", "negative"}:
        score += 0.01

    score += _stable_jitter(
        payload=f"{seed}:{prompt_version}:{review_id}:{language}:{domain}:{review_text}",
        scale=0.10,
    )
    bounded = min(0.99, max(0.01, score))
    return round(bounded, 6)


def _stable_jitter(*, payload: str, scale: float) -> float:
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    numerator = int(digest[:12], 16)
    denominator = float((16**12) - 1)
    fraction = numerator / denominator if denominator > 0 else 0.5
    return (fraction - 0.5) * 2.0 * scale


def _deterministic_confidence(margin: float) -> float:
    return round(min(0.99, 0.55 + (abs(margin) * 0.8)), 6)


def _single_rationale(request: SingleJudgeRequest, probability: float) -> str:
    text = request.row.text.casefold()
    if "selected exemplars" in text or "source human review" in text:
        return "Smoke-test heuristic found templated boilerplate cues."
    if probability >= request.prompt.default_threshold:
        return "Smoke-test heuristic found mildly synthetic wording cues."
    return "Smoke-test heuristic found relatively organic wording cues."


def _pairwise_rationale(request: PairwiseJudgeRequest, probability_a: float, probability_b: float) -> str:
    left_text = request.row.left_text.casefold()
    right_text = request.row.right_text.casefold()
    left_templated = "selected exemplars" in left_text or "source human review" in left_text
    right_templated = "selected exemplars" in right_text or "source human review" in right_text
    if left_templated and not right_templated:
        return "Review A shows stronger templated boilerplate cues."
    if right_templated and not left_templated:
        return "Review B shows stronger templated boilerplate cues."
    if abs(probability_a - probability_b) <= 0.06:
        return "Smoke-test heuristic found similar human-likeness cues."
    return "Smoke-test heuristic preferred the more organic-seeming review."


def _mirror_pairwise_decision_token(token: str, *, prompt: LoadedPairwiseJudgePrompt) -> str:
    normalized = normalize_token(token)
    if normalized == normalize_token(prompt.decision_a_token):
        return prompt.decision_b_token
    if normalized == normalize_token(prompt.decision_b_token):
        return prompt.decision_a_token
    return prompt.decision_tie_token


def _build_local_judge_backend(
    name: str,
    *,
    model_path_override: Path | str | None = None,
    device_preference: str | None = None,
) -> LocalJudgeBackend:
    resolved_model = resolve_local_model(name, model_path_override=model_path_override)
    return LocalJudgeBackend(
        resolved_model=resolved_model,
        device_preference=device_preference,
    )


def get_judge_backend(
    name: str,
    *,
    model_path_override: Path | str | None = None,
    device_preference: str | None = None,
) -> SingleJudgeBackend:
    normalized = normalize_backend_name(name)
    if normalized in {"mock", "mock_judge"}:
        return MockJudgeBackend()

    if normalized not in set(available_real_local_backends()):
        available = ", ".join(available_judge_backends())
        raise ValueError(f"unsupported single-judge backend {name!r}; available backends: {available}")
    return _build_local_judge_backend(
        normalized,
        model_path_override=model_path_override,
        device_preference=device_preference,
    )


def get_pairwise_judge_backend(
    name: str,
    *,
    model_path_override: Path | str | None = None,
    device_preference: str | None = None,
) -> PairwiseJudgeBackend:
    normalized = normalize_backend_name(name)
    if normalized in {"mock", "mock_judge"}:
        return MockJudgeBackend()

    if normalized not in set(available_real_local_backends()):
        available = ", ".join(available_judge_backends())
        raise ValueError(f"unsupported pairwise judge backend {name!r}; available backends: {available}")
    return _build_local_judge_backend(
        normalized,
        model_path_override=model_path_override,
        device_preference=device_preference,
    )


def available_judge_backends() -> tuple[str, ...]:
    return ("mock_judge", *available_real_local_backends())
