from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..data.preprocess import normalize_token
from ..data.schema import CanonicalReviewRow
from ..runtime.local_generation import PromptTokenBudgetInspection, get_local_chat_runtime
from ..runtime.model_registry import (
    ResolvedLocalModel,
    available_real_local_backends,
    normalize_backend_name,
    resolve_local_model,
)
from .prompt_loader import PromptMessage


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    prompt_name: str
    prompt_version: str
    review_field: str
    score_field: str
    messages: tuple[PromptMessage, ...]
    target_row: CanonicalReviewRow
    selected_exemplar_ids: tuple[str, ...]
    generation_attempt: int
    generator_backend: str
    seed: int
    temperature: float
    top_p: float
    max_new_tokens: int
    thinking_enabled: bool = False
    structured_output: bool = False
    extra_generation_params: dict[str, Any] = field(default_factory=dict)


class GenerationBackend(Protocol):
    name: str
    mode: str

    def generate(self, request: GenerationRequest) -> str:
        ...


@dataclass(frozen=True, slots=True)
class MockGeneratorBackend:
    name: str = "mock_generator"
    mode: str = "mock"

    def generate(self, request: GenerationRequest) -> str:
        target = request.target_row
        sentiment_key = normalize_token(target.sentiment) or "neutral"
        score = _deterministic_score(request, sentiment_key)
        tone = {
            "pos": "positive",
            "positive": "positive",
            "neg": "negative",
            "negative": "negative",
        }.get(sentiment_key, "neutral")
        adjective = _deterministic_adjective(request, sentiment_key)
        exemplar_summary = ", ".join(request.selected_exemplar_ids) if request.selected_exemplar_ids else "none"
        review_text = (
            f"A {adjective} {target.domain} review for the {target.split} split in {target.language}. "
            f"It carries a {tone} tone and is tied to source human review {request.target_row.review_id}. "
            f"Selected exemplars: {exemplar_summary}."
        )
        payload = {
            request.review_field: review_text,
            request.score_field: score,
        }
        return json.dumps(payload, ensure_ascii=False)


@dataclass(slots=True)
class LocalGenerationBackend:
    resolved_model: ResolvedLocalModel
    device_preference: str | None = None
    adapter_path: Path | None = None
    mode: str = "local_transformers"
    last_generation_metadata: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    @property
    def name(self) -> str:
        return self.resolved_model.spec.backend_name

    @property
    def model_path(self) -> Path:
        return self.resolved_model.model_path

    def generate(self, request: GenerationRequest) -> str:
        runtime = get_local_chat_runtime(
            self.resolved_model,
            device_preference=self.device_preference,
            adapter_path=self.adapter_path,
        )
        output = runtime.generate_text(
            request.messages,
            seed=request.seed,
            temperature=request.temperature,
            top_p=request.top_p,
            max_new_tokens=request.max_new_tokens,
            thinking_enabled=request.thinking_enabled,
            structured_output=request.structured_output,
            extra_generation_params=request.extra_generation_params,
        )
        self.last_generation_metadata = dict(getattr(runtime, "last_generation_metadata", {}) or {})
        return output

    def inspect_prompt_token_budget(
        self,
        messages,
        *,
        thinking_enabled: bool = False,
    ) -> PromptTokenBudgetInspection:
        runtime = get_local_chat_runtime(
            self.resolved_model,
            device_preference=self.device_preference,
            adapter_path=self.adapter_path,
        )
        return runtime.inspect_prompt_token_budget(messages, thinking_enabled=thinking_enabled)

    def count_text_tokens(self, text: str) -> int:
        runtime = get_local_chat_runtime(
            self.resolved_model,
            device_preference=self.device_preference,
            adapter_path=self.adapter_path,
        )
        return runtime.count_text_tokens(text)


def _deterministic_score(request: GenerationRequest, sentiment_key: str) -> int:
    if sentiment_key in {"pos", "positive"}:
        lo, hi = 7, 10
    elif sentiment_key in {"neg", "negative"}:
        lo, hi = 1, 6
    else:
        lo, hi = 4, 7

    digest = hashlib.sha256(
        f"{request.seed}:{request.prompt_version}:{request.target_row.review_id}:{request.target_row.split}:{sentiment_key}".encode(
            "utf-8"
        )
    ).hexdigest()
    span = hi - lo + 1
    return lo + int(digest[:8], 16) % span


def _deterministic_adjective(request: GenerationRequest, sentiment_key: str) -> str:
    pool = {
        "pos": ("warm", "bright", "gentle", "lively", "steady"),
        "positive": ("warm", "bright", "gentle", "lively", "steady"),
        "neg": ("flat", "slow", "uneven", "thin", "wobbly"),
        "negative": ("flat", "slow", "uneven", "thin", "wobbly"),
    }.get(sentiment_key, ("plain", "direct", "simple", "neutral", "measured"))
    digest = hashlib.sha256(
        f"{request.seed}:{request.prompt_name}:{request.target_row.review_id}:{request.target_row.source}".encode("utf-8")
    ).hexdigest()
    return pool[int(digest[:4], 16) % len(pool)]


def get_generation_backend(
    name: str,
    *,
    model_path_override: Path | str | None = None,
    device_preference: str | None = None,
    adapter_path: Path | str | None = None,
) -> GenerationBackend:
    normalized = normalize_backend_name(name)
    if normalized in {"mock", "mock_generator"}:
        return MockGeneratorBackend()

    if normalized not in set(available_real_local_backends()):
        available = ", ".join(available_generation_backends())
        raise ValueError(f"unsupported generation backend {name!r}; available backends: {available}")

    resolved_model = resolve_local_model(normalized, model_path_override=model_path_override)
    return LocalGenerationBackend(
        resolved_model=resolved_model,
        device_preference=device_preference,
        adapter_path=Path(adapter_path).expanduser() if adapter_path is not None else None,
    )


def available_generation_backends() -> tuple[str, ...]:
    return ("mock_generator", *available_real_local_backends())
