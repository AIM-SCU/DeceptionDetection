from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import ArtifactPaths
from .config import yaml
from .data.preprocess import normalize_text
from .data.schema import GeneratedReviewRow, load_canonical_rows, load_generated_rows, write_generated_csv
from .generation.backend_registry import GenerationRequest, get_generation_backend
from .generation.exemplar_selector import select_exemplars
from .generation.length_matching import compute_target_word_range, count_chars, count_words
from .generation.length_matching import LengthTarget
from .generation.parser import parse_generation_output
from .generation.prompt_loader import LoadedGenerationPrompt, load_generation_prompt
from .generation.prompt_loader import PromptMessage
from .generation.runner import (
    _build_exemplar_prompt_values,
    _build_row_prompt_values,
    _parse_generation_response,
)
from .integrity.generated_text_wrappers import detect_generated_text_wrapper
from .integrity.language_checks import check_language_rows
from .runtime.local_generation import (
    EffectiveGenerationSettings,
    resolve_effective_generation_settings,
    unload_all_local_chat_runtimes,
)
from .runtime.model_registry import normalize_backend_name
from .sanity.repetition import normalized_text as final_sanity_normalized_text
from .repair_manifest import (
    FROZEN_CELL_IDS,
    REPAIR_VERSION,
    RepairManifestError,
    repair_seed,
)


SCHEMA_VERSION = 1
DEFAULT_ATTEMPT_BUDGET = 5
DEFAULT_REPAIR_ROUND = 1
RATIO_LOW = 0.90
RATIO_HIGH = 1.10
REPAIR_CONFIG_SCHEMA_VERSION = 1
REPAIR_ATTEMPT_LOG = "repair_attempts_lenmatched.jsonl"
DEFAULT_AUGMENTATION_ID = "repair_v1_final_augmentation1"
AUGMENTATION_ATTEMPT_LOG = "final_augmentation1_attempts.jsonl"
AUGMENTATION_CHECKPOINT_NAME = "final_augmentation1_checkpoint.json"
AUGMENTATION_COMPLETION_NAME = "final_augmentation1_completion.json"
AUGMENTATION_PROVENANCE_NAME = "final_augmentation1_provenance.json"
CHECKPOINT_NAME = "repair_checkpoint.json"
COMPLETION_NAME = "repair_completion.json"
PROVENANCE_NAME = "repair_provenance.json"
TOKEN_BUDGET_TOKENS_PER_WORD_SAFETY_MULTIPLIER = 1.35
TOKEN_BUDGET_ADDITIVE_SAFETY_TOKENS = 32
TOKEN_BUDGET_UPPER_SAFETY_CAP = 4096
LENGTH_FEEDBACK_TEMPLATE_VERSION = "repair_length_feedback_v1"
LENGTH_FEEDBACK_TEMPLATE_IDS = {
    "english": "repair_length_feedback_en_v1",
    "nepali": "repair_length_feedback_ne_v1",
}


class RepairGenerationError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class RepairTokenBudget:
    parent_max_new_tokens: int
    effective_max_new_tokens: int
    prompt_token_count: int | None
    context_window: int | None
    available_context_tokens: int | None
    source_token_count: int | None
    source_word_count: int
    tokens_per_word_estimate: float
    allowed_max_words: int
    required_tokens_for_allowed_max: int
    safety_multiplier: float
    additive_safety_tokens: int
    upper_safety_cap: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RepairGenerationConfig:
    repair_version: str = REPAIR_VERSION
    repair_round: int = DEFAULT_REPAIR_ROUND
    attempt_budget: int = DEFAULT_ATTEMPT_BUDGET
    output_format: str = "plain_text"
    review_field: str = "Review"
    length_ratio_low: float = RATIO_LOW
    length_ratio_high: float = RATIO_HIGH
    require_no_closest_valid_fallback: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPAIR_CONFIG_SCHEMA_VERSION,
            "repair_version": self.repair_version,
            "repair_round": self.repair_round,
            "attempt_budget": self.attempt_budget,
            "output_format": self.output_format,
            "review_field": self.review_field,
            "length_ratio_low": self.length_ratio_low,
            "length_ratio_high": self.length_ratio_high,
            "require_no_closest_valid_fallback": self.require_no_closest_valid_fallback,
        }

    @property
    def sha256(self) -> str:
        return _digest_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class AugmentationGenerationConfig:
    repair_version: str = REPAIR_VERSION
    augmentation_id: str = DEFAULT_AUGMENTATION_ID
    augmentation_round: int = 1
    attempt_budget: int = DEFAULT_ATTEMPT_BUDGET
    output_format: str = "plain_text"
    review_field: str = "Review"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPAIR_CONFIG_SCHEMA_VERSION,
            "repair_version": self.repair_version,
            "augmentation_id": self.augmentation_id,
            "augmentation_round": self.augmentation_round,
            "attempt_budget": self.attempt_budget,
            "output_format": self.output_format,
            "review_field": self.review_field,
        }

    @property
    def sha256(self) -> str:
        return _digest_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class RepairDryRun:
    cell_id: str
    parent_run_id: str
    new_run_id: str
    output_path: str
    target_counts: dict[str, int]
    untouched_counts: dict[str, int]
    acceptance_rules: dict[str, int]
    manifest_sha256: str
    config_sha256: str
    round_unresolved_counts: dict[str, int] | None = None
    active_round_target_count: int | None = None


@dataclass(frozen=True, slots=True)
class AugmentationDryRun:
    cell_id: str
    parent_run_id: str
    repair_run_id: str
    output_path: str
    augmentation_id: str
    augmentation_round: int
    target_count: int
    target_counts: dict[str, int]
    augmentation_spec_sha256: str
    repair_manifest_sha256: str
    repair_checkpoint_sha256: str
    repair_attempt_log_sha256: str
    config_sha256: str


@dataclass(frozen=True, slots=True)
class RepairResult:
    cell_id: str
    parent_run_id: str
    new_run_id: str
    output_path: Path
    completed_count: int
    unresolved: tuple[str, ...]
    repaired_population_hashes: dict[str, str]
    untouched_row_digests: dict[str, str]
    replacement_hashes: dict[str, str]
    outcome: str


@dataclass(frozen=True, slots=True)
class AugmentationResult:
    cell_id: str
    parent_run_id: str
    repair_run_id: str
    output_path: Path
    accepted_count: int
    unresolved: tuple[str, ...]
    candidate_hashes: dict[str, str]
    outcome: str


FakeOrRealGenerator = Callable[..., str]


@dataclass(slots=True)
class ProductionRepairGenerator:
    context: dict[str, Any]
    prompt: LoadedGenerationPrompt
    generation_settings: EffectiveGenerationSettings
    backend: Any
    human_by_id: dict[str, Any]
    exemplar_by_id: dict[str, Any]
    last_token_budget_metadata: dict[str, Any] | None = None
    last_retry_feedback_metadata: dict[str, Any] | None = None

    def __call__(
        self,
        entry: dict[str, Any],
        seed: int,
        attempt_number: int,
        retry_context: Mapping[str, Any] | None = None,
    ) -> str:
        self.last_token_budget_metadata = {}
        self.last_retry_feedback_metadata = None
        key = (entry["split"], entry["review_id"])
        parent_row = self.context["parent_by_key"][key]
        target_row = self.human_by_id.get(str(entry["source_human_review_id"]))
        if target_row is None:
            raise RepairGenerationError(
                f"source human row not found for repair target: {entry['split']}:{entry['review_id']} "
                f"source={entry['source_human_review_id']}"
            )
        selected_exemplars = self._selected_exemplars(parent_row, target_row)
        selected_exemplar_summary = [
            _build_exemplar_prompt_values(self.prompt, row)
            for row in selected_exemplars
        ]
        messages = self.prompt.render_messages(
            target_values=_build_row_prompt_values(
                target_row,
                length_target=self._length_target(parent_row, entry, seed),
            ),
            selected_exemplars=selected_exemplar_summary,
            target_split=str(entry["split"]),
            target_review_id=str(target_row.review_id),
            source_human_review_id=str(target_row.review_id),
        )
        feedback = _render_retry_feedback(
            retry_context=retry_context,
            prompt_language=self.prompt.language,
            output_format=self.prompt.output_format,
        )
        if feedback is not None:
            messages = (*messages, PromptMessage(role="user", content=feedback["rendered_feedback"]))
            self.last_retry_feedback_metadata = feedback["metadata"]
        request = GenerationRequest(
            prompt_name=self.prompt.prompt_name,
            prompt_version=self.prompt.prompt_version,
            review_field=self.prompt.review_field,
            score_field=self.prompt.score_field,
            messages=messages,
            target_row=target_row,
            selected_exemplar_ids=tuple(row.review_id for row in selected_exemplars),
            generation_attempt=attempt_number,
            generator_backend=str(self.context["cell"]["generator_backend"]),
            seed=seed,
            temperature=self.generation_settings.temperature,
            top_p=self.generation_settings.top_p,
            max_new_tokens=self.generation_settings.max_new_tokens,
            thinking_enabled=bool(
                (self.context["manifest"].get("generator") or {})
                .get("decoding", {})
                .get("thinking_enabled", False)
            ),
            structured_output=self.prompt.output_format == "json",
            extra_generation_params=dict(self.generation_settings.extra_generation_params),
        )
        budget = self._target_aware_token_budget(
            entry=entry,
            parent_row=parent_row,
            target_row=target_row,
            messages=messages,
            thinking_enabled=request.thinking_enabled,
        )
        self.last_token_budget_metadata = budget.to_dict()
        request = GenerationRequest(
            prompt_name=request.prompt_name,
            prompt_version=request.prompt_version,
            review_field=request.review_field,
            score_field=request.score_field,
            messages=request.messages,
            target_row=request.target_row,
            selected_exemplar_ids=request.selected_exemplar_ids,
            generation_attempt=request.generation_attempt,
            generator_backend=request.generator_backend,
            seed=request.seed,
            temperature=request.temperature,
            top_p=request.top_p,
            max_new_tokens=budget.effective_max_new_tokens,
            thinking_enabled=request.thinking_enabled,
            structured_output=request.structured_output,
            extra_generation_params=request.extra_generation_params,
        )
        _seed_host_rngs(seed)
        raw_output = self.backend.generate(request)
        parsed = _parse_generation_response(
            raw_output=raw_output,
            prompt=self.prompt,
            thinking_enabled=request.thinking_enabled,
        )
        if self.context["config"].output_format == self.prompt.output_format:
            return raw_output
        if not parsed.parsed_ok:
            return raw_output
        return parsed.text

    def close(self) -> None:
        unload_all_local_chat_runtimes()

    def _selected_exemplars(self, parent_row: GeneratedReviewRow, target_row: Any) -> tuple[Any, ...]:
        metadata = parent_row.metadata_dict()
        selected_ids = tuple(str(item) for item in metadata.get("selected_exemplar_review_ids") or metadata.get("exemplar_ids") or ())
        if selected_ids:
            missing = [review_id for review_id in selected_ids if review_id not in self.exemplar_by_id]
            if missing:
                raise RepairGenerationError(f"parent exemplar IDs are missing from exemplar split: {missing}")
            return tuple(self.exemplar_by_id[review_id] for review_id in selected_ids)
        selected = select_exemplars(
            tuple(self.exemplar_by_id.values()),
            target_row,
            self.prompt,
            global_seed=int(self.context["cell"].get("seed") or self.context["base_seed"]),
        )
        return selected.exemplar_rows

    def _length_target(self, parent_row: GeneratedReviewRow, entry: dict[str, Any], seed: int) -> LengthTarget:
        metadata = parent_row.metadata_dict()
        target = int(entry["target_word_count"])
        minimum, maximum = _allowed_word_interval(entry, parent_row)
        return LengthTarget(
            target_word_count=target,
            target_word_count_min=minimum,
            target_word_count_max=maximum,
            target_char_count=int(metadata.get("target_char_count", count_chars(parent_row.text))),
            target_length_bucket=str(metadata.get("target_length_bucket", "")),
            length_match_mode=str(metadata.get("length_match_mode", "word_count")),
            length_match_reference_split=str(metadata.get("length_match_reference_split", "train")),
            length_match_profile_key=str(metadata.get("length_match_profile_key", "")),
            source_distribution_group=str(metadata.get("source_distribution_group", "")),
            row_generation_seed=seed,
        )

    def _target_aware_token_budget(
        self,
        *,
        entry: dict[str, Any],
        parent_row: GeneratedReviewRow,
        target_row: Any,
        messages: tuple[Any, ...],
        thinking_enabled: bool,
    ) -> RepairTokenBudget:
        parent_max_new_tokens = int(self.generation_settings.max_new_tokens)
        _allowed_min, allowed_max = _allowed_word_interval(entry, parent_row)
        prompt_inspection = self.backend.inspect_prompt_token_budget(
            messages,
            thinking_enabled=thinking_enabled,
        )
        prompt_token_count = int(prompt_inspection.prompt_token_count)
        context_window = prompt_inspection.context_window
        available_context = None if context_window is None else int(context_window) - prompt_token_count
        if available_context is not None and available_context <= 0:
            raise RepairGenerationError(
                f"rendered repair prompt leaves no generation context for {entry['split']}:{entry['review_id']}: "
                f"prompt_tokens={prompt_token_count} context_window={context_window}"
            )

        source_word_count = max(1, count_words(target_row.text, language=getattr(target_row, "language", None)))
        source_token_count = int(self.backend.count_text_tokens(str(target_row.text)))
        tokens_per_word = max(1.0, source_token_count / source_word_count)
        required_tokens = int(
            math.ceil(
                allowed_max
                * tokens_per_word
                * TOKEN_BUDGET_TOKENS_PER_WORD_SAFETY_MULTIPLIER
            )
            + TOKEN_BUDGET_ADDITIVE_SAFETY_TOKENS
        )
        if required_tokens > TOKEN_BUDGET_UPPER_SAFETY_CAP:
            raise RepairGenerationError(
                f"target-aware token budget exceeds safety cap for {entry['split']}:{entry['review_id']}: "
                f"required={required_tokens} cap={TOKEN_BUDGET_UPPER_SAFETY_CAP}"
            )
        effective = max(parent_max_new_tokens, required_tokens)
        if available_context is not None and effective > available_context:
            raise RepairGenerationError(
                f"target-aware token budget does not fit context for {entry['split']}:{entry['review_id']}: "
                f"effective_max_new_tokens={effective} available_context_tokens={available_context} "
                f"prompt_tokens={prompt_token_count} context_window={context_window}"
            )
        return RepairTokenBudget(
            parent_max_new_tokens=parent_max_new_tokens,
            effective_max_new_tokens=effective,
            prompt_token_count=prompt_token_count,
            context_window=context_window,
            available_context_tokens=available_context,
            source_token_count=source_token_count,
            source_word_count=source_word_count,
            tokens_per_word_estimate=tokens_per_word,
            allowed_max_words=allowed_max,
            required_tokens_for_allowed_max=required_tokens,
            safety_multiplier=TOKEN_BUDGET_TOKENS_PER_WORD_SAFETY_MULTIPLIER,
            additive_safety_tokens=TOKEN_BUDGET_ADDITIVE_SAFETY_TOKENS,
            upper_safety_cap=TOKEN_BUDGET_UPPER_SAFETY_CAP,
        )


def load_repair_config(path: Path | None = None) -> RepairGenerationConfig:
    if path is None:
        return RepairGenerationConfig()
    payload = _load_json(path)
    return RepairGenerationConfig(
        repair_version=str(payload.get("repair_version", REPAIR_VERSION)),
        repair_round=int(payload.get("repair_round", DEFAULT_REPAIR_ROUND)),
        attempt_budget=int(payload.get("attempt_budget", DEFAULT_ATTEMPT_BUDGET)),
        output_format=str(payload.get("output_format", "plain_text")),
        review_field=str(payload.get("review_field", "Review")),
        length_ratio_low=float(payload.get("length_ratio_low", RATIO_LOW)),
        length_ratio_high=float(payload.get("length_ratio_high", RATIO_HIGH)),
        require_no_closest_valid_fallback=bool(payload.get("require_no_closest_valid_fallback", True)),
    )


def load_augmentation_config(path: Path | None = None) -> AugmentationGenerationConfig:
    if path is None:
        return AugmentationGenerationConfig()
    payload = _load_json(path)
    return AugmentationGenerationConfig(
        repair_version=str(payload.get("repair_version", REPAIR_VERSION)),
        augmentation_id=str(payload.get("augmentation_id", DEFAULT_AUGMENTATION_ID)),
        augmentation_round=int(payload.get("augmentation_round", 1)),
        attempt_budget=int(payload.get("attempt_budget", DEFAULT_ATTEMPT_BUDGET)),
        output_format=str(payload.get("output_format", "plain_text")),
        review_field=str(payload.get("review_field", "Review")),
    )


def dry_run_repair_generation(
    *,
    repo_root: Path,
    parent_matrix: Path,
    manifest_path: Path,
    cell_id: str,
    parent_output_root: Path,
    repair_output_root: Path,
    config: RepairGenerationConfig | None = None,
) -> RepairDryRun:
    context = _prepare_context(
        repo_root=repo_root,
        parent_matrix=parent_matrix,
        manifest_path=manifest_path,
        cell_id=cell_id,
        parent_output_root=parent_output_root,
        repair_output_root=repair_output_root,
        config=config or RepairGenerationConfig(),
        dry_run=True,
    )
    manifest = context["manifest"]
    generated = context["generated"]
    target_ids = context["target_ids"]
    round_unresolved_counts: dict[str, int] | None = None
    active_round_target_count: int | None = None
    if context["config"].repair_round > DEFAULT_REPAIR_ROUND:
        checkpoint = _load_checkpoint(ArtifactPaths(context["new_run_root"]).generation_dir / CHECKPOINT_NAME)
        _validate_checkpoint_identity(checkpoint, context)
        round_targets = _round_continuation_target_keys(checkpoint, context)
        active_round_target_count = len(round_targets)
        round_unresolved_counts = dict(Counter(split for split, _review_id in round_targets))
    untouched_counts = {
        split: len([row for row in rows if (split, row.review_id) not in target_ids])
        for split, rows in generated.items()
    }
    return RepairDryRun(
        cell_id=cell_id,
        parent_run_id=manifest["parent_run_id"],
        new_run_id=context["new_run_id"],
        output_path=str(context["new_run_root"]),
        target_counts=dict(manifest["target_counts"]),
        untouched_counts=untouched_counts,
        acceptance_rules=_acceptance_rule_counts(manifest["repair_entries"]),
        manifest_sha256=manifest["manifest_sha256"],
        config_sha256=context["config"].sha256,
        round_unresolved_counts=round_unresolved_counts,
        active_round_target_count=active_round_target_count,
    )


def dry_run_candidate_augmentation(
    *,
    repo_root: Path,
    parent_matrix: Path,
    manifest_path: Path,
    augmentation_spec_path: Path,
    cell_id: str,
    parent_output_root: Path,
    repair_output_root: Path,
    config: AugmentationGenerationConfig | None = None,
) -> AugmentationDryRun:
    context = _prepare_augmentation_context(
        repo_root=repo_root,
        parent_matrix=parent_matrix,
        manifest_path=manifest_path,
        augmentation_spec_path=augmentation_spec_path,
        cell_id=cell_id,
        parent_output_root=parent_output_root,
        repair_output_root=repair_output_root,
        config=config or AugmentationGenerationConfig(),
        dry_run=True,
    )
    counts = Counter(str(entry["split"]) for entry in context["augmentation_entries"])
    return AugmentationDryRun(
        cell_id=cell_id,
        parent_run_id=context["manifest"]["parent_run_id"],
        repair_run_id=context["new_run_id"],
        output_path=str(context["new_run_root"]),
        augmentation_id=context["augmentation_config"].augmentation_id,
        augmentation_round=context["augmentation_config"].augmentation_round,
        target_count=len(context["augmentation_entries"]),
        target_counts=dict(counts),
        augmentation_spec_sha256=context["augmentation_spec_sha256"],
        repair_manifest_sha256=context["manifest"]["manifest_sha256"],
        repair_checkpoint_sha256=context["augmentation_spec"]["repair_checkpoint_sha256"],
        repair_attempt_log_sha256=context["augmentation_spec"]["repair_attempt_log_sha256"],
        config_sha256=context["augmentation_config"].sha256,
    )


def build_production_repair_generator(
    *,
    repo_root: Path,
    parent_matrix: Path,
    manifest_path: Path,
    cell_id: str,
    parent_output_root: Path,
    repair_output_root: Path,
    config: RepairGenerationConfig | None = None,
) -> ProductionRepairGenerator:
    config = config or RepairGenerationConfig()
    context = _prepare_context(
        repo_root=repo_root,
        parent_matrix=parent_matrix,
        manifest_path=manifest_path,
        cell_id=cell_id,
        parent_output_root=parent_output_root,
        repair_output_root=repair_output_root,
        config=config,
        dry_run=False,
    )
    _validate_production_repair_contract(context)
    parent_artifacts = ArtifactPaths(context["parent_run_root"])
    prompt = load_generation_prompt(
        _resolve(context["repo_root"], Path(context["cell"]["gen_prompt_config"])),
        language=str(context["cell"]["language"]),
    )
    generation_settings = resolve_effective_generation_settings(
        prompt_generation_params=prompt.generation_params,
        fallback_temperature=float(context["cell"]["generator_temperature"]),
        fallback_top_p=float(context["cell"]["generator_top_p"]),
        fallback_max_new_tokens=int(context["cell"]["generator_max_new_tokens"]),
    )
    _validate_prompt_and_decoding(context, prompt, generation_settings)
    backend = get_generation_backend(
        str(context["cell"]["generator_backend"]),
        model_path_override=context["cell"].get("generator_model_path_override"),
        device_preference=context["cell"].get("backend_device"),
        adapter_path=context["cell"].get("generator_adapter_path"),
    )
    exemplar_rows = load_canonical_rows(parent_artifacts.exemplar_split, expected_split="exemplar")
    train_rows = load_canonical_rows(parent_artifacts.train_split, expected_split="train", expected_label="human")
    test_rows = load_canonical_rows(parent_artifacts.test_split, expected_split="test", expected_label="human")
    return ProductionRepairGenerator(
        context=context,
        prompt=prompt,
        generation_settings=generation_settings,
        backend=backend,
        human_by_id={row.review_id: row for row in (*train_rows, *test_rows)},
        exemplar_by_id={row.review_id: row for row in exemplar_rows},
    )


def build_production_augmentation_generator(
    *,
    repo_root: Path,
    parent_matrix: Path,
    manifest_path: Path,
    augmentation_spec_path: Path,
    cell_id: str,
    parent_output_root: Path,
    repair_output_root: Path,
    config: AugmentationGenerationConfig | None = None,
) -> ProductionRepairGenerator:
    aug_config = config or AugmentationGenerationConfig()
    context = _prepare_augmentation_context(
        repo_root=repo_root,
        parent_matrix=parent_matrix,
        manifest_path=manifest_path,
        augmentation_spec_path=augmentation_spec_path,
        cell_id=cell_id,
        parent_output_root=parent_output_root,
        repair_output_root=repair_output_root,
        config=aug_config,
        dry_run=False,
    )
    _validate_production_repair_contract(context)
    parent_artifacts = ArtifactPaths(context["parent_run_root"])
    prompt = load_generation_prompt(
        _resolve(context["repo_root"], Path(context["cell"]["gen_prompt_config"])),
        language=str(context["cell"]["language"]),
    )
    generation_settings = resolve_effective_generation_settings(
        prompt_generation_params=prompt.generation_params,
        fallback_temperature=float(context["cell"]["generator_temperature"]),
        fallback_top_p=float(context["cell"]["generator_top_p"]),
        fallback_max_new_tokens=int(context["cell"]["generator_max_new_tokens"]),
    )
    _validate_prompt_and_decoding(context, prompt, generation_settings)
    backend = get_generation_backend(
        str(context["cell"]["generator_backend"]),
        model_path_override=context["cell"].get("generator_model_path_override"),
        device_preference=context["cell"].get("backend_device"),
        adapter_path=context["cell"].get("generator_adapter_path"),
    )
    exemplar_rows = load_canonical_rows(parent_artifacts.exemplar_split, expected_split="exemplar")
    train_rows = load_canonical_rows(parent_artifacts.train_split, expected_split="train", expected_label="human")
    test_rows = load_canonical_rows(parent_artifacts.test_split, expected_split="test", expected_label="human")
    return ProductionRepairGenerator(
        context=context,
        prompt=prompt,
        generation_settings=generation_settings,
        backend=backend,
        human_by_id={row.review_id: row for row in (*train_rows, *test_rows)},
        exemplar_by_id={row.review_id: row for row in exemplar_rows},
    )


def run_repair_generation(
    *,
    repo_root: Path,
    parent_matrix: Path,
    manifest_path: Path,
    cell_id: str,
    parent_output_root: Path,
    repair_output_root: Path,
    generator: FakeOrRealGenerator | None,
    config: RepairGenerationConfig | None = None,
    stop_after_accepts: int | None = None,
) -> RepairResult:
    if generator is None:
        raise RepairGenerationError("repair generation requires an injected generator; CLI dry-run never loads real models")
    config = config or RepairGenerationConfig()
    context = _prepare_context(
        repo_root=repo_root,
        parent_matrix=parent_matrix,
        manifest_path=manifest_path,
        cell_id=cell_id,
        parent_output_root=parent_output_root,
        repair_output_root=repair_output_root,
        config=config,
        dry_run=False,
    )
    manifest = context["manifest"]
    generated = context["generated"]
    target_ids = context["target_ids"]
    entries = manifest["repair_entries"]
    new_run_root: Path = context["new_run_root"]
    artifacts = ArtifactPaths(new_run_root)
    checkpoint_path = artifacts.generation_dir / CHECKPOINT_NAME
    checkpoint = _load_checkpoint(checkpoint_path)
    _validate_checkpoint_identity(checkpoint, context)
    active_round_keys = _round_continuation_target_keys(checkpoint, context)
    _ensure_compatible_output_root(new_run_root, context["parent_run_root"], context["repair_output_root"])
    _copy_upstream_lineage_artifacts(context["parent_run_root"], new_run_root)
    _write_pending_stage_statuses(artifacts)
    completed = _completed_from_checkpoint(checkpoint)
    in_progress = _in_progress_from_checkpoint(checkpoint)
    replacement_rows: dict[tuple[str, str], GeneratedReviewRow] = {}
    replacement_hashes: dict[str, str] = {}
    for item in completed:
        key = (item["split"], item["review_id"])
        entry = context["entry_by_key"][key]
        parent_row = context["parent_by_key"][key]
        row = _replacement_row_from_checkpoint(item, parent_row, entry)
        replacement_rows[key] = row
        replacement_hashes[f"{key[0]}:{key[1]}"] = item["replacement_text_sha256"]

    forbidden = _build_forbidden_pool(context, completed_rows=replacement_rows)
    unresolved: list[str] = []
    accepted_since_start = 0
    attempt_log_path = artifacts.generation_dir / REPAIR_ATTEMPT_LOG
    attempt_log_path.parent.mkdir(parents=True, exist_ok=True)
    with attempt_log_path.open("a+", encoding="utf-8") as attempt_log:
        attempt_log.seek(0, os.SEEK_END)
        for entry in entries:
            key = (entry["split"], entry["review_id"])
            if key in replacement_rows:
                continue
            if active_round_keys is not None and key not in active_round_keys:
                continue
            parent_row = context["parent_by_key"][key]
            item_accepted = False
            prior_attempt = in_progress.get(f"{key[0]}:{key[1]}")
            start_attempt = int(prior_attempt["attempt_number"]) + 1 if prior_attempt else 1
            max_cumulative_attempt = config.repair_round * config.attempt_budget
            if start_attempt > max_cumulative_attempt:
                unresolved.append(f"{entry['split']}:{entry['review_id']}")
                continue
            for attempt_number in range(start_attempt, max_cumulative_attempt + 1):
                round_local_attempt_number = attempt_number - ((config.repair_round - 1) * config.attempt_budget)
                seed = repair_seed(
                    base_seed=context["base_seed"],
                    matrix_cell_id=cell_id,
                    split=entry["split"],
                    review_id=entry["review_id"],
                    repair_version=config.repair_version,
                    repair_round=config.repair_round,
                    repair_attempt_number=round_local_attempt_number,
                )
                retry_context = _retry_context_from_attempt(prior_attempt)
                raw_output = _call_generator(generator, entry, seed, attempt_number, retry_context)
                token_budget = dict(getattr(generator, "last_token_budget_metadata", None) or {})
                retry_feedback = dict(getattr(generator, "last_retry_feedback_metadata", None) or {})
                attempt = _evaluate_attempt(
                    entry=entry,
                    parent_row=parent_row,
                    raw_output=raw_output,
                    attempt_number=attempt_number,
                    seed=seed,
                    config=config,
                    language=context["language"],
                    forbidden=forbidden,
                    token_budget=token_budget,
                    retry_feedback=retry_feedback,
                    round_local_attempt_number=round_local_attempt_number,
                )
                selected = not attempt["rejection_reasons"]
                attempt["selected_as_canonical_replacement"] = selected
                attempt_log_position = attempt_log.tell()
                attempt_log.write(json.dumps(attempt, ensure_ascii=False, sort_keys=True) + "\n")
                attempt_log.flush()
                os.fsync(attempt_log.fileno())
                if not selected:
                    prior_attempt = attempt
                    in_progress[f"{key[0]}:{key[1]}"] = _checkpoint_attempt_state(attempt)
                    _write_checkpoint(checkpoint_path, context, completed, unresolved=[], in_progress=in_progress)
                    continue
                row = _make_replacement_row(parent_row, entry, attempt, config)
                replacement_rows[key] = row
                text_hash = _sha256_text(row.text)
                replacement_hashes[f"{key[0]}:{key[1]}"] = text_hash
                forbidden[_normalized_text(row.text)] = f"replacement:{key[0]}:{key[1]}"
                completed.append(
                    {
                        "split": key[0],
                        "review_id": key[1],
                        "replacement_text": row.text,
                        "replacement_text_sha256": text_hash,
                        "replacement_row_sha256": _sha256_text(_canonical_json(row.to_dict())),
                        "attempt_log_position": attempt_log_position,
                        "attempt_number": attempt_number,
                        "cumulative_attempt_number": attempt_number,
                        "round_local_attempt_number": round_local_attempt_number,
                        "repair_round": config.repair_round,
                        "seed": seed,
                        "manifest_sha256": manifest["manifest_sha256"],
                        "parent_generation_hashes": manifest["parent_generation_hashes"],
                        "config_sha256": config.sha256,
                        "seed_namespace": manifest["repair_seed_namespace"],
                        "retry_feedback": attempt["retry_feedback"],
                    }
                )
                in_progress.pop(f"{key[0]}:{key[1]}", None)
                _write_checkpoint(checkpoint_path, context, completed, unresolved=[], in_progress=in_progress)
                accepted_since_start += 1
                item_accepted = True
                if stop_after_accepts is not None and accepted_since_start >= stop_after_accepts:
                    raise RepairGenerationError("simulated interruption after accepted repair")
                break
            if not item_accepted:
                unresolved.append(f"{entry['split']}:{entry['review_id']}")

    if unresolved:
        _write_checkpoint(checkpoint_path, context, completed, unresolved=unresolved, in_progress=in_progress)
        _write_completion_report(artifacts.generation_dir / COMPLETION_NAME, context, completed, unresolved, outcome="failed")
        return RepairResult(
            cell_id=cell_id,
            parent_run_id=manifest["parent_run_id"],
            new_run_id=context["new_run_id"],
            output_path=new_run_root,
            completed_count=len(completed),
            unresolved=tuple(unresolved),
            repaired_population_hashes={},
            untouched_row_digests={},
            replacement_hashes=replacement_hashes,
            outcome="failed",
        )

    merged = _merge_repaired_rows(generated, replacement_rows, target_ids)
    _verify_merged_population(context, merged)
    write_generated_csv(artifacts.generated_train_clean, merged["train"])
    write_generated_csv(artifacts.generated_test_clean, merged["test"])
    write_generated_csv(artifacts.generated_train_raw, merged["train"])
    write_generated_csv(artifacts.generated_test_raw, merged["test"])
    repaired_hashes = {
        "generated_train_clean": _sha256_file(artifacts.generated_train_clean),
        "generated_test_clean": _sha256_file(artifacts.generated_test_clean),
    }
    untouched_digests = _untouched_digests(merged, target_ids)
    _write_generation_summary(artifacts.generation_summary, context, len(completed), repaired_hashes)
    _write_completion_report(artifacts.generation_dir / COMPLETION_NAME, context, completed, unresolved, outcome="success")
    _write_repair_provenance(artifacts.config_dir / PROVENANCE_NAME, context, completed, repaired_hashes, untouched_digests, outcome="success")
    _atomic_write_text(artifacts.stage_status_path("generation"), "complete\n")
    return RepairResult(
        cell_id=cell_id,
        parent_run_id=manifest["parent_run_id"],
        new_run_id=context["new_run_id"],
        output_path=new_run_root,
        completed_count=len(completed),
        unresolved=(),
        repaired_population_hashes=repaired_hashes,
        untouched_row_digests=untouched_digests,
        replacement_hashes=replacement_hashes,
        outcome="success",
    )


def run_candidate_augmentation(
    *,
    repo_root: Path,
    parent_matrix: Path,
    manifest_path: Path,
    augmentation_spec_path: Path,
    cell_id: str,
    parent_output_root: Path,
    repair_output_root: Path,
    generator: FakeOrRealGenerator | None,
    config: AugmentationGenerationConfig | None = None,
) -> AugmentationResult:
    if generator is None:
        raise RepairGenerationError("candidate augmentation requires an injected generator; CLI dry-run never loads real models")
    aug_config = config or AugmentationGenerationConfig()
    context = _prepare_augmentation_context(
        repo_root=repo_root,
        parent_matrix=parent_matrix,
        manifest_path=manifest_path,
        augmentation_spec_path=augmentation_spec_path,
        cell_id=cell_id,
        parent_output_root=parent_output_root,
        repair_output_root=repair_output_root,
        config=aug_config,
        dry_run=False,
    )
    artifacts = ArtifactPaths(context["new_run_root"])
    generation_dir = artifacts.generation_dir
    checkpoint_path = generation_dir / AUGMENTATION_CHECKPOINT_NAME
    checkpoint = _load_augmentation_checkpoint(checkpoint_path)
    _validate_augmentation_checkpoint_identity(checkpoint, context)
    completed = _augmentation_completed_from_checkpoint(checkpoint)
    in_progress = _augmentation_in_progress_from_checkpoint(checkpoint)
    completed_keys = {(str(item["split"]), str(item["review_id"])) for item in completed}
    candidate_hashes = {f"{item['split']}:{item['review_id']}": str(item["candidate_text_sha256"]) for item in completed}
    forbidden = _build_augmentation_forbidden_pool(context, completed)
    unresolved: list[str] = []
    attempt_log_path = generation_dir / AUGMENTATION_ATTEMPT_LOG
    attempt_log_path.parent.mkdir(parents=True, exist_ok=True)
    with attempt_log_path.open("a+", encoding="utf-8") as attempt_log:
        attempt_log.seek(0, os.SEEK_END)
        for aug_entry in context["augmentation_entries"]:
            key = (aug_entry["split"], aug_entry["review_id"])
            if key in completed_keys:
                continue
            parent_row = context["parent_by_key"][key]
            repair_entry = context["entry_by_key"][key]
            prior_attempt = in_progress.get(f"{key[0]}:{key[1]}")
            start_attempt = int(prior_attempt["augmentation_attempt_number"]) + 1 if prior_attempt else 1
            accepted = False
            for attempt_number in range(start_attempt, aug_config.attempt_budget + 1):
                seed = augmentation_seed(
                    base_seed=context["base_seed"],
                    matrix_cell_id=cell_id,
                    split=key[0],
                    review_id=key[1],
                    repair_version=aug_config.repair_version,
                    augmentation_id=aug_config.augmentation_id,
                    augmentation_round=aug_config.augmentation_round,
                    augmentation_attempt_number=attempt_number,
                )
                retry_context = _augmentation_retry_context(aug_entry, prior_attempt)
                raw_output = _call_generator(generator, repair_entry, seed, attempt_number, retry_context)
                token_budget = dict(getattr(generator, "last_token_budget_metadata", None) or {})
                retry_feedback = dict(getattr(generator, "last_retry_feedback_metadata", None) or {})
                attempt = _evaluate_augmentation_attempt(
                    aug_entry=aug_entry,
                    repair_entry=repair_entry,
                    parent_row=parent_row,
                    raw_output=raw_output,
                    attempt_number=attempt_number,
                    seed=seed,
                    config=aug_config,
                    language=context["language"],
                    forbidden=forbidden,
                    token_budget=token_budget,
                    retry_feedback=retry_feedback,
                )
                selected = not attempt["rejection_reasons"]
                attempt["selected_as_augmentation_candidate"] = selected
                attempt_log_position = attempt_log.tell()
                attempt_log.write(json.dumps(attempt, ensure_ascii=False, sort_keys=True) + "\n")
                attempt_log.flush()
                os.fsync(attempt_log.fileno())
                if not selected:
                    prior_attempt = attempt
                    in_progress[f"{key[0]}:{key[1]}"] = _augmentation_checkpoint_attempt_state(attempt)
                    _write_augmentation_checkpoint(checkpoint_path, context, completed, unresolved=[], in_progress=in_progress)
                    continue
                text_hash = _sha256_text(str(attempt["parsed_text"]))
                completed_item = {
                    "split": key[0],
                    "review_id": key[1],
                    "candidate_text": str(attempt["parsed_text"]),
                    "candidate_text_sha256": text_hash,
                    "candidate_normalized_text_sha256": _sha256_text(_final_sanity_normalized_text(attempt["parsed_text"])),
                    "attempt_log_position": attempt_log_position,
                    "augmentation_attempt_number": attempt_number,
                    "augmentation_round": aug_config.augmentation_round,
                    "augmentation_id": aug_config.augmentation_id,
                    "seed": seed,
                    "repair_manifest_sha256": context["manifest"]["manifest_sha256"],
                    "augmentation_spec_sha256": context["augmentation_spec_sha256"],
                    "augmentation_config_sha256": aug_config.sha256,
                    "retry_feedback": attempt["retry_feedback"],
                    "actual_word_count": attempt["actual_word_count"],
                    "allowed_word_count_min": attempt["allowed_word_count_min"],
                    "allowed_word_count_max": attempt["allowed_word_count_max"],
                    "augmentation_min_word_count": aug_entry.get("augmentation_min_word_count"),
                    "augmentation_max_word_count": aug_entry.get("augmentation_max_word_count"),
                    "augmentation_reason": aug_entry["augmentation_reason"],
                    "direction": aug_entry["direction"],
                }
                completed.append(completed_item)
                completed_keys.add(key)
                candidate_hashes[f"{key[0]}:{key[1]}"] = text_hash
                _add_forbidden_text(forbidden, str(attempt["parsed_text"]), f"augmentation_candidate:{key[0]}:{key[1]}")
                in_progress.pop(f"{key[0]}:{key[1]}", None)
                _write_augmentation_checkpoint(checkpoint_path, context, completed, unresolved=[], in_progress=in_progress)
                accepted = True
                break
            if not accepted:
                unresolved.append(f"{key[0]}:{key[1]}")
    outcome = "failed" if unresolved else "success"
    _write_augmentation_checkpoint(checkpoint_path, context, completed, unresolved=unresolved, in_progress=in_progress)
    _write_augmentation_completion(generation_dir / AUGMENTATION_COMPLETION_NAME, context, completed, unresolved, outcome=outcome)
    _write_augmentation_provenance(artifacts.config_dir / AUGMENTATION_PROVENANCE_NAME, context, completed, unresolved, outcome=outcome)
    return AugmentationResult(
        cell_id=cell_id,
        parent_run_id=context["manifest"]["parent_run_id"],
        repair_run_id=context["new_run_id"],
        output_path=context["new_run_root"],
        accepted_count=len(completed),
        unresolved=tuple(unresolved),
        candidate_hashes=candidate_hashes,
        outcome=outcome,
    )


def _validate_production_repair_contract(context: dict[str, Any]) -> None:
    cell = context["cell"]
    manifest = context["manifest"]
    backend = normalize_backend_name(str(cell.get("generator_backend") or ""))
    if backend not in {"llama31", "qwen3", "qwen35"}:
        raise RepairGenerationError(f"unsupported production repair backend: {cell.get('generator_backend')!r}")
    if backend == "llama31" and context["cell_id"] in FROZEN_CELL_IDS:
        raise RepairGenerationError(f"frozen control cannot be repaired: {context['cell_id']}")
    generator = manifest.get("generator") or {}
    if normalize_backend_name(str(generator.get("backend") or "")) != backend:
        raise RepairGenerationError("manifest generator backend does not match resolved matrix backend")
    model_identity = generator.get("model_identity") or {}
    if model_identity.get("backend_key") and normalize_backend_name(str(model_identity["backend_key"])) != backend:
        raise RepairGenerationError("manifest model identity does not match resolved matrix backend")

    matrix_models = context["matrix"].get("models") or {}
    model_path = ((matrix_models.get(backend) or {}).get("local_path"))
    override = cell.get("generator_model_path_override")
    if override is not None and model_path is not None and str(override) != str(model_path):
        raise RepairGenerationError("matrix model path override does not match model registry entry")
    if model_path is not None:
        cell["generator_model_path_override"] = model_path
    cell.setdefault("generator_adapter_path", None)
    common = context["matrix"].get("common_cli") or {}
    for key in ("generator_temperature", "generator_top_p", "generator_max_new_tokens", "seed", "backend_device"):
        if cell.get(key) is None and key in common:
            cell[key] = common[key]
    cell["thinking_enabled"] = bool(cell.get("thinking_enabled", False))


def _validate_prompt_and_decoding(
    context: dict[str, Any],
    prompt: LoadedGenerationPrompt,
    generation_settings: EffectiveGenerationSettings,
) -> None:
    generator = context["manifest"].get("generator") or {}
    if generator.get("prompt_name") and str(generator["prompt_name"]) != prompt.prompt_name:
        raise RepairGenerationError("manifest prompt_name does not match loaded prompt")
    if generator.get("prompt_version") and str(generator["prompt_version"]) != prompt.prompt_version:
        raise RepairGenerationError("manifest prompt_version does not match loaded prompt")
    parent_decoding = _parent_effective_decoding(context["parent_run_root"])
    decoding = parent_decoding or (generator.get("decoding") or {})
    expected = {
        "generator_temperature": generation_settings.temperature,
        "generator_top_p": generation_settings.top_p,
        "generator_max_new_tokens": generation_settings.max_new_tokens,
        "thinking_enabled": bool(context["cell"].get("thinking_enabled", False)),
    }
    for key, value in expected.items():
        if key in decoding and decoding[key] != value:
            raise RepairGenerationError(f"effective decoding mismatch for {key}")


def _parent_effective_decoding(parent_run_root: Path) -> dict[str, Any]:
    summary_path = ArtifactPaths(parent_run_root).generation_summary
    if not summary_path.exists() or yaml is None:
        return {}
    payload = yaml.safe_load(summary_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        return {}
    effective = payload.get("effective_generation_settings")
    if not isinstance(effective, Mapping):
        return {}
    out: dict[str, Any] = {}
    if "temperature" in effective:
        out["generator_temperature"] = float(effective["temperature"])
    if "top_p" in effective:
        out["generator_top_p"] = float(effective["top_p"])
    if "max_new_tokens" in effective:
        out["generator_max_new_tokens"] = int(effective["max_new_tokens"])
    if "thinking_enabled" in payload:
        out["thinking_enabled"] = bool(payload["thinking_enabled"])
    return out


def _seed_host_rngs(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np  # type: ignore
    except Exception:
        return
    np.random.seed(seed % (2**32))


def _prepare_context(
    *,
    repo_root: Path,
    parent_matrix: Path,
    manifest_path: Path,
    cell_id: str,
    parent_output_root: Path,
    repair_output_root: Path,
    config: RepairGenerationConfig,
    dry_run: bool,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    parent_matrix = _resolve(repo_root, parent_matrix)
    manifest_path = _resolve(repo_root, manifest_path)
    parent_output_root = _resolve(repo_root, parent_output_root)
    repair_output_root = _resolve(repo_root, repair_output_root)
    if cell_id in FROZEN_CELL_IDS:
        raise RepairGenerationError(f"frozen control cannot be repaired: {cell_id}")
    matrix = _load_json(parent_matrix)
    manifest = _load_json(manifest_path)
    if manifest.get("matrix_cell_id") != cell_id:
        raise RepairGenerationError(f"manifest/cell mismatch: {manifest.get('matrix_cell_id')} != {cell_id}")
    if manifest.get("repair_version") != config.repair_version:
        raise RepairGenerationError("repair config version does not match manifest")
    if manifest.get("parent_matrix_sha256") != _sha256_file(parent_matrix):
        raise RepairGenerationError("parent matrix hash mismatch")
    if manifest.get("manifest_sha256") != _digest_json({k: v for k, v in manifest.items() if k != "manifest_sha256"}):
        raise RepairGenerationError("manifest payload hash mismatch")
    cells = {cell["cell_id"]: cell for cell in matrix.get("cells", [])}
    if cell_id not in cells:
        raise RepairGenerationError(f"unknown cell: {cell_id}")
    cell = cells[cell_id]
    if str(cell.get("run_id")) != str(manifest["parent_run_id"]):
        raise RepairGenerationError("matrix run_id does not match manifest parent_run_id")
    parent_run_root = parent_output_root / str(manifest["parent_run_id"])
    parent_artifacts = ArtifactPaths(parent_run_root)
    _verify_parent_hashes(parent_artifacts, manifest)
    generated = {
        "train": list(load_generated_rows(parent_artifacts.generated_train_clean, allow_blank_text=True)),
        "test": list(load_generated_rows(parent_artifacts.generated_test_clean, allow_blank_text=True)),
    }
    entry_by_key = {(entry["split"], entry["review_id"]): entry for entry in manifest["repair_entries"]}
    if len(entry_by_key) != len(manifest["repair_entries"]):
        raise RepairGenerationError("duplicate repair entries in manifest")
    target_ids = set(entry_by_key)
    parent_by_key = {(split, row.review_id): row for split, rows in generated.items() for row in rows}
    for key, entry in entry_by_key.items():
        if key not in parent_by_key:
            raise RepairGenerationError(f"manifest target not found in parent generated rows: {key}")
        if _sha256_text(parent_by_key[key].text) != entry["original_generated_text_sha256"]:
            raise RepairGenerationError(f"target original hash mismatch: {key}")
    if int(manifest["target_counts"]["total"]) != len(target_ids):
        raise RepairGenerationError("target-count mismatch")
    _verify_untouched_digest(manifest, generated, target_ids)
    _verify_model_prompt_contract(cell, manifest)
    if repair_output_root == parent_output_root or _is_relative_to(repair_output_root, parent_run_root):
        raise RepairGenerationError("repair output root cannot equal or nest inside the parent run")
    new_run_id = f"{cell_id}_{config.repair_version}"
    if str(manifest["parent_run_id"]).startswith("interim_f1_"):
        new_run_id = f"{str(manifest['parent_run_id']).rsplit('_v2', 1)[0]}_{config.repair_version}"
    new_run_root = repair_output_root / new_run_id
    if dry_run and repair_output_root.exists():
        # Dry-run may inspect an existing unrelated root only if the cell run does not exist.
        if new_run_root.exists() and config.repair_round <= DEFAULT_REPAIR_ROUND:
            raise RepairGenerationError(f"repair run already exists during dry-run: {new_run_root}")
    if not dry_run and new_run_root.exists() and config.repair_round <= DEFAULT_REPAIR_ROUND:
        _validate_existing_repair_run(new_run_root, manifest, config)
    return {
        "repo_root": repo_root,
        "matrix": matrix,
        "cell": cell,
        "cell_id": cell_id,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "parent_output_root": parent_output_root,
        "parent_run_root": parent_run_root,
        "repair_output_root": repair_output_root,
        "new_run_id": new_run_id,
        "new_run_root": new_run_root,
        "generated": generated,
        "target_ids": target_ids,
        "entry_by_key": entry_by_key,
        "parent_by_key": parent_by_key,
        "config": config,
        "base_seed": int(((manifest.get("repair_seed_namespace") or {}).get("base_experiment_seed")) or 0),
        "language": str(cell.get("language") or ""),
        "started_at": _now(),
        "command": " ".join(sys.argv),
    }


def _prepare_augmentation_context(
    *,
    repo_root: Path,
    parent_matrix: Path,
    manifest_path: Path,
    augmentation_spec_path: Path,
    cell_id: str,
    parent_output_root: Path,
    repair_output_root: Path,
    config: AugmentationGenerationConfig,
    dry_run: bool,
) -> dict[str, Any]:
    repair_context = _prepare_context(
        repo_root=repo_root,
        parent_matrix=parent_matrix,
        manifest_path=manifest_path,
        cell_id=cell_id,
        parent_output_root=parent_output_root,
        repair_output_root=repair_output_root,
        config=RepairGenerationConfig(repair_version=config.repair_version, repair_round=2),
        dry_run=False,
    )
    del dry_run
    repo_root = repair_context["repo_root"]
    augmentation_spec_path = _resolve(repo_root, augmentation_spec_path)
    spec = _load_json(augmentation_spec_path)
    if spec.get("cell_id") != cell_id:
        raise RepairGenerationError(f"augmentation spec/cell mismatch: {spec.get('cell_id')} != {cell_id}")
    if spec.get("augmentation_id") != config.augmentation_id:
        raise RepairGenerationError("augmentation config id does not match spec")
    if spec.get("repair_version") != config.repair_version:
        raise RepairGenerationError("augmentation config repair version does not match spec")
    spec_payload = {key: value for key, value in spec.items() if key != "augmentation_spec_sha256"}
    spec_sha = _digest_json(spec_payload)
    if spec.get("augmentation_spec_sha256") != spec_sha:
        raise RepairGenerationError("augmentation spec payload hash mismatch")
    if spec.get("full_repair_manifest_sha256") != repair_context["manifest"]["manifest_sha256"]:
        raise RepairGenerationError("augmentation spec manifest hash mismatch")
    generation_dir = ArtifactPaths(repair_context["new_run_root"]).generation_dir
    checkpoint_path = generation_dir / CHECKPOINT_NAME
    attempt_log_path = generation_dir / REPAIR_ATTEMPT_LOG
    if not checkpoint_path.exists():
        raise RepairGenerationError("augmentation requires existing repair checkpoint")
    if not attempt_log_path.exists():
        raise RepairGenerationError("augmentation requires existing repair attempt log")
    if _sha256_file(checkpoint_path) != spec["repair_checkpoint_sha256"]:
        raise RepairGenerationError("augmentation spec checkpoint hash mismatch")
    if _sha256_file(attempt_log_path) != spec["repair_attempt_log_sha256"]:
        raise RepairGenerationError("augmentation spec attempt log hash mismatch")
    checkpoint = _load_checkpoint(checkpoint_path)
    _validate_checkpoint_can_be_augmented(checkpoint, repair_context)
    entries = [dict(item) for item in spec.get("augmentation_entries") or ()]
    if not entries:
        raise RepairGenerationError("augmentation spec has no entries")
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        key = (str(entry.get("split")), str(entry.get("review_id")))
        if key in seen:
            raise RepairGenerationError(f"duplicate augmentation entry: {key[0]}:{key[1]}")
        seen.add(key)
        if key not in repair_context["parent_by_key"]:
            raise RepairGenerationError(f"augmentation target is not in parent generated rows: {key[0]}:{key[1]}")
        parent_row = repair_context["parent_by_key"][key]
        if key not in repair_context["entry_by_key"]:
            repair_context["entry_by_key"][key] = _synthetic_augmentation_repair_entry(repair_context, entry, parent_row)
        repair_entry = repair_context["entry_by_key"][key]
        allowed_min, allowed_max = _allowed_word_interval(repair_entry, parent_row)
        if int(entry["target_word_count"]) != int(repair_entry["target_word_count"]):
            raise RepairGenerationError(f"augmentation target word count mismatch: {key[0]}:{key[1]}")
        if int(entry["allowed_word_count_min"]) != allowed_min or int(entry["allowed_word_count_max"]) != allowed_max:
            raise RepairGenerationError(f"augmentation allowed interval mismatch: {key[0]}:{key[1]}")
        _validate_augmentation_interval(entry)
    spec_counts = spec.get("target_counts") if isinstance(spec.get("target_counts"), Mapping) else {}
    if int(spec_counts.get("total") or 0) != len(entries):
        raise RepairGenerationError("augmentation spec target count mismatch")
    repair_context.update(
        {
            "augmentation_config": config,
            "augmentation_spec": spec,
            "augmentation_spec_path": augmentation_spec_path,
            "augmentation_spec_sha256": spec_sha,
            "augmentation_entries": entries,
            "augmentation_entry_by_key": {(entry["split"], entry["review_id"]): entry for entry in entries},
        }
    )
    return repair_context


def _synthetic_augmentation_repair_entry(
    context: dict[str, Any],
    aug_entry: Mapping[str, Any],
    parent_row: GeneratedReviewRow,
) -> dict[str, Any]:
    return {
        "matrix_cell_id": context["cell_id"],
        "parent_run_id": context["manifest"]["parent_run_id"],
        "repair_version": context["config"].repair_version,
        "split": aug_entry["split"],
        "review_id": aug_entry["review_id"],
        "source_human_review_id": parent_row.source_human_review_id,
        "target_word_count": int(aug_entry["target_word_count"]),
        "repair_reasons": [str(aug_entry.get("augmentation_reason") or "candidate_augmentation")],
        "original_generated_text_sha256": _sha256_text(parent_row.text),
    }


def _validate_checkpoint_can_be_augmented(checkpoint: dict[str, Any] | None, context: dict[str, Any]) -> None:
    if checkpoint is None:
        raise RepairGenerationError("augmentation requires an existing repair checkpoint")
    if checkpoint.get("cell_id") != context["cell_id"]:
        raise RepairGenerationError("repair checkpoint cell mismatch")
    if checkpoint.get("manifest_sha256") != context["manifest"]["manifest_sha256"]:
        raise RepairGenerationError("repair checkpoint manifest hash mismatch")
    if checkpoint.get("parent_generation_hashes") != context["manifest"]["parent_generation_hashes"]:
        raise RepairGenerationError("repair checkpoint parent hash mismatch")


def _validate_augmentation_interval(entry: Mapping[str, Any]) -> None:
    allowed_min = int(entry["allowed_word_count_min"])
    allowed_max = int(entry["allowed_word_count_max"])
    aug_min = entry.get("augmentation_min_word_count")
    aug_max = entry.get("augmentation_max_word_count")
    if aug_min is not None and int(aug_min) > allowed_max:
        raise RepairGenerationError(
            f"impossible augmentation minimum for {entry['split']}:{entry['review_id']}: "
            f"minimum={aug_min} allowed_max={allowed_max}"
        )
    if aug_max is not None and int(aug_max) < allowed_min:
        raise RepairGenerationError(
            f"impossible augmentation maximum for {entry['split']}:{entry['review_id']}: "
            f"maximum={aug_max} allowed_min={allowed_min}"
        )


def _evaluate_attempt(
    *,
    entry: dict[str, Any],
    parent_row: GeneratedReviewRow,
    raw_output: str,
    attempt_number: int,
    seed: int,
    config: RepairGenerationConfig,
    language: str,
    forbidden: Mapping[str, str],
    token_budget: Mapping[str, Any] | None = None,
    retry_feedback: Mapping[str, Any] | None = None,
    round_local_attempt_number: int | None = None,
) -> dict[str, Any]:
    parsed = parse_generation_output(raw_output, output_format=config.output_format, review_field=config.review_field)
    text = parsed.text if parsed.parsed_ok else ""
    actual = count_words(text, language=language)
    target = int(entry.get("target_word_count") or 0)
    ratio = actual / target if target > 0 else None
    allowed_min, allowed_max = _allowed_word_interval(entry, parent_row)
    row = _attempt_row(parent_row, entry, raw_output, parsed.parsed_ok, text, attempt_number, parsed.metadata_json)
    language_result = check_language_rows([row], language=language)[0]
    wrapper = detect_generated_text_wrapper(row)
    normalized = _normalized_text(text)
    original_normalized = _normalized_text(parent_row.text)
    rejection: list[str] = []
    if not parsed.parsed_ok:
        rejection.append("parse_failure")
    if not text.strip():
        rejection.append("blank_output")
    if language_result.language_check_pass is False:
        rejection.append("wrong_language")
    if wrapper is not None:
        rejection.append("wrapper_invalid")
    if target <= 0:
        rejection.append("invalid_target_length")
    elif actual < allowed_min or actual > allowed_max:
        rejection.append("outside_original_allowed_word_interval")
    if normalized and normalized == original_normalized:
        rejection.append("reproduces_original_invalid_text")
    if normalized and normalized in forbidden:
        rejection.append("text_collision:" + forbidden[normalized])
    return {
        "schema_version": SCHEMA_VERSION,
        "repair_version": config.repair_version,
        "repair_round": config.repair_round,
        "matrix_cell_id": entry["matrix_cell_id"],
        "parent_run_id": entry["parent_run_id"],
        "split": entry["split"],
        "review_id": entry["review_id"],
        "attempt_number": attempt_number,
        "cumulative_attempt_number": attempt_number,
        "round_local_attempt_number": round_local_attempt_number if round_local_attempt_number is not None else attempt_number,
        "seed": seed,
        "raw_output": raw_output,
        "parsed_ok": parsed.parsed_ok,
        "parsed_text": text if parsed.parsed_ok else "",
        "parsed_metadata_json": parsed.metadata_json,
        "language_check_pass": language_result.language_check_pass,
        "wrapper_pass": wrapper is None,
        "wrapper_reasons": list(wrapper.reasons) if wrapper else [],
        "actual_word_count": actual,
        "target_word_count": target,
        "allowed_word_count_min": allowed_min,
        "allowed_word_count_max": allowed_max,
        "actual_target_ratio": ratio,
        "length_rule": _length_rule_for_entry(entry),
        "replacement_acceptance_rule": "original_item_allowed_word_interval",
        "selection_ratio_rule": f"{config.length_ratio_low:.2f}_{config.length_ratio_high:.2f}",
        "token_budget": dict(token_budget or {}),
        **_flatten_token_budget_for_log(token_budget or {}),
        "retry_feedback": dict(retry_feedback or {}),
        **_flatten_retry_feedback_for_log(retry_feedback or {}),
        "collision_pass": not any(reason.startswith("text_collision:") for reason in rejection),
        "rejection_reasons": rejection,
    }


def _evaluate_augmentation_attempt(
    *,
    aug_entry: dict[str, Any],
    repair_entry: dict[str, Any],
    parent_row: GeneratedReviewRow,
    raw_output: str,
    attempt_number: int,
    seed: int,
    config: AugmentationGenerationConfig,
    language: str,
    forbidden: Mapping[str, str],
    token_budget: Mapping[str, Any] | None = None,
    retry_feedback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    parsed = parse_generation_output(raw_output, output_format=config.output_format, review_field=config.review_field)
    text = parsed.text if parsed.parsed_ok else ""
    actual = count_words(text, language=language)
    target = int(repair_entry.get("target_word_count") or 0)
    ratio = actual / target if target > 0 else None
    allowed_min, allowed_max = _allowed_word_interval(repair_entry, parent_row)
    row = _attempt_row(parent_row, repair_entry, raw_output, parsed.parsed_ok, text, attempt_number, parsed.metadata_json)
    language_result = check_language_rows([row], language=language)[0]
    wrapper = detect_generated_text_wrapper(row)
    final_normalized = _final_sanity_normalized_text(text)
    repair_normalized = _normalized_text(text)
    parent_final_normalized = _final_sanity_normalized_text(parent_row.text)
    rejection: list[str] = []
    if not parsed.parsed_ok:
        rejection.append("parse_failure")
    if not text.strip():
        rejection.append("blank_output")
    if language_result.language_check_pass is False:
        rejection.append("wrong_language")
    if wrapper is not None:
        rejection.append("wrapper_invalid")
    if target <= 0:
        rejection.append("invalid_target_length")
    elif actual < allowed_min or actual > allowed_max:
        rejection.append("outside_original_allowed_word_interval")
    aug_min = aug_entry.get("augmentation_min_word_count")
    aug_max = aug_entry.get("augmentation_max_word_count")
    if aug_min is not None and actual < int(aug_min):
        rejection.append("below_augmentation_min_word_count")
    if aug_max is not None and actual > int(aug_max):
        rejection.append("above_augmentation_max_word_count")
    if final_normalized and final_normalized == parent_final_normalized:
        rejection.append("reproduces_own_existing_text")
    collisions: list[str] = []
    for key in (f"final:{final_normalized}", f"repair:{repair_normalized}"):
        if key in forbidden:
            collisions.append(str(forbidden[key]))
    if collisions:
        rejection.extend("text_collision:" + item for item in sorted(set(collisions)))
    return {
        "schema_version": SCHEMA_VERSION,
        "repair_version": config.repair_version,
        "augmentation_id": config.augmentation_id,
        "augmentation_round": config.augmentation_round,
        "matrix_cell_id": repair_entry["matrix_cell_id"],
        "parent_run_id": repair_entry["parent_run_id"],
        "split": aug_entry["split"],
        "review_id": aug_entry["review_id"],
        "augmentation_attempt_number": attempt_number,
        "seed": seed,
        "raw_output": raw_output,
        "parsed_ok": parsed.parsed_ok,
        "parsed_text": text if parsed.parsed_ok else "",
        "parsed_metadata_json": parsed.metadata_json,
        "language_check_pass": language_result.language_check_pass,
        "wrapper_pass": wrapper is None,
        "wrapper_reasons": list(wrapper.reasons) if wrapper else [],
        "actual_word_count": actual,
        "target_word_count": target,
        "allowed_word_count_min": allowed_min,
        "allowed_word_count_max": allowed_max,
        "augmentation_min_word_count": aug_min,
        "augmentation_max_word_count": aug_max,
        "augmentation_reason": aug_entry["augmentation_reason"],
        "augmentation_direction": aug_entry["direction"],
        "actual_target_ratio": ratio,
        "length_rule": _length_rule_for_entry(repair_entry),
        "replacement_acceptance_rule": "candidate_augmentation_original_interval_plus_pool_constraint",
        "token_budget": dict(token_budget or {}),
        **_flatten_token_budget_for_log(token_budget or {}),
        "retry_feedback": dict(retry_feedback or {}),
        **_flatten_retry_feedback_for_log(retry_feedback or {}),
        "final_sanity_normalized_text_sha256": _sha256_text(final_normalized),
        "repair_normalized_text_sha256": _sha256_text(repair_normalized),
        "collision_pass": not any(reason.startswith("text_collision:") for reason in rejection),
        "rejection_reasons": rejection,
    }


def _call_generator(
    generator: FakeOrRealGenerator,
    entry: dict[str, Any],
    seed: int,
    attempt_number: int,
    retry_context: Mapping[str, Any] | None,
) -> str:
    signature = inspect.signature(generator)
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return generator(entry, seed, attempt_number, retry_context=retry_context)
    if "retry_context" in signature.parameters:
        return generator(entry, seed, attempt_number, retry_context=retry_context)
    positional = [
        param
        for param in signature.parameters.values()
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in signature.parameters.values()) or len(positional) >= 4:
        return generator(entry, seed, attempt_number, retry_context)
    return generator(entry, seed, attempt_number)


def _retry_context_from_attempt(attempt: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not attempt:
        return None
    reasons = [str(reason) for reason in attempt.get("rejection_reasons") or ()]
    if not reasons:
        return None
    target = int(attempt.get("target_word_count") or 0)
    actual = int(attempt.get("actual_word_count") or 0)
    allowed_min = int(attempt.get("allowed_word_count_min") or 0)
    allowed_max = int(attempt.get("allowed_word_count_max") or 0)
    parsed_text = str(attempt.get("parsed_text") or "")
    base = {
        "previous_attempt_number": int(attempt.get("attempt_number") or 0),
        "previous_word_count": actual,
        "target_word_count": target,
        "allowed_word_count_min": allowed_min,
        "allowed_word_count_max": allowed_max,
        "previous_parsed_text": parsed_text,
    }
    has_collision = any(reason.startswith("text_collision:") for reason in reasons)
    if has_collision:
        direction = "shorten" if actual > allowed_max else "expand" if actual < allowed_min else "maintain"
        return {
            **base,
            "retry_kind": "collision",
            "direction": direction,
            "collision_reasons": [reason for reason in reasons if reason.startswith("text_collision:")],
        }
    if reasons == ["outside_original_allowed_word_interval"]:
        direction = "shorten" if actual > allowed_max else "expand"
        return {
            **base,
            "retry_kind": "length_feedback",
            "direction": direction,
        }
    return None


def _augmentation_retry_context(
    aug_entry: Mapping[str, Any],
    prior_attempt: Mapping[str, Any] | None,
) -> dict[str, Any]:
    context: dict[str, Any] = {
        "retry_kind": "augmentation_constraint",
        "direction": aug_entry["direction"],
        "target_word_count": aug_entry["target_word_count"],
        "allowed_word_count_min": aug_entry["allowed_word_count_min"],
        "allowed_word_count_max": aug_entry["allowed_word_count_max"],
        "augmentation_min_word_count": aug_entry.get("augmentation_min_word_count"),
        "augmentation_max_word_count": aug_entry.get("augmentation_max_word_count"),
        "augmentation_reason": aug_entry["augmentation_reason"],
        "distinct_from_review_ids": aug_entry.get("distinct_from_review_ids") or [],
        "previous_attempt_number": None,
        "previous_word_count": None,
        "previous_parsed_text": "",
    }
    if not prior_attempt:
        return context
    context.update(
        {
            "retry_kind": "augmentation_retry",
            "previous_attempt_number": prior_attempt.get("augmentation_attempt_number"),
            "previous_word_count": prior_attempt.get("actual_word_count"),
            "previous_parsed_text": prior_attempt.get("parsed_text") or "",
            "previous_rejection_reasons": list(prior_attempt.get("rejection_reasons") or ()),
        }
    )
    reasons = [str(reason) for reason in prior_attempt.get("rejection_reasons") or ()]
    if any(reason.startswith("text_collision:") for reason in reasons) or "reproduces_own_existing_text" in reasons:
        context["direction"] = "distinct"
    elif "above_augmentation_max_word_count" in reasons or "outside_original_allowed_word_interval" in reasons and int(prior_attempt.get("actual_word_count") or 0) > int(aug_entry["allowed_word_count_max"]):
        context["direction"] = "shorten"
    elif "below_augmentation_min_word_count" in reasons or "outside_original_allowed_word_interval" in reasons:
        context["direction"] = "expand"
    return context


def _render_retry_feedback(
    *,
    retry_context: Mapping[str, Any] | None,
    prompt_language: str,
    output_format: str,
) -> dict[str, Any] | None:
    if not retry_context:
        return None
    language = "nepali" if str(prompt_language).casefold() == "nepali" else "english"
    template_id = LENGTH_FEEDBACK_TEMPLATE_IDS[language]
    direction = str(retry_context.get("direction") or "maintain")
    rendered = _render_nepali_retry_feedback(retry_context, output_format) if language == "nepali" else _render_english_retry_feedback(retry_context, output_format)
    metadata = {
        "template_id": template_id,
        "template_version": LENGTH_FEEDBACK_TEMPLATE_VERSION,
        "template_language": language,
        "rendered_feedback_sha256": _sha256_text(rendered),
        "retry_kind": retry_context.get("retry_kind"),
        "previous_attempt_number": retry_context.get("previous_attempt_number"),
        "previous_word_count": retry_context.get("previous_word_count"),
        "direction": direction,
        "target_word_count": retry_context.get("target_word_count"),
        "allowed_word_count_min": retry_context.get("allowed_word_count_min"),
        "allowed_word_count_max": retry_context.get("allowed_word_count_max"),
        "augmentation_min_word_count": retry_context.get("augmentation_min_word_count"),
        "augmentation_max_word_count": retry_context.get("augmentation_max_word_count"),
        "augmentation_reason": retry_context.get("augmentation_reason"),
    }
    return {"rendered_feedback": rendered, "metadata": metadata}


def _render_english_retry_feedback(retry_context: Mapping[str, Any], output_format: str) -> str:
    target = retry_context["target_word_count"]
    allowed_min = retry_context["allowed_word_count_min"]
    allowed_max = retry_context["allowed_word_count_max"]
    previous = retry_context["previous_word_count"]
    direction = str(retry_context.get("direction") or "maintain")
    relation = "too long" if direction == "shorten" else "too short" if direction == "expand" else "not distinct enough"
    schema = "the original required JSON schema" if output_format == "json" else "only the review text"
    distinct = ""
    if retry_context.get("retry_kind") == "collision":
        distinct = "\nAlso make the review substantively distinct from prior generated or source reviews; do not reuse the same wording."
    augmentation = _english_augmentation_constraint(retry_context)
    if augmentation:
        distinct = f"{distinct}\n{augmentation}"
    return (
        "Length-control retry.\n"
        f"The previous valid draft was {previous} words, which was {relation}.\n"
        f"Write the replacement review at about {target} words and within {allowed_min}-{allowed_max} words.\n"
        "Preserve the requested sentiment/rating and all substantive review constraints from the original prompt.\n"
        f"Return {schema}; do not add explanations, headings, bullets, or code fences."
        f"{distinct}\n"
        "Previous parsed draft for rewriting only; the original prompt remains authoritative:\n"
        "<previous_draft>\n"
        f"{retry_context.get('previous_parsed_text', '')}\n"
        "</previous_draft>"
    )


def _render_nepali_retry_feedback(retry_context: Mapping[str, Any], output_format: str) -> str:
    target = retry_context["target_word_count"]
    allowed_min = retry_context["allowed_word_count_min"]
    allowed_max = retry_context["allowed_word_count_max"]
    previous = retry_context["previous_word_count"]
    direction = str(retry_context.get("direction") or "maintain")
    relation = "धेरै लामो" if direction == "shorten" else "धेरै छोटो" if direction == "expand" else "अरू समीक्षासँग धेरै मिल्दोजुल्दो"
    schema = "पहिलेकै आवश्यक JSON schema मात्र" if output_format == "json" else "समीक्षाको पाठ मात्र"
    distinct = ""
    if retry_context.get("retry_kind") == "collision":
        distinct = "\nसमीक्षा पहिलेका generated वा source समीक्षाभन्दा स्पष्ट रूपमा फरक बनाउनुहोस्; उही शब्दावली नदोहोर्याउनुहोस्।"
    augmentation = _nepali_augmentation_constraint(retry_context)
    if augmentation:
        distinct = f"{distinct}\n{augmentation}"
    return (
        "लम्बाइ-नियन्त्रण retry।\n"
        f"अघिल्लो मान्य draft {previous} शब्दको थियो, जुन {relation} भयो।\n"
        f"बदलिएको समीक्षा करिब {target} शब्द र {allowed_min}-{allowed_max} शब्दभित्र लेख्नुहोस्।\n"
        "मूल prompt मा मागिएको sentiment/rating र सबै substantive review constraints जस्ताको तस्तै राख्नुहोस्।\n"
        f"{schema} फर्काउनुहोस्; explanation, heading, bullet, वा code fence नदिनुहोस्।"
        f"{distinct}\n"
        "तलको parsed draft rewrite का लागि मात्र हो; मूल prompt नै authoritative रहन्छ:\n"
        "<previous_draft>\n"
        f"{retry_context.get('previous_parsed_text', '')}\n"
        "</previous_draft>"
    )


def _english_augmentation_constraint(retry_context: Mapping[str, Any]) -> str:
    if retry_context.get("augmentation_reason") is None:
        return ""
    allowed_min = retry_context["allowed_word_count_min"]
    allowed_max = retry_context["allowed_word_count_max"]
    minimum = retry_context.get("augmentation_min_word_count")
    maximum = retry_context.get("augmentation_max_word_count")
    parts = [f"Candidate augmentation constraint: rewrite within {allowed_min}-{allowed_max} words"]
    if minimum is not None:
        parts.append(f"and use at least {minimum} words")
    if maximum is not None:
        parts.append(f"and use at most {maximum} words")
    if str(retry_context.get("direction")) == "distinct":
        parts.append("and make the normalized wording distinct from the existing generated population")
    return " ".join(parts) + "."


def _nepali_augmentation_constraint(retry_context: Mapping[str, Any]) -> str:
    if retry_context.get("augmentation_reason") is None:
        return ""
    allowed_min = retry_context["allowed_word_count_min"]
    allowed_max = retry_context["allowed_word_count_max"]
    minimum = retry_context.get("augmentation_min_word_count")
    maximum = retry_context.get("augmentation_max_word_count")
    parts = [f"Candidate augmentation constraint: {allowed_min}-{allowed_max} शब्दभित्र rewrite गर्नुहोस्"]
    if minimum is not None:
        parts.append(f"र कम्तीमा {minimum} शब्द प्रयोग गर्नुहोस्")
    if maximum is not None:
        parts.append(f"र बढीमा {maximum} शब्द प्रयोग गर्नुहोस्")
    if str(retry_context.get("direction")) == "distinct":
        parts.append("र existing generated population भन्दा normalized wording फरक बनाउनुहोस्")
    return " ".join(parts) + "।"


def _flatten_retry_feedback_for_log(retry_feedback: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "retry_feedback_template_id": retry_feedback.get("template_id"),
        "retry_feedback_template_version": retry_feedback.get("template_version"),
        "retry_feedback_template_language": retry_feedback.get("template_language"),
        "retry_feedback_rendered_sha256": retry_feedback.get("rendered_feedback_sha256"),
        "retry_feedback_kind": retry_feedback.get("retry_kind"),
        "retry_feedback_previous_attempt_number": retry_feedback.get("previous_attempt_number"),
        "retry_feedback_previous_word_count": retry_feedback.get("previous_word_count"),
        "retry_feedback_direction": retry_feedback.get("direction"),
        "retry_feedback_target_word_count": retry_feedback.get("target_word_count"),
        "retry_feedback_allowed_word_count_min": retry_feedback.get("allowed_word_count_min"),
        "retry_feedback_allowed_word_count_max": retry_feedback.get("allowed_word_count_max"),
        "retry_feedback_augmentation_min_word_count": retry_feedback.get("augmentation_min_word_count"),
        "retry_feedback_augmentation_max_word_count": retry_feedback.get("augmentation_max_word_count"),
        "retry_feedback_augmentation_reason": retry_feedback.get("augmentation_reason"),
    }


def _checkpoint_attempt_state(attempt: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "split",
        "review_id",
        "attempt_number",
        "cumulative_attempt_number",
        "round_local_attempt_number",
        "parsed_text",
        "parsed_ok",
        "language_check_pass",
        "wrapper_pass",
        "collision_pass",
        "actual_word_count",
        "target_word_count",
        "allowed_word_count_min",
        "allowed_word_count_max",
        "rejection_reasons",
        "retry_feedback",
    )
    return {key: attempt.get(key) for key in keys}


def _augmentation_checkpoint_attempt_state(attempt: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "split",
        "review_id",
        "augmentation_attempt_number",
        "parsed_text",
        "parsed_ok",
        "language_check_pass",
        "wrapper_pass",
        "collision_pass",
        "actual_word_count",
        "target_word_count",
        "allowed_word_count_min",
        "allowed_word_count_max",
        "augmentation_min_word_count",
        "augmentation_max_word_count",
        "augmentation_reason",
        "augmentation_direction",
        "rejection_reasons",
        "retry_feedback",
    )
    return {key: attempt.get(key) for key in keys}


def _load_augmentation_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return _load_json(path)


def _validate_augmentation_checkpoint_identity(checkpoint: dict[str, Any] | None, context: dict[str, Any]) -> None:
    if checkpoint is None:
        return
    expected = _augmentation_identity_payload(context)
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RepairGenerationError(f"augmentation checkpoint identity mismatch for {key}")


def _augmentation_completed_from_checkpoint(checkpoint: dict[str, Any] | None) -> list[dict[str, Any]]:
    if checkpoint is None:
        return []
    completed = checkpoint.get("completed", [])
    if not isinstance(completed, list):
        raise RepairGenerationError("augmentation checkpoint completed payload must be a list")
    return [dict(item) for item in completed]


def _augmentation_in_progress_from_checkpoint(checkpoint: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if checkpoint is None:
        return {}
    in_progress = checkpoint.get("in_progress", {})
    if not isinstance(in_progress, dict):
        raise RepairGenerationError("augmentation checkpoint in_progress payload must be a mapping")
    return {str(key): dict(value) for key, value in in_progress.items() if isinstance(value, Mapping)}


def _write_augmentation_checkpoint(
    path: Path,
    context: dict[str, Any],
    completed: list[dict[str, Any]],
    *,
    unresolved: list[str],
    in_progress: Mapping[str, Any] | None = None,
) -> None:
    payload = _augmentation_identity_payload(context)
    payload.update(
        {
            "completed": completed,
            "completed_count": len(completed),
            "unresolved": unresolved,
            "unresolved_count": len(unresolved),
            "in_progress": dict(in_progress or {}),
            "updated_at": _now(),
        }
    )
    _atomic_write_json(path, payload)


def _write_augmentation_completion(
    path: Path,
    context: dict[str, Any],
    completed: list[dict[str, Any]],
    unresolved: list[str],
    *,
    outcome: str,
) -> None:
    payload = _augmentation_identity_payload(context)
    payload.update(
        {
            "outcome": outcome,
            "completed_count": len(completed),
            "unresolved_count": len(unresolved),
            "unresolved": unresolved,
            "completed": completed,
            "completed_at": _now(),
            "canonical_materialization": "not_run_candidate_augmentation_only",
        }
    )
    _atomic_write_json(path, payload)


def _write_augmentation_provenance(
    path: Path,
    context: dict[str, Any],
    completed: list[dict[str, Any]],
    unresolved: list[str],
    *,
    outcome: str,
) -> None:
    payload = _augmentation_identity_payload(context)
    payload.update(
        {
            "schema_version": SCHEMA_VERSION,
            "outcome": outcome,
            "completed_count": len(completed),
            "unresolved_count": len(unresolved),
            "canonical_materialization": False,
            "candidate_only": True,
            "final_authorized_generation_cycle": True,
            "uses_detector_or_judge_outcomes": False,
            "uses_tfidf": False,
            "attempt_log": AUGMENTATION_ATTEMPT_LOG,
            "checkpoint": AUGMENTATION_CHECKPOINT_NAME,
            "completion": AUGMENTATION_COMPLETION_NAME,
            "code": _git_identity(context["repo_root"]),
            "runtime": {"python": sys.version, "cuda_used": False, "model_loaded": False},
            "completed_at": _now(),
        }
    )
    _atomic_write_json(path, payload)


def _make_replacement_row(
    parent_row: GeneratedReviewRow,
    entry: dict[str, Any],
    attempt: dict[str, Any],
    config: RepairGenerationConfig,
) -> GeneratedReviewRow:
    metadata = parent_row.metadata_dict()
    metadata.update(
        {
            "repair_version": config.repair_version,
            "repair_round": config.repair_round,
            "repair_attempt_number": attempt["round_local_attempt_number"],
            "repair_round_local_attempt_number": attempt["round_local_attempt_number"],
            "repair_cumulative_attempt_number": attempt["cumulative_attempt_number"],
            "repair_seed": attempt["seed"],
            "repair_reasons": entry["repair_reasons"],
            "actual_word_count": attempt["actual_word_count"],
            "actual_char_count": count_chars(attempt["parsed_text"]),
            "current_actual_target_ratio": attempt["actual_target_ratio"],
            "target_word_count_min": attempt["allowed_word_count_min"],
            "target_word_count_max": attempt["allowed_word_count_max"],
            "length_within_target_range": True,
            "length_match_final_status": "repair_in_range",
            "parsed_ok": True,
            "rejection_reason": None,
        }
    )
    return GeneratedReviewRow(
        review_id=parent_row.review_id,
        source_human_review_id=parent_row.source_human_review_id,
        text=attempt["parsed_text"],
        label=parent_row.label,
        split=parent_row.split,
        language=parent_row.language,
        domain=parent_row.domain,
        sentiment=parent_row.sentiment,
        source=parent_row.source,
        generator_backend=parent_row.generator_backend,
        prompt_name=parent_row.prompt_name,
        prompt_version=parent_row.prompt_version,
        generation_attempt=int(parent_row.generation_attempt) + int(attempt["cumulative_attempt_number"]),
        raw_output=attempt["raw_output"],
        parsed_ok=True,
        metadata_json=json.dumps(metadata, ensure_ascii=False, sort_keys=True),
    )


def _attempt_row(
    parent_row: GeneratedReviewRow,
    entry: dict[str, Any],
    raw_output: str,
    parsed_ok: bool,
    text: str,
    attempt_number: int,
    metadata_json: str,
) -> GeneratedReviewRow:
    del entry
    return GeneratedReviewRow(
        review_id=parent_row.review_id,
        source_human_review_id=parent_row.source_human_review_id,
        text=text,
        label=parent_row.label,
        split=parent_row.split,
        language=parent_row.language,
        domain=parent_row.domain,
        sentiment=parent_row.sentiment,
        source=parent_row.source,
        generator_backend=parent_row.generator_backend,
        prompt_name=parent_row.prompt_name,
        prompt_version=parent_row.prompt_version,
        generation_attempt=attempt_number,
        raw_output=raw_output,
        parsed_ok=parsed_ok,
        metadata_json=metadata_json,
    )


def _merge_repaired_rows(
    generated: dict[str, list[GeneratedReviewRow]],
    replacement_rows: dict[tuple[str, str], GeneratedReviewRow],
    target_ids: set[tuple[str, str]],
) -> dict[str, list[GeneratedReviewRow]]:
    missing = sorted(target_ids - set(replacement_rows))
    if missing:
        raise RepairGenerationError(f"cannot materialize canonical population with unresolved targets: {missing}")
    merged: dict[str, list[GeneratedReviewRow]] = {}
    for split, rows in generated.items():
        out: list[GeneratedReviewRow] = []
        for row in rows:
            out.append(replacement_rows.get((split, row.review_id), row))
        merged[split] = out
    return merged


def _verify_merged_population(context: dict[str, Any], merged: dict[str, list[GeneratedReviewRow]]) -> None:
    target_ids = context["target_ids"]
    parent = context["generated"]
    for split in ("train", "test"):
        parent_ids = [row.review_id for row in parent[split]]
        merged_ids = [row.review_id for row in merged[split]]
        if parent_ids != merged_ids:
            raise RepairGenerationError(f"merged {split} review IDs/order changed")
        for parent_row, merged_row in zip(parent[split], merged[split]):
            key = (split, parent_row.review_id)
            if key not in target_ids and parent_row.to_dict() != merged_row.to_dict():
                raise RepairGenerationError(f"untouched row changed: {split}:{parent_row.review_id}")


def _build_forbidden_pool(context: dict[str, Any], *, completed_rows: dict[tuple[str, str], GeneratedReviewRow]) -> dict[str, str]:
    pool: dict[str, str] = {}
    parent_artifacts = ArtifactPaths(context["parent_run_root"])
    for split_path in (parent_artifacts.train_split, parent_artifacts.test_split, parent_artifacts.exemplar_split):
        if not split_path.exists():
            continue
        for row in _read_csv(split_path):
            normalized = _normalized_text(row.get("text", ""))
            if normalized:
                pool[normalized] = f"human:{split_path.name}:{row.get('review_id', '')}"
    for split, rows in context["generated"].items():
        for row in rows:
            key = (split, row.review_id)
            if key in context["target_ids"]:
                continue
            normalized = _normalized_text(row.text)
            if normalized:
                pool[normalized] = f"untouched_generated:{split}:{row.review_id}"
    for key, row in completed_rows.items():
        normalized = _normalized_text(row.text)
        if normalized:
            pool[normalized] = f"replacement:{key[0]}:{key[1]}"
    return pool


def _build_augmentation_forbidden_pool(context: dict[str, Any], completed: list[dict[str, Any]]) -> dict[str, str]:
    pool: dict[str, str] = {}
    parent_artifacts = ArtifactPaths(context["parent_run_root"])
    for split_path in (parent_artifacts.train_split, parent_artifacts.test_split, parent_artifacts.exemplar_split):
        if not split_path.exists():
            continue
        for row in _read_csv(split_path):
            _add_forbidden_text(pool, row.get("text", ""), f"human:{split_path.name}:{row.get('review_id', '')}")
    for split, rows in context["generated"].items():
        for row in rows:
            key = (split, row.review_id)
            if key in context["target_ids"]:
                continue
            _add_forbidden_text(pool, row.text, f"untouched_generated:{split}:{row.review_id}")
    checkpoint = _load_checkpoint(ArtifactPaths(context["new_run_root"]).generation_dir / CHECKPOINT_NAME)
    for item in (checkpoint or {}).get("completed") or ():
        if isinstance(item, Mapping):
            _add_forbidden_text(pool, str(item.get("replacement_text") or ""), f"replacement:{item.get('split')}:{item.get('review_id')}")
    for attempt in _load_existing_eligible_attempts(ArtifactPaths(context["new_run_root"]).generation_dir / REPAIR_ATTEMPT_LOG):
        _add_forbidden_text(pool, str(attempt.get("parsed_text") or ""), f"existing_candidate:{attempt.get('split')}:{attempt.get('review_id')}:{attempt.get('attempt_number')}")
    for item in completed:
        if not isinstance(item, Mapping):
            continue
        text = str(item.get("candidate_text") or "")
        if text and _sha256_text(text) != item.get("candidate_text_sha256"):
            raise RepairGenerationError(f"augmentation checkpoint candidate hash mismatch: {item.get('split')}:{item.get('review_id')}")
        _add_forbidden_text(pool, text, f"augmentation_candidate:{item.get('split')}:{item.get('review_id')}")
    return pool


def _load_existing_eligible_attempts(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            attempt = json.loads(line)
            reasons = [str(reason) for reason in attempt.get("rejection_reasons") or ()]
            if any(reason != "outside_original_allowed_word_interval" for reason in reasons):
                continue
            if not attempt.get("parsed_ok"):
                continue
            if not str(attempt.get("parsed_text") or "").strip():
                continue
            if attempt.get("language_check_pass") is False:
                continue
            if not attempt.get("wrapper_pass", False):
                continue
            if attempt.get("collision_pass") is False:
                continue
            out.append(attempt)
    return out


def _add_forbidden_text(pool: dict[str, str], text: Any, label: str) -> None:
    final = _final_sanity_normalized_text(text)
    repair = _normalized_text(text)
    if final:
        pool[f"final:{final}"] = label
    if repair:
        pool[f"repair:{repair}"] = label


def _copy_upstream_lineage_artifacts(parent_run_root: Path, new_run_root: Path) -> None:
    parent_artifacts = ArtifactPaths(parent_run_root)
    new_artifacts = ArtifactPaths(new_run_root)
    for src, dst in (
        (parent_artifacts.train_split, new_artifacts.train_split),
        (parent_artifacts.test_split, new_artifacts.test_split),
        (parent_artifacts.exemplar_split, new_artifacts.exemplar_split),
        (parent_artifacts.split_summary, new_artifacts.split_summary),
        (parent_artifacts.resolved_config, new_artifacts.resolved_config),
        (parent_artifacts.cli_command, new_artifacts.cli_command),
        (parent_artifacts.provenance, new_artifacts.config_dir / "parent_provenance.json"),
        (parent_artifacts.generation_attempts_lenmatched, new_artifacts.generation_dir / "parent_generation_attempts_lenmatched.jsonl"),
    ):
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)


def _write_pending_stage_statuses(artifacts: ArtifactPaths) -> None:
    for stage in ("integrity", "sanity", "eval_inputs", "tfidf_lr_word", "tfidf_lr_char", "aggregate", "verification"):
        _atomic_write_text(artifacts.stage_status_path(stage), "pending_not_run_after_repair_generation\n")


def _write_generation_summary(path: Path, context: dict[str, Any], completed_count: int, hashes: dict[str, str]) -> None:
    payload = {
        "stage": "repair_generation",
        "status": "complete",
        "cell_id": context["cell_id"],
        "parent_run_id": context["manifest"]["parent_run_id"],
        "repair_version": context["config"].repair_version,
        "completed_repair_count": completed_count,
        "repaired_population_hashes": hashes,
    }
    _atomic_write_text(path, _yamlish(payload))


def _write_completion_report(path: Path, context: dict[str, Any], completed: list[dict[str, Any]], unresolved: list[str], *, outcome: str) -> None:
    payload = _identity_payload(context)
    payload.update(
        {
            "outcome": outcome,
            "completed_count": len(completed),
            "unresolved_count": len(unresolved),
            "unresolved": unresolved,
            "completed": completed,
            "completed_at": _now(),
        }
    )
    _atomic_write_json(path, payload)


def _write_repair_provenance(
    path: Path,
    context: dict[str, Any],
    completed: list[dict[str, Any]],
    repaired_hashes: dict[str, str],
    untouched_digests: dict[str, str],
    *,
    outcome: str,
) -> None:
    manifest = context["manifest"]
    payload = _identity_payload(context)
    payload.update(
        {
            "schema_version": SCHEMA_VERSION,
            "outcome": outcome,
            "completed_count": len(completed),
            "unresolved_count": 0,
            "untouched_row_digests": untouched_digests,
            "repaired_population_hashes": repaired_hashes,
            "target_counts": manifest["target_counts"],
            "parent_generation_hashes": manifest["parent_generation_hashes"],
            "parent_attempt_log_hash": manifest["parent_generation_hashes"].get("generation_attempts_lenmatched"),
            "generator": manifest.get("generator"),
            "replacement_acceptance": {
                "rule": "original_item_allowed_word_interval",
                "interval_source": "parent target_word_count_min/max metadata, fallback compute_target_word_range",
                "selection_ratio_rule": f"{RATIO_LOW:.2f}_{RATIO_HIGH:.2f}",
                "closest_valid_fallback_allowed": False,
            },
            "target_aware_token_budgeting": {
                "enabled": True,
                "parent_cap_floor": True,
                "formula": (
                    "max(parent_max_new_tokens, ceil(allowed_max_words * tokens_per_word_estimate * "
                    f"{TOKEN_BUDGET_TOKENS_PER_WORD_SAFETY_MULTIPLIER}) + "
                    f"{TOKEN_BUDGET_ADDITIVE_SAFETY_TOKENS})"
                ),
                "tokens_per_word_source": "production tokenizer on source human target text",
                "upper_safety_cap": TOKEN_BUDGET_UPPER_SAFETY_CAP,
                "context_window_policy": "fail before inference when effective_max_new_tokens exceeds available context",
            },
            "length_feedback_retry": {
                "enabled": True,
                "template_version": LENGTH_FEEDBACK_TEMPLATE_VERSION,
                "template_ids": LENGTH_FEEDBACK_TEMPLATE_IDS,
                "quality_control_correction": True,
                "uses_only_generation_time_validity": True,
                "uses_detector_or_judge_outcomes": False,
                "applies_uniformly_to_valid_out_of_range_drafts": True,
                "attempt_budget": context["config"].attempt_budget,
                "attempt_1_prompt_unchanged": True,
                "acceptance_rule": "original_item_allowed_word_interval",
                "no_closest_valid_fallback": True,
                "final_gates_unchanged": ["integrity", "length", "sanity"],
            },
            "repair_round_continuation": {
                "repair_round": context["config"].repair_round,
                "round_local_attempt_budget": context["config"].attempt_budget,
                "maximum_cumulative_attempts_per_target": context["config"].repair_round * context["config"].attempt_budget,
                "accepted_prior_replacements_preserved": True,
                "unresolved_only_after_round_1": context["config"].repair_round > DEFAULT_REPAIR_ROUND,
                "seed_namespace_uses_round_local_attempt_number": True,
                "attempt_logs_are_append_only": True,
            },
            "code": _git_identity(context["repo_root"]),
            "runtime": {"python": sys.version, "cuda_used": False, "model_loaded": False},
            "execution_command": context["command"],
            "completed_at": _now(),
            "downstream_validation": "not_run",
        }
    )
    _atomic_write_json(path, payload)


def _write_checkpoint(
    path: Path,
    context: dict[str, Any],
    completed: list[dict[str, Any]],
    *,
    unresolved: list[str],
    in_progress: Mapping[str, Any] | None = None,
) -> None:
    payload = _identity_payload(context)
    payload.update(
        {
            "completed": completed,
            "completed_count": len(completed),
            "unresolved": unresolved,
            "in_progress": dict(in_progress or {}),
            "updated_at": _now(),
        }
    )
    _atomic_write_json(path, payload)


def _load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return _load_json(path)


def _validate_checkpoint_identity(checkpoint: dict[str, Any] | None, context: dict[str, Any]) -> None:
    if checkpoint is None:
        if context["config"].repair_round > DEFAULT_REPAIR_ROUND:
            raise RepairGenerationError("round continuation requires an existing repair checkpoint")
        return
    expected = _identity_payload(context)
    if all(checkpoint.get(key) == value for key, value in expected.items()):
        return
    if _checkpoint_matches_previous_round(checkpoint, context):
        return
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RepairGenerationError(f"checkpoint identity mismatch for {key}")


def _checkpoint_matches_previous_round(checkpoint: dict[str, Any], context: dict[str, Any]) -> bool:
    config = context["config"]
    if config.repair_round <= DEFAULT_REPAIR_ROUND:
        return False
    previous_round = config.repair_round - 1
    if int(checkpoint.get("repair_round") or 0) != previous_round:
        return False
    previous_config = dict(checkpoint.get("repair_config") or {})
    expected_previous_config = dict(config.to_dict())
    expected_previous_config["repair_round"] = previous_round
    if previous_config != expected_previous_config:
        raise RepairGenerationError("checkpoint repair config differs from the authorized round continuation")
    expected = _identity_payload(context)
    comparable_keys = set(expected) - {"repair_round", "repair_config", "repair_config_sha256"}
    for key in comparable_keys:
        if checkpoint.get(key) != expected[key]:
            raise RepairGenerationError(f"checkpoint identity mismatch for {key}")
    return True


def _round_continuation_target_keys(
    checkpoint: dict[str, Any] | None,
    context: dict[str, Any],
) -> set[tuple[str, str]] | None:
    config = context["config"]
    if config.repair_round <= DEFAULT_REPAIR_ROUND:
        return None
    if checkpoint is None:
        raise RepairGenerationError("round continuation requires an existing repair checkpoint")
    unresolved = [str(item) for item in checkpoint.get("unresolved") or ()]
    completed = {
        (str(item["split"]), str(item["review_id"]))
        for item in checkpoint.get("completed") or ()
        if isinstance(item, Mapping)
    }
    target_ids = context["target_ids"]
    if not unresolved:
        if int(checkpoint.get("repair_round") or 0) == config.repair_round and completed >= target_ids:
            return set()
        raise RepairGenerationError("round continuation requires unresolved targets from the prior round")
    out: set[tuple[str, str]] = set()
    for value in unresolved:
        if ":" not in value:
            raise RepairGenerationError(f"invalid unresolved checkpoint key: {value}")
        split, review_id = value.split(":", 1)
        key = (split, review_id)
        if key not in target_ids:
            raise RepairGenerationError(f"unresolved checkpoint key is not in the repair manifest: {value}")
        if key in completed:
            raise RepairGenerationError(f"checkpoint target is both completed and unresolved: {value}")
        out.add(key)
    if not out:
        raise RepairGenerationError("round continuation has no unresolved targets")
    return out


def _completed_from_checkpoint(checkpoint: dict[str, Any] | None) -> list[dict[str, Any]]:
    if checkpoint is None:
        return []
    completed = checkpoint.get("completed", [])
    if not isinstance(completed, list):
        raise RepairGenerationError("checkpoint completed payload must be a list")
    return [dict(item) for item in completed]


def _in_progress_from_checkpoint(checkpoint: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if checkpoint is None:
        return {}
    in_progress = checkpoint.get("in_progress", {})
    if not isinstance(in_progress, dict):
        raise RepairGenerationError("checkpoint in_progress payload must be a mapping")
    return {str(key): dict(value) for key, value in in_progress.items() if isinstance(value, Mapping)}


def _replacement_row_from_checkpoint(
    item: dict[str, Any],
    parent_row: GeneratedReviewRow,
    entry: dict[str, Any],
) -> GeneratedReviewRow:
    text = str(item["replacement_text"])
    if _sha256_text(text) != item["replacement_text_sha256"]:
        raise RepairGenerationError(f"checkpoint replacement hash mismatch: {item['split']}:{item['review_id']}")
    repair_round = int(item.get("repair_round", DEFAULT_REPAIR_ROUND))
    cumulative_attempt = int(item.get("cumulative_attempt_number", item["attempt_number"]))
    round_local_attempt = int(item.get("round_local_attempt_number", item["attempt_number"]))
    metadata = parent_row.metadata_dict()
    metadata.update(
        {
            "repair_version": entry["repair_version"],
            "repair_round": repair_round,
            "repair_attempt_number": round_local_attempt,
            "repair_round_local_attempt_number": round_local_attempt,
            "repair_cumulative_attempt_number": cumulative_attempt,
            "repair_seed": item["seed"],
            "repair_reasons": entry["repair_reasons"],
            "length_match_final_status": "repair_in_range",
            "actual_word_count": count_words(text),
            "actual_char_count": count_chars(text),
            "current_actual_target_ratio": count_words(text) / float(entry["target_word_count"]),
            "target_word_count_min": _allowed_word_interval(entry, parent_row)[0],
            "target_word_count_max": _allowed_word_interval(entry, parent_row)[1],
            "length_within_target_range": True,
            "parsed_ok": True,
            "rejection_reason": None,
        }
    )
    return GeneratedReviewRow(
        review_id=parent_row.review_id,
        source_human_review_id=parent_row.source_human_review_id,
        text=text,
        label=parent_row.label,
        split=parent_row.split,
        language=parent_row.language,
        domain=parent_row.domain,
        sentiment=parent_row.sentiment,
        source=parent_row.source,
        generator_backend=parent_row.generator_backend,
        prompt_name=parent_row.prompt_name,
        prompt_version=parent_row.prompt_version,
        generation_attempt=int(parent_row.generation_attempt) + cumulative_attempt,
        raw_output=text,
        parsed_ok=True,
        metadata_json=json.dumps(metadata, ensure_ascii=False, sort_keys=True),
    )


def _identity_payload(context: dict[str, Any]) -> dict[str, Any]:
    manifest = context["manifest"]
    config = context["config"]
    return {
        "repair_schema_version": SCHEMA_VERSION,
        "repair_version": config.repair_version,
        "repair_round": config.repair_round,
        "cell_id": context["cell_id"],
        "parent_run_id": manifest["parent_run_id"],
        "new_run_id": context["new_run_id"],
        "parent_matrix": manifest["parent_matrix"],
        "parent_matrix_sha256": manifest["parent_matrix_sha256"],
        "manifest_path": _repo_relative(context["repo_root"], context["manifest_path"]),
        "manifest_sha256": manifest["manifest_sha256"],
        "parent_generation_hashes": manifest["parent_generation_hashes"],
        "repair_config": config.to_dict(),
        "repair_config_sha256": config.sha256,
        "seed_namespace": manifest["repair_seed_namespace"],
    }


def _augmentation_identity_payload(context: dict[str, Any]) -> dict[str, Any]:
    manifest = context["manifest"]
    config: AugmentationGenerationConfig = context["augmentation_config"]
    return {
        "repair_schema_version": SCHEMA_VERSION,
        "repair_version": config.repair_version,
        "augmentation_id": config.augmentation_id,
        "augmentation_round": config.augmentation_round,
        "cell_id": context["cell_id"],
        "parent_run_id": manifest["parent_run_id"],
        "new_run_id": context["new_run_id"],
        "parent_matrix": manifest["parent_matrix"],
        "parent_matrix_sha256": manifest["parent_matrix_sha256"],
        "manifest_path": _repo_relative(context["repo_root"], context["manifest_path"]),
        "manifest_sha256": manifest["manifest_sha256"],
        "augmentation_spec_path": _repo_relative(context["repo_root"], context["augmentation_spec_path"]),
        "augmentation_spec_sha256": context["augmentation_spec_sha256"],
        "parent_generation_hashes": manifest["parent_generation_hashes"],
        "augmentation_config": config.to_dict(),
        "augmentation_config_sha256": config.sha256,
        "seed_namespace": _augmentation_seed_namespace(context),
    }


def _augmentation_seed_namespace(context: dict[str, Any]) -> dict[str, Any]:
    config: AugmentationGenerationConfig = context["augmentation_config"]
    return {
        "algorithm": "sha256_first_16_hex_mod_2^63",
        "base_experiment_seed": context["base_seed"],
        "fields": [
            "interim_f1_candidate_augmentation_seed_v1",
            "base_experiment_seed",
            "matrix_cell_id",
            "split",
            "review_id",
            "repair_version",
            "augmentation_id",
            "augmentation_round",
            "augmentation_attempt_number",
        ],
        "repair_version": config.repair_version,
        "augmentation_id": config.augmentation_id,
        "augmentation_round": config.augmentation_round,
    }


def _verify_parent_hashes(artifacts: ArtifactPaths, manifest: dict[str, Any]) -> None:
    checks = {
        "generated_train_clean": artifacts.generated_train_clean,
        "generated_test_clean": artifacts.generated_test_clean,
        "generation_attempts_lenmatched": artifacts.generation_attempts_lenmatched,
    }
    for key, path in checks.items():
        expected = manifest["parent_generation_hashes"].get(key)
        if expected and _sha256_file(path) != expected:
            raise RepairGenerationError(f"parent hash mismatch for {key}")


def _verify_untouched_digest(manifest: dict[str, Any], generated: dict[str, list[GeneratedReviewRow]], target_ids: set[tuple[str, str]]) -> None:
    digests = _untouched_digests(generated, target_ids)
    expected = manifest["digests"]
    if digests["untouched_train_rows_digest"] != expected["untouched_train_rows_digest"]:
        raise RepairGenerationError("untouched train digest mismatch")
    if digests["untouched_test_rows_digest"] != expected["untouched_test_rows_digest"]:
        raise RepairGenerationError("untouched test digest mismatch")
    if _complete_population_digest(generated) != expected["complete_parent_population_digest"]:
        raise RepairGenerationError("complete parent population digest mismatch")


def _untouched_digests(rows: dict[str, list[GeneratedReviewRow]], target_ids: set[tuple[str, str]]) -> dict[str, str]:
    train = _digest_json(_digest_rows(rows["train"], "train", target_ids, targeted=False))
    test = _digest_json(_digest_rows(rows["test"], "test", target_ids, targeted=False))
    targeted = _digest_json(
        _digest_rows(rows["train"], "train", target_ids, targeted=True)
        + _digest_rows(rows["test"], "test", target_ids, targeted=True)
    )
    complete = _complete_population_digest(rows)
    return {
        "untouched_train_rows_digest": train,
        "untouched_test_rows_digest": test,
        "targeted_parent_rows_digest": targeted,
        "complete_parent_population_digest": complete,
    }


def _digest_rows(rows: list[GeneratedReviewRow], split: str, target_ids: set[tuple[str, str]], *, targeted: bool) -> list[dict[str, Any]]:
    payload = []
    for row in rows:
        is_target = (split, row.review_id) in target_ids
        if is_target != targeted:
            continue
        payload.append(
            {
                "split": split,
                "review_id": row.review_id,
                "generated_text_sha256": _sha256_text(row.text),
                "label": row.label,
                "source": row.source,
                "source_human_review_id": row.source_human_review_id,
                "generator_backend": row.generator_backend,
                "prompt_name": row.prompt_name,
                "prompt_version": row.prompt_version,
            }
        )
    return payload


def _complete_population_digest(rows: dict[str, list[GeneratedReviewRow]]) -> str:
    return _digest_json(
        _digest_rows(rows["train"], "train", set(), targeted=False)
        + _digest_rows(rows["test"], "test", set(), targeted=False)
    )


def _verify_model_prompt_contract(cell: dict[str, Any], manifest: dict[str, Any]) -> None:
    generator = manifest.get("generator") or {}
    if generator.get("backend") and str(generator.get("backend")) != str(cell.get("generator_backend")):
        raise RepairGenerationError("generator backend mismatch")
    prompt_config = generator.get("prompt_config")
    if prompt_config and cell.get("gen_prompt_config") and str(prompt_config) != str(cell.get("gen_prompt_config")):
        raise RepairGenerationError("prompt config mismatch")


def _validate_existing_repair_run(new_run_root: Path, manifest: dict[str, Any], config: RepairGenerationConfig) -> None:
    artifacts = ArtifactPaths(new_run_root)
    checkpoint = _load_checkpoint(artifacts.generation_dir / CHECKPOINT_NAME)
    if checkpoint is None:
        raise RepairGenerationError(f"pre-existing incompatible repair run: {new_run_root}")
    if checkpoint.get("manifest_sha256") != manifest["manifest_sha256"] or checkpoint.get("repair_config_sha256") != config.sha256:
        raise RepairGenerationError("pre-existing repair run has incompatible manifest/config identity")


def _ensure_compatible_output_root(new_run_root: Path, parent_run_root: Path, repair_output_root: Path) -> None:
    if new_run_root == parent_run_root or _is_relative_to(new_run_root, parent_run_root):
        raise RepairGenerationError("new repair run cannot be inside parent run")
    repair_output_root.mkdir(parents=True, exist_ok=True)


def _acceptance_rule_counts(entries: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(_length_rule_for_entry(entry) for entry in entries))


def _length_rule_for_entry(entry: dict[str, Any]) -> str:
    reasons = set(entry.get("repair_reasons") or [])
    if "outside_individual_length_ratio_band_0.90_1.10" in reasons or "closest_valid_out_of_range" in reasons:
        return "selected_by_ratio_band_0.90_1.10_repaired_by_original_interval"
    return "strict_original_item_range_no_closest_fallback"


def _allowed_word_interval(entry: Mapping[str, Any], parent_row: GeneratedReviewRow) -> tuple[int, int]:
    metadata = parent_row.metadata_dict()
    raw_min = metadata.get("target_word_count_min")
    raw_max = metadata.get("target_word_count_max")
    if raw_min is not None and raw_max is not None:
        try:
            minimum = int(raw_min)
            maximum = int(raw_max)
        except (TypeError, ValueError):
            minimum, maximum = compute_target_word_range(int(entry.get("target_word_count") or 0))
        else:
            if minimum > 0 and maximum >= minimum:
                return minimum, maximum
    return compute_target_word_range(int(entry.get("target_word_count") or 0))


def _flatten_token_budget_for_log(token_budget: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "requested_parent_max_new_tokens": token_budget.get("parent_max_new_tokens"),
        "effective_target_aware_max_new_tokens": token_budget.get("effective_max_new_tokens"),
        "prompt_token_count": token_budget.get("prompt_token_count"),
        "context_window": token_budget.get("context_window"),
        "available_context_tokens": token_budget.get("available_context_tokens"),
        "tokens_per_word_estimate": token_budget.get("tokens_per_word_estimate"),
        "token_budget_required_for_allowed_max": token_budget.get("required_tokens_for_allowed_max"),
        "token_budget_safety_multiplier": token_budget.get("safety_multiplier"),
        "token_budget_additive_safety_tokens": token_budget.get("additive_safety_tokens"),
        "token_budget_upper_safety_cap": token_budget.get("upper_safety_cap"),
    }


def _normalized_text(value: Any) -> str:
    return (normalize_text(value) or "").casefold()


def _final_sanity_normalized_text(value: Any) -> str:
    return final_sanity_normalized_text(value)


def augmentation_seed(
    *,
    base_seed: int,
    matrix_cell_id: str,
    split: str,
    review_id: str,
    repair_version: str,
    augmentation_id: str,
    augmentation_round: int,
    augmentation_attempt_number: int,
) -> int:
    payload = "|".join(
        [
            "interim_f1_candidate_augmentation_seed_v1",
            str(base_seed),
            matrix_cell_id,
            split,
            review_id,
            repair_version,
            augmentation_id,
            str(augmentation_round),
            str(augmentation_attempt_number),
        ]
    )
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16) % (2**63)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise RepairGenerationError(f"expected JSON object: {path}")
    return payload


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    _atomic_write_text(path, data)


def _atomic_write_text(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest_json(payload: Any) -> str:
    return _sha256_text(_canonical_json(payload))


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _resolve(repo_root: Path, path: Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path.resolve()
    return (repo_root / path).resolve()


def _repo_relative(repo_root: Path, path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _yamlish(payload: Mapping[str, Any]) -> str:
    return "\n".join(f"{key}: {json.dumps(value, ensure_ascii=False, sort_keys=True)}" for key, value in payload.items()) + "\n"


def _git_identity(repo_root: Path) -> dict[str, Any]:
    import subprocess

    def run(args: list[str]) -> str | None:
        try:
            return subprocess.check_output(["git", *args], cwd=repo_root, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    status = run(["status", "--short"])
    return {
        "commit": run(["rev-parse", "HEAD"]),
        "branch": run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(status),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate or run manifest-driven interim F1 repair generation.")
    parser.add_argument("--parent-matrix", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--augmentation-spec")
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--parent-output-root", required=True)
    parser.add_argument("--repair-output-root", required=True)
    parser.add_argument("--repair-config")
    parser.add_argument("--augmentation-config")
    parser.add_argument("--candidate-augmentation", action="store_true", help="Generate augmentation candidates only; never materialize canonical CSVs.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate inputs without creating output or loading a model.")
    mode.add_argument("--execute", action="store_true", help="Run real repair generation with the production local backend.")
    args = parser.parse_args(argv)
    repo_root = Path.cwd()
    if not args.execute:
        args.dry_run = True
    if args.candidate_augmentation:
        if not args.augmentation_spec:
            raise RepairGenerationError("--candidate-augmentation requires --augmentation-spec")
        config = load_augmentation_config(Path(args.augmentation_config)) if args.augmentation_config else AugmentationGenerationConfig()
        if args.execute and config.attempt_budget != DEFAULT_ATTEMPT_BUDGET:
            raise RepairGenerationError("production augmentation execution must use the frozen five-attempt budget")
        if args.dry_run:
            result = dry_run_candidate_augmentation(
                repo_root=repo_root,
                parent_matrix=Path(args.parent_matrix),
                manifest_path=Path(args.manifest),
                augmentation_spec_path=Path(args.augmentation_spec),
                cell_id=args.cell_id,
                parent_output_root=Path(args.parent_output_root),
                repair_output_root=Path(args.repair_output_root),
                config=config,
            )
            print(json.dumps(asdict(result), indent=2, sort_keys=True))
            return 0
        generator: ProductionRepairGenerator | None = None
        try:
            generator = build_production_augmentation_generator(
                repo_root=repo_root,
                parent_matrix=Path(args.parent_matrix),
                manifest_path=Path(args.manifest),
                augmentation_spec_path=Path(args.augmentation_spec),
                cell_id=args.cell_id,
                parent_output_root=Path(args.parent_output_root),
                repair_output_root=Path(args.repair_output_root),
                config=config,
            )
            aug_result = run_candidate_augmentation(
                repo_root=repo_root,
                parent_matrix=Path(args.parent_matrix),
                manifest_path=Path(args.manifest),
                augmentation_spec_path=Path(args.augmentation_spec),
                cell_id=args.cell_id,
                parent_output_root=Path(args.parent_output_root),
                repair_output_root=Path(args.repair_output_root),
                generator=generator,
                config=config,
            )
        finally:
            if generator is not None:
                generator.close()
        print(json.dumps({
            "cell_id": aug_result.cell_id,
            "outcome": aug_result.outcome,
            "accepted_count": aug_result.accepted_count,
            "unresolved": list(aug_result.unresolved),
            "output_path": str(aug_result.output_path),
        }, indent=2, sort_keys=True))
        if aug_result.unresolved or aug_result.outcome != "success":
            return 1
        return 0

    config = load_repair_config(Path(args.repair_config)) if args.repair_config else RepairGenerationConfig()
    if args.execute and config.attempt_budget != DEFAULT_ATTEMPT_BUDGET:
        raise RepairGenerationError("production repair execution must use the frozen five-attempt budget")
    if args.dry_run:
        result = dry_run_repair_generation(
            repo_root=repo_root,
            parent_matrix=Path(args.parent_matrix),
            manifest_path=Path(args.manifest),
            cell_id=args.cell_id,
            parent_output_root=Path(args.parent_output_root),
            repair_output_root=Path(args.repair_output_root),
            config=config,
        )
        print(json.dumps(asdict(result), indent=2, sort_keys=True))
        return 0

    generator: ProductionRepairGenerator | None = None
    try:
        generator = build_production_repair_generator(
            repo_root=repo_root,
            parent_matrix=Path(args.parent_matrix),
            manifest_path=Path(args.manifest),
            cell_id=args.cell_id,
            parent_output_root=Path(args.parent_output_root),
            repair_output_root=Path(args.repair_output_root),
            config=config,
        )
        run_result = run_repair_generation(
            repo_root=repo_root,
            parent_matrix=Path(args.parent_matrix),
            manifest_path=Path(args.manifest),
            cell_id=args.cell_id,
            parent_output_root=Path(args.parent_output_root),
            repair_output_root=Path(args.repair_output_root),
            generator=generator,
            config=config,
        )
    finally:
        if generator is not None:
            generator.close()
    print(json.dumps({
        "cell_id": run_result.cell_id,
        "outcome": run_result.outcome,
        "completed_count": run_result.completed_count,
        "unresolved": list(run_result.unresolved),
        "output_path": str(run_result.output_path),
    }, indent=2, sort_keys=True))
    if run_result.unresolved or run_result.outcome != "success":
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
