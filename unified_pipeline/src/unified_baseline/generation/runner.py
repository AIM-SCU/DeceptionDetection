from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from ..artifacts import ArtifactPaths
from ..data.schema import (
    GeneratedReviewRow,
    load_canonical_rows,
    parse_metadata_json,
    write_generated_csv,
)
from ..run_context import RunContext
from ..runtime.json_extraction import extract_json_object
from ..runtime.local_generation import EffectiveGenerationSettings, resolve_effective_generation_settings
from ..runtime.thinking_policy import inspect_thinking_trace, thinking_trace_metadata
from .backend_registry import GenerationRequest, get_generation_backend
from .exemplar_selector import select_exemplars
from .length_matching import (
    LengthTarget,
    assign_target_length,
    build_length_profile,
    build_length_prompt_values,
    compute_length_bucket,
    count_chars,
    count_words,
)
from .parser import GenerationParseResult, parse_generation_output
from .prompt_loader import LoadedGenerationPrompt, load_generation_prompt


@dataclass(frozen=True, slots=True)
class SplitGenerationResult:
    target_count: int
    raw_rows: tuple[GeneratedReviewRow, ...]
    clean_rows: tuple[GeneratedReviewRow, ...]
    parse_success_count: int
    unexpected_thinking_trace_count: int
    attempt_rows: tuple[dict[str, Any], ...] = ()

    @property
    def raw_count(self) -> int:
        return len(self.raw_rows)

    @property
    def clean_count(self) -> int:
        return len(self.clean_rows)

    @property
    def parse_success_rate(self) -> float:
        if self.target_count == 0:
            return 1.0
        return self.parse_success_count / self.target_count


@dataclass(frozen=True, slots=True)
class GenerationRunResult:
    prompt: LoadedGenerationPrompt
    train: SplitGenerationResult
    test: SplitGenerationResult
    summary: dict[str, object]


@dataclass(frozen=True, slots=True)
class GenerationAttemptResult:
    attempt_number: int
    attempt_generation_seed: int
    raw_output: str
    parsed: GenerationParseResult
    parsed_metadata: dict[str, Any]
    length_metadata: dict[str, Any]
    distance_to_range: int
    attempt_row: dict[str, Any]


def run_generation_stage(context: RunContext) -> GenerationRunResult:
    config = context.config
    logger = context.logger
    artifacts = context.artifacts

    logger.info("Stage generate: verifying split artifacts")
    _ensure_split_inputs_exist(artifacts)

    exemplar_rows = load_canonical_rows(artifacts.exemplar_split, expected_split="exemplar")
    train_targets = load_canonical_rows(artifacts.train_split, expected_split="train", expected_label="human")
    test_targets = load_canonical_rows(artifacts.test_split, expected_split="test", expected_label="human")

    prompt = load_generation_prompt(config.gen_prompt_config, language=config.language)
    generation_settings = resolve_effective_generation_settings(
        prompt_generation_params=prompt.generation_params,
        fallback_temperature=config.generator_temperature,
        fallback_top_p=config.generator_top_p,
        fallback_max_new_tokens=config.generator_max_new_tokens,
    )
    backend = get_generation_backend(
        config.generator_backend,
        model_path_override=config.generator_model_path_override,
        device_preference=config.backend_device,
    )
    length_profile = None
    length_group_by = _parse_length_group_by(config.length_match_group_by)
    if config.length_match_mode == "word_count":
        length_reference_rows = _select_length_reference_rows(
            reference_split=config.length_match_reference_split,
            exemplar_rows=exemplar_rows,
            train_targets=train_targets,
            test_targets=test_targets,
        )
        length_profile = build_length_profile(
            length_reference_rows,
            group_by=length_group_by,
            reference_split=config.length_match_reference_split,
        )

    logger.info(
        "Stage generate: loaded prompt %s (%s) using backend %s",
        prompt.prompt_name,
        prompt.prompt_version,
        backend.name,
    )

    train_result = _generate_split_rows(
        artifacts=artifacts,
        prompt=prompt,
        backend=backend,
        exemplar_rows=exemplar_rows,
        target_rows=train_targets,
        split_name="train",
        seed=config.seed,
        length_match_mode=config.length_match_mode,
        length_match_seed=config.length_match_seed or config.seed,
        length_group_by=length_group_by,
        length_profile=length_profile,
        length_match_enforcement=config.length_match_enforcement,
        length_match_max_attempts=config.length_match_max_attempts,
        length_match_accept_best_on_failure=config.length_match_accept_best_on_failure,
        length_match_best_attempt_metric=config.length_match_best_attempt_metric,
        generator_backend=config.generator_backend,
        generation_settings=generation_settings,
        thinking_enabled=config.thinking_enabled,
    )
    test_result = _generate_split_rows(
        artifacts=artifacts,
        prompt=prompt,
        backend=backend,
        exemplar_rows=exemplar_rows,
        target_rows=test_targets,
        split_name="test",
        seed=config.seed,
        length_match_mode=config.length_match_mode,
        length_match_seed=config.length_match_seed or config.seed,
        length_group_by=length_group_by,
        length_profile=length_profile,
        length_match_enforcement=config.length_match_enforcement,
        length_match_max_attempts=config.length_match_max_attempts,
        length_match_accept_best_on_failure=config.length_match_accept_best_on_failure,
        length_match_best_attempt_metric=config.length_match_best_attempt_metric,
        generator_backend=config.generator_backend,
        generation_settings=generation_settings,
        thinking_enabled=config.thinking_enabled,
    )

    write_generated_csv(artifacts.generated_train_raw, train_result.raw_rows)
    write_generated_csv(artifacts.generated_train_clean, train_result.clean_rows)
    write_generated_csv(artifacts.generated_test_raw, test_result.raw_rows)
    write_generated_csv(artifacts.generated_test_clean, test_result.clean_rows)
    attempt_rows = train_result.attempt_rows + test_result.attempt_rows
    if attempt_rows:
        _write_jsonl(artifacts.generation_attempts_lenmatched, attempt_rows)

    summary = {
        "generator_backend": config.generator_backend,
        "generation_mode": backend.mode,
        "prompt_name": prompt.prompt_name,
        "prompt_version": prompt.prompt_version,
        "num_exemplars": prompt.num_exemplars,
        "train_target_count": train_result.target_count,
        "test_target_count": test_result.target_count,
        "train_raw_count": train_result.raw_count,
        "train_clean_count": train_result.clean_count,
        "test_raw_count": test_result.raw_count,
        "test_clean_count": test_result.clean_count,
        "train_parse_success_rate": train_result.parse_success_rate,
        "test_parse_success_rate": test_result.parse_success_rate,
        "thinking_enabled": config.thinking_enabled,
        "train_unexpected_thinking_trace_count": train_result.unexpected_thinking_trace_count,
        "test_unexpected_thinking_trace_count": test_result.unexpected_thinking_trace_count,
        "split_artifacts": {
            "exemplar": artifacts.exemplar_split,
            "train": artifacts.train_split,
            "test": artifacts.test_split,
        },
        "prompt_config_path": prompt.source_path,
        "generation_artifacts": {
            "train_raw": artifacts.generated_train_raw,
            "train_clean": artifacts.generated_train_clean,
            "test_raw": artifacts.generated_test_raw,
            "test_clean": artifacts.generated_test_clean,
        },
        "prompt_generation_params": prompt.generation_params,
    }
    if config.length_match_mode != "none":
        summary["length_matching"] = {
            "length_match_mode": config.length_match_mode,
            "length_match_reference_split": config.length_match_reference_split,
            "length_match_group_by": list(length_group_by),
            "length_match_enforcement": config.length_match_enforcement,
            "length_match_max_attempts": config.length_match_max_attempts,
            "length_match_accept_best_on_failure": config.length_match_accept_best_on_failure,
            "length_match_best_attempt_metric": config.length_match_best_attempt_metric,
            "attempt_log_path": artifacts.generation_attempts_lenmatched if attempt_rows else None,
        }
    context.write_yaml_file(artifacts.generation_summary, summary)
    logger.info(
        "Stage generate: wrote %d train rows and %d test rows",
        train_result.raw_count,
        test_result.raw_count,
    )

    return GenerationRunResult(prompt=prompt, train=train_result, test=test_result, summary=summary)


def _ensure_split_inputs_exist(artifacts: ArtifactPaths) -> None:
    required_paths = (artifacts.exemplar_split, artifacts.train_split, artifacts.test_split, artifacts.split_summary)
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing split artifacts required for generation: " + ", ".join(str(path) for path in missing))


def _generate_split_rows(
    *,
    artifacts: ArtifactPaths,
    prompt: LoadedGenerationPrompt,
    backend,
    exemplar_rows,
    target_rows,
    split_name: str,
    seed: int,
    length_match_mode: str,
    length_match_seed: int,
    length_group_by: tuple[str, ...],
    length_profile: dict[str, Any] | None,
    length_match_enforcement: str,
    length_match_max_attempts: int,
    length_match_accept_best_on_failure: bool,
    length_match_best_attempt_metric: str,
    generator_backend: str,
    generation_settings: EffectiveGenerationSettings,
    thinking_enabled: bool,
) -> SplitGenerationResult:
    raw_rows: list[GeneratedReviewRow] = []
    clean_rows: list[GeneratedReviewRow] = []
    attempt_rows: list[dict[str, Any]] = []
    parse_success_count = 0
    unexpected_thinking_trace_count = 0

    for target_row in target_rows:
        length_target = None
        request_seed = seed
        if length_match_mode == "word_count":
            if length_profile is None:
                raise ValueError("length_match_mode=word_count requires a length profile")
            length_target = assign_target_length(
                target_row,
                length_profile,
                seed=length_match_seed,
                split_name=split_name,
                group_by=length_group_by,
                length_match_mode=length_match_mode,
            )
            request_seed = length_target.row_generation_seed
        selection = select_exemplars(exemplar_rows, target_row, prompt, global_seed=seed)
        selected_exemplar_summary = [
            _build_exemplar_prompt_values(prompt, row)
            for row in selection.exemplar_rows
        ]
        messages = prompt.render_messages(
            target_values=_build_row_prompt_values(target_row, length_target=length_target),
            selected_exemplars=selected_exemplar_summary,
            target_split=split_name,
            target_review_id=target_row.review_id,
            source_human_review_id=target_row.review_id,
        )
        final_length_metadata: dict[str, Any] | None = None
        final_generation_attempt = 1
        if length_target is not None and length_match_enforcement == "resample":
            attempt_result, row_attempts, final_length_metadata = _generate_with_length_resampling(
                prompt=prompt,
                backend=backend,
                target_row=target_row,
                selected_exemplar_ids=selection.exemplar_review_ids,
                messages=messages,
                split_name=split_name,
                generator_backend=generator_backend,
                generation_settings=generation_settings,
                thinking_enabled=thinking_enabled,
                length_target=length_target,
                max_attempts=length_match_max_attempts,
                accept_best_on_failure=length_match_accept_best_on_failure,
                best_attempt_metric=length_match_best_attempt_metric,
            )
            attempt_rows.extend(row_attempts)
            raw_output = attempt_result.raw_output
            parsed = attempt_result.parsed
            parsed_metadata = attempt_result.parsed_metadata
            final_generation_attempt = attempt_result.attempt_number
        else:
            request = _build_generation_request(
                prompt=prompt,
                target_row=target_row,
                selected_exemplar_ids=selection.exemplar_review_ids,
                messages=messages,
                generation_attempt=1,
                generator_backend=generator_backend,
                seed=request_seed,
                generation_settings=generation_settings,
                thinking_enabled=thinking_enabled,
            )
            raw_output = backend.generate(request)
            parsed = _parse_generation_response(
                raw_output=raw_output,
                prompt=prompt,
                thinking_enabled=thinking_enabled,
            )
            parsed_metadata = json.loads(parsed.metadata_json)
        if parsed.parsed_ok:
            parse_success_count += 1

        if bool(parsed_metadata.get("unexpected_thinking_trace")):
            unexpected_thinking_trace_count += 1

        raw_row, clean_row = _build_generated_rows(
            prompt=prompt,
            target_row=target_row,
            split_name=split_name,
            generator_backend=generator_backend,
            raw_output=raw_output,
            parsed=parsed,
            parsed_metadata=parsed_metadata,
            selected_exemplar_ids=selection.exemplar_review_ids,
            length_target=length_target,
            length_match_final_metadata=final_length_metadata,
            generation_attempt=final_generation_attempt,
        )
        raw_rows.append(raw_row)
        clean_rows.append(clean_row)

    return SplitGenerationResult(
        target_count=len(target_rows),
        raw_rows=tuple(raw_rows),
        clean_rows=tuple(clean_rows),
        parse_success_count=parse_success_count,
        unexpected_thinking_trace_count=unexpected_thinking_trace_count,
        attempt_rows=tuple(attempt_rows),
    )


def _example_score(prompt: LoadedGenerationPrompt, row) -> int:
    sentiment = (row.sentiment or "").casefold()
    if sentiment in {"pos", "positive"}:
        lo = prompt.fewshot.pos_score_min or 7
        hi = prompt.fewshot.pos_score_max or 10
    elif sentiment in {"neg", "negative"}:
        lo = prompt.fewshot.neg_score_min or 1
        hi = prompt.fewshot.neg_score_max or 6
    else:
        lo, hi = 4, 7

    digest = hashlib.sha256(f"{prompt.prompt_version}:{row.review_id}:{row.text}".encode("utf-8")).hexdigest()
    span = hi - lo + 1
    return lo + int(digest[:8], 16) % span


def _build_row_prompt_values(row, *, length_target: LengthTarget | None = None) -> dict[str, Any]:
    values = {
        "review_id": row.review_id,
        "source_human_review_id": row.review_id,
        "text": row.text,
        "review_text": row.text,
        "label": row.label,
        "split": row.split,
        "language": row.language,
        "domain": row.domain,
        "sentiment": row.sentiment,
        "source": row.source,
    }
    values.update(parse_metadata_json(row.metadata_json, context=f"review_id={row.review_id}"))
    if length_target is not None:
        values.update(build_length_prompt_values(length_target))
    return values


def _build_exemplar_prompt_values(prompt: LoadedGenerationPrompt, row) -> dict[str, Any]:
    values = _build_row_prompt_values(row)
    values["score"] = _example_score(prompt, row)
    return values


def _parse_generation_response(
    *,
    raw_output: str,
    prompt: LoadedGenerationPrompt,
    thinking_enabled: bool,
) -> GenerationParseResult:
    inspection = inspect_thinking_trace(raw_output, thinking_enabled=thinking_enabled)
    if prompt.output_format != "json":
        parsed = parse_generation_output(
            inspection.stripped_text,
            output_format=prompt.output_format,
            review_field=prompt.review_field,
        )
        metadata = json.loads(parsed.metadata_json)
        metadata.update(thinking_trace_metadata(inspection))
        return GenerationParseResult(
            text=parsed.text,
            parsed_ok=parsed.parsed_ok,
            metadata_json=json.dumps(metadata, ensure_ascii=False, sort_keys=True),
        )

    try:
        extracted = extract_json_object(inspection.stripped_text)
    except ValueError as exc:
        return GenerationParseResult(
            text="",
            parsed_ok=False,
            metadata_json=json.dumps(
                {
                    "output_format": prompt.output_format,
                    "review_field": prompt.review_field,
                    "score_field": prompt.score_field,
                    "raw_length": len(raw_output),
                    "parsed_as_json": False,
                    "json_error": str(exc),
                    **thinking_trace_metadata(inspection),
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
        )

    parsed = parse_generation_output(
        extracted.json_text,
        output_format=prompt.output_format,
        review_field=prompt.review_field,
    )
    metadata = json.loads(parsed.metadata_json)
    metadata["score_field"] = prompt.score_field
    metadata.update(thinking_trace_metadata(inspection))
    metadata["json_extraction"] = {
        "think_blocks_removed": inspection.think_block_count,
        "prefix_before_json": extracted.prefix_text,
        "json_text_length": len(extracted.json_text),
    }
    if prompt.score_field in extracted.payload:
        metadata["parsed_score"] = extracted.payload[prompt.score_field]

    return GenerationParseResult(
        text=parsed.text if parsed.parsed_ok else "",
        parsed_ok=parsed.parsed_ok,
        metadata_json=json.dumps(metadata, ensure_ascii=False, sort_keys=True),
    )


def _build_generation_request(
    *,
    prompt: LoadedGenerationPrompt,
    target_row,
    selected_exemplar_ids: tuple[str, ...],
    messages,
    generation_attempt: int,
    generator_backend: str,
    seed: int,
    generation_settings: EffectiveGenerationSettings,
    thinking_enabled: bool,
) -> GenerationRequest:
    return GenerationRequest(
        prompt_name=prompt.prompt_name,
        prompt_version=prompt.prompt_version,
        review_field=prompt.review_field,
        score_field=prompt.score_field,
        messages=messages,
        target_row=target_row,
        selected_exemplar_ids=selected_exemplar_ids,
        generation_attempt=generation_attempt,
        generator_backend=generator_backend,
        seed=seed,
        temperature=generation_settings.temperature,
        top_p=generation_settings.top_p,
        max_new_tokens=generation_settings.max_new_tokens,
        thinking_enabled=thinking_enabled,
        structured_output=prompt.output_format == "json",
        extra_generation_params=dict(generation_settings.extra_generation_params),
    )


def _generate_with_length_resampling(
    *,
    prompt: LoadedGenerationPrompt,
    backend,
    target_row,
    selected_exemplar_ids: tuple[str, ...],
    messages,
    split_name: str,
    generator_backend: str,
    generation_settings: EffectiveGenerationSettings,
    thinking_enabled: bool,
    length_target: LengthTarget,
    max_attempts: int,
    accept_best_on_failure: bool,
    best_attempt_metric: str,
) -> tuple[GenerationAttemptResult, tuple[dict[str, Any], ...], dict[str, Any]]:
    if best_attempt_metric != "absolute_distance_to_range":
        raise ValueError(f"unsupported length_match_best_attempt_metric: {best_attempt_metric}")
    attempts: list[GenerationAttemptResult] = []
    max_attempts = max(1, int(max_attempts))
    for attempt_number in range(1, max_attempts + 1):
        attempt_generation_seed = _attempt_generation_seed(length_target.row_generation_seed, attempt_number)
        attempt = _run_generation_attempt(
            prompt=prompt,
            backend=backend,
            target_row=target_row,
            selected_exemplar_ids=selected_exemplar_ids,
            messages=messages,
            split_name=split_name,
            generator_backend=generator_backend,
            generation_settings=generation_settings,
            thinking_enabled=thinking_enabled,
            length_target=length_target,
            attempt_number=attempt_number,
            attempt_generation_seed=attempt_generation_seed,
        )
        attempts.append(attempt)
        if attempt.parsed.parsed_ok and bool(attempt.length_metadata["length_within_target_range"]):
            return _finalize_attempt_selection(
                attempts,
                selected_attempt=attempt,
                final_status="accepted_in_range",
                accepted_by_length_match=True,
                accept_best_on_failure=accept_best_on_failure,
            )

    parsed_attempts = [attempt for attempt in attempts if attempt.parsed.parsed_ok]
    if parsed_attempts:
        selected = min(parsed_attempts, key=lambda attempt: (attempt.distance_to_range, attempt.attempt_number))
        return _finalize_attempt_selection(
            attempts,
            selected_attempt=selected,
            final_status="accepted_best_out_of_range",
            accepted_by_length_match=False,
            accept_best_on_failure=accept_best_on_failure,
        )

    selected = attempts[-1]
    return _finalize_attempt_selection(
        attempts,
        selected_attempt=selected,
        final_status="no_parsed_attempt",
        accepted_by_length_match=False,
        accept_best_on_failure=accept_best_on_failure,
    )


def _run_generation_attempt(
    *,
    prompt: LoadedGenerationPrompt,
    backend,
    target_row,
    selected_exemplar_ids: tuple[str, ...],
    messages,
    split_name: str,
    generator_backend: str,
    generation_settings: EffectiveGenerationSettings,
    thinking_enabled: bool,
    length_target: LengthTarget,
    attempt_number: int,
    attempt_generation_seed: int,
) -> GenerationAttemptResult:
    request = _build_generation_request(
        prompt=prompt,
        target_row=target_row,
        selected_exemplar_ids=selected_exemplar_ids,
        messages=messages,
        generation_attempt=attempt_number,
        generator_backend=generator_backend,
        seed=attempt_generation_seed,
        generation_settings=generation_settings,
        thinking_enabled=thinking_enabled,
    )
    raw_output = backend.generate(request)
    parsed = _parse_generation_response(
        raw_output=raw_output,
        prompt=prompt,
        thinking_enabled=thinking_enabled,
    )
    parsed_metadata = json.loads(parsed.metadata_json)
    generated_text = parsed.text if parsed.parsed_ok else ""
    length_metadata = _build_length_metadata(length_target, generated_text=generated_text)
    distance = _distance_to_target_range(
        int(length_metadata["actual_word_count"]),
        length_target.target_word_count_min,
        length_target.target_word_count_max,
    )
    rejection_reason = None
    if not parsed.parsed_ok:
        rejection_reason = "parse_failure"
    elif not bool(length_metadata["length_within_target_range"]):
        rejection_reason = "out_of_range"
    attempt_row = {
        "review_id": f"gen_{split_name}_{_safe_identifier(target_row.review_id)}",
        "source_human_review_id": target_row.review_id,
        "split": split_name,
        "attempt_number": attempt_number,
        "row_generation_seed": length_target.row_generation_seed,
        "attempt_generation_seed": attempt_generation_seed,
        "target_word_count": length_target.target_word_count,
        "target_word_count_min": length_target.target_word_count_min,
        "target_word_count_max": length_target.target_word_count_max,
        "actual_word_count": length_metadata["actual_word_count"],
        "actual_char_count": length_metadata["actual_char_count"],
        "actual_length_bucket": length_metadata["actual_length_bucket"],
        "length_within_target_range": length_metadata["length_within_target_range"],
        "parsed_ok": parsed.parsed_ok,
        "accepted_final": False,
        "rejection_reason": rejection_reason,
        "distance_to_range": distance,
        "prompt_name": prompt.prompt_name,
        "prompt_version": prompt.prompt_version,
        "generator_backend": generator_backend,
        "raw_output": raw_output,
    }
    return GenerationAttemptResult(
        attempt_number=attempt_number,
        attempt_generation_seed=attempt_generation_seed,
        raw_output=raw_output,
        parsed=parsed,
        parsed_metadata=parsed_metadata,
        length_metadata=length_metadata,
        distance_to_range=distance,
        attempt_row=attempt_row,
    )


def _finalize_attempt_selection(
    attempts: list[GenerationAttemptResult],
    *,
    selected_attempt: GenerationAttemptResult,
    final_status: str,
    accepted_by_length_match: bool,
    accept_best_on_failure: bool,
) -> tuple[GenerationAttemptResult, tuple[dict[str, Any], ...], dict[str, Any]]:
    attempt_rows: list[dict[str, Any]] = []
    for attempt in attempts:
        row = dict(attempt.attempt_row)
        if attempt.attempt_number == selected_attempt.attempt_number:
            row["accepted_final"] = True
            row["rejection_reason"] = None if accepted_by_length_match else final_status
        attempt_rows.append(row)
    final_metadata = {
        "length_match_attempt_count": len(attempts),
        "accepted_by_length_match": accepted_by_length_match,
        "length_match_final_status": final_status,
        "length_match_distance_to_range": selected_attempt.distance_to_range,
        "final_attempt_number": selected_attempt.attempt_number,
        "row_generation_seed": selected_attempt.length_metadata["row_generation_seed"],
        "final_attempt_generation_seed": selected_attempt.attempt_generation_seed,
        "attempt_generation_seeds": [attempt.attempt_generation_seed for attempt in attempts],
        "length_match_accept_best_on_failure": accept_best_on_failure,
    }
    return selected_attempt, tuple(attempt_rows), final_metadata


def _build_generated_rows(
    *,
    prompt: LoadedGenerationPrompt,
    target_row,
    split_name: str,
    generator_backend: str,
    raw_output: str,
    parsed,
    parsed_metadata: dict[str, Any],
    selected_exemplar_ids: tuple[str, ...],
    length_target: LengthTarget | None = None,
    length_match_final_metadata: dict[str, Any] | None = None,
    generation_attempt: int = 1,
) -> tuple[GeneratedReviewRow, GeneratedReviewRow]:
    metadata = {
        "target_review_id": target_row.review_id,
        "source_human_review_id": target_row.review_id,
        "split": split_name,
        "selected_exemplar_review_ids": list(selected_exemplar_ids),
        "selected_exemplar_count": len(selected_exemplar_ids),
        "parsed_ok": parsed.parsed_ok,
        "parser_metadata": parsed_metadata,
        "prompt_language": prompt.language,
    }
    if length_target is not None:
        metadata.update(_build_length_metadata(length_target, generated_text=parsed.text if parsed.parsed_ok else ""))
    if length_match_final_metadata is not None:
        metadata.update(length_match_final_metadata)
    review_id = f"gen_{split_name}_{_safe_identifier(target_row.review_id)}"
    base_row = {
        "review_id": review_id,
        "source_human_review_id": target_row.review_id,
        "label": "generated",
        "split": split_name,
        "language": target_row.language,
        "domain": target_row.domain,
        "sentiment": target_row.sentiment,
        "source": generator_backend,
        "generator_backend": generator_backend,
        "prompt_name": prompt.prompt_name,
        "prompt_version": prompt.prompt_version,
        "generation_attempt": generation_attempt,
        "raw_output": raw_output,
        "parsed_ok": parsed.parsed_ok,
        "metadata_json": json.dumps(metadata, ensure_ascii=False, sort_keys=True),
    }
    raw_row = GeneratedReviewRow(
        text=raw_output.strip(),
        **base_row,
    )
    clean_row = GeneratedReviewRow(
        text=parsed.text if parsed.parsed_ok else "",
        **base_row,
    )
    return raw_row, clean_row


def _select_length_reference_rows(
    *,
    reference_split: str,
    exemplar_rows,
    train_targets,
    test_targets,
):
    if reference_split == "train":
        return tuple(train_targets)
    if reference_split == "test":
        return tuple(test_targets)
    if reference_split == "all_human":
        return tuple(exemplar_rows) + tuple(train_targets) + tuple(test_targets)
    raise ValueError(f"unsupported length_match_reference_split: {reference_split}")


def _parse_length_group_by(raw_group_by: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(raw_group_by, str):
        fields = tuple(field.strip() for field in raw_group_by.split(",") if field.strip())
    else:
        fields = tuple(str(field).strip() for field in raw_group_by if str(field).strip())
    return fields or ("language", "sentiment")


def _build_length_metadata(length_target: LengthTarget, *, generated_text: object) -> dict[str, Any]:
    actual_word_count = count_words(generated_text)
    target_min = length_target.target_word_count_min
    target_max = length_target.target_word_count_max
    return {
        "target_word_count": length_target.target_word_count,
        "target_word_count_min": target_min,
        "target_word_count_max": target_max,
        "target_char_count": length_target.target_char_count,
        "target_length_bucket": length_target.target_length_bucket,
        "length_match_mode": length_target.length_match_mode,
        "length_match_reference_split": length_target.length_match_reference_split,
        "length_match_profile_key": length_target.length_match_profile_key,
        "source_distribution_group": length_target.source_distribution_group,
        "actual_word_count": actual_word_count,
        "actual_char_count": count_chars(generated_text),
        "actual_length_bucket": compute_length_bucket(actual_word_count),
        "length_within_target_range": target_min <= actual_word_count <= target_max,
        "row_generation_seed": length_target.row_generation_seed,
    }


def _distance_to_target_range(actual_word_count: int, target_min: int, target_max: int) -> int:
    if actual_word_count < target_min:
        return target_min - actual_word_count
    if actual_word_count > target_max:
        return actual_word_count - target_max
    return 0


def _attempt_generation_seed(row_generation_seed: int, attempt_number: int) -> int:
    if attempt_number == 1:
        return int(row_generation_seed)
    payload = f"{row_generation_seed}:length-match-attempt:{attempt_number}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


def _write_jsonl(path, rows: tuple[dict[str, Any], ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _safe_identifier(value: str) -> str:
    safe = []
    for char in value:
        if char.isalnum() or char in {"-", "_", "."}:
            safe.append(char)
        else:
            safe.append("_")
    return "".join(safe)
