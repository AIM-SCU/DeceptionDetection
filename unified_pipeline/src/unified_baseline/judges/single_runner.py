from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..data.preprocess import normalize_optional_string, normalize_token
from ..data.schema import EvalInputReviewRow, load_eval_input_review_rows
from ..run_context import RunContext
from ..runtime.json_extraction import extract_json_object
from ..runtime.local_generation import resolve_effective_generation_settings
from ..runtime.thinking_policy import inspect_thinking_trace
from .backend_registry import SingleJudgeRequest, get_judge_backend
from .metrics import JUDGE_ID_TO_LABEL, JUDGE_LABEL_TO_ID, compute_single_judge_metrics
from .prompt_loader import LoadedSingleJudgePrompt, load_single_judge_prompt

SINGLE_JUDGE_PREDICTION_COLUMNS: tuple[str, ...] = (
    "review_id",
    "text",
    "label",
    "label_id",
    "prob_generated",
    "prob_human",
    "pred_label",
    "pred_label_id",
    "parse_success",
    "parse_error",
    "raw_output",
    "confidence",
    "rationale",
    "judge_backend",
    "judge_prompt_name",
    "judge_prompt_version",
    "split",
    "language",
    "domain",
    "sentiment",
    "source",
    "source_human_review_id",
    "generator_backend",
    "generation_prompt_name",
    "generation_prompt_version",
)


@dataclass(frozen=True, slots=True)
class ParsedJudgeOutput:
    parse_success: bool
    prob_generated: float | None
    prob_human: float | None
    pred_label: str | None
    pred_label_id: int | None
    confidence: float | None
    rationale: str | None
    parse_error: str | None
    thinking_enabled: bool
    thinking_trace_stripped: bool
    unexpected_thinking_trace: bool
    debug_note: str | None


@dataclass(frozen=True, slots=True)
class SingleJudgePredictionRow:
    review_id: str
    text: str
    label: str
    label_id: int
    prob_generated: float | None
    prob_human: float | None
    pred_label: str | None
    pred_label_id: int | None
    parse_success: bool
    parse_error: str | None
    raw_output: str
    confidence: float | None
    rationale: str | None
    judge_backend: str
    judge_prompt_name: str
    judge_prompt_version: str
    split: str
    language: str
    domain: str
    sentiment: str | None
    source: str | None
    source_human_review_id: str | None
    generator_backend: str | None
    generation_prompt_name: str | None
    generation_prompt_version: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "review_id": self.review_id,
            "text": self.text,
            "label": self.label,
            "label_id": self.label_id,
            "prob_generated": self.prob_generated,
            "prob_human": self.prob_human,
            "pred_label": self.pred_label,
            "pred_label_id": self.pred_label_id,
            "parse_success": "true" if self.parse_success else "false",
            "parse_error": self.parse_error,
            "raw_output": self.raw_output,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "judge_backend": self.judge_backend,
            "judge_prompt_name": self.judge_prompt_name,
            "judge_prompt_version": self.judge_prompt_version,
            "split": self.split,
            "language": self.language,
            "domain": self.domain,
            "sentiment": self.sentiment,
            "source": self.source,
            "source_human_review_id": self.source_human_review_id,
            "generator_backend": self.generator_backend,
            "generation_prompt_name": self.generation_prompt_name,
            "generation_prompt_version": self.generation_prompt_version,
        }


@dataclass(frozen=True, slots=True)
class SingleJudgeRunResult:
    predictions: tuple[SingleJudgePredictionRow, ...]
    metrics: dict[str, Any]


def run_single_judge_stage(context: RunContext) -> SingleJudgeRunResult:
    artifacts = context.artifacts
    _ensure_single_judge_inputs_exist(artifacts.single_judge_test)

    rows = load_eval_input_review_rows(
        artifacts.single_judge_test,
        expected_split="test",
        expected_labels=tuple(JUDGE_LABEL_TO_ID),
    )
    prompt = load_single_judge_prompt(
        context.config.single_judge_prompt_config,
        language=context.config.language,
    )
    generation_settings = resolve_effective_generation_settings(
        prompt_generation_params=prompt.generation_params,
        fallback_temperature=context.config.judge_temperature,
        fallback_top_p=context.config.judge_top_p,
        fallback_max_new_tokens=context.config.judge_max_new_tokens,
    )
    backend = get_judge_backend(
        context.config.single_judge_backend,
        model_path_override=context.config.single_judge_model_path_override,
        device_preference=context.config.backend_device,
    )

    context.logger.info(
        "Stage single_judge: running %d rows with backend=%s prompt=%s",
        len(rows),
        backend.name,
        prompt.prompt_version,
    )
    context.logger.info(
        "[single_judge_thinking_debug] backend=%s thinking_enabled=%s structured_output=%s",
        backend.name,
        context.config.thinking_enabled,
        prompt.output_format == "json",
    )

    predictions: list[SingleJudgePredictionRow] = []
    thinking_trace_stripped_count = 0
    unexpected_thinking_trace_count = 0
    raw_output_sample_logged = False
    raw_think_logged = False
    for row in rows:
        messages = _build_prompt_messages(prompt, row)
        request = SingleJudgeRequest(
            prompt=prompt,
            messages=messages,
            row=row,
            judge_backend=context.config.single_judge_backend,
            seed=context.config.seed,
            temperature=generation_settings.temperature,
            top_p=generation_settings.top_p,
            max_new_tokens=generation_settings.max_new_tokens,
            thinking_enabled=context.config.thinking_enabled,
            structured_output=prompt.output_format == "json",
            extra_generation_params=dict(generation_settings.extra_generation_params),
        )
        raw_output = backend.judge(request)
        raw_contains_think = "<think>" in raw_output
        if not raw_output_sample_logged:
            raw_output_sample_logged = True
            raw_think_logged = raw_contains_think
            context.logger.info(
                "[single_judge_thinking_debug] review_id=%s raw_contains_think=%s raw_output_preview=%r",
                row.review_id,
                raw_contains_think,
                _preview_text(raw_output),
            )
        elif raw_contains_think and not raw_think_logged:
            raw_think_logged = True
            context.logger.info(
                "[single_judge_thinking_debug] review_id=%s raw_contains_think=%s raw_output_preview=%r",
                row.review_id,
                raw_contains_think,
                _preview_text(raw_output),
            )
        parsed = parse_single_judge_output(
            raw_output,
            prompt=prompt,
            thinking_enabled=context.config.thinking_enabled,
        )
        if parsed.thinking_trace_stripped:
            thinking_trace_stripped_count += 1
        if parsed.unexpected_thinking_trace:
            unexpected_thinking_trace_count += 1
        predictions.append(
            _build_prediction_row(
                row=row,
                parsed=parsed,
                raw_output=raw_output,
                judge_backend=backend.name,
                prompt=prompt,
            )
        )

    metrics = compute_single_judge_metrics(
        [prediction.label_id for prediction in predictions],
        [prediction.prob_generated for prediction in predictions],
        threshold=prompt.default_threshold,
    )
    metrics["thinking_enabled"] = context.config.thinking_enabled
    metrics["thinking_trace_stripped_count"] = thinking_trace_stripped_count
    metrics["unexpected_thinking_trace_count"] = unexpected_thinking_trace_count

    _write_predictions_csv(artifacts.single_judge_predictions, predictions)
    context.write_yaml_file(artifacts.single_judge_metrics, metrics)
    context.logger.info(
        "Stage single_judge: wrote predictions to %s and metrics to %s",
        artifacts.single_judge_predictions,
        artifacts.single_judge_metrics,
    )
    return SingleJudgeRunResult(predictions=tuple(predictions), metrics=metrics)


def parse_single_judge_output(
    raw_output: str,
    *,
    prompt: LoadedSingleJudgePrompt,
    thinking_enabled: bool = False,
) -> ParsedJudgeOutput:
    inspection = inspect_thinking_trace(raw_output, thinking_enabled=thinking_enabled)
    try:
        payload = _parse_json_object(inspection.stripped_text)
    except ValueError as exc:
        return ParsedJudgeOutput(
            parse_success=False,
            prob_generated=None,
            prob_human=None,
            pred_label=None,
            pred_label_id=None,
            confidence=None,
            rationale=None,
            parse_error=_annotate_parse_error(str(exc), inspection.debug_note),
            thinking_enabled=inspection.thinking_enabled,
            thinking_trace_stripped=inspection.thinking_trace_stripped,
            unexpected_thinking_trace=inspection.unexpected_thinking_trace,
            debug_note=inspection.debug_note,
        )

    raw_probability = payload.get(prompt.probability_field_name)
    if raw_probability is None:
        return ParsedJudgeOutput(
            parse_success=False,
            prob_generated=None,
            prob_human=None,
            pred_label=None,
            pred_label_id=None,
            confidence=None,
            rationale=None,
            parse_error=_annotate_parse_error(
                f"missing probability field {prompt.probability_field_name!r} in judge output",
                inspection.debug_note,
            ),
            thinking_enabled=inspection.thinking_enabled,
            thinking_trace_stripped=inspection.thinking_trace_stripped,
            unexpected_thinking_trace=inspection.unexpected_thinking_trace,
            debug_note=inspection.debug_note,
        )

    try:
        prob_generated = _coerce_probability(raw_probability, context=prompt.probability_field_name)
    except ValueError as exc:
        return ParsedJudgeOutput(
            parse_success=False,
            prob_generated=None,
            prob_human=None,
            pred_label=None,
            pred_label_id=None,
            confidence=None,
            rationale=None,
            parse_error=_annotate_parse_error(str(exc), inspection.debug_note),
            thinking_enabled=inspection.thinking_enabled,
            thinking_trace_stripped=inspection.thinking_trace_stripped,
            unexpected_thinking_trace=inspection.unexpected_thinking_trace,
            debug_note=inspection.debug_note,
        )

    pred_label_id = (
        JUDGE_LABEL_TO_ID["generated"]
        if prob_generated >= prompt.default_threshold
        else JUDGE_LABEL_TO_ID["human"]
    )
    confidence = _coerce_optional_probability(payload.get(prompt.confidence_field_name), context="confidence")
    rationale = normalize_optional_string(payload.get(prompt.rationale_field_name))

    return ParsedJudgeOutput(
        parse_success=True,
        prob_generated=prob_generated,
        prob_human=round(1.0 - prob_generated, 6),
        pred_label=JUDGE_ID_TO_LABEL[pred_label_id],
        pred_label_id=pred_label_id,
        confidence=confidence,
        rationale=rationale,
        parse_error=None,
        thinking_enabled=inspection.thinking_enabled,
        thinking_trace_stripped=inspection.thinking_trace_stripped,
        unexpected_thinking_trace=inspection.unexpected_thinking_trace,
        debug_note=inspection.debug_note,
    )


def _ensure_single_judge_inputs_exist(single_judge_test_path: Path) -> None:
    if not single_judge_test_path.exists():
        raise FileNotFoundError(f"missing single-judge eval-input artifact: {single_judge_test_path}")


def _build_prompt_messages(prompt: LoadedSingleJudgePrompt, row: EvalInputReviewRow):
    return prompt.render_messages(row_values=_build_prompt_values(row))


def _build_prompt_values(row: EvalInputReviewRow) -> dict[str, Any]:
    return {
        "review_id": row.review_id,
        "review_text": row.text,
        "text": row.text,
        "label": row.label,
        "split": row.split,
        "language": row.language,
        "domain": row.domain,
        "sentiment": row.sentiment,
        "source": row.source,
        "source_human_review_id": row.source_human_review_id,
        "generator_backend": row.generator_backend,
        "prompt_name": row.prompt_name,
        "prompt_version": row.prompt_version,
    }


def _build_prediction_row(
    *,
    row: EvalInputReviewRow,
    parsed: ParsedJudgeOutput,
    raw_output: str,
    judge_backend: str,
    prompt: LoadedSingleJudgePrompt,
) -> SingleJudgePredictionRow:
    label_id = _label_to_id(row.label)
    return SingleJudgePredictionRow(
        review_id=row.review_id,
        text=row.text,
        label=row.label,
        label_id=label_id,
        prob_generated=parsed.prob_generated,
        prob_human=parsed.prob_human,
        pred_label=parsed.pred_label,
        pred_label_id=parsed.pred_label_id,
        parse_success=parsed.parse_success,
        parse_error=parsed.parse_error,
        raw_output=raw_output,
        confidence=parsed.confidence,
        rationale=parsed.rationale,
        judge_backend=judge_backend,
        judge_prompt_name=prompt.prompt_name,
        judge_prompt_version=prompt.prompt_version,
        split=row.split,
        language=row.language,
        domain=row.domain,
        sentiment=row.sentiment,
        source=row.source,
        source_human_review_id=row.source_human_review_id,
        generator_backend=row.generator_backend,
        generation_prompt_name=row.prompt_name,
        generation_prompt_version=row.prompt_version,
    )


def _label_to_id(label: str) -> int:
    normalized = normalize_token(label)
    if normalized not in JUDGE_LABEL_TO_ID:
        available = ", ".join(sorted(JUDGE_LABEL_TO_ID))
        raise ValueError(f"unsupported single-judge label {label!r}; available labels: {available}")
    return JUDGE_LABEL_TO_ID[normalized]


def _parse_json_object(raw_output: str) -> dict[str, Any]:
    return extract_json_object(raw_output).payload


def _coerce_probability(value: Any, *, context: str) -> float:
    try:
        probability = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be numeric; found {value!r}") from exc
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"{context} must be between 0 and 1; found {value!r}")
    return round(probability, 6)


def _coerce_optional_probability(value: Any, *, context: str) -> float | None:
    if value is None:
        return None
    try:
        return _coerce_probability(value, context=context)
    except ValueError:
        return None


def _write_predictions_csv(path: Path, predictions: list[SingleJudgePredictionRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SINGLE_JUDGE_PREDICTION_COLUMNS))
        writer.writeheader()
        for prediction in predictions:
            writer.writerow(prediction.to_dict())


def _preview_text(text: str, *, limit: int = 180) -> str:
    compact = " ".join(text.strip().split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _annotate_parse_error(parse_error: str, debug_note: str | None) -> str:
    if debug_note is None:
        return parse_error
    return f"{debug_note}; {parse_error}"
