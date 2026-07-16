from __future__ import annotations

import csv
import json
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
    "attempt_count",
)
SINGLE_JUDGE_MAX_ATTEMPTS = 3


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
    attempt_count: int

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
            "attempt_count": self.attempt_count,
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

    predictions = _load_existing_predictions(artifacts.single_judge_predictions)
    completed_ids = {prediction.review_id for prediction in predictions}
    duplicate_completed_count = len(predictions) - len(completed_ids)
    if duplicate_completed_count:
        raise ValueError(f"single_judge checkpoint contains {duplicate_completed_count} duplicate prediction rows")
    input_ids = {row.review_id for row in rows}
    stale_ids = sorted(completed_ids - input_ids)
    if stale_ids:
        raise ValueError(
            "single_judge checkpoint contains review IDs not present in the current input: "
            + ", ".join(stale_ids[:10])
        )
    mismatched_lineage = [
        prediction.review_id
        for prediction in predictions
        if prediction.judge_backend != backend.name
        or prediction.judge_prompt_name != prompt.prompt_name
        or prediction.judge_prompt_version != prompt.prompt_version
    ]
    if mismatched_lineage:
        raise ValueError(
            "single_judge checkpoint lineage does not match current backend/prompt for IDs: "
            + ", ".join(mismatched_lineage[:10])
        )
    if completed_ids:
        context.logger.info(
            "Stage single_judge: resuming from %d checkpointed predictions; %d rows remain",
            len(completed_ids),
            len(rows) - len(completed_ids),
        )
    thinking_trace_stripped_count = 0
    unexpected_thinking_trace_count = 0
    raw_output_sample_logged = False
    raw_think_logged = False
    for row in rows:
        if row.review_id in completed_ids:
            continue
        messages = _build_prompt_messages(prompt, row)
        raw_output = ""
        parsed: ParsedJudgeOutput | None = None
        attempt_count = 0
        for attempt_count in range(1, SINGLE_JUDGE_MAX_ATTEMPTS + 1):
            request = SingleJudgeRequest(
                prompt=prompt,
                messages=messages,
                row=row,
                judge_backend=context.config.single_judge_backend,
                seed=context.config.seed + attempt_count - 1,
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
            if parsed.parse_success:
                break
            context.logger.warning(
                "Stage single_judge: parse failed for review_id=%s attempt=%d/%d: %s",
                row.review_id,
                attempt_count,
                SINGLE_JUDGE_MAX_ATTEMPTS,
                parsed.parse_error,
            )
        if parsed is None:
            raise RuntimeError(f"single_judge produced no attempts for review_id={row.review_id}")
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
                attempt_count=attempt_count,
            )
        )
        _write_predictions_csv(artifacts.single_judge_predictions, predictions)
        _write_single_judge_checkpoint(
            artifacts.single_judge_dir / "checkpoint.json",
            rows=rows,
            predictions=predictions,
            judge_backend=backend.name,
            prompt=prompt,
        )

    missing_prediction_ids = [row.review_id for row in rows if row.review_id not in {p.review_id for p in predictions}]
    if missing_prediction_ids:
        raise RuntimeError(
            "single_judge ended with missing predictions: " + ", ".join(missing_prediction_ids[:10])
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
    _write_single_judge_checkpoint(
        artifacts.single_judge_dir / "checkpoint.json",
        rows=rows,
        predictions=predictions,
        judge_backend=backend.name,
        prompt=prompt,
        complete=True,
    )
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
    attempt_count: int = 1,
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
        attempt_count=attempt_count,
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


def _load_existing_predictions(path: Path) -> list[SingleJudgePredictionRow]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    predictions: list[SingleJudgePredictionRow] = []
    for row in rows:
        predictions.append(
            SingleJudgePredictionRow(
                review_id=str(row.get("review_id") or ""),
                text=str(row.get("text") or ""),
                label=str(row.get("label") or ""),
                label_id=int(row.get("label_id") or 0),
                prob_generated=_csv_optional_float(row.get("prob_generated")),
                prob_human=_csv_optional_float(row.get("prob_human")),
                pred_label=_csv_optional_string(row.get("pred_label")),
                pred_label_id=_csv_optional_int(row.get("pred_label_id")),
                parse_success=str(row.get("parse_success") or "").casefold() == "true",
                parse_error=_csv_optional_string(row.get("parse_error")),
                raw_output=str(row.get("raw_output") or ""),
                confidence=_csv_optional_float(row.get("confidence")),
                rationale=_csv_optional_string(row.get("rationale")),
                judge_backend=str(row.get("judge_backend") or ""),
                judge_prompt_name=str(row.get("judge_prompt_name") or ""),
                judge_prompt_version=str(row.get("judge_prompt_version") or ""),
                split=str(row.get("split") or ""),
                language=str(row.get("language") or ""),
                domain=str(row.get("domain") or ""),
                sentiment=_csv_optional_string(row.get("sentiment")),
                source=_csv_optional_string(row.get("source")),
                source_human_review_id=_csv_optional_string(row.get("source_human_review_id")),
                generator_backend=_csv_optional_string(row.get("generator_backend")),
                generation_prompt_name=_csv_optional_string(row.get("generation_prompt_name")),
                generation_prompt_version=_csv_optional_string(row.get("generation_prompt_version")),
                attempt_count=int(row.get("attempt_count") or 1),
            )
        )
    return predictions


def _write_single_judge_checkpoint(
    path: Path,
    *,
    rows: tuple[EvalInputReviewRow, ...],
    predictions: list[SingleJudgePredictionRow],
    judge_backend: str,
    prompt: LoadedSingleJudgePrompt,
    complete: bool = False,
) -> None:
    predicted_ids = [prediction.review_id for prediction in predictions]
    input_ids = [row.review_id for row in rows]
    payload = {
        "schema_version": 1,
        "stage": "single_judge",
        "complete": complete,
        "judge_backend": judge_backend,
        "judge_prompt_name": prompt.prompt_name,
        "judge_prompt_version": prompt.prompt_version,
        "threshold": prompt.default_threshold,
        "max_attempts_per_row": SINGLE_JUDGE_MAX_ATTEMPTS,
        "input_count": len(input_ids),
        "prediction_count": len(predicted_ids),
        "missing_count": len(set(input_ids) - set(predicted_ids)),
        "completed_review_ids": predicted_ids,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _csv_optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text != "" else None


def _csv_optional_float(value: Any) -> float | None:
    text = _csv_optional_string(value)
    if text is None:
        return None
    return float(text)


def _csv_optional_int(value: Any) -> int | None:
    text = _csv_optional_string(value)
    if text is None:
        return None
    return int(text)


def _preview_text(text: str, *, limit: int = 180) -> str:
    compact = " ".join(text.strip().split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _annotate_parse_error(parse_error: str, debug_note: str | None) -> str:
    if debug_note is None:
        return parse_error
    return f"{debug_note}; {parse_error}"
