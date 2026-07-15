from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..data.preprocess import normalize_optional_string, normalize_token
from ..data.schema import PairwiseEvalInputRow, load_pairwise_eval_input_rows
from ..run_context import RunContext
from ..runtime.json_extraction import extract_json_object
from ..runtime.local_generation import EffectiveGenerationSettings, resolve_effective_generation_settings
from ..runtime.thinking_policy import inspect_thinking_trace
from .backend_registry import PairwiseJudgeRequest, get_pairwise_judge_backend
from .metrics import build_pairwise_control_family_metrics, build_pairwise_primary_metrics
from .pairwise_aggregate import (
    PAIRWISE_NORMALIZED_DECISION_COLUMNS,
    PAIRWISE_RAW_DECISION_COLUMNS,
    PairwiseNormalizedDecisionRow,
    PairwiseRawDecisionRow,
    ROW_SIDE_LEFT,
    ROW_SIDE_RIGHT,
    ROW_SIDE_TIE,
    aggregate_pairwise_decisions,
    write_pairwise_normalized_decisions_csv,
    write_pairwise_raw_decisions_csv,
)
from .prompt_loader import LoadedPairwiseJudgePrompt, load_pairwise_judge_prompt
from .reliability import (
    build_pairwise_reliability_summary,
    select_test_retest_comparison_group_ids,
    summarize_position_bias,
)


@dataclass(frozen=True, slots=True)
class ParsedPairwiseJudgeOutput:
    parse_success: bool
    parse_error: str | None
    decision_raw: str | None
    decision_row_side: str | None
    ai_probability_a: float | None
    ai_probability_b: float | None
    confidence: float | None
    rationale: str | None
    thinking_enabled: bool
    thinking_trace_stripped: bool
    unexpected_thinking_trace: bool
    debug_note: str | None


@dataclass(frozen=True, slots=True)
class PairwiseEvaluationBatch:
    rows: tuple[PairwiseRawDecisionRow, ...]
    thinking_trace_stripped_count: int
    unexpected_thinking_trace_count: int


@dataclass(frozen=True, slots=True)
class PairwiseRunResult:
    raw_decisions: tuple[PairwiseRawDecisionRow, ...]
    normalized_decisions: tuple[PairwiseNormalizedDecisionRow, ...]
    primary_metrics: dict[str, Any]
    reliability_metrics: dict[str, Any]
    control_metrics: dict[str, Any]


def run_pairwise_stage(context: RunContext) -> PairwiseRunResult:
    artifacts = context.artifacts
    _ensure_pairwise_inputs_exist(
        artifacts.pairwise_test_pairs,
        artifacts.pairwise_control_real_vs_real,
        artifacts.pairwise_control_generated_vs_generated,
    )

    prompt = load_pairwise_judge_prompt(
        context.config.pairwise_judge_prompt_config,
        language=context.config.language,
    )
    generation_settings = resolve_effective_generation_settings(
        prompt_generation_params=prompt.generation_params,
        fallback_temperature=context.config.judge_temperature,
        fallback_top_p=context.config.judge_top_p,
        fallback_max_new_tokens=context.config.judge_max_new_tokens,
    )
    backend = get_pairwise_judge_backend(
        context.config.pairwise_judge_backend,
        model_path_override=context.config.pairwise_judge_model_path_override,
        device_preference=context.config.backend_device,
    )

    primary_rows = load_pairwise_eval_input_rows(
        artifacts.pairwise_test_pairs,
        expected_pair_families=("primary",),
    )
    control_real_rows = load_pairwise_eval_input_rows(
        artifacts.pairwise_control_real_vs_real,
        expected_pair_families=("control_real_vs_real",),
    )
    control_generated_rows = load_pairwise_eval_input_rows(
        artifacts.pairwise_control_generated_vs_generated,
        expected_pair_families=("control_generated_vs_generated",),
    )

    context.logger.info(
        "Stage pairwise: running %d primary raw rows, %d real-vs-real control raw rows, %d generated-vs-generated control raw rows",
        len(primary_rows),
        len(control_real_rows),
        len(control_generated_rows),
    )

    initial_primary = _evaluate_pairwise_rows(
            rows=primary_rows,
            prompt=prompt,
            backend=backend,
            context=context,
            evaluation_pass="initial",
            generation_settings=generation_settings,
        )
    initial_control_real = _evaluate_pairwise_rows(
            rows=control_real_rows,
            prompt=prompt,
            backend=backend,
            context=context,
            evaluation_pass="initial",
            generation_settings=generation_settings,
        )
    initial_control_generated = _evaluate_pairwise_rows(
            rows=control_generated_rows,
            prompt=prompt,
            backend=backend,
            context=context,
            evaluation_pass="initial",
            generation_settings=generation_settings,
        )
    initial_raw_rows = (
        initial_primary.rows
        + initial_control_real.rows
        + initial_control_generated.rows
    )
    thinking_trace_stripped_count = (
        initial_primary.thinking_trace_stripped_count
        + initial_control_real.thinking_trace_stripped_count
        + initial_control_generated.thinking_trace_stripped_count
    )
    unexpected_thinking_trace_count = (
        initial_primary.unexpected_thinking_trace_count
        + initial_control_real.unexpected_thinking_trace_count
        + initial_control_generated.unexpected_thinking_trace_count
    )

    # Test-retest is defined over primary logical comparisons, not over raw rows.
    selected_retest_group_ids = select_test_retest_comparison_group_ids(
        primary_rows,
        global_seed=context.config.seed,
        fraction=context.config.test_retest_fraction,
    )
    retest_rows = tuple(
        row
        for row in primary_rows
        if row.comparison_group_id in set(selected_retest_group_ids)
    )
    retest_batch = _evaluate_pairwise_rows(
        rows=retest_rows,
        prompt=prompt,
        backend=backend,
        context=context,
        evaluation_pass="retest",
        generation_settings=generation_settings,
    )

    raw_decisions = initial_raw_rows + retest_batch.rows
    thinking_trace_stripped_count += retest_batch.thinking_trace_stripped_count
    unexpected_thinking_trace_count += retest_batch.unexpected_thinking_trace_count
    normalized_decisions = aggregate_pairwise_decisions(raw_decisions)
    primary_metrics = _build_primary_metrics(raw_decisions, normalized_decisions)
    control_metrics = _build_control_metrics(raw_decisions, normalized_decisions)
    reliability_metrics = build_pairwise_reliability_summary(
        raw_rows=raw_decisions,
        normalized_rows=normalized_decisions,
        selected_test_retest_group_ids=selected_retest_group_ids,
        requested_test_retest_fraction=context.config.test_retest_fraction,
    )
    reliability_metrics["thinking_enabled"] = context.config.thinking_enabled
    reliability_metrics["thinking_trace_stripped_count"] = thinking_trace_stripped_count
    reliability_metrics["unexpected_thinking_trace_count"] = unexpected_thinking_trace_count

    write_pairwise_raw_decisions_csv(artifacts.pairwise_raw_decisions, raw_decisions)
    write_pairwise_normalized_decisions_csv(artifacts.pairwise_normalized_decisions, normalized_decisions)
    context.write_yaml_file(artifacts.pairwise_primary_metrics, primary_metrics)
    context.write_yaml_file(artifacts.pairwise_reliability, reliability_metrics)
    context.write_yaml_file(artifacts.pairwise_control_metrics, control_metrics)

    context.logger.info(
        "Stage pairwise: wrote raw decisions to %s and normalized decisions to %s",
        artifacts.pairwise_raw_decisions,
        artifacts.pairwise_normalized_decisions,
    )
    return PairwiseRunResult(
        raw_decisions=raw_decisions,
        normalized_decisions=normalized_decisions,
        primary_metrics=primary_metrics,
        reliability_metrics=reliability_metrics,
        control_metrics=control_metrics,
    )


def _ensure_pairwise_inputs_exist(*paths: Path) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "missing pairwise eval-input artifacts: " + ", ".join(str(path) for path in missing)
        )


def _evaluate_pairwise_rows(
    *,
    rows: Sequence[PairwiseEvalInputRow],
    prompt: LoadedPairwiseJudgePrompt,
    backend,
    context: RunContext,
    evaluation_pass: str,
    generation_settings: EffectiveGenerationSettings,
) -> PairwiseEvaluationBatch:
    evaluated_rows: list[PairwiseRawDecisionRow] = []
    thinking_trace_stripped_count = 0
    unexpected_thinking_trace_count = 0
    for row in rows:
        messages = prompt.render_messages(row_values=_build_prompt_values(row))
        request = PairwiseJudgeRequest(
            prompt=prompt,
            messages=messages,
            row=row,
            judge_backend=context.config.pairwise_judge_backend,
            seed=context.config.seed,
            temperature=generation_settings.temperature,
            top_p=generation_settings.top_p,
            max_new_tokens=generation_settings.max_new_tokens,
            evaluation_pass=evaluation_pass,
            thinking_enabled=context.config.thinking_enabled,
            structured_output=prompt.output_format == "json",
            extra_generation_params=dict(generation_settings.extra_generation_params),
        )
        raw_output = backend.judge_pairwise(request)
        parsed = parse_pairwise_output(
            raw_output,
            prompt=prompt,
            thinking_enabled=context.config.thinking_enabled,
        )
        if parsed.thinking_trace_stripped:
            thinking_trace_stripped_count += 1
        if parsed.unexpected_thinking_trace:
            unexpected_thinking_trace_count += 1
        evaluated_rows.append(
            PairwiseRawDecisionRow(
                pair_id=row.pair_id,
                comparison_group_id=row.comparison_group_id,
                pair_family=row.pair_family,
                evaluation_pass=evaluation_pass,
                swap_flag=row.swap_flag,
                k_index=row.k_index,
                anchor_review_id=row.anchor_review_id,
                generated_review_id=row.generated_review_id,
                human_review_id=row.human_review_id,
                left_review_id=row.left_review_id,
                right_review_id=row.right_review_id,
                left_label=row.left_label,
                right_label=row.right_label,
                raw_judge_output=raw_output,
                parse_success=parsed.parse_success,
                parse_error=parsed.parse_error,
                decision_raw=parsed.decision_raw,
                decision_row_side=parsed.decision_row_side,
                decision_target_review_id=_decision_target_review_id(
                    parsed.decision_row_side,
                    row=row,
                ),
                ai_probability_a=parsed.ai_probability_a,
                ai_probability_b=parsed.ai_probability_b,
                confidence=parsed.confidence,
                rationale=parsed.rationale,
                judge_backend=backend.name,
                judge_prompt_name=prompt.prompt_name,
                judge_prompt_version=prompt.prompt_version,
                language=row.language,
                domain=row.domain,
                sentiment=row.sentiment,
            )
        )
    return PairwiseEvaluationBatch(
        rows=tuple(evaluated_rows),
        thinking_trace_stripped_count=thinking_trace_stripped_count,
        unexpected_thinking_trace_count=unexpected_thinking_trace_count,
    )


def parse_pairwise_output(
    raw_output: str,
    *,
    prompt: LoadedPairwiseJudgePrompt,
    thinking_enabled: bool = False,
) -> ParsedPairwiseJudgeOutput:
    inspection = inspect_thinking_trace(raw_output, thinking_enabled=thinking_enabled)
    try:
        payload = _parse_json_object(inspection.stripped_text)
    except ValueError as exc:
        return ParsedPairwiseJudgeOutput(
            parse_success=False,
            parse_error=_annotate_parse_error(str(exc), inspection.debug_note),
            decision_raw=None,
            decision_row_side=None,
            ai_probability_a=None,
            ai_probability_b=None,
            confidence=None,
            rationale=None,
            thinking_enabled=inspection.thinking_enabled,
            thinking_trace_stripped=inspection.thinking_trace_stripped,
            unexpected_thinking_trace=inspection.unexpected_thinking_trace,
            debug_note=inspection.debug_note,
        )

    raw_decision = payload.get(prompt.decision_field_name)
    if raw_decision is None:
        return ParsedPairwiseJudgeOutput(
            parse_success=False,
            parse_error=_annotate_parse_error(
                f"missing decision field {prompt.decision_field_name!r} in judge output",
                inspection.debug_note,
            ),
            decision_raw=None,
            decision_row_side=None,
            ai_probability_a=None,
            ai_probability_b=None,
            confidence=None,
            rationale=None,
            thinking_enabled=inspection.thinking_enabled,
            thinking_trace_stripped=inspection.thinking_trace_stripped,
            unexpected_thinking_trace=inspection.unexpected_thinking_trace,
            debug_note=inspection.debug_note,
        )

    try:
        decision_raw = _normalize_decision_token(str(raw_decision), prompt=prompt)
    except ValueError as exc:
        return ParsedPairwiseJudgeOutput(
            parse_success=False,
            parse_error=_annotate_parse_error(str(exc), inspection.debug_note),
            decision_raw=None,
            decision_row_side=None,
            ai_probability_a=None,
            ai_probability_b=None,
            confidence=None,
            rationale=None,
            thinking_enabled=inspection.thinking_enabled,
            thinking_trace_stripped=inspection.thinking_trace_stripped,
            unexpected_thinking_trace=inspection.unexpected_thinking_trace,
            debug_note=inspection.debug_note,
        )

    return ParsedPairwiseJudgeOutput(
        parse_success=True,
        parse_error=None,
        decision_raw=decision_raw,
        decision_row_side=_decision_row_side(decision_raw, prompt=prompt),
        ai_probability_a=_coerce_optional_probability(payload.get(prompt.ai_probability_a_field_name), context="ai_probability_A"),
        ai_probability_b=_coerce_optional_probability(payload.get(prompt.ai_probability_b_field_name), context="ai_probability_B"),
        confidence=_coerce_optional_probability(payload.get(prompt.confidence_field_name), context="confidence"),
        rationale=normalize_optional_string(payload.get(prompt.rationale_field_name)),
        thinking_enabled=inspection.thinking_enabled,
        thinking_trace_stripped=inspection.thinking_trace_stripped,
        unexpected_thinking_trace=inspection.unexpected_thinking_trace,
        debug_note=inspection.debug_note,
    )


def _build_prompt_values(row: PairwiseEvalInputRow) -> dict[str, Any]:
    return {
        "review_a": row.left_text,
        "review_b": row.right_text,
        "review_A": row.left_text,
        "review_B": row.right_text,
        "left_text": row.left_text,
        "right_text": row.right_text,
        "left_review_id": row.left_review_id,
        "right_review_id": row.right_review_id,
        "pair_id": row.pair_id,
        "comparison_group_id": row.comparison_group_id,
        "language": row.language,
        "domain": row.domain,
        "sentiment": row.sentiment,
    }


def _parse_json_object(raw_output: str) -> dict[str, Any]:
    return extract_json_object(raw_output).payload


def _normalize_decision_token(raw_value: str, *, prompt: LoadedPairwiseJudgePrompt) -> str:
    normalized = normalize_token(raw_value)
    decision_lookup = {
        normalize_token(prompt.decision_a_token): prompt.decision_a_token,
        normalize_token(prompt.decision_b_token): prompt.decision_b_token,
        normalize_token(prompt.decision_tie_token): prompt.decision_tie_token,
    }
    matched = decision_lookup.get(normalized)
    if matched is None:
        allowed = ", ".join((prompt.decision_a_token, prompt.decision_b_token, prompt.decision_tie_token))
        raise ValueError(f"pairwise decision must be one of {allowed}; found {raw_value!r}")
    return matched


def _decision_row_side(decision_raw: str, *, prompt: LoadedPairwiseJudgePrompt) -> str:
    normalized = normalize_token(decision_raw)
    if normalized == normalize_token(prompt.decision_a_token):
        return ROW_SIDE_LEFT
    if normalized == normalize_token(prompt.decision_b_token):
        return ROW_SIDE_RIGHT
    return ROW_SIDE_TIE


def _decision_target_review_id(decision_row_side: str | None, *, row: PairwiseEvalInputRow) -> str | None:
    if decision_row_side == ROW_SIDE_LEFT:
        return row.left_review_id
    if decision_row_side == ROW_SIDE_RIGHT:
        return row.right_review_id
    return None


def _annotate_parse_error(parse_error: str, debug_note: str | None) -> str:
    if debug_note is None:
        return parse_error
    return f"{debug_note}; {parse_error}"


def _coerce_optional_probability(value: Any, *, context: str) -> float | None:
    if value is None:
        return None
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return None
    if not 0.0 <= probability <= 1.0:
        return None
    return round(probability, 6)


def _build_primary_metrics(
    raw_rows: Sequence[PairwiseRawDecisionRow],
    normalized_rows: Sequence[PairwiseNormalizedDecisionRow],
) -> dict[str, Any]:
    initial_primary_raw_rows = tuple(
        row
        for row in raw_rows
        if row.evaluation_pass == "initial" and row.pair_family == "primary"
    )
    initial_primary_normalized_rows = tuple(
        row
        for row in normalized_rows
        if row.evaluation_pass == "initial" and row.pair_family == "primary"
    )

    valid_rows = tuple(row for row in initial_primary_normalized_rows if row.valid_for_primary_metrics)
    generated_win_count = sum(1 for row in valid_rows if row.normalized_outcome == "generated_win")
    human_win_count = sum(1 for row in valid_rows if row.normalized_outcome == "human_win")
    tie_count = sum(1 for row in valid_rows if row.normalized_outcome == ROW_SIDE_TIE)
    swap_eligible_rows = tuple(row for row in initial_primary_normalized_rows if row.swap_eligible)
    swap_consistent_count = sum(1 for row in swap_eligible_rows if row.swap_consistent is True)

    return build_pairwise_primary_metrics(
        primary_raw_row_count=len(initial_primary_raw_rows),
        primary_logical_comparison_count=len(initial_primary_normalized_rows),
        primary_parse_success_count=sum(1 for row in initial_primary_raw_rows if row.parse_success),
        primary_swap_consistency_eligible_count=len(swap_eligible_rows),
        primary_swap_consistency_consistent_count=swap_consistent_count,
        primary_valid_comparison_count=len(valid_rows),
        generated_win_count=generated_win_count,
        human_win_count=human_win_count,
        tie_count=tie_count,
    )


def _build_control_metrics(
    raw_rows: Sequence[PairwiseRawDecisionRow],
    normalized_rows: Sequence[PairwiseNormalizedDecisionRow],
) -> dict[str, Any]:
    control_metrics: dict[str, Any] = {
        "unit_definitions": {
            "raw_row": "one executed judge input row",
            "logical_comparison": "one underlying matchup represented by one unswapped row and one swapped row",
        }
    }
    for pair_family in ("control_real_vs_real", "control_generated_vs_generated"):
        family_raw_rows = tuple(
            row
            for row in raw_rows
            if row.evaluation_pass == "initial" and row.pair_family == pair_family
        )
        family_normalized_rows = tuple(
            row
            for row in normalized_rows
            if row.evaluation_pass == "initial" and row.pair_family == pair_family
        )
        valid_rows = tuple(row for row in family_normalized_rows if row.valid_for_control_metrics)
        swap_eligible_rows = tuple(row for row in family_normalized_rows if row.swap_eligible)
        control_metrics[pair_family] = build_pairwise_control_family_metrics(
            family_name=pair_family,
            raw_row_count=len(family_raw_rows),
            logical_comparison_count=len(family_normalized_rows),
            parse_success_count=sum(1 for row in family_raw_rows if row.parse_success),
            valid_comparison_count=len(valid_rows),
            swap_consistency_eligible_count=len(swap_eligible_rows),
            swap_consistency_consistent_count=sum(1 for row in swap_eligible_rows if row.swap_consistent is True),
            tie_count=sum(1 for row in valid_rows if row.normalized_outcome == ROW_SIDE_TIE),
            first_review_win_count=sum(1 for row in valid_rows if row.normalized_outcome == "first_review_win"),
            second_review_win_count=sum(1 for row in valid_rows if row.normalized_outcome == "second_review_win"),
            position_bias_summary=summarize_position_bias(family_raw_rows),
        )
    return control_metrics
