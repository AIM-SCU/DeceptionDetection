from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .data.dataset_loader import load_human_dataset
from .data.schema import write_canonical_csv
from .detector.runner import run_detector_stage
from .data.split_loader import assign_splits, load_split_manifest
from .eval_inputs.control_inputs import build_pairwise_control_inputs
from .eval_inputs.detector_inputs import build_detector_inputs
from .eval_inputs.pairwise_inputs import build_pairwise_primary_inputs
from .eval_inputs.single_judge_inputs import build_single_judge_inputs
from .integrity.runner import run_integrity_stage
from .aggregate.runner import run_aggregate_stage
from .judges.pairwise_runner import run_pairwise_stage
from .judges.single_runner import run_single_judge_stage
from .generation.runner import run_generation_stage
from .run_context import RunContext
from .sanity.runner import run_sanity_stage
from .runtime.runtime_lifecycle import (
    LocalRuntimeIdentity,
    resolve_local_runtime_identity,
    unload_loaded_local_runtimes,
)


@dataclass(frozen=True, slots=True)
class StageSpec:
    name: str
    handler: Callable[[RunContext], None]
    skip_flag: str | None = None


def _run_stub_stage(context: RunContext, stage_name: str) -> None:
    context.logger.info("Stage %s: stub execution", stage_name)
    context.write_stage_status(stage_name, "complete")
    context.logger.info("Stage %s: complete", stage_name)


def load_and_split(context: RunContext) -> None:
    logger = context.logger
    config = context.config

    logger.info("Stage load_and_split: loading human dataset from %s", config.human_dataset)
    human_dataset = load_human_dataset(
        config.human_dataset,
        language=config.language,
        domain=config.domain,
    )
    logger.info(
        "Stage load_and_split: loaded %d rows (%d normalized, %d dropped)",
        human_dataset.loaded_row_count,
        human_dataset.normalized_row_count,
        human_dataset.dropped_row_count,
    )

    logger.info("Stage load_and_split: loading split manifest from %s", config.split_manifest)
    manifest = load_split_manifest(config.split_manifest, valid_review_ids=human_dataset.review_ids)
    assignment = assign_splits(human_dataset.rows, manifest)

    logger.info(
        "Stage load_and_split: exporting %d exemplar, %d train, %d test rows",
        assignment.exemplar_count,
        assignment.train_count,
        assignment.test_count,
    )
    write_canonical_csv(context.artifacts.exemplar_split, assignment.exemplar)
    write_canonical_csv(context.artifacts.train_split, assignment.train)
    write_canonical_csv(context.artifacts.test_split, assignment.test)

    summary = {
        "total_human_rows_loaded": human_dataset.loaded_row_count,
        "total_human_rows_normalized": human_dataset.normalized_row_count,
        "dropped_row_count": human_dataset.dropped_row_count,
        "exemplar_count": assignment.exemplar_count,
        "train_count": assignment.train_count,
        "test_count": assignment.test_count,
        "unassigned_count": assignment.unassigned_count,
        "language": config.language,
        "domain": config.domain,
        "manifest_path": config.split_manifest,
        "human_dataset_path": config.human_dataset,
    }
    context.write_yaml_file(context.artifacts.split_summary, summary)
    context.write_stage_status("load_and_split", "complete")
    logger.info("Stage load_and_split: complete")


def generate(context: RunContext) -> None:
    context.logger.info("Stage generate: starting")
    run_generation_stage(context)
    context.write_stage_status("generate", "complete")
    context.logger.info("Stage generate: complete")


def integrity(context: RunContext) -> None:
    context.logger.info("Stage integrity: starting")
    run_integrity_stage(context)
    context.write_stage_status("integrity", "complete")
    context.logger.info("Stage integrity: complete")


def sanity(context: RunContext) -> None:
    context.logger.info("Stage sanity: starting")
    run_sanity_stage(context)
    context.write_stage_status("sanity", "complete")
    context.logger.info("Stage sanity: complete")


def build_eval_inputs(context: RunContext) -> None:
    logger = context.logger
    logger.info("Stage build_eval_inputs: starting")
    _ensure_eval_input_inputs_exist(context)
    build_detector_inputs(context)
    build_single_judge_inputs(context)
    build_pairwise_primary_inputs(context)
    build_pairwise_control_inputs(context)
    context.write_stage_status("build_eval_inputs", "complete")
    logger.info("Stage build_eval_inputs: complete")


def detector(context: RunContext) -> None:
    context.logger.info("Stage detector: starting")
    run_detector_stage(context)
    context.write_stage_status("detector", "complete")
    context.logger.info("Stage detector: complete")


def single_judge(context: RunContext) -> None:
    context.logger.info("Stage single_judge: starting")
    run_single_judge_stage(context)
    context.write_stage_status("single_judge", "complete")
    context.logger.info("Stage single_judge: complete")


def pairwise(context: RunContext) -> None:
    context.logger.info("Stage pairwise: starting")
    run_pairwise_stage(context)
    context.write_stage_status("pairwise", "complete")
    context.logger.info("Stage pairwise: complete")


def aggregate(context: RunContext) -> None:
    context.logger.info("Stage aggregate: starting")
    run_aggregate_stage(context)
    context.write_stage_status("aggregate", "complete")
    context.logger.info("Stage aggregate: complete")


def _ensure_eval_input_inputs_exist(context: RunContext) -> None:
    artifacts = context.artifacts
    required_paths = (
        artifacts.exemplar_split,
        artifacts.train_split,
        artifacts.test_split,
        artifacts.split_summary,
        artifacts.generated_train_flags,
        artifacts.generated_test_flags,
        artifacts.integrity_summary,
    )
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "missing eval-input input artifacts: " + ", ".join(str(path) for path in missing)
        )


STAGE_SPECS = (
    StageSpec("load_and_split", load_and_split),
    StageSpec("generate", generate),
    StageSpec("integrity", integrity),
    StageSpec("sanity", sanity),
    StageSpec("build_eval_inputs", build_eval_inputs),
    StageSpec("detector", detector, "skip_detector"),
    StageSpec("single_judge", single_judge, "skip_single_judge"),
    StageSpec("pairwise", pairwise, "skip_pairwise"),
    StageSpec("aggregate", aggregate),
)

STAGE_ORDER = tuple(spec.name for spec in STAGE_SPECS)
_STAGE_INDEX = {spec.name: index for index, spec in enumerate(STAGE_SPECS)}


def _first_incomplete_stage_index(context: RunContext) -> int:
    for index, spec in enumerate(STAGE_SPECS):
        if not context.stage_is_complete(spec.name):
            return index
    return len(STAGE_SPECS)


def _start_index(context: RunContext) -> int:
    if context.config.start_from is not None:
        return _STAGE_INDEX[context.config.start_from]
    if context.config.resume:
        return _first_incomplete_stage_index(context)
    return 0


def run_pipeline(context: RunContext) -> None:
    context.prepare()
    logger = context.logger
    config = context.config

    logger.info("Run root: %s", context.run_root)
    logger.info("Stage order: %s", " -> ".join(STAGE_ORDER))
    logger.info(
        "Backend layout: generator=%s single_judge=%s pairwise=%s topology=%s "
        "mixed_backend_mode=%s resolved_mode=%s",
        config.generator_backend,
        config.single_judge_backend,
        config.pairwise_judge_backend,
        config.backend_topology,
        config.mixed_backend_mode,
        config.resolved_mixed_backend_mode,
    )

    start_index = _start_index(context)
    stop_index = _STAGE_INDEX[config.stop_after] if config.stop_after is not None else None

    if start_index >= len(STAGE_SPECS):
        logger.info("All stages are already complete; nothing to run.")
        return

    if stop_index is not None and start_index > stop_index:
        logger.info("Nothing to run because the requested start point is after stop_after.")
        return

    for index in range(start_index, len(STAGE_SPECS)):
        spec = STAGE_SPECS[index]

        if config.resume and config.start_from is None and context.stage_is_complete(spec.name):
            logger.info("Skipping stage %s (already complete)", spec.name)
        elif spec.skip_flag is not None and getattr(config, spec.skip_flag):
            logger.info("Skipping stage %s (%s enabled)", spec.name, spec.skip_flag)
            context.write_stage_status(spec.name, "skipped")
        else:
            logger.info("Running stage %s", spec.name)
            _prepare_runtime_for_stage(context, spec.name)
            spec.handler(context)
            _finalize_runtime_after_stage(context, index, stop_index=stop_index)

        if config.stop_after == spec.name:
            logger.info("Stopping after stage %s", spec.name)
            break


def requested_stage_window(
    *,
    start_from: str | None,
    stop_after: str | None,
) -> tuple[int, int | None]:
    start_index = _STAGE_INDEX[start_from] if start_from is not None else 0
    stop_index = _STAGE_INDEX[stop_after] if stop_after is not None else None
    return start_index, stop_index


def stage_window_spans_staged_subprocess_boundary(
    *,
    start_from: str | None,
    stop_after: str | None,
) -> bool:
    start_index, stop_index = requested_stage_window(
        start_from=start_from,
        stop_after=stop_after,
    )
    boundary_index = _STAGE_INDEX["build_eval_inputs"]
    second_group_start_index = _STAGE_INDEX["detector"]
    hits_first_group = start_index <= boundary_index
    hits_second_group = stop_index is None or stop_index >= second_group_start_index
    return hits_first_group and hits_second_group


def _stage_is_skipped(context: RunContext, spec: StageSpec) -> bool:
    config = context.config
    if spec.skip_flag is not None and getattr(config, spec.skip_flag):
        return True
    if config.resume and config.start_from is None and context.stage_is_complete(spec.name):
        return True
    return False


def _prepare_runtime_for_stage(context: RunContext, stage_name: str) -> None:
    required_identity = _stage_runtime_identity(context, stage_name)
    if required_identity is None:
        return

    unloaded = unload_loaded_local_runtimes(keep_identity=required_identity)
    if not unloaded:
        return

    context.logger.info(
        "Runtime transition before stage %s: preparing %s after unloading %s",
        stage_name,
        required_identity.display_name(),
        ", ".join(identity.display_name() for identity in unloaded),
    )


def _finalize_runtime_after_stage(
    context: RunContext,
    current_index: int,
    *,
    stop_index: int | None,
) -> None:
    current_identity = _stage_runtime_identity(context, STAGE_SPECS[current_index].name)
    if current_identity is None:
        return

    next_identity = _next_local_runtime_identity(
        context,
        current_index=current_index,
        stop_index=stop_index,
    )
    if next_identity == current_identity:
        return

    unloaded = unload_loaded_local_runtimes(keep_identity=next_identity)
    if not unloaded:
        return

    if next_identity is None:
        context.logger.info(
            "Runtime transition after stage %s: no later local-model stage remains; unloaded %s",
            STAGE_SPECS[current_index].name,
            ", ".join(identity.display_name() for identity in unloaded),
        )
        return

    context.logger.info(
        "Runtime transition after stage %s: next local backend is %s; unloaded %s",
        STAGE_SPECS[current_index].name,
        next_identity.display_name(),
        ", ".join(identity.display_name() for identity in unloaded),
    )


def _next_local_runtime_identity(
    context: RunContext,
    *,
    current_index: int,
    stop_index: int | None,
) -> LocalRuntimeIdentity | None:
    for next_index in range(current_index + 1, len(STAGE_SPECS)):
        if stop_index is not None and next_index > stop_index:
            break
        spec = STAGE_SPECS[next_index]
        if _stage_is_skipped(context, spec):
            continue
        identity = _stage_runtime_identity(context, spec.name)
        if identity is not None:
            return identity
    return None


def _stage_runtime_identity(context: RunContext, stage_name: str) -> LocalRuntimeIdentity | None:
    config = context.config
    if stage_name == "generate":
        return resolve_local_runtime_identity(
            config.generator_backend,
            model_path_override=config.generator_model_path_override,
            device_preference=config.backend_device,
            adapter_path=config.generator_adapter_path,
        )
    if stage_name == "single_judge":
        return resolve_local_runtime_identity(
            config.single_judge_backend,
            model_path_override=config.single_judge_model_path_override,
            device_preference=config.backend_device,
        )
    if stage_name == "pairwise":
        return resolve_local_runtime_identity(
            config.pairwise_judge_backend,
            model_path_override=config.pairwise_judge_model_path_override,
            device_preference=config.backend_device,
        )
    return None
