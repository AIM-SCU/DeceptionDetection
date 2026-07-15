#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.cli import namespace_to_argv, parse_args
from unified_baseline.config import ResolvedConfig
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext
from unified_baseline.runtime.runtime_lifecycle import (
    MIXED_BACKEND_MODE_IN_PROCESS,
    MIXED_BACKEND_MODE_STAGED_SUBPROCESS,
)
from unified_baseline.stage_runner import run_pipeline, stage_window_spans_staged_subprocess_boundary


SCRIPT_PATH = Path(__file__).resolve()


def build_staged_subprocess_commands(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    if not stage_window_spans_staged_subprocess_boundary(
        start_from=args.start_from,
        stop_after=args.stop_after,
    ):
        raise ValueError("requested stage window does not span the staged subprocess boundary")

    first_leg_args = argparse.Namespace(**vars(args))
    first_leg_args.mixed_backend_mode = MIXED_BACKEND_MODE_IN_PROCESS
    first_leg_args.stop_after = "build_eval_inputs"

    second_leg_args = argparse.Namespace(**vars(args))
    second_leg_args.mixed_backend_mode = MIXED_BACKEND_MODE_IN_PROCESS
    second_leg_args.resume = True
    second_leg_args.overwrite = False
    second_leg_args.start_from = None

    first_command = [sys.executable, str(SCRIPT_PATH), *namespace_to_argv(first_leg_args)]
    second_command = [sys.executable, str(SCRIPT_PATH), *namespace_to_argv(second_leg_args)]
    return first_command, second_command


def should_invoke_staged_subprocess_mode(
    args: argparse.Namespace,
    config: ResolvedConfig,
) -> bool:
    if config.resolved_mixed_backend_mode != MIXED_BACKEND_MODE_STAGED_SUBPROCESS:
        return False
    return stage_window_spans_staged_subprocess_boundary(
        start_from=args.start_from,
        stop_after=args.stop_after,
    )


def run_staged_subprocess_mode(args: argparse.Namespace, logger) -> None:
    first_command, second_command = build_staged_subprocess_commands(args)

    logger.info("Invoking staged subprocess mode for mixed-backend execution")
    logger.info(
        "Stage group 1: load_and_split -> generate -> integrity -> sanity -> build_eval_inputs"
    )
    logger.info("Stage group 1 command: %s", shlex.join(first_command))
    _run_subprocess_leg(first_command, logger=logger, label="stage_group_1")

    logger.info("Stage group 2: detector -> single_judge -> pairwise -> aggregate")
    logger.info("Stage group 2 command: %s", shlex.join(second_command))
    _run_subprocess_leg(second_command, logger=logger, label="stage_group_2")


def _run_subprocess_leg(command: list[str], *, logger, label: str) -> None:
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit code {completed.returncode}: {shlex.join(command)}"
        )
    logger.info("%s completed successfully", label)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(argv) if argv is not None else list(sys.argv[1:])
    args = parse_args(raw_argv)
    logger = configure_logging()

    try:
        config = ResolvedConfig.from_namespace(args)
        logger.info(
            "Resolved mixed-backend execution: topology=%s requested_mode=%s resolved_mode=%s",
            config.backend_topology,
            config.mixed_backend_mode,
            config.resolved_mixed_backend_mode,
        )
        if should_invoke_staged_subprocess_mode(args, config):
            run_staged_subprocess_mode(args, logger)
            logger.info("Unified baseline run finished successfully: %s", config.run_root)
            return 0
        if config.resolved_mixed_backend_mode == MIXED_BACKEND_MODE_STAGED_SUBPROCESS:
            logger.info(
                "Resolved staged subprocess mode, but the requested stage window stays within one group; "
                "executing in-process."
            )

        context = RunContext(config=config, logger=logger)
        command_argv = [sys.argv[0], *raw_argv] if argv is not None else list(sys.argv)
        cli_command = shlex.join([sys.executable, *command_argv])
        context.write_bootstrap_files(cli_command)
        run_pipeline(context)
        logger.info("Unified baseline run finished successfully: %s", context.run_root)
        return 0
    except Exception:
        logger.exception("Unified baseline run failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
