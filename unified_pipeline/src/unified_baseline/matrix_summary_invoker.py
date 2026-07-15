from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


UNIFIED_BASELINE_ROOT = Path(__file__).resolve().parents[2]
BUILD_MATRIX_SUMMARY_SCRIPT = UNIFIED_BASELINE_ROOT / "scripts" / "build_matrix_summary.py"


def add_matrix_summary_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_output_dir: Path,
    default_rules_config: Path,
) -> None:
    parser.add_argument(
        "--skip-matrix-summary",
        action="store_true",
        help="Skip post-run matrix summary emission.",
    )
    parser.add_argument(
        "--matrix-summary-output-dir",
        type=Path,
        default=default_output_dir,
        help="Output directory for post-run matrix summary artifacts.",
    )
    parser.add_argument(
        "--matrix-summary-rules-config",
        type=Path,
        default=default_rules_config,
        help="Rules config forwarded to build_matrix_summary.py.",
    )
    parser.add_argument(
        "--strict-matrix-summary",
        action="store_true",
        help="Treat post-run matrix summary emission failures as fatal.",
    )


def log_matrix_summary_plan(
    *,
    matrix_root: Path,
    output_dir: Path,
    rules_config: Path,
    skip_matrix_summary: bool,
    strict_matrix_summary: bool,
) -> None:
    if skip_matrix_summary:
        print("Matrix summary emission disabled (--skip-matrix-summary).", flush=True)
        return

    print(
        "Matrix summary emission enabled: "
        f"matrix_root={matrix_root.resolve()} "
        f"output_dir={output_dir.resolve()} "
        f"rules_config={rules_config.resolve()} "
        f"strict={strict_matrix_summary}",
        flush=True,
    )


def maybe_emit_matrix_summary(
    *,
    matrix_root: Path,
    output_dir: Path,
    rules_config: Path,
    skip_matrix_summary: bool,
    strict_matrix_summary: bool,
    dry_run: bool,
) -> int:
    if skip_matrix_summary:
        return 0

    if dry_run:
        print(
            "Skipping matrix summary emission because --dry-run does not execute the matrix workflow.",
            flush=True,
        )
        return 0

    matrix_root = matrix_root.resolve()
    output_dir = output_dir.resolve()
    rules_config = rules_config.resolve()

    command = (
        sys.executable,
        str(BUILD_MATRIX_SUMMARY_SCRIPT),
        "--matrix-root",
        str(matrix_root),
        "--output-dir",
        str(output_dir),
        "--rules-config",
        str(rules_config),
    )
    completed = subprocess.run(command, check=False)
    if completed.returncode == 0:
        print(
            f"Matrix summary emission succeeded for {matrix_root} -> {output_dir}",
            flush=True,
        )
        return 0

    message = (
        "Matrix summary emission failed: "
        f"matrix_root={matrix_root} "
        f"output_dir={output_dir} "
        f"exit_code={completed.returncode}"
    )
    if strict_matrix_summary:
        print(f"ERROR: {message}", file=sys.stderr, flush=True)
        return completed.returncode or 1

    print(f"WARNING: {message}; preserving successful matrix run.", file=sys.stderr, flush=True)
    return 0
