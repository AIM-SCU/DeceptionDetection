#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = REPO_ROOT / "unified_pipeline"
RUNNER = PIPELINE_ROOT / "scripts" / "run_unified_primary.py"
VERIFY = PIPELINE_ROOT / "scripts" / "verify_interim_f1_cell.py"
FINAL_ROOT_DEFAULT = PIPELINE_ROOT / "runs" / "interim_f1_final_matrix_v1"
MATRIX_DEFAULT = PIPELINE_ROOT / "configs" / "interim_f1" / "full_matrix_v2.json"


def final_run_id(cell_id: str) -> str:
    return f"interim_f1_{cell_id}_final_matrix_v1"


def build_command(*, matrix_path: Path, final_root: Path, cell_id: str) -> list[str]:
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    cells = {cell["cell_id"]: cell for cell in matrix["cells"]}
    if cell_id not in cells:
        raise ValueError(f"unknown cell_id: {cell_id}")
    cell = cells[cell_id]
    common = matrix.get("common_cli") or {}
    command = [
        sys.executable,
        str(RUNNER),
        "--run_id",
        final_run_id(cell_id),
        "--language",
        str(cell["language"]),
        "--domain",
        str(cell["domain"]),
        "--human_dataset",
        str(cell["human_dataset"]),
        "--split_manifest",
        str(cell["split_manifest"]),
        "--gen_prompt_config",
        str(cell["gen_prompt_config"]),
        "--single_judge_prompt_config",
        str(cell["single_judge_prompt_config"]),
        "--pairwise_judge_prompt_config",
        str(cell["pairwise_judge_prompt_config"]),
        "--generator_backend",
        str(cell["generator_backend"]),
        "--judge_backend",
        str(cell.get("single_judge_backend") or cell.get("judge_backend") or "qwen35"),
        "--single_judge_backend",
        str(cell.get("single_judge_backend") or cell.get("judge_backend") or "qwen35"),
        "--pairwise_judge_backend",
        str(cell.get("pairwise_judge_backend") or cell.get("judge_backend") or "qwen35"),
        "--out_root",
        str(final_root),
        "--resume",
        "--start_from",
        "integrity",
        "--stop_after",
        "aggregate",
        "--detector_backend",
        "tfidf_lr_word_char",
        "--backend_device",
        "cpu",
        "--skip_single_judge",
        "--skip_pairwise",
        "--generated_text_wrapper_policy",
        "fail",
        "--run_mode",
        "full",
    ]
    for key, flag in (
        ("generator_temperature", "--generator_temperature"),
        ("generator_top_p", "--generator_top_p"),
        ("generator_max_new_tokens", "--generator_max_new_tokens"),
        ("judge_temperature", "--judge_temperature"),
        ("judge_top_p", "--judge_top_p"),
        ("judge_max_new_tokens", "--judge_max_new_tokens"),
        ("k_match", "--k_match"),
        ("pairwise_control_max_logical", "--pairwise_control_max_logical"),
        ("seed", "--seed"),
        ("num_workers", "--num_workers"),
        ("test_retest_fraction", "--test_retest_fraction"),
    ):
        if key in common:
            command.extend([flag, str(common[key])])
    return command


def build_verify_command(*, matrix_path: Path, final_root: Path, cell_id: str) -> list[str]:
    run_root = final_root / final_run_id(cell_id)
    report_dir = run_root / "verification"
    return [
        sys.executable,
        str(VERIFY),
        "--run-root",
        str(run_root),
        "--matrix-spec",
        str(matrix_path),
        "--cell-id",
        cell_id,
        "--json-report",
        str(report_dir / "cell_verification.json"),
        "--text-report",
        str(report_dir / "cell_verification.txt"),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CPU-only final downstream stages from materialized generation outputs.")
    parser.add_argument("--matrix", type=Path, default=MATRIX_DEFAULT)
    parser.add_argument("--final-root", type=Path, default=FINAL_ROOT_DEFAULT)
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        parser.error("--dry-run and --execute are mutually exclusive")
    if not args.dry_run and not args.execute:
        args.dry_run = True
    matrix_path = args.matrix
    final_matrix = args.final_root / "final_matrix_v1.json"
    if final_matrix.exists() and matrix_path == MATRIX_DEFAULT:
        matrix_path = final_matrix
    command = build_command(matrix_path=matrix_path, final_root=args.final_root, cell_id=args.cell_id)
    verify_command = build_verify_command(matrix_path=matrix_path, final_root=args.final_root, cell_id=args.cell_id)
    if args.dry_run:
        print(shlex.join(command))
        print(shlex.join(verify_command))
        return 0
    completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
    if completed.returncode != 0:
        return completed.returncode
    verified = subprocess.run(verify_command, cwd=REPO_ROOT, check=False)
    return verified.returncode


if __name__ == "__main__":
    raise SystemExit(main())
