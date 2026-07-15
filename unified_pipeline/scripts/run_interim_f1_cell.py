#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = REPO_ROOT / "unified_pipeline"
SRC_DIR = PIPELINE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.provenance import (
    MATRIX_CONTRACT_ENV,
    build_matrix_contract,
    upsert_matrix_provenance,
)

PRIMARY = PIPELINE_ROOT / "scripts" / "run_unified_primary.py"
VERIFY = PIPELINE_ROOT / "scripts" / "verify_interim_f1_cell.py"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one interim F1 matrix cell and verify it.")
    parser.add_argument("--matrix-spec", type=Path, required=True)
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing the pipeline.")
    parser.add_argument("--resume", action="store_true", help="Resume an existing run root.")
    parser.add_argument(
        "--finalize-provenance-only",
        action="store_true",
        help="Update only matrix/provenance lifecycle fields for an existing run root.",
    )
    parser.add_argument(
        "--final-run-outcome",
        choices=("running", "pipeline_failed", "pipeline_succeeded", "verified", "verification_failed"),
    )
    parser.add_argument("--final-verifier-outcome", choices=("pass", "fail", "none"))
    args = parser.parse_args(argv)

    matrix_spec_path = _resolve_path(args.matrix_spec)
    matrix = _load_json(matrix_spec_path)
    cell = _find_cell(matrix, args.cell_id)
    command = _build_pipeline_command(matrix, cell, resume=args.resume)
    verify_command = _build_verify_command(matrix, cell, matrix_spec_path=matrix_spec_path)
    matrix_contract = build_matrix_contract(matrix=matrix, cell=cell)
    run_mode = str(matrix.get("run_mode", cell.get("run_mode", "full")))
    provenance_path = _provenance_path(matrix, cell)

    print("pipeline_command=" + shlex.join(command))
    print("verify_command=" + shlex.join(verify_command))
    if args.dry_run:
        return 0
    if args.finalize_provenance_only:
        if args.final_run_outcome is None:
            parser.error("--finalize-provenance-only requires --final-run-outcome")
        verifier_outcome = None if args.final_verifier_outcome in {None, "none"} else args.final_verifier_outcome
        _write_matrix_provenance(
            provenance_path,
            matrix_contract=matrix_contract,
            run_id=str(cell["run_id"]),
            run_mode=run_mode,
            final_run_outcome=args.final_run_outcome,
            final_verifier_outcome=verifier_outcome,
            completed=args.final_run_outcome != "running",
        )
        return 0

    _write_matrix_provenance(
        provenance_path,
        matrix_contract=matrix_contract,
        run_id=str(cell["run_id"]),
        run_mode=run_mode,
        final_run_outcome="running",
        final_verifier_outcome=None,
        completed=False,
    )

    env = dict(os.environ)
    env[MATRIX_CONTRACT_ENV] = json.dumps(matrix_contract, sort_keys=True, ensure_ascii=False)
    completed = subprocess.run(command, cwd=REPO_ROOT, check=False, env=env)
    if completed.returncode != 0:
        _write_matrix_provenance(
            provenance_path,
            matrix_contract=matrix_contract,
            run_id=str(cell["run_id"]),
            run_mode=run_mode,
            final_run_outcome="pipeline_failed",
            final_verifier_outcome=None,
            completed=True,
        )
        return completed.returncode
    _write_matrix_provenance(
        provenance_path,
        matrix_contract=matrix_contract,
        run_id=str(cell["run_id"]),
        run_mode=run_mode,
        final_run_outcome="pipeline_succeeded",
        final_verifier_outcome=None,
        completed=True,
    )
    verified = subprocess.run(verify_command, cwd=REPO_ROOT, check=False, env=env)
    _write_matrix_provenance(
        provenance_path,
        matrix_contract=matrix_contract,
        run_id=str(cell["run_id"]),
        run_mode=run_mode,
        final_run_outcome="verified" if verified.returncode == 0 else "verification_failed",
        final_verifier_outcome="pass" if verified.returncode == 0 else "fail",
        completed=True,
    )
    return verified.returncode


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def _find_cell(matrix: dict[str, Any], cell_id: str) -> dict[str, Any]:
    for cell in matrix.get("cells", []):
        if isinstance(cell, dict) and cell.get("cell_id") == cell_id:
            return cell
    raise ValueError(f"cell_id not found in matrix spec: {cell_id}")


def _build_pipeline_command(matrix: dict[str, Any], cell: dict[str, Any], *, resume: bool) -> list[str]:
    common = matrix["common_cli"]
    retry = matrix["retry_policy"]
    python_executable = str(matrix["python_executable"])
    out_root = _resolve_path(Path(matrix["output_root"]))
    command = [
        python_executable,
        str(PRIMARY),
        "--run_id",
        str(cell["run_id"]),
        "--language",
        str(cell["language"]),
        "--domain",
        str(cell["domain"]),
        "--human_dataset",
        str(_resolve_path(Path(cell["human_dataset"]))),
        "--split_manifest",
        str(_resolve_path(Path(cell["split_manifest"]))),
        "--gen_prompt_config",
        str(_resolve_path(Path(cell["gen_prompt_config"]))),
        "--single_judge_prompt_config",
        str(_resolve_path(Path(cell["single_judge_prompt_config"]))),
        "--pairwise_judge_prompt_config",
        str(_resolve_path(Path(cell["pairwise_judge_prompt_config"]))),
        "--generator_backend",
        str(cell["generator_backend"]),
        "--judge_backend",
        str(cell["generator_backend"]),
        "--single_judge_backend",
        str(cell["generator_backend"]),
        "--pairwise_judge_backend",
        str(cell["generator_backend"]),
        "--out_root",
        str(out_root),
        "--backend_device",
        str(common["backend_device"]),
        "--generator_temperature",
        str(common["generator_temperature"]),
        "--generator_top_p",
        str(common["generator_top_p"]),
        "--generator_max_new_tokens",
        str(common["generator_max_new_tokens"]),
        "--judge_temperature",
        str(common["judge_temperature"]),
        "--judge_top_p",
        str(common["judge_top_p"]),
        "--judge_max_new_tokens",
        str(common["judge_max_new_tokens"]),
        "--k_match",
        str(common["k_match"]),
        "--pairwise_control_max_logical",
        str(common["pairwise_control_max_logical"]),
        "--seed",
        str(common["seed"]),
        "--num_workers",
        str(common["num_workers"]),
        "--test_retest_fraction",
        str(common["test_retest_fraction"]),
        "--length_match_mode",
        str(retry["length_match_mode"]),
        "--length_match_reference_split",
        str(retry["length_match_reference_split"]),
        "--length_match_enforcement",
        str(retry["length_match_enforcement"]),
        "--length_match_max_attempts",
        str(retry["length_match_max_attempts"]),
        "--generated_text_wrapper_policy",
        str(retry["generated_text_wrapper_policy"]),
        "--run_mode",
        str(matrix.get("run_mode", cell.get("run_mode", "full"))),
        "--detector_backend",
        str(matrix["detector_backend"]),
        "--stop_after",
        str(matrix["stop_after"]),
        "--skip_single_judge",
        "--skip_pairwise",
    ]
    if bool(retry.get("length_match_accept_best_on_failure")):
        command.append("--length_match_accept_best_on_failure")
    else:
        command.append("--no_length_match_accept_best_on_failure")
    if resume:
        command.append("--resume")
    return command


def _build_verify_command(matrix: dict[str, Any], cell: dict[str, Any], *, matrix_spec_path: Path) -> list[str]:
    python_executable = str(matrix["python_executable"])
    out_root = _resolve_path(Path(matrix["output_root"]))
    run_root = out_root / str(cell["run_id"])
    report_dir = run_root / "verification"
    return [
        python_executable,
        str(VERIFY),
        "--run-root",
        str(run_root),
        "--matrix-spec",
        str(matrix_spec_path),
        "--cell-id",
        str(cell["cell_id"]),
        "--json-report",
        str(report_dir / "cell_verification.json"),
        "--text-report",
        str(report_dir / "cell_verification.txt"),
    ]


def _resolve_path(path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def _provenance_path(matrix: dict[str, Any], cell: dict[str, Any]) -> Path:
    return _resolve_path(Path(matrix["output_root"])) / str(cell["run_id"]) / "config" / "provenance.json"


def _write_matrix_provenance(
    provenance_path: Path,
    *,
    matrix_contract: dict[str, Any],
    run_id: str,
    run_mode: str,
    final_run_outcome: str,
    final_verifier_outcome: str | None,
    completed: bool,
) -> None:
    upsert_matrix_provenance(
        provenance_path,
        matrix_contract=matrix_contract,
        repo_root=REPO_ROOT,
        run_id=run_id,
        run_mode=run_mode,
        final_run_outcome=final_run_outcome,
        final_verifier_outcome=final_verifier_outcome,
        completed=completed,
    )


if __name__ == "__main__":
    raise SystemExit(main())
