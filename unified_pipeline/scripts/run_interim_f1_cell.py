#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = REPO_ROOT / "unified_pipeline"
PRIMARY = PIPELINE_ROOT / "scripts" / "run_unified_primary.py"
VERIFY = PIPELINE_ROOT / "scripts" / "verify_interim_f1_cell.py"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one interim F1 matrix cell and verify it.")
    parser.add_argument("--matrix-spec", type=Path, required=True)
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing the pipeline.")
    parser.add_argument("--resume", action="store_true", help="Resume an existing run root.")
    args = parser.parse_args(argv)

    matrix_spec_path = _resolve_path(args.matrix_spec)
    matrix = _load_json(matrix_spec_path)
    cell = _find_cell(matrix, args.cell_id)
    command = _build_pipeline_command(matrix, cell, resume=args.resume)
    verify_command = _build_verify_command(matrix, cell, matrix_spec_path=matrix_spec_path)

    print("pipeline_command=" + shlex.join(command))
    print("verify_command=" + shlex.join(verify_command))
    if args.dry_run:
        return 0

    completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
    if completed.returncode != 0:
        _update_provenance_outcome(cell, matrix, final_run_outcome="pipeline_failed", final_verifier_outcome=None)
        return completed.returncode
    verified = subprocess.run(verify_command, cwd=REPO_ROOT, check=False)
    _update_provenance_outcome(
        cell,
        matrix,
        final_run_outcome="verified" if verified.returncode == 0 else "verification_failed",
        final_verifier_outcome="pass" if verified.returncode == 0 else "fail",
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


def _update_provenance_outcome(
    cell: dict[str, Any],
    matrix: dict[str, Any],
    *,
    final_run_outcome: str,
    final_verifier_outcome: str | None,
) -> None:
    provenance_path = _resolve_path(Path(matrix["output_root"])) / str(cell["run_id"]) / "config" / "provenance.json"
    if not provenance_path.exists():
        return
    payload = json.loads(provenance_path.read_text(encoding="utf-8"))
    from datetime import datetime, timezone

    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["final_run_outcome"] = final_run_outcome
    payload["final_verifier_outcome"] = final_verifier_outcome
    payload["matrix"] = {
        "matrix_id": matrix.get("matrix_id"),
        "experiment": matrix.get("experiment"),
        "cell_id": cell.get("cell_id"),
        "condition": cell.get("condition"),
        "generator_backend": cell.get("generator_backend"),
        "run_mode": matrix.get("run_mode", cell.get("run_mode")),
        "output_root": matrix.get("output_root"),
        "expected_counts": cell.get("expected_counts"),
        "retry_policy": matrix.get("retry_policy"),
        "required_stage_contract": matrix.get("required_stage_contract"),
        "prompt_config_paths": {
            "generation": cell.get("gen_prompt_config"),
            "single_judge": cell.get("single_judge_prompt_config"),
            "pairwise_judge": cell.get("pairwise_judge_prompt_config"),
        },
        "split_contract": {
            "human_dataset": cell.get("human_dataset"),
            "split_manifest": cell.get("split_manifest"),
            "expected_counts": cell.get("expected_counts"),
        },
    }
    provenance_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
