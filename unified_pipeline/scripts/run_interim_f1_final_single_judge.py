#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = REPO_ROOT / "unified_pipeline"
SRC_DIR = PIPELINE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.data.schema import EVAL_INPUT_REVIEW_COLUMNS, load_eval_input_review_rows
from unified_baseline.judges.backend_registry import SingleJudgeRequest, get_judge_backend
from unified_baseline.judges.metrics import compute_single_judge_metrics
from unified_baseline.judges.prompt_loader import load_single_judge_prompt
from unified_baseline.judges.single_runner import (
    _build_prediction_row,
    _build_prompt_messages,
    _write_predictions_csv,
    parse_single_judge_output,
)
from unified_baseline.runtime.local_generation import resolve_effective_generation_settings


RUNNER = PIPELINE_ROOT / "scripts" / "run_unified_primary.py"
FINAL_ROOT_DEFAULT = PIPELINE_ROOT / "runs" / "interim_f1_final_matrix_v1"
SMOKE_ROOT_DEFAULT = PIPELINE_ROOT / "runs" / "interim_f1_final_single_judge_smoke_v1"
MATRIX_DEFAULT = PIPELINE_ROOT / "configs" / "interim_f1" / "full_matrix_v2.json"
FINAL_MATRIX_HASH = "f5f4da52024c1fcd6bd7844e6e1cd4db916bc1c7b15573090e4661a6bc5369f7"
SMOKE_CELL_IDS = ("english_qwen3", "nepali_fs2_qwen3")


def final_run_id(cell_id: str) -> str:
    return f"interim_f1_{cell_id}_final_matrix_v1"


def smoke_run_id(cell_id: str, judge_backend: str) -> str:
    return f"interim_f1_{cell_id}_{judge_backend}_single_judge_smoke_v1"


def _load_matrix(matrix_path: Path) -> dict:
    return json.loads(matrix_path.read_text(encoding="utf-8"))


def _cell_by_id(matrix: dict, cell_id: str) -> dict:
    for cell in matrix.get("cells", []):
        if cell.get("cell_id") == cell_id:
            return cell
    raise ValueError(f"unknown cell_id: {cell_id}")


def selected_mapping_hash(final_root: Path, cell_id: str) -> str:
    path = final_root / final_run_id(cell_id) / "config" / "final_materialization_provenance.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return str(payload.get("selected_mapping_hash") or "")


def _resolve_matrix(matrix_arg: Path, final_root: Path) -> Path:
    final_matrix = final_root / "final_matrix_v1.json"
    if final_matrix.exists() and matrix_arg == MATRIX_DEFAULT:
        return final_matrix
    return matrix_arg


def _judge_backend(cell: dict) -> str:
    return str(cell.get("single_judge_backend") or cell.get("judge_backend") or "qwen35")


def build_full_command(*, matrix_path: Path, final_root: Path, cell_id: str) -> list[str]:
    matrix = _load_matrix(matrix_path)
    cell = _cell_by_id(matrix, cell_id)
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
        _judge_backend(cell),
        "--single_judge_backend",
        _judge_backend(cell),
        "--pairwise_judge_backend",
        str(cell.get("pairwise_judge_backend") or cell.get("judge_backend") or _judge_backend(cell)),
        "--out_root",
        str(final_root),
        "--resume",
        "--start_from",
        "single_judge",
        "--stop_after",
        "aggregate",
        "--detector_backend",
        "tfidf_lr_word_char",
        "--backend_device",
        "cuda",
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


def _sample_balanced_rows(source_path: Path, *, per_label: int) -> list[dict[str, str]]:
    with source_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected: list[dict[str, str]] = []
    for label in ("human", "generated"):
        label_rows = [row for row in rows if row.get("label") == label]
        if len(label_rows) < per_label:
            raise ValueError(f"not enough {label!r} rows in {source_path}: need {per_label}, found {len(label_rows)}")
        selected.extend(label_rows[:per_label])
    return selected


def _write_smoke_input(path: Path, rows: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EVAL_INPUT_REVIEW_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in EVAL_INPUT_REVIEW_COLUMNS})


def execute_smoke(*, matrix_path: Path, final_root: Path, smoke_root: Path, cell_id: str, per_label: int) -> int:
    matrix = _load_matrix(matrix_path)
    cell = _cell_by_id(matrix, cell_id)
    backend_name = _judge_backend(cell)
    source_input = final_root / final_run_id(cell_id) / "eval_inputs" / "single_judge_test.csv"
    run_root = smoke_root / smoke_run_id(cell_id, backend_name)
    smoke_input = run_root / "eval_inputs" / "single_judge_test.csv"
    predictions_path = run_root / "single_judge" / "predictions.csv"
    metrics_path = run_root / "single_judge" / "metrics.yaml"
    checkpoint_path = run_root / "single_judge" / "checkpoint.json"

    if not smoke_input.exists():
        _write_smoke_input(smoke_input, _sample_balanced_rows(source_input, per_label=per_label))
    rows = load_eval_input_review_rows(smoke_input, expected_split="test", expected_labels=("human", "generated"))
    prompt = load_single_judge_prompt(Path(cell["single_judge_prompt_config"]), language=str(cell["language"]))
    common = matrix.get("common_cli") or {}
    generation_settings = resolve_effective_generation_settings(
        prompt_generation_params=prompt.generation_params,
        fallback_temperature=float(common.get("judge_temperature", 0.0)),
        fallback_top_p=float(common.get("judge_top_p", 1.0)),
        fallback_max_new_tokens=int(common.get("judge_max_new_tokens", 512)),
    )
    backend = get_judge_backend(backend_name, device_preference="cuda")
    predictions = []
    if predictions_path.exists():
        raise RuntimeError(f"smoke predictions already exist; refusing to overwrite {predictions_path}")
    for row in rows:
        request = SingleJudgeRequest(
            prompt=prompt,
            messages=_build_prompt_messages(prompt, row),
            row=row,
            judge_backend=backend_name,
            seed=int(common.get("seed", 12345)),
            temperature=generation_settings.temperature,
            top_p=generation_settings.top_p,
            max_new_tokens=generation_settings.max_new_tokens,
            thinking_enabled=False,
            structured_output=prompt.output_format == "json",
            extra_generation_params=dict(generation_settings.extra_generation_params),
        )
        raw_output = backend.judge(request)
        parsed = parse_single_judge_output(raw_output, prompt=prompt, thinking_enabled=False)
        predictions.append(_build_prediction_row(row=row, parsed=parsed, raw_output=raw_output, judge_backend=backend.name, prompt=prompt))
        _write_predictions_csv(predictions_path, predictions)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "scope": "smoke",
                    "cell_id": cell_id,
                    "judge_backend": backend.name,
                    "input_count": len(rows),
                    "prediction_count": len(predictions),
                    "complete": len(predictions) == len(rows),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    metrics = compute_single_judge_metrics(
        [prediction.label_id for prediction in predictions],
        [prediction.prob_generated for prediction in predictions],
        threshold=prompt.default_threshold,
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def _validate_hashes(final_root: Path, cell_ids: Iterable[str], expected_hash: str) -> None:
    for cell_id in cell_ids:
        actual = selected_mapping_hash(final_root, cell_id)
        if actual != expected_hash:
            raise SystemExit(
                f"selected mapping hash mismatch for {cell_id}: expected {expected_hash}, actual {actual}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or dry-run final single-judge workflows.")
    parser.add_argument("--matrix", type=Path, default=MATRIX_DEFAULT)
    parser.add_argument("--final-root", type=Path, default=FINAL_ROOT_DEFAULT)
    parser.add_argument("--smoke-root", type=Path, default=SMOKE_ROOT_DEFAULT)
    parser.add_argument("--scope", choices=("smoke", "full"), required=True)
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--expected-mapping-hash", default=FINAL_MATRIX_HASH)
    parser.add_argument("--smoke-per-label", type=int, default=2)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if sum(bool(flag) for flag in (args.dry_run, args.execute, args.validate_only)) > 1:
        parser.error("--dry-run, --execute, and --validate-only are mutually exclusive")
    if not args.dry_run and not args.execute and not args.validate_only:
        args.dry_run = True

    matrix_path = _resolve_matrix(args.matrix, args.final_root)
    matrix = _load_matrix(matrix_path)
    _cell_by_id(matrix, args.cell_id)
    _validate_hashes(args.final_root, [args.cell_id], args.expected_mapping_hash)

    if args.scope == "smoke" and args.cell_id not in SMOKE_CELL_IDS:
        raise SystemExit(f"smoke scope is limited to representative cells: {', '.join(SMOKE_CELL_IDS)}")

    if args.scope == "full":
        command = build_full_command(matrix_path=matrix_path, final_root=args.final_root, cell_id=args.cell_id)
        if args.dry_run or args.validate_only:
            print(shlex.join(command))
            return 0
        return subprocess.run(command, cwd=REPO_ROOT, check=False).returncode

    if args.dry_run or args.validate_only:
        print(
            "single-judge smoke:",
            f"cell_id={args.cell_id}",
            f"smoke_root={args.smoke_root}",
            f"per_label={args.smoke_per_label}",
            f"matrix={matrix_path}",
        )
        return 0
    return execute_smoke(
        matrix_path=matrix_path,
        final_root=args.final_root,
        smoke_root=args.smoke_root,
        cell_id=args.cell_id,
        per_label=args.smoke_per_label,
    )


if __name__ == "__main__":
    raise SystemExit(main())
