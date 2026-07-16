#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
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
    SINGLE_JUDGE_MAX_ATTEMPTS,
    _build_prediction_row,
    _build_prompt_messages,
    _write_predictions_csv,
    parse_single_judge_output,
)
from unified_baseline.runtime.local_generation import resolve_effective_generation_settings
from unified_baseline.runtime.model_registry import get_local_model_spec


FINAL_ROOT_DEFAULT = PIPELINE_ROOT / "runs" / "interim_f1_final_matrix_v1"
SMOKE_ROOT_DEFAULT = PIPELINE_ROOT / "runs" / "interim_f1_final_single_judge_smoke_v2"
FULL_ROOT_DEFAULT = PIPELINE_ROOT / "runs" / "interim_f1_final_single_judge_full_v2"
MATRIX_DEFAULT = PIPELINE_ROOT / "configs" / "interim_f1" / "full_matrix_v2.json"
FINAL_MATRIX_HASH = "f5f4da52024c1fcd6bd7844e6e1cd4db916bc1c7b15573090e4661a6bc5369f7"
SMOKE_CELL_IDS = ("english_qwen3", "nepali_fs2_qwen3")
JUDGE_BACKENDS = ("qwen35", "qwen3", "llama31")


def final_run_id(cell_id: str) -> str:
    return f"interim_f1_{cell_id}_final_matrix_v1"


def smoke_run_id(cell_id: str, judge_backend: str) -> str:
    return f"interim_f1_{cell_id}_{judge_backend}_single_judge_smoke_v2"


def judge_run_id(cell_id: str, judge_backend: str) -> str:
    return f"interim_f1_{cell_id}_{judge_backend}_single_judge_full_v2"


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


def _validate_judge_backend(judge_backend: str) -> str:
    if judge_backend not in JUDGE_BACKENDS:
        raise ValueError(f"unsupported final single-judge backend {judge_backend!r}; expected one of {JUDGE_BACKENDS}")
    return judge_backend


def judge_backend_report() -> dict[str, dict[str, str]]:
    report: dict[str, dict[str, str]] = {}
    for backend in JUDGE_BACKENDS:
        spec = get_local_model_spec(backend)
        report[backend] = {
            "backend": spec.backend_name,
            "model_path": str(spec.default_path),
            "loader_kind": spec.loader_kind,
            "expected_model_types": ",".join(spec.expected_model_types),
        }
    return report


def build_full_plan(*, matrix_path: Path, final_root: Path, output_root: Path, cell_id: str, judge_backend: str) -> dict[str, str]:
    judge_backend = _validate_judge_backend(judge_backend)
    matrix = _load_matrix(matrix_path)
    cell = _cell_by_id(matrix, cell_id)
    input_path = final_root / final_run_id(cell_id) / "eval_inputs" / "single_judge_test.csv"
    run_root = output_root / judge_run_id(cell_id, judge_backend)
    return {
        "cell_id": cell_id,
        "condition": str(cell.get("condition") or ""),
        "generator_backend": str(cell["generator_backend"]),
        "judge_backend": judge_backend,
        "run_id": judge_run_id(cell_id, judge_backend),
        "input_path": str(input_path),
        "output_root": str(output_root),
        "run_root": str(run_root),
        "prompt_config": str(cell["single_judge_prompt_config"]),
        "language": str(cell["language"]),
        "expected_rows": str((cell.get("expected_counts") or {}).get("single_input", "")),
        "is_self_judge": str(str(cell["generator_backend"]) == judge_backend).lower(),
    }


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


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _execute_rows(
    *,
    matrix_path: Path,
    final_root: Path,
    output_root: Path,
    cell_id: str,
    judge_backend: str,
    scope: str,
    input_path: Path,
) -> int:
    matrix = _load_matrix(matrix_path)
    cell = _cell_by_id(matrix, cell_id)
    backend_name = _validate_judge_backend(judge_backend)
    run_id = smoke_run_id(cell_id, backend_name) if scope == "smoke" else judge_run_id(cell_id, backend_name)
    run_root = output_root / run_id
    predictions_path = run_root / "single_judge" / "predictions.csv"
    metrics_path = run_root / "single_judge" / "metrics.yaml"
    checkpoint_path = run_root / "single_judge" / "checkpoint.json"
    provenance_path = run_root / "config" / "single_judge_provenance.json"

    rows = load_eval_input_review_rows(input_path, expected_split="test", expected_labels=("human", "generated"))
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
        raise RuntimeError(f"single-judge predictions already exist; refusing to overwrite {predictions_path}")
    _write_json(
        provenance_path,
        {
            "schema_version": 1,
            "scope": scope,
            "cell_id": cell_id,
            "condition": cell.get("condition"),
            "generator_backend": cell.get("generator_backend"),
            "judge_backend": backend_name,
            "judge_role": "primary" if backend_name == "qwen35" else "sensitivity",
            "single_judge_prompt_config": str(cell["single_judge_prompt_config"]),
            "single_judge_prompt_version": prompt.prompt_version,
            "source_final_root": str(final_root),
            "source_input": str(input_path),
            "positive_label": "generated",
            "threshold_rule": "ai_probability >= 0.5 -> generated",
            "pairwise_inference": "skipped",
            "model_spec": judge_backend_report()[backend_name],
        },
    )
    for row in rows:
        raw_output = ""
        parsed = None
        attempt_count = 0
        for attempt_count in range(1, SINGLE_JUDGE_MAX_ATTEMPTS + 1):
            request = SingleJudgeRequest(
                prompt=prompt,
                messages=_build_prompt_messages(prompt, row),
                row=row,
                judge_backend=backend_name,
                seed=int(common.get("seed", 12345)) + attempt_count - 1,
                temperature=generation_settings.temperature,
                top_p=generation_settings.top_p,
                max_new_tokens=generation_settings.max_new_tokens,
                thinking_enabled=False,
                structured_output=prompt.output_format == "json",
                extra_generation_params=dict(generation_settings.extra_generation_params),
            )
            raw_output = backend.judge(request)
            parsed = parse_single_judge_output(raw_output, prompt=prompt, thinking_enabled=False)
            if parsed.parse_success:
                break
        if parsed is None:
            raise RuntimeError(f"single-judge produced no attempts for review_id={row.review_id}")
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
        _write_predictions_csv(predictions_path, predictions)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "scope": scope,
                    "cell_id": cell_id,
                    "judge_backend": backend.name,
                    "input_count": len(rows),
                    "prediction_count": len(predictions),
                    "complete": len(predictions) == len(rows),
                    "max_attempts_per_row": SINGLE_JUDGE_MAX_ATTEMPTS,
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


def execute_smoke(
    *,
    matrix_path: Path,
    final_root: Path,
    smoke_root: Path,
    cell_id: str,
    judge_backend: str,
    per_label: int,
) -> int:
    source_input = final_root / final_run_id(cell_id) / "eval_inputs" / "single_judge_test.csv"
    run_root = smoke_root / smoke_run_id(cell_id, judge_backend)
    smoke_input = run_root / "eval_inputs" / "single_judge_test.csv"
    if not smoke_input.exists():
        _write_smoke_input(smoke_input, _sample_balanced_rows(source_input, per_label=per_label))
    return _execute_rows(
        matrix_path=matrix_path,
        final_root=final_root,
        output_root=smoke_root,
        cell_id=cell_id,
        judge_backend=judge_backend,
        scope="smoke",
        input_path=smoke_input,
    )


def execute_full(*, matrix_path: Path, final_root: Path, output_root: Path, cell_id: str, judge_backend: str) -> int:
    input_path = final_root / final_run_id(cell_id) / "eval_inputs" / "single_judge_test.csv"
    return _execute_rows(
        matrix_path=matrix_path,
        final_root=final_root,
        output_root=output_root,
        cell_id=cell_id,
        judge_backend=judge_backend,
        scope="full",
        input_path=input_path,
    )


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
    parser.add_argument("--output-root", type=Path, default=FULL_ROOT_DEFAULT)
    parser.add_argument("--scope", choices=("smoke", "full"), required=True)
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--judge-backend", choices=JUDGE_BACKENDS, default="qwen35")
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
    judge_backend = _validate_judge_backend(args.judge_backend)

    if args.scope == "smoke" and args.cell_id not in SMOKE_CELL_IDS:
        raise SystemExit(f"smoke scope is limited to representative cells: {', '.join(SMOKE_CELL_IDS)}")

    if args.scope == "full":
        plan = build_full_plan(
            matrix_path=matrix_path,
            final_root=args.final_root,
            output_root=args.output_root,
            cell_id=args.cell_id,
            judge_backend=judge_backend,
        )
        if args.dry_run or args.validate_only:
            print("single-judge full:", " ".join(f"{key}={value}" for key, value in plan.items()))
            return 0
        return execute_full(
            matrix_path=matrix_path,
            final_root=args.final_root,
            output_root=args.output_root,
            cell_id=args.cell_id,
            judge_backend=judge_backend,
        )

    if args.dry_run or args.validate_only:
        print(
            "single-judge smoke:",
            f"cell_id={args.cell_id}",
            f"judge_backend={judge_backend}",
            f"smoke_root={args.smoke_root}",
            f"per_label={args.smoke_per_label}",
            f"matrix={matrix_path}",
            f"model_path={judge_backend_report()[judge_backend]['model_path']}",
        )
        return 0
    return execute_smoke(
        matrix_path=matrix_path,
        final_root=args.final_root,
        smoke_root=args.smoke_root,
        cell_id=args.cell_id,
        judge_backend=judge_backend,
        per_label=args.smoke_per_label,
    )


if __name__ == "__main__":
    raise SystemExit(main())
