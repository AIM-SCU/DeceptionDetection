from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

from ..data.schema import EVAL_INPUT_REVIEW_COLUMNS
from ..run_context import RunContext
from .trainer import DetectorRunResult, train_detector
from .trainer import load_detector_examples
from .tfidf_lr import (
    train_length_only_lr_detector,
    train_tfidf_lr_char_detector,
    train_tfidf_lr_word_detector,
)


DETECTOR_SCOREBOARD_COLUMNS: tuple[str, ...] = (
    "run_id",
    "detector_backend",
    "detector_backend_family",
    "analyzer",
    "ngram_range",
    "train_fraction",
    "seed",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "tn",
    "fp",
    "fn",
    "tp",
    "n_train",
    "n_test",
    "n_train_real",
    "n_train_ai",
    "n_test_real",
    "n_test_ai",
    "predictions_path",
    "metrics_path",
    "coefficients_path",
)

DETECTOR_ABLATION_COLUMNS: tuple[str, ...] = (
    "detector_backend",
    "train_fraction",
    "seed",
    "n_train",
    "n_train_real",
    "n_train_ai",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "tn",
    "fp",
    "fn",
    "tp",
    "metrics_path",
)


DETECTOR_PREDICTION_COLUMNS: tuple[str, ...] = (
    "review_id",
    "text",
    "label",
    "label_id",
    "pred_label",
    "pred_label_id",
    "prob_human",
    "prob_generated",
    "split",
    "language",
    "domain",
    "sentiment",
    "source",
)


def run_detector_stage(context: RunContext) -> DetectorRunResult:
    artifacts = context.artifacts
    _ensure_detector_inputs_exist(artifacts.detector_train, artifacts.detector_test)
    _ensure_detector_gate_valid(artifacts.detector_leakage_report)

    selected_result, backend_results, summary = _run_selected_detector_backends(context)
    scoreboard_rows: list[dict[str, Any]] = []
    for backend_name, result in backend_results.items():
        backend_dir = artifacts.detector_dir / backend_name
        predictions_path = backend_dir / "predictions.csv"
        metrics_path = backend_dir / "metrics.yaml"
        _write_predictions_csv(predictions_path, result)
        context.write_yaml_file(metrics_path, result.metrics)
        scoreboard_rows.append(
            _build_scoreboard_row(
                context=context,
                backend_name=backend_name,
                result=result,
                predictions_path=predictions_path,
                metrics_path=metrics_path,
                train_fraction=1.0,
                seed=context.config.seed,
            )
        )

    _write_predictions_csv(artifacts.detector_predictions, selected_result)
    context.write_yaml_file(artifacts.detector_metrics, selected_result.metrics)
    ablation_rows = _run_sklearn_train_fraction_ablations(context, backend_plan=tuple(backend_results))
    _write_scoreboard_csv(artifacts.detector_scoreboard, scoreboard_rows)
    _write_ablation_csv(artifacts.detector_train_fraction_ablation, ablation_rows)
    summary["scoreboard_path"] = str(artifacts.detector_scoreboard)
    summary["train_fraction_ablation_path"] = str(artifacts.detector_train_fraction_ablation)
    summary["scoreboard_rows"] = scoreboard_rows
    summary["train_fraction_ablation_rows"] = ablation_rows
    context.write_yaml_file(artifacts.detector_summary, summary)
    return selected_result


def _run_selected_detector_backends(context: RunContext) -> tuple[DetectorRunResult, dict[str, DetectorRunResult], dict[str, Any]]:
    config = context.config
    artifacts = context.artifacts
    requested_backend = config.detector_backend
    backend_plan = _detector_backend_plan(requested_backend)
    backend_results: dict[str, DetectorRunResult] = {}

    for backend_name in backend_plan:
        if backend_name == "xlmr":
            result = train_detector(
                config=config,
                detector_train_path=artifacts.detector_train,
                detector_test_path=artifacts.detector_test,
                work_dir=artifacts.detector_dir,
                logger=context.logger,
            )
            result = _with_xlmr_metadata(result, artifacts.detector_train, artifacts.detector_test)
        elif backend_name == "tfidf_lr_word":
            result = train_tfidf_lr_word_detector(
                artifacts.detector_train,
                artifacts.detector_test,
                config,
                artifacts.detector_dir / backend_name,
            )
            if requested_backend == "tfidf_lr":
                result.metrics["requested_detector_backend"] = "tfidf_lr"
                result.metrics["detector_backend_alias_resolved_to"] = "tfidf_lr_word"
        elif backend_name == "tfidf_lr_char":
            result = train_tfidf_lr_char_detector(
                artifacts.detector_train,
                artifacts.detector_test,
                config,
                artifacts.detector_dir / backend_name,
            )
        elif backend_name == "length_only_lr":
            result = train_length_only_lr_detector(
                artifacts.detector_train,
                artifacts.detector_test,
                config,
                artifacts.detector_dir / backend_name,
            )
        else:  # pragma: no cover - protected by _detector_backend_plan.
            raise ValueError(f"unsupported detector backend in execution plan: {backend_name!r}")
        backend_results[backend_name] = result

    selected_backend = _selected_legacy_backend(requested_backend, backend_plan)
    summary = {
        "requested_detector_backend": requested_backend,
        "selected_legacy_backend": selected_backend,
        "executed_backends": list(backend_results.keys()),
        "backend_output_dirs": {
            backend_name: str(artifacts.detector_dir / backend_name)
            for backend_name in backend_results
        },
        "alias_map": {"tfidf_lr": "tfidf_lr_word"},
        "legacy_predictions_path": str(artifacts.detector_predictions),
        "legacy_metrics_path": str(artifacts.detector_metrics),
    }
    return backend_results[selected_backend], backend_results, summary


def _detector_backend_plan(detector_backend: str) -> tuple[str, ...]:
    if detector_backend == "xlmr":
        return ("xlmr",)
    if detector_backend in {"tfidf_lr", "tfidf_lr_word"}:
        return ("tfidf_lr_word",)
    if detector_backend == "tfidf_lr_char":
        return ("tfidf_lr_char",)
    if detector_backend == "tfidf_lr_word_char":
        return ("tfidf_lr_word", "tfidf_lr_char")
    if detector_backend == "length_only_lr":
        return ("length_only_lr",)
    if detector_backend == "both":
        return ("xlmr", "tfidf_lr_word")
    if detector_backend == "all":
        return ("xlmr", "tfidf_lr_word", "tfidf_lr_char", "length_only_lr")
    raise ValueError(f"unsupported detector_backend: {detector_backend!r}")


def _selected_legacy_backend(requested_backend: str, backend_plan: tuple[str, ...]) -> str:
    if requested_backend in {"xlmr", "both", "all"}:
        return "xlmr"
    return backend_plan[0]


def _with_xlmr_metadata(result: DetectorRunResult, detector_train_path: Path, detector_test_path: Path) -> DetectorRunResult:
    train_examples = load_detector_examples(detector_train_path, expected_split="train")
    test_examples = load_detector_examples(detector_test_path, expected_split="test")
    train_counts = _label_counts(train_examples)
    test_counts = _label_counts(test_examples)
    result.metrics.update(
        {
            "detector_backend": "xlmr",
            "detector_backend_family": "xlmr",
            "analyzer": "none",
            "ngram_range": None,
            "n_train": len(train_examples),
            "n_test": len(test_examples),
            "n_train_real": train_counts["human"],
            "n_train_ai": train_counts["generated"],
            "n_test_real": test_counts["human"],
            "n_test_ai": test_counts["generated"],
        }
    )
    return result


def _label_counts(examples) -> dict[str, int]:
    counts = {"human": 0, "generated": 0}
    for example in examples:
        counts[example.label] += 1
    return counts


def _run_sklearn_train_fraction_ablations(
    context: RunContext,
    *,
    backend_plan: tuple[str, ...],
) -> list[dict[str, Any]]:
    fractions = tuple(context.config.detector_train_fractions)
    if not fractions:
        return []
    seeds = tuple(context.config.detector_fraction_seeds) or (context.config.seed,)
    sklearn_backends = tuple(
        backend_name
        for backend_name in backend_plan
        if backend_name in {"tfidf_lr_word", "tfidf_lr_char", "length_only_lr"}
    )
    ablation_rows: list[dict[str, Any]] = []
    for backend_name in sklearn_backends:
        for fraction in fractions:
            for seed in seeds:
                output_dir = (
                    context.artifacts.detector_dir
                    / "ablations"
                    / backend_name
                    / f"fraction_{_format_fraction_for_path(fraction)}"
                    / f"seed_{seed}"
                )
                output_dir.mkdir(parents=True, exist_ok=True)
                sampled_train_path = output_dir / "sampled_detector_train.csv"
                sampled_count = stratified_sample_detector_train_csv(
                    context.artifacts.detector_train,
                    sampled_train_path,
                    fraction=fraction,
                    seed=seed,
                )
                if sampled_count == 0:
                    ablation_rows.append(
                        {
                            "detector_backend": backend_name,
                            "train_fraction": fraction,
                            "seed": seed,
                            "metrics_path": "",
                            "skip_reason": "sampled_train_empty",
                        }
                    )
                    continue
                result = _run_sklearn_backend(
                    backend_name,
                    train_csv=sampled_train_path,
                    test_csv=context.artifacts.detector_test,
                    config=context.config,
                    output_dir=output_dir,
                )
                predictions_path = output_dir / "predictions.csv"
                metrics_path = output_dir / "metrics.yaml"
                _write_predictions_csv(predictions_path, result)
                context.write_yaml_file(metrics_path, result.metrics)
                ablation_rows.append(
                    _build_ablation_row(
                        backend_name=backend_name,
                        result=result,
                        metrics_path=metrics_path,
                        train_fraction=fraction,
                        seed=seed,
                    )
                )
    return ablation_rows


def _run_sklearn_backend(
    backend_name: str,
    *,
    train_csv: Path,
    test_csv: Path,
    config,
    output_dir: Path,
) -> DetectorRunResult:
    if backend_name == "tfidf_lr_word":
        return train_tfidf_lr_word_detector(train_csv, test_csv, config, output_dir)
    if backend_name == "tfidf_lr_char":
        return train_tfidf_lr_char_detector(train_csv, test_csv, config, output_dir)
    if backend_name == "length_only_lr":
        return train_length_only_lr_detector(train_csv, test_csv, config, output_dir)
    raise ValueError(f"unsupported sklearn detector backend for ablation: {backend_name!r}")


def stratified_sample_detector_train_csv(
    train_csv: Path,
    output_csv: Path,
    *,
    fraction: float,
    seed: int,
) -> int:
    examples = load_detector_examples(train_csv, expected_split="train")
    by_label: dict[str, list[Any]] = {"human": [], "generated": []}
    for example in examples:
        by_label.setdefault(example.label, []).append(example)
    sampled = []
    rng = random.Random(seed)
    for label in sorted(by_label):
        label_examples = list(by_label[label])
        if not label_examples:
            continue
        rng.shuffle(label_examples)
        target_count = int(round(len(label_examples) * fraction))
        if fraction > 0:
            target_count = max(1, target_count)
        target_count = min(len(label_examples), target_count)
        sampled.extend(label_examples[:target_count])
    sampled.sort(key=lambda example: example.review_id)
    _write_detector_examples_as_eval_input_csv(output_csv, sampled)
    return len(sampled)


def _write_detector_examples_as_eval_input_csv(path: Path, examples) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EVAL_INPUT_REVIEW_COLUMNS))
        writer.writeheader()
        for example in examples:
            writer.writerow(
                {
                    "review_id": example.review_id,
                    "text": example.text,
                    "label": example.label,
                    "split": example.split,
                    "language": example.language,
                    "domain": example.domain,
                    "sentiment": example.sentiment,
                    "source": example.source,
                    "metadata_json": example.metadata_json,
                    "source_human_review_id": example.source_human_review_id,
                    "generator_backend": example.generator_backend,
                    "prompt_name": example.prompt_name,
                    "prompt_version": example.prompt_version,
                }
            )


def _build_scoreboard_row(
    *,
    context: RunContext,
    backend_name: str,
    result: DetectorRunResult,
    predictions_path: Path,
    metrics_path: Path,
    train_fraction: float,
    seed: int,
) -> dict[str, Any]:
    metrics = result.metrics
    coefficients_path = metrics_path.parent / "top_coefficients.csv"
    return {
        "run_id": context.config.run_id,
        "detector_backend": metrics.get("detector_backend") or backend_name,
        "detector_backend_family": metrics.get("detector_backend_family"),
        "analyzer": metrics.get("analyzer"),
        "ngram_range": _serialize_cell(metrics.get("ngram_range")),
        "train_fraction": train_fraction,
        "seed": seed,
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": metrics.get("f1"),
        "roc_auc": metrics.get("roc_auc", metrics.get("auroc")),
        "pr_auc": metrics.get("pr_auc"),
        "tn": _metric_value(metrics, "true_negative"),
        "fp": _metric_value(metrics, "false_positive"),
        "fn": _metric_value(metrics, "false_negative"),
        "tp": _metric_value(metrics, "true_positive"),
        "n_train": metrics.get("n_train"),
        "n_test": metrics.get("n_test"),
        "n_train_real": metrics.get("n_train_real"),
        "n_train_ai": metrics.get("n_train_ai"),
        "n_test_real": metrics.get("n_test_real"),
        "n_test_ai": metrics.get("n_test_ai"),
        "predictions_path": str(predictions_path),
        "metrics_path": str(metrics_path),
        "coefficients_path": str(coefficients_path) if coefficients_path.exists() else "",
    }


def _build_ablation_row(
    *,
    backend_name: str,
    result: DetectorRunResult,
    metrics_path: Path,
    train_fraction: float,
    seed: int,
) -> dict[str, Any]:
    metrics = result.metrics
    return {
        "detector_backend": metrics.get("detector_backend") or backend_name,
        "train_fraction": train_fraction,
        "seed": seed,
        "n_train": metrics.get("n_train"),
        "n_train_real": metrics.get("n_train_real"),
        "n_train_ai": metrics.get("n_train_ai"),
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": metrics.get("f1"),
        "roc_auc": metrics.get("roc_auc", metrics.get("auroc")),
        "pr_auc": metrics.get("pr_auc"),
        "tn": _metric_value(metrics, "true_negative"),
        "fp": _metric_value(metrics, "false_positive"),
        "fn": _metric_value(metrics, "false_negative"),
        "tp": _metric_value(metrics, "true_positive"),
        "metrics_path": str(metrics_path),
    }


def _write_scoreboard_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    _write_dict_rows_csv(path, fieldnames=DETECTOR_SCOREBOARD_COLUMNS, rows=rows)


def _write_ablation_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    _write_dict_rows_csv(path, fieldnames=DETECTOR_ABLATION_COLUMNS, rows=rows)


def _write_dict_rows_csv(path: Path, *, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _serialize_cell(row.get(field)) for field in fieldnames})


def _metric_value(metrics: dict[str, Any], key: str) -> Any:
    if key in metrics:
        return metrics.get(key)
    confusion_matrix = metrics.get("confusion_matrix")
    if isinstance(confusion_matrix, dict):
        return confusion_matrix.get(key)
    return None


def _serialize_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (tuple, list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _format_fraction_for_path(fraction: float) -> str:
    return f"{fraction:g}".replace(".", "p")


def _ensure_detector_inputs_exist(detector_train_path: Path, detector_test_path: Path) -> None:
    missing = [path for path in (detector_train_path, detector_test_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "missing detector eval-input artifacts: " + ", ".join(str(path) for path in missing)
        )


def _ensure_detector_gate_valid(report_path: Path) -> None:
    if not report_path.exists():
        return
    with report_path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    if report.get("detector_validity_status") == "invalid":
        reasons = ", ".join(str(reason) for reason in report.get("detector_validity_reasons", ()))
        raise ValueError(
            "detector stage refused to run because detector_leakage_report marks this run invalid"
            + (f": {reasons}" if reasons else "")
        )


def _write_predictions_csv(path: Path, result: DetectorRunResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(DETECTOR_PREDICTION_COLUMNS))
        writer.writeheader()
        for prediction in result.predictions:
            writer.writerow(
                {
                    "review_id": prediction.example.review_id,
                    "text": prediction.example.text,
                    "label": prediction.example.label,
                    "label_id": prediction.example.label_id,
                    "pred_label": prediction.pred_label,
                    "pred_label_id": prediction.pred_label_id,
                    "prob_human": prediction.prob_human,
                    "prob_generated": prediction.prob_generated,
                    "split": prediction.example.split,
                    "language": prediction.example.language,
                    "domain": prediction.example.domain,
                    "sentiment": prediction.example.sentiment,
                    "source": prediction.example.source,
                }
            )
