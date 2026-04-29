from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from ..run_context import RunContext
from .trainer import DetectorRunResult, train_detector
from .trainer import load_detector_examples
from .tfidf_lr import (
    train_length_only_lr_detector,
    train_tfidf_lr_char_detector,
    train_tfidf_lr_word_detector,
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
    for backend_name, result in backend_results.items():
        backend_dir = artifacts.detector_dir / backend_name
        _write_predictions_csv(backend_dir / "predictions.csv", result)
        context.write_yaml_file(backend_dir / "metrics.yaml", result.metrics)

    _write_predictions_csv(artifacts.detector_predictions, selected_result)
    context.write_yaml_file(artifacts.detector_metrics, selected_result.metrics)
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
