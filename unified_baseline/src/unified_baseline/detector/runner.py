from __future__ import annotations

import csv
import json
from pathlib import Path

from ..run_context import RunContext
from .trainer import DetectorRunResult, train_detector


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

    result = train_detector(
        config=context.config,
        detector_train_path=artifacts.detector_train,
        detector_test_path=artifacts.detector_test,
        work_dir=artifacts.detector_dir,
        logger=context.logger,
    )
    _write_predictions_csv(artifacts.detector_predictions, result)
    context.write_yaml_file(artifacts.detector_metrics, result.metrics)
    return result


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
