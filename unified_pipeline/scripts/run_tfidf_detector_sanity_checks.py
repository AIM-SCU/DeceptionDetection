#!/usr/bin/env python
"""Run diagnostic TF-IDF detector sanity checks on frozen detector inputs.

This is an analysis tool, not a production unified-pipeline stage. It reads a
completed run's detector_train.csv and detector_test.csv, never modifies the
source run, and reuses the same frozen detector test set across every condition
and seed. The generated label is the positive class. Small-data conditions
intentionally retain the production TF-IDF settings so edge cases are visible.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from statistics import stdev
from types import SimpleNamespace
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - JSON config fallback remains available.
    yaml = None

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.config import (  # noqa: E402
    DEFAULT_TFIDF_LOWERCASE,
    DEFAULT_TFIDF_LR_C,
    DEFAULT_TFIDF_LR_CLASS_WEIGHT,
    DEFAULT_TFIDF_LR_MAX_ITER,
    DEFAULT_TFIDF_MAX_DF,
    DEFAULT_TFIDF_MAX_FEATURES,
    DEFAULT_TFIDF_MIN_DF,
    DEFAULT_TFIDF_NGRAM_MAX,
    DEFAULT_TFIDF_NGRAM_MIN,
    DEFAULT_TFIDF_SUBLINEAR_TF,
)
from unified_baseline.detector.metrics import compute_detector_metrics  # noqa: E402
from unified_baseline.detector.tfidf_lr import (  # noqa: E402
    build_logistic_regression,
    build_tfidf_vectorizer,
)
from unified_baseline.detector.trainer import (  # noqa: E402
    DetectorExample,
    DetectorPrediction,
    load_detector_examples,
)
from unified_baseline.detector.xlmr_model import (  # noqa: E402
    DETECTOR_ID_TO_LABEL,
    DETECTOR_LABEL_TO_ID,
)


SCRIPT_SCHEMA_VERSION = "tfidf_detector_sanity_v1"
VALID_CONDITIONS = ("random", "shuffled", "small20", "full")
POSITIVE_LABEL_ID = DETECTOR_LABEL_TO_ID["generated"]
NEGATIVE_LABEL_ID = DETECTOR_LABEL_TO_ID["human"]

PREDICTION_COLUMNS = (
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
    "condition",
    "seed",
)

METRIC_COLUMNS = (
    "condition",
    "seed",
    "status",
    "train_row_count",
    "train_human_count",
    "train_generated_count",
    "test_row_count",
    "test_human_count",
    "test_generated_count",
    "test_human_proportion",
    "test_generated_proportion",
    "test_is_exactly_balanced",
    "allow_unbalanced_test",
    "true_positive",
    "false_positive",
    "true_negative",
    "false_negative",
    "accuracy",
    "balanced_accuracy",
    "generated_precision",
    "generated_recall",
    "generated_f1",
    "macro_f1",
    "auroc",
    "predicted_generated_rate",
    "train_review_id_hash",
    "train_text_hash",
    "train_label_hash",
    "shuffled_train_label_hash",
    "shuffled_label_assignment_changed",
    "label_counts_before",
    "label_counts_after",
    "selected_training_hash",
    "test_review_id_hash",
    "test_label_hash",
    "prediction_file",
    "selected_training_file",
    "error_type",
    "error_message",
)

SUMMARY_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "generated_f1",
    "auroc",
    "predicted_generated_rate",
)


class SanityCheckError(RuntimeError):
    """Raised for clear user-facing validation or execution failures."""


@dataclass(frozen=True, slots=True)
class InputBundle:
    run_root: Path
    train_csv: Path
    test_csv: Path
    train_examples: tuple[DetectorExample, ...]
    test_examples: tuple[DetectorExample, ...]
    train_csv_hash: str
    test_csv_hash: str
    test_review_id_hash: str
    test_label_hash: str


@dataclass(frozen=True, slots=True)
class DetectorSettings:
    values: dict[str, Any]
    provenance: dict[str, str]
    config_path: str | None


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    predictions: tuple[DetectorPrediction, ...]
    metrics: dict[str, Any]
    vocabulary: frozenset[str] | None = None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run standalone TF-IDF detector sanity checks on frozen detector inputs."
    )
    parser.add_argument("--run-root", required=True, type=Path, help="Completed unified run root.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New analysis output directory.")
    parser.add_argument("--seeds", default="1,2,3,4,5", help="Comma-separated integer seeds.")
    parser.add_argument("--small-per-class", default=10, type=int, help="Examples per class for small20.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output directory.")
    parser.add_argument("--config", type=Path, help="Optional resolved or experiment config path.")
    parser.add_argument(
        "--allow-unbalanced-test",
        action="store_true",
        help=(
            "Opt in to evaluating the frozen test set unchanged when post-integrity-filtered detector "
            "populations are not exactly 50/50. Both human and generated test classes are still required; "
            "only exact balance is waived."
        ),
    )
    parser.add_argument(
        "--conditions",
        default=",".join(VALID_CONDITIONS),
        help="Comma-separated subset of: " + ", ".join(VALID_CONDITIONS),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        run_sanity_checks(parse_args(argv))
    except SanityCheckError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def run_sanity_checks(args: argparse.Namespace) -> None:
    seeds = parse_seed_list(args.seeds)
    conditions = parse_conditions(args.conditions)
    if int(args.small_per_class) <= 0:
        raise SanityCheckError("--small-per-class must be positive")

    run_root = args.run_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    validate_output_dir(run_root=run_root, output_dir=output_dir, overwrite=bool(args.overwrite))
    allow_unbalanced_test = bool(getattr(args, "allow_unbalanced_test", False))
    bundle = load_and_validate_inputs(run_root, allow_unbalanced_test=allow_unbalanced_test)
    validate_small_sample_size(bundle.train_examples, int(args.small_per_class))
    detector_settings = load_detector_settings(args.config, run_root)

    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    (output_dir / "predictions").mkdir(parents=True, exist_ok=False)
    (output_dir / "selected_training_rows").mkdir(parents=True, exist_ok=True)

    metadata_payload = build_metadata(
        bundle=bundle,
        output_dir=output_dir,
        seeds=seeds,
        conditions=conditions,
        small_per_class=int(args.small_per_class),
        detector_settings=detector_settings,
        allow_unbalanced_test=allow_unbalanced_test,
    )
    write_json(output_dir / "run_metadata.json", metadata_payload)

    metric_rows: list[dict[str, Any]] = []
    for condition in conditions:
        for seed in seeds:
            metric_rows.append(
                run_condition_seed(
                    condition=condition,
                    seed=seed,
                    small_per_class=int(args.small_per_class),
                    bundle=bundle,
                    detector_settings=detector_settings,
                    output_dir=output_dir,
                    allow_unbalanced_test=allow_unbalanced_test,
                )
            )

    write_csv(output_dir / "per_seed_metrics.csv", METRIC_COLUMNS, metric_rows)
    write_csv(output_dir / "summary.csv", summary_columns(), summarize_metrics(metric_rows, conditions, seeds))


def parse_seed_list(raw: str) -> tuple[int, ...]:
    pieces = [piece.strip() for piece in str(raw).split(",") if piece.strip()]
    if not pieces:
        raise SanityCheckError("--seeds must include at least one integer")
    try:
        seeds = tuple(int(piece) for piece in pieces)
    except ValueError as exc:
        raise SanityCheckError("--seeds must be comma-separated integers") from exc
    if len(set(seeds)) != len(seeds):
        raise SanityCheckError("--seeds must contain unique integers")
    return seeds


def parse_conditions(raw: str) -> tuple[str, ...]:
    pieces = [piece.strip().casefold() for piece in str(raw).split(",") if piece.strip()]
    if not pieces:
        raise SanityCheckError("--conditions must include at least one condition")
    invalid = [condition for condition in pieces if condition not in VALID_CONDITIONS]
    if invalid:
        raise SanityCheckError(
            f"invalid condition(s): {', '.join(invalid)}; expected subset of {', '.join(VALID_CONDITIONS)}"
        )
    if len(set(pieces)) != len(pieces):
        raise SanityCheckError("--conditions must not repeat condition names")
    return tuple(pieces)


def validate_output_dir(*, run_root: Path, output_dir: Path, overwrite: bool) -> None:
    if not run_root.exists():
        raise SanityCheckError(f"--run-root does not exist: {run_root}")
    if output_dir == run_root or is_relative_to(output_dir, run_root):
        raise SanityCheckError("--output-dir must not be the source run root or inside the source run root")
    if is_relative_to(run_root, output_dir):
        raise SanityCheckError("--output-dir must not be an ancestor of the source run root")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise SanityCheckError(f"--output-dir exists and is nonempty; pass --overwrite to replace it: {output_dir}")


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def load_and_validate_inputs(run_root: Path, *, allow_unbalanced_test: bool = False) -> InputBundle:
    train_csv = run_root / "eval_inputs" / "detector_train.csv"
    test_csv = run_root / "eval_inputs" / "detector_test.csv"
    if not train_csv.exists():
        raise SanityCheckError(f"missing detector train CSV: {train_csv}")
    if not test_csv.exists():
        raise SanityCheckError(f"missing detector test CSV: {test_csv}")

    try:
        train_examples = load_detector_examples(train_csv, expected_split="train")
        test_examples = load_detector_examples(test_csv, expected_split="test")
    except Exception as exc:
        raise SanityCheckError(f"failed to load detector inputs: {exc}") from exc

    reject_train_test_review_id_overlap(train_examples, test_examples)
    require_both_classes(train_examples, "detector_train.csv")
    require_both_classes(test_examples, "detector_test.csv")
    test_counts = label_id_counts(test_examples)
    if test_counts[NEGATIVE_LABEL_ID] != test_counts[POSITIVE_LABEL_ID]:
        if not allow_unbalanced_test:
            raise SanityCheckError(
                "detector_test.csv must be exactly balanced unless --allow-unbalanced-test is supplied; "
                f"human={test_counts[NEGATIVE_LABEL_ID]}, generated={test_counts[POSITIVE_LABEL_ID]}"
            )

    return InputBundle(
        run_root=run_root,
        train_csv=train_csv,
        test_csv=test_csv,
        train_examples=tuple(train_examples),
        test_examples=tuple(test_examples),
        train_csv_hash=sha256_file(train_csv),
        test_csv_hash=sha256_file(test_csv),
        test_review_id_hash=hash_ordered_values(example.review_id for example in test_examples),
        test_label_hash=hash_ordered_values(example.label_id for example in test_examples),
    )


def require_both_classes(examples: Sequence[DetectorExample], name: str) -> None:
    labels = {example.label_id for example in examples}
    expected = {NEGATIVE_LABEL_ID, POSITIVE_LABEL_ID}
    if labels != expected:
        raise SanityCheckError(f"{name} must contain both human and generated labels")


def reject_train_test_review_id_overlap(
    train_examples: Sequence[DetectorExample],
    test_examples: Sequence[DetectorExample],
) -> None:
    train_ids = {example.review_id for example in train_examples}
    test_ids = {example.review_id for example in test_examples}
    overlap = sorted(train_ids & test_ids)
    if overlap:
        preview = ", ".join(overlap[:5])
        raise SanityCheckError(
            f"detector train/test review_id overlap detected: count={len(overlap)}; preview={preview}"
        )


def validate_small_sample_size(train_examples: Sequence[DetectorExample], small_per_class: int) -> None:
    counts = label_id_counts(train_examples)
    for label_id, label_name in DETECTOR_ID_TO_LABEL.items():
        if small_per_class > counts[int(label_id)]:
            raise SanityCheckError(
                f"--small-per-class={small_per_class} exceeds available {label_name} training rows "
                f"({counts[int(label_id)]})"
            )


def load_detector_settings(config_arg: Path | None, run_root: Path) -> DetectorSettings:
    config_path = resolve_config_path(config_arg, run_root)
    config_data = read_config_mapping(config_path) if config_path is not None else {}
    defaults = {
        "analyzer": "word",
        "tfidf_ngram_min": DEFAULT_TFIDF_NGRAM_MIN,
        "tfidf_ngram_max": DEFAULT_TFIDF_NGRAM_MAX,
        "tfidf_min_df": DEFAULT_TFIDF_MIN_DF,
        "tfidf_max_df": DEFAULT_TFIDF_MAX_DF,
        "tfidf_max_features": DEFAULT_TFIDF_MAX_FEATURES,
        "tfidf_lowercase": DEFAULT_TFIDF_LOWERCASE,
        "tfidf_sublinear_tf": DEFAULT_TFIDF_SUBLINEAR_TF,
        "tfidf_lr_c": DEFAULT_TFIDF_LR_C,
        "tfidf_lr_max_iter": DEFAULT_TFIDF_LR_MAX_ITER,
        "tfidf_lr_class_weight": DEFAULT_TFIDF_LR_CLASS_WEIGHT,
    }
    aliases = {
        "analyzer": ("tfidf_analyzer", "analyzer"),
        "tfidf_ngram_min": ("tfidf_ngram_min",),
        "tfidf_ngram_max": ("tfidf_ngram_max",),
        "tfidf_min_df": ("tfidf_min_df",),
        "tfidf_max_df": ("tfidf_max_df",),
        "tfidf_max_features": ("tfidf_max_features",),
        "tfidf_lowercase": ("tfidf_lowercase",),
        "tfidf_sublinear_tf": ("tfidf_sublinear_tf",),
        "tfidf_lr_c": ("tfidf_lr_c",),
        "tfidf_lr_max_iter": ("tfidf_lr_max_iter",),
        "tfidf_lr_class_weight": ("tfidf_lr_class_weight",),
    }
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for canonical_key, default_value in defaults.items():
        found = first_present(config_data, aliases[canonical_key])
        if found is None:
            values[canonical_key] = default_value
            provenance[canonical_key] = "current_default"
        else:
            values[canonical_key] = found
            provenance[canonical_key] = "run_configuration"

    values["analyzer"] = str(values["analyzer"]).strip().casefold()
    if values["analyzer"] != "word":
        raise SanityCheckError(f"this sanity script only supports word TF-IDF; config requested {values['analyzer']!r}")
    values["ngram_range"] = [int(values["tfidf_ngram_min"]), int(values["tfidf_ngram_max"])]
    values["positive_label"] = "generated"
    values["positive_label_id"] = POSITIVE_LABEL_ID
    values["logistic_regression_solver"] = "liblinear"
    values["random_seed_behavior"] = "per-condition seed is passed to LogisticRegression/random generators"
    provenance["logistic_regression_solver"] = "production_builder"
    provenance["positive_label"] = "production_label_mapping"
    provenance["random_seed_behavior"] = "sanity_script"
    return DetectorSettings(values=values, provenance=provenance, config_path=str(config_path) if config_path else None)


def resolve_config_path(config_arg: Path | None, run_root: Path) -> Path | None:
    if config_arg is not None:
        path = config_arg.expanduser().resolve()
        if not path.exists():
            raise SanityCheckError(f"--config does not exist: {path}")
        return path
    candidates = (
        run_root / "config" / "resolved_config.yaml",
        run_root / "config" / "resolved_config.yml",
        run_root / "config" / "resolved_config.json",
        run_root / "resolved_config.yaml",
        run_root / "resolved_config.yml",
        run_root / "resolved_config.json",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def read_config_mapping(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        if path.suffix.lower() == ".json" or yaml is None:
            payload = json.loads(text)
        else:
            payload = yaml.safe_load(text)
    except Exception as exc:
        raise SanityCheckError(f"failed to read config {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise SanityCheckError(f"config must contain a mapping: {path}")
    return flatten_mapping(payload)


def flatten_mapping(payload: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in payload.items():
        key_text = str(key)
        dotted = f"{prefix}.{key_text}" if prefix else key_text
        flattened[key_text] = value
        flattened[dotted] = value
        if isinstance(value, Mapping):
            flattened.update(flatten_mapping(value, dotted))
    return flattened


def first_present(config_data: Mapping[str, Any], keys: Sequence[str]) -> Any | None:
    for key in keys:
        if key in config_data and config_data[key] is not None:
            return config_data[key]
    return None


def run_condition_seed(
    *,
    condition: str,
    seed: int,
    small_per_class: int,
    bundle: InputBundle,
    detector_settings: DetectorSettings,
    output_dir: Path,
    allow_unbalanced_test: bool,
) -> dict[str, Any]:
    assert_frozen_test(bundle)
    base_row = base_metric_row(condition, seed, bundle, allow_unbalanced_test=allow_unbalanced_test)
    selected_file: Path | None = None
    selected_hash = ""
    train_for_counts: Sequence[DetectorExample] = bundle.train_examples
    row_extras: dict[str, Any] = {}
    try:
        train_examples = bundle.train_examples
        train_label_ids = [example.label_id for example in train_examples]

        if condition == "random":
            result = evaluate_random(bundle.test_examples, seed)
            train_for_counts = bundle.train_examples
        elif condition == "shuffled":
            row_extras.update(train_hash_extras(train_examples, train_label_ids))
            shuffled_labels = shuffled_label_ids(train_label_ids, seed)
            row_extras.update(
                {
                    "shuffled_train_label_hash": hash_ordered_values(shuffled_labels),
                    "shuffled_label_assignment_changed": any(
                        original != shuffled for original, shuffled in zip(train_label_ids, shuffled_labels)
                    ),
                    "label_counts_before": json.dumps(label_name_counts_from_ids(train_label_ids), sort_keys=True),
                    "label_counts_after": json.dumps(label_name_counts_from_ids(shuffled_labels), sort_keys=True),
                }
            )
            if not row_extras["shuffled_label_assignment_changed"]:
                raise SanityCheckError("shuffled labels did not change any row-label assignment")
            result = evaluate_trained(train_examples, shuffled_labels, bundle.test_examples, detector_settings, seed)
            train_for_counts = train_examples
        elif condition == "small20":
            selected_examples = sample_balanced_training_rows(bundle.train_examples, small_per_class, seed)
            train_for_counts = selected_examples
            selected_file = output_dir / "selected_training_rows" / f"small20_seed_{seed}.csv"
            write_selected_training_rows(selected_file, selected_examples)
            selected_hash = hash_ordered_values(example.review_id for example in selected_examples)
            row_extras.update(
                train_hash_extras(selected_examples, [example.label_id for example in selected_examples])
            )
            result = evaluate_trained(
                selected_examples,
                [example.label_id for example in selected_examples],
                bundle.test_examples,
                detector_settings,
                seed,
            )
        elif condition == "full":
            row_extras.update(train_hash_extras(train_examples, train_label_ids))
            result = evaluate_trained(train_examples, train_label_ids, bundle.test_examples, detector_settings, seed)
            train_for_counts = train_examples
        else:  # pragma: no cover - guarded by CLI validation.
            raise SanityCheckError(f"unknown condition: {condition}")

        prediction_file = output_dir / "predictions" / f"{condition}_seed_{seed}.csv"
        write_predictions(prediction_file, result.predictions, condition=condition, seed=seed)
        row = success_metric_row(
            base_row=base_row,
            metrics=result.metrics,
            train_examples=train_for_counts,
            prediction_file=prediction_file,
            selected_file=selected_file,
            output_dir=output_dir,
        )
        row.update(row_extras)
        row["selected_training_hash"] = selected_hash
        return normalize_metric_row(row)
    except Exception as exc:
        row = dict(base_row)
        train_counts = label_id_counts(train_for_counts)
        row.update(
            {
                "status": "failed",
                "train_row_count": len(train_for_counts),
                "train_human_count": train_counts[NEGATIVE_LABEL_ID],
                "train_generated_count": train_counts[POSITIVE_LABEL_ID],
                "selected_training_hash": selected_hash,
                "selected_training_file": selected_file.relative_to(output_dir).as_posix() if selected_file else "",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        )
        row.update(row_extras)
        return normalize_metric_row(row)


def train_hash_extras(examples: Sequence[DetectorExample], label_ids: Sequence[int]) -> dict[str, str]:
    return {
        "train_review_id_hash": hash_ordered_values(example.review_id for example in examples),
        "train_text_hash": hash_ordered_values(example.text for example in examples),
        "train_label_hash": hash_ordered_values(label_ids),
    }


def assert_frozen_test(bundle: InputBundle) -> None:
    if len(bundle.test_examples) != len(tuple(bundle.test_examples)):
        raise SanityCheckError("internal frozen test row count changed")
    if hash_ordered_values(example.review_id for example in bundle.test_examples) != bundle.test_review_id_hash:
        raise SanityCheckError("ordered frozen test review IDs changed")
    if hash_ordered_values(example.label_id for example in bundle.test_examples) != bundle.test_label_hash:
        raise SanityCheckError("ordered frozen test labels changed")


def evaluate_random(test_examples: Sequence[DetectorExample], seed: int) -> EvaluationResult:
    """Evaluate local seeded random probabilities without fitting a model."""

    rng = random.Random(seed)
    probabilities = [rng.random() for _ in test_examples]
    pred_label_ids = [POSITIVE_LABEL_ID if probability >= 0.5 else NEGATIVE_LABEL_ID for probability in probabilities]
    predictions = tuple(
        DetectorPrediction(
            example=example,
            pred_label=DETECTOR_ID_TO_LABEL[pred_label_id],
            pred_label_id=pred_label_id,
            prob_human=1.0 - probability,
            prob_generated=probability,
        )
        for example, probability, pred_label_id in zip(test_examples, probabilities, pred_label_ids)
    )
    metrics = compute_and_extend_metrics(
        test_examples=test_examples,
        pred_label_ids=pred_label_ids,
        prob_generated=probabilities,
    )
    return EvaluationResult(predictions=predictions, metrics=metrics, vocabulary=None)


def evaluate_trained(
    train_examples: Sequence[DetectorExample],
    train_label_ids: Sequence[int],
    test_examples: Sequence[DetectorExample],
    detector_settings: DetectorSettings,
    seed: int,
) -> EvaluationResult:
    """Fit production TF-IDF/LR builders on training text only, then transform the frozen test text."""

    if len(train_examples) != len(train_label_ids):
        raise SanityCheckError("training rows and labels must have the same length")
    config = detector_config_namespace(detector_settings.values, seed)
    vectorizer = build_tfidf_vectorizer(config, analyzer="word")
    classifier = build_logistic_regression(config)

    train_matrix = vectorizer.fit_transform([example.text for example in train_examples])
    test_matrix = vectorizer.transform([example.text for example in test_examples])
    classifier.fit(train_matrix, list(train_label_ids))

    probabilities = classifier.predict_proba(test_matrix)
    class_index = {int(label_id): index for index, label_id in enumerate(classifier.classes_)}
    generated_index = class_index[POSITIVE_LABEL_ID]
    human_index = class_index[NEGATIVE_LABEL_ID]
    pred_label_ids = [int(label_id) for label_id in classifier.predict(test_matrix)]
    prob_generated = [float(row[generated_index]) for row in probabilities]

    predictions = tuple(
        DetectorPrediction(
            example=example,
            pred_label=DETECTOR_ID_TO_LABEL[pred_label_id],
            pred_label_id=pred_label_id,
            prob_human=float(row[human_index]),
            prob_generated=float(row[generated_index]),
        )
        for example, row, pred_label_id in zip(test_examples, probabilities, pred_label_ids)
    )
    metrics = compute_and_extend_metrics(
        test_examples=test_examples,
        pred_label_ids=pred_label_ids,
        prob_generated=prob_generated,
    )
    return EvaluationResult(
        predictions=predictions,
        metrics=metrics,
        vocabulary=frozenset(str(term) for term in vectorizer.vocabulary_),
    )


def detector_config_namespace(settings: Mapping[str, Any], seed: int) -> SimpleNamespace:
    return SimpleNamespace(
        tfidf_ngram_min=int(settings["tfidf_ngram_min"]),
        tfidf_ngram_max=int(settings["tfidf_ngram_max"]),
        tfidf_min_df=int(settings["tfidf_min_df"]),
        tfidf_max_df=float(settings["tfidf_max_df"]),
        tfidf_max_features=none_or_int(settings["tfidf_max_features"]),
        tfidf_lowercase=bool(settings["tfidf_lowercase"]),
        tfidf_sublinear_tf=bool(settings["tfidf_sublinear_tf"]),
        tfidf_lr_c=float(settings["tfidf_lr_c"]),
        tfidf_lr_max_iter=int(settings["tfidf_lr_max_iter"]),
        tfidf_lr_class_weight=str(settings["tfidf_lr_class_weight"]),
        seed=int(seed),
    )


def none_or_int(value: Any) -> int | None:
    if value is None or str(value).strip().casefold() in {"", "none", "null"}:
        return None
    return int(value)


def compute_and_extend_metrics(
    *,
    test_examples: Sequence[DetectorExample],
    pred_label_ids: Sequence[int],
    prob_generated: Sequence[float],
) -> dict[str, Any]:
    true_label_ids = [example.label_id for example in test_examples]
    metrics = compute_detector_metrics(
        true_label_ids=true_label_ids,
        pred_label_ids=pred_label_ids,
        prob_generated=prob_generated,
    )
    tp = int(metrics["true_positive"])
    fp = int(metrics["false_positive"])
    tn = int(metrics["true_negative"])
    fn = int(metrics["false_negative"])
    generated_precision = float(metrics["precision"])
    generated_recall = float(metrics["recall"])
    generated_f1 = float(metrics["f1"])
    human_precision = safe_divide(tn, tn + fn)
    human_recall = safe_divide(tn, tn + fp)
    human_f1 = safe_divide(2.0 * human_precision * human_recall, human_precision + human_recall)
    metrics.update(
        {
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
            "balanced_accuracy": (generated_recall + human_recall) / 2.0,
            "generated_precision": generated_precision,
            "generated_recall": generated_recall,
            "generated_f1": generated_f1,
            "macro_f1": (generated_f1 + human_f1) / 2.0,
            "predicted_generated_rate": safe_divide(sum(1 for value in pred_label_ids if value == POSITIVE_LABEL_ID), len(pred_label_ids)),
        }
    )
    return metrics


def shuffled_label_ids(label_ids: Sequence[int], seed: int) -> list[int]:
    shuffled = list(label_ids)
    random.Random(seed).shuffle(shuffled)
    if Counter(shuffled) != Counter(label_ids):
        raise SanityCheckError("shuffled labels changed class counts")
    return shuffled


def sample_balanced_training_rows(
    train_examples: Sequence[DetectorExample],
    small_per_class: int,
    seed: int,
) -> tuple[DetectorExample, ...]:
    rng = random.Random(seed)
    selected: list[DetectorExample] = []
    for label_id in (NEGATIVE_LABEL_ID, POSITIVE_LABEL_ID):
        candidates = sorted(
            (example for example in train_examples if example.label_id == label_id),
            key=lambda example: example.review_id,
        )
        if len(candidates) < small_per_class:
            raise SanityCheckError(
                f"not enough {DETECTOR_ID_TO_LABEL[label_id]} training rows for small20: "
                f"requested {small_per_class}, found {len(candidates)}"
            )
        sampled = rng.sample(candidates, small_per_class)
        selected.extend(sorted(sampled, key=lambda example: example.review_id))
    return tuple(selected)


def base_metric_row(
    condition: str,
    seed: int,
    bundle: InputBundle,
    *,
    allow_unbalanced_test: bool,
) -> dict[str, Any]:
    train_counts = label_id_counts(bundle.train_examples)
    test_counts = label_id_counts(bundle.test_examples)
    balance = test_balance_fields(bundle.test_examples, allow_unbalanced_test=allow_unbalanced_test)
    return {
        "condition": condition,
        "seed": seed,
        "status": "success",
        "train_row_count": len(bundle.train_examples),
        "train_human_count": train_counts[NEGATIVE_LABEL_ID],
        "train_generated_count": train_counts[POSITIVE_LABEL_ID],
        "test_row_count": len(bundle.test_examples),
        "test_human_count": test_counts[NEGATIVE_LABEL_ID],
        "test_generated_count": test_counts[POSITIVE_LABEL_ID],
        **balance,
        "test_review_id_hash": bundle.test_review_id_hash,
        "test_label_hash": bundle.test_label_hash,
    }


def success_metric_row(
    *,
    base_row: Mapping[str, Any],
    metrics: Mapping[str, Any],
    train_examples: Sequence[DetectorExample],
    prediction_file: Path,
    selected_file: Path | None,
    output_dir: Path,
) -> dict[str, Any]:
    train_counts = label_id_counts(train_examples)
    row = dict(base_row)
    row.update(
        {
            "status": "success",
            "train_row_count": len(train_examples),
            "train_human_count": train_counts[NEGATIVE_LABEL_ID],
            "train_generated_count": train_counts[POSITIVE_LABEL_ID],
            "true_positive": metrics["true_positive"],
            "false_positive": metrics["false_positive"],
            "true_negative": metrics["true_negative"],
            "false_negative": metrics["false_negative"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "generated_precision": metrics["generated_precision"],
            "generated_recall": metrics["generated_recall"],
            "generated_f1": metrics["generated_f1"],
            "macro_f1": metrics["macro_f1"],
            "auroc": metrics["auroc"],
            "predicted_generated_rate": metrics["predicted_generated_rate"],
            "prediction_file": prediction_file.relative_to(output_dir).as_posix(),
            "selected_training_file": selected_file.relative_to(output_dir).as_posix() if selected_file else "",
        }
    )
    return row


def normalize_metric_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {column: csv_value(row.get(column, "")) for column in METRIC_COLUMNS}


def summarize_metrics(
    metric_rows: Sequence[Mapping[str, Any]],
    conditions: Sequence[str],
    seeds: Sequence[int],
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for condition in conditions:
        rows = [row for row in metric_rows if row["condition"] == condition]
        success_rows = [row for row in rows if row["status"] == "success"]
        summary: dict[str, Any] = {
            "condition": condition,
            "requested": len(seeds),
            "successful": len(success_rows),
            "failed": len(rows) - len(success_rows),
        }
        reference_rows = success_rows or rows
        if reference_rows:
            first = reference_rows[0]
            summary.update(
                {
                    "test_row_count": first.get("test_row_count", ""),
                    "test_human_count": first.get("test_human_count", ""),
                    "test_generated_count": first.get("test_generated_count", ""),
                    "test_human_proportion": first.get("test_human_proportion", ""),
                    "test_generated_proportion": first.get("test_generated_proportion", ""),
                    "test_is_exactly_balanced": first.get("test_is_exactly_balanced", ""),
                    "allow_unbalanced_test": first.get("allow_unbalanced_test", ""),
                }
            )
        else:
            summary.update(
                {
                    "test_row_count": "",
                    "test_human_count": "",
                    "test_generated_count": "",
                    "test_human_proportion": "",
                    "test_generated_proportion": "",
                    "test_is_exactly_balanced": "",
                    "allow_unbalanced_test": "",
                }
            )
        for metric in SUMMARY_METRICS:
            values = [float(row[metric]) for row in success_rows if str(row.get(metric, "")).strip() != ""]
            summary[f"{metric}_mean"] = mean(values) if values else ""
            summary[f"{metric}_std"] = stdev(values) if len(values) >= 2 else ""
            summary[f"{metric}_min"] = min(values) if values else ""
            summary[f"{metric}_max"] = max(values) if values else ""
        summaries.append(summary)
    return summaries


def summary_columns() -> tuple[str, ...]:
    columns = [
        "condition",
        "requested",
        "successful",
        "failed",
        "test_row_count",
        "test_human_count",
        "test_generated_count",
        "test_human_proportion",
        "test_generated_proportion",
        "test_is_exactly_balanced",
        "allow_unbalanced_test",
    ]
    for metric in SUMMARY_METRICS:
        columns.extend(
            [
                f"{metric}_mean",
                f"{metric}_std",
                f"{metric}_min",
                f"{metric}_max",
            ]
        )
    return tuple(columns)


def build_metadata(
    *,
    bundle: InputBundle,
    output_dir: Path,
    seeds: Sequence[int],
    conditions: Sequence[str],
    small_per_class: int,
    detector_settings: DetectorSettings,
    allow_unbalanced_test: bool,
) -> dict[str, Any]:
    train_counts = label_name_counts(bundle.train_examples)
    test_counts = label_name_counts(bundle.test_examples)
    balance = test_balance_fields(bundle.test_examples, allow_unbalanced_test=allow_unbalanced_test)
    return {
        "schema_version": SCRIPT_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_root": str(bundle.run_root),
        "source_train_csv_path": str(bundle.train_csv),
        "source_test_csv_path": str(bundle.test_csv),
        "output_dir": str(output_dir),
        "repository_root": str(repository_root()),
        "git_branch": git_output(["git", "branch", "--show-current"]),
        "git_commit_sha": git_output(["git", "rev-parse", "HEAD"]),
        "working_tree_dirty": bool(git_output(["git", "status", "--short"])),
        "seeds": list(seeds),
        "requested_conditions": list(conditions),
        "positive_class": "generated",
        "positive_label_id": POSITIVE_LABEL_ID,
        "label_mapping": dict(DETECTOR_LABEL_TO_ID),
        "small_examples_per_class": small_per_class,
        "source_train_row_count": len(bundle.train_examples),
        "source_test_row_count": len(bundle.test_examples),
        "source_train_class_counts": train_counts,
        "source_test_class_counts": test_counts,
        **balance,
        "train_csv_sha256": bundle.train_csv_hash,
        "test_csv_sha256": bundle.test_csv_hash,
        "ordered_test_review_id_sha256": bundle.test_review_id_hash,
        "ordered_test_label_sha256": bundle.test_label_hash,
        "detector_configuration": detector_settings.values,
        "configuration_provenance": detector_settings.provenance,
        "configuration_path": detector_settings.config_path,
        "python_version": sys.version,
        "package_versions": package_versions(("pandas", "numpy", "scikit-learn")),
    }


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def git_output(command: Sequence[str]) -> str:
    try:
        result = subprocess.run(
            command,
            cwd=repository_root(),
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return ""
    return result.stdout.strip()


def package_versions(names: Sequence[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def write_predictions(
    path: Path,
    predictions: Sequence[DetectorPrediction],
    *,
    condition: str,
    seed: int,
) -> None:
    rows = []
    for prediction in predictions:
        example = prediction.example
        rows.append(
            {
                "review_id": example.review_id,
                "text": example.text,
                "label": example.label,
                "label_id": example.label_id,
                "pred_label": prediction.pred_label,
                "pred_label_id": prediction.pred_label_id,
                "prob_human": prediction.prob_human,
                "prob_generated": prediction.prob_generated,
                "split": example.split,
                "language": example.language,
                "domain": example.domain,
                "sentiment": example.sentiment,
                "source": example.source,
                "condition": condition,
                "seed": seed,
            }
        )
    write_csv(path, PREDICTION_COLUMNS, rows)


def write_selected_training_rows(path: Path, examples: Sequence[DetectorExample]) -> None:
    columns = (
        "review_id",
        "text",
        "label",
        "label_id",
        "split",
        "language",
        "domain",
        "sentiment",
        "source",
        "source_human_review_id",
        "generator_backend",
    )
    rows = [
        {
            "review_id": example.review_id,
            "text": example.text,
            "label": example.label,
            "label_id": example.label_id,
            "split": example.split,
            "language": example.language,
            "domain": example.domain,
            "sentiment": example.sentiment,
            "source": example.source,
            "source_human_review_id": example.source_human_review_id,
            "generator_backend": example.generator_backend,
        }
        for example in examples
    ]
    write_csv(path, columns, rows)


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_ordered_values(values: Iterable[Any]) -> str:
    payload = json.dumps(list(values), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def label_id_counts(examples: Sequence[DetectorExample]) -> Counter[int]:
    return Counter(int(example.label_id) for example in examples)


def label_name_counts(examples: Sequence[DetectorExample]) -> dict[str, int]:
    counts = label_id_counts(examples)
    return {DETECTOR_ID_TO_LABEL[label_id]: int(counts[label_id]) for label_id in (NEGATIVE_LABEL_ID, POSITIVE_LABEL_ID)}


def label_name_counts_from_ids(label_ids: Sequence[int]) -> dict[str, int]:
    counts = Counter(int(label_id) for label_id in label_ids)
    return {DETECTOR_ID_TO_LABEL[label_id]: int(counts[label_id]) for label_id in (NEGATIVE_LABEL_ID, POSITIVE_LABEL_ID)}


def test_balance_fields(
    test_examples: Sequence[DetectorExample],
    *,
    allow_unbalanced_test: bool,
) -> dict[str, Any]:
    counts = label_id_counts(test_examples)
    human_count = int(counts[NEGATIVE_LABEL_ID])
    generated_count = int(counts[POSITIVE_LABEL_ID])
    total = len(test_examples)
    return {
        "allow_unbalanced_test": bool(allow_unbalanced_test),
        "test_is_exactly_balanced": human_count == generated_count,
        "test_human_count": human_count,
        "test_generated_count": generated_count,
        "test_human_proportion": safe_divide(human_count, total),
        "test_generated_proportion": safe_divide(generated_count, total),
        "test_balance_difference": abs(human_count - generated_count),
    }


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
