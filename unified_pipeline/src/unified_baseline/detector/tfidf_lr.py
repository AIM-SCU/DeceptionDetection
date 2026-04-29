from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..config import ResolvedConfig
from .metrics import compute_detector_metrics
from .trainer import (
    DetectorPrediction,
    DetectorRunResult,
    detector_label_to_id,
    load_detector_examples,
)
from .xlmr_model import DETECTOR_ID_TO_LABEL, DETECTOR_LABEL_TO_ID


TOP_COEFFICIENT_COLUMNS: tuple[str, ...] = (
    "rank",
    "direction",
    "analyzer",
    "feature",
    "coefficient",
)

_SENTENCE_RE = re.compile(r"[.!?।]+")


def train_tfidf_lr_word_detector(
    train_csv: Path,
    test_csv: Path,
    config: ResolvedConfig,
    output_dir: Path,
) -> DetectorRunResult:
    return train_tfidf_lr_detector(train_csv, test_csv, config, output_dir, analyzer="word")


def train_tfidf_lr_char_detector(
    train_csv: Path,
    test_csv: Path,
    config: ResolvedConfig,
    output_dir: Path,
) -> DetectorRunResult:
    return train_tfidf_lr_detector(train_csv, test_csv, config, output_dir, analyzer="char")


def train_tfidf_lr_detector(
    train_csv: Path,
    test_csv: Path,
    config: ResolvedConfig,
    output_dir: Path,
    analyzer: str = "word",
) -> DetectorRunResult:
    analyzer = _normalize_analyzer(analyzer)
    train_examples = load_detector_examples(train_csv, expected_split="train")
    test_examples = load_detector_examples(test_csv, expected_split="test")
    _ensure_binary_train_test(train_examples, test_examples, backend_name=f"tfidf_lr_{analyzer}")
    _reject_mock_json_wrapper_rows(train_examples + test_examples)

    effective_config = _config_with_effective_tfidf_min_df(config, analyzer=analyzer, n_train=len(train_examples))
    vectorizer = build_tfidf_vectorizer(effective_config, analyzer)
    classifier = build_logistic_regression(effective_config)

    train_texts = [example.text for example in train_examples]
    test_texts = [example.text for example in test_examples]
    train_labels = [example.label_id for example in train_examples]
    test_labels = [example.label_id for example in test_examples]

    train_matrix = vectorizer.fit_transform(train_texts)
    test_matrix = vectorizer.transform(test_texts)
    classifier.fit(train_matrix, train_labels)

    probabilities = classifier.predict_proba(test_matrix)
    class_index = {int(label_id): index for index, label_id in enumerate(classifier.classes_)}
    generated_index = class_index[DETECTOR_LABEL_TO_ID["generated"]]
    human_index = class_index[DETECTOR_LABEL_TO_ID["human"]]
    pred_label_ids = [int(label_id) for label_id in classifier.predict(test_matrix)]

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

    metrics = compute_detector_metrics(
        true_label_ids=test_labels,
        pred_label_ids=pred_label_ids,
        prob_generated=[prediction.prob_generated for prediction in predictions],
    )
    ngram_range = tuple(int(value) for value in vectorizer.ngram_range)
    metrics.update(
        _common_metrics(
            train_examples=train_examples,
            test_examples=test_examples,
            detector_backend=f"tfidf_lr_{analyzer}",
            detector_backend_family="tfidf_lr",
            analyzer=analyzer,
            ngram_range=ngram_range,
        )
    )
    metrics.update(
        {
            "tfidf_min_df": vectorizer.min_df,
            "tfidf_max_df": vectorizer.max_df,
            "tfidf_max_features": vectorizer.max_features,
            "tfidf_lowercase": vectorizer.lowercase,
            "tfidf_sublinear_tf": vectorizer.sublinear_tf,
            "tfidf_vocabulary_size": len(vectorizer.vocabulary_),
            "logistic_regression_c": classifier.C,
            "logistic_regression_max_iter": classifier.max_iter,
            "logistic_regression_class_weight": classifier.class_weight,
            "fit_rows": len(train_examples),
            "transform_rows": len(test_examples),
            "fit_transform_leakage_guard": "vectorizer_fit_on_detector_train_only",
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_top_coefficients(output_dir / "top_coefficients.csv", vectorizer, classifier, analyzer=analyzer)
    return DetectorRunResult(predictions=predictions, metrics=metrics)


def train_length_only_lr_detector(
    train_csv: Path,
    test_csv: Path,
    config: ResolvedConfig,
    output_dir: Path,
) -> DetectorRunResult:
    train_examples = load_detector_examples(train_csv, expected_split="train")
    test_examples = load_detector_examples(test_csv, expected_split="test")
    _ensure_binary_train_test(train_examples, test_examples, backend_name="length_only_lr")
    _reject_mock_json_wrapper_rows(train_examples + test_examples)

    train_features = [_length_features(example.text) for example in train_examples]
    test_features = [_length_features(example.text) for example in test_examples]
    train_labels = [example.label_id for example in train_examples]
    test_labels = [example.label_id for example in test_examples]

    scaler = StandardScaler()
    train_matrix = scaler.fit_transform(train_features)
    test_matrix = scaler.transform(test_features)
    classifier = build_logistic_regression(config)
    classifier.fit(train_matrix, train_labels)

    probabilities = classifier.predict_proba(test_matrix)
    class_index = {int(label_id): index for index, label_id in enumerate(classifier.classes_)}
    generated_index = class_index[DETECTOR_LABEL_TO_ID["generated"]]
    human_index = class_index[DETECTOR_LABEL_TO_ID["human"]]
    pred_label_ids = [int(label_id) for label_id in classifier.predict(test_matrix)]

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

    metrics = compute_detector_metrics(
        true_label_ids=test_labels,
        pred_label_ids=pred_label_ids,
        prob_generated=[prediction.prob_generated for prediction in predictions],
    )
    metrics.update(
        _common_metrics(
            train_examples=train_examples,
            test_examples=test_examples,
            detector_backend="length_only_lr",
            detector_backend_family="length_only",
            analyzer="none",
            ngram_range=None,
        )
    )
    metrics.update(
        {
            "length_features": (
                "word_count",
                "char_count",
                "sentence_count",
                "average_token_length",
            ),
            "logistic_regression_c": classifier.C,
            "logistic_regression_max_iter": classifier.max_iter,
            "logistic_regression_class_weight": classifier.class_weight,
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    return DetectorRunResult(predictions=predictions, metrics=metrics)


def build_tfidf_vectorizer(config: ResolvedConfig, analyzer: str) -> TfidfVectorizer:
    analyzer = _normalize_analyzer(analyzer)
    ngram_min, ngram_max = _tfidf_ngram_range(config, analyzer)
    min_df = _tfidf_min_df(config, analyzer)
    max_df = _tfidf_max_df(config, analyzer)
    max_features = _tfidf_max_features(config, analyzer)
    return TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=(ngram_min, ngram_max),
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        lowercase=bool(config.tfidf_lowercase),
        sublinear_tf=bool(getattr(config, "tfidf_sublinear_tf", True)),
        strip_accents=None,
    )


def build_logistic_regression(config: ResolvedConfig) -> LogisticRegression:
    class_weight = getattr(config, "tfidf_lr_class_weight", "none")
    return LogisticRegression(
        C=float(config.tfidf_lr_c),
        max_iter=max(1000, int(config.tfidf_lr_max_iter)),
        class_weight=None if class_weight in {None, "none"} else str(class_weight),
        random_state=int(config.seed),
        solver="liblinear",
    )


def _normalize_analyzer(analyzer: str) -> str:
    normalized = str(analyzer).strip().casefold()
    if normalized not in {"word", "char"}:
        raise ValueError(f"TF-IDF analyzer must be 'word' or 'char'; got {analyzer!r}")
    return normalized


def _tfidf_ngram_range(config: ResolvedConfig, analyzer: str) -> tuple[int, int]:
    if analyzer == "char":
        return (
            int(getattr(config, "tfidf_char_ngram_min", 3)),
            int(getattr(config, "tfidf_char_ngram_max", 5)),
        )
    return (int(config.tfidf_ngram_min), int(config.tfidf_ngram_max))


def _tfidf_min_df(config: ResolvedConfig, analyzer: str) -> int:
    if analyzer == "char":
        value = getattr(config, "tfidf_char_min_df", None)
        if value is not None:
            return int(value)
    return int(config.tfidf_min_df)


def _tfidf_max_df(config: ResolvedConfig, analyzer: str) -> float:
    if analyzer == "char":
        value = getattr(config, "tfidf_char_max_df", None)
        if value is not None:
            return float(value)
    return float(config.tfidf_max_df)


def _tfidf_max_features(config: ResolvedConfig, analyzer: str) -> int | None:
    if analyzer == "char":
        value = getattr(config, "tfidf_char_max_features", None)
        if value is not None:
            return int(value)
    value = config.tfidf_max_features
    return int(value) if value is not None else None


def _config_with_effective_tfidf_min_df(config: ResolvedConfig, *, analyzer: str, n_train: int) -> ResolvedConfig:
    min_df = _tfidf_min_df(config, analyzer)
    max_df = _tfidf_max_df(config, analyzer)
    effective_min_df = min_df
    if n_train * max_df < min_df:
        effective_min_df = 1

    if analyzer == "char":
        return replace(config, tfidf_char_min_df=effective_min_df)
    return replace(config, tfidf_min_df=effective_min_df)


def _ensure_binary_train_test(train_examples: Sequence[Any], test_examples: Sequence[Any], *, backend_name: str) -> None:
    if not train_examples:
        raise ValueError(f"{backend_name} requires non-empty detector_train.csv")
    if not test_examples:
        raise ValueError(f"{backend_name} requires non-empty detector_test.csv")
    expected = {DETECTOR_LABEL_TO_ID["human"], DETECTOR_LABEL_TO_ID["generated"]}
    train_labels = {example.label_id for example in train_examples}
    if train_labels != expected:
        raise ValueError(f"{backend_name} requires both human and generated rows in detector_train.csv")


def _reject_mock_json_wrapper_rows(examples: Sequence[Any]) -> None:
    offending_ids = [
        example.review_id
        for example in examples
        if _is_mock_source(example) and _looks_like_review_json_wrapper(example.text)
    ]
    if offending_ids:
        preview = ", ".join(offending_ids[:5])
        raise ValueError(
            "refusing to train sklearn detector on mock-generated JSON-wrapper text; "
            f"offending review_id values include: {preview}"
        )


def _is_mock_source(example: Any) -> bool:
    fields = (example.source, example.generator_backend)
    return any(str(value).strip().casefold() == "mock_generator" for value in fields if value is not None)


def _looks_like_review_json_wrapper(text: str) -> bool:
    stripped = text.strip()
    if not stripped.startswith("{"):
        return False
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return False
    if not isinstance(payload, dict):
        return False
    keys = {str(key).casefold() for key in payload}
    return "review" in keys and "review_score" in keys


def _common_metrics(
    *,
    train_examples: Sequence[Any],
    test_examples: Sequence[Any],
    detector_backend: str,
    detector_backend_family: str,
    analyzer: str,
    ngram_range: tuple[int, int] | None,
) -> dict[str, Any]:
    train_counts = _label_counts(train_examples)
    test_counts = _label_counts(test_examples)
    metrics: dict[str, Any] = {
        "detector_backend": detector_backend,
        "detector_backend_family": detector_backend_family,
        "analyzer": analyzer,
        "ngram_range": list(ngram_range) if ngram_range is not None else None,
        "n_train": len(train_examples),
        "n_test": len(test_examples),
        "n_train_real": train_counts["human"],
        "n_train_ai": train_counts["generated"],
        "n_test_real": test_counts["human"],
        "n_test_ai": test_counts["generated"],
    }
    return metrics


def _label_counts(examples: Sequence[Any]) -> dict[str, int]:
    counts = {"human": 0, "generated": 0}
    for example in examples:
        counts[DETECTOR_ID_TO_LABEL[example.label_id]] += 1
    return counts


def _length_features(text: str) -> list[float]:
    tokens = text.split()
    word_count = len(tokens)
    char_count = len(text)
    sentence_count = sum(1 for piece in _SENTENCE_RE.split(text) if piece.strip()) or 1
    average_token_length = (sum(len(token) for token in tokens) / word_count) if word_count else 0.0
    return [float(word_count), float(char_count), float(sentence_count), float(average_token_length)]


def _write_top_coefficients(
    path: Path,
    vectorizer: TfidfVectorizer,
    classifier: LogisticRegression,
    *,
    analyzer: str,
    top_k: int = 50,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    feature_names = list(vectorizer.get_feature_names_out())
    coefficients = list(classifier.coef_[0])
    ranked_positive = sorted(
        enumerate(coefficients),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]
    ranked_negative = sorted(enumerate(coefficients), key=lambda item: item[1])[:top_k]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(TOP_COEFFICIENT_COLUMNS))
        writer.writeheader()
        for direction, ranked in (
            ("ai_positive", ranked_positive),
            ("real_negative", ranked_negative),
        ):
            for rank, (feature_index, coefficient) in enumerate(ranked, start=1):
                writer.writerow(
                    {
                        "rank": rank,
                        "direction": direction,
                        "analyzer": analyzer,
                        "feature": feature_names[feature_index],
                        "coefficient": coefficient,
                    }
                )
