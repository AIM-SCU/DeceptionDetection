from __future__ import annotations

import re
from collections import Counter
from typing import Any


REPETITION_COLUMNS: tuple[str, ...] = (
    "source_type",
    "split",
    "n",
    "distinct_1",
    "distinct_2",
    "distinct_3",
    "repeated_unigram_rate",
    "repeated_bigram_rate",
    "repeated_trigram_rate",
    "type_token_ratio",
    "max_repeated_token_count",
    "average_token_length",
)

_EDGE_PUNCTUATION_RE = re.compile(r"^[\W_]+|[\W_]+$", flags=re.UNICODE)


def summarize_repetition_rows(
    *,
    source_type: str,
    split: str,
    rows: tuple[Any, ...],
) -> dict[str, Any]:
    per_doc = [_document_repetition_metrics(getattr(row, "text", "")) for row in rows]
    return {
        "source_type": source_type,
        "split": split,
        "n": len(rows),
        "distinct_1": _mean_metric(per_doc, "distinct_1"),
        "distinct_2": _mean_metric(per_doc, "distinct_2"),
        "distinct_3": _mean_metric(per_doc, "distinct_3"),
        "repeated_unigram_rate": _mean_metric(per_doc, "repeated_unigram_rate"),
        "repeated_bigram_rate": _mean_metric(per_doc, "repeated_bigram_rate"),
        "repeated_trigram_rate": _mean_metric(per_doc, "repeated_trigram_rate"),
        "type_token_ratio": _mean_metric(per_doc, "type_token_ratio"),
        "max_repeated_token_count": max((item["max_repeated_token_count"] for item in per_doc), default=0),
        "average_token_length": _mean_metric(per_doc, "average_token_length"),
    }


def tokenize_words(text: object) -> list[str]:
    if text is None:
        return []
    tokens: list[str] = []
    for raw_token in str(text).split():
        token = _EDGE_PUNCTUATION_RE.sub("", raw_token.strip().casefold())
        if token:
            tokens.append(token)
    return tokens


def normalized_text(text: object) -> str:
    return " ".join(tokenize_words(text))


def _document_repetition_metrics(text: object) -> dict[str, float | int]:
    tokens = tokenize_words(text)
    unigram_counts = Counter(tokens)
    return {
        "distinct_1": _distinct_n(tokens, 1),
        "distinct_2": _distinct_n(tokens, 2),
        "distinct_3": _distinct_n(tokens, 3),
        "repeated_unigram_rate": _repeated_ngram_rate(tokens, 1),
        "repeated_bigram_rate": _repeated_ngram_rate(tokens, 2),
        "repeated_trigram_rate": _repeated_ngram_rate(tokens, 3),
        "type_token_ratio": _distinct_n(tokens, 1),
        "max_repeated_token_count": max(unigram_counts.values(), default=0),
        "average_token_length": _average_token_length(tokens),
    }


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if n <= 0 or len(tokens) < n:
        return []
    return [tuple(tokens[index : index + n]) for index in range(0, len(tokens) - n + 1)]


def _distinct_n(tokens: list[str], n: int) -> float:
    grams = _ngrams(tokens, n)
    if not grams:
        return 0.0
    return _round(len(set(grams)) / len(grams))


def _repeated_ngram_rate(tokens: list[str], n: int) -> float:
    grams = _ngrams(tokens, n)
    if not grams:
        return 0.0
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return _round(repeated / len(grams))


def _average_token_length(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    return _round(sum(len(token) for token in tokens) / len(tokens))


def _mean_metric(items: list[dict[str, float | int]], key: str) -> float:
    if not items:
        return 0.0
    return _round(sum(float(item[key]) for item in items) / len(items))


def _round(value: float) -> float:
    return round(float(value), 6)
