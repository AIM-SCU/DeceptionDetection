from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .repetition import tokenize_words


TFIDF_TERM_COLUMNS: tuple[str, ...] = (
    "split",
    "term",
    "mean_tfidf_real",
    "mean_tfidf_ai",
    "diff_ai_minus_real",
    "log_ratio_ai_vs_real",
    "real_doc_freq",
    "ai_doc_freq",
)

TFIDF_SALIENT_COLUMNS: tuple[str, ...] = (
    "split",
    "direction",
    "rank",
    "term",
    "mean_tfidf_real",
    "mean_tfidf_ai",
    "diff_ai_minus_real",
    "log_ratio_ai_vs_real",
    "real_doc_freq",
    "ai_doc_freq",
)


def build_tfidf_distribution_rows(
    *,
    split: str,
    real_rows: tuple[Any, ...],
    ai_rows: tuple[Any, ...],
    top_k: int = 25,
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], str | None]:
    real_docs = [str(getattr(row, "text", "") or "") for row in real_rows]
    ai_docs = [str(getattr(row, "text", "") or "") for row in ai_rows]
    docs = real_docs + ai_docs
    if not real_docs or not ai_docs:
        return tuple(), tuple(), f"not enough real/AI rows for TF-IDF on split={split}"

    total_docs = len(docs)
    min_df = 1 if total_docs < 10 else 2
    try:
        rows = _sklearn_tfidf_rows(split=split, real_docs=real_docs, ai_docs=ai_docs, min_df=min_df)
        return rows, _salient_rows(split=split, rows=rows, top_k=top_k), None
    except Exception:
        # Keep the sanity stage dependency-light. The custom implementation
        # below mirrors word unigram/bigram TF-IDF closely enough for
        # descriptive smoke diagnostics when sklearn is not installed.
        pass

    doc_terms = [_document_terms(doc) for doc in docs]
    doc_freq = Counter()
    for terms in doc_terms:
        doc_freq.update(set(terms))

    vocabulary = sorted(term for term, freq in doc_freq.items() if freq >= min_df)
    if not vocabulary:
        return tuple(), tuple(), f"empty TF-IDF vocabulary for split={split}"

    idf = {
        term: math.log((1 + total_docs) / (1 + doc_freq[term])) + 1
        for term in vocabulary
    }
    real_vectors = [_tfidf_vector(terms, vocabulary=vocabulary, idf=idf) for terms in doc_terms[: len(real_docs)]]
    ai_vectors = [_tfidf_vector(terms, vocabulary=vocabulary, idf=idf) for terms in doc_terms[len(real_docs) :]]
    real_doc_freq = _group_doc_freq(doc_terms[: len(real_docs)], vocabulary)
    ai_doc_freq = _group_doc_freq(doc_terms[len(real_docs) :], vocabulary)

    rows: list[dict[str, Any]] = []
    smoothing = 1e-9
    for term in vocabulary:
        mean_real = _mean_vector_value(real_vectors, term)
        mean_ai = _mean_vector_value(ai_vectors, term)
        rows.append(
            {
                "split": split,
                "term": term,
                "mean_tfidf_real": _round(mean_real),
                "mean_tfidf_ai": _round(mean_ai),
                "diff_ai_minus_real": _round(mean_ai - mean_real),
                "log_ratio_ai_vs_real": _round(math.log((mean_ai + smoothing) / (mean_real + smoothing))),
                "real_doc_freq": real_doc_freq[term],
                "ai_doc_freq": ai_doc_freq[term],
            }
        )

    salient_rows = _salient_rows(split=split, rows=tuple(rows), top_k=top_k)
    return tuple(rows), salient_rows, None


def _sklearn_tfidf_rows(
    *,
    split: str,
    real_docs: list[str],
    ai_docs: list[str],
    min_df: int,
) -> tuple[dict[str, Any], ...]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = real_docs + ai_docs
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=min_df,
        token_pattern=r"(?u)\b\w+\b",
        lowercase=True,
    )
    matrix = vectorizer.fit_transform(docs)
    terms = vectorizer.get_feature_names_out()
    real_matrix = matrix[: len(real_docs)]
    ai_matrix = matrix[len(real_docs) :]
    mean_real = real_matrix.mean(axis=0).A1
    mean_ai = ai_matrix.mean(axis=0).A1
    real_doc_freq = (real_matrix > 0).sum(axis=0).A1
    ai_doc_freq = (ai_matrix > 0).sum(axis=0).A1
    smoothing = 1e-9
    rows: list[dict[str, Any]] = []
    for index, term in enumerate(terms):
        real_value = float(mean_real[index])
        ai_value = float(mean_ai[index])
        rows.append(
            {
                "split": split,
                "term": str(term),
                "mean_tfidf_real": _round(real_value),
                "mean_tfidf_ai": _round(ai_value),
                "diff_ai_minus_real": _round(ai_value - real_value),
                "log_ratio_ai_vs_real": _round(math.log((ai_value + smoothing) / (real_value + smoothing))),
                "real_doc_freq": int(real_doc_freq[index]),
                "ai_doc_freq": int(ai_doc_freq[index]),
            }
        )
    return tuple(rows)


def _document_terms(text: str) -> list[str]:
    tokens = tokenize_words(text)
    terms = list(tokens)
    terms.extend(
        f"{tokens[index]} {tokens[index + 1]}"
        for index in range(0, max(0, len(tokens) - 1))
    )
    return terms


def _tfidf_vector(
    terms: list[str],
    *,
    vocabulary: list[str],
    idf: dict[str, float],
) -> dict[str, float]:
    counts = Counter(term for term in terms if term in idf)
    total = sum(counts.values())
    if total <= 0:
        return {term: 0.0 for term in vocabulary}
    return {
        term: (counts.get(term, 0) / total) * idf[term]
        for term in vocabulary
    }


def _group_doc_freq(doc_terms: list[list[str]], vocabulary: list[str]) -> dict[str, int]:
    counts = {term: 0 for term in vocabulary}
    for terms in doc_terms:
        present = set(terms)
        for term in vocabulary:
            if term in present:
                counts[term] += 1
    return counts


def _mean_vector_value(vectors: list[dict[str, float]], term: str) -> float:
    if not vectors:
        return 0.0
    return sum(vector.get(term, 0.0) for vector in vectors) / len(vectors)


def _salient_rows(
    *,
    split: str,
    rows: tuple[dict[str, Any], ...],
    top_k: int,
) -> tuple[dict[str, Any], ...]:
    ai_rows = sorted(rows, key=lambda row: (float(row["diff_ai_minus_real"]), row["term"]), reverse=True)[:top_k]
    real_rows = sorted(rows, key=lambda row: (float(row["diff_ai_minus_real"]), row["term"]))[:top_k]
    salient: list[dict[str, Any]] = []
    for direction, selected_rows in (("ai", ai_rows), ("real", real_rows)):
        for rank, row in enumerate(selected_rows, start=1):
            payload = dict(row)
            payload["split"] = split
            payload["direction"] = direction
            payload["rank"] = rank
            salient.append(payload)
    return tuple(salient)


def _round(value: float) -> float:
    return round(float(value), 6)
