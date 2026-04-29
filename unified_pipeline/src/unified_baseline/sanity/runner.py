from __future__ import annotations

import csv
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..data.schema import (
    load_canonical_rows,
    load_generated_integrity_rows,
    load_generated_rows,
)
from ..run_context import RunContext
from .length import (
    WORD_COUNT_DISTRIBUTION_TEST_COLUMNS,
    WORD_COUNT_SUMMARY_COLUMNS,
    LengthObservation,
    build_distribution_test_row,
    observation_char_counts,
    observation_word_counts,
    serialise_csv_value,
    summarize_length_observations,
)
from .repetition import REPETITION_COLUMNS, normalized_text, summarize_repetition_rows
from .tfidf import TFIDF_SALIENT_COLUMNS, TFIDF_TERM_COLUMNS, build_tfidf_distribution_rows


DUPLICATE_TEMPLATE_COLUMNS: tuple[str, ...] = (
    "split",
    "n_generated",
    "exact_duplicate_count",
    "exact_duplicate_rate",
    "normalized_duplicate_count",
    "normalized_duplicate_rate",
    "unique_generated_texts",
    "top_normalized_text_frequency",
    "top_normalized_text_share",
    "duplicate_template_warning_flag",
    "generated_train_test_overlap_count",
    "generated_vs_real_exact_leakage_count",
    "generated_vs_exemplar_exact_leakage_count",
    "detector_validity_status",
)

FIGURE_PATH_KEYS: tuple[str, ...] = (
    "word_count_hist_eval",
    "word_count_ecdf_eval",
    "char_count_ecdf_eval",
    "tfidf_top_ai_terms",
    "tfidf_top_real_terms",
    "tfidf_real_vs_ai_scatter",
    "repetition_distinct_n",
)


@dataclass(frozen=True, slots=True)
class SanityRunResult:
    summary: dict[str, Any]
    word_count_summary_rows: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class GeneratedLoadResult:
    rows: tuple[Any, ...]
    integrity_rows: tuple[Any, ...]
    source: str | None
    warnings: tuple[str, ...]


def run_sanity_stage(context: RunContext) -> SanityRunResult:
    artifacts = context.artifacts
    logger = context.logger

    logger.info("Stage sanity: verifying human split artifacts")
    _ensure_required_paths_exist(
        (
            artifacts.train_split,
            artifacts.test_split,
        ),
        label="sanity input artifacts",
    )

    train_real_rows = load_canonical_rows(artifacts.train_split, expected_split="train", expected_label="human")
    test_real_rows = load_canonical_rows(artifacts.test_split, expected_split="test", expected_label="human")
    train_ai = _load_available_generated_rows(
        split_name="train",
        flags_path=artifacts.generated_train_flags,
        clean_path=artifacts.generated_train_clean,
    )
    test_ai = _load_available_generated_rows(
        split_name="test",
        flags_path=artifacts.generated_test_flags,
        clean_path=artifacts.generated_test_clean,
    )

    observations = {
        ("real", "train"): _canonical_observations(train_real_rows),
        ("ai_generated", "train"): _generated_observations(train_ai.rows),
        ("real", "test"): _canonical_observations(test_real_rows),
        ("ai_generated", "test"): _generated_observations(test_ai.rows),
    }
    word_count_summary_rows = tuple(
        summarize_length_observations(
            source_type=source_type,
            split=split,
            observations=observations[(source_type, split)],
        )
        for split in ("train", "test")
        for source_type in ("real", "ai_generated")
    )

    warnings = [*train_ai.warnings, *test_ai.warnings]
    distribution_rows: list[dict[str, Any]] = []
    for split in ("train", "test"):
        row, warning = build_distribution_test_row(
            split=split,
            real_observations=observations[("real", split)],
            ai_observations=observations[("ai_generated", split)],
        )
        distribution_rows.append(row)
        if warning is not None:
            warnings.append(warning)

    repetition_rows = (
        summarize_repetition_rows(source_type="real", split="train", rows=train_real_rows),
        summarize_repetition_rows(source_type="ai_generated", split="train", rows=train_ai.rows),
        summarize_repetition_rows(source_type="real", split="test", rows=test_real_rows),
        summarize_repetition_rows(source_type="ai_generated", split="test", rows=test_ai.rows),
    )
    duplicate_rows = build_duplicate_template_report_rows(
        train_ai_rows=train_ai.rows,
        test_ai_rows=test_ai.rows,
        train_integrity_rows=train_ai.integrity_rows,
        test_integrity_rows=test_ai.integrity_rows,
    )

    tfidf_term_rows: list[dict[str, Any]] = []
    tfidf_salient_rows: list[dict[str, Any]] = []
    for split, real_rows, ai_rows in (
        ("train", train_real_rows, train_ai.rows),
        ("test", test_real_rows, test_ai.rows),
    ):
        term_rows, salient_rows, warning = build_tfidf_distribution_rows(
            split=split,
            real_rows=real_rows,
            ai_rows=ai_rows,
        )
        tfidf_term_rows.extend(term_rows)
        tfidf_salient_rows.extend(salient_rows)
        if warning is not None:
            warnings.append(warning)

    gates = _build_gate_summary(
        distribution_rows=tuple(distribution_rows),
        word_count_summary_rows=word_count_summary_rows,
        repetition_rows=repetition_rows,
        duplicate_rows=duplicate_rows,
        tfidf_term_rows=tuple(tfidf_term_rows),
    )

    figure_paths = _figure_paths(artifacts)
    figure_results, figure_warnings = _write_figures(
        figure_paths=figure_paths,
        observations=observations,
        tfidf_salient_rows=tuple(tfidf_salient_rows),
        tfidf_term_rows=tuple(tfidf_term_rows),
        repetition_rows=repetition_rows,
    )
    warnings.extend(figure_warnings)

    summary = {
        "schema_version": 2,
        "stage": "sanity",
        "run_id": context.config.run_id,
        "status": "complete_non_blocking",
        "non_blocking": True,
        "output_dir": str(artifacts.sanity_dir),
        "input_paths": {
            "train_split": str(artifacts.train_split),
            "test_split": str(artifacts.test_split),
            "generated_train_clean": _optional_path_status(artifacts.generated_train_clean),
            "generated_test_clean": _optional_path_status(artifacts.generated_test_clean),
            "generated_train_flags": _optional_path_status(artifacts.generated_train_flags),
            "generated_test_flags": _optional_path_status(artifacts.generated_test_flags),
        },
        "generated_sources_used": {
            "train": train_ai.source,
            "test": test_ai.source,
        },
        "warnings": warnings,
        "outputs": {
            "word_count_summary": str(artifacts.sanity_word_count_summary),
            "word_count_distribution_tests": str(artifacts.sanity_word_count_distribution_tests),
            "repetition_metrics": str(artifacts.sanity_repetition_metrics),
            "duplicate_template_report": str(artifacts.sanity_duplicate_template_report),
            "tfidf_term_distribution": str(artifacts.sanity_tfidf_term_distribution),
            "tfidf_salient_terms": str(artifacts.sanity_tfidf_salient_terms),
            "figures": {key: str(path) for key, path in figure_paths.items()},
        },
        "figures": figure_results,
        "word_count_summary": list(word_count_summary_rows),
        "word_count_distribution_tests": distribution_rows,
        "repetition_metrics": list(repetition_rows),
        "duplicate_template_report": list(duplicate_rows),
        "gates": gates,
        "length_gate": gates["length_gate"],
        "repetition_gate": gates["repetition_gate"],
        "duplicate_gate": gates["duplicate_gate"],
        "tfidf_gate": gates["tfidf_gate"],
        "overall_sanity_gate": gates["overall_sanity_gate"],
        "gate_thresholds": _gate_thresholds(),
    }

    _write_csv(artifacts.sanity_word_count_summary, WORD_COUNT_SUMMARY_COLUMNS, word_count_summary_rows)
    _write_csv(
        artifacts.sanity_word_count_distribution_tests,
        WORD_COUNT_DISTRIBUTION_TEST_COLUMNS,
        tuple(distribution_rows),
    )
    _write_csv(artifacts.sanity_repetition_metrics, REPETITION_COLUMNS, repetition_rows)
    _write_csv(artifacts.sanity_duplicate_template_report, DUPLICATE_TEMPLATE_COLUMNS, duplicate_rows)
    _write_csv(artifacts.sanity_tfidf_term_distribution, TFIDF_TERM_COLUMNS, tuple(tfidf_term_rows))
    _write_csv(artifacts.sanity_tfidf_salient_terms, TFIDF_SALIENT_COLUMNS, tuple(tfidf_salient_rows))
    _write_json(artifacts.sanity_summary_json, summary)
    artifacts.sanity_summary_md.write_text(
        _render_markdown_summary(summary, word_count_summary_rows),
        encoding="utf-8",
    )

    logger.info("Stage sanity: wrote summaries to %s", artifacts.sanity_dir)
    return SanityRunResult(summary=summary, word_count_summary_rows=word_count_summary_rows)


def build_duplicate_template_report_rows(
    *,
    train_ai_rows: tuple[Any, ...],
    test_ai_rows: tuple[Any, ...],
    train_integrity_rows: tuple[Any, ...],
    test_integrity_rows: tuple[Any, ...],
) -> tuple[dict[str, Any], ...]:
    train_norms = {normalized_text(row.text) for row in train_ai_rows if normalized_text(row.text)}
    test_norms = {normalized_text(row.text) for row in test_ai_rows if normalized_text(row.text)}
    overlap_count = len(train_norms & test_norms)
    rows = (
        _duplicate_template_row(
            split="train",
            generated_rows=train_ai_rows,
            integrity_rows=train_integrity_rows,
            train_test_overlap_count=overlap_count,
        ),
        _duplicate_template_row(
            split="test",
            generated_rows=test_ai_rows,
            integrity_rows=test_integrity_rows,
            train_test_overlap_count=overlap_count,
        ),
        _duplicate_template_row(
            split="all",
            generated_rows=train_ai_rows + test_ai_rows,
            integrity_rows=train_integrity_rows + test_integrity_rows,
            train_test_overlap_count=overlap_count,
        ),
    )
    return rows


def _duplicate_template_row(
    *,
    split: str,
    generated_rows: tuple[Any, ...],
    integrity_rows: tuple[Any, ...],
    train_test_overlap_count: int,
) -> dict[str, Any]:
    exact_texts = [str(row.text or "") for row in generated_rows]
    normalized_texts = [normalized_text(row.text) for row in generated_rows]
    n = len(generated_rows)
    exact_unique = len(set(exact_texts))
    normalized_unique = len(set(normalized_texts))
    top_frequency = max((_count for _text, _count in _value_counts(normalized_texts).items()), default=0)
    exact_duplicate_count = max(0, n - exact_unique)
    normalized_duplicate_count = max(0, n - normalized_unique)
    top_share = _safe_rate(top_frequency, n)
    exact_rate = _safe_rate(exact_duplicate_count, n)
    normalized_rate = _safe_rate(normalized_duplicate_count, n)
    return {
        "split": split,
        "n_generated": n,
        "exact_duplicate_count": exact_duplicate_count,
        "exact_duplicate_rate": exact_rate,
        "normalized_duplicate_count": normalized_duplicate_count,
        "normalized_duplicate_rate": normalized_rate,
        "unique_generated_texts": normalized_unique,
        "top_normalized_text_frequency": top_frequency,
        "top_normalized_text_share": top_share,
        "duplicate_template_warning_flag": _duplicate_warning_flag(exact_rate, top_share),
        "generated_train_test_overlap_count": train_test_overlap_count,
        "generated_vs_real_exact_leakage_count": sum(
            1 for row in integrity_rows if bool(getattr(row, "matches_any_human_exact", False))
        ),
        "generated_vs_exemplar_exact_leakage_count": sum(
            1 for row in integrity_rows if bool(getattr(row, "matches_exemplar_exact", False))
        ),
        "detector_validity_status": _detector_validity_status(integrity_rows),
    }


def _ensure_required_paths_exist(paths: tuple[Path, ...], *, label: str) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing {label}: " + ", ".join(str(path) for path in missing))


def _load_available_generated_rows(
    *,
    split_name: str,
    flags_path: Path,
    clean_path: Path,
) -> GeneratedLoadResult:
    if flags_path.exists():
        integrity_rows = load_generated_integrity_rows(flags_path)
        rows = tuple(row.generated_row for row in integrity_rows)
        return GeneratedLoadResult(rows=rows, integrity_rows=integrity_rows, source="integrity_flags", warnings=tuple())
    if clean_path.exists():
        rows = load_generated_rows(clean_path, allow_blank_text=True)
        return GeneratedLoadResult(rows=rows, integrity_rows=tuple(), source="generated_clean", warnings=tuple())
    return GeneratedLoadResult(
        rows=tuple(),
        integrity_rows=tuple(),
        source=None,
        warnings=(f"generated {split_name} rows unavailable; AI sanity summary for {split_name} is empty",),
    )


def _canonical_observations(rows: tuple[Any, ...]) -> tuple[LengthObservation, ...]:
    return tuple(
        LengthObservation(
            text=row.text,
            language=row.language,
            metadata={},
        )
        for row in rows
    )


def _generated_observations(rows: tuple[Any, ...]) -> tuple[LengthObservation, ...]:
    return tuple(
        LengthObservation(
            text=row.text,
            language=row.language,
            metadata=row.metadata_dict(),
        )
        for row in rows
    )


def _build_gate_summary(
    *,
    distribution_rows: tuple[dict[str, Any], ...],
    word_count_summary_rows: tuple[dict[str, Any], ...],
    repetition_rows: tuple[dict[str, Any], ...],
    duplicate_rows: tuple[dict[str, Any], ...],
    tfidf_term_rows: tuple[dict[str, Any], ...],
) -> dict[str, str]:
    length_gate = _length_gate(distribution_rows, word_count_summary_rows)
    repetition_gate = _repetition_gate(repetition_rows)
    duplicate_gate = _duplicate_gate(duplicate_rows)
    tfidf_gate = _tfidf_gate(tfidf_term_rows)
    return {
        "length_gate": length_gate,
        "repetition_gate": repetition_gate,
        "duplicate_gate": duplicate_gate,
        "tfidf_gate": tfidf_gate,
        "overall_sanity_gate": _worst_gate((length_gate, repetition_gate, duplicate_gate, tfidf_gate)),
    }


def _length_gate(
    distribution_rows: tuple[dict[str, Any], ...],
    word_count_summary_rows: tuple[dict[str, Any], ...],
) -> str:
    gate = "pass"
    for row in distribution_rows:
        ratio = _optional_float(row.get("median_word_ratio_ai_vs_real"))
        if ratio is None:
            continue
        if ratio < 0.75 or ratio > 1.25:
            gate = _worst_gate((gate, "fail"))
        elif ratio < 0.90 or ratio > 1.10:
            gate = _worst_gate((gate, "caution"))

    for row in word_count_summary_rows:
        if row.get("source_type") != "ai_generated":
            continue
        accepted_best_rate = _optional_float(row.get("accepted_best_out_of_range_rate"))
        if accepted_best_rate is not None:
            if accepted_best_rate > 0.50:
                gate = _worst_gate((gate, "fail"))
            elif accepted_best_rate > 0.25:
                gate = _worst_gate((gate, "caution"))
        no_parsed_rate = _optional_float(row.get("no_parsed_attempt_rate"))
        if no_parsed_rate is not None:
            if no_parsed_rate > 0.05:
                gate = _worst_gate((gate, "fail"))
            elif no_parsed_rate > 0:
                gate = _worst_gate((gate, "caution"))
    return gate


def _repetition_gate(repetition_rows: tuple[dict[str, Any], ...]) -> str:
    gate = "pass"
    by_split = {(row["source_type"], row["split"]): row for row in repetition_rows}
    for split in ("train", "test"):
        real = by_split.get(("real", split))
        ai = by_split.get(("ai_generated", split))
        if not real or not ai:
            continue
        real_distinct_2 = _optional_float(real.get("distinct_2")) or 0.0
        ai_distinct_2 = _optional_float(ai.get("distinct_2")) or 0.0
        ai_repeated_bigram = _optional_float(ai.get("repeated_bigram_rate")) or 0.0
        if real_distinct_2 > 0 and ai_distinct_2 < real_distinct_2 * 0.60:
            gate = _worst_gate((gate, "fail"))
        elif real_distinct_2 > 0 and ai_distinct_2 < real_distinct_2 * 0.80:
            gate = _worst_gate((gate, "caution"))
        if ai_repeated_bigram > 0.20:
            gate = _worst_gate((gate, "fail"))
        elif ai_repeated_bigram > 0.10:
            gate = _worst_gate((gate, "caution"))
    return gate


def _duplicate_gate(duplicate_rows: tuple[dict[str, Any], ...]) -> str:
    gate = "pass"
    for row in duplicate_rows:
        if row.get("split") != "all":
            continue
        exact_rate = _optional_float(row.get("exact_duplicate_rate")) or 0.0
        top_share = _optional_float(row.get("top_normalized_text_share")) or 0.0
        if exact_rate > 0.15 or top_share > 0.15:
            gate = _worst_gate((gate, "fail"))
        elif exact_rate > 0.05 or top_share > 0.05:
            gate = _worst_gate((gate, "caution"))
    return gate


def _tfidf_gate(tfidf_term_rows: tuple[dict[str, Any], ...]) -> str:
    if not tfidf_term_rows:
        return "caution"
    max_abs_diff = max(abs(float(row.get("diff_ai_minus_real") or 0.0)) for row in tfidf_term_rows)
    if max_abs_diff > 0.30:
        return "fail"
    if max_abs_diff > 0.15:
        return "caution"
    return "pass"


def _gate_thresholds() -> dict[str, Any]:
    return {
        "length": {
            "median_ai_real_word_ratio_caution": "outside 0.90-1.10",
            "median_ai_real_word_ratio_fail": "outside 0.75-1.25",
            "accepted_best_out_of_range_caution": "> 0.25",
            "accepted_best_out_of_range_fail": "> 0.50",
            "no_parsed_attempt_caution": "> 0",
            "no_parsed_attempt_fail": "> 0.05",
        },
        "duplicate": {
            "exact_duplicate_rate_caution": "> 0.05",
            "exact_duplicate_rate_fail": "> 0.15",
            "top_normalized_text_share_caution": "> 0.05",
            "top_normalized_text_share_fail": "> 0.15",
        },
        "repetition": {
            "distinct_2_caution": "AI < 0.80 * real",
            "distinct_2_fail": "AI < 0.60 * real",
            "repeated_bigram_rate_caution": "> 0.10",
            "repeated_bigram_rate_fail": "> 0.20",
        },
        "tfidf": {
            "max_abs_mean_tfidf_diff_caution": "> 0.15",
            "max_abs_mean_tfidf_diff_fail": "> 0.30",
        },
    }


def _write_figures(
    *,
    figure_paths: dict[str, Path],
    observations: dict[tuple[str, str], tuple[LengthObservation, ...]],
    tfidf_salient_rows: tuple[dict[str, Any], ...],
    tfidf_term_rows: tuple[dict[str, Any], ...],
    repetition_rows: tuple[dict[str, Any], ...],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    warnings: list[str] = []
    results: dict[str, dict[str, Any]] = {}
    try:
        os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "unified_pipeline_matplotlib"))
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on optional matplotlib.
        warning = f"matplotlib unavailable; skipped sanity figures: {exc}"
        return (
            {
                key: {"path": str(path), "created": False, "reason": warning}
                for key, path in figure_paths.items()
            },
            [warning],
        )

    _plot_word_count_hist(plt, figure_paths["word_count_hist_eval"], observations)
    results["word_count_hist_eval"] = {"path": str(figure_paths["word_count_hist_eval"]), "created": True}
    _plot_ecdf(
        plt,
        figure_paths["word_count_ecdf_eval"],
        {
            "real_test": observation_word_counts(observations[("real", "test")]),
            "ai_test": observation_word_counts(observations[("ai_generated", "test")]),
        },
        title="Word Count ECDF (Test)",
        xlabel="word count",
    )
    results["word_count_ecdf_eval"] = {"path": str(figure_paths["word_count_ecdf_eval"]), "created": True}
    _plot_ecdf(
        plt,
        figure_paths["char_count_ecdf_eval"],
        {
            "real_test": observation_char_counts(observations[("real", "test")]),
            "ai_test": observation_char_counts(observations[("ai_generated", "test")]),
        },
        title="Character Count ECDF (Test)",
        xlabel="character count",
    )
    results["char_count_ecdf_eval"] = {"path": str(figure_paths["char_count_ecdf_eval"]), "created": True}
    if tfidf_salient_rows:
        _plot_tfidf_bar(plt, figure_paths["tfidf_top_ai_terms"], tfidf_salient_rows, direction="ai")
        _plot_tfidf_bar(plt, figure_paths["tfidf_top_real_terms"], tfidf_salient_rows, direction="real")
        results["tfidf_top_ai_terms"] = {"path": str(figure_paths["tfidf_top_ai_terms"]), "created": True}
        results["tfidf_top_real_terms"] = {"path": str(figure_paths["tfidf_top_real_terms"]), "created": True}
    else:
        for key in ("tfidf_top_ai_terms", "tfidf_top_real_terms"):
            warning = f"skipped {key}: no TF-IDF salient terms"
            warnings.append(warning)
            results[key] = {"path": str(figure_paths[key]), "created": False, "reason": warning}
    if tfidf_term_rows:
        _plot_tfidf_scatter(plt, figure_paths["tfidf_real_vs_ai_scatter"], tfidf_term_rows)
        results["tfidf_real_vs_ai_scatter"] = {
            "path": str(figure_paths["tfidf_real_vs_ai_scatter"]),
            "created": True,
        }
    else:
        warning = "skipped tfidf_real_vs_ai_scatter: no TF-IDF term rows"
        warnings.append(warning)
        results["tfidf_real_vs_ai_scatter"] = {
            "path": str(figure_paths["tfidf_real_vs_ai_scatter"]),
            "created": False,
            "reason": warning,
        }
    _plot_repetition_distinct_n(plt, figure_paths["repetition_distinct_n"], repetition_rows)
    results["repetition_distinct_n"] = {"path": str(figure_paths["repetition_distinct_n"]), "created": True}
    return results, warnings


def _plot_word_count_hist(plt, path: Path, observations: dict[tuple[str, str], tuple[LengthObservation, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    real_counts = observation_word_counts(observations[("real", "test")])
    ai_counts = observation_word_counts(observations[("ai_generated", "test")])
    plt.figure(figsize=(7, 4))
    plt.hist(real_counts, bins=10, alpha=0.55, label="real")
    plt.hist(ai_counts, bins=10, alpha=0.55, label="ai_generated")
    plt.title("Word Count Distribution (Test)")
    plt.xlabel("word count")
    plt.ylabel("row count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_ecdf(plt, path: Path, series: dict[str, list[int]], *, title: str, xlabel: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    for label, values in series.items():
        ordered = sorted(values)
        if not ordered:
            continue
        y_values = [(index + 1) / len(ordered) for index in range(len(ordered))]
        plt.step(ordered, y_values, where="post", label=label)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("ECDF")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_tfidf_bar(plt, path: Path, rows: tuple[dict[str, Any], ...], *, direction: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = [
        row for row in rows
        if row.get("direction") == direction and row.get("split") == "test"
    ][:15]
    if not selected:
        selected = [row for row in rows if row.get("direction") == direction][:15]
    terms = [str(row["term"]) for row in selected]
    values = [abs(float(row["diff_ai_minus_real"])) for row in selected]
    plt.figure(figsize=(8, max(4, len(terms) * 0.28)))
    plt.barh(list(reversed(terms)), list(reversed(values)))
    plt.title(f"Top {direction.upper()} TF-IDF Terms")
    plt.xlabel("|mean TF-IDF difference|")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_tfidf_scatter(plt, path: Path, rows: tuple[dict[str, Any], ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = [row for row in rows if row.get("split") == "test"] or list(rows)
    x_values = [float(row["mean_tfidf_real"]) for row in selected]
    y_values = [float(row["mean_tfidf_ai"]) for row in selected]
    plt.figure(figsize=(5, 5))
    plt.scatter(x_values, y_values, alpha=0.55)
    max_value = max([*x_values, *y_values, 0.01])
    plt.plot([0, max_value], [0, max_value], linestyle="--", color="black", linewidth=1)
    plt.title("TF-IDF Real vs AI")
    plt.xlabel("mean TF-IDF real")
    plt.ylabel("mean TF-IDF AI")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_repetition_distinct_n(plt, path: Path, rows: tuple[dict[str, Any], ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{row['source_type']}:{row['split']}" for row in rows]
    metrics = ("distinct_1", "distinct_2", "distinct_3")
    x_positions = list(range(len(labels)))
    width = 0.22
    plt.figure(figsize=(8, 4))
    for metric_index, metric in enumerate(metrics):
        offset = (metric_index - 1) * width
        plt.bar(
            [position + offset for position in x_positions],
            [float(row[metric]) for row in rows],
            width=width,
            label=metric,
        )
    plt.xticks(x_positions, labels, rotation=20, ha="right")
    plt.ylim(0, 1.05)
    plt.title("Distinct-N Repetition Metrics")
    plt.ylabel("rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _figure_paths(artifacts) -> dict[str, Path]:
    return {
        "word_count_hist_eval": artifacts.sanity_word_count_hist_eval,
        "word_count_ecdf_eval": artifacts.sanity_word_count_ecdf_eval,
        "char_count_ecdf_eval": artifacts.sanity_char_count_ecdf_eval,
        "tfidf_top_ai_terms": artifacts.sanity_tfidf_top_ai_terms,
        "tfidf_top_real_terms": artifacts.sanity_tfidf_top_real_terms,
        "tfidf_real_vs_ai_scatter": artifacts.sanity_tfidf_real_vs_ai_scatter,
        "repetition_distinct_n": artifacts.sanity_repetition_distinct_n,
    }


def _optional_path_status(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "present": path.exists(),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, columns: tuple[str, ...], rows: tuple[dict[str, Any], ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: serialise_csv_value(row.get(column)) for column in columns})


def _render_markdown_summary(
    summary: dict[str, Any],
    rows: tuple[dict[str, Any], ...],
) -> str:
    gates = summary["gates"]
    lines = [
        "# Sanity Summary",
        "",
        f"- Run ID: `{summary['run_id']}`",
        f"- Status: `{summary['status']}`",
        f"- Non-blocking: `{str(summary['non_blocking']).lower()}`",
        f"- Overall sanity gate: `{gates['overall_sanity_gate']}`",
        "",
        "## Gate Flags",
        "",
        "| gate | status |",
        "| --- | --- |",
        f"| length | {gates['length_gate']} |",
        f"| repetition | {gates['repetition_gate']} |",
        f"| duplicate | {gates['duplicate_gate']} |",
        f"| tfidf | {gates['tfidf_gate']} |",
        "",
        "## Gate Thresholds",
        "",
        "- Length caution: median AI/Real word ratio outside 0.90-1.10; fail outside 0.75-1.25.",
        "- Length-match caution/fail: accepted-best-out-of-range rate >0.25/>0.50; no-parsed-attempt rate >0/>0.05.",
        "- Duplicate caution/fail: exact duplicate rate or top normalized text share >0.05/>0.15.",
        "- Repetition caution/fail: AI distinct-2 <0.80/<0.60 of real or repeated bigram rate >0.10/>0.20.",
        "- TF-IDF caution/fail: max absolute mean TF-IDF difference >0.15/>0.30.",
        "",
        "## Word And Character Counts",
        "",
        "| source_type | split | n | mean_words | median_words | min_words | max_words | mean_chars | median_chars |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {source_type} | {split} | {n} | {mean_words} | {median_words} | "
            "{min_words} | {max_words} | {mean_chars} | {median_chars} |".format(
                source_type=serialise_csv_value(row.get("source_type")),
                split=serialise_csv_value(row.get("split")),
                n=serialise_csv_value(row.get("n")),
                mean_words=serialise_csv_value(row.get("mean_words")),
                median_words=serialise_csv_value(row.get("median_words")),
                min_words=serialise_csv_value(row.get("min_words")),
                max_words=serialise_csv_value(row.get("max_words")),
                mean_chars=serialise_csv_value(row.get("mean_chars")),
                median_chars=serialise_csv_value(row.get("median_chars")),
            )
        )
    if summary["warnings"]:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in summary["warnings"])
    lines.append("")
    return "\n".join(lines)


def _value_counts(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _safe_rate(count: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(count / denominator, 6)


def _duplicate_warning_flag(exact_rate: float, top_share: float) -> str:
    if exact_rate > 0.15 or top_share > 0.15:
        return "fail"
    if exact_rate > 0.05 or top_share > 0.05:
        return "caution"
    return "pass"


def _detector_validity_status(integrity_rows: tuple[Any, ...]) -> str:
    if not integrity_rows:
        return "missing"
    usable_count = sum(1 for row in integrity_rows if bool(getattr(row, "usable_for_detector", False)))
    if usable_count == len(integrity_rows):
        return "all_usable"
    if usable_count == 0:
        return "none_usable"
    return "some_excluded"


def _worst_gate(gates: tuple[str, ...]) -> str:
    rank = {"pass": 0, "caution": 1, "fail": 2}
    return max(gates, key=lambda gate: rank[gate])


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
