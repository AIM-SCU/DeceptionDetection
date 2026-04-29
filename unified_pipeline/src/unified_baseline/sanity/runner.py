from __future__ import annotations

import csv
import json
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
    WORD_COUNT_SUMMARY_COLUMNS,
    LengthObservation,
    serialise_csv_value,
    summarize_length_observations,
)


@dataclass(frozen=True, slots=True)
class SanityRunResult:
    summary: dict[str, Any]
    word_count_summary_rows: tuple[dict[str, Any], ...]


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
    train_ai_rows, train_ai_source, train_warnings = _load_available_generated_rows(
        split_name="train",
        flags_path=artifacts.generated_train_flags,
        clean_path=artifacts.generated_train_clean,
    )
    test_ai_rows, test_ai_source, test_warnings = _load_available_generated_rows(
        split_name="test",
        flags_path=artifacts.generated_test_flags,
        clean_path=artifacts.generated_test_clean,
    )

    word_count_summary_rows = (
        summarize_length_observations(
            source_type="real",
            split="train",
            observations=_canonical_observations(train_real_rows),
        ),
        summarize_length_observations(
            source_type="ai_generated",
            split="train",
            observations=_generated_observations(train_ai_rows),
        ),
        summarize_length_observations(
            source_type="real",
            split="test",
            observations=_canonical_observations(test_real_rows),
        ),
        summarize_length_observations(
            source_type="ai_generated",
            split="test",
            observations=_generated_observations(test_ai_rows),
        ),
    )

    warnings = [*train_warnings, *test_warnings]
    summary = {
        "schema_version": 1,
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
            "train": train_ai_source,
            "test": test_ai_source,
        },
        "warnings": warnings,
        "word_count_summary": list(word_count_summary_rows),
    }

    _write_word_count_summary(artifacts.sanity_word_count_summary, word_count_summary_rows)
    _write_json(artifacts.sanity_summary_json, summary)
    artifacts.sanity_summary_md.write_text(
        _render_markdown_summary(summary, word_count_summary_rows),
        encoding="utf-8",
    )

    logger.info("Stage sanity: wrote summaries to %s", artifacts.sanity_dir)
    return SanityRunResult(summary=summary, word_count_summary_rows=word_count_summary_rows)


def _ensure_required_paths_exist(paths: tuple[Path, ...], *, label: str) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing {label}: " + ", ".join(str(path) for path in missing))


def _load_available_generated_rows(
    *,
    split_name: str,
    flags_path: Path,
    clean_path: Path,
) -> tuple[tuple[Any, ...], str | None, list[str]]:
    if flags_path.exists():
        rows = tuple(row.generated_row for row in load_generated_integrity_rows(flags_path))
        return rows, "integrity_flags", []
    if clean_path.exists():
        return load_generated_rows(clean_path, allow_blank_text=True), "generated_clean", []
    return (
        tuple(),
        None,
        [f"generated {split_name} rows unavailable; AI sanity summary for {split_name} is empty"],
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


def _optional_path_status(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "present": path.exists(),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_word_count_summary(path: Path, rows: tuple[dict[str, Any], ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(WORD_COUNT_SUMMARY_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: serialise_csv_value(row.get(column))
                    for column in WORD_COUNT_SUMMARY_COLUMNS
                }
            )


def _render_markdown_summary(
    summary: dict[str, Any],
    rows: tuple[dict[str, Any], ...],
) -> str:
    lines = [
        "# Sanity Summary",
        "",
        f"- Run ID: `{summary['run_id']}`",
        f"- Status: `{summary['status']}`",
        f"- Non-blocking: `{str(summary['non_blocking']).lower()}`",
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
