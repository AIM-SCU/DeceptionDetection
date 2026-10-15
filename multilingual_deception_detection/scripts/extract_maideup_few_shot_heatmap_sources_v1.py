#!/usr/bin/env python3
"""Extract and freeze canonical MAIDE-UP few-shot heatmap source tables.

This program is deliberately CPU-only and streaming.  It reads only source
files named by the frozen canonical manifest, performs no inference, excludes
the frozen superseded originals, and requires execution inside SLURM.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import resource
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_final_canonical_v1"
METRICS = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_metrics_v1"
DEFAULT_OUTPUT = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_heatmap_sources_v1"

EXPECTED_CANONICAL_TOP = "bfb53a49d7ba735daf83f091c2f9132bdfb481ba753a702a46b58021dc25d9cd"
EXPECTED_METRICS_TOP = "72df8565843dc790b5b6d8b01e988bfbfcc1f75766f12f5eba63f732e13c6c31"
EXPECTED_TOTAL = 2_754_432
EXPECTED_VALID = 2_754_368
EXPECTED_INVALID = 64
EXPECTED_CLEAN = 2_752_786
EXPECTED_REPAIRED = 1_646

CONDITIONS = ("FS_BINARY", "FS_CONFIDENCE")
RELATIONSHIPS = ("SEEN", "CROSS", "LOGO_NONSELF")
LANGUAGES = (
    "Chinese", "English", "French", "German", "Italian", "Korean",
    "Romanian", "Russian", "Spanish", "Turkish",
)
BACKENDS = (
    "aya_expanse_8b", "command_r7b", "gemma3_12b", "llama31_8b_instruct",
    "ministral_8b", "pangea_7b", "phi_4", "qwen35_9b",
)
DISPLAY = {
    "aya_expanse_8b": "Aya",
    "command_r7b": "Cmd-R",
    "gemma3_12b": "Gemma",
    "llama31_8b_instruct": "Llama",
    "ministral_8b": "Mini",
    "pangea_7b": "Pangea",
    "phi_4": "Phi-4",
    "qwen35_9b": "Qwen",
}
DISPLAY_ORDER = tuple(DISPLAY[item] for item in BACKENDS)
EXPECTED_RELATIONSHIP_N = {
    (condition, relationship): count
    for condition in CONDITIONS
    for relationship, count in (
        ("SEEN", 153_024), ("CROSS", 1_071_168), ("LOGO_NONSELF", 153_024)
    )
}
EXPECTED_POOLED_F1 = {
    ("FS_BINARY", "SEEN"): 0.2969470591164899,
    ("FS_BINARY", "CROSS"): 0.3015366583264463,
    ("FS_BINARY", "LOGO_NONSELF"): 0.3411046218047047,
    ("FS_CONFIDENCE", "SEEN"): 0.3056279488843892,
    ("FS_CONFIDENCE", "CROSS"): 0.31226749329563847,
    ("FS_CONFIDENCE", "LOGO_NONSELF"): 0.3250257623754818,
}


class ExtractionError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise ExtractionError(message)


def canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(type(value) is dict, f"expected JSON object: {path}")
    return value


def jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExtractionError(f"malformed JSONL at {path}:{line_number}: {exc}") from exc
            require(type(row) is dict, f"non-object JSONL row at {path}:{line_number}")
            yield row


def verified_jsonl(path: Path, expected_bytes: int, expected_sha: str) -> Iterable[dict[str, Any]]:
    digest = hashlib.sha256()
    byte_count = 0
    with path.open("rb") as stream:
        for line_number, raw_line in enumerate(stream, 1):
            digest.update(raw_line)
            byte_count += len(raw_line)
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ExtractionError(f"malformed JSONL at {path}:{line_number}: {exc}") from exc
            require(type(row) is dict, f"non-object JSONL row at {path}:{line_number}")
            yield row
    require(byte_count == expected_bytes, f"source byte-size mismatch: {path}")
    require(digest.hexdigest() == expected_sha, f"source SHA-256 mismatch: {path}")


def verify_package(path: Path, expected_top: str) -> dict[str, Any]:
    manifest = read_json(path / "manifest.json")
    require(manifest.get("top_sha256") == expected_top, f"top SHA-256 mismatch: {path}")
    entries = manifest.get("artifacts")
    require(type(entries) is list, f"artifact inventory missing: {path}")
    require(hashlib.sha256(canonical_json(entries)).hexdigest() == expected_top, f"hash-domain mismatch: {path}")
    for entry in entries:
        child = path / entry["path"]
        require(child.is_file(), f"package child missing: {child}")
        require(child.stat().st_size == entry["bytes"], f"package child size mismatch: {child}")
        require(sha_file(child) == entry["sha256"], f"package child SHA-256 mismatch: {child}")
    sha_line = (path / "manifest.sha256").read_text(encoding="utf-8").strip().split()
    require(len(sha_line) == 2 and sha_line[1] == "manifest.json", f"invalid manifest.sha256: {path}")
    require(sha_line[0] == sha_file(path / "manifest.json"), f"manifest file hash mismatch: {path}")
    return manifest


@dataclass
class Cell:
    total: int = 0
    invalid: int = 0
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def valid(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    def add(self, row: Mapping[str, Any]) -> None:
        truth = row.get("true_target_class")
        require(truth in {"HUMAN", "AI GENERATED"}, "invalid truth label")
        self.total += 1
        if row.get("runtime_status") == "model_invalid":
            require(row.get("parser_status") == "invalid", "model_invalid/parser status mismatch")
            self.invalid += 1
            return
        require(
            row.get("runtime_status") == "completed_valid" and row.get("parser_status") == "valid",
            "unexpected terminal/parser state",
        )
        parsed = row.get("parsed_output")
        require(type(parsed) is dict, "valid row missing parsed_output")
        predicted = parsed.get("label")
        require(predicted in {"HUMAN", "AI GENERATED"}, "invalid predicted label")
        if truth == "AI GENERATED" and predicted == "AI GENERATED":
            self.tp += 1
        elif truth == "HUMAN" and predicted == "AI GENERATED":
            self.fp += 1
        elif truth == "HUMAN" and predicted == "HUMAN":
            self.tn += 1
        else:
            self.fn += 1

    def merge(self, other: "Cell") -> None:
        self.total += other.total
        self.invalid += other.invalid
        self.tp += other.tp
        self.fp += other.fp
        self.tn += other.tn
        self.fn += other.fn


CellKey = tuple[str, str, str, str | None]


def load_supersession() -> tuple[set[str], set[str]]:
    originals: set[str] = set()
    repaired: set[str] = set()
    for row in jsonl(CANONICAL / "superseded_request_registry.jsonl"):
        require(row.get("counted_in_final_canonical_universe") is False, "invalid supersession row")
        originals.add(row["original_request_id"])
        repaired.add(row["repaired_request_id"])
    require(len(originals) == len(repaired) == EXPECTED_REPAIRED, "supersession cardinality mismatch")
    return originals, repaired


def aggregate(
    source_manifest: Mapping[str, Any],
    superseded: set[str],
    expected_repaired_ids: set[str],
    verify_source_hashes: bool,
) -> tuple[dict[CellKey, Cell], dict[str, Any]]:
    cells: dict[CellKey, Cell] = defaultdict(Cell)
    relationship_counts: dict[tuple[str, str], int] = defaultdict(int)
    observed_repaired: set[str] = set()
    observed_judges: set[str] = set()
    observed_sources: set[str] = set()
    clean = repaired = excluded = rows_read = 0

    source_files = source_manifest.get("source_files")
    require(type(source_files) is list and len(source_files) == 114, "source file inventory mismatch")
    for source_entry in source_files:
        component = source_entry.get("component")
        require(component in {"clean_original_parent", "repaired"}, "unknown source component")
        path = ROOT / source_entry["path"]
        require(path.is_file(), f"source file missing: {path}")
        rows = (
            verified_jsonl(path, source_entry["bytes"], source_entry["sha256"])
            if verify_source_hashes
            else jsonl(path)
        )
        for row in rows:
            rows_read += 1
            request_id = row.get("request_id")
            require(type(request_id) is str and request_id, "missing request_id")
            if component == "clean_original_parent" and request_id in superseded:
                excluded += 1
                continue
            if component == "repaired":
                require(request_id in expected_repaired_ids, "unexpected repaired request ID")
                require(request_id not in observed_repaired, "duplicate repaired request ID")
                observed_repaired.add(request_id)
                repaired += 1
            else:
                clean += 1

            condition = row.get("condition")
            relationship = row.get("relationship_family")
            judge = row.get("judge_backend")
            language = row.get("language")
            source = row.get("source_generator")
            target_generator = row.get("target_generator")
            truth = row.get("true_target_class")
            require(condition in CONDITIONS, "unexpected condition")
            require(relationship in RELATIONSHIPS, "unexpected relationship")
            require(judge in BACKENDS, "unexpected judge backend")
            require(language in LANGUAGES, "unexpected language")
            observed_judges.add(judge)
            relationship_counts[(condition, relationship)] += 1

            if relationship == "SEEN":
                require(source == judge, "SEEN source/judge mismatch")
                if truth == "AI GENERATED":
                    require(target_generator == judge, "SEEN AI target/judge mismatch")
                else:
                    require(target_generator is None, "SEEN human target generator is not null")
                observed_sources.add(source)
                key = (condition, relationship, language, judge)
            elif relationship == "CROSS":
                require(source in BACKENDS and source != judge, "CROSS source/judge contract mismatch")
                if truth == "AI GENERATED":
                    require(target_generator == source, "CROSS AI target/source mismatch")
                else:
                    require(target_generator is None, "CROSS human target generator is not null")
                observed_sources.add(source)
                key = (condition, relationship, language, f"{source}::{judge}")
            else:
                require(source is None, "LOGO_NONSELF source_generator must be null")
                if truth == "AI GENERATED":
                    require(target_generator in BACKENDS and target_generator != judge, "LOGO_NONSELF self source")
                else:
                    require(target_generator is None, "LOGO_NONSELF human target generator is not null")
                key = (condition, relationship, language, judge)
            cells[key].add(row)

    require(clean == EXPECTED_CLEAN, f"clean canonical count mismatch: {clean}")
    require(repaired == EXPECTED_REPAIRED, f"repair canonical count mismatch: {repaired}")
    require(excluded == EXPECTED_REPAIRED, f"superseded exclusion mismatch: {excluded}")
    require(observed_repaired == expected_repaired_ids, "repaired membership mismatch")
    require(dict(relationship_counts) == EXPECTED_RELATIONSHIP_N, "relationship cardinality mismatch")
    require(observed_judges == set(BACKENDS), "expected judge backend missing or duplicated mapping")
    require(observed_sources == set(BACKENDS), "expected source backend missing")
    require(len(cells) == 1_440, f"base cell cardinality mismatch: {len(cells)}")
    for cell in cells.values():
        require(cell.valid + cell.invalid == cell.total, "cell terminal accounting mismatch")
    return dict(cells), {
        "rows_read_including_superseded": rows_read,
        "canonical_rows": clean + repaired,
        "clean": clean,
        "repaired": repaired,
        "superseded_excluded": excluded,
        "relationship_counts": {
            f"{condition}::{relationship}": relationship_counts[(condition, relationship)]
            for condition in CONDITIONS for relationship in RELATIONSHIPS
        },
        "source_files": len(source_files),
        "source_file_hashes_verified": verify_source_hashes,
    }


def div(numerator: int | float, denominator: int | float) -> float:
    return numerator / denominator if denominator else 0.0


def metrics(cell: Cell) -> dict[str, int | float]:
    precision = div(cell.tp, cell.tp + cell.fp)
    recall = div(cell.tp, cell.tp + cell.fn)
    f1 = div(2 * precision * recall, precision + recall)
    return {
        "f1": f1,
        "tp": cell.tp,
        "fp": cell.fp,
        "tn": cell.tn,
        "fn": cell.fn,
        "n_total": cell.total,
        "n_valid": cell.valid,
        "invalid_count": cell.invalid,
        "precision": precision,
        "recall": recall,
        "accuracy": div(cell.tp + cell.tn, cell.valid),
    }


def f1_bin(value: float) -> str:
    if value < 0.25:
        return "< .25"
    if value < 0.50:
        return ".25–.50"
    if value < 0.70:
        return ".50–.70"
    if value < 0.85:
        return ".70–.85"
    if value < 0.95:
        return ".85–.95"
    return ">= .95"


def csv_bytes(fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def json_bytes(value: Any) -> bytes:
    return canonical_json(value)


def base_cell(cells: Mapping[CellKey, Cell], condition: str, relationship: str, language: str, judge: str) -> Cell:
    return cells[(condition, relationship, language, judge)]


def cross_cell(cells: Mapping[CellKey, Cell], condition: str, language: str, source: str, judge: str) -> Cell:
    if source == judge:
        return base_cell(cells, condition, "SEEN", language, judge)
    return cells[(condition, "CROSS", language, f"{source}::{judge}")]


def long_row(
    condition: str,
    heatmap_type: str,
    language: str,
    source: str | None,
    judge: str,
    provenance: str,
    cell: Cell,
) -> dict[str, Any]:
    values = metrics(cell)
    value = float(values["f1"])
    return {
        "condition": condition,
        "heatmap_type": heatmap_type,
        "language": language,
        "source_generator": source or "",
        "source_display": DISPLAY[source] if source else "",
        "judge_backend": judge,
        "judge_display": DISPLAY[judge],
        "relationship_source": provenance,
        "f1": value,
        "f1_display": f"{value:.2f}",
        "f1_bin": f1_bin(value),
        **{name: values[name] for name in (
            "tp", "fp", "tn", "fn", "n_total", "n_valid", "invalid_count",
            "precision", "recall", "accuracy",
        )},
    }


LONG_FIELDS = (
    "condition", "heatmap_type", "language", "source_generator", "source_display",
    "judge_backend", "judge_display", "relationship_source", "f1", "f1_display", "f1_bin",
    "tp", "fp", "tn", "fn", "n_total", "n_valid", "invalid_count",
    "precision", "recall", "accuracy",
)


def merged(cells: Iterable[Cell]) -> Cell:
    result = Cell()
    for cell in cells:
        result.merge(cell)
    return result


def extreme(rows: Sequence[Mapping[str, Any]], mode: str) -> dict[str, Any]:
    fn = min if mode == "min" else max
    value = fn(float(row["f1"]) for row in rows)
    matches = [row for row in rows if float(row["f1"]) == value]
    return {
        "f1": value,
        "cells": [
            {
                "language": row["language"],
                "source_generator": row["source_generator"] or None,
                "source_display": row["source_display"] or None,
                "judge_backend": row["judge_backend"],
                "judge_display": row["judge_display"],
            }
            for row in matches
        ],
    }


def mean_extreme(items: Sequence[tuple[str, float]], mode: str) -> dict[str, Any]:
    fn = min if mode == "min" else max
    value = fn(item[1] for item in items)
    return {"mean_f1": value, "members": [name for name, mean in items if mean == value]}


def standalone_summary(rows: Sequence[Mapping[str, Any]], pooled: Cell) -> dict[str, Any]:
    require(len(rows) == 80, "standalone summary requires 80 cells")
    judge_means = []
    for judge in BACKENDS:
        values = [float(row["f1"]) for row in rows if row["judge_backend"] == judge]
        require(len(values) == 10, "judge mean cardinality mismatch")
        judge_means.append((DISPLAY[judge], sum(values) / len(values)))
    language_means = []
    for language in LANGUAGES:
        values = [float(row["f1"]) for row in rows if row["language"] == language]
        require(len(values) == 8, "language mean cardinality mismatch")
        language_means.append((language, sum(values) / len(values)))
    values = [float(row["f1"]) for row in rows]
    pooled_values = metrics(pooled)
    return {
        "cell_count": len(rows),
        "cell_macro_f1": sum(values) / len(values),
        "pooled_relationship_f1": pooled_values["f1"],
        "min_cell_f1": min(values),
        "max_cell_f1": max(values),
        "highest_judge_mean": mean_extreme(judge_means, "max"),
        "lowest_judge_mean": mean_extreme(judge_means, "min"),
        "highest_language_mean": mean_extreme(language_means, "max"),
        "lowest_language_mean": mean_extreme(language_means, "min"),
        "highest_individual_cell": extreme(rows, "max"),
        "lowest_individual_cell": extreme(rows, "min"),
        "exact_f1_1_count": sum(value == 1.0 for value in values),
        "n_total": pooled.total,
        "n_valid": pooled.valid,
        "invalid_count": pooled.invalid,
    }


def load_frozen_relationship_rows() -> dict[tuple[str, str], dict[str, str]]:
    path = METRICS / "few_shot_relationship_metrics.csv"
    result: dict[tuple[str, str], dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["condition"], row["relationship"])
            require(key not in result, f"duplicate frozen relationship row: {key}")
            result[key] = row
    require(set(result) == set(EXPECTED_RELATIONSHIP_N), "frozen relationship row inventory mismatch")
    return result


def scientific_files(cells: Mapping[CellKey, Cell], accounting: Mapping[str, Any]) -> tuple[dict[str, bytes], dict[str, Any]]:
    files: dict[str, bytes] = {}
    long_rows: list[dict[str, Any]] = []
    standalone_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    cross_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for condition in CONDITIONS:
        for language in LANGUAGES:
            for judge in BACKENDS:
                seen = long_row(
                    condition, "SEEN", language, judge, judge, "SEEN",
                    base_cell(cells, condition, "SEEN", language, judge),
                )
                logo = long_row(
                    condition, "LOGO_NONSELF", language, None, judge, "LOGO_NONSELF",
                    base_cell(cells, condition, "LOGO_NONSELF", language, judge),
                )
                standalone_rows[(condition, "SEEN")].append(seen)
                standalone_rows[(condition, "LOGO_NONSELF")].append(logo)
                long_rows.extend((seen, logo))
            for source in BACKENDS:
                for judge in BACKENDS:
                    provenance = "SEEN_DIAGONAL" if source == judge else "CROSS_OFFDIAGONAL"
                    row = long_row(
                        condition, "CROSS", language, source, judge, provenance,
                        cross_cell(cells, condition, language, source, judge),
                    )
                    cross_rows[(condition, language)].append(row)
                    long_rows.append(row)

    require(len(long_rows) == 1_600, "long-form cell count mismatch")
    files["few_shot_heatmap_cells.csv"] = csv_bytes(LONG_FIELDS, long_rows)

    for condition in CONDITIONS:
        condition_slug = condition.lower()
        for relationship, filename_part in (("SEEN", "seen"), ("LOGO_NONSELF", "logo")):
            by_key = {
                (row["language"], row["judge_backend"]): row
                for row in standalone_rows[(condition, relationship)]
            }
            fields = ("language", *DISPLAY_ORDER)
            full_rows = []
            display_rows = []
            for language in LANGUAGES:
                full = {"language": language}
                rounded = {"language": language}
                for judge in BACKENDS:
                    row = by_key[(language, judge)]
                    full[DISPLAY[judge]] = row["f1"]
                    rounded[DISPLAY[judge]] = row["f1_display"]
                full_rows.append(full)
                display_rows.append(rounded)
            stem = f"heatmap_{filename_part}_{condition_slug}"
            files[f"{stem}.csv"] = csv_bytes(fields, full_rows)
            files[f"{stem}_display.csv"] = csv_bytes(fields, display_rows)

    cross_summary_fields = (
        "condition", "language", "seen_macro_f1", "cross_macro_f1",
        "delta_cross_minus_seen", "cross_min_f1", "cross_max_f1",
        "lowest_source_generator", "lowest_source_display", "lowest_judge_backend",
        "lowest_judge_display", "highest_source_generator", "highest_source_display",
        "highest_judge_backend", "highest_judge_display", "diagonal_mean_f1",
        "off_diagonal_mean_f1", "diagonal_cell_count", "off_diagonal_cell_count",
    )
    cross_summary_rows = []
    pair_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cross_condition_summary: dict[str, Any] = {}

    for condition in CONDITIONS:
        condition_slug = condition.lower()
        all_diagonal: list[dict[str, Any]] = []
        all_off_diagonal: list[dict[str, Any]] = []
        pair_values: dict[tuple[str, str], list[float]] = defaultdict(list)
        for language in LANGUAGES:
            rows = cross_rows[(condition, language)]
            lookup = {(row["source_generator"], row["judge_backend"]): row for row in rows}
            require(len(lookup) == 64, "Cross matrix cell cardinality mismatch")
            matrix_fields = ("SOURCE", *DISPLAY_ORDER)
            matrix_rows = []
            display_matrix_rows = []
            for source in BACKENDS:
                full = {"SOURCE": DISPLAY[source]}
                rounded = {"SOURCE": DISPLAY[source]}
                for judge in BACKENDS:
                    row = lookup[(source, judge)]
                    full[DISPLAY[judge]] = row["f1"]
                    rounded[DISPLAY[judge]] = row["f1_display"]
                matrix_rows.append(full)
                display_matrix_rows.append(rounded)
            language_slug = language.lower()
            stem = f"cross_{condition_slug}_{language_slug}"
            files[f"{stem}.csv"] = csv_bytes(matrix_fields, matrix_rows)
            files[f"{stem}_display.csv"] = csv_bytes(matrix_fields, display_matrix_rows)

            diagonal = [row for row in rows if row["relationship_source"] == "SEEN_DIAGONAL"]
            off_diagonal = [row for row in rows if row["relationship_source"] == "CROSS_OFFDIAGONAL"]
            require(len(diagonal) == 8 and len(off_diagonal) == 56, "Cross provenance cardinality mismatch")
            all_diagonal.extend(diagonal)
            all_off_diagonal.extend(off_diagonal)
            for row in off_diagonal:
                pair_values[(row["source_generator"], row["judge_backend"])].append(float(row["f1"]))
            diag_mean = sum(float(row["f1"]) for row in diagonal) / 8
            off_mean = sum(float(row["f1"]) for row in off_diagonal) / 56
            low = min(off_diagonal, key=lambda row: (float(row["f1"]), BACKENDS.index(row["source_generator"]), BACKENDS.index(row["judge_backend"])))
            high = max(off_diagonal, key=lambda row: (float(row["f1"]), -BACKENDS.index(row["source_generator"]), -BACKENDS.index(row["judge_backend"])))
            cross_summary_rows.append({
                "condition": condition,
                "language": language,
                "seen_macro_f1": diag_mean,
                "cross_macro_f1": off_mean,
                "delta_cross_minus_seen": off_mean - diag_mean,
                "cross_min_f1": low["f1"],
                "cross_max_f1": high["f1"],
                "lowest_source_generator": low["source_generator"],
                "lowest_source_display": low["source_display"],
                "lowest_judge_backend": low["judge_backend"],
                "lowest_judge_display": low["judge_display"],
                "highest_source_generator": high["source_generator"],
                "highest_source_display": high["source_display"],
                "highest_judge_backend": high["judge_backend"],
                "highest_judge_display": high["judge_display"],
                "diagonal_mean_f1": diag_mean,
                "off_diagonal_mean_f1": off_mean,
                "diagonal_cell_count": 8,
                "off_diagonal_cell_count": 56,
            })

        require(len(all_diagonal) == 80 and len(all_off_diagonal) == 560, "overall Cross cardinality mismatch")
        diagonal_values = [float(row["f1"]) for row in all_diagonal]
        off_values = [float(row["f1"]) for row in all_off_diagonal]
        cross_condition_summary[condition] = {
            "matrix_count": 10,
            "total_cells": 640,
            "seen_diagonal_cells": 80,
            "cross_off_diagonal_cells": 560,
            "diagonal_macro_f1": sum(diagonal_values) / 80,
            "off_diagonal_macro_f1": sum(off_values) / 560,
            "difference_cross_minus_seen": sum(off_values) / 560 - sum(diagonal_values) / 80,
            "min_cross_cell": extreme(all_off_diagonal, "min"),
            "max_cross_cell": extreme(all_off_diagonal, "max"),
            "invalid_count": sum(int(row["invalid_count"]) for row in all_diagonal + all_off_diagonal),
            "diagonal_invalid_count": sum(int(row["invalid_count"]) for row in all_diagonal),
            "off_diagonal_invalid_count": sum(int(row["invalid_count"]) for row in all_off_diagonal),
        }
        for source in BACKENDS:
            for judge in BACKENDS:
                if source == judge:
                    continue
                values = pair_values[(source, judge)]
                require(len(values) == 10, "Cross pair language cardinality mismatch")
                pair_rows[condition].append({
                    "condition": condition,
                    "source_generator": source,
                    "source_display": DISPLAY[source],
                    "judge_backend": judge,
                    "judge_display": DISPLAY[judge],
                    "language_count": 10,
                    "mean_f1": sum(values) / 10,
                    "min_f1": min(values),
                    "max_f1": max(values),
                })

    files["cross_language_summaries.csv"] = csv_bytes(cross_summary_fields, cross_summary_rows)
    pair_fields = (
        "condition", "source_generator", "source_display", "judge_backend", "judge_display",
        "language_count", "mean_f1", "min_f1", "max_f1",
    )
    for condition in CONDITIONS:
        files[f"cross_pair_means_{condition.lower()}.csv"] = csv_bytes(pair_fields, pair_rows[condition])

    pooled_cells: dict[tuple[str, str], Cell] = {}
    for condition in CONDITIONS:
        pooled_cells[(condition, "SEEN")] = merged(
            base_cell(cells, condition, "SEEN", language, judge)
            for language in LANGUAGES for judge in BACKENDS
        )
        pooled_cells[(condition, "LOGO_NONSELF")] = merged(
            base_cell(cells, condition, "LOGO_NONSELF", language, judge)
            for language in LANGUAGES for judge in BACKENDS
        )
        pooled_cells[(condition, "CROSS")] = merged(
            cells[(condition, "CROSS", language, f"{source}::{judge}")]
            for language in LANGUAGES for source in BACKENDS for judge in BACKENDS if source != judge
        )

    seen_summary = {
        condition: standalone_summary(standalone_rows[(condition, "SEEN")], pooled_cells[(condition, "SEEN")])
        for condition in CONDITIONS
    }
    logo_summary = {
        condition: standalone_summary(standalone_rows[(condition, "LOGO_NONSELF")], pooled_cells[(condition, "LOGO_NONSELF")])
        for condition in CONDITIONS
    }
    heatmap_summary = {
        "schema_version": "maideup_few_shot_heatmap_summary_v1",
        "status": "PASS",
        "positive_class": "AI GENERATED",
        "metric": "generated-class F1",
        "language_order": list(LANGUAGES),
        "backend_order": list(BACKENDS),
        "display_order": list(DISPLAY_ORDER),
        "seen": seen_summary,
        "logo_nonself": logo_summary,
        "cross": cross_condition_summary,
    }

    frozen = load_frozen_relationship_rows()
    relationship_validation: dict[str, Any] = {}
    all_reconciled = True
    total_from_relationships = 0
    valid_from_relationships = 0
    invalid_from_relationships = 0
    for condition in CONDITIONS:
        for relationship in RELATIONSHIPS:
            key = (condition, relationship)
            cell = pooled_cells[key]
            calculated = metrics(cell)
            row = frozen[key]
            frozen_counts = {
                "n_total": int(row["total_experimental_n"]),
                "n_valid": int(row["valid_n"]),
                "invalid_count": int(row["invalid_n"]),
                "tp": int(row["tp"]),
                "fp": int(row["fp"]),
                "tn": int(row["tn"]),
                "fn": int(row["fn"]),
            }
            calculated_counts = {name: int(calculated[name]) for name in frozen_counts}
            count_match = calculated_counts == frozen_counts
            frozen_f1 = float(row["f1_ai_generated"])
            expected_f1 = EXPECTED_POOLED_F1[key]
            f1_match = (
                math.isclose(float(calculated["f1"]), frozen_f1, rel_tol=0.0, abs_tol=1e-15)
                and frozen_f1 == expected_f1
            )
            all_reconciled &= count_match and f1_match
            relationship_validation[f"{condition}::{relationship}"] = {
                "status": "PASS" if count_match and f1_match else "FAIL",
                "recomputed_pooled_f1": calculated["f1"],
                "frozen_pooled_f1": frozen_f1,
                "expected_pooled_f1": expected_f1,
                "absolute_f1_delta": abs(float(calculated["f1"]) - frozen_f1),
                "confusion_counts_match": count_match,
                **calculated_counts,
            }
            total_from_relationships += cell.total
            valid_from_relationships += cell.valid
            invalid_from_relationships += cell.invalid

    require(all_reconciled, "frozen relationship metric reconciliation failed")
    require(total_from_relationships == EXPECTED_TOTAL, "total accounting mismatch")
    require(valid_from_relationships == EXPECTED_VALID, "valid accounting mismatch")
    require(invalid_from_relationships == EXPECTED_INVALID, "invalid accounting mismatch")
    require(sum(pooled_cells[("FS_BINARY", rel)].invalid for rel in RELATIONSHIPS) == 64, "FS_BINARY invalid mismatch")
    require(sum(pooled_cells[("FS_CONFIDENCE", rel)].invalid for rel in RELATIONSHIPS) == 0, "FS_CONFIDENCE invalid mismatch")

    invalid_rows = [row for row in long_rows if int(row["invalid_count"]) > 0]
    files["heatmap_invalid_accounting.csv"] = csv_bytes(LONG_FIELDS, invalid_rows)
    invalid_base_cells = sum(1 for cell in cells.values() if cell.invalid > 0)
    invalid_base_total = sum(cell.invalid for cell in cells.values())
    require(invalid_base_total == EXPECTED_INVALID, "base-cell invalid accounting mismatch")

    validation = {
        "schema_version": "maideup_few_shot_heatmap_validation_v1",
        "status": "PASS",
        "canonical_package_top_sha256": EXPECTED_CANONICAL_TOP,
        "canonical_package_hash_verified": True,
        "metrics_package_top_sha256": EXPECTED_METRICS_TOP,
        "metrics_package_hash_verified": True,
        "source_file_hashes_verified_during_streaming": bool(accounting["source_file_hashes_verified"]),
        "source_files_verified": accounting["source_files"],
        "frozen_relationship_metric_reconciliation": "PASS",
        "confusion_count_recomputation": "PASS",
        "relationship_validation": relationship_validation,
        "terminal_accounting": {
            "canonical_experimental_units": total_from_relationships,
            "completed_valid": valid_from_relationships,
            "model_invalid": invalid_from_relationships,
            "FS_BINARY_invalid": sum(pooled_cells[("FS_BINARY", rel)].invalid for rel in RELATIONSHIPS),
            "FS_CONFIDENCE_invalid": sum(pooled_cells[("FS_CONFIDENCE", rel)].invalid for rel in RELATIONSHIPS),
        },
        "invalid_accounting_validation": "PASS",
        "invalid_affected_base_cells": invalid_base_cells,
        "invalid_affected_exported_heatmap_cells": len(invalid_rows),
        "long_form_cells": len(long_rows),
        "seen_cells_per_condition": 80,
        "logo_cells_per_condition": 80,
        "cross_cells_per_condition": 640,
        "cross_seen_diagonal_cells_per_condition": 80,
        "cross_off_diagonal_cells_per_condition": 560,
        "accounting": dict(accounting),
    }

    readme = """# MAIDE-UP Few-Shot Heatmap Sources v1

Status: **PASS**

This is the deterministic, audited source package for the canonical single-judge few-shot heatmaps. It contains standalone FS_BINARY and FS_CONFIDENCE results only. No inference, zero-shot comparison, production-output mutation, scientific interpretation, or slide generation was performed.

`AI GENERATED` is the positive class. Terminal `model_invalid` outcomes are excluded from metric denominators and retained in total/coverage accounting. Seen and LOGO presentation summaries are arithmetic means of exact cell-level F1 values; pooled relationship F1 is reported separately for validation. Cross matrices use canonical Seen cells on the diagonal and canonical Cross cells off the diagonal.

Display order is Chinese, English, French, German, Italian, Korean, Romanian, Russian, Spanish, Turkish and Aya, Cmd-R, Gemma, Llama, Mini, Pangea, Phi-4, Qwen.

F1 bins use these exact boundaries: `F1 < .25`; `.25 <= F1 < .50`; `.50 <= F1 < .70`; `.70 <= F1 < .85`; `.85 <= F1 < .95`; `F1 >= .95`.
"""
    files["README.md"] = readme.encode("utf-8")
    files["heatmap_summary.json"] = json_bytes(heatmap_summary)
    files["validation_report.json"] = json_bytes(validation)
    return files, {
        "heatmap_summary": heatmap_summary,
        "validation": validation,
        "cross_language_summaries": cross_summary_rows,
    }


def tree_entries(directory: Path, excluded: set[str] | None = None) -> list[dict[str, Any]]:
    excluded = excluded or set()
    rows = []
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory).as_posix()
        if path.is_file() and relative not in excluded:
            rows.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha_file(path)})
    return rows


def write_package(output: Path, files: Mapping[str, bytes], metadata: Mapping[str, Any]) -> str:
    require(not output.exists(), f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging.", dir=output.parent))
    try:
        for name, payload in sorted(files.items()):
            (staging / name).write_bytes(payload)
        for name, value in sorted(metadata.items()):
            (staging / name).write_bytes(json_bytes(value))
        entries = tree_entries(staging)
        top = hashlib.sha256(canonical_json(entries)).hexdigest()
        manifest = {
            "schema_version": "maideup_few_shot_heatmap_sources_manifest_v1",
            "hash_domain": "canonical JSON of sorted path/bytes/sha256 entries; manifest files excluded",
            "artifacts": entries,
            "top_sha256": top,
        }
        (staging / "manifest.json").write_bytes(json_bytes(manifest))
        (staging / "manifest.sha256").write_text(
            f"{sha_file(staging / 'manifest.json')}  manifest.json\n", encoding="utf-8"
        )
        staging.rename(output)
        return top
    except Exception:
        shutil.rmtree(staging)
        raise


def run(output: Path) -> dict[str, Any]:
    require(os.environ.get("SLURM_JOB_ID"), "substantial aggregation must run inside SLURM")
    require(not output.exists(), f"refusing to overwrite existing output: {output}")
    verify_package(CANONICAL, EXPECTED_CANONICAL_TOP)
    verify_package(METRICS, EXPECTED_METRICS_TOP)
    source_manifest = read_json(CANONICAL / "merged_canonical_universe_manifest.json")
    require(source_manifest.get("status") == "PASS", "canonical source manifest is not PASS")
    require(source_manifest.get("canonical_experimental_units") == EXPECTED_TOTAL, "canonical unit mismatch")
    superseded, repaired = load_supersession()

    cells1, accounting1 = aggregate(source_manifest, superseded, repaired, verify_source_hashes=True)
    files1, report1 = scientific_files(cells1, accounting1)
    cells2, accounting2 = aggregate(source_manifest, superseded, repaired, verify_source_hashes=True)
    files2, report2 = scientific_files(cells2, accounting2)
    require(cells1 == cells2, "independent aggregate rebuild mismatch")
    require(accounting1 == accounting2, "independent accounting rebuild mismatch")
    require(report1 == report2, "independent report rebuild mismatch")
    require(files1 == files2, "independent scientific artifact bytes mismatch")

    scientific_entries = [
        {"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        for name, payload in sorted(files1.items())
    ]
    scientific_top = hashlib.sha256(canonical_json(scientific_entries)).hexdigest()
    deterministic = {
        "schema_version": "maideup_few_shot_heatmap_deterministic_rebuild_v1",
        "status": "PASS",
        "independent_source_streaming_passes": 2,
        "build_1_scientific_top_sha256": scientific_top,
        "build_2_scientific_top_sha256": scientific_top,
        "scientific_outputs_byte_identical": True,
    }
    execution = {
        "schema_version": "maideup_few_shot_heatmap_compute_execution_v1",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "node": os.environ.get("SLURMD_NODENAME"),
        "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "requested_memory_mb": os.environ.get("SLURM_MEM_PER_NODE"),
        "gpu_required": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "login_node_heavy_compute_violations": 0,
    }
    top = write_package(
        output,
        files1,
        {
            "deterministic_rebuild_report.json": deterministic,
            "compute_execution.json": execution,
        },
    )
    return {
        "status": "PASS",
        "output": str(output),
        "top_sha256": top,
        "scientific_top_sha256": scientific_top,
        "canonical_top_sha256": EXPECTED_CANONICAL_TOP,
        "metrics_top_sha256": EXPECTED_METRICS_TOP,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "deterministic_rebuild": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        result = run(args.output.resolve())
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
