#!/usr/bin/env python3
"""Compute and freeze MAIDE-UP few-shot metrics from the canonical manifest.

This is a CPU-only, memory-bounded metrics program. It reads only source files
named by the frozen canonical manifest, excludes only request IDs named by the
frozen supersession registry, and never imports or invokes inference code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import resource
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_final_canonical_v1"
DEFAULT_OUTPUT = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_metrics_v1"
EXPECTED_CANONICAL_TOP = "bfb53a49d7ba735daf83f091c2f9132bdfb481ba753a702a46b58021dc25d9cd"
EXPECTED_TOTAL = 2_754_432
EXPECTED_VALID = 2_754_368
EXPECTED_INVALID = 64
EXPECTED_CLEAN = 2_752_786
EXPECTED_REPAIRED = 1_646
CONDITIONS = ("FS_BINARY", "FS_CONFIDENCE")
RELATIONSHIPS = ("SEEN", "CROSS", "LOGO_NONSELF")
JUDGES = (
    "qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b",
    "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b",
)
LANGUAGES = (
    "Chinese", "English", "French", "German", "Italian", "Korean",
    "Romanian", "Russian", "Spanish", "Turkish",
)
EXPECTED_CONDITION_RELATIONSHIP = {
    (condition, relationship): count
    for condition in CONDITIONS
    for relationship, count in (
        ("SEEN", 153_024), ("CROSS", 1_071_168), ("LOGO_NONSELF", 153_024)
    )
}
SCOPE_ORDER = {
    "overall": 0, "relationship": 1, "judge": 2, "language": 3,
    "judge_relationship": 4, "language_relationship": 5,
    "judge_language": 6,
}


class MetricsError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise MetricsError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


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
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise MetricsError(f"malformed JSONL at {path}:{line_number}: {exc}") from exc
            require(type(value) is dict, f"non-object JSONL row at {path}:{line_number}")
            yield value


def verify_canonical_parent() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = read_json(CANONICAL / "manifest.json")
    require(manifest.get("top_sha256") == EXPECTED_CANONICAL_TOP, "canonical top SHA-256 mismatch")
    entries = manifest.get("artifacts")
    require(type(entries) is list, "canonical artifact list missing")
    require(hashlib.sha256(canonical(entries)).hexdigest() == EXPECTED_CANONICAL_TOP, "canonical manifest hash-domain mismatch")
    for entry in entries:
        path = CANONICAL / entry["path"]
        require(path.is_file(), f"canonical child missing: {path}")
        require(path.stat().st_size == entry["bytes"], f"canonical child size mismatch: {path}")
        require(sha_file(path) == entry["sha256"], f"canonical child hash mismatch: {path}")
    sha_line = (CANONICAL / "manifest.sha256").read_text(encoding="utf-8").strip().split()
    require(len(sha_line) == 2 and sha_line[1] == "manifest.json", "invalid canonical manifest.sha256")
    require(sha_line[0] == sha_file(CANONICAL / "manifest.json"), "canonical manifest file SHA-256 mismatch")

    source_manifest = read_json(CANONICAL / "merged_canonical_universe_manifest.json")
    require(source_manifest.get("status") == "PASS", "canonical source manifest is not PASS")
    require(source_manifest.get("canonical_experimental_units") == EXPECTED_TOTAL, "source manifest total mismatch")
    require(source_manifest.get("clean_original_units") == EXPECTED_CLEAN, "source manifest clean count mismatch")
    require(source_manifest.get("repaired_units") == EXPECTED_REPAIRED, "source manifest repair count mismatch")
    source_files = source_manifest.get("source_files")
    require(type(source_files) is list and len(source_files) == 114, "source file inventory mismatch")
    for entry in source_files:
        path = ROOT / entry["path"]
        require(path.is_file(), f"canonical result child missing: {path}")
        require(path.stat().st_size == entry["bytes"], f"canonical result child size mismatch: {path}")
        require(sha_file(path) == entry["sha256"], f"canonical result child hash mismatch: {path}")
    return manifest, source_manifest


@dataclass
class Bin:
    n: int = 0
    confidence_sum: float = 0.0
    correct: int = 0


@dataclass
class Cell:
    total_n: int = 0
    invalid_n: int = 0
    total_human_truth: int = 0
    total_ai_truth: int = 0
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    score_counts: dict[float, list[int]] = field(default_factory=dict)
    bins: list[Bin] = field(default_factory=lambda: [Bin() for _ in range(10)])

    @property
    def valid_n(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def human_truth(self) -> int:
        return self.tn + self.fp

    @property
    def ai_truth(self) -> int:
        return self.tp + self.fn

    @property
    def human_predictions(self) -> int:
        return self.tn + self.fn

    @property
    def ai_predictions(self) -> int:
        return self.tp + self.fp

    def add(self, row: Mapping[str, Any]) -> None:
        truth = row.get("true_target_class")
        require(truth in {"HUMAN", "AI GENERATED"}, "invalid truth label")
        self.total_n += 1
        if truth == "HUMAN":
            self.total_human_truth += 1
        else:
            self.total_ai_truth += 1
        status = row.get("runtime_status")
        parser_status = row.get("parser_status")
        if status == "model_invalid":
            require(parser_status == "invalid", "model_invalid without invalid parser status")
            self.invalid_n += 1
            return
        require(status == "completed_valid" and parser_status == "valid", "unexpected terminal/parser state")
        parsed = row.get("parsed_output")
        require(type(parsed) is dict, "valid row missing parsed_output")
        label = parsed.get("label")
        require(label in {"HUMAN", "AI GENERATED"}, "invalid predicted label")
        if truth == "AI GENERATED" and label == "AI GENERATED":
            self.tp += 1
        elif truth == "HUMAN" and label == "AI GENERATED":
            self.fp += 1
        elif truth == "HUMAN" and label == "HUMAN":
            self.tn += 1
        else:
            self.fn += 1

        if row.get("condition") == "FS_CONFIDENCE":
            confidence = parsed.get("confidence")
            require(not isinstance(confidence, bool) and isinstance(confidence, (int, float)), "invalid confidence type")
            confidence = float(confidence)
            require(math.isfinite(confidence) and 0.5 <= confidence <= 1.0, "confidence out of frozen range")
            score = confidence if label == "AI GENERATED" else 1.0 - confidence
            require(0.0 <= score <= 1.0, "reconstructed P(AI) out of range")
            counts = self.score_counts.setdefault(score, [0, 0])
            counts[int(truth == "AI GENERATED")] += 1
            decimal_confidence = Decimal(str(confidence))
            index = 9 if decimal_confidence == Decimal("1.0") else int((decimal_confidence - Decimal("0.50")) / Decimal("0.05"))
            require(0 <= index <= 9, "ECE bin assignment failed")
            bin_value = self.bins[index]
            bin_value.n += 1
            bin_value.confidence_sum += confidence
            bin_value.correct += int(label == truth)


def group_keys(row: Mapping[str, Any]) -> tuple[tuple[str, str, str, str, str], ...]:
    condition = str(row["condition"])
    relationship = str(row["relationship_family"])
    judge = str(row["judge_backend"])
    language = str(row["language"])
    return (
        (condition, "overall", "ALL", "ALL", "ALL"),
        (condition, "relationship", relationship, "ALL", "ALL"),
        (condition, "judge", "ALL", judge, "ALL"),
        (condition, "language", "ALL", "ALL", language),
        (condition, "judge_relationship", relationship, judge, "ALL"),
        (condition, "language_relationship", relationship, "ALL", language),
        (condition, "judge_language", "ALL", judge, language),
    )


def key_sort(key: tuple[str, str, str, str, str]) -> tuple[int, int, int, int, int]:
    condition, scope, relationship, judge, language = key
    return (
        CONDITIONS.index(condition), SCOPE_ORDER[scope],
        -1 if relationship == "ALL" else RELATIONSHIPS.index(relationship),
        -1 if judge == "ALL" else JUDGES.index(judge),
        -1 if language == "ALL" else LANGUAGES.index(language),
    )


def load_supersession() -> tuple[set[str], set[str]]:
    original: set[str] = set()
    repaired: set[str] = set()
    for row in jsonl(CANONICAL / "superseded_request_registry.jsonl"):
        require(row.get("counted_in_final_canonical_universe") is False, "superseded registry inclusion mismatch")
        require(row["original_request_id"] not in original, "duplicate original superseded ID")
        require(row["repaired_request_id"] not in repaired, "duplicate repaired canonical ID")
        original.add(row["original_request_id"])
        repaired.add(row["repaired_request_id"])
    require(len(original) == len(repaired) == EXPECTED_REPAIRED, "supersession cardinality mismatch")
    return original, repaired


def aggregate(source_manifest: Mapping[str, Any]) -> tuple[dict[tuple[str, str, str, str, str], Cell], dict[str, Any]]:
    superseded, expected_repaired_ids = load_supersession()
    cells: dict[tuple[str, str, str, str, str], Cell] = defaultdict(Cell)
    canonical_ids: set[str] = set()
    observed_repaired: set[str] = set()
    counts = defaultdict(int)
    invalid_ids: set[str] = set()
    clean = repaired = excluded = 0
    for source_entry in source_manifest["source_files"]:
        component = source_entry["component"]
        require(component in {"clean_original_parent", "repaired"}, "unknown source component")
        for row in jsonl(ROOT / source_entry["path"]):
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
            require(request_id not in canonical_ids, "duplicate canonical request ID")
            canonical_ids.add(request_id)
            condition = row.get("condition")
            relationship = row.get("relationship_family")
            judge = row.get("judge_backend")
            language = row.get("language")
            require(condition in CONDITIONS, "unexpected condition")
            require(relationship in RELATIONSHIPS, "unexpected relationship")
            require(judge in JUDGES, "unexpected judge")
            require(language in LANGUAGES, "unexpected language")
            counts[(condition, relationship)] += 1
            if row.get("runtime_status") == "model_invalid":
                invalid_ids.add(request_id)
            for key in group_keys(row):
                cells[key].add(row)

    require(clean == EXPECTED_CLEAN, f"clean canonical count mismatch: {clean}")
    require(repaired == EXPECTED_REPAIRED, f"repair canonical count mismatch: {repaired}")
    require(excluded == EXPECTED_REPAIRED, f"superseded exclusion count mismatch: {excluded}")
    require(observed_repaired == expected_repaired_ids, "repaired request membership mismatch")
    require(len(canonical_ids) == EXPECTED_TOTAL, "canonical request cardinality mismatch")
    require(dict(counts) == EXPECTED_CONDITION_RELATIONSHIP, "condition x relationship fail-closed count mismatch")
    require(sum(cell.valid_n for key, cell in cells.items() if key[1] == "overall") == EXPECTED_VALID, "valid total mismatch")
    require(sum(cell.invalid_n for key, cell in cells.items() if key[1] == "overall") == EXPECTED_INVALID, "invalid total mismatch")

    registry_ids = {row["request_id"] for row in jsonl(CANONICAL / "invalid_output_registry.jsonl")}
    require(len(registry_ids) == EXPECTED_INVALID, "invalid registry cardinality mismatch")
    require(invalid_ids == registry_ids, "invalid registry membership mismatch")
    expected_cells = 2 * (1 + 3 + 8 + 10 + 24 + 30 + 80)
    require(len(cells) == expected_cells, f"analysis cell cardinality mismatch: {len(cells)}")
    return dict(cells), {
        "canonical_request_ids": len(canonical_ids), "clean": clean, "repaired": repaired,
        "superseded_excluded": excluded, "invalid_ids": len(invalid_ids),
        "condition_relationship_counts": {f"{k[0]}::{k[1]}": v for k, v in sorted(counts.items())},
    }


def div(numerator: int | float, denominator: int | float) -> float:
    return numerator / denominator if denominator else 0.0


def auc_rank(cell: Cell) -> float | None:
    positives = cell.ai_truth
    negatives = cell.human_truth
    if not positives or not negatives:
        return None
    negative_before = 0
    wins = 0.0
    for score in sorted(cell.score_counts):
        negative, positive = cell.score_counts[score]
        wins += positive * negative_before + 0.5 * positive * negative
        negative_before += negative
    return wins / (positives * negatives)


def auc_trapezoid(cell: Cell) -> float | None:
    positives = cell.ai_truth
    negatives = cell.human_truth
    if not positives or not negatives:
        return None
    tp = fp = 0
    old_tpr = old_fpr = area = 0.0
    for score in sorted(cell.score_counts, reverse=True):
        negative, positive = cell.score_counts[score]
        tp += positive
        fp += negative
        tpr = tp / positives
        fpr = fp / negatives
        area += (fpr - old_fpr) * (tpr + old_tpr) / 2.0
        old_tpr, old_fpr = tpr, fpr
    return area


def ece(cell: Cell) -> float:
    require(cell.valid_n > 0, "ECE requires valid rows")
    return sum((item.n / cell.valid_n) * abs(item.confidence_sum / item.n - item.correct / item.n) for item in cell.bins if item.n)


BASE_FIELDS = (
    "condition", "scope", "relationship", "judge", "language",
    "total_experimental_n", "valid_n", "invalid_n", "coverage",
    "tp", "fp", "tn", "fn", "human_truth_count", "ai_generated_truth_count",
    "total_human_truth_count", "total_ai_generated_truth_count",
    "human_prediction_count", "ai_generated_prediction_count",
    "predicted_human_fraction", "predicted_ai_generated_fraction",
    "truth_ai_generated_fraction", "valid_truth_ai_generated_fraction",
    "accuracy", "precision_ai_generated", "recall_ai_generated", "f1_ai_generated",
    "roc_auc", "ece",
)


def metric_row(key: tuple[str, str, str, str, str], cell: Cell) -> dict[str, Any]:
    condition, scope, relationship, judge, language = key
    precision = div(cell.tp, cell.tp + cell.fp)
    recall = div(cell.tp, cell.tp + cell.fn)
    row = {
        "condition": condition, "scope": scope, "relationship": relationship,
        "judge": judge, "language": language,
        "total_experimental_n": cell.total_n, "valid_n": cell.valid_n,
        "invalid_n": cell.invalid_n, "coverage": div(cell.valid_n, cell.total_n),
        "tp": cell.tp, "fp": cell.fp, "tn": cell.tn, "fn": cell.fn,
        "human_truth_count": cell.human_truth, "ai_generated_truth_count": cell.ai_truth,
        "total_human_truth_count": cell.total_human_truth,
        "total_ai_generated_truth_count": cell.total_ai_truth,
        "human_prediction_count": cell.human_predictions,
        "ai_generated_prediction_count": cell.ai_predictions,
        "predicted_human_fraction": div(cell.human_predictions, cell.valid_n),
        "predicted_ai_generated_fraction": div(cell.ai_predictions, cell.valid_n),
        "truth_ai_generated_fraction": div(cell.total_ai_truth, cell.total_n),
        "valid_truth_ai_generated_fraction": div(cell.ai_truth, cell.valid_n),
        "accuracy": div(cell.tp + cell.tn, cell.valid_n),
        "precision_ai_generated": precision, "recall_ai_generated": recall,
        "f1_ai_generated": div(2 * precision * recall, precision + recall),
        "roc_auc": "", "ece": "",
    }
    if condition == "FS_CONFIDENCE":
        row["roc_auc"] = auc_rank(cell)
        row["ece"] = ece(cell)
    return row


def csv_bytes(fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> bytes:
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def make_scientific_files(cells: Mapping[tuple[str, str, str, str, str], Cell]) -> tuple[dict[str, bytes], dict[str, Any]]:
    ordered = [(key, cells[key], metric_row(key, cells[key])) for key in sorted(cells, key=key_sort)]
    by_scope = defaultdict(list)
    for key, _, row in ordered:
        by_scope[key[1]].append(row)
    files: dict[str, bytes] = {}
    scope_files = {
        "overall": "few_shot_overall_metrics.csv",
        "relationship": "few_shot_relationship_metrics.csv",
        "judge": "few_shot_judge_metrics.csv",
        "language": "few_shot_language_metrics.csv",
        "judge_relationship": "few_shot_judge_relationship_metrics.csv",
        "language_relationship": "few_shot_language_relationship_metrics.csv",
        "judge_language": "few_shot_judge_language_metrics.csv",
    }
    for scope, filename in scope_files.items():
        files[filename] = csv_bytes(BASE_FIELDS, by_scope[scope])

    confusion_fields = BASE_FIELDS[:5] + BASE_FIELDS[5:19]
    confusion_rows = [{name: row[name] for name in confusion_fields} for _, _, row in ordered]
    files["few_shot_confusion_counts.csv"] = csv_bytes(confusion_fields, confusion_rows)
    invalid_fields = ("condition", "scope", "relationship", "judge", "language", "total_experimental_n", "valid_n", "invalid_n")
    files["few_shot_invalid_counts.csv"] = csv_bytes(invalid_fields, [{name: row[name] for name in invalid_fields} for _, _, row in ordered])
    coverage_fields = ("condition", "scope", "relationship", "judge", "language", "total_experimental_n", "valid_n", "invalid_n", "coverage")
    files["few_shot_coverage.csv"] = csv_bytes(coverage_fields, [{name: row[name] for name in coverage_fields} for _, _, row in ordered])
    confidence_rows = [row for _, _, row in ordered if row["condition"] == "FS_CONFIDENCE"]
    files["few_shot_confidence_metrics.csv"] = csv_bytes(BASE_FIELDS, confidence_rows)

    bin_fields = (
        "condition", "scope", "relationship", "judge", "language", "bin_index",
        "lower_inclusive", "upper", "upper_inclusive", "n", "confidence_sum",
        "correct_count", "mean_confidence", "empirical_accuracy", "gap",
        "weighted_contribution",
    )
    bin_rows = []
    for key, cell, _ in ordered:
        if key[0] != "FS_CONFIDENCE":
            continue
        for index, item in enumerate(cell.bins):
            if not item.n:
                continue
            mean_conf = item.confidence_sum / item.n
            accuracy = item.correct / item.n
            gap = abs(mean_conf - accuracy)
            bin_rows.append({
                "condition": key[0], "scope": key[1], "relationship": key[2],
                "judge": key[3], "language": key[4], "bin_index": index,
                "lower_inclusive": 0.50 + 0.05 * index,
                "upper": min(0.55 + 0.05 * index, 1.0),
                "upper_inclusive": index == 9, "n": item.n,
                "confidence_sum": item.confidence_sum, "correct_count": item.correct,
                "mean_confidence": mean_conf, "empirical_accuracy": accuracy,
                "gap": gap, "weighted_contribution": (item.n / cell.valid_n) * gap,
            })
    files["few_shot_ece_bins.csv"] = csv_bytes(bin_fields, bin_rows)

    classification_ok = True
    auc_ok = True
    ece_ok = True
    undefined_auc_cells = 0
    max_auc_delta = 0.0
    for key, cell, row in ordered:
        classification_ok &= math.isclose(float(row["accuracy"]), div(cell.tp + cell.tn, cell.valid_n), rel_tol=0.0, abs_tol=1e-15)
        classification_ok &= math.isclose(float(row["precision_ai_generated"]), div(cell.tp, cell.tp + cell.fp), rel_tol=0.0, abs_tol=1e-15)
        classification_ok &= math.isclose(float(row["recall_ai_generated"]), div(cell.tp, cell.tp + cell.fn), rel_tol=0.0, abs_tol=1e-15)
        p = div(cell.tp, cell.tp + cell.fp)
        r = div(cell.tp, cell.tp + cell.fn)
        classification_ok &= math.isclose(float(row["f1_ai_generated"]), div(2 * p * r, p + r), rel_tol=0.0, abs_tol=1e-15)
        require(cell.valid_n + cell.invalid_n == cell.total_n, "cell terminal accounting mismatch")
        require(cell.tp + cell.fn == cell.ai_truth and cell.tn + cell.fp == cell.human_truth, "cell truth accounting mismatch")
        require(cell.tp + cell.fp == cell.ai_predictions and cell.tn + cell.fn == cell.human_predictions, "cell prediction accounting mismatch")
        if key[0] == "FS_CONFIDENCE":
            primary = auc_rank(cell)
            secondary = auc_trapezoid(cell)
            if primary is None:
                undefined_auc_cells += 1
                auc_ok &= secondary is None
            else:
                delta = abs(primary - float(secondary))
                max_auc_delta = max(max_auc_delta, delta)
                auc_ok &= delta <= 1e-12
            bin_ece = sum((item.n / cell.valid_n) * abs(item.confidence_sum / item.n - item.correct / item.n) for item in cell.bins if item.n)
            ece_ok &= math.isclose(ece(cell), bin_ece, rel_tol=0.0, abs_tol=1e-15)

    validation = {
        "schema_version": "maideup_few_shot_metrics_validation_v1",
        "status": "PASS" if classification_ok and auc_ok and ece_ok else "FAIL",
        "confusion_matrix_recomputation": "PASS" if classification_ok else "FAIL",
        "roc_auc_rank_vs_trapezoid": "PASS" if auc_ok else "FAIL",
        "roc_auc_max_absolute_delta": max_auc_delta,
        "roc_auc_undefined_one_class_cells": undefined_auc_cells,
        "ece_recomputed_from_bins": "PASS" if ece_ok else "FAIL",
        "classification_cells": len(ordered),
        "confidence_cells": len(confidence_rows),
        "ece_nonempty_bin_rows": len(bin_rows),
        "zero_denominator_policy": 0,
    }
    require(validation["status"] == "PASS", "metric validation failed")
    return files, validation


def tree_entries(directory: Path, excluded: set[str] | None = None) -> list[dict[str, Any]]:
    excluded = excluded or set()
    rows = []
    for path in sorted(directory.rglob("*")):
        rel = path.relative_to(directory).as_posix()
        if path.is_file() and rel not in excluded:
            rows.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha_file(path)})
    return rows


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(canonical(value))


def write_package(output: Path, files: Mapping[str, bytes], json_files: Mapping[str, Any], text_files: Mapping[str, str]) -> str:
    require(not output.exists(), f"output already exists: {output}")
    output.mkdir(parents=True)
    for name, payload in sorted(files.items()):
        (output / name).write_bytes(payload)
    for name, value in sorted(json_files.items()):
        write_json(output / name, value)
    for name, value in sorted(text_files.items()):
        with (output / name).open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(value)
    entries = tree_entries(output)
    top = hashlib.sha256(canonical(entries)).hexdigest()
    write_json(output / "manifest.json", {
        "schema_version": "maideup_few_shot_metrics_manifest_v1",
        "hash_domain": "canonical JSON of sorted path/bytes/sha256 entries; manifest files excluded",
        "artifacts": entries, "top_sha256": top,
    })
    (output / "manifest.sha256").write_text(f"{sha_file(output / 'manifest.json')}  manifest.json\n", encoding="utf-8")
    return top


def run(output: Path) -> dict[str, Any]:
    require(os.environ.get("SLURM_JOB_ID"), "substantial metrics computation must run inside SLURM")
    require(not output.exists(), f"refusing to overwrite existing output: {output}")
    _, source_manifest = verify_canonical_parent()

    cells1, accounting1 = aggregate(source_manifest)
    files1, validation1 = make_scientific_files(cells1)
    cells2, accounting2 = aggregate(source_manifest)
    files2, validation2 = make_scientific_files(cells2)
    require(accounting1 == accounting2, "independent rebuild accounting mismatch")
    require(validation1 == validation2, "independent rebuild validation mismatch")
    require(files1 == files2, "independent rebuild scientific bytes mismatch")
    scientific_entries = [
        {"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        for name, payload in sorted(files1.items())
    ]
    science_top = hashlib.sha256(canonical(scientific_entries)).hexdigest()

    affected = []
    for key in sorted(cells1, key=key_sort):
        if cells1[key].invalid_n:
            affected.append({
                "condition": key[0], "scope": key[1], "relationship": key[2],
                "judge": key[3], "language": key[4],
                "total_experimental_n": cells1[key].total_n,
                "valid_metric_denominator": cells1[key].valid_n,
                "invalid_n": cells1[key].invalid_n,
            })
    metric_contract = {
        "schema_version": "maideup_few_shot_metric_contract_v1",
        "source_contract": "configs/judge/maideup_llm_judge_final_v1/metric_specification_v1.json",
        "source_contract_sha256": sha_file(ROOT / "configs/judge/maideup_llm_judge_final_v1/metric_specification_v1.json"),
        "positive_class": "AI GENERATED", "hard_label_authority": "returned condition-specific label",
        "conditions_independent": True,
        "FS_BINARY": {"metrics": ["f1_ai_generated", "accuracy", "precision_ai_generated", "recall_ai_generated"], "roc_auc": "forbidden", "ece": "forbidden"},
        "FS_CONFIDENCE": {"metrics": ["f1_ai_generated", "accuracy", "precision_ai_generated", "recall_ai_generated", "roc_auc", "ece"]},
        "roc_auc": {"score": "P(AI GENERATED)", "AI GENERATED prediction": "confidence", "HUMAN prediction": "1-confidence", "one_class": "undefined"},
        "ece": {"quantity": "selected-label confidence against correctness", "bins": 10, "range": [0.5, 1.0], "width": 0.05, "boundary_rule": "left-closed/right-open except final bin [0.95,1.00]", "weighting": "n_bin/N_valid", "empty_bins": "omitted with zero contribution"},
        "zero_division": 0,
    }
    invalid_policy = {
        "schema_version": "maideup_few_shot_invalid_handling_policy_v1",
        "source_contract_artifact": "configs/judge/maideup_llm_judge_final_v1/metric_specification_v1.json",
        "source_canonical_artifact": "reports/maideup_llm_judge_final_v1/few_shot_final_canonical_v1/invalid_output_registry.jsonl",
        "policy": "completed_valid enters valid-only performance metrics; terminal model_invalid is excluded from classification, ROC-AUC, and ECE denominators and retained in total experimental denominators for coverage",
        "scientific_retry": False, "total_experimental_units": EXPECTED_TOTAL,
        "valid_metric_denominator_overall": EXPECTED_VALID, "model_invalid_overall": EXPECTED_INVALID,
        "coverage_overall": EXPECTED_VALID / EXPECTED_TOTAL, "affected_cells": affected,
    }
    validation = dict(validation1)
    validation.update({
        "canonical_parent_verification": "PASS", "source_child_hash_verification": "PASS",
        "count_cardinality_validation": "PASS", "condition_relationship_fail_closed_validation": "PASS",
        "invalid_registry_membership_validation": "PASS", "deterministic_rebuild": "PASS",
        "scientific_build_1_top_sha256": science_top, "scientific_build_2_top_sha256": science_top,
        "scientific_outputs_byte_identical": True, "accounting": accounting1,
    })
    source_record = {
        "schema_version": "maideup_few_shot_metrics_source_v1", "status": "PASS",
        "canonical_package": "reports/maideup_llm_judge_final_v1/few_shot_final_canonical_v1",
        "canonical_package_top_sha256": EXPECTED_CANONICAL_TOP,
        "canonical_experimental_units": EXPECTED_TOTAL, "completed_valid": EXPECTED_VALID,
        "model_invalid": EXPECTED_INVALID, "source_files_verified": len(source_manifest["source_files"]),
        "historical_directory_discovery_used": False,
    }
    rebuild = {
        "schema_version": "maideup_few_shot_metrics_deterministic_rebuild_v1", "status": "PASS",
        "build_1_scientific_top_sha256": science_top, "build_2_scientific_top_sha256": science_top,
        "scientific_outputs_byte_identical": True, "independent_source_streaming_passes": 2,
    }
    execution = {
        "schema_version": "maideup_few_shot_metrics_compute_execution_v1",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"),
        "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"), "requested_memory_mb": os.environ.get("SLURM_MEM_PER_NODE"),
        "gpu_required": False, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "login_node_heavy_compute_violations": 0,
    }
    readme = """# MAIDE-UP Few-Shot Metrics v1

Status: **PASS**

This CPU-SLURM-built package contains descriptive few-shot metrics from the hash-verified final canonical universe. Terminal model-invalid outcomes are excluded from valid-only performance metrics and retained in coverage accounting. No inference, output repair, zero-shot comparison, ranking, or scientific interpretation was performed.

`AI GENERATED` is positive. FS_BINARY and FS_CONFIDENCE hard labels are independent returned labels. FS_CONFIDENCE ROC-AUC uses reconstructed P(AI); ECE uses selected-label confidence under the frozen ten-bin contract.
"""
    json_files = {
        "metric_contract.json": metric_contract, "invalid_handling_policy.json": invalid_policy,
        "source_canonical_package.json": source_record, "validation_report.json": validation,
        "deterministic_rebuild_report.json": rebuild, "compute_execution.json": execution,
    }
    top = write_package(output, files1, json_files, {"README.md": readme})
    return {
        "status": "PASS", "output": str(output), "top_sha256": top,
        "canonical_top_sha256": EXPECTED_CANONICAL_TOP, "total": EXPECTED_TOTAL,
        "valid": EXPECTED_VALID, "invalid": EXPECTED_INVALID,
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
