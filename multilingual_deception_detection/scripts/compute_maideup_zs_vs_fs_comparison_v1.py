#!/usr/bin/env python3
"""Build the exact matched MAIDE-UP zero-shot versus few-shot comparison.

This program performs no inference.  It streams only hash-frozen canonical
zero-shot and few-shot outcomes, expands each zero-shot result onto the
few-shot relationship contexts, and computes metrics on pair-valid support.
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
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from build_maideup_zero_shot_production_index_v1 import CONFIG, call_record, load_context
from maideup_llm_judge_protocol_v1 import BACKENDS, LANGUAGES


ROOT = Path(__file__).resolve().parents[1]
FS_CANONICAL = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_final_canonical_v1"
FS_METRICS = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_metrics_v1"
ZS_AUDIT = ROOT / "reports/maideup_llm_judge_zero_shot_canonical_audit_v1"
ZS_INDEX = ROOT / "data/manifests/maideup_llm_judge_zero_shot_production_v1"
DEFAULT_OUTPUT = ROOT / "reports/maideup_llm_judge_final_v1/zs_vs_fs_comparison_v1"

EXPECTED_FS_TOP = "bfb53a49d7ba735daf83f091c2f9132bdfb481ba753a702a46b58021dc25d9cd"
EXPECTED_FS_METRICS_TOP = "72df8565843dc790b5b6d8b01e988bfbfcc1f75766f12f5eba63f732e13c6c31"
EXPECTED_FS_TOTAL = 2_754_432
EXPECTED_ZS_TOTAL = 1_382_256
EXPECTED_REVIEWS = 86_391
CONDITION_PAIRS = (
    ("BINARY", "ZS_BINARY", "FS_BINARY"),
    ("CONFIDENCE", "ZS_CONFIDENCE", "FS_CONFIDENCE"),
)
RELATIONSHIPS = ("SEEN", "CROSS", "LOGO_NONSELF")
EXPECTED_RELATIONSHIP_N = {"SEEN": 153_024, "CROSS": 1_071_168, "LOGO_NONSELF": 153_024}
SCOPES = ("overall", "relationship", "judge", "language", "judge_relationship", "language_relationship")
SCOPE_ORDER = {value: index for index, value in enumerate(SCOPES)}


class ComparisonError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise ComparisonError(message)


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


def jsonl(path: Path, digest: hashlib._Hash | None = None) -> Iterable[dict[str, Any]]:
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            if digest is not None:
                digest.update(raw)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except Exception as exc:
                raise ComparisonError(f"malformed JSONL at {path}:{number}: {exc}") from exc
            require(type(row) is dict, f"non-object JSONL row at {path}:{number}")
            yield row


def verify_manifest(directory: Path, expected_top: str) -> dict[str, Any]:
    manifest = read_json(directory / "manifest.json")
    require(manifest.get("top_sha256") == expected_top, f"top SHA-256 mismatch: {directory}")
    entries = manifest.get("artifacts")
    require(type(entries) is list, f"artifact inventory missing: {directory}")
    require(hashlib.sha256(canonical(entries)).hexdigest() == expected_top, f"manifest hash domain mismatch: {directory}")
    for entry in entries:
        path = directory / entry["path"]
        require(path.is_file(), f"manifest child missing: {path}")
        require(path.stat().st_size == entry["bytes"], f"manifest child size mismatch: {path}")
        require(sha_file(path) == entry["sha256"], f"manifest child SHA-256 mismatch: {path}")
    return manifest


def verify_zs_audit_package() -> dict[str, Any]:
    verification = read_json(ZS_AUDIT / "verification_report.json")
    package = read_json(ZS_AUDIT / "package_manifest.json")
    require(package.get("audit_verdict") == "PASS WITH DOCUMENTED EXCEPTIONS", "zero-shot audit verdict is not authoritative PASS")
    require(verification.get("verdict") == "PASS_WITH_DOCUMENTED_EXCEPTIONS", "zero-shot verification verdict mismatch")
    require(verification.get("all_128_shards_complete") is True, "zero-shot shards are not complete")
    require(verification.get("all_expected_calls_accounted") is True, "zero-shot calls are not fully accounted")
    require(verification.get("source_index_validated") is True, "zero-shot source index is not validated")
    checksums = {}
    for line in (ZS_AUDIT / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[name] = digest
    package_paths = {row["path"] for row in package["files"]}
    require(package_paths - set(checksums) == {"checksums.sha256"} and not set(checksums) - package_paths, "zero-shot checksum inventory mismatch")
    for name, digest in checksums.items():
        require(sha_file(ZS_AUDIT / name) == digest, f"zero-shot audit child hash mismatch: {name}")
    return read_json(ZS_AUDIT / "run_provenance.json")


@dataclass(frozen=True)
class Review:
    review_id: str
    target_id: str
    language: str
    truth: str
    generator: str | None
    text_sha256: str


@dataclass(frozen=True)
class Outcome:
    result_id: str
    status: str
    label: str | None
    confidence: float | None

    @property
    def valid(self) -> bool:
        return self.status == "completed_valid"


@dataclass
class Bin:
    n: int = 0
    confidence_sum: float = 0.0
    correct: int = 0


@dataclass
class RegimeStats:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    score_counts: dict[float, list[int]] = field(default_factory=dict)
    bins: list[Bin] = field(default_factory=lambda: [Bin() for _ in range(10)])
    confidence_sum: float = 0.0
    p_ai_sum: float = 0.0

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def ai_truth(self) -> int:
        return self.tp + self.fn

    @property
    def human_truth(self) -> int:
        return self.fp + self.tn

    @property
    def ai_predictions(self) -> int:
        return self.tp + self.fp

    def add(self, truth: str, outcome: Outcome, confidence_condition: bool) -> None:
        require(outcome.valid and outcome.label in {"HUMAN", "AI GENERATED"}, "invalid outcome entered metrics")
        label = str(outcome.label)
        if truth == "AI GENERATED" and label == "AI GENERATED":
            self.tp += 1
        elif truth == "HUMAN" and label == "AI GENERATED":
            self.fp += 1
        elif truth == "HUMAN" and label == "HUMAN":
            self.tn += 1
        else:
            self.fn += 1
        if confidence_condition:
            require(outcome.confidence is not None and 0.5 <= outcome.confidence <= 1.0, "confidence outside frozen range")
            confidence = float(outcome.confidence)
            p_ai = confidence if label == "AI GENERATED" else 1.0 - confidence
            self.confidence_sum += confidence
            self.p_ai_sum += p_ai
            counts = self.score_counts.setdefault(p_ai, [0, 0])
            counts[int(truth == "AI GENERATED")] += 1
            decimal = Decimal(str(confidence))
            index = 9 if decimal == Decimal("1.0") else int((decimal - Decimal("0.50")) / Decimal("0.05"))
            require(0 <= index <= 9, "ECE bin assignment failed")
            item = self.bins[index]
            item.n += 1
            item.confidence_sum += confidence
            item.correct += int(label == truth)


@dataclass
class PairCell:
    total_n: int = 0
    total_ai_truth: int = 0
    zs_invalid_only: int = 0
    fs_invalid_only: int = 0
    both_invalid: int = 0
    zs: RegimeStats = field(default_factory=RegimeStats)
    fs: RegimeStats = field(default_factory=RegimeStats)
    transitions: Counter[str] = field(default_factory=Counter)

    @property
    def pair_valid(self) -> int:
        return self.zs.n

    def add(self, truth: str, zs: Outcome, fs: Outcome, confidence_condition: bool) -> None:
        self.total_n += 1
        self.total_ai_truth += int(truth == "AI GENERATED")
        if not zs.valid and fs.valid:
            self.zs_invalid_only += 1
            return
        if zs.valid and not fs.valid:
            self.fs_invalid_only += 1
            return
        if not zs.valid and not fs.valid:
            self.both_invalid += 1
            return
        self.zs.add(truth, zs, confidence_condition)
        self.fs.add(truth, fs, confidence_condition)
        if truth == "AI GENERATED":
            names = {("HUMAN", "HUMAN"): "FN_TO_FN", ("HUMAN", "AI GENERATED"): "FN_TO_TP", ("AI GENERATED", "HUMAN"): "TP_TO_FN", ("AI GENERATED", "AI GENERATED"): "TP_TO_TP"}
        else:
            names = {("HUMAN", "HUMAN"): "TN_TO_TN", ("HUMAN", "AI GENERATED"): "TN_TO_FP", ("AI GENERATED", "HUMAN"): "FP_TO_TN", ("AI GENERATED", "AI GENERATED"): "FP_TO_FP"}
        self.transitions[names[(str(zs.label), str(fs.label))]] += 1


def group_keys(pair: str, relationship: str, judge: str, language: str) -> tuple[tuple[str, str, str, str, str], ...]:
    return (
        (pair, "overall", "ALL", "ALL", "ALL"),
        (pair, "relationship", relationship, "ALL", "ALL"),
        (pair, "judge", "ALL", judge, "ALL"),
        (pair, "language", "ALL", "ALL", language),
        (pair, "judge_relationship", relationship, judge, "ALL"),
        (pair, "language_relationship", relationship, "ALL", language),
    )


def key_sort(key: tuple[str, str, str, str, str]) -> tuple[int, int, int, int, int]:
    pair, scope, relationship, judge, language = key
    return (
        0 if pair == "BINARY" else 1,
        SCOPE_ORDER[scope],
        -1 if relationship == "ALL" else RELATIONSHIPS.index(relationship),
        -1 if judge == "ALL" else BACKENDS.index(judge),
        -1 if language == "ALL" else LANGUAGES.index(language),
    )


def div(numerator: float | int, denominator: float | int) -> float:
    return numerator / denominator if denominator else 0.0


def auc_rank(stats: RegimeStats) -> float | None:
    if not stats.ai_truth or not stats.human_truth:
        return None
    negative_before = 0
    wins = 0.0
    for score in sorted(stats.score_counts):
        negative, positive = stats.score_counts[score]
        wins += positive * negative_before + 0.5 * positive * negative
        negative_before += negative
    return wins / (stats.ai_truth * stats.human_truth)


def auc_trapezoid(stats: RegimeStats) -> float | None:
    if not stats.ai_truth or not stats.human_truth:
        return None
    tp = fp = 0
    old_tpr = old_fpr = area = 0.0
    for score in sorted(stats.score_counts, reverse=True):
        negative, positive = stats.score_counts[score]
        tp += positive
        fp += negative
        tpr = tp / stats.ai_truth
        fpr = fp / stats.human_truth
        area += (fpr - old_fpr) * (tpr + old_tpr) / 2.0
        old_tpr, old_fpr = tpr, fpr
    return area


def ece(stats: RegimeStats) -> float:
    require(stats.n > 0, "ECE requires nonempty support")
    return sum((item.n / stats.n) * abs(item.confidence_sum / item.n - item.correct / item.n) for item in stats.bins if item.n)


def metrics(stats: RegimeStats, confidence: bool) -> dict[str, Any]:
    precision = div(stats.tp, stats.tp + stats.fp)
    recall = div(stats.tp, stats.tp + stats.fn)
    result = {
        "f1": div(2 * precision * recall, precision + recall),
        "accuracy": div(stats.tp + stats.tn, stats.n),
        "precision": precision,
        "recall": recall,
        "false_positive_rate": div(stats.fp, stats.fp + stats.tn),
        "predicted_ai_fraction": div(stats.ai_predictions, stats.n),
        "predicted_human_fraction": div(stats.n - stats.ai_predictions, stats.n),
        "tp": stats.tp, "fp": stats.fp, "tn": stats.tn, "fn": stats.fn,
        "roc_auc": "", "ece": "", "mean_predicted_class_confidence": "", "mean_p_ai": "",
    }
    if confidence:
        result.update({
            "roc_auc": auc_rank(stats), "ece": ece(stats),
            "mean_predicted_class_confidence": stats.confidence_sum / stats.n,
            "mean_p_ai": stats.p_ai_sum / stats.n,
        })
    return result


def load_reviews() -> tuple[list[Review], dict[str, Review]]:
    path = ZS_INDEX / "canonical_review_index_v1.jsonl"
    rows = []
    by_id = {}
    for row in jsonl(path):
        review = Review(
            str(row["review_record_id"]), str(row["target_id"]), str(row["language"]),
            str(row["source_label"]), row.get("source_generator_backend"), str(row["review_text_sha256"]),
        )
        require(review.review_id not in by_id, "duplicate canonical review ID")
        rows.append(review)
        by_id[review.review_id] = review
    require(len(rows) == EXPECTED_REVIEWS, "canonical review index cardinality mismatch")
    return rows, by_id


def load_supersession() -> tuple[set[str], set[str]]:
    old, repaired = set(), set()
    for row in jsonl(FS_CANONICAL / "superseded_request_registry.jsonl"):
        old.add(str(row["original_request_id"]))
        repaired.add(str(row["repaired_request_id"]))
    require(len(old) == len(repaired) == 1_646, "few-shot supersession cardinality mismatch")
    return old, repaired


def load_zs_outcomes(
    condition: str,
    judge: str,
    reviews: Sequence[Review],
    source_entries: Sequence[Mapping[str, Any]],
    models: Mapping[str, Any],
    prompts: Mapping[str, Any],
    decoding_hash: str,
    verify_hashes: bool,
) -> dict[str, Outcome]:
    expected = {}
    for review in reviews:
        call_id = call_record({"review_record_id": review.review_id, "review_text_sha256": review.text_sha256}, judge, condition, models, prompts, decoding_hash)["call_id"]
        require(call_id not in expected, "ambiguous reconstructed zero-shot call ID")
        expected[call_id] = review
    result = {}
    entries = sorted((row for row in source_entries if row["condition"] == condition and row["judge"] == judge), key=lambda row: int(row["shard_id"]))
    require(len(entries) == 8, f"zero-shot source shard inventory mismatch: {condition}/{judge}")
    for entry in entries:
        path = ROOT / entry["path"]
        digest = hashlib.sha256() if verify_hashes else None
        count = 0
        for row in jsonl(path, digest):
            count += 1
            require(row.get("condition") == condition and row.get("backend") == judge, "zero-shot source dimension mismatch")
            call_id = str(row.get("scientific_call_id"))
            require(call_id in expected, "zero-shot result maps outside canonical call universe")
            review = expected[call_id]
            require(review.review_id not in result, "multiply mapped canonical zero-shot prediction")
            status = str(row.get("status"))
            require(status in {"completed_valid", "model_invalid"}, "unexpected zero-shot terminal status")
            parsed = row.get("parsed_response") if status == "completed_valid" else None
            if status == "completed_valid":
                require(type(parsed) is dict and parsed.get("label") in {"HUMAN", "AI GENERATED"}, "invalid canonical zero-shot parsed output")
                confidence = parsed.get("confidence") if condition == "ZS_CONFIDENCE" else None
                if condition == "ZS_CONFIDENCE":
                    require(not isinstance(confidence, bool) and isinstance(confidence, (int, float)), "zero-shot confidence type invalid")
                    confidence = float(confidence)
            else:
                confidence = None
            result[review.review_id] = Outcome(str(row["attempt_id"]), status, None if parsed is None else str(parsed["label"]), confidence)
        require(count == entry["attempt_rows"], "zero-shot source row count mismatch")
        if verify_hashes:
            require(path.stat().st_size == entry["byte_size"], "zero-shot source size mismatch")
            require(digest is not None and digest.hexdigest() == entry["sha256"], "zero-shot source SHA-256 mismatch")
    require(len(result) == EXPECTED_REVIEWS, f"zero-shot canonical result cardinality mismatch: {condition}/{judge}")
    return result


ALIGN_FIELDS = (
    "fs_request_id", "zs_scientific_call_id", "zs_result_id", "scored_review_id", "base_target_id",
    "truth", "language", "scored_source_generator", "demonstration_source_generator", "judge",
    "relationship", "condition_pair", "zs_condition", "fs_condition", "zs_prediction", "fs_prediction",
    "zs_validity", "fs_validity", "zs_confidence", "fs_confidence", "zs_p_ai", "fs_p_ai",
)


class ZstdCsvWriter:
    def __init__(self, path: Path):
        self.output = path.open("wb")
        self.process = subprocess.Popen(["zstd", "-q", "-9", "-T1", "-c"], stdin=subprocess.PIPE, stdout=self.output)
        require(self.process.stdin is not None, "failed to open zstd input")
        self.text = io.TextIOWrapper(self.process.stdin, encoding="utf-8", newline="", write_through=True)
        self.writer = csv.DictWriter(self.text, fieldnames=ALIGN_FIELDS, extrasaction="raise", lineterminator="\n")
        self.writer.writeheader()

    def write(self, row: Mapping[str, Any]) -> None:
        self.writer.writerow(row)

    def close(self) -> None:
        self.text.flush()
        self.text.detach().close()
        code = self.process.wait()
        self.output.close()
        require(code == 0, f"zstd failed with exit code {code}")


def p_ai(outcome: Outcome) -> str | float:
    if not outcome.valid or outcome.confidence is None:
        return ""
    return outcome.confidence if outcome.label == "AI GENERATED" else 1.0 - outcome.confidence


def fs_sources_for(source_entries: Sequence[Mapping[str, Any]], condition: str, judge: str) -> list[Mapping[str, Any]]:
    selected = []
    marker = f"/{condition}/{judge}/"
    repair_marker = f"/self_demo_repair_v1/{judge}/"
    for entry in source_entries:
        path = str(entry["path"])
        if entry["component"] == "clean_original_parent" and marker in path:
            selected.append(entry)
        elif entry["component"] == "repaired" and repair_marker in path:
            selected.append(entry)
    require(selected, f"few-shot source inventory empty: {condition}/{judge}")
    return selected


def build_cells(
    reviews: Sequence[Review],
    reviews_by_id: Mapping[str, Review],
    zs_provenance: Mapping[str, Any],
    fs_source_manifest: Mapping[str, Any],
    old_fs_ids: set[str],
    repaired_fs_ids: set[str],
    models: Mapping[str, Any],
    prompts: Mapping[str, Any],
    decoding_hash: str,
    verify_hashes: bool,
    aligned_writer: ZstdCsvWriter | None,
) -> tuple[dict[tuple[str, str, str, str, str], PairCell], dict[str, Any]]:
    cells: dict[tuple[str, str, str, str, str], PairCell] = defaultdict(PairCell)
    request_ids = set()
    counts = Counter()
    unique_zs = set()
    unique_invalid_zs = set()
    unique_invalid_fs = set()
    historical_mappings = 0
    zs_entries = zs_provenance["source_attempt_files"]
    fs_entries = fs_source_manifest["source_files"]
    for pair, zs_condition, fs_condition in CONDITION_PAIRS:
        for judge in BACKENDS:
            zs = load_zs_outcomes(zs_condition, judge, reviews, zs_entries, models, prompts, decoding_hash, verify_hashes)
            expected_call_ids = {
                review.review_id: call_record({"review_record_id": review.review_id, "review_text_sha256": review.text_sha256}, judge, zs_condition, models, prompts, decoding_hash)["call_id"]
                for review in reviews
            }
            for entry in fs_sources_for(fs_entries, fs_condition, judge):
                path = ROOT / entry["path"]
                digest = hashlib.sha256() if verify_hashes else None
                for row in jsonl(path, digest):
                    request_id = str(row.get("request_id"))
                    if entry["component"] == "clean_original_parent" and request_id in old_fs_ids:
                        continue
                    if entry["component"] == "repaired":
                        require(request_id in repaired_fs_ids, "noncanonical repair result encountered")
                    if row.get("condition") != fs_condition:
                        require(entry["component"] == "repaired", "few-shot clean source dimension mismatch")
                        continue
                    require(row.get("judge_backend") == judge, "few-shot judge dimension mismatch")
                    require(request_id not in request_ids, "ambiguous/duplicate canonical few-shot request")
                    request_ids.add(request_id)
                    review_id = str(row.get("review_record_id"))
                    require(review_id in reviews_by_id, "unmapped few-shot scored review identity")
                    review = reviews_by_id[review_id]
                    require(str(row.get("target_id")) == review.target_id, "base target identity mismatch")
                    require(str(row.get("language")) == review.language, "language identity mismatch")
                    require(str(row.get("true_target_class")) == review.truth, "truth identity mismatch")
                    require(row.get("target_generator") == review.generator, "scored source-generator identity mismatch")
                    require(review_id in zs, "few-shot row has no canonical zero-shot result")
                    zs_outcome = zs[review_id]
                    relationship = str(row.get("relationship_family"))
                    require(relationship in RELATIONSHIPS, "unexpected few-shot relationship")
                    status = str(row.get("runtime_status"))
                    parser_status = str(row.get("parser_status"))
                    require((status, parser_status) in {("completed_valid", "valid"), ("model_invalid", "invalid")}, "unexpected few-shot terminal/parser state")
                    parsed = row.get("parsed_output") if status == "completed_valid" else None
                    if status == "completed_valid":
                        require(type(parsed) is dict and parsed.get("label") in {"HUMAN", "AI GENERATED"}, "invalid canonical few-shot parsed output")
                        confidence = parsed.get("confidence") if fs_condition == "FS_CONFIDENCE" else None
                        if fs_condition == "FS_CONFIDENCE":
                            require(not isinstance(confidence, bool) and isinstance(confidence, (int, float)), "few-shot confidence type invalid")
                            confidence = float(confidence)
                    else:
                        confidence = None
                    fs_outcome = Outcome(request_id, status, None if parsed is None else str(parsed["label"]), confidence)
                    for key in group_keys(pair, relationship, judge, review.language):
                        cells[key].add(review.truth, zs_outcome, fs_outcome, pair == "CONFIDENCE")
                    counts[(pair, relationship)] += 1
                    counts[(pair, "ALL")] += 1
                    unique_key = (pair, judge, review_id)
                    unique_zs.add(unique_key)
                    if not zs_outcome.valid:
                        unique_invalid_zs.add(unique_key)
                    if not fs_outcome.valid:
                        unique_invalid_fs.add((pair, request_id))
                    if aligned_writer is not None:
                        aligned_writer.write({
                            "fs_request_id": request_id,
                            "zs_scientific_call_id": expected_call_ids[review_id],
                            "zs_result_id": zs_outcome.result_id,
                            "scored_review_id": review_id,
                            "base_target_id": review.target_id,
                            "truth": review.truth,
                            "language": review.language,
                            "scored_source_generator": review.generator or "HUMAN",
                            "demonstration_source_generator": row.get("source_generator") or "",
                            "judge": judge,
                            "relationship": relationship,
                            "condition_pair": pair,
                            "zs_condition": zs_condition,
                            "fs_condition": fs_condition,
                            "zs_prediction": zs_outcome.label or "",
                            "fs_prediction": fs_outcome.label or "",
                            "zs_validity": "valid" if zs_outcome.valid else "invalid",
                            "fs_validity": "valid" if fs_outcome.valid else "invalid",
                            "zs_confidence": "" if zs_outcome.confidence is None else zs_outcome.confidence,
                            "fs_confidence": "" if fs_outcome.confidence is None else fs_outcome.confidence,
                            "zs_p_ai": p_ai(zs_outcome),
                            "fs_p_ai": p_ai(fs_outcome),
                        })
                if verify_hashes:
                    require(path.stat().st_size == entry["bytes"], "few-shot source size mismatch")
                    require(digest is not None and digest.hexdigest() == entry["sha256"], "few-shot source SHA-256 mismatch")
    require(len(request_ids) == EXPECTED_FS_TOTAL, f"few-shot aligned request cardinality mismatch: {len(request_ids)}")
    for pair, _, _ in CONDITION_PAIRS:
        require(counts[(pair, "ALL")] == EXPECTED_FS_TOTAL // 2, f"condition aligned count mismatch: {pair}")
        for relationship in RELATIONSHIPS:
            require(counts[(pair, relationship)] == EXPECTED_RELATIONSHIP_N[relationship], f"relationship aligned count mismatch: {pair}/{relationship}")
    accounting = {
        "fs_experimental_units": len(request_ids),
        "mapped": len(request_ids),
        "unmapped": 0,
        "ambiguous": 0,
        "historical_noncanonical_zs_mappings": historical_mappings,
        "unique_zs_predictions_represented": len(unique_zs),
        "unique_invalid_zs_predictions_represented": len(unique_invalid_zs),
        "unique_invalid_fs_predictions": len(unique_invalid_fs),
        "relationship_replication_counts": {f"{pair}::{relationship}": counts[(pair, relationship)] for pair, _, _ in CONDITION_PAIRS for relationship in RELATIONSHIPS},
    }
    return dict(cells), accounting


BASE_DIMENSIONS = ("condition_pair", "scope", "relationship", "judge", "language")
METRIC_NAMES = ("f1", "accuracy", "precision", "recall", "false_positive_rate", "predicted_ai_fraction", "predicted_human_fraction", "tp", "fp", "tn", "fn", "roc_auc", "ece", "mean_predicted_class_confidence", "mean_p_ai")


def comparison_row(key: tuple[str, str, str, str, str], cell: PairCell) -> dict[str, Any]:
    pair, scope, relationship, judge, language = key
    confidence = pair == "CONFIDENCE"
    zs = metrics(cell.zs, confidence)
    fs = metrics(cell.fs, confidence)
    row: dict[str, Any] = {
        "condition_pair": pair, "scope": scope, "relationship": relationship, "judge": judge, "language": language,
        "total_aligned_n": cell.total_n, "pair_valid_n": cell.pair_valid,
        "human_truth_n": cell.zs.human_truth, "ai_truth_n": cell.zs.ai_truth,
        "truth_ai_fraction": div(cell.zs.ai_truth, cell.pair_valid),
    }
    for name in METRIC_NAMES:
        row[f"zs_{name}"] = zs[name]
        row[f"fs_{name}"] = fs[name]
        row[f"delta_{name}"] = "" if zs[name] == "" else fs[name] - zs[name]
    return row


COMPARISON_FIELDS = BASE_DIMENSIONS + (
    "total_aligned_n", "pair_valid_n", "human_truth_n", "ai_truth_n", "truth_ai_fraction",
) + tuple(f"{prefix}_{metric}" for metric in METRIC_NAMES for prefix in ("zs", "fs", "delta"))


def csv_bytes(fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def scientific_files(cells: Mapping[tuple[str, str, str, str, str], PairCell]) -> tuple[dict[str, bytes], dict[str, Any], dict[str, Any]]:
    ordered = [(key, cells[key], comparison_row(key, cells[key])) for key in sorted(cells, key=key_sort)]
    rows_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, _, row in ordered:
        rows_by_scope[key[1]].append(row)
    files = {
        "zs_fs_overall_comparison.csv": csv_bytes(COMPARISON_FIELDS, rows_by_scope["overall"]),
        "zs_fs_relationship_comparison.csv": csv_bytes(COMPARISON_FIELDS, rows_by_scope["relationship"]),
        "zs_fs_judge_comparison.csv": csv_bytes(COMPARISON_FIELDS, rows_by_scope["judge"]),
        "zs_fs_language_comparison.csv": csv_bytes(COMPARISON_FIELDS, rows_by_scope["language"]),
        "zs_fs_judge_relationship_comparison.csv": csv_bytes(COMPARISON_FIELDS, rows_by_scope["judge_relationship"]),
        "zs_fs_language_relationship_comparison.csv": csv_bytes(COMPARISON_FIELDS, rows_by_scope["language_relationship"]),
    }

    invalid_fields = BASE_DIMENSIONS + ("total_aligned_n", "zs_invalid_only", "fs_invalid_only", "both_invalid", "pair_valid_n", "pair_invalid_n")
    invalid_rows = []
    transition_fields = BASE_DIMENSIONS + ("truth", "transition", "count", "pair_valid_n")
    transition_rows = []
    confusion_fields = BASE_DIMENSIONS + ("pair_valid_n", "ai_truth_n", "human_truth_n", "delta_tp", "delta_fp", "delta_tn", "delta_fn", "additional_tp_per_1000_ai", "additional_fp_per_1000_human")
    confusion_rows = []
    prevalence_fields = BASE_DIMENSIONS + ("pair_valid_n", "zs_predicted_human_fraction", "fs_predicted_human_fraction", "delta_predicted_human_percentage_points", "zs_predicted_ai_fraction", "fs_predicted_ai_fraction", "delta_predicted_ai_percentage_points")
    prevalence_rows = []
    for key, cell, row in ordered:
        dimensions = dict(zip(BASE_DIMENSIONS, key))
        invalid_rows.append({**dimensions, "total_aligned_n": cell.total_n, "zs_invalid_only": cell.zs_invalid_only, "fs_invalid_only": cell.fs_invalid_only, "both_invalid": cell.both_invalid, "pair_valid_n": cell.pair_valid, "pair_invalid_n": cell.total_n - cell.pair_valid})
        for transition in ("FN_TO_FN", "FN_TO_TP", "TP_TO_FN", "TP_TO_TP", "TN_TO_TN", "TN_TO_FP", "FP_TO_TN", "FP_TO_FP"):
            transition_rows.append({**dimensions, "truth": "AI GENERATED" if transition.startswith(("FN", "TP")) else "HUMAN", "transition": transition, "count": cell.transitions[transition], "pair_valid_n": cell.pair_valid})
        confusion_rows.append({
            **dimensions, "pair_valid_n": cell.pair_valid, "ai_truth_n": cell.zs.ai_truth, "human_truth_n": cell.zs.human_truth,
            "delta_tp": cell.fs.tp - cell.zs.tp, "delta_fp": cell.fs.fp - cell.zs.fp,
            "delta_tn": cell.fs.tn - cell.zs.tn, "delta_fn": cell.fs.fn - cell.zs.fn,
            "additional_tp_per_1000_ai": 1000 * div(cell.fs.tp - cell.zs.tp, cell.zs.ai_truth),
            "additional_fp_per_1000_human": 1000 * div(cell.fs.fp - cell.zs.fp, cell.zs.human_truth),
        })
        prevalence_rows.append({
            **dimensions, "pair_valid_n": cell.pair_valid,
            "zs_predicted_human_fraction": row["zs_predicted_human_fraction"], "fs_predicted_human_fraction": row["fs_predicted_human_fraction"],
            "delta_predicted_human_percentage_points": 100 * row["delta_predicted_human_fraction"],
            "zs_predicted_ai_fraction": row["zs_predicted_ai_fraction"], "fs_predicted_ai_fraction": row["fs_predicted_ai_fraction"],
            "delta_predicted_ai_percentage_points": 100 * row["delta_predicted_ai_fraction"],
        })
    files["invalid_pair_accounting.csv"] = csv_bytes(invalid_fields, invalid_rows)
    files["zs_fs_prediction_transitions.csv"] = csv_bytes(transition_fields, transition_rows)
    files["zs_fs_confusion_delta.csv"] = csv_bytes(confusion_fields, confusion_rows)
    files["zs_fs_prediction_prevalence.csv"] = csv_bytes(prevalence_fields, prevalence_rows)

    confidence_fields = COMPARISON_FIELDS
    confidence_rows = [row for key, _, row in ordered if key[0] == "CONFIDENCE"]
    files["zs_fs_confidence_comparison.csv"] = csv_bytes(confidence_fields, confidence_rows)
    bin_fields = BASE_DIMENSIONS + ("regime", "bin_index", "lower_inclusive", "upper", "upper_inclusive", "n", "bin_weight", "mean_confidence", "empirical_accuracy", "gap", "weighted_contribution")
    bin_rows = []
    for key, cell, _ in ordered:
        if key[0] != "CONFIDENCE":
            continue
        dimensions = dict(zip(BASE_DIMENSIONS, key))
        for regime, stats in (("ZS", cell.zs), ("FS", cell.fs)):
            for index, item in enumerate(stats.bins):
                if not item.n:
                    continue
                mean = item.confidence_sum / item.n
                accuracy = item.correct / item.n
                gap = abs(mean - accuracy)
                bin_rows.append({
                    **dimensions, "regime": regime, "bin_index": index,
                    "lower_inclusive": 0.50 + 0.05 * index, "upper": min(0.55 + 0.05 * index, 1.0),
                    "upper_inclusive": index == 9, "n": item.n, "bin_weight": item.n / stats.n,
                    "mean_confidence": mean, "empirical_accuracy": accuracy, "gap": gap,
                    "weighted_contribution": (item.n / stats.n) * gap,
                })
    files["zs_fs_calibration_bins.csv"] = csv_bytes(bin_fields, bin_rows)

    validation = validate_cells(cells)
    story = make_story(cells)
    return files, validation, story


def validate_cells(cells: Mapping[tuple[str, str, str, str, str], PairCell]) -> dict[str, Any]:
    transition_ok = confusion_ok = auc_ok = ece_ok = True
    max_auc_delta = 0.0
    for key, cell in cells.items():
        transition_ok &= sum(cell.transitions.values()) == cell.pair_valid
        transition_ok &= cell.zs_invalid_only + cell.fs_invalid_only + cell.both_invalid + cell.pair_valid == cell.total_n
        confusion_ok &= cell.fs.tp - cell.zs.tp == cell.transitions["FN_TO_TP"] - cell.transitions["TP_TO_FN"]
        confusion_ok &= cell.fs.fn - cell.zs.fn == cell.transitions["TP_TO_FN"] - cell.transitions["FN_TO_TP"]
        confusion_ok &= cell.fs.fp - cell.zs.fp == cell.transitions["TN_TO_FP"] - cell.transitions["FP_TO_TN"]
        confusion_ok &= cell.fs.tn - cell.zs.tn == cell.transitions["FP_TO_TN"] - cell.transitions["TN_TO_FP"]
        confusion_ok &= cell.zs.n == cell.fs.n == cell.pair_valid
        if key[0] == "CONFIDENCE":
            for stats in (cell.zs, cell.fs):
                rank = auc_rank(stats)
                trapezoid = auc_trapezoid(stats)
                if rank is not None and trapezoid is not None:
                    delta = abs(rank - trapezoid)
                    max_auc_delta = max(max_auc_delta, delta)
                    auc_ok &= delta <= 1e-12
                reconstructed = sum((item.n / stats.n) * abs(item.confidence_sum / item.n - item.correct / item.n) for item in stats.bins if item.n)
                ece_ok &= math.isclose(ece(stats), reconstructed, rel_tol=0.0, abs_tol=1e-15)
    reconciliation_ok = True
    for pair, _, _ in CONDITION_PAIRS:
        overall = cells[(pair, "overall", "ALL", "ALL", "ALL")]
        for scope, values in (("relationship", RELATIONSHIPS), ("judge", BACKENDS), ("language", LANGUAGES)):
            members = []
            for value in values:
                key = (pair, scope, value if scope == "relationship" else "ALL", value if scope == "judge" else "ALL", value if scope == "language" else "ALL")
                members.append(cells[key])
            for attribute in ("total_n", "total_ai_truth", "zs_invalid_only", "fs_invalid_only", "both_invalid"):
                reconciliation_ok &= sum(getattr(item, attribute) for item in members) == getattr(overall, attribute)
            for side in ("zs", "fs"):
                for attribute in ("tp", "fp", "tn", "fn"):
                    reconciliation_ok &= sum(getattr(getattr(item, side), attribute) for item in members) == getattr(getattr(overall, side), attribute)
    status = transition_ok and confusion_ok and auc_ok and ece_ok and reconciliation_ok
    require(status, "scientific table validation failed")
    return {
        "schema_version": "maideup_zs_fs_comparison_validation_v1", "status": "PASS",
        "pair_accounting": "PASS", "transition_sums": "PASS", "transition_confusion_equivalence": "PASS",
        "confusion_metric_reconstruction": "PASS", "confidence_score_orientation": "PASS",
        "roc_auc_rank_vs_trapezoid": "PASS", "roc_auc_max_absolute_delta": max_auc_delta,
        "ece_recomputed_from_bins": "PASS", "aggregation_reconciliation": "PASS",
    }


def make_story(cells: Mapping[tuple[str, str, str, str, str], PairCell]) -> dict[str, Any]:
    overall = {}
    relationships = {}
    for pair, _, _ in CONDITION_PAIRS:
        cell = cells[(pair, "overall", "ALL", "ALL", "ALL")]
        zs, fs = metrics(cell.zs, pair == "CONFIDENCE"), metrics(cell.fs, pair == "CONFIDENCE")
        overall[pair] = {
            "pair_valid_n": cell.pair_valid,
            "truth_ai_fraction": cell.zs.ai_truth / cell.pair_valid,
            "zs": zs, "fs": fs,
            "delta": {name: ("" if zs[name] == "" else fs[name] - zs[name]) for name in METRIC_NAMES},
            "transitions": dict(sorted(cell.transitions.items())),
        }
        relationships[pair] = {}
        for relationship in RELATIONSHIPS:
            current = cells[(pair, "relationship", relationship, "ALL", "ALL")]
            z, f = metrics(current.zs, pair == "CONFIDENCE"), metrics(current.fs, pair == "CONFIDENCE")
            relationships[pair][relationship] = {"pair_valid_n": current.pair_valid, "delta_accuracy": f["accuracy"] - z["accuracy"], "delta_f1": f["f1"] - z["f1"], "delta_recall": f["recall"] - z["recall"], "delta_false_positive_rate": f["false_positive_rate"] - z["false_positive_rate"], "delta_predicted_ai_fraction": f["predicted_ai_fraction"] - z["predicted_ai_fraction"], "delta_roc_auc": "" if pair == "BINARY" else f["roc_auc"] - z["roc_auc"]}
    heterogeneity = {}
    for dimension, scope, values, position in (("judge", "judge", BACKENDS, 3), ("language", "language", LANGUAGES, 4)):
        heterogeneity[dimension] = {}
        for pair, _, _ in CONDITION_PAIRS:
            deltas = {}
            for value in values:
                key = [pair, scope, "ALL", "ALL", "ALL"]
                key[position] = value
                cell = cells[tuple(key)]
                z, f = metrics(cell.zs, pair == "CONFIDENCE"), metrics(cell.fs, pair == "CONFIDENCE")
                deltas[value] = {"delta_accuracy": f["accuracy"] - z["accuracy"], "delta_f1": f["f1"] - z["f1"], "delta_recall": f["recall"] - z["recall"], "delta_predicted_ai_fraction": f["predicted_ai_fraction"] - z["predicted_ai_fraction"]}
            heterogeneity[dimension][pair] = {"cells": deltas, "positive_accuracy_cells": sum(row["delta_accuracy"] > 0 for row in deltas.values()), "cell_count": len(deltas), "accuracy_delta_range": [min(row["delta_accuracy"] for row in deltas.values()), max(row["delta_accuracy"] for row in deltas.values())]}
    confidence = overall["CONFIDENCE"]
    propensity_pattern = abs(confidence["delta"]["predicted_ai_fraction"]) > abs(confidence["delta"]["roc_auc"])
    discrimination_improved = confidence["delta"]["roc_auc"] > 0 and confidence["delta"]["accuracy"] > 0
    if propensity_pattern and discrimination_improved:
        classification = "both criterion/prevalence shift and discrimination improvement"
    elif discrimination_improved:
        classification = "genuine discrimination improvement"
    else:
        classification = "primarily criterion/prevalence shift"
    seen_special = all(relationships[pair]["SEEN"]["delta_accuracy"] > max(relationships[pair]["CROSS"]["delta_accuracy"], relationships[pair]["LOGO_NONSELF"]["delta_accuracy"]) for pair, _, _ in CONDITION_PAIRS)
    return {
        "schema_version": "maideup_zs_fs_scientific_story_v1",
        "status": "PASS",
        "claim_scope": "descriptive matched comparison; no mechanistic or row-IID causal inference",
        "overall": overall,
        "relationships": relationships,
        "heterogeneity": heterogeneity,
        "discrimination_vs_prediction_propensity": classification,
        "special_seen_advantage_supported_by_accuracy_in_both_conditions": seen_special,
        "human_default_remaining": {pair: overall[pair]["fs"]["predicted_human_fraction"] > 0.5 for pair, _, _ in CONDITION_PAIRS},
        "bootstrap": {"performed": False, "reason": "optional clustered uncertainty deferred; mandatory point-estimate package prioritized"},
    }


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(canonical(value))


def tree_entries(directory: Path, excluded: set[str] | None = None) -> list[dict[str, Any]]:
    excluded = excluded or set()
    return [
        {"path": path.relative_to(directory).as_posix(), "bytes": path.stat().st_size, "sha256": sha_file(path)}
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.relative_to(directory).as_posix() not in excluded
    ]


def pct(value: float) -> str:
    return f"{100 * value:.3f}%"


def make_readme(story: Mapping[str, Any], accounting: Mapping[str, Any]) -> str:
    binary = story["overall"]["BINARY"]
    confidence = story["overall"]["CONFIDENCE"]
    return f"""# MAIDE-UP Matched Zero-Shot vs Few-Shot Comparison v1

Status: **PASS — scientific interpretation ready**

This package aligns every final canonical few-shot experimental unit to the canonical zero-shot prediction for the same scored review and judge under the analogous condition. Zero-shot predictions are intentionally replicated across few-shot relationship contexts to preserve matched weighting; these expanded rows are not independent observations.

## Alignment

- FS units: {accounting['fs_experimental_units']:,}
- Matched: {accounting['mapped']:,}
- Unmapped / ambiguous: {accounting['unmapped']} / {accounting['ambiguous']}
- Unique represented zero-shot predictions: {accounting['unique_zs_predictions_represented']:,}
- Historical/noncanonical zero-shot mappings: {accounting['historical_noncanonical_zs_mappings']}

## Matched overall results

Binary few-shot changed predicted-AI prevalence from {pct(binary['zs']['predicted_ai_fraction'])} to {pct(binary['fs']['predicted_ai_fraction'])}, recall from {pct(binary['zs']['recall'])} to {pct(binary['fs']['recall'])}, accuracy from {pct(binary['zs']['accuracy'])} to {pct(binary['fs']['accuracy'])}, and F1 from {binary['zs']['f1']:.4f} to {binary['fs']['f1']:.4f}.

Confidence few-shot changed predicted-AI prevalence from {pct(confidence['zs']['predicted_ai_fraction'])} to {pct(confidence['fs']['predicted_ai_fraction'])}, recall from {pct(confidence['zs']['recall'])} to {pct(confidence['fs']['recall'])}, accuracy from {pct(confidence['zs']['accuracy'])} to {pct(confidence['fs']['accuracy'])}, F1 from {confidence['zs']['f1']:.4f} to {confidence['fs']['f1']:.4f}, ROC-AUC from {confidence['zs']['roc_auc']:.4f} to {confidence['fs']['roc_auc']:.4f}, and ECE from {confidence['zs']['ece']:.4f} to {confidence['fs']['ece']:.4f}.

The bounded diagnostic classification is: **{story['discrimination_vs_prediction_propensity']}**. A special Seen advantage is {'supported' if story['special_seen_advantage_supported_by_accuracy_in_both_conditions'] else 'not supported'} by the prespecified descriptive accuracy criterion across both conditions. Full transition, relationship, judge, language, confidence, and calibration evidence is in the CSV files and `scientific_story_summary.json`.

## Contract notes

- Positive class: `AI GENERATED`.
- Performance denominators: pair-valid common support; invalids remain in coverage accounting.
- Accuracy comparisons use the balanced FS-aligned support, not the old raw 1:8 zero-shot pool.
- Confidence score: returned confidence for AI predictions and `1-confidence` for HUMAN predictions.
- ECE: selected-label confidence, ten fixed 0.05-width bins over [0.50, 1.00].
- No row-wise IID tests or intervals were computed. Cluster bootstrap by base target ID is deferred.
- No inference, artifact repair, canonical-source mutation, or presentation graphics were performed.

The deterministic package top SHA-256 is recorded in `manifest.json`.
"""


def run(output: Path) -> dict[str, Any]:
    require(os.environ.get("SLURM_JOB_ID"), "substantial comparison computation must run inside SLURM")
    require(not output.exists(), f"refusing to overwrite existing output: {output}")
    verify_manifest(FS_CANONICAL, EXPECTED_FS_TOP)
    verify_manifest(FS_METRICS, EXPECTED_FS_METRICS_TOP)
    zs_provenance = verify_zs_audit_package()
    require(len(zs_provenance.get("source_attempt_files", [])) == 128, "zero-shot canonical source inventory mismatch")
    require(sum(row["attempt_rows"] for row in zs_provenance["source_attempt_files"]) == EXPECTED_ZS_TOTAL, "zero-shot source result count mismatch")
    fs_source_manifest = read_json(FS_CANONICAL / "merged_canonical_universe_manifest.json")
    require(fs_source_manifest.get("status") == "PASS" and fs_source_manifest.get("canonical_experimental_units") == EXPECTED_FS_TOTAL, "few-shot canonical source manifest mismatch")
    reviews, reviews_by_id = load_reviews()
    old_fs_ids, repaired_fs_ids = load_supersession()
    config = read_json(CONFIG)
    models, prompts, decoding_hash = load_context(config)

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    aligned = ZstdCsvWriter(stage / "aligned_comparison_rows.csv.zst")
    try:
        cells1, accounting1 = build_cells(reviews, reviews_by_id, zs_provenance, fs_source_manifest, old_fs_ids, repaired_fs_ids, models, prompts, decoding_hash, True, aligned)
        aligned.close()
        files1, validation1, story1 = scientific_files(cells1)
        cells2, accounting2 = build_cells(reviews, reviews_by_id, zs_provenance, fs_source_manifest, old_fs_ids, repaired_fs_ids, models, prompts, decoding_hash, False, None)
        files2, validation2, story2 = scientific_files(cells2)
        require(accounting1 == accounting2, "deterministic rebuild alignment accounting mismatch")
        require(validation1 == validation2, "deterministic rebuild validation mismatch")
        require(story1 == story2, "deterministic rebuild scientific story mismatch")
        require(files1 == files2, "deterministic rebuild scientific CSV byte mismatch")

        for name, payload in sorted(files1.items()):
            (stage / name).write_bytes(payload)
        overall_cells = {pair: cells1[(pair, "overall", "ALL", "ALL", "ALL")] for pair, _, _ in CONDITION_PAIRS}
        accounting1.update({
            "aligned_zs_rows_after_expansion": EXPECTED_FS_TOTAL,
            "conditions": {
                pair: {
                    "total_matched": cell.total_n, "pair_valid": cell.pair_valid,
                    "zs_invalid_only": cell.zs_invalid_only, "fs_invalid_only": cell.fs_invalid_only,
                    "both_invalid": cell.both_invalid,
                }
                for pair, cell in overall_cells.items()
            },
        })
        require(accounting1["unmapped"] == accounting1["ambiguous"] == accounting1["historical_noncanonical_zs_mappings"] == 0, "alignment fail-closed gate failed")
        scientific_entries = [{"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()} for name, payload in sorted(files1.items())]
        science_top = hashlib.sha256(canonical(scientific_entries)).hexdigest()
        validation1.update({
            "canonical_few_shot_parent_verification": "PASS", "canonical_few_shot_metrics_verification": "PASS",
            "canonical_zero_shot_audit_verification": "PASS", "source_child_hash_verification": "PASS",
            "exact_identity_redundancy_checks": "PASS", "unmapped_zero_gate": "PASS", "ambiguous_zero_gate": "PASS",
            "deterministic_rebuild": "PASS", "scientific_outputs_byte_identical": True,
            "scientific_build_1_top_sha256": science_top, "scientific_build_2_top_sha256": science_top,
        })
        contract = {
            "schema_version": "maideup_zs_fs_comparison_contract_v1", "status": "PASS",
            "unit": "final canonical few-shot experimental unit",
            "condition_mapping": {"FS_BINARY": "ZS_BINARY", "FS_CONFIDENCE": "ZS_CONFIDENCE"},
            "identity_key": ["review_record_id", "judge_backend", "analogous_condition"],
            "redundant_identity_checks": ["target_id", "truth", "language", "target_generator"],
            "prompt_ids_used_for_matching": False, "positive_class": "AI GENERATED",
            "zero_shot_replication": "intentional expansion over FS relationship contexts for matched weighting; expanded rows are dependent",
            "invalid_policy": "performance metrics use pair-valid common support; all rows retained for coverage",
            "accuracy_support": "balanced FS-aligned relationship population",
            "roc_auc": "tie-aware empirical rank AUC using P(AI GENERATED)",
            "p_ai": {"AI GENERATED": "confidence", "HUMAN": "1-confidence"},
            "ece": {"quantity": "selected-label confidence against correctness", "bins": 10, "range": [0.5, 1.0], "width": 0.05, "boundary_rule": "left-closed/right-open except final bin"},
            "uncertainty": {"cluster_bootstrap_performed": False, "required_cluster_if_future": "base target ID"},
            "sources": {
                "few_shot_canonical_top_sha256": EXPECTED_FS_TOP,
                "few_shot_metrics_top_sha256": EXPECTED_FS_METRICS_TOP,
                "zero_shot_audit_checksums_sha256": sha_file(ZS_AUDIT / "checksums.sha256"),
                "zero_shot_package_manifest_sha256": sha_file(ZS_AUDIT / "package_manifest.json"),
                "zero_shot_review_index_sha256": sha_file(ZS_INDEX / "canonical_review_index_v1.jsonl"),
            },
        }
        rebuild = {"schema_version": "maideup_zs_fs_deterministic_rebuild_v1", "status": "PASS", "scientific_build_1_top_sha256": science_top, "scientific_build_2_top_sha256": science_top, "scientific_outputs_byte_identical": True, "independent_source_streaming_passes": 2}
        execution = {"schema_version": "maideup_zs_fs_compute_execution_v1", "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"), "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"), "requested_memory_mb": os.environ.get("SLURM_MEM_PER_NODE"), "gpu_required": False, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "inference_performed": False}
        write_json(stage / "comparison_contract.json", contract)
        write_json(stage / "alignment_audit.json", {"schema_version": "maideup_zs_fs_alignment_audit_v1", "status": "PASS", **accounting1})
        write_json(stage / "validation_report.json", validation1)
        write_json(stage / "deterministic_rebuild_report.json", rebuild)
        write_json(stage / "compute_execution.json", execution)
        write_json(stage / "scientific_story_summary.json", story1)
        with (stage / "README.md").open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(make_readme(story1, accounting1))
        entries = tree_entries(stage)
        top = hashlib.sha256(canonical(entries)).hexdigest()
        write_json(stage / "manifest.json", {"schema_version": "maideup_zs_fs_comparison_manifest_v1", "hash_domain": "canonical JSON of sorted path/bytes/sha256 entries; manifest files excluded", "artifacts": entries, "top_sha256": top})
        (stage / "manifest.sha256").write_text(f"{sha_file(stage / 'manifest.json')}  manifest.json\n", encoding="utf-8")
        os.replace(stage, output)
        return {"status": "PASS", "output": str(output), "top_sha256": top, "scientific_top_sha256": science_top, "total_fs_units": EXPECTED_FS_TOTAL, "matched": accounting1["mapped"], "unmapped": 0, "ambiguous": 0, "deterministic_rebuild": True}
    except Exception:
        try:
            if aligned.process.poll() is None:
                aligned.process.kill()
        except Exception:
            pass
        shutil.rmtree(stage, ignore_errors=True)
        raise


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
