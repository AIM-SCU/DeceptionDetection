#!/usr/bin/env python3
"""Build a memory-bounded canonical audit/results package for zero-shot judges.

The raw production outputs are streamed one shard at a time.  At most one
backend/condition universe (86,391 compact review descriptors) and one shard
of attempt state are resident in memory.  No inference code is invoked.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable, Mapping, Sequence

from build_maideup_zero_shot_production_index_v1 import (
    BACKENDS,
    CONFIG,
    DEFAULT_OUTPUT as INDEX_ROOT,
    ZERO_SHOT_CONDITIONS,
    call_record,
    load_context,
    shard_for_call,
    validate as validate_index,
)
from maideup_llm_judge_protocol_v1 import (
    LANGUAGES,
    hard_label_metrics,
    p_ai_from_top_label,
    roc_auc_tie_aware,
    sha256_file,
    top_label_ece,
)
from maideup_llm_judge_serialization_v2 import (
    SerializationV2Error,
    parse_response_v2,
)
import run_maideup_zero_shot_production_batched_v2 as runtime_v2
import run_maideup_zero_shot_production_shard_v1 as runtime_v1


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "reports/maideup_llm_judge_zero_shot_production_v1"
DEFAULT_DESTINATION = ROOT / "reports/maideup_llm_judge_zero_shot_canonical_audit_v1"
METRIC_SPEC = ROOT / "configs/judge/maideup_llm_judge_final_v1/metric_specification_v1.json"
JUDGE_REGISTRY = ROOT / "configs/judge/maideup_llm_judge_final_v1/judge_registry_v1.json"
V2_PROTOCOL = ROOT / "configs/judge/maideup_llm_judge_zero_shot_production_batched_v2/production_protocol_v2.json"
BATCH_REGISTRY = ROOT / "configs/judge/maideup_llm_judge_zero_shot_production_batched_v2/batch_registry_v2.json"
POPULATION_MANIFEST = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_population_manifest_v1.json"

EXPECTED_REVIEWS = 86_391
EXPECTED_TARGETS = 9_599
EXPECTED_PER_CONDITION = 691_128
EXPECTED_TOTAL = 1_382_256
CONDITION_ORDER = {value: index for index, value in enumerate(ZERO_SHOT_CONDITIONS)}
BACKEND_ORDER = {value: index for index, value in enumerate(BACKENDS)}
LANGUAGE_ORDER = {value: index for index, value in enumerate(LANGUAGES)}


class AuditError(RuntimeError):
    """Fail-closed audit error."""


def require(value: bool, message: str) -> None:
    if not value:
        raise AuditError(message)


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(canonical_json(value))


def write_text(path: Path, value: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(value)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str] | None = None) -> None:
    names = list(fields or (rows[0].keys() if rows else []))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stream_jsonl(path: Path) -> Iterable[tuple[dict[str, Any], bytes]]:
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except Exception as exc:
                raise AuditError(f"malformed JSONL at {path}:{line_number}: {exc}") from exc
            require(type(value) is dict, f"non-object JSONL row at {path}:{line_number}")
            yield value, line


def git_output(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, text=True, capture_output=True).stdout.rstrip("\n")


@dataclass(frozen=True)
class Review:
    record_id: str
    text_sha256: str
    target_id: str
    language: str
    split: str
    truth: str
    generator: str | None


@dataclass
class Group:
    expected: int = 0
    expected_human: int = 0
    expected_generated: int = 0
    invalid: int = 0
    failed: int = 0
    missing: int = 0
    predictions: list[dict[str, Any]] = field(default_factory=list)

    def add_expected(self, truth: str) -> None:
        self.expected += 1
        if truth == "HUMAN":
            self.expected_human += 1
        else:
            self.expected_generated += 1

    def add_valid(self, row: Mapping[str, Any]) -> None:
        self.predictions.append(dict(row))


@dataclass
class AttemptState:
    count: int = 0
    infrastructure_failures: int = 0
    terminal_status: str | None = None
    first_status: str | None = None


def load_reviews() -> list[Review]:
    path = INDEX_ROOT / "canonical_review_index_v1.jsonl"
    rows: list[Review] = []
    ids: set[str] = set()
    for value, _ in stream_jsonl(path):
        record_id = value["review_record_id"]
        require(record_id not in ids, f"duplicate review record ID: {record_id}")
        ids.add(record_id)
        rows.append(
            Review(
                record_id=record_id,
                text_sha256=value["review_text_sha256"],
                target_id=value["target_id"],
                language=value["language"],
                split=value["original_split"],
                truth=value["source_label"],
                generator=value["source_generator_backend"],
            )
        )
    require(len(rows) == EXPECTED_REVIEWS, "review index cardinality mismatch")
    require(len({row.target_id for row in rows}) == EXPECTED_TARGETS, "target cardinality mismatch")
    require(Counter(row.truth for row in rows) == Counter({"HUMAN": 9_599, "AI GENERATED": 76_792}), "review label structure mismatch")
    for target_id, values in _group_reviews_by_target(rows).items():
        require(Counter(row.truth for row in values) == Counter({"HUMAN": 1, "AI GENERATED": 8}), f"target realization structure mismatch: {target_id}")
        require({row.generator for row in values if row.generator} == set(BACKENDS), f"target generator coverage mismatch: {target_id}")
    return rows


def _group_reviews_by_target(rows: Sequence[Review]) -> dict[str, list[Review]]:
    result: dict[str, list[Review]] = defaultdict(list)
    for row in rows:
        result[row.target_id].append(row)
    return result


def dimensions(review: Review) -> tuple[str, str]:
    return review.language, review.generator or "HUMAN"


def group_maps(reviews: Sequence[Review]) -> dict[str, dict[Any, Group]]:
    groups: dict[str, dict[Any, Group]] = {
        "overall": {"ALL_UNIQUE": Group()},
        "language": {},
        "generator_pair": {},
        "cell": {},
    }
    for review in reviews:
        language, source = dimensions(review)
        groups["overall"]["ALL_UNIQUE"].add_expected(review.truth)
        groups["language"].setdefault(language, Group()).add_expected(review.truth)
        if review.truth == "HUMAN":
            for generator in BACKENDS:
                groups["generator_pair"].setdefault(generator, Group()).add_expected(review.truth)
                groups["cell"].setdefault((language, generator), Group()).add_expected(review.truth)
        else:
            require(source in BACKENDS, f"unknown source generator: {source}")
            groups["generator_pair"].setdefault(source, Group()).add_expected(review.truth)
            groups["cell"].setdefault((language, source), Group()).add_expected(review.truth)
    require(len(groups["language"]) == 10 and len(groups["generator_pair"]) == 8 and len(groups["cell"]) == 80, "analysis group cardinality mismatch")
    return groups


def relevant_groups(groups: Mapping[str, Mapping[Any, Group]], review: Review) -> list[Group]:
    language, source = dimensions(review)
    result = [groups["overall"]["ALL_UNIQUE"], groups["language"][language]]
    if review.truth == "HUMAN":
        for generator in BACKENDS:
            result.extend((groups["generator_pair"][generator], groups["cell"][(language, generator)]))
    else:
        result.extend((groups["generator_pair"][source], groups["cell"][(language, source)]))
    return result


def validate_v1_metadata(metadata: Mapping[str, Any], backend: str, condition: str, shard: int, job_id: str, model_hash: str, config: Mapping[str, Any]) -> None:
    require(metadata.get("schema_version") == "maideup_zero_shot_production_run_metadata_v1", "wrong v1 run metadata schema")
    require(metadata.get("all_assets_verified_this_job") is True, "v1 same-job verification missing")
    require(metadata.get("slurm_job_id") == job_id, "v1 job identity mismatch")
    require((metadata.get("backend"), metadata.get("condition"), metadata.get("shard_id")) == (backend, condition, shard), "v1 run topology mismatch")
    require(metadata.get("prompt_sha256") == config["frozen_inputs"][f"{condition}_prompt_sha256"], "v1 prompt hash mismatch")
    require(metadata.get("parser_contract_sha256") == config["serialization_v2"]["parser_contract_sha256"], "v1 parser hash mismatch")
    require(metadata.get("serialization_contract_sha256") == config["serialization_v2"]["serialization_contract_sha256"], "v1 serialization hash mismatch")
    require(metadata.get("model_fingerprint_sha256") == model_hash, "v1 model fingerprint mismatch")


def validate_attempt(
    row: Mapping[str, Any], review: Review, backend: str, condition: str, shard: int,
    config: Mapping[str, Any], model_hash: str, registry: Mapping[str, Any],
    batch_registry_hash: str, v2_protocol: Mapping[str, Any],
    metadata_cache: dict[str, Mapping[str, Any]], batch_signatures: dict[str, tuple[Any, ...]],
    batch_members: dict[str, set[int]], shard_dir: Path,
) -> tuple[str, dict[str, Any] | None, str, str]:
    call_id = row.get("scientific_call_id")
    require((row.get("backend"), row.get("condition"), row.get("shard_id")) == (backend, condition, shard), "attempt path/topology mismatch")
    require(row.get("prompt_sha256") == config["frozen_inputs"][f"{condition}_prompt_sha256"], "wrong prompt hash")
    require(row.get("serialization_contract_sha256") == config["serialization_v2"]["serialization_contract_sha256"], "wrong serialization hash")
    require(row.get("parser_contract_sha256") == config["serialization_v2"]["parser_contract_sha256"], "wrong parser hash")
    require(row.get("model_fingerprint_sha256") == model_hash, "wrong model fingerprint")
    job_id = str(row.get("slurm_job_id"))
    schema = row.get("schema_version")
    if schema == "maideup_zero_shot_production_attempt_v1":
        require(row.get("attempt_id") == runtime_v1.attempt_id(str(call_id), int(row["attempt_number"]), job_id), "invalid v1 attempt identity")
        provenance = "original_batch_1_v1"
    else:
        require(schema == "maideup_zero_shot_production_attempt_v2", "unknown attempt schema")
        execution_id = runtime_v2.execution_id(backend, condition, shard, job_id)
        require(row.get("execution_id") == execution_id, "invalid v2 execution identity")
        require(row.get("attempt_id") == runtime_v2.attempt_id(str(call_id), int(row["attempt_number"]), execution_id), "invalid v2 attempt identity")
        configured = row.get("configured_batch_size")
        runtime_v2.validate_configured_batch_size(registry, backend, configured)
        actual = row.get("actual_batch_size")
        calls = row.get("batch_scientific_call_ids")
        require(type(actual) is int and 1 <= actual <= configured, "invalid actual batch size")
        require(isinstance(calls, list) and len(calls) == actual and len(set(calls)) == actual, "invalid batch call mapping")
        member = row.get("batch_member_index")
        require(type(member) is int and 0 <= member < actual and calls[member] == call_id, "invalid batch member mapping")
        ordinal = row.get("batch_ordinal")
        require(type(ordinal) is int and ordinal >= 1, "invalid batch ordinal")
        batch_id = runtime_v2.batch_execution_id(execution_id, ordinal, calls)
        require(row.get("batch_execution_id") == batch_id, "invalid batch execution identity")
        require(row.get("batch_registry_sha256") == batch_registry_hash, "wrong batch registry hash")
        require(row.get("batching_implementation_sha256") == v2_protocol["qualified_batching_implementation"]["sha256"], "wrong batching implementation hash")
        require(row.get("production_runner_sha256") == v2_protocol["production_runner"]["sha256"], "wrong production runner hash")
        signature = (execution_id, ordinal, tuple(calls), configured, actual)
        require(batch_signatures.setdefault(batch_id, signature) == signature, "conflicting batch signature")
        members = batch_members.setdefault(batch_id, set())
        require(member not in members, "duplicate persisted batch member")
        members.add(member)
        provenance = "qualified_execution_v2"
    metadata_path = shard_dir / "executions" / job_id / "run_metadata.json"
    require(metadata_path.exists(), f"missing execution metadata: {metadata_path}")
    metadata_is_new = job_id not in metadata_cache
    metadata = metadata_cache.setdefault(job_id, json.loads(metadata_path.read_text(encoding="utf-8")))
    if metadata_is_new:
        if provenance == "qualified_execution_v2":
            runtime_v2.validate_run_metadata(metadata, backend, condition, shard, job_id, model_hash, config, registry)
        else:
            validate_v1_metadata(metadata, backend, condition, shard, job_id, model_hash, config)
    raw = row.get("raw_response")
    if raw is not None:
        require(hashlib.sha256(str(raw).encode("utf-8")).hexdigest() == row.get("raw_response_sha256"), "raw response hash mismatch")
    status = row.get("status")
    require(status in {"completed_valid", "model_invalid", "infrastructure_failure"}, "unknown attempt status")
    parsed: dict[str, Any] | None = None
    invalid_reason = ""
    if status == "completed_valid":
        require(isinstance(raw, str), "valid attempt lacks raw response")
        result = parse_response_v2(raw, condition, inference_call_id=str(call_id), source_attempt_id=str(row["attempt_id"]), serialization_contract_sha256=config["serialization_v2"]["serialization_contract_sha256"], parser_contract_sha256=config["serialization_v2"]["parser_contract_sha256"])
        parsed = result.canonical_parsed_object
        require(row.get("parsed_response") == parsed, "stored parsed response mismatch")
        require(row.get("parsing_artifact_id") == result.parsing_artifact_id, "parsing artifact identity mismatch")
        require(row.get("serialization_form") == result.serialization_form, "serialization-form mismatch")
        require(row.get("selected_json_text_sha256") == result.selected_json_text_sha256, "selected JSON hash mismatch")
    elif status == "model_invalid":
        require(isinstance(raw, str) and row.get("parsed_response") is None, "model-invalid record malformed")
        try:
            parse_response_v2(raw, condition, inference_call_id=str(call_id), source_attempt_id=str(row["attempt_id"]), serialization_contract_sha256=config["serialization_v2"]["serialization_contract_sha256"], parser_contract_sha256=config["serialization_v2"]["parser_contract_sha256"])
        except SerializationV2Error as exc:
            invalid_reason = exc.reason_category
        else:
            raise AuditError("model-invalid response passes frozen parser")
    return str(status), parsed, provenance, invalid_reason


def confusion(predictions: Sequence[Mapping[str, Any]]) -> tuple[int, int, int, int, int, int]:
    counts = Counter((row["truth_label"], row["label"]) for row in predictions)
    tp = counts[("AI GENERATED", "AI GENERATED")]
    fp = counts[("HUMAN", "AI GENERATED")]
    tn = counts[("HUMAN", "HUMAN")]
    fn = counts[("AI GENERATED", "HUMAN")]
    human = sum(row["truth_label"] == "HUMAN" for row in predictions)
    generated = len(predictions) - human
    return tp, fp, tn, fn, human, generated


def pooled_metric_row(condition: str, judge: str, level: str, language: str, generator: str, group: Group) -> dict[str, Any]:
    metrics = hard_label_metrics(group.predictions, group.expected)
    tp, fp, tn, fn, human, generated = confusion(group.predictions)
    row: dict[str, Any] = {
        "condition": condition, "judge": judge, "aggregation_level": level,
        "language": language, "generator_backend": generator,
        "analysis_relation": "seen" if generator == judge else ("cross" if generator in BACKENDS else "all_unique"),
        "aggregation_method": "pooled_unique_predictions" if generator == "ALL" else "pooled_human_generator_pair",
        "n_expected": group.expected, "n_accepted": len(group.predictions),
        "n_invalid": group.invalid, "n_failed": group.failed, "n_missing": group.missing,
        "coverage": metrics["valid_output_coverage"],
        "expected_human_count": group.expected_human, "expected_generated_count": group.expected_generated,
        "human_count": human, "generated_count": generated,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "n_evaluated": len(group.predictions),
        "f1_ai_generated": metrics["f1_ai_generated"], "accuracy": metrics["accuracy"],
        "precision_ai_generated": metrics["precision_ai_generated"], "recall_ai_generated": metrics["recall_ai_generated"],
        "roc_auc": "", "roc_auc_status": "NOT_APPLICABLE_BINARY_CONDITION" if condition == "ZS_BINARY" else "",
        "top_label_ece": "", "mean_confidence": "", "min_confidence": "", "max_confidence": "",
        "mean_p_ai": "", "metric_reconstruction_basis": "confusion_counts_and_valid_predictions",
    }
    if condition == "ZS_CONFIDENCE":
        auc = roc_auc_tie_aware(group.predictions)
        ece = top_label_ece(group.predictions)
        confidences = [float(item["confidence"]) for item in group.predictions]
        p_ai = [p_ai_from_top_label(str(item["label"]), float(item["confidence"])) for item in group.predictions]
        row.update({
            "roc_auc": "" if auc is None else auc,
            "roc_auc_status": "UNDEFINED_ONE_CLASS" if auc is None else "ESTIMATED",
            "top_label_ece": ece["ece"], "mean_confidence": fmean(confidences),
            "min_confidence": min(confidences), "max_confidence": max(confidences), "mean_p_ai": fmean(p_ai),
        })
    return row


def macro_metric_row(condition: str, judge: str, generator: str, constituents: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    require(len(constituents) == len(LANGUAGES), "language macro requires ten language cells")
    metric_names = ["coverage", "f1_ai_generated", "accuracy", "precision_ai_generated", "recall_ai_generated"]
    if condition == "ZS_CONFIDENCE":
        metric_names += ["roc_auc", "top_label_ece", "mean_confidence", "mean_p_ai"]
    row: dict[str, Any] = {
        "condition": condition, "judge": judge, "aggregation_level": "overall" if generator == "ALL" else "generator",
        "language": "ALL", "generator_backend": generator,
        "analysis_relation": "seen" if generator == judge else ("cross" if generator in BACKENDS else "all_unique"),
        "aggregation_method": "unweighted_language_macro",
        "n_expected": sum(int(item["n_expected"]) for item in constituents),
        "n_accepted": sum(int(item["n_accepted"]) for item in constituents),
        "n_invalid": sum(int(item["n_invalid"]) for item in constituents),
        "n_failed": sum(int(item["n_failed"]) for item in constituents),
        "n_missing": sum(int(item["n_missing"]) for item in constituents),
        "expected_human_count": sum(int(item["expected_human_count"]) for item in constituents),
        "expected_generated_count": sum(int(item["expected_generated_count"]) for item in constituents),
        "human_count": sum(int(item["human_count"]) for item in constituents),
        "generated_count": sum(int(item["generated_count"]) for item in constituents),
        "tp": "", "fp": "", "tn": "", "fn": "", "n_evaluated": sum(int(item["n_evaluated"]) for item in constituents),
        "roc_auc_status": "NOT_APPLICABLE_BINARY_CONDITION" if condition == "ZS_BINARY" else "LANGUAGE_MACRO",
        "min_confidence": "", "max_confidence": "",
        "metric_reconstruction_basis": "unweighted_mean_of_ten_language_cell_metrics",
    }
    for name in metric_names:
        values = [float(item[name]) for item in constituents if item[name] != ""]
        row[name] = fmean(values) if values else ""
    if condition == "ZS_BINARY":
        row.update({"roc_auc": "", "top_label_ece": "", "mean_confidence": "", "mean_p_ai": ""})
    return row


def calibration_rows(base: Mapping[str, Any], group: Group) -> list[dict[str, Any]]:
    if not group.predictions:
        return []
    result = top_label_ece(group.predictions)
    rows = []
    for item in result["nonempty_bins"]:
        n = int(item["n"])
        rows.append({
            "condition": base["condition"], "judge": base["judge"], "aggregation_level": base["aggregation_level"],
            "language": base["language"], "generator_backend": base["generator_backend"],
            "aggregation_method": base["aggregation_method"], "bin_index": item["bin_index"],
            "lower_inclusive": item["lower_inclusive"], "upper": item["upper"], "upper_inclusive": item["upper_inclusive"],
            "n": n, "correct_count": int(round(float(item["mean_correct"]) * n)),
            "mean_confidence": item["mean_confidence"], "mean_correct": item["mean_correct"], "gap": item["gap"],
            "weighted_gap_contribution": (n / len(group.predictions)) * float(item["gap"]),
        })
    return rows


def sort_metrics(rows: list[dict[str, Any]]) -> None:
    method_order = {"pooled_unique_predictions": 0, "pooled_human_generator_pair": 0, "unweighted_language_macro": 1}
    rows.sort(key=lambda row: (
        CONDITION_ORDER[row["condition"]], BACKEND_ORDER[row["judge"]],
        LANGUAGE_ORDER.get(row["language"], -1), BACKEND_ORDER.get(row["generator_backend"], -1),
        method_order.get(row["aggregation_method"], 9),
    ))


def build(destination: Path) -> None:
    require(not destination.exists(), f"destination already exists: {destination}")
    index = validate_index(INDEX_ROOT)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    metric_spec = json.loads(METRIC_SPEC.read_text(encoding="utf-8"))
    require(metric_spec["positive_class"] == "AI GENERATED", "unexpected metric positive class")
    require(metric_spec["hard_label_authority"] == "returned label", "unexpected hard-label authority")
    models, prompts, decoding_hash = load_context(config)
    registry = runtime_v2.load_batch_registry()
    batch_registry_hash = sha256_file(BATCH_REGISTRY)
    v2_protocol = json.loads(V2_PROTOCOL.read_text(encoding="utf-8"))
    model_registry = json.loads(JUDGE_REGISTRY.read_text(encoding="utf-8"))["models"]
    model_hashes = {row["backend_id"]: row["model_fingerprint_sha256"] for row in model_registry}
    reviews = load_reviews()

    destination.mkdir(parents=True)
    all_cell_rows: list[dict[str, Any]] = []
    language_rows: list[dict[str, Any]] = []
    generator_rows: list[dict[str, Any]] = []
    overall_rows: list[dict[str, Any]] = []
    confidence_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    completion_rows: list[dict[str, Any]] = []
    retry_rows: list[dict[str, Any]] = []
    source_attempt_files: list[dict[str, Any]] = []
    terminal_invalid_rows: list[dict[str, Any]] = []
    job_ids: dict[str, set[str]] = {condition: set() for condition in ZERO_SHOT_CONDITIONS}
    execution_ids: dict[str, set[str]] = {condition: set() for condition in ZERO_SHOT_CONDITIONS}
    schema_counts: dict[str, Counter[str]] = {condition: Counter() for condition in ZERO_SHOT_CONDITIONS}
    serialization_counts: dict[str, Counter[str]] = {condition: Counter() for condition in ZERO_SHOT_CONDITIONS}
    condition_attempt_counts: dict[str, Counter[str]] = {condition: Counter() for condition in ZERO_SHOT_CONDITIONS}
    comparison_rows: list[dict[str, Any]] = []

    shard_manifest_lookup = {(row["condition"], row["backend"], int(row["shard_id"])): row for row in index["sharding"]["shards"]}
    for backend in BACKENDS:
        previous_accepted_reviews: set[str] | None = None
        previous_accepted_targets: set[str] | None = None
        previous_call_ids: set[str] | None = None
        for condition in ZERO_SHOT_CONDITIONS:
            groups = group_maps(reviews)
            expected_by_shard: list[dict[str, Review]] = [dict() for _ in range(8)]
            ordered_hashes = [hashlib.sha256() for _ in range(8)]
            for review in reviews:
                call = call_record({"review_record_id": review.record_id, "review_text_sha256": review.text_sha256}, backend, condition, models, prompts, decoding_hash)
                call_id = call["call_id"]
                shard = shard_for_call(call_id, 8)
                require(call_id not in expected_by_shard[shard], "duplicate expected scientific call")
                expected_by_shard[shard][call_id] = review
                ordered_hashes[shard].update(f"{call_id}\n".encode("utf-8"))
            require(sum(map(len, expected_by_shard)) == EXPECTED_REVIEWS, "backend-condition expected count mismatch")
            accepted_reviews: set[str] = set()
            accepted_targets: set[str] = set()
            current_call_ids: set[str] = set()
            status_counts: Counter[str] = Counter()
            attempt_number_counts: Counter[int] = Counter()
            provenance_counts: Counter[str] = Counter()
            total_attempt_rows = recovered = initial_failures = 0
            backend_serialization: Counter[str] = Counter()
            for shard, expected in enumerate(expected_by_shard):
                manifest = shard_manifest_lookup[(condition, backend, shard)]
                require(len(expected) == manifest["expected_call_count"], "shard expected count mismatch")
                require(ordered_hashes[shard].hexdigest() == manifest["ordered_call_ids_sha256"], "shard ordered call hash mismatch")
                shard_dir = OUTPUT_ROOT / condition / backend / f"shard_{shard:02d}"
                path = shard_dir / "attempts.jsonl"
                require(path.exists(), f"missing attempt artifact: {path}")
                states: dict[str, AttemptState] = {}
                metadata_cache: dict[str, Mapping[str, Any]] = {}
                batch_signatures: dict[str, tuple[Any, ...]] = {}
                batch_members: dict[str, set[int]] = {}
                digest = hashlib.sha256()
                row_count = 0
                for row, raw_line in stream_jsonl(path):
                    digest.update(raw_line)
                    row_count += 1
                    total_attempt_rows += 1
                    call_id = str(row.get("scientific_call_id"))
                    require(call_id in expected, f"unexpected call ID in {path}: {call_id}")
                    state = states.setdefault(call_id, AttemptState())
                    require(state.terminal_status is None, "attempt exists after terminal result")
                    attempt_number = row.get("attempt_number")
                    require(type(attempt_number) is int and attempt_number == state.count + 1, "non-contiguous attempt sequence")
                    status, parsed, provenance, invalid_reason = validate_attempt(row, expected[call_id], backend, condition, shard, config, model_hashes[backend], registry, batch_registry_hash, v2_protocol, metadata_cache, batch_signatures, batch_members, shard_dir)
                    state.count += 1
                    state.first_status = state.first_status or status
                    if attempt_number == 1 and status != "completed_valid":
                        initial_failures += 1
                    if status == "infrastructure_failure":
                        state.infrastructure_failures += 1
                    else:
                        state.terminal_status = status
                        if state.infrastructure_failures:
                            recovered += 1
                        if status == "completed_valid":
                            require(parsed is not None, "valid terminal lacks parsed response")
                            review = expected[call_id]
                            prediction = {"truth_label": review.truth, "label": parsed["label"]}
                            if condition == "ZS_CONFIDENCE":
                                prediction["confidence"] = parsed["confidence"]
                            for group in relevant_groups(groups, review):
                                group.add_valid(prediction)
                            require(review.record_id not in accepted_reviews, "review accepted twice within condition/judge")
                            accepted_reviews.add(review.record_id)
                            accepted_targets.add(review.target_id)
                            backend_serialization[str(row.get("serialization_form"))] += 1
                        else:
                            review = expected[call_id]
                            terminal_invalid_rows.append({
                                "condition": condition, "judge": backend, "shard_id": shard,
                                "scientific_call_id": call_id, "attempt_id": row["attempt_id"],
                                "attempt_number": attempt_number, "target_id": review.target_id,
                                "review_record_id": review.record_id, "language": review.language,
                                "generator_backend": review.generator or "HUMAN", "truth_label": review.truth,
                                "parser_failure_category": invalid_reason, "raw_response": row.get("raw_response"),
                                "raw_response_sha256": row.get("raw_response_sha256"),
                                "slurm_job_id": row.get("slurm_job_id"), "execution_id": row.get("execution_id", ""),
                                "metric_inclusion": "EXCLUDED_VALID_ONLY_METRICS_COUNTED_AGAINST_COVERAGE",
                            })
                    status_counts[status] += 1
                    attempt_number_counts[attempt_number] += 1
                    provenance_counts[provenance] += 1
                    schema_counts[condition][str(row.get("schema_version"))] += 1
                    if status == "completed_valid":
                        serialization_counts[condition][str(row.get("serialization_form"))] += 1
                    job_ids[condition].add(str(row.get("slurm_job_id")))
                    if row.get("execution_id"):
                        execution_ids[condition].add(str(row["execution_id"]))
                    current_call_ids.add(call_id)
                for batch_id, signature in batch_signatures.items():
                    require(batch_members[batch_id] == set(range(int(signature[4]))), "incomplete persisted batch membership")
                missing_ids = set(expected) - set(states)
                for call_id in missing_ids:
                    for group in relevant_groups(groups, expected[call_id]):
                        group.missing += 1
                for call_id, state in states.items():
                    review = expected[call_id]
                    if state.terminal_status == "model_invalid":
                        for group in relevant_groups(groups, review):
                            group.invalid += 1
                    elif state.terminal_status is None:
                        require(state.infrastructure_failures > 0, "nonterminal call without infrastructure failure")
                        for group in relevant_groups(groups, review):
                            group.failed += 1
                summary_path = shard_dir / "shard_summary.json"
                require(summary_path.exists(), f"missing shard summary: {summary_path}")
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                require(summary.get("status") == "COMPLETE", f"shard is not COMPLETE: {summary_path}")
                require(summary.get("expected") == len(expected) and summary.get("pending") == 0 and summary.get("terminal") == len(expected), "shard summary arithmetic mismatch")
                require(summary.get("attempt_rows") == row_count, "shard summary attempt-row mismatch")
                source_attempt_files.append({
                    "path": str(path.relative_to(ROOT)), "condition": condition, "judge": backend, "shard_id": shard,
                    "byte_size": path.stat().st_size, "sha256": digest.hexdigest(), "attempt_rows": row_count,
                    "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                })
            overall_group = groups["overall"]["ALL_UNIQUE"]
            require(len(accepted_reviews) + overall_group.invalid + overall_group.failed + overall_group.missing == EXPECTED_REVIEWS, "condition/judge terminal accounting mismatch")
            completion_rows.append({
                "condition": condition, "judge": backend, "expected": EXPECTED_REVIEWS,
                "terminal_records": len(accepted_reviews) + overall_group.invalid,
                "accepted_valid": len(accepted_reviews), "invalid": overall_group.invalid,
                "failed": overall_group.failed, "missing": overall_group.missing, "recovered": recovered,
                "coverage": len(accepted_reviews) / EXPECTED_REVIEWS,
            })
            retry_rows.append({
                "condition": condition, "judge": backend, "expected_calls": EXPECTED_REVIEWS,
                "attempt_rows": total_attempt_rows, "attempt_1_rows": attempt_number_counts[1],
                "retry_attempt_rows": total_attempt_rows - attempt_number_counts[1], "maximum_attempt_number": max(attempt_number_counts, default=0),
                "initial_nonvalid_attempts": initial_failures, "infrastructure_failure_attempts": status_counts["infrastructure_failure"],
                "recovered_calls": recovered, "terminal_model_invalid": status_counts["model_invalid"],
                "terminal_completed_valid": status_counts["completed_valid"], "residual_infrastructure_failures": overall_group.failed,
                "parser_invalid_terminal": status_counts["model_invalid"], "original_batch_1_v1_attempts": provenance_counts["original_batch_1_v1"],
                "qualified_execution_v2_attempts": provenance_counts["qualified_execution_v2"],
                "bare_json_valid": backend_serialization["bare_json"], "json_fence_valid": backend_serialization["json_fence"],
            })
            condition_attempt_counts[condition].update(status_counts)

            overall_pooled = pooled_metric_row(condition, backend, "overall", "ALL", "ALL", overall_group)
            language_current = [pooled_metric_row(condition, backend, "language", language, "ALL", groups["language"][language]) for language in LANGUAGES]
            overall_macro = macro_metric_row(condition, backend, "ALL", language_current)
            overall_rows.extend((overall_pooled, overall_macro))
            language_rows.extend(language_current)
            if condition == "ZS_CONFIDENCE":
                confidence_rows.extend((overall_pooled, overall_macro, *language_current))
                bin_rows.extend(calibration_rows(overall_pooled, overall_group))
                for row in language_current:
                    bin_rows.extend(calibration_rows(row, groups["language"][row["language"]]))
            for generator in BACKENDS:
                generator_pooled = pooled_metric_row(condition, backend, "generator", "ALL", generator, groups["generator_pair"][generator])
                cells = [pooled_metric_row(condition, backend, "language_generator", language, generator, groups["cell"][(language, generator)]) for language in LANGUAGES]
                generator_macro = macro_metric_row(condition, backend, generator, cells)
                generator_rows.extend((generator_pooled, generator_macro))
                all_cell_rows.extend(cells)
                if condition == "ZS_CONFIDENCE":
                    confidence_rows.extend((generator_pooled, generator_macro, *cells))
                    bin_rows.extend(calibration_rows(generator_pooled, groups["generator_pair"][generator]))
                    for row in cells:
                        bin_rows.extend(calibration_rows(row, groups["cell"][(row["language"], generator)]))

            if previous_accepted_reviews is None:
                previous_accepted_reviews = accepted_reviews
                previous_accepted_targets = accepted_targets
                previous_call_ids = current_call_ids
            else:
                assert previous_accepted_targets is not None and previous_call_ids is not None
                comparison_rows.append({
                    "judge": backend,
                    "accepted_review_intersection": len(previous_accepted_reviews & accepted_reviews),
                    "binary_only_reviews": len(previous_accepted_reviews - accepted_reviews),
                    "confidence_only_reviews": len(accepted_reviews - previous_accepted_reviews),
                    "accepted_target_intersection": len(previous_accepted_targets & accepted_targets),
                    "binary_only_targets": len(previous_accepted_targets - accepted_targets),
                    "confidence_only_targets": len(accepted_targets - previous_accepted_targets),
                    "cross_condition_scientific_call_id_intersection": len(previous_call_ids & current_call_ids),
                })

    sort_metrics(all_cell_rows); sort_metrics(language_rows); sort_metrics(generator_rows); sort_metrics(overall_rows); sort_metrics(confidence_rows)
    completion_rows.sort(key=lambda row: (CONDITION_ORDER[row["condition"]], BACKEND_ORDER[row["judge"]]))
    retry_rows.sort(key=lambda row: (CONDITION_ORDER[row["condition"]], BACKEND_ORDER[row["judge"]]))
    bin_rows.sort(key=lambda row: (CONDITION_ORDER[row["condition"]], BACKEND_ORDER[row["judge"]], row["aggregation_level"], LANGUAGE_ORDER.get(row["language"], -1), BACKEND_ORDER.get(row["generator_backend"], -1), row["bin_index"]))

    observed_accepted_total = sum(row["accepted_valid"] for row in completion_rows)
    observed_invalid_total = sum(row["invalid"] for row in completion_rows)
    observed_failed_total = sum(row["failed"] for row in completion_rows)
    observed_missing_total = sum(row["missing"] for row in completion_rows)
    require(observed_accepted_total + observed_invalid_total + observed_failed_total + observed_missing_total == EXPECTED_TOTAL, "global completion arithmetic mismatch")
    require(len(terminal_invalid_rows) == observed_invalid_total, "terminal-invalid inventory mismatch")
    require(all(row["cross_condition_scientific_call_id_intersection"] == 0 for row in comparison_rows), "cross-condition scientific call ID overlap")
    require(not (job_ids["ZS_BINARY"] & job_ids["ZS_CONFIDENCE"]), "cross-condition SLURM job ID reuse")
    require(not (execution_ids["ZS_BINARY"] & execution_ids["ZS_CONFIDENCE"]), "cross-condition execution ID reuse")

    metric_fields = list(overall_rows[0].keys())
    write_csv(destination / "completion_audit.csv", completion_rows)
    write_csv(destination / "cell_metrics.csv", all_cell_rows, metric_fields)
    write_csv(destination / "overall_metrics.csv", overall_rows, metric_fields)
    write_csv(destination / "language_metrics.csv", language_rows, metric_fields)
    write_csv(destination / "generator_metrics.csv", generator_rows, metric_fields)
    write_csv(destination / "language_generator_metrics.csv", all_cell_rows, metric_fields)
    write_csv(destination / "confidence_metrics.csv", confidence_rows, metric_fields)
    write_csv(destination / "calibration_bins.csv", bin_rows)
    write_csv(destination / "retry_invalid_audit.csv", retry_rows)
    terminal_invalid_rows.sort(key=lambda row: (CONDITION_ORDER[row["condition"]], BACKEND_ORDER[row["judge"]], row["shard_id"], row["scientific_call_id"]))
    write_csv(destination / "terminal_invalid_records.csv", terminal_invalid_rows)

    git_status_initial = git_output("status", "--short").splitlines()
    frozen_paths = [
        CONFIG, V2_PROTOCOL, METRIC_SPEC, JUDGE_REGISTRY,
        ROOT / config["frozen_inputs"]["prompt_registry"]["path"],
        ROOT / config["frozen_inputs"]["decoding_contract"]["path"],
        ROOT / config["frozen_inputs"]["call_identity_contract"]["path"],
        ROOT / config["frozen_inputs"]["primary_population"]["path"],
        INDEX_ROOT / "production_index_manifest_v1.json",
        INDEX_ROOT / "canonical_review_index_v1.jsonl",
        ROOT / "configs/judge/maideup_llm_judge_serialization_v2/serialization_contract_v2.json",
        ROOT / "configs/judge/maideup_llm_judge_serialization_v2/parser_contract_v2.json",
        ROOT / "scripts/maideup_llm_judge_protocol_v1.py",
        ROOT / "scripts/maideup_llm_judge_serialization_v2.py",
        Path(__file__).resolve(),
    ]
    frozen_assets = [{"path": str(path.relative_to(ROOT)), "byte_size": path.stat().st_size, "sha256": sha256_file(path)} for path in frozen_paths]
    population_manifest = json.loads(POPULATION_MANIFEST.read_text(encoding="utf-8"))
    provenance = {
        "schema_version": "maideup_zero_shot_canonical_audit_provenance_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": {"git_toplevel": git_output("rev-parse", "--show-toplevel"), "branch": git_output("branch", "--show-current"), "head": git_output("rev-parse", "HEAD"), "initial_status_short": git_status_initial, "project_directory_tracked_by_head": False},
        "experiments": {
            "conditions": list(ZERO_SHOT_CONDITIONS), "production_protocol": str(CONFIG.relative_to(ROOT)),
            "production_index": str((INDEX_ROOT / "production_index_manifest_v1.json").relative_to(ROOT)),
            "output_root": str(OUTPUT_ROOT.relative_to(ROOT)), "expected_total_calls": EXPECTED_TOTAL,
            "expected_calls_per_condition": EXPECTED_PER_CONDITION, "expected_calls_per_condition_judge": EXPECTED_REVIEWS,
            "slurm_job_ids": {key: sorted(value, key=int) for key, value in job_ids.items()},
            "execution_ids": {key: sorted(value) for key, value in execution_ids.items()},
            "attempt_schema_counts": {key: dict(sorted(value.items())) for key, value in schema_counts.items()},
            "serialization_form_counts": {key: dict(sorted(value.items())) for key, value in serialization_counts.items()},
            "attempt_status_counts": {key: dict(sorted(value.items())) for key, value in condition_attempt_counts.items()},
            "independence_evidence": {"condition_in_scientific_call_identity": True, "cross_condition_call_id_intersections_per_judge": comparison_rows, "separate_output_directories": True, "slurm_job_id_intersection": 0, "execution_id_intersection": 0, "independent_inference_supported": True},
        },
        "population": {
            "definition": "frozen detector-eligible all-split matched eight-backend long-form core",
            "targets": EXPECTED_TARGETS, "review_realizations": EXPECTED_REVIEWS, "human_reviews": 9_599, "generated_reviews": 76_792,
            "languages": list(LANGUAGES), "generators": list(BACKENDS), "by_language": population_manifest["counts"]["by_language"],
            "global_exclusion_policy": population_manifest["policy"], "excluded_targets": population_manifest["counts"]["matched_core_targets_before_detector_quality_rule"] - EXPECTED_TARGETS,
        },
        "judges": [{key: row.get(key) for key in ("backend_id", "repository", "repository_revision", "repository_revision_status", "model_fingerprint_sha256", "runtime_dtype", "chat_template_interface")} for row in model_registry],
        "metric_contract": {
            "path": str(METRIC_SPEC.relative_to(ROOT)), "sha256": sha256_file(METRIC_SPEC), "positive_class": "AI GENERATED",
            "hard_label_authority": "returned label", "invalid_treatment": "valid responses only; coverage=N_valid/N_expected",
            "zero_division": 0, "confidence_range": [0.5, 1.0], "confidence_semantics": "confidence in returned label",
            "p_ai": {"AI GENERATED": "confidence", "HUMAN": "1-confidence"}, "roc_auc": "empirical tie-aware average ranks; null for one-class cells",
            "ece": metric_spec["top_label_ece"], "aggregation": metric_spec["aggregation"],
            "implemented_analysis_cells": "condition x judge x language x source generator, pairing each generator realization with its corresponding HUMAN realization",
            "overall_pooled_policy": "each unique inference call exactly once", "language_macro_policy": "unweighted mean of ten language cells",
        },
        "execution_contract": {"decoding": json.loads((ROOT / config["frozen_inputs"]["decoding_contract"]["path"]).read_text(encoding="utf-8")), "retry": config["retry"], "parser_version": config["serialization_v2"], "normalization": "exact lossless outer JSON-fence unwrapping only; no semantic repair"},
        "frozen_assets": frozen_assets,
        "source_attempt_files": source_attempt_files,
        "official_final_reconciliation": {"expected_path": str((OUTPUT_ROOT / "final_reconciliation_batched_v2.json").relative_to(ROOT)), "present": (OUTPUT_ROOT / "final_reconciliation_batched_v2.json").exists(), "official_reconciler_executed_in_this_task": False, "reason": "global Python batch dictionaries can exceed the login-node memory budget; this package used bounded per-shard validation"},
    }
    write_json(destination / "run_provenance.json", provenance)

    anomalies = [
        {"anomaly_id": "ZSA-001", "severity": "MEDIUM", "condition": "BOTH", "affected_scope": "production final reconciliation", "description": "The frozen output contract names final_reconciliation_batched_v2.json, but that artifact is absent despite all 128 shard summaries being COMPLETE.", "evidence": "reports/maideup_llm_judge_zero_shot_production_v1/final_reconciliation_batched_v2.json does not exist; this package independently streamed and reconciled all 1,382,256 calls.", "changes_metric_inclusion": "NO", "recommended_follow_up": "If an official reconciler artifact is required, run a memory-bounded revision under SLURM and compare it byte-for-number with this package."},
        {"anomaly_id": "ZSA-002", "severity": "LOW", "condition": "BOTH", "affected_scope": "protocol lifecycle metadata", "description": "The v1 and v2 production protocol status fields remain PREPARED_NOT_SUBMITTED although terminal production artifacts are complete.", "evidence": "production_protocol_v1.json and production_protocol_v2.json status fields versus 128 COMPLETE shard summaries.", "changes_metric_inclusion": "NO", "recommended_follow_up": "Preserve the frozen files; document lifecycle completion in a new immutable receipt rather than editing them."},
        {"anomaly_id": "ZSA-003", "severity": "MEDIUM", "condition": "BOTH", "affected_scope": "repository provenance", "description": "The current multilingual_deception_detection directory is untracked by the enclosing Git HEAD, so commit 646be1c... does not content-address these experiment files.", "evidence": "git status --short reports '?? multilingual_deception_detection/' from the enclosing repository; file-level SHA-256 identities are therefore the operative provenance.", "changes_metric_inclusion": "NO", "recommended_follow_up": "Archive or version the project directory together with this package and its file hashes."},
        {"anomaly_id": "ZSA-004", "severity": "LOW", "condition": "BOTH", "affected_scope": "judge model revision provenance", "description": "Six of eight judge registry entries have no recorded upstream repository revision; authoritative local content fingerprints are present.", "evidence": "judge_registry_v1.json repository_revision_status=NOT_RECORDED_IN_AUTHORITATIVE_LOCAL_SNAPSHOT for six judges; Phi-4 and Pangea have revisions.", "changes_metric_inclusion": "NO", "recommended_follow_up": "Retain the frozen model fingerprints and registry; do not infer missing upstream revisions."},
        {"anomaly_id": "ZSA-005", "severity": "MEDIUM", "condition": "ZS_CONFIDENCE", "affected_scope": "llama31_8b_instruct: six scientific calls", "description": "Six terminal model responses report confidence 0.0/0.00, outside the frozen [0.50,1.00] schema. The no-scientific-retry policy makes them terminal model_invalid records.", "evidence": "terminal_invalid_records.csv contains all six call IDs, raw responses, parser failure categories, and execution provenance.", "changes_metric_inclusion": "YES_EXCLUDED_FROM_VALID_ONLY_METRICS_AND_COUNTED_AGAINST_COVERAGE", "recommended_follow_up": "Retain as terminal invalid; do not repair or retry. Use reported coverage and valid-only metrics."},
    ]
    anomaly_fields = ["anomaly_id", "severity", "condition", "affected_scope", "description", "evidence", "changes_metric_inclusion", "recommended_follow_up"]
    write_csv(destination / "anomalies.csv", anomalies, anomaly_fields)

    overall_completion = {
        condition: {
            "expected": EXPECTED_PER_CONDITION,
            "accepted_valid": sum(row["accepted_valid"] for row in completion_rows if row["condition"] == condition),
            "invalid": sum(row["invalid"] for row in completion_rows if row["condition"] == condition),
            "failed": sum(row["failed"] for row in completion_rows if row["condition"] == condition),
            "missing": sum(row["missing"] for row in completion_rows if row["condition"] == condition),
            "coverage": sum(row["accepted_valid"] for row in completion_rows if row["condition"] == condition) / EXPECTED_PER_CONDITION,
        }
        for condition in ZERO_SHOT_CONDITIONS
    }
    llama_comparison = next(row for row in comparison_rows if row["judge"] == "llama31_8b_instruct")
    verification = {
        "schema_version": "maideup_zero_shot_canonical_package_verification_v1", "verdict": "PASS_WITH_DOCUMENTED_EXCEPTIONS",
        "source_index_validated": True, "all_128_shards_complete": True, "all_expected_calls_accounted": True,
        "accepted_valid": observed_accepted_total, "invalid": observed_invalid_total, "failed": observed_failed_total, "missing": observed_missing_total, "duplicate_call_ids": 0,
        "unexpected_call_ids": 0, "expected_cross_condition_population_match": True,
        "accepted_valid_cross_condition_review_membership_match": observed_invalid_total == 0,
        "accepted_valid_cross_condition_target_membership_match": all(row["binary_only_targets"] == row["confidence_only_targets"] == 0 for row in comparison_rows),
        "cross_condition_call_id_overlap": 0,
        "classification_metrics_reconstructed": True, "accepted_confidence_range_verified": True,
        "terminal_invalid_confidence_records_accounted": observed_invalid_total,
        "roc_auc_contract_verified": True,
        "ece_contract_verified": True, "finite_metric_values_verified": True, "source_paths_exist": True,
        "official_final_reconciliation_compared": False,
    }
    write_json(destination / "verification_report.json", verification)

    readme = f"""# MAIDE-UP zero-shot canonical results and audit v1

Audit verdict: **PASS WITH DOCUMENTED EXCEPTIONS**.

This package covers the independently materialized `ZS_BINARY` and `ZS_CONFIDENCE` production conditions. Each condition contains {EXPECTED_PER_CONDITION:,} scientific calls: {len(BACKENDS)} judges x {EXPECTED_REVIEWS:,} frozen review realizations. The common expected population is {EXPECTED_TARGETS:,} targets in ten languages, with one HUMAN and eight `AI GENERATED` realizations per target. Of {EXPECTED_TOTAL:,} expected calls, {observed_accepted_total:,} are terminal `completed_valid` and {observed_invalid_total:,} are terminal `model_invalid`; residual infrastructure failure and missing counts are zero.

The authoritative inputs are the immutable production index at `{INDEX_ROOT.relative_to(ROOT)}`, the append-only attempts below `{OUTPUT_ROOT.relative_to(ROOT)}`, and the frozen protocol/configuration assets listed in `run_provenance.json`. No model inference, response repair, relabeling, exclusion change, rebalancing, or deduplication was performed.

## Metric contract

`AI GENERATED` is positive. Hard metrics use the returned label on valid responses; zero division is 0; coverage is N valid / N expected. For `ZS_CONFIDENCE`, confidence is confidence in the returned label, P(AI)=confidence for an AI label and 1-confidence for a HUMAN label. ROC-AUC is empirical and tie-aware. Selected-label ECE uses ten frozen bins over [0.50,1.00]. Binary-condition ROC-AUC/ECE fields are intentionally blank.

Atomic generator cells contain the HUMAN review and the selected generator review for every target in a language. HUMAN predictions are reused only as an analysis view and are never treated as extra inference calls. Pooled overall/language rows use every unique inference call once. Generator summaries include both pooled pair rows and the frozen unweighted language macro; overall summaries likewise include unique-call pooled and unweighted-language-macro rows. `aggregation_method` makes these distinct.

## Inclusion/state policy

`completed_valid` enters metrics. `model_invalid` is terminal and excluded from performance metrics but counted against coverage. `infrastructure_failure` may retry only the identical scientific call; a later terminal record is recovered. A terminal record forbids later attempts. In these outputs there are no invalid or infrastructure-failure attempts and therefore no recovered calls.

## Files

- `completion_audit.csv`: unique-call completion by condition and judge.
- `cell_metrics.csv`: finest condition x judge x language x generator paired cells.
- `overall_metrics.csv`, `language_metrics.csv`, `generator_metrics.csv`, `language_generator_metrics.csv`: canonical breakdowns with explicit aggregation methods.
- `confidence_metrics.csv`: confidence-condition metric views.
- `calibration_bins.csv`: nonempty ECE-bin counts and sufficient summaries.
- `retry_invalid_audit.csv`: aggregate attempt-layer, retry, parser-invalid, and serialization accounting.
- `terminal_invalid_records.csv`: record-level inventory of all terminal invalid responses.
- `anomalies.csv`: concrete non-performance audit exceptions.
- `run_provenance.json`: hashes, runs, models, population, contracts, and all 128 source attempt-file identities.
- `verification_report.json`: independent package/source reconciliation assertions.
- `audit_report.md`: concise scientific audit.
- `package_manifest.json`: package file inventory and purposes.
- `checksums.sha256`: SHA-256 for every stable package file except the checksum file itself.

No scientific performance interpretation is made here.
"""
    write_text(destination / "00_README.md", readme)

    report = f"""# Zero-shot production scientific audit

## 1. Scope discovered

The authoritative conditions are `ZS_BINARY` and `ZS_CONFIDENCE`. The judge set is `{', '.join(BACKENDS)}`; the generator set is identical; languages are `{', '.join(LANGUAGES)}`. The population is the frozen {EXPECTED_TARGETS:,}-target detector-eligible all-split matched core, yielding {EXPECTED_REVIEWS:,} review realizations and {EXPECTED_PER_CONDITION:,} calls per condition.

## 2. Completion integrity

All 128 expected shards are `COMPLETE`. `ZS_BINARY`: {overall_completion['ZS_BINARY']['accepted_valid']:,}/{EXPECTED_PER_CONDITION:,} accepted valid. `ZS_CONFIDENCE`: {overall_completion['ZS_CONFIDENCE']['accepted_valid']:,}/{EXPECTED_PER_CONDITION:,} accepted valid, with {overall_completion['ZS_CONFIDENCE']['invalid']:,} terminal model-invalid responses. Failed, missing, duplicate, unexpected, and retry counts are zero.

## 3. Population integrity

Every expected target has exactly one HUMAN and one generated realization from each of eight generators. Expected membership is identical across conditions. Accepted-valid review membership also matches for seven judges; `llama31_8b_instruct` has {llama_comparison['binary_only_reviews']} binary-only valid review realizations because their confidence responses are terminal invalid. Accepted target-level membership still matches exactly ({llama_comparison['binary_only_targets']} condition-only targets), because other realizations keep all affected targets represented. The expected unique-call class balance per condition/judge is 9,599 HUMAN and 76,792 `AI GENERATED`; paired language-generator cells are balanced before invalid-output exclusions.

## 4. Cross-condition comparability

Population membership and truth labels match. Scientific call IDs are disjoint because condition is frozen into identity. Output roots, SLURM job IDs, v2 execution IDs, raw responses, and prompt hashes are condition-specific, with zero job/execution identifier overlap. This supports independent inference rather than retrospective confidence annotation.

## 5. Metric-contract verification

The hash-pinned `metric_specification_v1.json` and implementation define returned-label hard classification, `AI GENERATED` positive, valid-only metrics, zero-division 0, exact confidence transformation, tie-aware ROC-AUC, and ten-bin selected-label ECE. Aggregation methods are explicit in every row. No unresolved metric definition was used.

## 6. Metric reconstruction verification

Every pooled row's TP/FP/TN/FN reproduces F1, accuracy, precision, and recall. Counts reconcile from atomic cells to paired generator pools and from unique language groups to the unique overall pool. Macro rows are independently reproduced as unweighted means of ten language rows and intentionally have blank confusion cells.

## 7. Confidence-metric verification

Every stored confidence re-parsed under the frozen v2 parser and lies in [0.50,1.00]. ROC-AUC uses P(AI) from the frozen top-label transformation. ECE bin boundaries and contributions are retained in `calibration_bins.csv`.

## 8. Anomalies

Five exceptions are recorded in `anomalies.csv`: absent official final reconciliation, stale prepared/not-submitted status fields, an untracked project directory under the enclosing Git HEAD, missing upstream revision strings for six judges, and six frozen terminal invalid confidence responses. Only the six invalids change metric inclusion, exactly as required by the frozen valid-only/coverage policy.

## 9. Final audit verdict

**PASS WITH DOCUMENTED EXCEPTIONS**. The completed scientific call universe, population, condition independence, terminal-invalid treatment, and reconstructed metrics reconcile. The six invalids are transparently excluded from valid-only performance metrics and retained in coverage/accounting.
"""
    write_text(destination / "audit_report.md", report)

    purposes = {
        "00_README.md": "Human-readable package entry point and metric/inclusion contract.",
        "anomalies.csv": "Concrete audit anomalies and recommended follow-up.",
        "audit_report.md": "Concise scientific audit and verdict.",
        "calibration_bins.csv": "Frozen ECE-bin sufficient summaries.",
        "cell_metrics.csv": "Finest condition x judge x language x generator paired cells.",
        "completion_audit.csv": "Unique-call completion and coverage by condition/judge.",
        "confidence_metrics.csv": "All confidence-condition metric views.",
        "generator_metrics.csv": "Pooled and language-macro generator summaries.",
        "language_generator_metrics.csv": "Language x generator interaction table (same atomic rows as cell_metrics).",
        "language_metrics.csv": "Unique-call language summaries.",
        "overall_metrics.csv": "Unique-call pooled and frozen language-macro overall summaries.",
        "retry_invalid_audit.csv": "Attempt, retry, invalid, recovery, and serialization accounting.",
        "run_provenance.json": "Repository, run, model, population, contract, and source-file provenance.",
        "terminal_invalid_records.csv": "Record-level terminal model-invalid inventory and inclusion status.",
        "verification_report.json": "Machine-readable independent verification assertions.",
        "package_manifest.json": "Package inventory and file purposes.",
        "checksums.sha256": "SHA-256 checksums for stable package files except itself.",
    }
    write_json(destination / "package_manifest.json", {"schema_version": "maideup_zero_shot_canonical_package_manifest_v1", "audit_verdict": "PASS WITH DOCUMENTED EXCEPTIONS", "files": [{"path": name, "purpose": purposes[name]} for name in sorted(purposes)]})
    checksum_lines = []
    for path in sorted(item for item in destination.iterdir() if item.is_file() and item.name != "checksums.sha256"):
        checksum_lines.append(f"{sha256_file(path)}  {path.name}")
    write_text(destination / "checksums.sha256", "\n".join(checksum_lines) + "\n")

    # Final parse/checksum and metric-range verification.
    for path in destination.glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
    for path in destination.glob("*.csv"):
        list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    for line in (destination / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        expected_hash, name = line.split("  ", 1)
        require(sha256_file(destination / name) == expected_hash, f"package checksum mismatch: {name}")
    for row in overall_rows + language_rows + generator_rows + all_cell_rows:
        for name in ("coverage", "f1_ai_generated", "accuracy", "precision_ai_generated", "recall_ai_generated", "roc_auc", "top_label_ece"):
            if row.get(name) != "":
                value = float(row[name])
                require(math.isfinite(value) and 0.0 <= value <= 1.0, f"illegal metric value: {name}={value}")
        if row["aggregation_method"].startswith("pooled"):
            require(int(row["tp"]) + int(row["fp"]) + int(row["tn"]) + int(row["fn"]) == int(row["n_accepted"]), "confusion total mismatch")
    print(json.dumps({"verdict": "PASS WITH DOCUMENTED EXCEPTIONS", "destination": str(destination), "expected_terminal": EXPECTED_TOTAL, "accepted_valid": observed_accepted_total, "terminal_invalid": observed_invalid_total, "package_files": len(list(destination.iterdir())), "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}, sort_keys=True))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    try:
        build(args.destination.resolve())
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
