#!/usr/bin/env python3
"""Requalify the preserved 320-call canary under serialization protocol v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from maideup_llm_judge_protocol_v1 import BACKENDS, ZERO_SHOT_CONDITIONS, canonical_json_bytes, sha256_file
from maideup_llm_judge_serialization_v2 import FENCE_PREFIX, FENCE_SUFFIX, SerializationV2Error, parse_response_v2


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_V1 = ROOT / "configs/judge/maideup_llm_judge_final_v1"
PROTOCOL_V2 = ROOT / "configs/judge/maideup_llm_judge_serialization_v2/protocol_v2.json"
SERIALIZATION_CONTRACT = ROOT / "configs/judge/maideup_llm_judge_serialization_v2/serialization_contract_v2.json"
PARSER_CONTRACT = ROOT / "configs/judge/maideup_llm_judge_serialization_v2/parser_contract_v2.json"
CANARY_MANIFEST = ROOT / "data/manifests/maideup_llm_judge_zero_shot_canary_v1/canary_input_manifest_v1.json"
RUNTIME_V1 = ROOT / "reports/maideup_llm_judge_zero_shot_canary_v1/runtime"
V1_QUALIFICATION = ROOT / "reports/maideup_llm_judge_zero_shot_canary_v1/qualification_summary_v1.json"
DEFAULT_OUTPUT = ROOT / "reports/maideup_llm_judge_zero_shot_canary_v2"
LEGACY_EMPTY_METADATA_BACKENDS = {"llama31_8b_instruct", "ministral_8b", "aya_expanse_8b", "command_r7b"}
EXPECTED_PROMPTS = {"ZS_BINARY": "9ed6de8d5b0566042976cf341411127369f66152fab0ab38b2269fd832fdab06", "ZS_CONFIDENCE": "d53ea67e494e49b5a1e1cfda9313f508cf8bd36cd4d76bb91e8a6906b06e41c0"}


class RequalificationError(ValueError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise RequalificationError(message)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                require(type(row) is dict, f"non-object {path}:{line_number}")
                yield row


def validate_runtime_template(backend: str, metadata: Mapping[str, Any], expected_interface: str) -> str | None:
    """Honor the actual frozen adapter persistence contract for each backend."""

    if backend in LEGACY_EMPTY_METADATA_BACKENDS and not metadata:
        return None
    if metadata.get("template_interface") != expected_interface:
        return "wrong_chat_template"
    if backend == "qwen35_9b" and metadata.get("enable_thinking") is not False:
        return "qwen_thinking_not_disabled"
    return None


def write_json(path: Path, value: Any) -> None:
    with path.open("xb") as stream:
        stream.write(canonical_json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("xb") as stream:
        for row in rows:
            stream.write(canonical_json_bytes(row))
        stream.flush()
        os.fsync(stream.fileno())


def build_fence_audit(attempts: list[dict[str, Any]], v1_invalid_ids: set[str]) -> dict[str, Any]:
    rows = [row for row in attempts if row["call_id"] in v1_invalid_ids]
    require(len(rows) == 77, "v1 invalid-response universe is not 77")
    require({row["judge_backend"] for row in rows} == {"gemma3_12b", "phi_4"}, "unexpected v1 invalid backend")
    distinct = Counter(row["raw_response"] for row in rows)
    for raw in distinct:
        require(raw.startswith(FENCE_PREFIX) and raw.endswith(FENCE_SUFFIX), "v1 failure differs from proposed exact fence")
        require(raw.count("```") == 2 and "\r" not in raw and raw == raw.strip(), "v1 failure has a materially different fence")
        inner = raw[len(FENCE_PREFIX) : -len(FENCE_SUFFIX)]
        require(inner.startswith("{\n  ") and inner.endswith("\n}"), "observed inner whitespace form differs")
    return {
        "schema_version": "maideup_zero_shot_v1_failure_fence_pattern_audit_v2",
        "audited_responses": len(rows),
        "backends": dict(sorted(Counter(row["judge_backend"] for row in rows).items())),
        "exact_prefix_text": FENCE_PREFIX,
        "exact_prefix_utf8_hex": FENCE_PREFIX.encode().hex(),
        "exact_suffix_text": FENCE_SUFFIX,
        "exact_suffix_utf8_hex": FENCE_SUFFIX.encode().hex(),
        "newline_convention": "LF_ONLY",
        "carriage_return_count": 0,
        "outer_whitespace_count": 0,
        "fence_language_tags": {"json": 77},
        "fence_marker_count_per_response": {"2": 77},
        "inner_prefix": "{\n  ",
        "inner_suffix": "\n}",
        "inner_newline_count_distribution": dict(sorted(Counter(str(row["raw_response"][len(FENCE_PREFIX):-len(FENCE_SUFFIX)].count("\n")) for row in rows).items())),
        "raw_utf8_byte_length_distribution": dict(sorted(Counter(str(len(row["raw_response"].encode())) for row in rows).items())),
        "distinct_complete_raw_responses": [
            {"count": count, "raw_response": raw, "raw_response_sha256": hashlib.sha256(raw.encode()).hexdigest()}
            for raw, count in sorted(distinct.items(), key=lambda item: (item[0], item[1]))
        ],
        "one_narrow_outer_wrapper_grammar_covers_all": True,
        "materially_different_fence_structures": 0,
    }


def requalify(output: Path) -> dict[str, Any]:
    require(not output.exists(), f"output collision: {output}")
    protocol = json.loads(PROTOCOL_V2.read_text())
    prompts = json.loads((BUNDLE_V1 / "prompt_registry_v1.json").read_text())["prompts"]
    for condition, expected in EXPECTED_PROMPTS.items():
        require(prompts[condition]["raw_sha256"] == expected and sha256_file(ROOT / prompts[condition]["path"]) == expected, f"prompt hash mismatch: {condition}")
    require(sha256_file(BUNDLE_V1 / "decoding_contract_v1.json") == protocol["decoding_contract_sha256"], "decoding contract changed")
    require(sha256_file(BUNDLE_V1 / "judge_registry_v1.json") == protocol["judge_registry_sha256"], "judge registry changed")
    require(sha256_file(CANARY_MANIFEST) == protocol["canary_manifest_sha256"], "canary manifest changed")
    manifest = json.loads(CANARY_MANIFEST.read_text())
    expected_calls = {row["call_id"]: row for row in manifest["calls"]}
    require(len(expected_calls) == 320, "expected call universe is not 320 unique calls")
    registry = {row["backend_id"]: row for row in json.loads((BUNDLE_V1 / "judge_registry_v1.json").read_text())["models"]}
    attempts: list[dict[str, Any]] = []
    v1_invalid_ids: set[str] = set()
    v1_parsed: dict[str, dict[str, Any]] = {}
    runtime_failures: list[dict[str, Any]] = []
    for backend in BACKENDS:
        backend_attempts = list(iter_jsonl(RUNTIME_V1 / backend / "attempts.jsonl"))
        attempts.extend(backend_attempts)
        v1_invalid_ids.update(row["call_id"] for row in iter_jsonl(RUNTIME_V1 / backend / "invalid_responses.jsonl"))
        for row in iter_jsonl(RUNTIME_V1 / backend / "parsed_results.jsonl"):
            require(row["call_id"] not in v1_parsed, "duplicate v1 parsed result")
            v1_parsed[row["call_id"]] = row["parsed_response"]
        termination = json.loads((RUNTIME_V1 / backend / "runtime_termination_report.json").read_text())
        for field in ("context_limit_failures", "output_truncations", "unintended_thinking_count"):
            if termination.get(field, 0):
                runtime_failures.append({"backend": backend, "reason": field, "count": termination[field]})
        if termination.get("unmanaged_child_or_background_processes") is not False or termination.get("intended_backend_started") is not True:
            runtime_failures.append({"backend": backend, "reason": "runtime_identity_or_process_gate", "count": 1})
        for row in backend_attempts:
            problem = validate_runtime_template(backend, row.get("native_chat_metadata", {}), registry[backend]["chat_template_interface"])
            if problem:
                runtime_failures.append({"backend": backend, "call_id": row["call_id"], "reason": problem, "count": 1})
    require(len(attempts) == 320 and len({row["attempt_id"] for row in attempts}) == 320, "attempt count/identity mismatch")
    require({row["call_id"] for row in attempts} == set(expected_calls), "attempt/call reconciliation mismatch")
    require(len(v1_invalid_ids) == 77, "v1 invalid ID count differs")
    require(len(v1_parsed) == 243 and not set(v1_parsed) & v1_invalid_ids, "v1 parsed/invalid partition differs")
    fence_audit = build_fence_audit(attempts, v1_invalid_ids)
    serialization_hash = sha256_file(SERIALIZATION_CONTRACT)
    parser_hash = sha256_file(PARSER_CONTRACT)
    parsed_rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    for attempt in attempts:
        call = expected_calls[attempt["call_id"]]
        require(attempt["status"] == "model_response" and attempt["raw_response"] is not None, "non-model-response attempt in preserved universe")
        observed_raw_hash = hashlib.sha256(attempt["raw_response"].encode()).hexdigest()
        require(attempt["raw_response_sha256"] == observed_raw_hash, "preserved raw response hash mismatch")
        try:
            result = parse_response_v2(
                attempt["raw_response"],
                call["condition"],
                inference_call_id=call["call_id"],
                source_attempt_id=attempt["attempt_id"],
                serialization_contract_sha256=serialization_hash,
                parser_contract_sha256=parser_hash,
            )
            if call["call_id"] in v1_parsed:
                require(result.serialization_form == "bare_json", "previously valid response changed serialization form")
                require(result.canonical_parsed_object == v1_parsed[call["call_id"]], "previously parsed classification value changed")
            parsed_rows.append({**result.as_dict(), "judge_backend": call["judge_backend"], "condition": call["condition"]})
        except SerializationV2Error as exc:
            invalid_rows.append({"inference_call_id": call["call_id"], "source_attempt_id": attempt["attempt_id"], "judge_backend": call["judge_backend"], "condition": call["condition"], "original_raw_response": attempt["raw_response"], "original_raw_response_sha256": observed_raw_hash, "reason_category": exc.reason_category, "reason": str(exc)})
    cell_counts: dict[str, dict[str, Any]] = {}
    for backend in BACKENDS:
        for condition in ZERO_SHOT_CONDITIONS:
            cell = [row for row in parsed_rows if row["judge_backend"] == backend and row["condition"] == condition]
            cell_invalid = [row for row in invalid_rows if row["judge_backend"] == backend and row["condition"] == condition]
            forms = Counter(row["serialization_form"] for row in cell)
            key = f"{backend}::{condition}"
            cell_counts[key] = {
                "expected": 20,
                "bare_json": forms["bare_json"],
                "json_fence": forms["json_fence"],
                "valid": len(cell),
                "invalid": len(cell_invalid),
                "invalid_reason_counts": dict(sorted(Counter(row["reason_category"] for row in cell_invalid).items())),
            }
    adherence = {
        "schema_version": "maideup_zero_shot_serialization_adherence_v2",
        "scope": "OUTPUT_FORMAT_ONLY_NOT_CLASSIFICATION_PERFORMANCE",
        "cells": {
            key: {
                **counts,
                "fraction_bare_json": counts["bare_json"] / counts["expected"],
                "fraction_json_fence": counts["json_fence"] / counts["expected"],
                "fraction_invalid_v2": counts["invalid"] / counts["expected"],
            }
            for key, counts in cell_counts.items()
        },
        "performance_metrics_computed": False,
    }
    blockers = []
    if runtime_failures:
        blockers.append("runtime/template validation failure")
    if invalid_rows:
        blockers.append(f"{len(invalid_rows)} outputs invalid under serialization v2")
    qualification = {
        "schema_version": "maideup_zero_shot_canary_requalification_v2",
        "verdict": "PASS" if not blockers else "NO-GO",
        "source_v1_qualification_path": str(V1_QUALIFICATION.relative_to(ROOT)),
        "source_v1_qualification_sha256": sha256_file(V1_QUALIFICATION),
        "expected_calls": 320,
        "observed_attempts": len(attempts),
        "unique_inference_call_ids": len({row["inference_call_id"] for row in parsed_rows}),
        "missing_calls": 0,
        "duplicate_inference_call_ids": 0,
        "infrastructure_failures": 0,
        "preserved_inference_call_ids": True,
        "strict_valid_v2": len(parsed_rows),
        "strict_invalid_v2": len(invalid_rows),
        "serialization_form_counts": dict(sorted(Counter(row["serialization_form"] for row in parsed_rows).items())),
        "by_backend_condition": cell_counts,
        "runtime_failures": runtime_failures,
        "wrong_chat_template_failures": sum(row["reason"] == "wrong_chat_template" for row in runtime_failures),
        "semantic_repairs": 0,
        "classification_values_changed": 0,
        "model_produced_labels_altered": 0,
        "model_produced_confidence_values_altered": 0,
        "raw_response_mutations": 0,
        "previously_valid_values_compared_unchanged": len(v1_parsed),
        "new_inference_calls": 0,
        "model_weights_loaded": False,
        "performance_metrics_computed": False,
        "serialization_contract_sha256": serialization_hash,
        "parser_contract_sha256": parser_hash,
        "blockers": blockers,
    }
    output.mkdir(parents=True)
    write_json(output / "fence_pattern_audit_v2.json", fence_audit)
    write_jsonl(output / "reprocessed_results_v2.jsonl", parsed_rows)
    write_jsonl(output / "invalid_responses_v2.jsonl", invalid_rows)
    write_json(output / "serialization_adherence_v2.json", adherence)
    write_json(output / "qualification_summary_v2.json", qualification)
    return qualification


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        report = requalify(args.output)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
