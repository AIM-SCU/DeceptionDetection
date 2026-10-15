#!/usr/bin/env python3
"""Read-only regressions for MAIDE-UP lossless serialization normalization v1."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import maideup_lossless_serialization_v1 as normalization
import run_maideup_generation as canonical


ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTIC_PATHS = {
    "phi_4": ROOT
    / "reports/maideup_multigen_v2/preflight_diagnostic_v2/phi_4/diagnostic_attempts.jsonl",
    "pangea_7b": ROOT
    / "reports/maideup_multigen_v2/preflight_diagnostic_v2/pangea_7b/diagnostic_attempts.jsonl",
}
HISTORICAL_TRIAGE_RECORDS = (
    ROOT
    / "reports/maideup_multigen_v1/production_generation_recovery_triage_v1/"
    "generation_failure_recovery_records.csv"
)


class AuditError(RuntimeError):
    pass


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AuditError(f"{path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise AuditError(f"{path}:{line_number}: expected object")
            yield row


def evaluate_attempt(row: Mapping[str, Any]) -> dict[str, Any]:
    raw = row.get("raw_model_continuation")
    if not isinstance(raw, str):
        raise AuditError("diagnostic attempt lacks raw_model_continuation")
    pattern = row.get("section_pattern")
    if not isinstance(pattern, str):
        raise AuditError("diagnostic attempt lacks section_pattern")
    direct = canonical.strict_parse_output(raw, pattern)
    normalized = normalization.normalize_output_serialization(raw)
    post = canonical.strict_parse_output(normalized.candidate_text, pattern)
    max_reached = row.get("max_new_tokens_reached") is True
    accepted = post.status == "success" and not max_reached
    return {
        "backend_key": row.get("backend_key"),
        "target_id": row.get("target_id"),
        "request_id": row.get("request_id"),
        "attempt_number": row.get("attempt_number"),
        "max_new_tokens_reached": max_reached,
        "direct_raw_parser_status": direct.status,
        "normalization_applied": normalized.normalization_applied,
        "normalization_matched_form": normalized.normalization_matched_form,
        "post_normalization_parser_status": post.status,
        "post_normalization_accepted": accepted,
        "raw_output_sha256": normalized.raw_output_sha256,
        "normalized_candidate_sha256": normalized.normalized_candidate_sha256,
    }


def diagnostic_regression(path: Path) -> dict[str, Any]:
    evaluated = [evaluate_attempt(row) for row in read_jsonl(path)]
    by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evaluated:
        target = row.get("target_id")
        if not isinstance(target, str):
            raise AuditError("diagnostic attempt lacks target_id")
        by_target[target].append(row)
    terminal_counts: Counter[str] = Counter()
    execution_call_count = 0
    retry_targets: list[str] = []
    for target, attempts in sorted(by_target.items()):
        attempts.sort(key=lambda item: int(item["attempt_number"]))
        expected_numbers = list(range(len(attempts)))
        if [item["attempt_number"] for item in attempts] != expected_numbers:
            raise AuditError(f"{target}: attempt sequence is not consecutive")
        accepted_at: int | None = None
        for attempt in attempts:
            execution_call_count += 1
            if attempt["post_normalization_accepted"]:
                accepted_at = int(attempt["attempt_number"])
                break
        if accepted_at is None:
            terminal_counts["missing"] += 1
        else:
            terminal_counts[f"accepted_at_{accepted_at}"] += 1
            if accepted_at > 0:
                retry_targets.append(target)
    return {
        "artifact": str(path.relative_to(ROOT)),
        "attempt_record_count": len(evaluated),
        "direct_raw_canonical_success_count": sum(
            row["direct_raw_parser_status"] == "success" for row in evaluated
        ),
        "normalization_applied_count": sum(
            row["normalization_applied"] for row in evaluated
        ),
        "normalization_only_canonical_success_count": sum(
            row["direct_raw_parser_status"] != "success"
            and row["post_normalization_parser_status"] == "success"
            and not row["max_new_tokens_reached"]
            for row in evaluated
        ),
        "post_normalization_valid_attempt_count": sum(
            row["post_normalization_accepted"] for row in evaluated
        ),
        "post_normalization_invalid_attempt_count": sum(
            not row["post_normalization_accepted"] for row in evaluated
        ),
        "terminal_counts": dict(sorted(terminal_counts.items())),
        "terminal_valid_count": sum(
            count for status, count in terminal_counts.items() if status != "missing"
        ),
        "terminal_missing_count": terminal_counts["missing"],
        "normalized_execution_call_count": execution_call_count,
        "retry_targets": retry_targets,
        "attempts": evaluated,
    }


def historical_failure_compatibility() -> dict[str, Any]:
    """Re-evaluate only the 2,528 indexed historical attempt-0 failures."""
    with HISTORICAL_TRIAGE_RECORDS.open(newline="", encoding="utf-8") as handle:
        triage_rows = list(csv.DictReader(handle))
    wanted: dict[Path, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in triage_rows:
        path = Path(row["source_file"])
        record = int(row["source_record"])
        if record in wanted[path]:
            raise AuditError(f"duplicate historical source pointer: {path}:{record}")
        wanted[path][record] = row

    counts: Counter[tuple[str, str, str]] = Counter()
    exact_applied: Counter[tuple[str, str, str]] = Counter()
    exact_valid: Counter[tuple[str, str, str]] = Counter()
    inspected = 0
    for path, indexed in sorted(wanted.items(), key=lambda item: str(item[0])):
        if not path.is_file():
            raise AuditError(f"historical raw artifact missing: {path}")
        remaining = set(indexed)
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                triage = indexed.get(line_number)
                if triage is None:
                    continue
                output = json.loads(line)
                if output.get("request_id") != triage["request_id"]:
                    raise AuditError(f"historical pointer identity mismatch: {path}:{line_number}")
                raw = output.get("raw_model_output")
                if not isinstance(raw, str):
                    raw = ""
                key = (
                    triage["recovery_class"],
                    triage["empirical_family"],
                    triage["recovery_rule"],
                )
                counts[key] += 1
                normalized = normalization.normalize_output_serialization(raw)
                if normalized.normalization_applied:
                    exact_applied[key] += 1
                    parsed = canonical.strict_parse_output(
                        normalized.candidate_text, str(output["section_pattern"])
                    )
                    if parsed.status == "success" and output.get("max_new_tokens_reached") is not True:
                        exact_valid[key] += 1
                remaining.remove(line_number)
                inspected += 1
        if remaining:
            raise AuditError(f"historical source pointers out of range: {path}: {sorted(remaining)[:5]}")

    def records(counter: Counter[tuple[str, str, str]]) -> list[dict[str, Any]]:
        return [
            {
                "recovery_class": key[0],
                "empirical_family": key[1],
                "recovery_rule": key[2],
                "count": count,
            }
            for key, count in sorted(counter.items())
        ]

    return {
        "triage_record_count": len(triage_rows),
        "raw_records_inspected": inspected,
        "source_artifact_count": len(wanted),
        "existing_recovery_counts": records(counts),
        "exact_normalization_applied_counts": records(exact_applied),
        "exact_normalization_valid_counts": records(exact_valid),
        "exact_normalization_valid_total": sum(exact_valid.values()),
        "historical_raw_outputs_modified": False,
    }


def run_regressions() -> dict[str, Any]:
    return {
        "normalization_rule_id": normalization.NORMALIZATION_RULE_ID,
        "model_generation_occurred": False,
        "backends": {
            backend: diagnostic_regression(path)
            for backend, path in DIAGNOSTIC_PATHS.items()
        },
        "historical_failure_compatibility": historical_failure_compatibility(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = run_regressions()
    except (OSError, TypeError, ValueError, AuditError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(
        json.dumps(
            report,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":") if args.compact else None,
            indent=None if args.compact else 2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
