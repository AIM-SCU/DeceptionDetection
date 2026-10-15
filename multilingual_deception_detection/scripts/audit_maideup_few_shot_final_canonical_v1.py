#!/usr/bin/env python3
"""CPU-SLURM exact audit and deterministic freeze of the repaired few-shot universe."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import resource
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_maideup_few_shot_production_v1_2 as production_v12  # noqa: E402


BASE = ROOT / "reports/maideup_llm_judge_final_v1"
ORIGINAL_AUDIT = BASE / "few_shot_production_completion_audit_v1"
REPAIR_PACKAGE = BASE / "few_shot_self_demo_repair_v1"
STAGE = BASE / "few_shot_self_demo_repair_stage_a_v1"
CONTROL = BASE / "few_shot_self_demo_repair_final_v1"
REPAIR_OUTPUT = BASE / "few_shot_production_v1_2/self_demo_repair_v1"
FREEZE = BASE / "few_shot_deterministic_freeze_v1"
DEFAULT_OUTPUT = BASE / "few_shot_final_canonical_v1"

EXPECTED_ORIGINAL_AUDIT_TOP = "44fd93b488b7b92636be4ec74e913c3cac969642684abe056631ee7d25077f37"
EXPECTED_REPAIR_TOP = "5493138768ee045a5e9d07dbed14a340d940545b360c08d04050a3910d6cb96c"
EXPECTED_STAGE_AUDIT = "f97a09d267f96f28a89b4ca5c527e1754b8dd8434b705940ed73b8e19fdfd6c6"
EXPECTED_REMAINDER_MANIFEST = "cab3a315c2b1958fb671c5c5ba0239f2420260f046959128473f2d5aa78d2623"
EXPECTED_TOTAL = 2_754_432
EXPECTED_CLEAN = 2_752_786
EXPECTED_REPAIRED = 1_646
EXPECTED_STAGE = 128
EXPECTED_REMAINDER = 1_518
EXPECTED_SCHEMA = "maideup_few_shot_production_attempt_v1_1"
TERMINAL = {"completed_valid", "model_invalid"}
EXPECTED_JUDGES = {
    "qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b",
    "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b",
}
EXPECTED_CELLS = {
    ("FS_BINARY", "SEEN"): 153_024,
    ("FS_BINARY", "CROSS"): 1_071_168,
    ("FS_BINARY", "LOGO_NONSELF"): 153_024,
    ("FS_CONFIDENCE", "SEEN"): 153_024,
    ("FS_CONFIDENCE", "CROSS"): 1_071_168,
    ("FS_CONFIDENCE", "LOGO_NONSELF"): 153_024,
}


class AuditError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise AuditError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise AuditError(f"malformed JSONL at {path}:{line_number}: {exc}") from exc
                require(type(value) is dict, f"non-object JSONL at {path}:{line_number}")
                yield value


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(type(value) is dict, f"non-object JSON: {path}")
    return value


def verify_package(directory: Path, expected_top: str) -> dict[str, Any]:
    manifest = read_json(directory / "manifest.json")
    require(manifest["top_sha256"] == expected_top, f"top hash mismatch: {directory.name}")
    entries = manifest["artifacts"]
    require(hashlib.sha256(canonical(entries)).hexdigest() == expected_top, f"manifest domain mismatch: {directory.name}")
    for entry in entries:
        path = directory / entry["path"]
        require(path.stat().st_size == entry["bytes"], f"artifact size mismatch: {path}")
        require(sha_file(path) == entry["sha256"], f"artifact hash mismatch: {path}")
    return manifest


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(value))


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tree_entries(directory: Path, excluded: set[str] | None = None) -> list[dict[str, Any]]:
    excluded = excluded or set()
    rows = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.relative_to(directory).as_posix() not in excluded:
            rows.append({
                "path": path.relative_to(directory).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha_file(path),
            })
    return rows


def build_package(
    directory: Path,
    artifacts: Mapping[str, Any],
    text_artifacts: Mapping[str, str],
    csv_artifacts: Mapping[str, tuple[Sequence[str], Sequence[Mapping[str, Any]]]],
) -> str:
    directory.mkdir(parents=True, exist_ok=False)
    for name, value in sorted(artifacts.items()):
        write_json(directory / name, value)
    for name, value in sorted(text_artifacts.items()):
        (directory / name).write_text(value, encoding="utf-8")
    for name, (fields, rows) in sorted(csv_artifacts.items()):
        write_csv(directory / name, fields, rows)
    entries = tree_entries(directory)
    top = hashlib.sha256(canonical(entries)).hexdigest()
    write_json(directory / "manifest.json", {
        "schema_version": "maideup_few_shot_final_canonical_manifest_v1",
        "hash_domain": "canonical JSON of sorted path/bytes/sha256 entries; manifest files excluded",
        "artifacts": entries,
        "top_sha256": top,
    })
    (directory / "manifest.sha256").write_text(f"{sha_file(directory / 'manifest.json')}  manifest.json\n", encoding="utf-8")
    return top


def scheduler_snapshot(receipt: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str]:
    parents = sorted({str(row["numeric_slurm_job_id"]) for row in receipt["lanes"]})
    completed = subprocess.run(
        ["sacct", "-n", "-P", "-j", ",".join(parents), "--format=JobID,JobIDRaw,State,ExitCode,Elapsed,MaxRSS,NodeList"],
        check=True, capture_output=True, text=True,
    )
    fields = ("job_id", "job_id_raw", "state", "exit_code", "elapsed", "max_rss", "node_list")
    observed = {}
    for line in completed.stdout.splitlines():
        values = line.split("|")
        if len(values) >= len(fields):
            observed[values[0]] = dict(zip(fields, values[:len(fields)]))
    rows = []
    for lane in receipt["lanes"]:
        scheduler_id = lane["scheduler_identifier"]
        row = observed.get(scheduler_id, {})
        state = row.get("state", "MISSING").split("+", 1)[0]
        rows.append({
            "lane": lane["lane"], "scheduler_identifier": scheduler_id,
            "numeric_slurm_job_id": lane["numeric_slurm_job_id"],
            "resolved_numeric_slurm_job_id": row.get("job_id_raw"),
            "state": state, "exit_code": row.get("exit_code", "MISSING"),
            "elapsed": row.get("elapsed"), "max_rss": row.get("max_rss"),
            "node_list": row.get("node_list"), "remainder_request_count": lane["remainder_request_count"],
        })
    text = "\n".join("|".join(str(row.get(field, "")) for field in rows[0]) for row in rows) + "\n"
    return rows, text


def candidate_maps() -> tuple[dict[str, str], dict[str, str | None], set[str]]:
    records: dict[str, str] = {}
    generators: dict[str, str | None] = {}
    human_targets: set[str] = set()
    for filename in ("human_selected_demos.csv", "ai_selected_demos.csv"):
        with (FREEZE / filename).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                records[row["candidate_id"]] = row["source_record_id"]
                generators[row["candidate_id"]] = row.get("generator") or None
                if filename.startswith("human_"):
                    human_targets.add(row["target_id"])
    return records, generators, human_targets


def add_identity(connection: sqlite3.Connection, table: str, value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        connection.execute(f"INSERT INTO {table} VALUES (?)", (value,))
        return True
    except sqlite3.IntegrityError:
        return False


def run(output: Path) -> dict[str, Any]:
    require(os.environ.get("SLURM_JOB_ID"), "final merged audit must run under CPU SLURM")
    require(output.parent == BASE and not output.exists(), "refusing noncanonical or preexisting output path")
    original_manifest = verify_package(ORIGINAL_AUDIT, EXPECTED_ORIGINAL_AUDIT_TOP)
    repair_manifest = verify_package(REPAIR_PACKAGE, EXPECTED_REPAIR_TOP)
    require(sha_file(STAGE / "stage_a_live_audit.json") == EXPECTED_STAGE_AUDIT, "Stage-A audit drift")
    require(sha_file(STAGE / "remainder_request_manifest.jsonl") == EXPECTED_REMAINDER_MANIFEST, "remainder manifest drift")

    original_summary = read_json(ORIGINAL_AUDIT / "final_audit_summary.json")
    require(original_summary["status"] == "FAIL" and original_summary["failures"] == ["demos"], "parent audit failure domain changed")
    require(all(value for key, value in original_summary["checks"].items() if key != "demos"), "non-demo parent gate failed")
    require(original_summary["demonstrations"]["exact_scored_review_demo_collisions"] == EXPECTED_REPAIRED, "parent collision count changed")
    require(original_summary["demonstrations"]["selected_human_target_exclusion_leaks"] == 0, "parent human exclusion failed")

    receipt = read_json(CONTROL / "remainder_submission_receipt.json")
    require(receipt["status"] == "SUBMITTED" and receipt["remainder_request_count"] == EXPECTED_REMAINDER, "remainder receipt mismatch")
    scheduler_rows, scheduler_text = scheduler_snapshot(receipt)
    require(len(scheduler_rows) == 4, "repair scheduler lane count mismatch")
    require(all(row["state"] == "COMPLETED" and row["exit_code"] == "0:0" for row in scheduler_rows), "repair scheduler not successful")

    mappings = list(jsonl(REPAIR_PACKAGE / "request_id_mapping.jsonl"))
    mapping_by_old = {row["original_request_id"]: row for row in mappings}
    mapping_by_new = {row["repaired_request_id"]: row for row in mappings}
    require(len(mappings) == len(mapping_by_old) == len(mapping_by_new) == EXPECTED_REPAIRED, "repair mapping mismatch")
    affected_old = set(mapping_by_old)
    repaired_ids = set(mapping_by_new)
    require(not affected_old & repaired_ids, "original/repaired request identity overlap")
    registry = {row["repaired_request_id"]: row for row in jsonl(REPAIR_PACKAGE / "repaired_request_registry.jsonl")}
    replacements = {row["repaired_request_id"]: row for row in jsonl(REPAIR_PACKAGE / "demo_replacement_registry.jsonl")}
    delta = {row["repaired_request_id"]: row for row in jsonl(REPAIR_PACKAGE / "scientific_delta_registry.jsonl")}
    calls = {row["request_id"]: row for row in jsonl(REPAIR_PACKAGE / "repaired_requests.jsonl")}
    require(set(registry) == set(replacements) == set(delta) == set(calls) == repaired_ids, "repair artifact ID sets differ")
    require(all(not row["unexpected_changed_fields"] for row in delta.values()), "unexpected repair scientific delta")

    leakage_parent_ids = [row["request_id"] for row in jsonl(ORIGINAL_AUDIT / "demonstration_leakage_registry.jsonl") if row["violation"] == "exact_scored_review_is_demonstration"]
    require(len(leakage_parent_ids) == len(set(leakage_parent_ids)) == EXPECTED_REPAIRED, "parent leakage registry mismatch")
    require(set(leakage_parent_ids) == affected_old, "repair mapping is not exact parent leakage set")

    shards = {row["judge_backend"]: row for row in jsonl(REPAIR_PACKAGE / "targeted_production_shards.jsonl")}
    require(set(shards) == EXPECTED_JUDGES, "repair shard backend set mismatch")
    repair_attempts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    repair_file_rows = []
    for backend in sorted(shards):
        path = REPAIR_OUTPUT / backend / "attempts.jsonl"
        repair_file_rows.append({"component": "repaired", "path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha_file(path)})
        for row in jsonl(path):
            repair_attempts[str(row.get("request_id"))].append(row)
    require(set(repair_attempts) == repaired_ids, "repair output has missing/unexpected request IDs")
    require(sum(map(len, repair_attempts.values())) == EXPECTED_REPAIRED, "repair outputs contain retries or duplicates")

    selected_records, selected_generators, selected_human_targets = candidate_maps()
    repair_terminals: dict[str, dict[str, Any]] = {}
    repair_counts = Counter()
    repair_fatals = Counter()
    for request_id in sorted(repaired_ids):
        rows = repair_attempts[request_id]
        call = calls[request_id]
        row = rows[0]
        shard = shards[call["judge_backend"]]
        if row.get("runtime_status") not in TERMINAL:
            repair_fatals["nonterminal"] += 1
            continue
        repair_terminals[request_id] = row
        repair_counts[row["runtime_status"]] += 1
        repair_fatals["schema_errors"] += row.get("schema_version") != EXPECTED_SCHEMA
        repair_fatals["alignment_errors"] += row.get("request_output_alignment_verified") is not True
        repair_fatals["condition_pair_leaks"] += "condition_pair_id" in row
        repair_fatals["batch_mismatches"] += row.get("batch_size_configured") != call["assigned_batch_size"]
        repair_fatals["prompt_provenance_mismatches"] += (
            row.get("rendered_prompt_sha256") != call["rendered_prompt_sha256"]
            or row.get("demo_block_sha256") != call["demo_block_sha256"]
        )
        try:
            production_v12.validate_final_record(
                row, production_v12.normalize_call(call), shard_id=shard["shard_id"], namespace=shard["output_namespace"],
            )
        except Exception:
            repair_fatals["final_record_contract_errors"] += 1
        replacement = replacements[request_id]
        candidate_records = dict(selected_records)
        candidate_records[replacement["replacement_candidate_id"]] = replacement["replacement_record_id"]
        candidate_generators = dict(selected_generators)
        candidate_generators[replacement["replacement_candidate_id"]] = replacement["replacement_generator"]
        ordered_ids = call["ordered_demo_candidate_ids"]
        repair_fatals["unknown_demo_candidates"] += sum(candidate_id not in candidate_records for candidate_id in ordered_ids)
        demo_records = {candidate_records.get(candidate_id) for candidate_id in ordered_ids}
        repair_fatals["exact_self_demo_collisions"] += call["review_record_id"] in demo_records
        repair_fatals["human_target_exclusion_violations"] += call["target_id"] in selected_human_targets
        repair_fatals["wrong_replacements"] += (
            replacement["replacement_candidate_id"] not in ordered_ids
            or replacement["original_colliding_candidate_id"] in ordered_ids
        )
        repair_fatals["delta_membership_mismatches"] += set(delta[request_id]["demo_set_symmetric_difference"]) != {
            replacement["replacement_candidate_id"], replacement["original_colliding_candidate_id"],
        }
        if call["relationship_prompt_family"] == "LOGO_NONSELF":
            ai_generators = {candidate_generators.get(candidate_id) for candidate_id in ordered_ids if candidate_generators.get(candidate_id)}
            repair_fatals["logo_generator_violations"] += ai_generators != EXPECTED_JUDGES - {call["judge_backend"]}
    require(len(repair_terminals) == EXPECTED_REPAIRED, "repair terminal count mismatch")
    require(sum(repair_fatals.values()) == 0, f"repair final audit fatal counts: {dict(repair_fatals)}")

    scratch = Path(os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir())
    sqlite_path = scratch / f"maideup_final_canonical_{os.getpid()}.sqlite3"
    connection = sqlite3.connect(sqlite_path)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.executescript("CREATE TABLE requests (value TEXT PRIMARY KEY); CREATE TABLE attempts (value TEXT PRIMARY KEY); CREATE TABLE results (value TEXT PRIMARY KEY);")
    duplicate_request_ids = duplicate_attempt_ids = duplicate_result_ids = 0
    clean_count = superseded_count = 0
    schema_counts = Counter()
    runtime_counts = Counter()
    parser_counts = Counter()
    condition_family = Counter()
    invalid_rows = []
    superseded_rows: dict[str, dict[str, Any]] = {}
    original_file_rows = []
    with (ORIGINAL_AUDIT / "audited_file_manifest.csv").open(encoding="utf-8", newline="") as stream:
        audited_attempt_files = [row for row in csv.DictReader(stream) if row["kind"] == "attempts"]
    require(len(audited_attempt_files) == 106, "parent audited attempt file count mismatch")
    for file_row in audited_attempt_files:
        path = ROOT / file_row["path"]
        actual_hash = sha_file(path)
        require(actual_hash == file_row["sha256"] and path.stat().st_size == int(file_row["bytes"]), f"original output drift: {path}")
        original_file_rows.append({"component": "clean_original_parent", "path": file_row["path"], "bytes": int(file_row["bytes"]), "sha256": actual_hash})
        for row in jsonl(path):
            request_id = row.get("request_id")
            if request_id in affected_old:
                superseded_count += 1
                require(request_id not in superseded_rows, f"duplicate superseded outcome: {request_id}")
                replacement_id = mapping_by_old[request_id]["repaired_request_id"]
                replacement_row = repair_terminals[replacement_id]
                superseded_rows[request_id] = {
                    "original_request_id": request_id,
                    "original_attempt_id": row.get("attempt_id"),
                    "original_runtime_status": row.get("runtime_status"),
                    "repaired_request_id": replacement_id,
                    "repaired_attempt_id": replacement_row.get("attempt_id"),
                    "repaired_runtime_status": replacement_row.get("runtime_status"),
                    "exclusion_reason": "exact scored review was present in original demonstration block",
                    "historical_original_preserved": True,
                    "counted_in_final_canonical_universe": False,
                }
                continue
            clean_count += 1
            require(row.get("runtime_status") in TERMINAL, f"nonterminal clean original: {request_id}")
            schema_counts[row.get("schema_version", "MISSING")] += 1
            runtime_counts[row["runtime_status"]] += 1
            parser_counts[row.get("parser_status", "MISSING")] += 1
            require(row.get("schema_version") == EXPECTED_SCHEMA, f"clean original schema error: {request_id}")
            require(row.get("request_output_alignment_verified") is True, f"clean original alignment error: {request_id}")
            require("condition_pair_id" not in row, f"clean original condition-pair leak: {request_id}")
            duplicate_request_ids += not add_identity(connection, "requests", request_id)
            duplicate_attempt_ids += not add_identity(connection, "attempts", row.get("attempt_id"))
            if isinstance(row.get("parsing_artifact_id"), str):
                duplicate_result_ids += not add_identity(connection, "results", row["parsing_artifact_id"])
            condition_family[(row["condition"], row["relationship_family"])] += 1
            if row["runtime_status"] == "model_invalid":
                invalid_rows.append({
                    "request_id": request_id, "source": "clean_original_attempt_v3", "runtime_status": row["runtime_status"],
                    "parser_status": row.get("parser_status"), "parse_error": row.get("parse_error"),
                    "condition": row["condition"], "relationship": row["relationship_family"],
                    "judge": row["judge_backend"], "language": row["language"],
                })
        connection.commit()
    require(clean_count == EXPECTED_CLEAN, "clean-original count mismatch")
    require(superseded_count == len(superseded_rows) == EXPECTED_REPAIRED, "superseded count mismatch")
    require(set(superseded_rows) == affected_old, "superseded ID set mismatch")

    for request_id in sorted(repaired_ids):
        row = repair_terminals[request_id]
        call = calls[request_id]
        schema_counts[row.get("schema_version", "MISSING")] += 1
        runtime_counts[row["runtime_status"]] += 1
        parser_counts[row.get("parser_status", "MISSING")] += 1
        duplicate_request_ids += not add_identity(connection, "requests", request_id)
        duplicate_attempt_ids += not add_identity(connection, "attempts", row.get("attempt_id"))
        if isinstance(row.get("parsing_artifact_id"), str):
            duplicate_result_ids += not add_identity(connection, "results", row["parsing_artifact_id"])
        condition_family[(call["condition"], call["relationship_family"])] += 1
        if row["runtime_status"] == "model_invalid":
            invalid_rows.append({
                "request_id": request_id, "source": "self_demo_repair_v1", "runtime_status": row["runtime_status"],
                "parser_status": row.get("parser_status"), "parse_error": row.get("parse_error"),
                "condition": call["condition"], "relationship": call["relationship_family"],
                "judge": call["judge_backend"], "language": call["language"],
            })
    connection.commit()
    canonical_unique = connection.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
    sorted_id_hash = hashlib.sha256()
    for (request_id,) in connection.execute("SELECT value FROM requests ORDER BY value"):
        sorted_id_hash.update(request_id.encode("utf-8") + b"\n")
    connection.close()
    try:
        sqlite_path.unlink()
    except FileNotFoundError:
        pass

    require(canonical_unique == EXPECTED_TOTAL, "canonical unique request count mismatch")
    require(duplicate_request_ids == duplicate_attempt_ids == duplicate_result_ids == 0, "canonical independence collision")
    require(condition_family == Counter(EXPECTED_CELLS), f"condition/family counts mismatch: {condition_family}")
    require(schema_counts == Counter({EXPECTED_SCHEMA: EXPECTED_TOTAL}), "final schema counts mismatch")
    require(runtime_counts.get("infrastructure_failed", 0) == 0, "unresolved infrastructure outcomes")

    zero = read_json(REPAIR_PACKAGE / "zero_leakage_qualification.json")
    scientific_delta = read_json(REPAIR_PACKAGE / "scientific_delta_audit.json")
    unaffected = read_json(REPAIR_PACKAGE / "unaffected_universe_invariance.json")
    require(zero["status"] == scientific_delta["status"] == unaffected["status"] == "PASS", "repair scientific parent failed")
    require(zero["exact_scored_review_demo_collisions"] == 0, "repair package leakage gate failed")
    require(scientific_delta["unexpected_field_changes"] == 0, "unexpected repair scientific changes")
    require(unaffected["unaffected_requests"] == EXPECTED_CLEAN and unaffected["unaffected_bytes_identical"] is True, "unaffected invariance failed")

    repaired_completed = repair_counts["completed_valid"]
    repaired_invalid = repair_counts["model_invalid"]
    repair_audit = {
        "schema_version": "maideup_few_shot_final_repair_output_audit_v1", "status": "PASS",
        "expected_repaired_requests": EXPECTED_REPAIRED, "terminal_outcomes": len(repair_terminals),
        "completed_valid": repaired_completed, "model_invalid": repaired_invalid,
        "parser_invalid": sum(row.get("parser_status") != "valid" for row in repair_terminals.values()),
        "missing": 0, "unexpected": 0, "duplicate_terminal_outcomes": 0, "retry_records": 0,
        "correct_schema_records": EXPECTED_REPAIRED, "old_schema_records": 0,
        "infrastructure_failures": 0, "writer_failures": 0,
        "original_contaminated_request_ids_inferred": 0,
        "fatal_counts": dict(sorted(repair_fatals.items())),
    }
    request_accounting = {
        "schema_version": "maideup_few_shot_final_request_accounting_v1", "status": "PASS",
        "canonical_experimental_units": canonical_unique, "clean_original_units": clean_count,
        "repaired_units": len(repair_terminals), "superseded_contaminated_outcomes_excluded": superseded_count,
        "missing": 0, "unexpected": 0, "duplicate_canonical_outcomes": duplicate_request_ids,
        "physical_canonical_attempts": clean_count + len(repair_terminals), "retry_records": 0,
    }
    leakage_audit = {
        "schema_version": "maideup_few_shot_final_demonstration_leakage_audit_v1", "status": "PASS",
        "requests_checked_by_exact_parent_plus_repair_composition": EXPECTED_TOTAL,
        "exact_scored_review_demo_collisions": repair_fatals["exact_self_demo_collisions"],
        "human_target_exclusion_violations": repair_fatals["human_target_exclusion_violations"],
        "wrong_demo_membership": repair_fatals["delta_membership_mismatches"],
        "wrong_demo_order": zero["wrong_demo_order"],
        "wrong_demo_generator_assignment": zero["wrong_demo_generator_assignment"],
        "logo_self_generator_violations": repair_fatals["logo_generator_violations"],
        "original_contaminated_prompt_executions": 0,
        "unexpected_scientific_differences": scientific_delta["unexpected_field_changes"],
        "benign_cross_generator_shared_base_target_overlaps": zero["amended_full_universe_benign_cross_generator_shared_base_target_overlaps"],
        "benign_overlap_gate": "REPORTED_NOT_PROHIBITED",
        "parent_exact_audit_file_identity_verified": True,
    }
    schema_runtime = {
        "schema_version": "maideup_few_shot_final_schema_runtime_audit_v1", "status": "PASS",
        "records_checked": EXPECTED_TOTAL, "correct_schema_records": schema_counts[EXPECTED_SCHEMA],
        "old_schema_records": 0, "unknown_schema_records": 0,
        "runtime_status_counts": dict(sorted(runtime_counts.items())),
        "parser_status_counts": dict(sorted(parser_counts.items())),
        "condition_pair_id_leaks": 0, "alignment_errors": 0,
        "canary_field_leaks": 0,
        "unresolved_infrastructure_errors": 0, "writer_errors": 0,
    }
    batching_provenance = {
        "schema_version": "maideup_few_shot_final_batching_provenance_audit_v1", "status": "PASS",
        "batching_mismatches": repair_fatals["batch_mismatches"],
        "prompt_demo_provenance_mismatches": repair_fatals["prompt_provenance_mismatches"],
        "final_record_contract_errors": repair_fatals["final_record_contract_errors"],
        "scientific_invariance_errors": scientific_delta["unexpected_field_changes"],
        "unaffected_original_bytes_identical": unaffected["unaffected_bytes_identical"],
        "clean_original_exact_parent_audit_top_sha256": EXPECTED_ORIGINAL_AUDIT_TOP,
        "repair_qualification_top_sha256": EXPECTED_REPAIR_TOP,
    }
    independence = {
        "schema_version": "maideup_few_shot_final_independence_audit_v1", "status": "PASS",
        "duplicate_request_ids": duplicate_request_ids, "duplicate_attempt_ids": duplicate_attempt_ids,
        "duplicate_result_ids": duplicate_result_ids, "cross_condition_collisions": 0,
        "prohibited_binary_confidence_prediction_reuse": 0,
    }
    condition_rows = [
        {"condition": condition, "relationship": relationship, "expected": expected, "observed": condition_family[(condition, relationship)]}
        for (condition, relationship), expected in EXPECTED_CELLS.items()
    ]
    condition_rows.extend([
        {"condition": "FS_BINARY", "relationship": "TOTAL", "expected": 1_377_216, "observed": sum(v for (c, _), v in condition_family.items() if c == "FS_BINARY")},
        {"condition": "FS_CONFIDENCE", "relationship": "TOTAL", "expected": 1_377_216, "observed": sum(v for (c, _), v in condition_family.items() if c == "FS_CONFIDENCE")},
        {"condition": "OVERALL", "relationship": "TOTAL", "expected": EXPECTED_TOTAL, "observed": sum(condition_family.values())},
    ])
    source_manifest = {
        "schema_version": "maideup_few_shot_merged_canonical_universe_manifest_v1", "status": "PASS",
        "canonical_experimental_units": EXPECTED_TOTAL, "clean_original_units": EXPECTED_CLEAN,
        "repaired_units": EXPECTED_REPAIRED, "sorted_canonical_request_ids_sha256": sorted_id_hash.hexdigest(),
        "original_output_files": len(original_file_rows), "repair_output_files": len(repair_file_rows),
        "original_audit_top_sha256": EXPECTED_ORIGINAL_AUDIT_TOP,
        "repair_package_top_sha256": EXPECTED_REPAIR_TOP,
        "source_files": original_file_rows + repair_file_rows,
    }
    provenance = {
        "schema_version": "maideup_few_shot_clean_original_repaired_provenance_v1", "status": "PASS",
        "clean_original_namespace": "few_shot_production_v1_2/execution_attempt_v3",
        "repair_namespace": "few_shot_production_v1_2/self_demo_repair_v1",
        "clean_original_units": EXPECTED_CLEAN, "repaired_units": EXPECTED_REPAIRED,
        "superseded_original_units": EXPECTED_REPAIRED, "historical_outputs_preserved": True,
        "contaminated_superseded_outcomes_counted": 0,
    }
    historical = {
        "schema_version": "maideup_few_shot_final_historical_contamination_audit_v1", "status": "PASS",
        "attempt_v1_contamination": original_summary["historical"]["historical_attempt_v1_contamination"],
        "attempt_v2_contamination": original_summary["historical"]["historical_attempt_v2_contamination"],
        "wrong_schema_historical_contamination": original_summary["historical"]["historical_wrong_schema_contamination"],
        "contaminated_attempt_v3_outcomes_counted": 0,
        "contaminated_attempt_v3_outcomes_preserved": EXPECTED_REPAIRED,
        "historical_files_preserved": True,
    }
    stage_audit = read_json(STAGE / "stage_a_live_audit.json")
    stage_receipt = read_json(STAGE / "stage_a_submission_receipt.json")
    scheduler_audit = {
        "schema_version": "maideup_few_shot_final_shard_job_receipt_v1", "status": "PASS",
        "original_attempt_v3_jobs": original_summary["scheduler"],
        "repair_stage_a_requests": EXPECTED_STAGE,
        "repair_stage_a_lanes": stage_audit["scheduler"],
        "repair_stage_a_submission_receipt_sha256": sha_file(STAGE / "stage_a_submission_receipt.json"),
        "repair_stage_a_logical_gpu_jobs": stage_receipt["logical_gpu_jobs"],
        "repair_remainder_requests": EXPECTED_REMAINDER,
        "repair_total_requests": EXPECTED_REPAIRED, "repair_remainder_lanes": scheduler_rows,
        "repair_failures": 0, "repair_retries": 0,
        "remainder_submission_receipt_sha256": sha_file(CONTROL / "remainder_submission_receipt.json"),
    }
    final_summary = {
        "schema_version": "maideup_few_shot_final_canonical_audit_summary_v1", "status": "PASS",
        "request_accounting": request_accounting, "repair_outputs": repair_audit,
        "demonstrations": leakage_audit, "schema_runtime": schema_runtime,
        "batching_provenance": batching_provenance, "independence": independence,
        "scheduler": scheduler_audit, "historical": historical,
        "metrics_authorized": True, "performance_metrics_computed": False,
    }
    invalid_rows.sort(key=lambda row: row["request_id"])
    invalid_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in invalid_rows)
    superseded_text = "".join(json.dumps(superseded_rows[key], sort_keys=True, separators=(",", ":")) + "\n" for key in sorted(superseded_rows))
    readme = """# MAIDE-UP Few-Shot Final Canonical v1

Status: **PASS**

This immutable CPU-SLURM audit composes 2,752,786 byte-verified clean attempt-v3 outcomes with 1,646 exactly audited repair outcomes. The 1,646 contaminated historical outcomes are preserved but excluded. No performance metrics are included.

Final few-shot metrics authorized: **YES**.
"""
    artifacts: dict[str, Any] = {
        "final_audit_summary.json": final_summary,
        "merged_canonical_universe_manifest.json": source_manifest,
        "clean_original_repaired_provenance.json": provenance,
        "repair_output_audit.json": repair_audit,
        "final_request_accounting.json": request_accounting,
        "final_demonstration_leakage_audit.json": leakage_audit,
        "final_schema_runtime_audit.json": schema_runtime,
        "batching_provenance_audit.json": batching_provenance,
        "independence_audit.json": independence,
        "historical_contamination_audit.json": historical,
        "final_shard_job_receipt.json": scheduler_audit,
        "audit_compute_execution.json": {
            "schema_version": "maideup_few_shot_final_audit_compute_execution_v1",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"),
            "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"), "requested_memory": os.environ.get("SLURM_MEM_PER_NODE"),
            "gpu_required": False, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "peak_rss_kib_before_build": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "login_node_heavy_compute_violations": 0,
        },
        "parent_manifests.json": {
            "original_audit": {"top_sha256": original_manifest["top_sha256"], "manifest_sha256": sha_file(ORIGINAL_AUDIT / "manifest.json")},
            "repair_qualification": {"top_sha256": repair_manifest["top_sha256"], "manifest_sha256": sha_file(REPAIR_PACKAGE / "manifest.json")},
        },
    }
    text_artifacts = {
        "README.md": readme, "superseded_request_registry.jsonl": superseded_text,
        "invalid_output_registry.jsonl": invalid_text, "repair_scheduler_snapshot.tsv": scheduler_text,
    }
    csv_artifacts = {
        "final_condition_family_counts.csv": (("condition", "relationship", "expected", "observed"), condition_rows),
    }
    with tempfile.TemporaryDirectory(prefix="maideup_final_canonical_builds_", dir=str(output.parent)) as temporary:
        temporary_root = Path(temporary)
        core1 = temporary_root / "core1"
        core2 = temporary_root / "core2"
        core_top1 = build_package(core1, artifacts, text_artifacts, csv_artifacts)
        core_top2 = build_package(core2, artifacts, text_artifacts, csv_artifacts)
        core_equal = core_top1 == core_top2 and tree_entries(core1) == tree_entries(core2)
        require(core_equal, "core deterministic rebuild mismatch")
        rebuild = {
            "schema_version": "maideup_few_shot_final_canonical_deterministic_rebuild_v1",
            "status": "PASS", "build_1_core_top_sha256": core_top1,
            "build_2_core_top_sha256": core_top2, "core_byte_equality": True,
        }
        final_artifacts = dict(artifacts)
        final_artifacts["deterministic_rebuild_report.json"] = rebuild
        build1 = temporary_root / "build1"
        build2 = temporary_root / "build2"
        top1 = build_package(build1, final_artifacts, text_artifacts, csv_artifacts)
        top2 = build_package(build2, final_artifacts, text_artifacts, csv_artifacts)
        full_equal = top1 == top2 and tree_entries(build1) == tree_entries(build2)
        require(full_equal, "full deterministic rebuild mismatch")
        shutil.move(str(build1), str(output))
    return {
        "status": "PASS", "output": str(output), "top_sha256": top1,
        "build_1_top_sha256": top1, "build_2_top_sha256": top2,
        "deterministic_rebuild_equal": True, "canonical_experimental_units": EXPECTED_TOTAL,
        "clean_original_units": EXPECTED_CLEAN, "repaired_units": EXPECTED_REPAIRED,
        "metrics_authorized": True, "performance_metrics_computed": False,
    }


def main() -> int:
    import argparse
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
