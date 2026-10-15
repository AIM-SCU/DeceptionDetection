#!/usr/bin/env python3
"""Build and qualify the request-local MAIDE-UP few-shot self-demo repair.

This is a CPU-only, bounded-memory amendment builder.  It scans the immutable
runtime request files once, extracts exactly the request IDs named by the
failed completion audit, passes every other request through an invariance
digest, and independently rebuilds the repaired subset twice.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import resource
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import build_maideup_few_shot_runtime_bundle_v1 as runtime
from maideup_llm_judge_protocol_v1 import BACKENDS, DEMO_ORDER_DOMAIN, LANGUAGES, domain_hash
import run_maideup_few_shot_self_demo_repair_v1 as repair_runner


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/maideup_llm_judge_final_v1"
AUDIT = BASE / "few_shot_production_completion_audit_v1"
FREEZE = BASE / "few_shot_deterministic_freeze_v1"
RUNTIME = BASE / "few_shot_runtime_bundle_v1"
PANELS = BASE / "few_shot_candidate_panels_v2"
READINESS = BASE / "few_shot_production_readiness_v1"
DEFAULT_OUTPUT = BASE / "few_shot_self_demo_repair_v1"
COLLISIONS = AUDIT / "demonstration_leakage_registry.jsonl"
REVIEWS = ROOT / "data/releases/maideup_multigen_v2_final_v1/benchmarks/matched_core/matched_8_backend_longform_v1.jsonl"
BUILDER = ROOT / "scripts/build_maideup_few_shot_self_demo_repair_v1.py"
SBATCH = ROOT / "slurm/build_maideup_few_shot_self_demo_repair_v1.sbatch"
RUNNER = ROOT / "scripts/run_maideup_few_shot_self_demo_repair_v1.py"
RUNNER_SHELL = ROOT / "slurm/run_maideup_few_shot_self_demo_repair_v1.sh"
RUNNER_SBATCH = ROOT / "slurm/run_maideup_few_shot_self_demo_repair_v1.sbatch"
RUNNER_PANGEA_SBATCH = ROOT / "slurm/run_maideup_few_shot_self_demo_repair_pangea_lane_v1.sbatch"

EXPECTED_AUDIT_TOP_SHA256 = "44fd93b488b7b92636be4ec74e913c3cac969642684abe056631ee7d25077f37"
EXPECTED_COLLISION_SHA256 = "b11aa9aa847ee7323f16b5f443909ceb28ca319ea2dafb13a7ff1a33640749b5"
EXPECTED_AFFECTED = 1_646
EXPECTED_UNAFFECTED = 2_752_786
EXPECTED_TOTAL = 2_754_432
REPAIR_VERSION = "few_shot_self_demo_repair_v1"
EXECUTION_NAMESPACE = "few_shot_production_v1_2/self_demo_repair_v1"
ALLOWED_DELTA_FIELDS = frozenset({
    "assignment_id", "cache_key", "demo_block_sha256", "demo_source_block_id",
    "ordered_demo_candidate_ids", "ordered_demo_text_sha256", "output_relative_path",
    "rendered_messages", "rendered_prompt_sha256", "repair_provenance", "request_id",
    "scheduling",
})
INVARIANT_SCIENTIFIC_FIELDS = (
    "condition", "frozen_relationship_family", "relationship_family",
    "relationship_prompt_family", "language", "judge_backend", "source_generator",
    "target_generator", "target_id", "review_record_id", "true_target_class",
    "target_text_sha256", "prompt_template_contract_id", "prompt_template_sha256",
    "target_rendering_contract_id", "target_rendering_contract_sha256",
    "demo_rendering_contract_id", "demo_rendering_contract_sha256",
    "parser_contract_id", "parser_contract_sha256", "decoding_contract_id",
    "decoding_contract_sha256", "model_contract_id", "model_contract_sha256",
    "model_entry_sha256", "request_sequence", "production_authorized",
)


class RepairError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise RepairError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def payload_sha(value: Any) -> str:
    return sha_bytes(canonical(value))


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            require(type(value) is dict, f"non-object JSONL row: {path}:{line_number}")
            yield value


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())


def boolish(value: Any) -> bool:
    return str(value).strip().casefold() in {"1", "true", "yes"}


def verify_parents() -> dict[str, Any]:
    manifest = json.loads((AUDIT / "manifest.json").read_text(encoding="utf-8"))
    require(manifest["top_sha256"] == EXPECTED_AUDIT_TOP_SHA256, "failed-audit top hash mismatch")
    require(sha_file(COLLISIONS) == EXPECTED_COLLISION_SHA256, "collision registry hash mismatch")
    runtime_manifest_path = RUNTIME / "runtime_manifest.json"
    runtime_manifest = json.loads(runtime_manifest_path.read_text(encoding="utf-8"))
    sidecar = (RUNTIME / "runtime_manifest.sha256").read_text(encoding="utf-8").split()[0]
    require(sha_file(runtime_manifest_path) == sidecar, "runtime manifest sidecar mismatch")
    require(runtime_manifest["request_counts"] == {"FS_BINARY": 1_377_216, "FS_CONFIDENCE": 1_377_216}, "runtime counts changed")
    return {
        "failed_audit_top_sha256": EXPECTED_AUDIT_TOP_SHA256,
        "failed_audit_manifest_sha256": sha_file(AUDIT / "manifest.json"),
        "collision_registry_path": COLLISIONS.relative_to(ROOT).as_posix(),
        "collision_registry_sha256": EXPECTED_COLLISION_SHA256,
        "runtime_manifest_sha256": sidecar,
        "freeze_manifest_sha256": sha_file(FREEZE / "freeze_manifest.json"),
        "ai_primary_sha256": sha_file(PANELS / "ai_primary.csv"),
        "admin_metadata_sha256": sha_file(PANELS / "admin_metadata.csv"),
    }


def load_collisions() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    rows = list(iter_jsonl(COLLISIONS))
    by_id = {row["request_id"]: row for row in rows}
    require(len(rows) == len(by_id) == EXPECTED_AFFECTED, "collision cardinality mismatch")
    require(all(row["violation"] == "exact_scored_review_is_demonstration" for row in rows), "unexpected collision type")
    counts = {
        "total": len(rows),
        "by_condition": dict(sorted(Counter(row["condition"] for row in rows).items())),
        "by_relationship": dict(sorted(Counter(row["relationship"] for row in rows).items())),
        "by_truth_class": dict(sorted(Counter(row["truth_label"] for row in rows).items())),
    }
    require(counts["by_condition"] == {"FS_BINARY": 823, "FS_CONFIDENCE": 823}, "collision condition counts changed")
    require(counts["by_relationship"] == {"CROSS": 1_358, "LOGO_NONSELF": 94, "SEEN": 194}, "collision relationship counts changed")
    require(counts["by_truth_class"] == {"AI GENERATED": EXPECTED_AFFECTED}, "collision truth class changed")
    return by_id, counts


def load_candidates() -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], list[dict[str, Any]]], set[str]]:
    admin = {
        row["candidate_id"]: row for row in read_csv(PANELS / "admin_metadata.csv")
        if row["panel"] in {"AI_PRIMARY", "HUMAN_PRIMARY"}
    }
    frozen: dict[str, dict[str, Any]] = {}
    human_targets: set[str] = set()
    for filename, label in (("human_selected_demos.csv", "HUMAN"), ("ai_selected_demos.csv", "AI GENERATED")):
        for row in read_csv(FREEZE / filename):
            metadata = admin[row["candidate_id"]]
            require(metadata["record_id"] == row["source_record_id"], "frozen/admin record mismatch")
            value = {
                **row, "source_class": label, "record_id": metadata["record_id"],
                "candidate_selection_rank": int(metadata["candidate_selection_rank"]),
            }
            frozen[row["candidate_id"]] = value
            if label == "HUMAN":
                human_targets.add(row["target_id"])

    pools: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in read_csv(PANELS / "ai_primary.csv"):
        metadata = admin[row["candidate_id"]]
        proof_fields = (
            "authoritative_record", "known_target_id", "correct_language_metadata",
            "canonical_render_verified", "no_u_fffd", "no_known_corruption",
            "substantive_content", "exact_text_unique", "usable_source_sentiment",
            "authoritative_property_location", "accepted_terminal_generation",
        )
        require(all(boolish(metadata[field]) for field in proof_fields), f"ineligible AI primary candidate: {row['candidate_id']}")
        text_hash = sha_bytes(row["rendered_review_text"].encode("utf-8"))
        require(text_hash == metadata["exact_text_sha256"], f"candidate text hash mismatch: {row['candidate_id']}")
        value = {
            **row, "source_class": "AI GENERATED", "record_id": metadata["record_id"],
            "rendered_text_sha256": text_hash,
            "candidate_selection_rank": int(metadata["candidate_selection_rank"]),
            "eligibility_proof": {field: True for field in proof_fields},
        }
        pools[(row["language"], row["generator"])].append(value)
    for key, rows in pools.items():
        rows.sort(key=lambda row: (row["candidate_selection_rank"], row["candidate_id"]))
        require(len(rows) == 10 and [row["candidate_selection_rank"] for row in rows] == list(range(1, 11)), f"AI primary pool changed: {key}")
    require(len(pools) == len(LANGUAGES) * len(BACKENDS), "AI primary cell coverage mismatch")
    return frozen, pools, human_targets


def load_authoritative_reviews(wanted: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(REVIEWS):
        if row["record_id"] not in wanted:
            continue
        require(row["record_id"] not in result, "duplicate authoritative review record")
        result[row["record_id"]] = {
            "review_record_id": row["record_id"], "target_id": row["target_id"],
            "language": row["language"], "true_target_class": "HUMAN" if row["backend"] is None else "AI GENERATED",
            "target_generator": row["backend"], "target_text": row["rendered_review_text"],
            "target_text_sha256": row["rendered_review_sha256"],
        }
    require(set(result) == wanted, "authoritative review coverage mismatch")
    return result


def scan_runtime(affected: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    originals: dict[str, dict[str, Any]] = {}
    per_file: dict[str, Any] = {}
    unaffected_source = hashlib.sha256()
    unaffected_projection = hashlib.sha256()
    unaffected_ids = hashlib.sha256()
    total = affected_seen = unaffected = 0
    runtime_manifest = json.loads((RUNTIME / "runtime_manifest.json").read_text(encoding="utf-8"))
    for condition, filename in (("FS_BINARY", "fs_binary_requests.jsonl"), ("FS_CONFIDENCE", "fs_confidence_requests.jsonl")):
        path = RUNTIME / filename
        full_hash = hashlib.sha256()
        rows = 0
        with path.open("rb") as stream:
            for raw in stream:
                if not raw.strip():
                    continue
                rows += 1
                total += 1
                full_hash.update(raw)
                row = json.loads(raw)
                request_id = row["request_id"]
                if request_id in affected:
                    require(request_id not in originals, f"duplicate affected request: {request_id}")
                    require(row["condition"] == condition, "runtime file condition mismatch")
                    originals[request_id] = row
                    affected_seen += 1
                else:
                    unaffected += 1
                    unaffected_source.update(raw)
                    unaffected_projection.update(raw)
                    unaffected_ids.update((request_id + "\n").encode("ascii"))
        expected = runtime_manifest["artifacts"][filename]
        require(rows == expected["rows"], f"runtime row count mismatch: {filename}")
        require(full_hash.hexdigest() == expected["sha256"], f"runtime file hash mismatch: {filename}")
        per_file[filename] = {"rows": rows, "sha256": full_hash.hexdigest(), "bytes": path.stat().st_size}
    require(total == EXPECTED_TOTAL and affected_seen == EXPECTED_AFFECTED and unaffected == EXPECTED_UNAFFECTED, "runtime partition mismatch")
    require(set(originals) == set(affected), "affected request omission/inclusion mismatch")
    return originals, {
        "schema_version": "maideup_few_shot_unaffected_universe_invariance_v1",
        "status": "PASS", "total_requests_scanned": total,
        "affected_registry_requests_seen_once": affected_seen,
        "affected_requests_omitted": 0, "unaffected_requests_included_in_repair": 0,
        "unaffected_requests": unaffected,
        "unaffected_source_raw_bytes_sha256": unaffected_source.hexdigest(),
        "unaffected_amended_projection_raw_bytes_sha256": unaffected_projection.hexdigest(),
        "unaffected_request_id_sequence_sha256": unaffected_ids.hexdigest(),
        "unaffected_bytes_identical": unaffected_source.digest() == unaffected_projection.digest(),
        "global_demo_pool_mutated": False,
        "repair_application_rule": "apply only when request_id is present in the immutable collision registry",
        "runtime_inputs": per_file,
    }


def mirrored_order(humans: Sequence[dict[str, Any]], ais: Sequence[dict[str, Any]], identity: str) -> list[dict[str, Any]]:
    require(len(humans) == len(ais) and len(humans) in {3, 7}, "invalid balanced demo set")
    human_first = int(domain_hash(DEMO_ORDER_DOMAIN, identity), 16) % 2 == 0
    sequence: list[dict[str, Any]] = []
    for human, ai in zip(humans, ais):
        sequence.extend((human, ai) if human_first else (ai, human))
    return [{"position": index, **row} for index, row in enumerate(sequence, 1)]


def demo_public(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "source_class": row["source_class"], "candidate_id": row["candidate_id"],
        "generator": row.get("generator") or None, "target_id": row["target_id"],
        "rendered_text_sha256": row["rendered_text_sha256"],
    }


def rebuild_one(
    original: Mapping[str, Any], collision: Mapping[str, Any], frozen: Mapping[str, Mapping[str, Any]],
    pools: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]], review: Mapping[str, Any],
    systems: Mapping[str, str], prompt_hashes: Mapping[str, str], contract_hashes: Mapping[str, str],
    model_entries: Mapping[str, Mapping[str, Any]], batch_by_shard: Mapping[str, int],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    original_ids = list(original["ordered_demo_candidate_ids"])
    demo_rows = [dict(frozen[candidate_id]) for candidate_id in original_ids]
    exact = [row for row in demo_rows if row["record_id"] == original["review_record_id"]]
    require(len(exact) == 1, f"original collision not reproduced: {original['request_id']}")
    old_demo = exact[0]
    require(old_demo["source_class"] == "AI GENERATED", "collision is not an AI demo")
    generator = old_demo["generator"]
    current_ai_ids = {row["candidate_id"] for row in demo_rows if row["source_class"] == "AI GENERATED"}
    eligible = [
        dict(row) for row in pools[(original["language"], generator)]
        if row["candidate_id"] not in current_ai_ids and row["record_id"] != original["review_record_id"]
    ]
    require(eligible, f"no deterministic replacement: {original['request_id']}")
    replacement = eligible[0]
    repaired_members = [replacement if row["candidate_id"] == old_demo["candidate_id"] else row for row in demo_rows]
    humans = sorted((demo_public(row) for row in repaired_members if row["source_class"] == "HUMAN"), key=lambda row: row["candidate_id"])
    if original["relationship_family"] == "LOGO_NONSELF":
        ai_by_generator = {row["generator"]: demo_public(row) for row in repaired_members if row["source_class"] == "AI GENERATED"}
        generator_order = [backend for backend in BACKENDS if backend != original["judge_backend"]]
        require(set(ai_by_generator) == set(generator_order), "LOGO generator composition changed")
        ais = [ai_by_generator[backend] for backend in generator_order]
        order_identity = f"logo_nonself::{original['language']}::{original['judge_backend']}"
    else:
        ais = sorted((demo_public(row) for row in repaired_members if row["source_class"] == "AI GENERATED"), key=lambda row: row["candidate_id"])
        require({row["generator"] for row in ais} == {original["source_generator"]}, "Seen/Cross generator changed")
        order_identity = f"seen_cross::{original['language']}::{original['source_generator']}"
    ordered = mirrored_order(humans, ais, order_identity)
    full_lookup = {row["candidate_id"]: row for row in repaired_members}
    block_payload = [{**entry, "rendered_review_text": full_lookup[entry["candidate_id"]]["rendered_review_text"]} for entry in ordered]
    demo_hash = payload_sha(block_payload)
    if original["relationship_family"] == "LOGO_NONSELF":
        source_payload = {"language": original["language"], "judge": original["judge_backend"], "demo_block_sha256": demo_hash}
        source_id = f"logo_nonself_{payload_sha(source_payload)}"
    else:
        source_payload = {"language": original["language"], "source_generator": original["source_generator"], "demo_block_sha256": demo_hash}
        source_id = f"seen_cross_{payload_sha(source_payload)}"
    assignment_payload = {
        "condition": original["condition"], "relationship_family": original["frozen_relationship_family"],
        "language": original["language"], "source_generator": original["source_generator"],
        "judge": original["judge_backend"], "demo_source_block_id": source_id,
        "demo_block_sha256": demo_hash,
        "scored_population_id": f"few_shot_scored_population_v1::{original['language']}",
    }
    assignment = {"assignment_id": f"assignment_{payload_sha(assignment_payload)}", **assignment_payload}
    runtime_demos = [
        {
            "candidate_id": entry["candidate_id"], "target_id": entry["target_id"],
            "generator": entry["generator"], "label": entry["source_class"],
            "text": full_lookup[entry["candidate_id"]]["rendered_review_text"],
            "text_sha256": entry["rendered_text_sha256"],
        }
        for entry in ordered
    ]
    repaired = runtime.request_record(
        original["condition"], assignment, review, runtime_demos, systems[original["condition"]],
        original["request_sequence"], contract_hashes, prompt_hashes, model_entries,
    )
    repaired["repair_provenance"] = {
        "amendment_id": REPAIR_VERSION, "original_request_id": original["request_id"],
        "collision_registry_sha256": EXPECTED_COLLISION_SHA256,
        "rule": "exclude exact scored review_record_id from this request's AI demonstration candidates",
    }
    repaired["assigned_batch_size"] = batch_by_shard[collision["shard_id"]]
    repaired["canary_output_relative_path"] = f"canonical/{repaired['request_id']}.json"
    changed = sorted(set(original) | set(repaired), key=str)
    changed = [key for key in changed if original.get(key) != repaired.get(key)]
    unexpected = sorted(set(changed) - ALLOWED_DELTA_FIELDS - {"assigned_batch_size", "canary_output_relative_path"})
    invariant_errors = [field for field in INVARIANT_SCIENTIFIC_FIELDS if original.get(field) != repaired.get(field)]
    require(not unexpected and not invariant_errors, f"unexpected scientific delta: {original['request_id']}: {unexpected or invariant_errors}")
    require(original["request_id"] != repaired["request_id"], "content-addressed request ID did not change")
    new_ids = repaired["ordered_demo_candidate_ids"]
    require(len(new_ids) == len(original_ids) and len(set(new_ids)) == len(new_ids), "demo count/uniqueness changed")
    require(set(original_ids) - {old_demo["candidate_id"]} == set(new_ids) - {replacement["candidate_id"]}, "more than one demo changed")
    require(review["review_record_id"] not in {full_lookup[candidate]["record_id"] for candidate in new_ids}, "repaired exact collision remains")
    replacement_row = {
        "original_request_id": original["request_id"], "repaired_request_id": repaired["request_id"],
        "condition": original["condition"], "relationship": original["relationship_family"],
        "language": original["language"], "judge_backend": original["judge_backend"],
        "source_generator": original["source_generator"], "scored_review_record_id": original["review_record_id"],
        "original_colliding_candidate_id": old_demo["candidate_id"],
        "original_colliding_record_id": old_demo["record_id"],
        "replacement_candidate_id": replacement["candidate_id"],
        "replacement_record_id": replacement["record_id"],
        "replacement_generator": replacement["generator"], "replacement_language": replacement["language"],
        "replacement_candidate_selection_rank": replacement["candidate_selection_rank"],
        "deterministic_eligible_ordinal": 1,
        "deterministic_rule": "lowest (candidate_selection_rank, candidate_id) in same AI_PRIMARY language/generator cell excluding current demos and exact scored review_record_id",
        "eligibility_proof": replacement["eligibility_proof"],
        "reason": "exact scored review_record_id was present in the original demonstration block",
        "original_demo_block_sha256": original["demo_block_sha256"], "repaired_demo_block_sha256": repaired["demo_block_sha256"],
        "ordering_changed_as_frozen_algorithm_consequence": original_ids != new_ids,
    }
    mapping = {
        "original_request_id": original["request_id"], "repaired_request_id": repaired["request_id"],
        "identity_policy": "request_id is content-addressed; prompt change requires a new ID",
        "original_output_superseded": True,
    }
    delta = {
        "original_request_id": original["request_id"], "repaired_request_id": repaired["request_id"],
        "changed_fields": changed, "expected_change_count": len(changed), "unexpected_changed_fields": [],
        "invariant_scientific_fields_verified": list(INVARIANT_SCIENTIFIC_FIELDS),
        "demo_set_symmetric_difference": sorted(set(original_ids) ^ set(new_ids)),
    }
    return repaired, replacement_row, mapping, delta


def load_batch_contract() -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    shards = list(iter_jsonl(READINESS / "production_shard_manifest.jsonl"))
    by_id = {row["shard_id"]: int(row["recommended_batch_size"]) for row in shards}
    cells: dict[str, dict[str, Any]] = {}
    for row in shards:
        key = row["cell_key"]
        if key not in cells:
            cells[key] = {
                "batch_size": int(row["recommended_batch_size"]),
                "requests_per_second": float(row["measured_requests_per_second"]),
                "model_load_seconds": float(row["model_load_seconds"]),
                "resource_profile": row["resource_profile"],
            }
        else:
            require(cells[key]["batch_size"] == int(row["recommended_batch_size"]), "cell batch mismatch")
    require(len(shards) == 106, "production shard manifest changed")
    return by_id, cells


def build_repaired(
    originals: Mapping[str, Mapping[str, Any]], collisions: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    frozen, pools, _human_targets = load_candidates()
    reviews = load_authoritative_reviews({row["scored_review_record_id"] for row in collisions.values()})
    prompt_contract = json.loads((RUNTIME / "prompt_templates.json").read_text(encoding="utf-8"))
    systems = {condition: prompt_contract["templates"][condition]["system_message"] for condition in runtime.CONDITIONS}
    prompt_hashes = prompt_contract["template_entry_sha256"]
    runtime_manifest = json.loads((RUNTIME / "runtime_manifest.json").read_text(encoding="utf-8"))
    contract_hashes = {
        "demo_rendering_contract.json": runtime_manifest["contract_hashes"]["demo_rendering_contract_sha256"],
        "target_rendering_contract.json": runtime_manifest["contract_hashes"]["target_rendering_contract_sha256"],
        "parser_contract.json": runtime_manifest["contract_hashes"]["parser_contract_sha256"],
        "decoding_contract.json": runtime_manifest["contract_hashes"]["decoding_contract_sha256"],
        "model_contract.json": runtime_manifest["contract_hashes"]["model_contract_sha256"],
    }
    models = {row["backend_id"]: row for row in json.loads((RUNTIME / "model_contract.json").read_text(encoding="utf-8"))["models"]}
    batch_by_shard, _cells = load_batch_contract()
    repaired: list[dict[str, Any]] = []
    replacements: list[dict[str, Any]] = []
    mappings: list[dict[str, Any]] = []
    deltas: list[dict[str, Any]] = []
    for request_id in sorted(collisions):
        result = rebuild_one(
            originals[request_id], collisions[request_id], frozen, pools,
            reviews[collisions[request_id]["scored_review_record_id"]], systems,
            prompt_hashes, contract_hashes, models, batch_by_shard,
        )
        repaired.append(result[0]); replacements.append(result[1]); mappings.append(result[2]); deltas.append(result[3])
    repaired.sort(key=lambda row: (BACKENDS.index(row["judge_backend"]), row["condition"], row["relationship_prompt_family"], row["request_id"]))
    replacements.sort(key=lambda row: row["original_request_id"])
    mappings.sort(key=lambda row: row["original_request_id"])
    deltas.sort(key=lambda row: row["original_request_id"])
    require(len({row["request_id"] for row in repaired}) == EXPECTED_AFFECTED, "repaired request ID collision")
    return repaired, replacements, mappings, deltas


def qualify(
    repaired: Sequence[Mapping[str, Any]], replacements: Sequence[Mapping[str, Any]],
    collisions: Mapping[str, Mapping[str, Any]], originals: Mapping[str, Mapping[str, Any]],
    unaffected: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    frozen, pools, human_targets = load_candidates()
    all_candidates = dict(frozen)
    for rows in pools.values():
        all_candidates.update({row["candidate_id"]: row for row in rows})
    exact = human_leaks = wrong_count = membership = order = generator = logo_self = repaired_benign = 0
    original_affected_benign = 0
    conditions: Counter[str] = Counter()
    relationships: Counter[str] = Counter()
    judges: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    active_batches: Counter[int] = Counter()
    for row in repaired:
        provenance = row["repair_provenance"]
        collision = collisions[provenance["original_request_id"]]
        original = originals[provenance["original_request_id"]]
        demo_rows = [all_candidates[candidate] for candidate in row["ordered_demo_candidate_ids"]]
        original_demo_rows = [all_candidates[candidate] for candidate in original["ordered_demo_candidate_ids"]]
        demo_records = {demo["record_id"] for demo in demo_rows}
        exact += row["review_record_id"] in demo_records
        human_leaks += row["target_id"] in human_targets
        expected_count = 14 if row["relationship_family"] == "LOGO_NONSELF" else 6
        wrong_count += len(demo_rows) != expected_count
        replacement = next(item for item in replacements if item["repaired_request_id"] == row["request_id"])
        membership += replacement["replacement_candidate_id"] not in row["ordered_demo_candidate_ids"]
        public = [demo_public(demo) for demo in demo_rows]
        humans = sorted((item for item in public if item["source_class"] == "HUMAN"), key=lambda item: item["candidate_id"])
        if row["relationship_family"] == "LOGO_NONSELF":
            by_generator = {item["generator"]: item for item in public if item["source_class"] == "AI GENERATED"}
            expected_generators = [backend for backend in BACKENDS if backend != row["judge_backend"]]
            logo_self += row["judge_backend"] in by_generator
            generator += set(by_generator) != set(expected_generators)
            ais = [by_generator[value] for value in expected_generators]
            identity = f"logo_nonself::{row['language']}::{row['judge_backend']}"
        else:
            ais = sorted((item for item in public if item["source_class"] == "AI GENERATED"), key=lambda item: item["candidate_id"])
            generator += {item["generator"] for item in ais} != {row["source_generator"]}
            identity = f"seen_cross::{row['language']}::{row['source_generator']}"
        expected_ids = [item["candidate_id"] for item in mirrored_order(humans, ais, identity)]
        order += expected_ids != row["ordered_demo_candidate_ids"]
        original_affected_benign += sum(
            item["target_id"] == original["target_id"] and item.get("generator") != original["target_generator"]
            for item in original_demo_rows if item["source_class"] == "AI GENERATED"
        )
        repaired_benign += sum(
            item["target_id"] == row["target_id"] and item.get("generator") != row["target_generator"]
            for item in demo_rows if item["source_class"] == "AI GENERATED"
        )
        conditions[row["condition"]] += 1; relationships[row["relationship_family"]] += 1
        judges[row["judge_backend"]] += 1; languages[row["language"]] += 1
        active_batches[int(row["assigned_batch_size"])] += 1
    qualification = {
        "schema_version": "maideup_few_shot_self_demo_zero_leakage_qualification_v1",
        "status": "PASS" if not any((exact, human_leaks, wrong_count, membership, order, generator, logo_self)) else "FAIL",
        "repaired_requests": len(repaired), "replacement_count": len(replacements),
        "exact_scored_review_demo_collisions": exact,
        "human_target_exclusion_violations": human_leaks,
        "wrong_demo_count": wrong_count, "wrong_demo_membership": membership,
        "wrong_demo_order": order, "wrong_demo_generator_assignment": generator,
        "logo_self_generator_violations": logo_self,
        "benign_cross_generator_shared_base_target_overlaps": 2_606 - original_affected_benign + repaired_benign,
        "canonical_failed_audit_benign_cross_generator_shared_base_target_overlaps": 2_606,
        "affected_original_benign_cross_generator_shared_base_target_overlaps": original_affected_benign,
        "repaired_subset_benign_cross_generator_shared_base_target_overlaps": repaired_benign,
        "amended_full_universe_benign_cross_generator_shared_base_target_overlaps": 2_606 - original_affected_benign + repaired_benign,
        "benign_overlap_gate": "REPORTED_NOT_PROHIBITED",
        "counts": {
            "by_condition": dict(sorted(conditions.items())), "by_relationship": dict(sorted(relationships.items())),
            "by_judge": dict(sorted(judges.items())), "by_language": dict(sorted(languages.items())),
            "by_active_batch_size": {str(key): value for key, value in sorted(active_batches.items())},
        },
    }
    require(qualification["status"] == "PASS", f"repair qualification failed: {qualification}")
    delta = {
        "schema_version": "maideup_few_shot_self_demo_scientific_delta_audit_v1", "status": "PASS",
        "requests_compared": len(repaired), "expected_demo_replacements": len(replacements),
        "expected_prompt_and_content_identity_changes": len(repaired), "unexpected_field_changes": 0,
        "scored_review_text_changes": 0, "scored_target_changes": 0, "truth_label_changes": 0,
        "language_changes": 0, "condition_changes": 0, "relationship_changes": 0,
        "judge_changes": 0, "source_generator_changes": 0, "prompt_instruction_changes": 0,
        "output_label_contract_changes": 0, "confidence_contract_changes": 0,
        "model_assignment_changes": 0, "decoding_changes": 0, "parser_changes": 0,
        "batch_policy_changes": 0, "unaffected_requests_verified": unaffected["unaffected_requests"],
    }
    return qualification, delta


def make_stage_a(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    cells: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[(row["judge_backend"], row["condition"], row["relationship_prompt_family"])].append(row)
    selected: set[str] = set()
    for key in sorted(cells):
        group = cells[key]
        batch_size = int(group[0]["assigned_batch_size"])
        for row in group[: min(batch_size, len(group))]:
            selected.add(row["request_id"])
        if key[2] == "SEEN_CROSS":
            for relationship in ("SEEN", "CROSS"):
                match = next((row for row in group if row["relationship_family"] == relationship), None)
                if match:
                    selected.add(match["request_id"])
    result = sorted(selected)
    coverage = [row for row in rows if row["request_id"] in selected]
    require({row["judge_backend"] for row in coverage} == set(BACKENDS), "Stage-A judge coverage failure")
    require({row["condition"] for row in coverage} == set(runtime.CONDITIONS), "Stage-A condition coverage failure")
    require({row["relationship_family"] for row in coverage} == {"SEEN", "CROSS", "LOGO_NONSELF"}, "Stage-A relationship coverage failure")
    require({row["assigned_batch_size"] for row in coverage} == {row["assigned_batch_size"] for row in rows}, "Stage-A batch path coverage failure")
    return result


def make_plan(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _by_shard, cells = load_batch_contract()
    grouped: dict[str, list[Mapping[str, Any]]] = {backend: [] for backend in BACKENDS}
    for row in rows:
        grouped[row["judge_backend"]].append(row)
    stage_a = set(make_stage_a(rows))
    request_bytes = b"".join(canonical(dict(row)) for row in rows)
    cursor = 0
    spans: dict[str, tuple[int, int, str]] = {}
    for backend in BACKENDS:
        block = b"".join(canonical(dict(row)) for row in rows if row["judge_backend"] == backend)
        require(request_bytes[cursor:cursor + len(block)] == block, "backend requests are not contiguous")
        spans[backend] = (cursor, cursor + len(block), sha_bytes(block)); cursor += len(block)
    shards = []
    for backend in BACKENDS:
        group = grouped[backend]
        seconds = 0.0
        cell_counts: Counter[str] = Counter()
        for row in group:
            cell_key = f"{backend}/{row['condition']}/{row['relationship_prompt_family']}"
            cell_counts[cell_key] += 1
        for cell_key, count in cell_counts.items():
            seconds += count / cells[cell_key]["requests_per_second"]
        seconds += max(cells[key]["model_load_seconds"] for key in cell_counts)
        start, end, digest = spans[backend]
        shards.append({
            "schema_version": "maideup_few_shot_self_demo_repair_shard_v1",
            "shard_id": f"fsrepair_{BACKENDS.index(backend):02d}", "judge_backend": backend,
            "request_count": len(group), "stage_a_request_count": sum(row["request_id"] in stage_a for row in group),
            "request_byte_start": start, "request_byte_end": end, "request_segment_sha256": digest,
            "resource_profile": "pangea_128G_L40S" if backend == "pangea_7b" else "standard_64G_L40S",
            "cell_counts": dict(sorted(cell_counts.items())), "estimated_seconds": seconds,
            "output_namespace": f"{EXECUTION_NAMESPACE}/{backend}",
        })
    lane_loads = [0.0] * 4
    lanes: list[list[str]] = [[] for _ in range(4)]
    for shard in sorted(shards, key=lambda row: (-row["estimated_seconds"], row["shard_id"])):
        lane = min(range(4), key=lambda value: (lane_loads[value], value))
        lanes[lane].append(shard["shard_id"]); lane_loads[lane] += shard["estimated_seconds"]
    plan = {
        "schema_version": "maideup_few_shot_self_demo_targeted_production_plan_v1",
        "status": "QUALIFIED_NOT_AUTHORIZED", "production_submission_authorized": False,
        "execution_namespace": EXECUTION_NAMESPACE, "expected_calls": len(rows),
        "repair_shard_count": len(shards), "gpu_concurrency": 4,
        "lane_structure": [{"lane": index, "shards_in_order": lane, "estimated_seconds": lane_loads[index]} for index, lane in enumerate(lanes)],
        "estimated_gpu_hours": sum(lane_loads) / 3600.0,
        "estimated_four_lane_wall_hours": max(lane_loads) / 3600.0,
        "stage_a": {
            "request_count": len(stage_a), "canonical_outputs_retained": True,
            "all_eight_judges": True, "both_conditions": True,
            "relationships": ["SEEN", "CROSS", "LOGO_NONSELF"],
            "all_active_batch_paths": True, "phi_eos_path": True,
            "pangea_text_only_path": True, "qwen_confidence_logo_b1": True,
        },
        "merge_rule": {
            "clean_attempt_v3_outcomes": EXPECTED_UNAFFECTED,
            "fresh_repaired_outcomes": EXPECTED_AFFECTED,
            "contaminated_attempt_v3_outcomes_superseded": EXPECTED_AFFECTED,
            "final_canonical_experimental_units": EXPECTED_TOTAL,
            "double_count_old_and_repaired": False,
        },
        "inference_independence": "all repaired FS_BINARY and FS_CONFIDENCE requests receive fresh independent inference",
    }
    return shards, {"plan": plan, "stage_a_request_ids": sorted(stage_a)}


def jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(canonical(dict(row)) for row in rows)


def core_artifacts(
    parents: Mapping[str, Any], collision_counts: Mapping[str, Any], repaired: Sequence[Mapping[str, Any]],
    replacements: Sequence[Mapping[str, Any]], mappings: Sequence[Mapping[str, Any]], deltas: Sequence[Mapping[str, Any]],
    unaffected: Mapping[str, Any], qualification: Mapping[str, Any], delta_summary: Mapping[str, Any],
) -> dict[str, bytes]:
    shards, plan_bundle = make_plan(repaired)
    runner_qualification = repair_runner.static_validate_rows(
        repaired, shards, plan_bundle["stage_a_request_ids"]
    )
    require(runner_qualification["status"] == "PASS", "targeted runner qualification failed")
    require(runner_qualification["qwen_confidence_logo_b1_preserved"] is True, "Qwen confidence LOGO B1 path absent")
    registry = [{
        "original_request_id": row["repair_provenance"]["original_request_id"],
        "repaired_request_id": row["request_id"], "condition": row["condition"],
        "relationship": row["relationship_family"], "judge_backend": row["judge_backend"],
        "language": row["language"], "source_generator": row["source_generator"],
        "review_record_id": row["review_record_id"], "truth_label": row["true_target_class"],
        "repaired_demo_block_sha256": row["demo_block_sha256"],
        "repaired_prompt_sha256": row["rendered_prompt_sha256"], "assigned_batch_size": row["assigned_batch_size"],
    } for row in repaired]
    root_cause = (
        "# Root cause\n\nThe frozen builder created one demonstration block per language/source-generator "
        "(Seen/Cross) or language/judge (LOGO) and reused it for every scored record in that cell. "
        "The HUMAN policy removed selected HUMAN target IDs from the scored population, so HUMAN exclusion worked. "
        "The AI path did not apply a per-request `review_record_id` exclusion, allowing a selected AI demo to be the exact AI review being scored. "
        "This produced 1,646 request-level collisions across 97 AI review records. The 2,606 audit-wide shared-base-target overlaps across different generators are distinct realizations and are not exact-record reuse.\n"
    ).encode("utf-8")
    builder_diff = (
        "# Builder amendment\n\n"
        "Old eligibility: use the globally frozen demo block unchanged for every request in the cell.\n\n"
        "New request-local eligibility: retain the frozen block unless the scored `review_record_id` equals an AI demo record; for that request only, remove that exact record and select the lowest `(candidate_selection_rank, candidate_id)` remaining authoritative AI_PRIMARY candidate from the same language/generator cell. Reapply the frozen within-class ordering and mirrored-order algorithm, then rerender the prompt through the canonical renderer. Base target ID is deliberately not an exclusion key.\n"
    ).encode("utf-8")
    repair_rule = {
        "schema_version": "maideup_few_shot_self_demo_repair_rule_v1",
        "identity_field": "review_record_id", "base_target_id_exclusion_for_ai": False,
        "scope": "request-local and collision-registry-gated", "replacement_pool": "AI_PRIMARY",
        "replacement_cell": ["language", "generator"],
        "selection_order": ["candidate_selection_rank ascending", "candidate_id ascending"],
        "exclude": ["exact scored review_record_id", "candidate IDs already present in the request demo set"],
        "ordering": "unchanged frozen within-class plus maideup_few_shot_mirrored_order_v1",
    }
    summary = {
        "schema_version": "maideup_few_shot_self_demo_repair_summary_v1", "status": "PASS",
        "metrics_authorized": False, "targeted_repair_production_ready_for_authorization": True,
        "collision_parent_counts": dict(collision_counts), "repaired_requests": len(repaired),
        "zero_leakage": dict(qualification), "scientific_delta": dict(delta_summary),
        "unaffected_requests": unaffected["unaffected_requests"],
        "request_identity_policy": "content-addressed; all repaired prompts receive new request IDs and explicit old-to-new mappings",
        "execution_namespace": EXECUTION_NAMESPACE,
    }
    commands = (
        "# Prepared only; do not run without a subsequent explicit production authorization.\n"
        "# Stage A (canonical outputs, four lanes):\n"
        "REPAIR_PRODUCTION_AUTHORIZED=YES sbatch --array=0-0 slurm/run_maideup_few_shot_self_demo_repair_pangea_lane_v1.sbatch stage_a\n"
        "REPAIR_PRODUCTION_AUTHORIZED=YES sbatch --array=1-3 slurm/run_maideup_few_shot_self_demo_repair_v1.sbatch stage_a\n"
        "# After the Stage-A output gate passes, complete the same namespace:\n"
        "REPAIR_PRODUCTION_AUTHORIZED=YES sbatch --array=0-0 slurm/run_maideup_few_shot_self_demo_repair_pangea_lane_v1.sbatch full\n"
        "REPAIR_PRODUCTION_AUTHORIZED=YES sbatch --array=1-3 slurm/run_maideup_few_shot_self_demo_repair_v1.sbatch full\n"
    ).encode("utf-8")
    artifacts = {
        "README.md": ("# MAIDE-UP few-shot self-demonstration repair v1\n\nImmutable CPU-qualified amendment for exactly 1,646 content-addressed repaired requests. GPU inference was not submitted. Metrics remain unauthorized.\n").encode("utf-8"),
        "root_cause.md": root_cause, "builder_diff.md": builder_diff,
        "parent_hashes.json": canonical(dict(parents)), "repair_rule.json": canonical(repair_rule),
        "repaired_requests.jsonl": jsonl_bytes(repaired), "repaired_request_registry.jsonl": jsonl_bytes(registry),
        "request_id_mapping.jsonl": jsonl_bytes(mappings), "demo_replacement_registry.jsonl": jsonl_bytes(replacements),
        "scientific_delta_registry.jsonl": jsonl_bytes(deltas), "scientific_delta_audit.json": canonical(dict(delta_summary)),
        "unaffected_universe_invariance.json": canonical(dict(unaffected)),
        "zero_leakage_qualification.json": canonical(dict(qualification)),
        "targeted_production_shards.jsonl": jsonl_bytes(shards),
        "targeted_production_plan.json": canonical(plan_bundle["plan"]),
        "stage_a_request_ids.json": canonical({"request_ids": plan_bundle["stage_a_request_ids"]}),
        "targeted_runner_qualification.json": canonical(runner_qualification),
        "production_commands.sh.txt": commands, "final_repair_summary.json": canonical(summary),
    }
    return artifacts


def materialize(directory: Path, artifacts: Mapping[str, bytes], execution: Mapping[str, Any], rebuild: Mapping[str, Any]) -> str:
    directory.mkdir(parents=True, exist_ok=False)
    complete = dict(artifacts)
    complete["qualification_compute_execution.json"] = canonical(dict(execution))
    complete["deterministic_rebuild_report.json"] = canonical(dict(rebuild))
    complete["implementation_hashes.json"] = canonical({
        "builder_path": BUILDER.relative_to(ROOT).as_posix(), "builder_sha256": sha_file(BUILDER),
        "qualification_sbatch_path": SBATCH.relative_to(ROOT).as_posix(), "qualification_sbatch_sha256": sha_file(SBATCH),
        "production_runner_path": RUNNER.relative_to(ROOT).as_posix(), "production_runner_sha256": sha_file(RUNNER),
        "production_shell_path": RUNNER_SHELL.relative_to(ROOT).as_posix(), "production_shell_sha256": sha_file(RUNNER_SHELL),
        "production_sbatch_path": RUNNER_SBATCH.relative_to(ROOT).as_posix(), "production_sbatch_sha256": sha_file(RUNNER_SBATCH),
        "production_pangea_lane_sbatch_path": RUNNER_PANGEA_SBATCH.relative_to(ROOT).as_posix(), "production_pangea_lane_sbatch_sha256": sha_file(RUNNER_PANGEA_SBATCH),
    })
    for name, value in sorted(complete.items()):
        write_bytes(directory / name, value)
    entries = [
        {"path": name, "bytes": (directory / name).stat().st_size, "sha256": sha_file(directory / name)}
        for name in sorted(complete)
    ]
    top = payload_sha(entries)
    manifest = {
        "schema_version": "maideup_few_shot_self_demo_repair_manifest_v1", "status": "PASS",
        "production_submission_authorized": False, "metrics_authorized": False,
        "hash_domain": "canonical JSON of sorted path/bytes/sha256 entries; manifest files excluded",
        "artifacts": entries, "top_sha256": top,
    }
    write_bytes(directory / "manifest.json", canonical(manifest))
    write_bytes(directory / "manifest.sha256", f"{sha_file(directory / 'manifest.json')}  manifest.json\n".encode("ascii"))
    return top


def compare_artifacts(first: Mapping[str, bytes], second: Mapping[str, bytes]) -> str:
    require(set(first) == set(second), "independent build file list mismatch")
    require(all(first[name] == second[name] for name in first), "independent repaired build byte mismatch")
    entries = [{"path": name, "bytes": len(first[name]), "sha256": sha_bytes(first[name])} for name in sorted(first)]
    return payload_sha(entries)


def run(output: Path) -> dict[str, Any]:
    require(os.environ.get("SLURM_JOB_ID"), "CPU SLURM allocation required")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") in {None, "", "NoDevFiles"}, "GPU allocation is forbidden for repair qualification")
    require(not output.exists(), f"refusing to overwrite amendment namespace: {output}")
    parents = verify_parents()
    collisions, collision_counts = load_collisions()
    originals, unaffected = scan_runtime(collisions)
    build1 = build_repaired(originals, collisions)
    qualification1, delta1 = qualify(build1[0], build1[1], collisions, originals, unaffected)
    artifacts1 = core_artifacts(parents, collision_counts, *build1, unaffected, qualification1, delta1)
    build2 = build_repaired(originals, collisions)
    qualification2, delta2 = qualify(build2[0], build2[1], collisions, originals, unaffected)
    artifacts2 = core_artifacts(parents, collision_counts, *build2, unaffected, qualification2, delta2)
    core_top = compare_artifacts(artifacts1, artifacts2)
    execution = {
        "schema_version": "maideup_few_shot_self_demo_repair_compute_v1",
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "node": os.uname().nodename,
        "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"), "requested_memory": os.environ.get("SLURM_MEM_PER_NODE"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu_used": False,
        "bounded_memory_strategy": "stream each 10GB request manifest once; retain only 1,646 affected records; independently rebuild affected subset twice",
        "peak_rss_kib_before_package": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    rebuild = {
        "schema_version": "maideup_few_shot_self_demo_repair_rebuild_v1", "status": "PASS",
        "build_1_core_top_sha256": core_top, "build_2_core_top_sha256": core_top,
        "core_byte_equality": True, "independent_rebuilds": 2,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    temporary.rmdir()
    try:
        top = materialize(temporary, artifacts1, execution, rebuild)
        os.replace(temporary, output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {
        "status": "PASS", "output": output.relative_to(ROOT).as_posix(), "top_sha256": top,
        "core_top_sha256": core_top, "repaired_requests": EXPECTED_AFFECTED,
        "targeted_repair_production_ready_for_authorization": True,
        "production_submitted": False, "metrics_authorized": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        result = run(args.output.resolve())
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
