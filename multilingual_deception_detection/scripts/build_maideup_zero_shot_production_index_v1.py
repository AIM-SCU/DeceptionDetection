#!/usr/bin/env python3
"""Build the compact 86,391-review index and 128 deterministic shard manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from maideup_llm_judge_protocol_v1 import (
    BACKENDS,
    ZERO_SHOT_CONDITIONS,
    CallIdentity,
    canonical_json_bytes,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/judge/maideup_llm_judge_zero_shot_production_v1/production_protocol_v1.json"
DEFAULT_OUTPUT = ROOT / "data/manifests/maideup_llm_judge_zero_shot_production_v1"
V2_ROOT = ROOT / "configs/judge/maideup_llm_judge_serialization_v2"


class ProductionIndexError(ValueError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise ProductionIndexError(message)


def jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                require(type(row) is dict, f"non-object row: {path}:{line_number}")
                yield row


def write_exclusive(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def verify_frozen(config: Mapping[str, Any]) -> None:
    for record in config["frozen_inputs"].values():
        if isinstance(record, dict) and "path" in record:
            require(sha256_file(ROOT / record["path"]) == record["sha256"], f"frozen input mismatch: {record['path']}")
    expected_v2 = {
        "serialization_contract_sha256": V2_ROOT / "serialization_contract_v2.json",
        "parser_contract_sha256": V2_ROOT / "parser_contract_v2.json",
        "protocol_sha256": V2_ROOT / "protocol_v2.json",
        "parser_implementation_sha256": ROOT / "scripts/maideup_llm_judge_serialization_v2.py",
        "bundle_manifest_sha256": V2_ROOT / "bundle_manifest_v2.json",
    }
    for key, path in expected_v2.items():
        require(sha256_file(path) == config["serialization_v2"][key], f"v2 mismatch: {key}")
    prompts = json.loads((ROOT / config["frozen_inputs"]["prompt_registry"]["path"]).read_text())["prompts"]
    for condition in ZERO_SHOT_CONDITIONS:
        expected = config["frozen_inputs"][f"{condition}_prompt_sha256"]
        require(prompts[condition]["raw_sha256"] == expected, f"prompt registry mismatch: {condition}")
        require(sha256_file(ROOT / prompts[condition]["path"]) == expected, f"prompt bytes mismatch: {condition}")
    live = json.loads((ROOT / config["qualification"]["live_aggregate_path"]).read_text())
    require(sha256_file(ROOT / config["qualification"]["live_aggregate_path"]) == config["qualification"]["live_aggregate_sha256"], "live qualification hash mismatch")
    require(live.get("verdict") == "PASS" and live.get("expected") == 80 and live.get("v2_valid") == 80 and live.get("v2_invalid") == 0, "live qualification is not authoritative PASS")


def load_context(config: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str]:
    registry = json.loads((ROOT / config["frozen_inputs"]["judge_registry"]["path"]).read_text())
    prompts = json.loads((ROOT / config["frozen_inputs"]["prompt_registry"]["path"]).read_text())["prompts"]
    models = {
        row["backend_id"]: {
            **row,
            "_judge_registry_entry_sha256": hashlib.sha256(canonical_json_bytes(row)).hexdigest(),
        }
        for row in registry["models"]
    }
    require(tuple(models) == BACKENDS, "judge registry order/backend universe mismatch")
    return models, prompts, config["frozen_inputs"]["decoding_contract"]["sha256"]


def call_record(
    review: Mapping[str, Any], backend: str, condition: str,
    models: Mapping[str, Any], prompts: Mapping[str, Any], decoding_sha256: str,
) -> dict[str, Any]:
    model = models[backend]
    prompt = prompts[condition]
    identity = CallIdentity(
        condition=condition,
        review_record_id=review["review_record_id"],
        review_text_sha256=review["review_text_sha256"],
        judge_backend=backend,
        judge_registry_entry_sha256=model["_judge_registry_entry_sha256"],
        model_fingerprint_sha256=model["model_fingerprint_sha256"],
        repository_revision=model.get("repository_revision"),
        prompt_sha256=prompt["raw_sha256"],
        demonstration_set_sha256=None,
        demonstration_order_sha256=None,
        tokenizer_config_sha256=model["tokenizer_config_sha256"],
        chat_template_sha256=model["chat_template_value_sha256"],
        chat_template_interface=model["chat_template_interface"],
        decoding_sha256=decoding_sha256,
        output_schema_sha256=prompt["expected_response_schema_sha256"],
    )
    return {"call_id": identity.call_id, **identity.validated_payload()}


def shard_for_call(call_id: str, shard_count: int) -> int:
    require(call_id.startswith("call_") and len(call_id) == 69, "malformed scientific call ID")
    return int(call_id[5:], 16) % shard_count


def _review_row(source: Mapping[str, Any], source_line_number: int) -> dict[str, Any]:
    return {
        "schema_version": "maideup_zero_shot_production_review_index_row_v1",
        "review_record_id": source["record_id"],
        "target_id": source["target_id"],
        "language": source["language"],
        "original_split": source["original_split"],
        "source_label": "HUMAN" if source["detector_label"] == "HUMAN" else "AI GENERATED",
        "source_generator_backend": source["backend"],
        "review_text_sha256": source["rendered_review_sha256"],
        "source_line_number": source_line_number,
    }


def build(output: Path) -> dict[str, Any]:
    require(not output.exists(), f"production index namespace already exists: {output}")
    config = json.loads(CONFIG.read_text())
    verify_frozen(config)
    models, prompts, decoding_hash = load_context(config)
    shard_count = config["execution"]["shard_count_per_backend_condition"]
    population_path = ROOT / config["frozen_inputs"]["primary_population"]["path"]
    source_path = ROOT / config["frozen_inputs"]["review_source"]["path"]
    population = {row["target_id"]: row for row in jsonl(population_path)}
    require(len(population) == 9599, "primary target count mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        review_path = stage / "canonical_review_index_v1.jsonl"
        shard_counts = Counter()
        shard_digests = {(c, b, s): hashlib.sha256() for c in ZERO_SHOT_CONDITIONS for b in BACKENDS for s in range(shard_count)}
        universe_digest = hashlib.sha256()
        condition_counts = Counter()
        backend_condition_counts = Counter()
        review_counts = Counter()
        review_ids: set[str] = set()
        database_path = stage / ".call_uniqueness.sqlite3"
        database = sqlite3.connect(database_path)
        database.execute("PRAGMA journal_mode=OFF")
        database.execute("PRAGMA synchronous=OFF")
        database.execute("CREATE TABLE calls (call_id TEXT PRIMARY KEY)")
        pending_call_ids: list[tuple[str]] = []
        with review_path.open("xb") as review_stream:
            for line_number, source in enumerate(jsonl(source_path), 1):
                target = population.get(source["target_id"])
                if target is None:
                    continue
                expected_id = target["human_record_identity"] if source["backend"] is None else target["generated_record_identities"].get(source["backend"])
                require(source["record_id"] == expected_id, f"source identity mismatch: {source['record_id']}")
                require(source.get("matched_core_eligibility") is True, f"ineligible source row: {source['record_id']}")
                review = _review_row(source, line_number)
                require(review["review_record_id"] not in review_ids, "duplicate review identity")
                review_ids.add(review["review_record_id"])
                review_stream.write(canonical_json_bytes(review))
                review_counts[review["source_label"]] += 1
                for backend in BACKENDS:
                    for condition in ZERO_SHOT_CONDITIONS:
                        call = call_record(review, backend, condition, models, prompts, decoding_hash)
                        pending_call_ids.append((call["call_id"],))
                        if len(pending_call_ids) == 10_000:
                            try:
                                database.executemany("INSERT INTO calls VALUES (?)", pending_call_ids)
                            except sqlite3.IntegrityError as exc:
                                raise ProductionIndexError("duplicate scientific call ID") from exc
                            pending_call_ids.clear()
                        encoded = f"{call['call_id']}\n".encode()
                        universe_digest.update(encoded)
                        shard = shard_for_call(call["call_id"], shard_count)
                        shard_digests[(condition, backend, shard)].update(encoded)
                        shard_counts[(condition, backend, shard)] += 1
                        condition_counts[condition] += 1
                        backend_condition_counts[(backend, condition)] += 1
            review_stream.flush()
            os.fsync(review_stream.fileno())
        if pending_call_ids:
            try:
                database.executemany("INSERT INTO calls VALUES (?)", pending_call_ids)
            except sqlite3.IntegrityError as exc:
                raise ProductionIndexError("duplicate scientific call ID") from exc
        database.commit()
        unique_calls = database.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
        database.close()
        database_path.unlink()
        require(len(review_ids) == 86391, "canonical review count mismatch")
        require(review_counts == Counter({"HUMAN": 9599, "AI GENERATED": 76792}), "review population structure mismatch")
        require(unique_calls == 1382256, "canonical call uniqueness/count mismatch")
        require(condition_counts == Counter({condition: 691128 for condition in ZERO_SHOT_CONDITIONS}), "per-condition count mismatch")
        require(all(backend_condition_counts[(backend, condition)] == 86391 for backend in BACKENDS for condition in ZERO_SHOT_CONDITIONS), "per-backend/condition count mismatch")
        shard_records = []
        for condition in ZERO_SHOT_CONDITIONS:
            for backend in BACKENDS:
                for shard in range(shard_count):
                    relative = Path("shards") / condition / backend / f"shard_{shard:02d}.json"
                    record = {
                        "schema_version": "maideup_zero_shot_production_shard_manifest_v1",
                        "condition": condition,
                        "backend": backend,
                        "shard_id": shard,
                        "shard_count": shard_count,
                        "assignment": "int(scientific_call_id_sha256,16) modulo 8",
                        "expected_call_count": shard_counts[(condition, backend, shard)],
                        "ordered_call_ids_sha256": shard_digests[(condition, backend, shard)].hexdigest(),
                    }
                    path = stage / relative
                    write_exclusive(path, canonical_json_bytes(record))
                    shard_records.append({"path": relative.as_posix(), "sha256": sha256_file(path), **record})
        manifest = {
            "schema_version": "maideup_zero_shot_production_index_manifest_v1",
            "status": "IMMUTABLE_CANONICAL_INDEX",
            "protocol_sha256": sha256_file(CONFIG),
            "review_index": {"path": "canonical_review_index_v1.jsonl", "sha256": sha256_file(review_path), "rows": len(review_ids)},
            "source_population_sha256": config["frozen_inputs"]["primary_population"]["sha256"],
            "source_review_artifact_sha256": config["frozen_inputs"]["review_source"]["sha256"],
            "call_universe": {"total": unique_calls, "per_condition": dict(condition_counts), "per_backend_condition": {f"{b}::{c}": backend_condition_counts[(b, c)] for b in BACKENDS for c in ZERO_SHOT_CONDITIONS}, "ordered_call_ids_sha256": universe_digest.hexdigest()},
            "review_structure": {"targets": len(population), "reviews": len(review_ids), "by_source_label": dict(review_counts)},
            "sharding": {"shard_count_per_backend_condition": shard_count, "total_shards": len(shard_records), "minimum_calls": min(shard_counts.values()), "maximum_calls": max(shard_counts.values()), "shards": shard_records},
            "messages_materialized": False,
            "performance_metrics_computed": False,
        }
        manifest_path = stage / "production_index_manifest_v1.json"
        write_exclusive(manifest_path, canonical_json_bytes(manifest))
        write_exclusive(stage / "production_index_manifest_v1.sha256", f"{sha256_file(manifest_path)}  {manifest_path.name}\n".encode())
        os.replace(stage, output)
        return manifest
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def validate(output: Path) -> dict[str, Any]:
    config = json.loads(CONFIG.read_text())
    verify_frozen(config)
    manifest_path = output / "production_index_manifest_v1.json"
    manifest = json.loads(manifest_path.read_text())
    require((output / "production_index_manifest_v1.sha256").read_text().split() == [sha256_file(manifest_path), manifest_path.name], "index manifest sidecar mismatch")
    require(manifest["protocol_sha256"] == sha256_file(CONFIG), "production protocol/index mismatch")
    require(manifest["review_index"]["rows"] == 86391 and sha256_file(output / manifest["review_index"]["path"]) == manifest["review_index"]["sha256"], "review index mismatch")
    require(manifest["call_universe"]["total"] == 1382256, "total call count mismatch")
    require(manifest["call_universe"]["per_condition"] == {condition: 691128 for condition in ZERO_SHOT_CONDITIONS}, "condition counts mismatch")
    require(len(manifest["sharding"]["shards"]) == 128, "shard count mismatch")
    for record in manifest["sharding"]["shards"]:
        require(sha256_file(output / record["path"]) == record["sha256"], f"shard manifest mismatch: {record['path']}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    try:
        report = validate(args.output) if args.validate_only else build(args.output)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps({"verdict": "PASS", "review_rows": report["review_index"]["rows"], "calls": report["call_universe"]["total"], "shards": report["sharding"]["total_shards"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
