#!/usr/bin/env python3
"""Run the qualified MAIDE-UP targeted self-demo repair requests.

The module also exposes a CPU-only deep final-write validation used by the
repair builder.  GPU execution remains gated by an explicit --execute flag and
the surrounding SLURM wrapper authorization environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import run_maideup_few_shot_production_v1_1 as production_v11
import run_maideup_few_shot_production_v1_2 as production_v12
from run_maideup_few_shot_qualification_canary_v1 import sha256_file


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/maideup_llm_judge_final_v1"
PACKAGE = BASE / "few_shot_self_demo_repair_v1"
RUNTIME = BASE / "few_shot_runtime_bundle_v1"
DEFAULT_OUTPUT = BASE / "few_shot_production_v1_2/self_demo_repair_v1"
EXECUTION_NAMESPACE = "few_shot_production_v1_2/self_demo_repair_v1"


class TargetedRepairRunError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise TargetedRepairRunError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def iter_jsonl_bytes(payload: bytes) -> Iterable[dict[str, Any]]:
    for line in payload.splitlines():
        if line.strip():
            value = json.loads(line)
            require(type(value) is dict, "non-object request row")
            yield value


def load_package() -> dict[str, Any]:
    manifest_path = PACKAGE / "manifest.json"
    sidecar = (PACKAGE / "manifest.sha256").read_text(encoding="utf-8").split()[0]
    require(sha256_file(manifest_path) == sidecar, "repair manifest sidecar mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest["status"] == "PASS", "repair qualification is not PASS")
    require(manifest["production_submission_authorized"] is False, "package must not self-authorize production")
    entries = []
    for record in manifest["artifacts"]:
        path = PACKAGE / record["path"]
        require(path.stat().st_size == record["bytes"], f"repair artifact byte mismatch: {record['path']}")
        require(sha256_file(path) == record["sha256"], f"repair artifact hash mismatch: {record['path']}")
        entries.append(record)
    require(hashlib.sha256(canonical(entries)).hexdigest() == manifest["top_sha256"], "repair top hash mismatch")
    implementation = json.loads((PACKAGE / "implementation_hashes.json").read_text(encoding="utf-8"))
    require(implementation["production_runner_sha256"] == sha256_file(Path(__file__)), "production runner differs from qualified implementation")
    plan = json.loads((PACKAGE / "targeted_production_plan.json").read_text(encoding="utf-8"))
    require(plan["status"] == "QUALIFIED_NOT_AUTHORIZED" and plan["expected_calls"] == 1_646, "targeted plan mismatch")
    return manifest


def load_shards() -> dict[str, dict[str, Any]]:
    rows = []
    with (PACKAGE / "targeted_production_shards.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    result = {row["shard_id"]: row for row in rows}
    require(len(rows) == len(result) == 8, "targeted shard manifest mismatch")
    return result


def load_calls(shard: Mapping[str, Any], scope: str) -> list[dict[str, Any]]:
    path = PACKAGE / "repaired_requests.jsonl"
    with path.open("rb") as stream:
        stream.seek(int(shard["request_byte_start"]))
        payload = stream.read(int(shard["request_byte_end"]) - int(shard["request_byte_start"]))
    require(hashlib.sha256(payload).hexdigest() == shard["request_segment_sha256"], "targeted request segment hash mismatch")
    rows = list(iter_jsonl_bytes(payload))
    require(len(rows) == shard["request_count"], "targeted request segment count mismatch")
    require(all(row["judge_backend"] == shard["judge_backend"] for row in rows), "mixed backend repair shard")
    if scope == "stage_a":
        selected = set(json.loads((PACKAGE / "stage_a_request_ids.json").read_text(encoding="utf-8"))["request_ids"])
        rows = [row for row in rows if row["request_id"] in selected]
        require(len(rows) == shard["stage_a_request_count"], "Stage-A shard count mismatch")
    for row in rows:
        require(row["repair_provenance"]["amendment_id"] == "few_shot_self_demo_repair_v1", "missing repair provenance")
        require(row["production_authorized"] is False, "request artifact must not self-authorize production")
        production_v11.normalize_production_call(row)
    return rows


def group_calls(rows: Sequence[Mapping[str, Any]]) -> tuple[list[list[dict[str, Any]]], dict[str, int]]:
    cells: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for raw in rows:
        row = dict(raw)
        key = (row["condition"], row["relationship_prompt_family"], int(row["assigned_batch_size"]))
        cells[key].append(row)
    groups: list[list[dict[str, Any]]] = []
    batch_map: dict[str, int] = {}
    for key in sorted(cells):
        condition, family, batch_size = key
        batch_map[f"{condition}/{family}"] = batch_size
        ordered = sorted(cells[key], key=lambda row: row["request_id"])
        groups.extend(ordered[index:index + batch_size] for index in range(0, len(ordered), batch_size))
    require(sum(len(group) for group in groups) == len(rows), "batch grouping lost requests")
    return groups, batch_map


def static_validate_rows(
    rows: Sequence[Mapping[str, Any]], shards: Sequence[Mapping[str, Any]], stage_a_ids: Sequence[str],
) -> dict[str, Any]:
    by_backend: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_backend[row["judge_backend"]].append(dict(row))
        production_v11.normalize_production_call(row)
    require(len(by_backend) == 8 and len(shards) == 8, "static runner backend coverage mismatch")
    stage_set = set(stage_a_ids)
    stage_rows = [row for row in rows if row["request_id"] in stage_set]
    require({row["judge_backend"] for row in stage_rows} == set(by_backend), "Stage-A judge coverage mismatch")
    require({row["condition"] for row in stage_rows} == {"FS_BINARY", "FS_CONFIDENCE"}, "Stage-A condition coverage mismatch")
    require({row["relationship_family"] for row in stage_rows} == {"SEEN", "CROSS", "LOGO_NONSELF"}, "Stage-A relationship coverage mismatch")
    require({row["assigned_batch_size"] for row in stage_rows} == {row["assigned_batch_size"] for row in rows}, "Stage-A batch-path coverage mismatch")
    deep_rows = 0
    with tempfile.TemporaryDirectory(prefix="maideup_self_demo_repair_dry_") as temporary:
        root = Path(temporary)
        for shard in shards:
            backend_rows = by_backend[shard["judge_backend"]]
            selected = [row for row in backend_rows if row["request_id"] in stage_set]
            groups, _batch_map = group_calls(selected)
            for batch_index, group in enumerate(groups):
                state = {row["request_id"]: ("run", 1) for row in group}
                path = root / shard["shard_id"] / "attempts.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                written = production_v12.execute_finalize_persist(
                    adapter=None, torch=None, model={"backend_id": shard["judge_backend"]},
                    group=group, batch_size=int(group[0]["assigned_batch_size"]),
                    job_id="REPAIR_DEEP_DRY_RUN", state=state, batch_index=batch_index,
                    attempts_path=path, shard_id=shard["shard_id"],
                    namespace=shard["output_namespace"], executor=production_v12.fixture_executor,
                )
                require([row["request_id"] for row in written] == [row["request_id"] for row in group], "deep dry-run alignment mismatch")
                deep_rows += len(written)
    return {
        "schema_version": "maideup_few_shot_self_demo_repair_runner_qualification_v1",
        "status": "PASS", "runner": "scripts/run_maideup_few_shot_self_demo_repair_v1.py",
        "total_requests_validated": len(rows), "stage_a_requests_deep_final_write_validated": deep_rows,
        "all_eight_judges": True, "both_conditions": True,
        "seen_cross_logo": True, "all_active_batch_size_paths": True,
        "phi_complete_native_eos_contract_inherited": True,
        "pangea_text_only_contract_inherited": True,
        "qwen_confidence_logo_b1_preserved": any(
            row["judge_backend"] == "qwen35_9b" and row["condition"] == "FS_CONFIDENCE"
            and row["relationship_family"] == "LOGO_NONSELF" and row["assigned_batch_size"] == 1
            for row in stage_rows
        ),
        "model_loaded": False, "gpu_used": False, "inference_run": False,
        "final_schema": production_v12.FINAL_SCHEMA,
    }


def run(shard_id: str, scope: str, fingerprint: Path, output_root: Path) -> dict[str, Any]:
    require(os.environ.get("REPAIR_PRODUCTION_AUTHORIZED") == "YES", "explicit repair production authorization environment is required")
    require(os.environ.get("SLURM_JOB_ID"), "SLURM allocation required")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") not in {None, "", "NoDevFiles"}, "GPU allocation required")
    load_package()
    shard = load_shards().get(shard_id)
    require(shard is not None, f"unknown repair shard: {shard_id}")
    require(os.environ.get("RESOURCE_PROFILE") == shard["resource_profile"], "resource profile mismatch")
    calls = load_calls(shard, scope)
    groups, batches = group_calls(calls)
    models = {row["backend_id"]: row for row in json.loads((RUNTIME / "model_contract.json").read_text(encoding="utf-8"))["models"]}
    model = models[shard["judge_backend"]]
    production_v11.validate_model_specials(shard["judge_backend"], model)
    return production_v12.run_execution(
        calls=calls, groups=groups, backend=shard["judge_backend"], model=model,
        fingerprint_path=fingerprint, output_root=output_root / shard["judge_backend"],
        namespace=shard["output_namespace"], shard_id=shard_id, expected_batches=batches,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-id")
    parser.add_argument("--scope", choices=("stage_a", "full"), default="stage_a")
    parser.add_argument("--fingerprint-record", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--print-shell-fields", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        load_package()
        shard = load_shards().get(args.shard_id or "")
        require(shard is not None, "valid --shard-id required")
        if args.print_shell_fields:
            print("\t".join((shard["judge_backend"], shard["resource_profile"], shard["output_namespace"])))
            return 0
        require(args.execute and args.fingerprint_record is not None, "execution requires --execute and --fingerprint-record")
        result = run(args.shard_id, args.scope, args.fingerprint_record, args.output_root.resolve())
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] in {"PASS", "COMPLETE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
