from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .artifacts import ArtifactPaths


REPAIR_VERSION = "repair_v1"
SCHEMA_VERSION = 1
FROZEN_CELL_IDS = frozenset({"english_llama31"})
INVALID_CELL_IDS: tuple[str, ...] = (
    "english_qwen3",
    "english_qwen35",
    "nepali_fs2_llama31",
    "nepali_fs2_qwen3",
    "nepali_fs2_qwen35",
    "nepali_zs_llama31",
    "nepali_zs_qwen3",
    "nepali_zs_qwen35",
)
INTEGRITY_ONLY_CELLS = frozenset({"english_qwen35", "nepali_fs2_qwen35", "nepali_zs_qwen35"})
CLOSEST_VALID_CELLS = frozenset({"nepali_zs_llama31"})
RATIO_BAND_CELLS = frozenset({"english_qwen3", "nepali_fs2_llama31", "nepali_fs2_qwen3", "nepali_zs_qwen3"})
EXPECTED_TARGET_COUNTS = {
    "english_qwen3": 520,
    "english_qwen35": 5,
    "nepali_fs2_llama31": 433,
    "nepali_fs2_qwen3": 341,
    "nepali_fs2_qwen35": 5,
    "nepali_zs_llama31": 122,
    "nepali_zs_qwen3": 382,
    "nepali_zs_qwen35": 1,
}
RATIO_LOW = 0.90
RATIO_HIGH = 1.10


class RepairManifestError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class BuildResult:
    cell_manifests: dict[str, dict[str, Any]]
    summary: dict[str, Any]


def build_repair_manifests(
    *,
    repo_root: Path,
    matrix_path: Path,
    parent_output_root: Path | None = None,
    output_dir: Path,
    repair_version: str = REPAIR_VERSION,
    future_output_root: str = "unified_pipeline/runs/interim_f1_full_matrix_v2_repair_v1",
    validate_counts: bool = True,
) -> BuildResult:
    repo_root = repo_root.resolve()
    matrix_path = _resolve(repo_root, matrix_path)
    matrix = _load_json(matrix_path)
    matrix_hash = _sha256_file(matrix_path)
    output_root_value = parent_output_root or Path(str(matrix["output_root"]))
    parent_root = _resolve(repo_root, output_root_value)
    cells = {cell["cell_id"]: cell for cell in matrix.get("cells", []) if isinstance(cell, dict)}
    missing = [cell_id for cell_id in INVALID_CELL_IDS if cell_id not in cells]
    if missing:
        raise RepairManifestError(f"matrix missing invalid cells: {missing}")
    if any(cell_id in FROZEN_CELL_IDS for cell_id in INVALID_CELL_IDS):
        raise RepairManifestError("frozen control cannot be in invalid-cell list")

    command = _canonical_command(
        matrix_path=_repo_relative(repo_root, matrix_path),
        output_dir=_repo_relative(repo_root, _resolve(repo_root, output_dir)),
        repair_version=repair_version,
        future_output_root=future_output_root,
    )
    manifests: dict[str, dict[str, Any]] = {}
    summary_cells: list[dict[str, Any]] = []
    grand_total = 0
    for cell_id in INVALID_CELL_IDS:
        manifest = _build_cell_manifest(
            repo_root=repo_root,
            matrix=matrix,
            matrix_path=matrix_path,
            matrix_hash=matrix_hash,
            parent_root=parent_root,
            cell=cells[cell_id],
            repair_version=repair_version,
            future_output_root=future_output_root,
            creation_command=command,
        )
        validate_manifest_payload(manifest, repo_root=repo_root, parent_root=parent_root)
        total = int(manifest["target_counts"]["total"])
        if validate_counts and total != EXPECTED_TARGET_COUNTS[cell_id]:
            raise RepairManifestError(
                f"target count mismatch for {cell_id}: derived {total}, expected {EXPECTED_TARGET_COUNTS[cell_id]}"
            )
        manifests[cell_id] = manifest
        grand_total += total
        summary_cells.append(_cell_summary_row(manifest))
    if validate_counts and grand_total != sum(EXPECTED_TARGET_COUNTS.values()):
        raise RepairManifestError(
            f"grand target count mismatch: derived {grand_total}, expected {sum(EXPECTED_TARGET_COUNTS.values())}"
        )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "repair_version": repair_version,
        "parent_matrix": _repo_relative(repo_root, matrix_path),
        "parent_matrix_sha256": matrix_hash,
        "parent_output_root": _repo_relative(repo_root, parent_root),
        "future_output_root": future_output_root,
        "frozen_excluded_cells": sorted(FROZEN_CELL_IDS),
        "cells": summary_cells,
        "grand_total_targets": grand_total,
        "expected_grand_total_targets": sum(EXPECTED_TARGET_COUNTS.values()),
        "target_entry_digest": _digest_json([cell["target_entry_digest"] for cell in summary_cells]),
    }
    summary["summary_digest"] = _digest_json(summary)
    return BuildResult(cell_manifests=manifests, summary=summary)


def write_build_result(result: BuildResult, output_dir: Path, *, dry_run: bool = False) -> None:
    if dry_run:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    for cell_id, manifest in result.cell_manifests.items():
        _atomic_write_json(output_dir / f"{cell_id}.repair_manifest.json", manifest)
    _atomic_write_json(output_dir / "repair_manifest_summary.json", result.summary)


def validate_existing_manifests(result: BuildResult, output_dir: Path) -> None:
    for cell_id, manifest in result.cell_manifests.items():
        path = output_dir / f"{cell_id}.repair_manifest.json"
        if not path.exists():
            raise RepairManifestError(f"missing existing manifest: {path}")
        existing = _load_json(path)
        if existing != manifest:
            raise RepairManifestError(f"existing manifest is stale or noncanonical: {path}")
    summary_path = output_dir / "repair_manifest_summary.json"
    if not summary_path.exists():
        raise RepairManifestError(f"missing existing summary: {summary_path}")
    if _load_json(summary_path) != result.summary:
        raise RepairManifestError(f"existing summary is stale or noncanonical: {summary_path}")


def validate_manifest_payload(manifest: dict[str, Any], *, repo_root: Path, parent_root: Path) -> None:
    cell_id = str(manifest.get("matrix_cell_id", ""))
    if cell_id in FROZEN_CELL_IDS:
        raise RepairManifestError(f"frozen control appears in manifest: {cell_id}")
    run_root = parent_root / str(manifest["parent_run_id"])
    generated = {
        "train": _read_csv(run_root / "generation" / "generated_train_clean.csv"),
        "test": _read_csv(run_root / "generation" / "generated_test_clean.csv"),
    }
    generated_by_id = {
        split: {row["review_id"]: row for row in rows}
        for split, rows in generated.items()
    }
    for split, by_id in generated_by_id.items():
        if len(by_id) != len(generated[split]):
            raise RepairManifestError(f"parent generated {split} has duplicate review IDs for {cell_id}")
    seen: set[tuple[str, str]] = set()
    entries = manifest.get("repair_entries")
    if not isinstance(entries, list):
        raise RepairManifestError("repair_entries must be a list")
    for entry in entries:
        split = str(entry.get("split"))
        review_id = str(entry.get("review_id"))
        key = (split, review_id)
        if key in seen:
            raise RepairManifestError(f"duplicate manifest entry: {split}:{review_id}")
        seen.add(key)
        if split not in generated_by_id or review_id not in generated_by_id[split]:
            raise RepairManifestError(f"unknown generated review ID in manifest: {split}:{review_id}")
        parent = generated_by_id[split][review_id]
        if parent.get("label") != "generated":
            raise RepairManifestError(f"manifest selected non-generated row: {split}:{review_id}")
        if entry.get("original_generated_text_sha256") != _sha256_text(parent.get("text", "")):
            raise RepairManifestError(f"text hash mismatch for {split}:{review_id}")
    expected_count = sum(len(rows) for rows in generated.values())
    digest_payload = _population_digest_payload(generated)
    if manifest["digests"]["complete_parent_population_digest"] != _digest_json(digest_payload):
        raise RepairManifestError(f"complete population digest mismatch for {cell_id}")
    if int(manifest["parent_population_counts"]["generated_total"]) != expected_count:
        raise RepairManifestError(f"parent population count mismatch for {cell_id}")


def repair_seed(
    *,
    base_seed: int,
    matrix_cell_id: str,
    split: str,
    review_id: str,
    repair_version: str,
    repair_round: int,
    repair_attempt_number: int,
) -> int:
    parts = [
        "interim_f1_repair_seed_v1",
        str(base_seed),
        matrix_cell_id.strip(),
        split.strip().casefold(),
        review_id.strip(),
        repair_version.strip(),
        str(repair_round),
        str(repair_attempt_number),
    ]
    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**63)


def _build_cell_manifest(
    *,
    repo_root: Path,
    matrix: dict[str, Any],
    matrix_path: Path,
    matrix_hash: str,
    parent_root: Path,
    cell: dict[str, Any],
    repair_version: str,
    future_output_root: str,
    creation_command: str,
) -> dict[str, Any]:
    cell_id = str(cell["cell_id"])
    if cell_id in FROZEN_CELL_IDS:
        raise RepairManifestError(f"frozen control cannot be repaired: {cell_id}")
    parent_run_id = str(cell["run_id"])
    run_root = parent_root / parent_run_id
    artifacts = ArtifactPaths(run_root)
    generated = {
        "train": _read_csv(artifacts.generated_train_clean),
        "test": _read_csv(artifacts.generated_test_clean),
    }
    flags = {
        "train": _read_csv(artifacts.generated_train_flags),
        "test": _read_csv(artifacts.generated_test_flags),
    }
    splits = {
        "train": _read_csv(artifacts.train_split),
        "test": _read_csv(artifacts.test_split),
        "exemplar": _read_csv(artifacts.exemplar_split),
    }
    provenance = _load_json(artifacts.provenance) if artifacts.provenance.exists() else {}
    generation_summary = _read_yaml_like(artifacts.generation_summary)
    wrapper_report = _load_json(artifacts.generated_text_wrapper_report) if artifacts.generated_text_wrapper_report.exists() else {}

    generated_by_id = {split: {row["review_id"]: row for row in rows} for split, rows in generated.items()}
    flag_by_id = {split: {row["review_id"]: row for row in rows} for split, rows in flags.items()}
    for split in ("train", "test"):
        if len(generated_by_id[split]) != len(generated[split]):
            raise RepairManifestError(f"duplicate generated review IDs in {cell_id}:{split}")
        if len(flag_by_id[split]) != len(flags[split]):
            raise RepairManifestError(f"duplicate integrity review IDs in {cell_id}:{split}")

    reasons: dict[tuple[str, str], set[str]] = defaultdict(set)
    evidence: dict[tuple[str, str], dict[str, Any]] = defaultdict(dict)
    collision_groups: dict[str, dict[str, Any]] = {}

    _add_integrity_reasons(reasons, evidence, generated, flags, wrapper_report)
    _add_collision_reasons(reasons, evidence, collision_groups, generated, splits)
    target_rule = _target_rule_for_cell(cell_id)
    if target_rule == "integrity_plus_closest_valid":
        _add_closest_valid_reasons(reasons, evidence, generated)
    elif target_rule == "integrity_plus_ratio_band_0.90_1.10":
        _add_ratio_band_reasons(reasons, evidence, generated, cell_id=cell_id)

    entries: list[dict[str, Any]] = []
    for split, row_index, row in _ordered_generated_rows(generated):
        key = (split, row["review_id"])
        if key not in reasons:
            continue
        metadata = _metadata(row)
        target_word_count = _required_positive_float(metadata.get("target_word_count"), cell_id, split, row["review_id"])
        actual_word_count = _required_float(metadata.get("actual_word_count"), cell_id, split, row["review_id"])
        ratio = actual_word_count / target_word_count
        entry = {
            "repair_version": repair_version,
            "matrix_cell_id": cell_id,
            "parent_run_id": parent_run_id,
            "split": split,
            "review_id": row["review_id"],
            "source_human_review_id": row.get("source_human_review_id", ""),
            "generator_backend": row.get("generator_backend") or cell.get("generator_backend"),
            "target_word_count": _number_for_json(target_word_count),
            "current_actual_word_count": _number_for_json(actual_word_count),
            "current_actual_target_ratio": round(ratio, 12),
            "current_length_match_final_status": metadata.get("length_match_final_status"),
            "repair_reasons": sorted(reasons[key]),
            "collision_group_ids": sorted(evidence[key].get("collision_group_ids", [])),
            "original_generated_text_sha256": _sha256_text(row.get("text", "")),
            "parent_row_artifact": f"generation/generated_{split}_clean.csv",
            "parent_row_sha256": _sha256_text(_canonical_json(row)),
            "canonical_order_key": _canonical_order_key(split, row_index, row["review_id"]),
        }
        entries.append(entry)
    entries.sort(key=lambda entry: entry["canonical_order_key"])
    _validate_entry_set(entries, generated_by_id)

    targeted_ids = {(entry["split"], entry["review_id"]) for entry in entries}
    digests = _digests_for_population(generated, targeted_ids)
    target_counts = {
        "train": sum(1 for entry in entries if entry["split"] == "train"),
        "test": sum(1 for entry in entries if entry["split"] == "test"),
    }
    target_counts["total"] = target_counts["train"] + target_counts["test"]
    reason_counts = Counter(reason for entry in entries for reason in entry["repair_reasons"])
    overlapping_reason_count = sum(1 for entry in entries if len(entry["repair_reasons"]) > 1)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "repair_version": repair_version,
        "matrix_cell_id": cell_id,
        "parent_matrix": _repo_relative(repo_root, matrix_path),
        "parent_matrix_id": matrix.get("matrix_id"),
        "parent_matrix_sha256": matrix_hash,
        "future_output_root": future_output_root,
        "parent_run_id": parent_run_id,
        "parent_commit_sha": (provenance.get("git") or {}).get("commit_sha"),
        "parent_provenance_sha256": _sha256_file(artifacts.provenance) if artifacts.provenance.exists() else None,
        "generator": {
            "backend": cell.get("generator_backend"),
            "model_identity": {
                "backend_key": ((provenance.get("model") or {}).get("backend_key")),
                "loader_kind": ((provenance.get("model") or {}).get("loader_kind")),
            },
            "prompt_config": _logical_path(cell.get("gen_prompt_config")),
            "prompt_name": generation_summary.get("prompt_name"),
            "prompt_version": generation_summary.get("prompt_version"),
            "decoding": provenance.get("decoding"),
        },
        "source_split_hashes": {
            "train": _sha256_file(artifacts.train_split),
            "test": _sha256_file(artifacts.test_split),
            "exemplar": _sha256_file(artifacts.exemplar_split),
        },
        "parent_generation_hashes": {
            "generated_train_clean": _sha256_file(artifacts.generated_train_clean),
            "generated_test_clean": _sha256_file(artifacts.generated_test_clean),
            "generation_attempts_lenmatched": _sha256_file(artifacts.generation_attempts_lenmatched),
        },
        "target_selection_rule": target_rule,
        "target_counts": target_counts,
        "reason_counts": dict(sorted(reason_counts.items())),
        "overlapping_reason_entry_count": overlapping_reason_count,
        "collision_groups": [collision_groups[key] for key in sorted(collision_groups)],
        "digests": digests,
        "repair_seed_namespace": {
            "algorithm": "sha256_first_16_hex_mod_2^63",
            "fields": [
                "interim_f1_repair_seed_v1",
                "base_experiment_seed",
                "matrix_cell_id",
                "split",
                "review_id",
                "repair_version",
                "repair_round",
                "repair_attempt_number",
            ],
            "base_experiment_seed": (matrix.get("common_cli") or {}).get("seed"),
        },
        "parent_population_counts": {
            "generated_train": len(generated["train"]),
            "generated_test": len(generated["test"]),
            "generated_total": len(generated["train"]) + len(generated["test"]),
        },
        "creation_command": creation_command,
        "repair_entries": entries,
    }
    manifest["manifest_sha256"] = _digest_json({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    return manifest


def _add_integrity_reasons(
    reasons: dict[tuple[str, str], set[str]],
    evidence: dict[tuple[str, str], dict[str, Any]],
    generated: dict[str, list[dict[str, str]]],
    flags: dict[str, list[dict[str, str]]],
    wrapper_report: dict[str, Any],
) -> None:
    wrapper_ids = {
        str(example.get("review_id"))
        for example in wrapper_report.get("examples", []) or []
        if isinstance(example, dict) and example.get("review_id")
    }
    flag_by_id = {split: {row["review_id"]: row for row in rows} for split, rows in flags.items()}
    for split, rows in generated.items():
        for row in rows:
            key = (split, row["review_id"])
            flag = flag_by_id.get(split, {}).get(row["review_id"], {})
            if not row.get("text", "").strip() or _as_bool(flag.get("is_blank_text")):
                reasons[key].add("blank_output")
            if not _as_bool(row.get("parsed_ok")):
                reasons[key].add("unparsed_output")
            if flag.get("language_check_pass") and not _as_bool(flag.get("language_check_pass")):
                reasons[key].add("wrong_language")
            if row["review_id"] in wrapper_ids:
                reasons[key].add("wrapper_invalid")
            exclusion = flag.get("detector_exclusion_reason", "").strip()
            if exclusion:
                reasons[key].add("detector_excluded")
                evidence[key].setdefault("detector_exclusion_reasons", sorted(exclusion.split(";")))


def _add_collision_reasons(
    reasons: dict[tuple[str, str], set[str]],
    evidence: dict[tuple[str, str], dict[str, Any]],
    collision_groups: dict[str, dict[str, Any]],
    generated: dict[str, list[dict[str, str]]],
    splits: dict[str, list[dict[str, str]]],
) -> None:
    for split in ("train", "test"):
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in generated[split]:
            normalized = _normalized_text(row.get("text"))
            if normalized:
                groups[normalized].append(row)
        duplicate_index = 0
        for normalized in sorted(groups):
            rows = groups[normalized]
            if len(rows) <= 1:
                continue
            duplicate_index += 1
            group_id = f"{split}_duplicate_{duplicate_index:03d}"
            members = [row["review_id"] for row in rows]
            collision_groups[group_id] = {
                "group_id": group_id,
                "type": "within_split_generated_duplicate",
                "split": split,
                "normalized_text_sha256": _sha256_text(normalized),
                "members": members,
                "preserved_review_id": members[0],
                "selected_review_ids": members[1:],
            }
            for row in rows[1:]:
                key = (split, row["review_id"])
                reasons[key].add("within_split_generated_duplicate_later_member")
                evidence[key].setdefault("collision_group_ids", set()).add(group_id)

    train_groups: dict[str, list[str]] = defaultdict(list)
    test_groups: dict[str, list[str]] = defaultdict(list)
    for row in generated["train"]:
        normalized = _normalized_text(row.get("text"))
        if normalized:
            train_groups[normalized].append(row["review_id"])
    for row in generated["test"]:
        normalized = _normalized_text(row.get("text"))
        if normalized:
            test_groups[normalized].append(row["review_id"])
    overlap_index = 0
    for normalized in sorted(set(train_groups) & set(test_groups)):
        overlap_index += 1
        group_id = f"train_test_overlap_{overlap_index:03d}"
        selected = [(("train", rid)) for rid in train_groups[normalized]] + [(("test", rid)) for rid in test_groups[normalized]]
        collision_groups[group_id] = {
            "group_id": group_id,
            "type": "generated_train_test_overlap",
            "normalized_text_sha256": _sha256_text(normalized),
            "train_members": train_groups[normalized],
            "test_members": test_groups[normalized],
            "selected_review_ids": [f"{split}:{rid}" for split, rid in selected],
        }
        for key in selected:
            reasons[key].add("generated_train_test_overlap")
            evidence[key].setdefault("collision_group_ids", set()).add(group_id)

    human_groups: dict[str, list[str]] = defaultdict(list)
    for split, rows in splits.items():
        for row in rows:
            normalized = _normalized_text(row.get("text"))
            if normalized:
                human_groups[normalized].append(f"{split}:{row['review_id']}")
    human_index = 0
    for split, rows in generated.items():
        for row in rows:
            normalized = _normalized_text(row.get("text"))
            if not normalized or normalized not in human_groups:
                continue
            human_index += 1
            group_id = f"generated_human_overlap_{human_index:03d}"
            key = (split, row["review_id"])
            collision_groups[group_id] = {
                "group_id": group_id,
                "type": "generated_human_overlap",
                "normalized_text_sha256": _sha256_text(normalized),
                "generated_member": f"{split}:{row['review_id']}",
                "human_members": human_groups[normalized],
                "selected_review_ids": [f"{split}:{row['review_id']}"],
            }
            reasons[key].add("generated_human_overlap")
            evidence[key].setdefault("collision_group_ids", set()).add(group_id)


def _add_closest_valid_reasons(
    reasons: dict[tuple[str, str], set[str]],
    evidence: dict[tuple[str, str], dict[str, Any]],
    generated: dict[str, list[dict[str, str]]],
) -> None:
    del evidence
    for split, rows in generated.items():
        for row in rows:
            status = str(_metadata(row).get("length_match_final_status", ""))
            if status.startswith("accepted_best"):
                reasons[(split, row["review_id"])].add("closest_valid_out_of_range")


def _add_ratio_band_reasons(
    reasons: dict[tuple[str, str], set[str]],
    evidence: dict[tuple[str, str], dict[str, Any]],
    generated: dict[str, list[dict[str, str]]],
    *,
    cell_id: str,
) -> None:
    del evidence
    for split, rows in generated.items():
        for row in rows:
            metadata = _metadata(row)
            target = _required_positive_float(metadata.get("target_word_count"), cell_id, split, row["review_id"])
            actual = _required_float(metadata.get("actual_word_count"), cell_id, split, row["review_id"])
            ratio = actual / target
            if ratio < RATIO_LOW or ratio > RATIO_HIGH:
                reasons[(split, row["review_id"])].add("outside_individual_length_ratio_band_0.90_1.10")


def _target_rule_for_cell(cell_id: str) -> str:
    if cell_id in INTEGRITY_ONLY_CELLS:
        return "integrity_only"
    if cell_id in CLOSEST_VALID_CELLS:
        return "integrity_plus_closest_valid"
    if cell_id in RATIO_BAND_CELLS:
        return "integrity_plus_ratio_band_0.90_1.10"
    raise RepairManifestError(f"no repair rule declared for cell: {cell_id}")


def _validate_entry_set(entries: list[dict[str, Any]], generated_by_id: dict[str, dict[str, dict[str, str]]]) -> None:
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        key = (entry["split"], entry["review_id"])
        if key in seen:
            raise RepairManifestError(f"duplicate repair entry: {key}")
        seen.add(key)
        if entry["split"] not in generated_by_id or entry["review_id"] not in generated_by_id[entry["split"]]:
            raise RepairManifestError(f"unknown repair entry: {key}")
        if generated_by_id[entry["split"]][entry["review_id"]].get("label") != "generated":
            raise RepairManifestError(f"non-generated repair entry: {key}")


def _digests_for_population(
    generated: dict[str, list[dict[str, str]]],
    targeted_ids: set[tuple[str, str]],
) -> dict[str, str]:
    complete = _population_digest_payload(generated)
    targeted = [
        item for item in complete
        if (item["split"], item["review_id"]) in targeted_ids
    ]
    untouched_train = [
        item for item in complete
        if item["split"] == "train" and (item["split"], item["review_id"]) not in targeted_ids
    ]
    untouched_test = [
        item for item in complete
        if item["split"] == "test" and (item["split"], item["review_id"]) not in targeted_ids
    ]
    return {
        "targeted_parent_rows_digest": _digest_json(targeted),
        "untouched_train_rows_digest": _digest_json(untouched_train),
        "untouched_test_rows_digest": _digest_json(untouched_test),
        "complete_parent_population_digest": _digest_json(complete),
        "target_entry_digest": _digest_json(
            [{"split": item["split"], "review_id": item["review_id"], "text_sha256": item["generated_text_sha256"]} for item in targeted]
        ),
    }


def _population_digest_payload(generated: dict[str, list[dict[str, str]]]) -> list[dict[str, str]]:
    payload = []
    for split, _row_index, row in _ordered_generated_rows(generated):
        payload.append(
            {
                "split": split,
                "review_id": row["review_id"],
                "generated_text_sha256": _sha256_text(row.get("text", "")),
                "label": row.get("label", ""),
                "source": row.get("source", ""),
                "source_human_review_id": row.get("source_human_review_id", ""),
                "generator_backend": row.get("generator_backend", ""),
                "prompt_name": row.get("prompt_name", ""),
                "prompt_version": row.get("prompt_version", ""),
            }
        )
    return payload


def _cell_summary_row(manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "matrix_cell_id": manifest["matrix_cell_id"],
        "parent_run_id": manifest["parent_run_id"],
        "target_selection_rule": manifest["target_selection_rule"],
        "train_targets": manifest["target_counts"]["train"],
        "test_targets": manifest["target_counts"]["test"],
        "total_targets": manifest["target_counts"]["total"],
        "reason_counts": manifest["reason_counts"],
        "overlapping_reason_entry_count": manifest["overlapping_reason_entry_count"],
        "parent_generation_hashes": manifest["parent_generation_hashes"],
        "target_entry_digest": manifest["digests"]["target_entry_digest"],
        "untouched_train_rows_digest": manifest["digests"]["untouched_train_rows_digest"],
        "untouched_test_rows_digest": manifest["digests"]["untouched_test_rows_digest"],
        "complete_parent_population_digest": manifest["digests"]["complete_parent_population_digest"],
        "manifest_sha256": manifest["manifest_sha256"],
    }


def _ordered_generated_rows(generated: dict[str, list[dict[str, str]]]) -> Iterable[tuple[str, int, dict[str, str]]]:
    for split in ("train", "test"):
        for row_index, row in enumerate(generated[split]):
            yield split, row_index, row


def _canonical_order_key(split: str, row_index: int, review_id: str) -> str:
    return f"{0 if split == 'train' else 1}:{row_index:06d}:{review_id}"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise RepairManifestError(f"missing required CSV: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise RepairManifestError(f"expected JSON object: {path}")
    return data


def _metadata(row: dict[str, str]) -> dict[str, Any]:
    raw = row.get("metadata_json", "")
    try:
        payload = json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        raise RepairManifestError(f"invalid metadata_json for {row.get('review_id')}") from exc
    if not isinstance(payload, dict):
        raise RepairManifestError(f"metadata_json must decode to object for {row.get('review_id')}")
    return payload


def _read_yaml_like(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload: dict[str, Any] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(" ") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        payload[key.strip()] = value.strip() or None
    return payload


def _required_float(value: Any, cell_id: str, split: str, review_id: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise RepairManifestError(f"invalid actual_word_count for {cell_id}:{split}:{review_id}: {value!r}") from exc
    if not parsed >= 0:
        raise RepairManifestError(f"negative actual_word_count for {cell_id}:{split}:{review_id}: {value!r}")
    return parsed


def _required_positive_float(value: Any, cell_id: str, split: str, review_id: str) -> float:
    parsed = _required_float(value, cell_id, split, review_id)
    if parsed <= 0:
        raise RepairManifestError(f"nonpositive target_word_count for {cell_id}:{split}:{review_id}: {value!r}")
    return parsed


def _number_for_json(value: float) -> int | float:
    return int(value) if value.is_integer() else value


def _as_bool(value: Any) -> bool:
    return str(value).strip().casefold() in {"1", "true", "yes"}


def _normalized_text(value: Any) -> str:
    return " ".join(("" if value is None else str(value).strip().casefold()).split())


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_json(payload: Any) -> str:
    return _sha256_text(_canonical_json(payload))


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(text)
        tmp_name = handle.name
    os.replace(tmp_name, path)


def _resolve(repo_root: Path, path: Path | str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else repo_root / path


def _repo_relative(repo_root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path)


def _logical_path(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _canonical_command(
    *,
    matrix_path: str,
    output_dir: str,
    repair_version: str,
    future_output_root: str,
) -> str:
    return (
        "python unified_pipeline/scripts/build_interim_f1_repair_manifest.py "
        f"--matrix {matrix_path} --output-dir {output_dir} "
        f"--repair-version {repair_version} --future-output-root {future_output_root}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build no-inference interim F1 repair manifests.")
    parser.add_argument("--matrix", type=Path, default=Path("unified_pipeline/configs/interim_f1/full_matrix_v2.json"))
    parser.add_argument("--parent-output-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("unified_pipeline/configs/interim_f1/repair_v1"))
    parser.add_argument("--repair-version", default=REPAIR_VERSION)
    parser.add_argument("--future-output-root", default="unified_pipeline/runs/interim_f1_full_matrix_v2_repair_v1")
    parser.add_argument("--dry-run", action="store_true", help="Derive and validate manifests without writing files.")
    parser.add_argument(
        "--validate-existing",
        action="store_true",
        help="Compare derived manifests to files already present in output-dir.",
    )
    args = parser.parse_args(argv)
    repo_root = Path.cwd()
    result = build_repair_manifests(
        repo_root=repo_root,
        matrix_path=args.matrix,
        parent_output_root=args.parent_output_root,
        output_dir=args.output_dir,
        repair_version=args.repair_version,
        future_output_root=args.future_output_root,
    )
    if args.validate_existing:
        validate_existing_manifests(result, _resolve(repo_root, args.output_dir))
    write_build_result(result, _resolve(repo_root, args.output_dir), dry_run=args.dry_run or args.validate_existing)
    print(json.dumps(result.summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
