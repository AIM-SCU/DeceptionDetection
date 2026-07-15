#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


SMOKE_ID = "repair_v1_smoke3"
PARENT_REPAIR_VERSION = "repair_v1"
OUTPUT_ROOT = "unified_pipeline/runs/interim_f1_full_matrix_v2_repair_smoke3"
CANONICAL_REPAIR_ROOT = "unified_pipeline/runs/interim_f1_full_matrix_v2_repair_v1"
SMOKE2_UNRESOLVED = {
    "english_qwen3": ("train", "gen_train_maideup_en_review_0729"),
    "nepali_fs2_llama31": ("test", "gen_test_544"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--parent-manifest-dir", type=Path, default=Path("unified_pipeline/configs/interim_f1/repair_v1"))
    parser.add_argument("--parent-output-root", type=Path, default=Path("unified_pipeline/runs/interim_f1_full_matrix_v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("unified_pipeline/configs/interim_f1/repair_v1_smoke3"))
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    parent_manifest_dir = _resolve(repo_root, args.parent_manifest_dir)
    parent_output_root = _resolve(repo_root, args.parent_output_root)
    output_dir = _resolve(repo_root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cells = {
        "english_qwen3": _select_unresolved_plus_zero_inrange(
            parent_manifest_dir / "english_qwen3.repair_manifest.json",
            parent_output_root,
            required=SMOKE2_UNRESOLVED["english_qwen3"],
        ),
        "nepali_fs2_llama31": _select_unresolved_plus_zero_inrange(
            parent_manifest_dir / "nepali_fs2_llama31.repair_manifest.json",
            parent_output_root,
            required=SMOKE2_UNRESOLVED["nepali_fs2_llama31"],
        ),
        "nepali_zs_qwen3": _select_short_median_long(parent_manifest_dir / "nepali_zs_qwen3.repair_manifest.json"),
    }

    summary_cells = []
    for cell_id, selected in cells.items():
        parent_path = parent_manifest_dir / f"{cell_id}.repair_manifest.json"
        smoke_path = output_dir / f"{cell_id}.repair_manifest.json"
        manifest = _smoke_manifest(parent_path, selected, repo_root, parent_output_root)
        _write_json(smoke_path, manifest)
        summary_cells.append(
            {
                "cell_id": cell_id,
                "manifest": _repo_relative(repo_root, smoke_path),
                "parent_full_manifest_sha256": _load_json(parent_path)["manifest_sha256"],
                "smoke_manifest_sha256": manifest["manifest_sha256"],
                "selected_ids": [f"{entry['split']}:{entry['review_id']}" for entry in selected],
                "selected_target_word_counts": [entry["target_word_count"] for entry in selected],
                "target_count": len(selected),
                "subset_rule": manifest["target_selection_rule"],
            }
        )

    config = {
        "schema_version": 1,
        "repair_version": SMOKE_ID,
        "repair_round": 1,
        "attempt_budget": 5,
        "output_format": "plain_text",
        "review_field": "Review",
        "length_ratio_low": 0.9,
        "length_ratio_high": 1.1,
        "require_no_closest_valid_fallback": True,
        "replacement_acceptance_rule": "original_item_allowed_word_interval",
        "uses_target_aware_token_budgeting": True,
        "uses_length_feedback_retry": True,
        "parent_repair_config": "unified_pipeline/configs/interim_f1/repair_v1/repair_generation_config.json",
        "designation": "noncanonical_smoke_only",
        "supersedes": "repair_v1_smoke2",
    }
    _write_json(output_dir / "repair_generation_config.json", config)

    summary = {
        "schema_version": 1,
        "smoke_id": SMOKE_ID,
        "repair_version": SMOKE_ID,
        "parent_repair_version": PARENT_REPAIR_VERSION,
        "designation": "noncanonical_smoke_only",
        "supersedes": "repair_v1_smoke2",
        "output_root": OUTPUT_ROOT,
        "canonical_repair_root_must_not_be_used": CANONICAL_REPAIR_ROOT,
        "parent_manifest_dir": "unified_pipeline/configs/interim_f1/repair_v1",
        "replacement_acceptance_rule": "original_item_allowed_word_interval",
        "uses_target_aware_token_budgeting": True,
        "uses_length_feedback_retry": True,
        "target_total": sum(item["target_count"] for item in summary_cells),
        "cells": summary_cells,
    }
    summary["manifest_sha256"] = _digest_json(summary)
    _write_json(output_dir / "repair_manifest_summary.json", summary)
    (output_dir / "README.md").write_text(_readme(), encoding="utf-8")
    return 0


def _select_unresolved_plus_zero_inrange(parent_manifest_path: Path, parent_output_root: Path, *, required: tuple[str, str]) -> list[dict[str, Any]]:
    manifest = _load_json(parent_manifest_path)
    entries = list(manifest["repair_entries"])
    by_key = {(entry["split"], entry["review_id"]): entry for entry in entries}
    selected = [by_key[required]]
    parent_attempts = _load_parent_attempts(parent_output_root / manifest["parent_run_id"] / "generation" / "generation_attempts_lenmatched.jsonl")
    zero_inrange = []
    for entry in entries:
        key = (entry["split"], entry["review_id"])
        if key == required:
            continue
        target_words = int(entry["target_word_count"])
        if not (16 <= target_words <= 50):
            continue
        attempts = parent_attempts.get(key, [])
        if attempts and not any(bool(attempt.get("length_within_target_range")) for attempt in attempts[:5]):
            zero_inrange.append(entry)
    zero_inrange.sort(key=lambda entry: entry["canonical_order_key"])
    if len(zero_inrange) < 2:
        raise SystemExit(f"not enough zero-inrange stress targets in {parent_manifest_path}")
    selected.extend(zero_inrange[:2])
    selected.sort(key=lambda entry: entry["canonical_order_key"])
    return selected


def _select_short_median_long(parent_manifest_path: Path) -> list[dict[str, Any]]:
    manifest = _load_json(parent_manifest_path)
    ordered = sorted(manifest["repair_entries"], key=lambda entry: (int(entry["target_word_count"]), entry["canonical_order_key"]))
    shortest = ordered[0]
    longest = ordered[-1]
    canonical = sorted(manifest["repair_entries"], key=lambda entry: entry["canonical_order_key"])
    median_target = sorted(int(entry["target_word_count"]) for entry in canonical)[len(canonical) // 2]
    median = next(entry for entry in canonical if int(entry["target_word_count"]) == median_target)
    selected_by_key = {
        (entry["split"], entry["review_id"]): entry
        for entry in (shortest, median, longest)
    }
    selected = list(selected_by_key.values())
    selected.sort(key=lambda entry: entry["canonical_order_key"])
    return selected


def _smoke_manifest(
    parent_path: Path,
    selected: list[dict[str, Any]],
    repo_root: Path,
    parent_output_root: Path,
) -> dict[str, Any]:
    parent = _load_json(parent_path)
    manifest = copy.deepcopy(parent)
    manifest["repair_entries"] = [copy.deepcopy(entry) for entry in selected]
    for entry in manifest["repair_entries"]:
        entry["repair_version"] = SMOKE_ID
    manifest["repair_version"] = SMOKE_ID
    manifest["future_output_root"] = OUTPUT_ROOT
    manifest["target_counts"] = {
        "train": sum(1 for entry in selected if entry["split"] == "train"),
        "test": sum(1 for entry in selected if entry["split"] == "test"),
        "total": len(selected),
    }
    manifest["digests"] = _subset_digests(
        parent_output_root / parent["parent_run_id"] / "generation",
        {(entry["split"], entry["review_id"]) for entry in selected},
    )
    manifest["target_selection_rule"] = _target_selection_rule(parent["matrix_cell_id"])
    manifest["smoke_manifest"] = {
        "canonical_experiment_output": False,
        "designation": "noncanonical_smoke_only",
        "smoke_id": SMOKE_ID,
        "parent_repair_version": PARENT_REPAIR_VERSION,
        "parent_full_manifest_path": _repo_relative(repo_root, parent_path),
        "parent_full_manifest_sha256": parent["manifest_sha256"],
        "replacement_acceptance_rule": "original_item_allowed_word_interval",
        "uses_target_aware_token_budgeting": True,
        "uses_length_feedback_retry": True,
        "smoke_seed_namespace": SMOKE_ID,
        "supersedes": "repair_v1_smoke2",
    }
    manifest["repair_seed_namespace"] = dict(manifest["repair_seed_namespace"])
    manifest["repair_seed_namespace"].update(
        {
            "noncanonical_smoke_only": True,
            "parent_repair_version": PARENT_REPAIR_VERSION,
            "smoke_id": SMOKE_ID,
            "supersedes": "repair_v1_smoke2",
        }
    )
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = _digest_json(manifest)
    return manifest


def _subset_digests(generation_dir: Path, target_ids: set[tuple[str, str]]) -> dict[str, str]:
    rows = {
        "train": _read_csv(generation_dir / "generated_train_clean.csv"),
        "test": _read_csv(generation_dir / "generated_test_clean.csv"),
    }
    return {
        "untouched_train_rows_digest": _digest_json_list(_digest_rows(rows["train"], "train", target_ids, targeted=False)),
        "untouched_test_rows_digest": _digest_json_list(_digest_rows(rows["test"], "test", target_ids, targeted=False)),
        "targeted_parent_rows_digest": _digest_json_list(
            _digest_rows(rows["train"], "train", target_ids, targeted=True)
            + _digest_rows(rows["test"], "test", target_ids, targeted=True)
        ),
        "complete_parent_population_digest": _digest_json_list(
            _digest_rows(rows["train"], "train", set(), targeted=False)
            + _digest_rows(rows["test"], "test", set(), targeted=False)
        ),
    }


def _digest_rows(rows: list[dict[str, str]], split: str, target_ids: set[tuple[str, str]], *, targeted: bool) -> list[dict[str, Any]]:
    payload = []
    for row in rows:
        is_target = (split, row["review_id"]) in target_ids
        if is_target != targeted:
            continue
        payload.append(
            {
                "split": split,
                "review_id": row["review_id"],
                "generated_text_sha256": hashlib.sha256(row.get("text", "").encode("utf-8")).hexdigest(),
                "label": row.get("label", ""),
                "source": row.get("source", ""),
                "source_human_review_id": row.get("source_human_review_id", ""),
                "generator_backend": row.get("generator_backend", ""),
                "prompt_name": row.get("prompt_name", ""),
                "prompt_version": row.get("prompt_version", ""),
            }
        )
    return payload


def _target_selection_rule(cell_id: str) -> str:
    if cell_id in {"english_qwen3", "nepali_fs2_llama31"}:
        return "smoke2_unresolved_plus_two_16_50_zero_historical_inrange; ties by canonical_order_key"
    return "shortest_target_word_count, deterministic_median_target_word_count, longest_target_word_count; ties by canonical_order_key"


def _load_parent_attempts(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            attempt = json.loads(line)
            grouped[(attempt["split"], attempt["review_id"])].append(attempt)
    for attempts in grouped.values():
        attempts.sort(key=lambda item: int(item.get("attempt_number") or 0))
    return grouped


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _digest_json(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _digest_json_list(payload: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(repo_root: Path, path: Path) -> Path:
    return path if path.is_absolute() else repo_root / path


def _repo_relative(repo_root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return str(path)


def _readme() -> str:
    return """# Interim F1 Repair Smoke 3

`repair_v1_smoke3` is a noncanonical focused repair-generation smoke for the deterministic length-feedback retry mechanism. It covers the two smoke2 unresolved cells plus a Nepali ZS Qwen3 stress slice.

## Scientific contract

The length-feedback retry is a quality-control correction inside repair generation. It uses only generation-time validity information from the previous draft: parse status, language check, wrapper check, collision check, word count, target word count, and the original item-level allowed interval. It does not use detector predictions, judge outputs, F1, labels beyond the existing generation constraints, or any downstream outcome.

Attempt 1 remains the original production prompt. Attempts 2-5 receive deterministic feedback only when the previous parsed draft was otherwise valid but outside the original interval, or distinctness guidance when the previous draft collided. The five-attempt budget is unchanged, closest-valid/out-of-range fallback remains prohibited, and final repaired cells must still pass the unchanged integrity, length, and sanity gates.

It must write only to:

`unified_pipeline/runs/interim_f1_full_matrix_v2_repair_smoke3`

It must not be treated as the canonical repair output root:

`unified_pipeline/runs/interim_f1_full_matrix_v2_repair_v1`

Run only the Slurm array wrapper:

`sbatch unified_pipeline/scripts/slurm/interim_f1_repair_v1_smoke3_array.sbatch`

After completion, return the Slurm stdout/stderr logs plus each smoke cell's `generation/repair_completion.json`, `generation/repair_checkpoint.json`, `generation/repair_attempts_lenmatched.jsonl`, generated clean CSVs, and `config/repair_provenance.json`.
"""


if __name__ == "__main__":
    raise SystemExit(main())
