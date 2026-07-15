from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import ArtifactPaths
from .data.preprocess import normalize_text
from .data.schema import GeneratedReviewRow, load_generated_rows, write_generated_csv
from .generation.length_matching import count_chars, count_words
from .generation.parser import parse_generation_output
from .integrity.generated_text_wrappers import detect_generated_text_wrapper
from .integrity.language_checks import check_language_rows
from .repair_manifest import (
    FROZEN_CELL_IDS,
    REPAIR_VERSION,
    RepairManifestError,
    repair_seed,
)


SCHEMA_VERSION = 1
DEFAULT_ATTEMPT_BUDGET = 5
DEFAULT_REPAIR_ROUND = 1
RATIO_LOW = 0.90
RATIO_HIGH = 1.10
REPAIR_CONFIG_SCHEMA_VERSION = 1
REPAIR_ATTEMPT_LOG = "repair_attempts_lenmatched.jsonl"
CHECKPOINT_NAME = "repair_checkpoint.json"
COMPLETION_NAME = "repair_completion.json"
PROVENANCE_NAME = "repair_provenance.json"


class RepairGenerationError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class RepairGenerationConfig:
    repair_version: str = REPAIR_VERSION
    repair_round: int = DEFAULT_REPAIR_ROUND
    attempt_budget: int = DEFAULT_ATTEMPT_BUDGET
    output_format: str = "plain_text"
    review_field: str = "Review"
    length_ratio_low: float = RATIO_LOW
    length_ratio_high: float = RATIO_HIGH
    require_no_closest_valid_fallback: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPAIR_CONFIG_SCHEMA_VERSION,
            "repair_version": self.repair_version,
            "repair_round": self.repair_round,
            "attempt_budget": self.attempt_budget,
            "output_format": self.output_format,
            "review_field": self.review_field,
            "length_ratio_low": self.length_ratio_low,
            "length_ratio_high": self.length_ratio_high,
            "require_no_closest_valid_fallback": self.require_no_closest_valid_fallback,
        }

    @property
    def sha256(self) -> str:
        return _digest_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class RepairDryRun:
    cell_id: str
    parent_run_id: str
    new_run_id: str
    output_path: str
    target_counts: dict[str, int]
    untouched_counts: dict[str, int]
    acceptance_rules: dict[str, int]
    manifest_sha256: str
    config_sha256: str


@dataclass(frozen=True, slots=True)
class RepairResult:
    cell_id: str
    parent_run_id: str
    new_run_id: str
    output_path: Path
    completed_count: int
    unresolved: tuple[str, ...]
    repaired_population_hashes: dict[str, str]
    untouched_row_digests: dict[str, str]
    replacement_hashes: dict[str, str]
    outcome: str


FakeOrRealGenerator = Callable[[dict[str, Any], int, int], str]


def load_repair_config(path: Path | None = None) -> RepairGenerationConfig:
    if path is None:
        return RepairGenerationConfig()
    payload = _load_json(path)
    return RepairGenerationConfig(
        repair_version=str(payload.get("repair_version", REPAIR_VERSION)),
        repair_round=int(payload.get("repair_round", DEFAULT_REPAIR_ROUND)),
        attempt_budget=int(payload.get("attempt_budget", DEFAULT_ATTEMPT_BUDGET)),
        output_format=str(payload.get("output_format", "plain_text")),
        review_field=str(payload.get("review_field", "Review")),
        length_ratio_low=float(payload.get("length_ratio_low", RATIO_LOW)),
        length_ratio_high=float(payload.get("length_ratio_high", RATIO_HIGH)),
        require_no_closest_valid_fallback=bool(payload.get("require_no_closest_valid_fallback", True)),
    )


def dry_run_repair_generation(
    *,
    repo_root: Path,
    parent_matrix: Path,
    manifest_path: Path,
    cell_id: str,
    parent_output_root: Path,
    repair_output_root: Path,
    config: RepairGenerationConfig | None = None,
) -> RepairDryRun:
    context = _prepare_context(
        repo_root=repo_root,
        parent_matrix=parent_matrix,
        manifest_path=manifest_path,
        cell_id=cell_id,
        parent_output_root=parent_output_root,
        repair_output_root=repair_output_root,
        config=config or RepairGenerationConfig(),
        dry_run=True,
    )
    manifest = context["manifest"]
    generated = context["generated"]
    target_ids = context["target_ids"]
    untouched_counts = {
        split: len([row for row in rows if (split, row.review_id) not in target_ids])
        for split, rows in generated.items()
    }
    return RepairDryRun(
        cell_id=cell_id,
        parent_run_id=manifest["parent_run_id"],
        new_run_id=context["new_run_id"],
        output_path=str(context["new_run_root"]),
        target_counts=dict(manifest["target_counts"]),
        untouched_counts=untouched_counts,
        acceptance_rules=_acceptance_rule_counts(manifest["repair_entries"]),
        manifest_sha256=manifest["manifest_sha256"],
        config_sha256=context["config"].sha256,
    )


def run_repair_generation(
    *,
    repo_root: Path,
    parent_matrix: Path,
    manifest_path: Path,
    cell_id: str,
    parent_output_root: Path,
    repair_output_root: Path,
    generator: FakeOrRealGenerator | None,
    config: RepairGenerationConfig | None = None,
    stop_after_accepts: int | None = None,
) -> RepairResult:
    if generator is None:
        raise RepairGenerationError("repair generation requires an injected generator; CLI dry-run never loads real models")
    config = config or RepairGenerationConfig()
    context = _prepare_context(
        repo_root=repo_root,
        parent_matrix=parent_matrix,
        manifest_path=manifest_path,
        cell_id=cell_id,
        parent_output_root=parent_output_root,
        repair_output_root=repair_output_root,
        config=config,
        dry_run=False,
    )
    manifest = context["manifest"]
    generated = context["generated"]
    target_ids = context["target_ids"]
    entries = manifest["repair_entries"]
    new_run_root: Path = context["new_run_root"]
    artifacts = ArtifactPaths(new_run_root)
    _ensure_compatible_output_root(new_run_root, context["parent_run_root"], context["repair_output_root"])
    _copy_upstream_lineage_artifacts(context["parent_run_root"], new_run_root)
    _write_pending_stage_statuses(artifacts)

    checkpoint_path = artifacts.generation_dir / CHECKPOINT_NAME
    checkpoint = _load_checkpoint(checkpoint_path)
    _validate_checkpoint_identity(checkpoint, context)
    completed = _completed_from_checkpoint(checkpoint)
    replacement_rows: dict[tuple[str, str], GeneratedReviewRow] = {}
    replacement_hashes: dict[str, str] = {}
    for item in completed:
        key = (item["split"], item["review_id"])
        entry = context["entry_by_key"][key]
        parent_row = context["parent_by_key"][key]
        row = _replacement_row_from_checkpoint(item, parent_row, entry)
        replacement_rows[key] = row
        replacement_hashes[f"{key[0]}:{key[1]}"] = item["replacement_text_sha256"]

    forbidden = _build_forbidden_pool(context, completed_rows=replacement_rows)
    unresolved: list[str] = []
    accepted_since_start = 0
    attempt_log_path = artifacts.generation_dir / REPAIR_ATTEMPT_LOG
    attempt_log_path.parent.mkdir(parents=True, exist_ok=True)
    with attempt_log_path.open("a+", encoding="utf-8") as attempt_log:
        attempt_log.seek(0, os.SEEK_END)
        for entry in entries:
            key = (entry["split"], entry["review_id"])
            if key in replacement_rows:
                continue
            parent_row = context["parent_by_key"][key]
            item_accepted = False
            for attempt_number in range(1, config.attempt_budget + 1):
                seed = repair_seed(
                    base_seed=context["base_seed"],
                    matrix_cell_id=cell_id,
                    split=entry["split"],
                    review_id=entry["review_id"],
                    repair_version=config.repair_version,
                    repair_round=config.repair_round,
                    repair_attempt_number=attempt_number,
                )
                raw_output = generator(entry, seed, attempt_number)
                attempt = _evaluate_attempt(
                    entry=entry,
                    parent_row=parent_row,
                    raw_output=raw_output,
                    attempt_number=attempt_number,
                    seed=seed,
                    config=config,
                    language=context["language"],
                    forbidden=forbidden,
                )
                selected = not attempt["rejection_reasons"]
                attempt["selected_as_canonical_replacement"] = selected
                attempt_log_position = attempt_log.tell()
                attempt_log.write(json.dumps(attempt, ensure_ascii=False, sort_keys=True) + "\n")
                attempt_log.flush()
                os.fsync(attempt_log.fileno())
                if not selected:
                    continue
                row = _make_replacement_row(parent_row, entry, attempt, config)
                replacement_rows[key] = row
                text_hash = _sha256_text(row.text)
                replacement_hashes[f"{key[0]}:{key[1]}"] = text_hash
                forbidden[_normalized_text(row.text)] = f"replacement:{key[0]}:{key[1]}"
                completed.append(
                    {
                        "split": key[0],
                        "review_id": key[1],
                        "replacement_text": row.text,
                        "replacement_text_sha256": text_hash,
                        "replacement_row_sha256": _sha256_text(_canonical_json(row.to_dict())),
                        "attempt_log_position": attempt_log_position,
                        "attempt_number": attempt_number,
                        "seed": seed,
                        "manifest_sha256": manifest["manifest_sha256"],
                        "parent_generation_hashes": manifest["parent_generation_hashes"],
                        "config_sha256": config.sha256,
                        "seed_namespace": manifest["repair_seed_namespace"],
                    }
                )
                _write_checkpoint(checkpoint_path, context, completed, unresolved=[])
                accepted_since_start += 1
                item_accepted = True
                if stop_after_accepts is not None and accepted_since_start >= stop_after_accepts:
                    raise RepairGenerationError("simulated interruption after accepted repair")
                break
            if not item_accepted:
                unresolved.append(f"{entry['split']}:{entry['review_id']}")

    if unresolved:
        _write_checkpoint(checkpoint_path, context, completed, unresolved=unresolved)
        _write_completion_report(artifacts.generation_dir / COMPLETION_NAME, context, completed, unresolved, outcome="failed")
        return RepairResult(
            cell_id=cell_id,
            parent_run_id=manifest["parent_run_id"],
            new_run_id=context["new_run_id"],
            output_path=new_run_root,
            completed_count=len(completed),
            unresolved=tuple(unresolved),
            repaired_population_hashes={},
            untouched_row_digests={},
            replacement_hashes=replacement_hashes,
            outcome="failed",
        )

    merged = _merge_repaired_rows(generated, replacement_rows, target_ids)
    _verify_merged_population(context, merged)
    write_generated_csv(artifacts.generated_train_clean, merged["train"])
    write_generated_csv(artifacts.generated_test_clean, merged["test"])
    write_generated_csv(artifacts.generated_train_raw, merged["train"])
    write_generated_csv(artifacts.generated_test_raw, merged["test"])
    repaired_hashes = {
        "generated_train_clean": _sha256_file(artifacts.generated_train_clean),
        "generated_test_clean": _sha256_file(artifacts.generated_test_clean),
    }
    untouched_digests = _untouched_digests(merged, target_ids)
    _write_generation_summary(artifacts.generation_summary, context, len(completed), repaired_hashes)
    _write_completion_report(artifacts.generation_dir / COMPLETION_NAME, context, completed, unresolved, outcome="success")
    _write_repair_provenance(artifacts.config_dir / PROVENANCE_NAME, context, completed, repaired_hashes, untouched_digests, outcome="success")
    _atomic_write_text(artifacts.stage_status_path("generation"), "complete\n")
    return RepairResult(
        cell_id=cell_id,
        parent_run_id=manifest["parent_run_id"],
        new_run_id=context["new_run_id"],
        output_path=new_run_root,
        completed_count=len(completed),
        unresolved=(),
        repaired_population_hashes=repaired_hashes,
        untouched_row_digests=untouched_digests,
        replacement_hashes=replacement_hashes,
        outcome="success",
    )


def _prepare_context(
    *,
    repo_root: Path,
    parent_matrix: Path,
    manifest_path: Path,
    cell_id: str,
    parent_output_root: Path,
    repair_output_root: Path,
    config: RepairGenerationConfig,
    dry_run: bool,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    parent_matrix = _resolve(repo_root, parent_matrix)
    manifest_path = _resolve(repo_root, manifest_path)
    parent_output_root = _resolve(repo_root, parent_output_root)
    repair_output_root = _resolve(repo_root, repair_output_root)
    if cell_id in FROZEN_CELL_IDS:
        raise RepairGenerationError(f"frozen control cannot be repaired: {cell_id}")
    matrix = _load_json(parent_matrix)
    manifest = _load_json(manifest_path)
    if manifest.get("matrix_cell_id") != cell_id:
        raise RepairGenerationError(f"manifest/cell mismatch: {manifest.get('matrix_cell_id')} != {cell_id}")
    if manifest.get("repair_version") != config.repair_version:
        raise RepairGenerationError("repair config version does not match manifest")
    if manifest.get("parent_matrix_sha256") != _sha256_file(parent_matrix):
        raise RepairGenerationError("parent matrix hash mismatch")
    if manifest.get("manifest_sha256") != _digest_json({k: v for k, v in manifest.items() if k != "manifest_sha256"}):
        raise RepairGenerationError("manifest payload hash mismatch")
    cells = {cell["cell_id"]: cell for cell in matrix.get("cells", [])}
    if cell_id not in cells:
        raise RepairGenerationError(f"unknown cell: {cell_id}")
    cell = cells[cell_id]
    if str(cell.get("run_id")) != str(manifest["parent_run_id"]):
        raise RepairGenerationError("matrix run_id does not match manifest parent_run_id")
    parent_run_root = parent_output_root / str(manifest["parent_run_id"])
    parent_artifacts = ArtifactPaths(parent_run_root)
    _verify_parent_hashes(parent_artifacts, manifest)
    generated = {
        "train": list(load_generated_rows(parent_artifacts.generated_train_clean, allow_blank_text=True)),
        "test": list(load_generated_rows(parent_artifacts.generated_test_clean, allow_blank_text=True)),
    }
    entry_by_key = {(entry["split"], entry["review_id"]): entry for entry in manifest["repair_entries"]}
    if len(entry_by_key) != len(manifest["repair_entries"]):
        raise RepairGenerationError("duplicate repair entries in manifest")
    target_ids = set(entry_by_key)
    parent_by_key = {(split, row.review_id): row for split, rows in generated.items() for row in rows}
    for key, entry in entry_by_key.items():
        if key not in parent_by_key:
            raise RepairGenerationError(f"manifest target not found in parent generated rows: {key}")
        if _sha256_text(parent_by_key[key].text) != entry["original_generated_text_sha256"]:
            raise RepairGenerationError(f"target original hash mismatch: {key}")
    if int(manifest["target_counts"]["total"]) != len(target_ids):
        raise RepairGenerationError("target-count mismatch")
    _verify_untouched_digest(manifest, generated, target_ids)
    _verify_model_prompt_contract(cell, manifest)
    if repair_output_root == parent_output_root or _is_relative_to(repair_output_root, parent_run_root):
        raise RepairGenerationError("repair output root cannot equal or nest inside the parent run")
    new_run_id = f"{cell_id}_{config.repair_version}"
    if str(manifest["parent_run_id"]).startswith("interim_f1_"):
        new_run_id = f"{str(manifest['parent_run_id']).rsplit('_v2', 1)[0]}_{config.repair_version}"
    new_run_root = repair_output_root / new_run_id
    if dry_run and repair_output_root.exists():
        # Dry-run may inspect an existing unrelated root only if the cell run does not exist.
        if new_run_root.exists():
            raise RepairGenerationError(f"repair run already exists during dry-run: {new_run_root}")
    if not dry_run and new_run_root.exists():
        _validate_existing_repair_run(new_run_root, manifest, config)
    return {
        "repo_root": repo_root,
        "matrix": matrix,
        "cell": cell,
        "cell_id": cell_id,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "parent_output_root": parent_output_root,
        "parent_run_root": parent_run_root,
        "repair_output_root": repair_output_root,
        "new_run_id": new_run_id,
        "new_run_root": new_run_root,
        "generated": generated,
        "target_ids": target_ids,
        "entry_by_key": entry_by_key,
        "parent_by_key": parent_by_key,
        "config": config,
        "base_seed": int(((manifest.get("repair_seed_namespace") or {}).get("base_experiment_seed")) or 0),
        "language": str(cell.get("language") or ""),
        "started_at": _now(),
        "command": " ".join(sys.argv),
    }


def _evaluate_attempt(
    *,
    entry: dict[str, Any],
    parent_row: GeneratedReviewRow,
    raw_output: str,
    attempt_number: int,
    seed: int,
    config: RepairGenerationConfig,
    language: str,
    forbidden: Mapping[str, str],
) -> dict[str, Any]:
    parsed = parse_generation_output(raw_output, output_format=config.output_format, review_field=config.review_field)
    text = parsed.text if parsed.parsed_ok else ""
    actual = count_words(text, language=language)
    target = float(entry.get("target_word_count") or 0)
    ratio = actual / target if target > 0 else None
    row = _attempt_row(parent_row, entry, raw_output, parsed.parsed_ok, text, attempt_number, parsed.metadata_json)
    language_result = check_language_rows([row], language=language)[0]
    wrapper = detect_generated_text_wrapper(row)
    normalized = _normalized_text(text)
    original_normalized = _normalized_text(parent_row.text)
    rejection: list[str] = []
    if not parsed.parsed_ok:
        rejection.append("parse_failure")
    if not text.strip():
        rejection.append("blank_output")
    if language_result.language_check_pass is False:
        rejection.append("wrong_language")
    if wrapper is not None:
        rejection.append("wrapper_invalid")
    if target <= 0:
        rejection.append("invalid_target_length")
    elif ratio is None or ratio < config.length_ratio_low or ratio > config.length_ratio_high:
        rejection.append("length_ratio_out_of_range")
    if normalized and normalized == original_normalized:
        rejection.append("reproduces_original_invalid_text")
    if normalized and normalized in forbidden:
        rejection.append("text_collision:" + forbidden[normalized])
    return {
        "schema_version": SCHEMA_VERSION,
        "repair_version": config.repair_version,
        "repair_round": config.repair_round,
        "matrix_cell_id": entry["matrix_cell_id"],
        "parent_run_id": entry["parent_run_id"],
        "split": entry["split"],
        "review_id": entry["review_id"],
        "attempt_number": attempt_number,
        "seed": seed,
        "raw_output": raw_output,
        "parsed_ok": parsed.parsed_ok,
        "parsed_text": text if parsed.parsed_ok else "",
        "parsed_metadata_json": parsed.metadata_json,
        "language_check_pass": language_result.language_check_pass,
        "wrapper_pass": wrapper is None,
        "wrapper_reasons": list(wrapper.reasons) if wrapper else [],
        "actual_word_count": actual,
        "target_word_count": target,
        "actual_target_ratio": ratio,
        "length_rule": _length_rule_for_entry(entry),
        "collision_pass": not any(reason.startswith("text_collision:") for reason in rejection),
        "rejection_reasons": rejection,
    }


def _make_replacement_row(
    parent_row: GeneratedReviewRow,
    entry: dict[str, Any],
    attempt: dict[str, Any],
    config: RepairGenerationConfig,
) -> GeneratedReviewRow:
    metadata = parent_row.metadata_dict()
    metadata.update(
        {
            "repair_version": config.repair_version,
            "repair_round": config.repair_round,
            "repair_attempt_number": attempt["attempt_number"],
            "repair_seed": attempt["seed"],
            "repair_reasons": entry["repair_reasons"],
            "actual_word_count": attempt["actual_word_count"],
            "actual_char_count": count_chars(attempt["parsed_text"]),
            "current_actual_target_ratio": attempt["actual_target_ratio"],
            "length_match_final_status": "repair_in_range",
            "parsed_ok": True,
            "rejection_reason": None,
        }
    )
    return GeneratedReviewRow(
        review_id=parent_row.review_id,
        source_human_review_id=parent_row.source_human_review_id,
        text=attempt["parsed_text"],
        label=parent_row.label,
        split=parent_row.split,
        language=parent_row.language,
        domain=parent_row.domain,
        sentiment=parent_row.sentiment,
        source=parent_row.source,
        generator_backend=parent_row.generator_backend,
        prompt_name=parent_row.prompt_name,
        prompt_version=parent_row.prompt_version,
        generation_attempt=int(parent_row.generation_attempt) + int(attempt["attempt_number"]),
        raw_output=attempt["raw_output"],
        parsed_ok=True,
        metadata_json=json.dumps(metadata, ensure_ascii=False, sort_keys=True),
    )


def _attempt_row(
    parent_row: GeneratedReviewRow,
    entry: dict[str, Any],
    raw_output: str,
    parsed_ok: bool,
    text: str,
    attempt_number: int,
    metadata_json: str,
) -> GeneratedReviewRow:
    del entry
    return GeneratedReviewRow(
        review_id=parent_row.review_id,
        source_human_review_id=parent_row.source_human_review_id,
        text=text,
        label=parent_row.label,
        split=parent_row.split,
        language=parent_row.language,
        domain=parent_row.domain,
        sentiment=parent_row.sentiment,
        source=parent_row.source,
        generator_backend=parent_row.generator_backend,
        prompt_name=parent_row.prompt_name,
        prompt_version=parent_row.prompt_version,
        generation_attempt=attempt_number,
        raw_output=raw_output,
        parsed_ok=parsed_ok,
        metadata_json=metadata_json,
    )


def _merge_repaired_rows(
    generated: dict[str, list[GeneratedReviewRow]],
    replacement_rows: dict[tuple[str, str], GeneratedReviewRow],
    target_ids: set[tuple[str, str]],
) -> dict[str, list[GeneratedReviewRow]]:
    missing = sorted(target_ids - set(replacement_rows))
    if missing:
        raise RepairGenerationError(f"cannot materialize canonical population with unresolved targets: {missing}")
    merged: dict[str, list[GeneratedReviewRow]] = {}
    for split, rows in generated.items():
        out: list[GeneratedReviewRow] = []
        for row in rows:
            out.append(replacement_rows.get((split, row.review_id), row))
        merged[split] = out
    return merged


def _verify_merged_population(context: dict[str, Any], merged: dict[str, list[GeneratedReviewRow]]) -> None:
    target_ids = context["target_ids"]
    parent = context["generated"]
    for split in ("train", "test"):
        parent_ids = [row.review_id for row in parent[split]]
        merged_ids = [row.review_id for row in merged[split]]
        if parent_ids != merged_ids:
            raise RepairGenerationError(f"merged {split} review IDs/order changed")
        for parent_row, merged_row in zip(parent[split], merged[split]):
            key = (split, parent_row.review_id)
            if key not in target_ids and parent_row.to_dict() != merged_row.to_dict():
                raise RepairGenerationError(f"untouched row changed: {split}:{parent_row.review_id}")


def _build_forbidden_pool(context: dict[str, Any], *, completed_rows: dict[tuple[str, str], GeneratedReviewRow]) -> dict[str, str]:
    pool: dict[str, str] = {}
    parent_artifacts = ArtifactPaths(context["parent_run_root"])
    for split_path in (parent_artifacts.train_split, parent_artifacts.test_split, parent_artifacts.exemplar_split):
        if not split_path.exists():
            continue
        for row in _read_csv(split_path):
            normalized = _normalized_text(row.get("text", ""))
            if normalized:
                pool[normalized] = f"human:{split_path.name}:{row.get('review_id', '')}"
    for split, rows in context["generated"].items():
        for row in rows:
            key = (split, row.review_id)
            if key in context["target_ids"]:
                continue
            normalized = _normalized_text(row.text)
            if normalized:
                pool[normalized] = f"untouched_generated:{split}:{row.review_id}"
    for key, row in completed_rows.items():
        normalized = _normalized_text(row.text)
        if normalized:
            pool[normalized] = f"replacement:{key[0]}:{key[1]}"
    return pool


def _copy_upstream_lineage_artifacts(parent_run_root: Path, new_run_root: Path) -> None:
    parent_artifacts = ArtifactPaths(parent_run_root)
    new_artifacts = ArtifactPaths(new_run_root)
    for src, dst in (
        (parent_artifacts.train_split, new_artifacts.train_split),
        (parent_artifacts.test_split, new_artifacts.test_split),
        (parent_artifacts.exemplar_split, new_artifacts.exemplar_split),
        (parent_artifacts.split_summary, new_artifacts.split_summary),
        (parent_artifacts.resolved_config, new_artifacts.resolved_config),
        (parent_artifacts.cli_command, new_artifacts.cli_command),
        (parent_artifacts.provenance, new_artifacts.config_dir / "parent_provenance.json"),
        (parent_artifacts.generation_attempts_lenmatched, new_artifacts.generation_dir / "parent_generation_attempts_lenmatched.jsonl"),
    ):
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)


def _write_pending_stage_statuses(artifacts: ArtifactPaths) -> None:
    for stage in ("integrity", "sanity", "eval_inputs", "tfidf_lr_word", "tfidf_lr_char", "aggregate", "verification"):
        _atomic_write_text(artifacts.stage_status_path(stage), "pending_not_run_after_repair_generation\n")


def _write_generation_summary(path: Path, context: dict[str, Any], completed_count: int, hashes: dict[str, str]) -> None:
    payload = {
        "stage": "repair_generation",
        "status": "complete",
        "cell_id": context["cell_id"],
        "parent_run_id": context["manifest"]["parent_run_id"],
        "repair_version": context["config"].repair_version,
        "completed_repair_count": completed_count,
        "repaired_population_hashes": hashes,
    }
    _atomic_write_text(path, _yamlish(payload))


def _write_completion_report(path: Path, context: dict[str, Any], completed: list[dict[str, Any]], unresolved: list[str], *, outcome: str) -> None:
    payload = _identity_payload(context)
    payload.update(
        {
            "outcome": outcome,
            "completed_count": len(completed),
            "unresolved_count": len(unresolved),
            "unresolved": unresolved,
            "completed": completed,
            "completed_at": _now(),
        }
    )
    _atomic_write_json(path, payload)


def _write_repair_provenance(
    path: Path,
    context: dict[str, Any],
    completed: list[dict[str, Any]],
    repaired_hashes: dict[str, str],
    untouched_digests: dict[str, str],
    *,
    outcome: str,
) -> None:
    manifest = context["manifest"]
    payload = _identity_payload(context)
    payload.update(
        {
            "schema_version": SCHEMA_VERSION,
            "outcome": outcome,
            "completed_count": len(completed),
            "unresolved_count": 0,
            "untouched_row_digests": untouched_digests,
            "repaired_population_hashes": repaired_hashes,
            "target_counts": manifest["target_counts"],
            "parent_generation_hashes": manifest["parent_generation_hashes"],
            "parent_attempt_log_hash": manifest["parent_generation_hashes"].get("generation_attempts_lenmatched"),
            "generator": manifest.get("generator"),
            "code": _git_identity(context["repo_root"]),
            "runtime": {"python": sys.version, "cuda_used": False, "model_loaded": False},
            "execution_command": context["command"],
            "completed_at": _now(),
            "downstream_validation": "not_run",
        }
    )
    _atomic_write_json(path, payload)


def _write_checkpoint(path: Path, context: dict[str, Any], completed: list[dict[str, Any]], *, unresolved: list[str]) -> None:
    payload = _identity_payload(context)
    payload.update(
        {
            "completed": completed,
            "completed_count": len(completed),
            "unresolved": unresolved,
            "updated_at": _now(),
        }
    )
    _atomic_write_json(path, payload)


def _load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return _load_json(path)


def _validate_checkpoint_identity(checkpoint: dict[str, Any] | None, context: dict[str, Any]) -> None:
    if checkpoint is None:
        return
    expected = _identity_payload(context)
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RepairGenerationError(f"checkpoint identity mismatch for {key}")


def _completed_from_checkpoint(checkpoint: dict[str, Any] | None) -> list[dict[str, Any]]:
    if checkpoint is None:
        return []
    completed = checkpoint.get("completed", [])
    if not isinstance(completed, list):
        raise RepairGenerationError("checkpoint completed payload must be a list")
    return [dict(item) for item in completed]


def _replacement_row_from_checkpoint(
    item: dict[str, Any],
    parent_row: GeneratedReviewRow,
    entry: dict[str, Any],
) -> GeneratedReviewRow:
    text = str(item["replacement_text"])
    if _sha256_text(text) != item["replacement_text_sha256"]:
        raise RepairGenerationError(f"checkpoint replacement hash mismatch: {item['split']}:{item['review_id']}")
    metadata = parent_row.metadata_dict()
    metadata.update(
        {
            "repair_version": entry["repair_version"],
            "repair_round": DEFAULT_REPAIR_ROUND,
            "repair_attempt_number": item["attempt_number"],
            "repair_seed": item["seed"],
            "repair_reasons": entry["repair_reasons"],
            "length_match_final_status": "repair_in_range",
            "actual_word_count": count_words(text),
            "actual_char_count": count_chars(text),
            "current_actual_target_ratio": count_words(text) / float(entry["target_word_count"]),
            "parsed_ok": True,
            "rejection_reason": None,
        }
    )
    return GeneratedReviewRow(
        review_id=parent_row.review_id,
        source_human_review_id=parent_row.source_human_review_id,
        text=text,
        label=parent_row.label,
        split=parent_row.split,
        language=parent_row.language,
        domain=parent_row.domain,
        sentiment=parent_row.sentiment,
        source=parent_row.source,
        generator_backend=parent_row.generator_backend,
        prompt_name=parent_row.prompt_name,
        prompt_version=parent_row.prompt_version,
        generation_attempt=int(parent_row.generation_attempt) + int(item["attempt_number"]),
        raw_output=text,
        parsed_ok=True,
        metadata_json=json.dumps(metadata, ensure_ascii=False, sort_keys=True),
    )


def _identity_payload(context: dict[str, Any]) -> dict[str, Any]:
    manifest = context["manifest"]
    config = context["config"]
    return {
        "repair_schema_version": SCHEMA_VERSION,
        "repair_version": config.repair_version,
        "repair_round": config.repair_round,
        "cell_id": context["cell_id"],
        "parent_run_id": manifest["parent_run_id"],
        "new_run_id": context["new_run_id"],
        "parent_matrix": manifest["parent_matrix"],
        "parent_matrix_sha256": manifest["parent_matrix_sha256"],
        "manifest_path": _repo_relative(context["repo_root"], context["manifest_path"]),
        "manifest_sha256": manifest["manifest_sha256"],
        "parent_generation_hashes": manifest["parent_generation_hashes"],
        "repair_config": config.to_dict(),
        "repair_config_sha256": config.sha256,
        "seed_namespace": manifest["repair_seed_namespace"],
    }


def _verify_parent_hashes(artifacts: ArtifactPaths, manifest: dict[str, Any]) -> None:
    checks = {
        "generated_train_clean": artifacts.generated_train_clean,
        "generated_test_clean": artifacts.generated_test_clean,
        "generation_attempts_lenmatched": artifacts.generation_attempts_lenmatched,
    }
    for key, path in checks.items():
        expected = manifest["parent_generation_hashes"].get(key)
        if expected and _sha256_file(path) != expected:
            raise RepairGenerationError(f"parent hash mismatch for {key}")


def _verify_untouched_digest(manifest: dict[str, Any], generated: dict[str, list[GeneratedReviewRow]], target_ids: set[tuple[str, str]]) -> None:
    digests = _untouched_digests(generated, target_ids)
    expected = manifest["digests"]
    if digests["untouched_train_rows_digest"] != expected["untouched_train_rows_digest"]:
        raise RepairGenerationError("untouched train digest mismatch")
    if digests["untouched_test_rows_digest"] != expected["untouched_test_rows_digest"]:
        raise RepairGenerationError("untouched test digest mismatch")
    if _complete_population_digest(generated) != expected["complete_parent_population_digest"]:
        raise RepairGenerationError("complete parent population digest mismatch")


def _untouched_digests(rows: dict[str, list[GeneratedReviewRow]], target_ids: set[tuple[str, str]]) -> dict[str, str]:
    train = _digest_json(_digest_rows(rows["train"], "train", target_ids, targeted=False))
    test = _digest_json(_digest_rows(rows["test"], "test", target_ids, targeted=False))
    targeted = _digest_json(
        _digest_rows(rows["train"], "train", target_ids, targeted=True)
        + _digest_rows(rows["test"], "test", target_ids, targeted=True)
    )
    complete = _complete_population_digest(rows)
    return {
        "untouched_train_rows_digest": train,
        "untouched_test_rows_digest": test,
        "targeted_parent_rows_digest": targeted,
        "complete_parent_population_digest": complete,
    }


def _digest_rows(rows: list[GeneratedReviewRow], split: str, target_ids: set[tuple[str, str]], *, targeted: bool) -> list[dict[str, Any]]:
    payload = []
    for row in rows:
        is_target = (split, row.review_id) in target_ids
        if is_target != targeted:
            continue
        payload.append(
            {
                "split": split,
                "review_id": row.review_id,
                "generated_text_sha256": _sha256_text(row.text),
                "label": row.label,
                "source": row.source,
                "source_human_review_id": row.source_human_review_id,
                "generator_backend": row.generator_backend,
                "prompt_name": row.prompt_name,
                "prompt_version": row.prompt_version,
            }
        )
    return payload


def _complete_population_digest(rows: dict[str, list[GeneratedReviewRow]]) -> str:
    return _digest_json(
        _digest_rows(rows["train"], "train", set(), targeted=False)
        + _digest_rows(rows["test"], "test", set(), targeted=False)
    )


def _verify_model_prompt_contract(cell: dict[str, Any], manifest: dict[str, Any]) -> None:
    generator = manifest.get("generator") or {}
    if generator.get("backend") and str(generator.get("backend")) != str(cell.get("generator_backend")):
        raise RepairGenerationError("generator backend mismatch")
    prompt_config = generator.get("prompt_config")
    if prompt_config and cell.get("gen_prompt_config") and str(prompt_config) != str(cell.get("gen_prompt_config")):
        raise RepairGenerationError("prompt config mismatch")


def _validate_existing_repair_run(new_run_root: Path, manifest: dict[str, Any], config: RepairGenerationConfig) -> None:
    artifacts = ArtifactPaths(new_run_root)
    checkpoint = _load_checkpoint(artifacts.generation_dir / CHECKPOINT_NAME)
    if checkpoint is None:
        raise RepairGenerationError(f"pre-existing incompatible repair run: {new_run_root}")
    if checkpoint.get("manifest_sha256") != manifest["manifest_sha256"] or checkpoint.get("repair_config_sha256") != config.sha256:
        raise RepairGenerationError("pre-existing repair run has incompatible manifest/config identity")


def _ensure_compatible_output_root(new_run_root: Path, parent_run_root: Path, repair_output_root: Path) -> None:
    if new_run_root == parent_run_root or _is_relative_to(new_run_root, parent_run_root):
        raise RepairGenerationError("new repair run cannot be inside parent run")
    repair_output_root.mkdir(parents=True, exist_ok=True)


def _acceptance_rule_counts(entries: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(_length_rule_for_entry(entry) for entry in entries))


def _length_rule_for_entry(entry: dict[str, Any]) -> str:
    reasons = set(entry.get("repair_reasons") or [])
    if "outside_individual_length_ratio_band_0.90_1.10" in reasons or "closest_valid_out_of_range" in reasons:
        return "strict_ratio_band_0.90_1.10"
    return "strict_original_item_range_no_closest_fallback"


def _normalized_text(value: Any) -> str:
    return (normalize_text(value) or "").casefold()


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise RepairGenerationError(f"expected JSON object: {path}")
    return payload


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    _atomic_write_text(path, data)


def _atomic_write_text(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest_json(payload: Any) -> str:
    return _sha256_text(_canonical_json(payload))


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _resolve(repo_root: Path, path: Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path.resolve()
    return (repo_root / path).resolve()


def _repo_relative(repo_root: Path, path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _yamlish(payload: Mapping[str, Any]) -> str:
    return "\n".join(f"{key}: {json.dumps(value, ensure_ascii=False, sort_keys=True)}" for key, value in payload.items()) + "\n"


def _git_identity(repo_root: Path) -> dict[str, Any]:
    import subprocess

    def run(args: list[str]) -> str | None:
        try:
            return subprocess.check_output(["git", *args], cwd=repo_root, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    status = run(["status", "--short"])
    return {
        "commit": run(["rev-parse", "HEAD"]),
        "branch": run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(status),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate or run manifest-driven interim F1 repair generation.")
    parser.add_argument("--parent-matrix", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--parent-output-root", required=True)
    parser.add_argument("--repair-output-root", required=True)
    parser.add_argument("--repair-config")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without creating output or loading a model.")
    args = parser.parse_args(argv)
    repo_root = Path.cwd()
    config = load_repair_config(Path(args.repair_config)) if args.repair_config else RepairGenerationConfig()
    if not args.dry_run:
        raise RepairGenerationError("CLI currently supports dry-run only; real generators must be injected by tests or a future runner")
    result = dry_run_repair_generation(
        repo_root=repo_root,
        parent_matrix=Path(args.parent_matrix),
        manifest_path=Path(args.manifest),
        cell_id=args.cell_id,
        parent_output_root=Path(args.parent_output_root),
        repair_output_root=Path(args.repair_output_root),
        config=config,
    )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
