from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from .artifacts import ArtifactPaths
from .data.schema import (
    GENERATED_COLUMNS,
    GeneratedIntegrityRow,
    GeneratedReviewRow,
    load_canonical_rows,
    load_generated_rows,
    write_generated_csv,
)
from .repair_generation import count_words
from .sanity.length import LengthObservation, build_distribution_test_row, summarize_length_observations
from .sanity.repetition import normalized_text, summarize_repetition_rows
from .sanity.runner import _build_gate_summary, build_duplicate_template_report_rows


DEFAULT_EXPECTED_MAPPING_HASH = "f5f4da52024c1fcd6bd7844e6e1cd4db916bc1c7b15573090e4661a6bc5369f7"
FINAL_MATRIX_VERSION = "final_matrix_v1"
FINAL_RUN_SUFFIX = "final_matrix_v1"
FINAL_AUGMENTATION_ATTEMPTS = "final_augmentation1_attempts.jsonl"
REPAIR_ATTEMPTS = "repair_attempts_lenmatched.jsonl"
REPAIR_CHECKPOINT = "repair_checkpoint.json"

FINAL_CELL_ORDER = (
    "english_llama31",
    "english_qwen3",
    "english_qwen35",
    "nepali_fs2_llama31",
    "nepali_fs2_qwen3",
    "nepali_fs2_qwen35",
    "nepali_zs_llama31",
    "nepali_zs_qwen3",
    "nepali_zs_qwen35",
)

FINAL_AUGMENTED_CELLS = (
    "english_qwen3",
    "nepali_fs2_llama31",
    "nepali_zs_qwen3",
    "nepali_fs2_qwen35",
)


class FinalSelectionError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Candidate:
    cell_id: str
    split: str
    review_id: str
    kind: str
    row: GeneratedReviewRow
    current: bool
    in_interval: bool
    interval_distance: int
    target_distance: int
    repair_round: int
    attempt_number: int
    seed: int
    lineage: str
    selection_reason: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return (self.split, self.review_id)

    @property
    def text_sha256(self) -> str:
        return sha256_text(self.row.text)

    @property
    def normalized_sha256(self) -> str:
        return sha256_text(normalized_text(self.row.text))

    @property
    def word_count(self) -> int:
        return count_words(self.row.text)


@dataclass(slots=True)
class CellInventory:
    cell_id: str
    parent_run_id: str
    final_run_id: str
    parent_run_root: Path
    repair_run_root: Path
    final_run_root: Path
    parent_rows: dict[str, list[GeneratedReviewRow]]
    parent_by_key: dict[tuple[str, str], GeneratedReviewRow]
    target_ids: set[tuple[str, str]]
    candidates: dict[tuple[str, str], list[Candidate]]
    authorized_change_ids: set[tuple[str, str]] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class SelectionResult:
    selected: dict[str, dict[tuple[str, str], Candidate]]
    inventories: dict[str, CellInventory]
    mapping: tuple[dict[str, Any], ...]
    mapping_hash: str
    candidate_count: int
    final_augmentation_selected_count: int
    changed_from_current_count: int
    closest_valid_count: int
    cell_reports: dict[str, dict[str, Any]]


def sha256_text(value: Any) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_yaml(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise FinalSelectionError("PyYAML is required to load resolved configs")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(payload or {})


def dump_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if yaml is None:
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return
    path.write_text(yaml.safe_dump(dict(payload), sort_keys=False, allow_unicode=True), encoding="utf-8")


def final_run_id(cell_id: str) -> str:
    return f"interim_f1_{cell_id}_{FINAL_RUN_SUFFIX}"


def parent_run_id(cell_id: str) -> str:
    return f"interim_f1_{cell_id}_v2"


def repair_run_id(cell_id: str) -> str:
    return f"interim_f1_{cell_id}_repair_v1"


def compute_final_selection(
    *,
    repo_root: Path,
    parent_output_root: Path,
    repair_root: Path,
    final_root: Path,
    manifest_dir: Path,
    augmentation_spec_dir: Path,
) -> SelectionResult:
    inventories = {
        cell_id: build_cell_inventory(
            cell_id=cell_id,
            parent_output_root=parent_output_root,
            repair_root=repair_root,
            final_root=final_root,
            manifest_dir=manifest_dir,
            augmentation_spec_dir=augmentation_spec_dir,
        )
        for cell_id in FINAL_CELL_ORDER
    }
    selected = {
        cell_id: initial_selection(inventory, augmentation_spec_dir=augmentation_spec_dir)
        for cell_id, inventory in inventories.items()
    }

    resolve_integrity_conflicts(selected, inventories)
    resolve_length_gates(selected, inventories)

    cell_reports = {
        cell_id: verify_selected_cell(inventory, selected[cell_id])
        for cell_id, inventory in inventories.items()
    }
    mapping = tuple(build_mapping_rows(inventories, selected))
    mapping_hash = sha256_text(json.dumps(mapping, sort_keys=True, ensure_ascii=False))
    selected_targets = [
        candidate
        for cell_id, inventory in inventories.items()
        for key, candidate in selected[cell_id].items()
        if key in inventory.target_ids
    ]
    return SelectionResult(
        selected=selected,
        inventories=inventories,
        mapping=mapping,
        mapping_hash=mapping_hash,
        candidate_count=sum(len(items) for inventory in inventories.values() for items in inventory.candidates.values()),
        final_augmentation_selected_count=sum(1 for item in selected_targets if item.kind == "augmentation_attempt"),
        changed_from_current_count=sum(1 for item in selected_targets if not item.current),
        closest_valid_count=sum(1 for item in selected_targets if not item.in_interval),
        cell_reports=cell_reports,
    )


def build_cell_inventory(
    *,
    cell_id: str,
    parent_output_root: Path,
    repair_root: Path,
    final_root: Path,
    manifest_dir: Path,
    augmentation_spec_dir: Path,
) -> CellInventory:
    parent_root = parent_output_root / parent_run_id(cell_id)
    repair_run_root = repair_root / repair_run_id(cell_id)
    parent_rows = {
        split: list(load_generated_rows(parent_root / "generation" / f"generated_{split}_clean.csv", allow_blank_text=True))
        for split in ("train", "test")
    }
    parent_by_key = {(split, row.review_id): row for split, rows in parent_rows.items() for row in rows}
    manifest_path = manifest_dir / f"{cell_id}.repair_manifest.json"
    target_ids: set[tuple[str, str]] = set()
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        target_ids = {(str(entry["split"]), str(entry["review_id"])) for entry in manifest.get("repair_entries", [])}
    augmentation_ids: set[tuple[str, str]] = set()
    augmentation_path = augmentation_spec_dir / f"{cell_id}.augmentation_manifest.json"
    if augmentation_path.exists():
        augmentation = load_json(augmentation_path)
        augmentation_ids = {
            (str(entry["split"]), str(entry["review_id"]))
            for entry in augmentation.get("augmentation_entries", [])
        }
    candidates: dict[tuple[str, str], list[Candidate]] = defaultdict(list)
    load_repair_candidates(cell_id, repair_run_root, parent_by_key, candidates)
    for key, items in list(candidates.items()):
        candidates[key] = dedupe_candidates(items)
    return CellInventory(
        cell_id=cell_id,
        parent_run_id=parent_run_id(cell_id),
        final_run_id=final_run_id(cell_id),
        parent_run_root=parent_root,
        repair_run_root=repair_run_root,
        final_run_root=final_root / final_run_id(cell_id),
        parent_rows=parent_rows,
        parent_by_key=parent_by_key,
        target_ids=target_ids,
        authorized_change_ids=target_ids | augmentation_ids,
        candidates=dict(candidates),
    )


def load_repair_candidates(
    cell_id: str,
    repair_run_root: Path,
    parent_by_key: Mapping[tuple[str, str], GeneratedReviewRow],
    candidates: dict[tuple[str, str], list[Candidate]],
) -> None:
    if not repair_run_root.exists():
        return
    checkpoint_path = repair_run_root / "generation" / REPAIR_CHECKPOINT
    if checkpoint_path.exists():
        checkpoint = load_json(checkpoint_path)
        for item in checkpoint.get("completed") or []:
            key = (str(item["split"]), str(item["review_id"]))
            text = str(item.get("replacement_text") or "")
            if key not in parent_by_key or not text:
                continue
            candidates[key].append(
                candidate_from_text(
                    cell_id=cell_id,
                    key=key,
                    parent_row=parent_by_key[key],
                    kind="accepted",
                    text=text,
                    raw_output=text,
                    current=True,
                    in_interval=True,
                    interval_distance=0,
                    target_distance=0,
                    repair_round=int(item.get("repair_round", 1)),
                    attempt_number=int(item.get("cumulative_attempt_number") or item.get("attempt_number") or 1),
                    seed=int(item.get("seed") or 0),
                    lineage=(
                        f"{cell_id}:accepted:{key[0]}:{key[1]}:"
                        f"r{item.get('repair_round', 1)}:a{item.get('cumulative_attempt_number') or item.get('attempt_number')}"
                    ),
                )
            )
    for attempt in read_jsonl(repair_run_root / "generation" / REPAIR_ATTEMPTS):
        if not mandatory_valid_attempt(attempt):
            continue
        key = (str(attempt["split"]), str(attempt["review_id"]))
        if key not in parent_by_key:
            continue
        candidates[key].append(candidate_from_attempt(cell_id, key, parent_by_key[key], attempt, kind="repair_attempt"))
    for attempt in read_jsonl(repair_run_root / "generation" / FINAL_AUGMENTATION_ATTEMPTS):
        if not mandatory_valid_attempt(attempt) or not bool(attempt.get("selected_as_augmentation_candidate")):
            continue
        key = (str(attempt["split"]), str(attempt["review_id"]))
        if key not in parent_by_key:
            continue
        candidates[key].append(
            candidate_from_attempt(cell_id, key, parent_by_key[key], attempt, kind="augmentation_attempt")
        )


def mandatory_valid_attempt(attempt: Mapping[str, Any]) -> bool:
    if not bool(attempt.get("parsed_ok")):
        return False
    if not str(attempt.get("parsed_text") or "").strip():
        return False
    if not bool(attempt.get("language_check_pass")):
        return False
    reasons = [str(reason) for reason in attempt.get("rejection_reasons") or ()]
    hard_failures = {"parse_failure", "blank_output", "wrong_language", "wrapper_invalid", "reproduces_original_invalid_text"}
    return not any(reason in hard_failures or reason.startswith("source_label") for reason in reasons)


def candidate_from_attempt(
    cell_id: str,
    key: tuple[str, str],
    parent_row: GeneratedReviewRow,
    attempt: Mapping[str, Any],
    *,
    kind: str,
) -> Candidate:
    actual = int(attempt.get("actual_word_count") or count_words(attempt.get("parsed_text") or ""))
    allowed_min = int(attempt.get("allowed_word_count_min") or 0)
    allowed_max = int(attempt.get("allowed_word_count_max") or 999_999)
    distance = 0 if allowed_min <= actual <= allowed_max else min(abs(actual - allowed_min), abs(actual - allowed_max))
    target = int(attempt.get("target_word_count") or actual)
    repair_round = 3 if kind == "augmentation_attempt" else int(attempt.get("repair_round") or 1)
    attempt_number = int(
        attempt.get("augmentation_attempt_number")
        or attempt.get("cumulative_attempt_number")
        or attempt.get("attempt_number")
        or 1
    )
    return candidate_from_text(
        cell_id=cell_id,
        key=key,
        parent_row=parent_row,
        kind=kind,
        text=str(attempt["parsed_text"]),
        raw_output=str(attempt.get("raw_output") or attempt["parsed_text"]),
        current=bool(attempt.get("selected_as_canonical_replacement")),
        in_interval=distance == 0,
        interval_distance=distance,
        target_distance=abs(actual - target),
        repair_round=repair_round,
        attempt_number=attempt_number,
        seed=int(attempt.get("seed") or 0),
        lineage=(
            f"{cell_id}:{'final_augmentation1' if kind == 'augmentation_attempt' else 'repair'}:"
            f"{key[0]}:{key[1]}:r{repair_round}:a{attempt_number}:seed{attempt.get('seed') or 0}"
        ),
        allowed_min=allowed_min,
        allowed_max=allowed_max,
        target=target,
    )


def candidate_from_text(
    *,
    cell_id: str,
    key: tuple[str, str],
    parent_row: GeneratedReviewRow,
    kind: str,
    text: str,
    raw_output: str,
    current: bool,
    in_interval: bool,
    interval_distance: int,
    target_distance: int,
    repair_round: int,
    attempt_number: int,
    seed: int,
    lineage: str,
    allowed_min: int | None = None,
    allowed_max: int | None = None,
    target: int | None = None,
) -> Candidate:
    metadata = dict(parent_row.metadata_dict())
    metadata.update(
        {
            "actual_word_count": count_words(text),
            "length_match_final_status": "repair_in_range" if in_interval else "accepted_best_out_of_range",
            "parsed_ok": True,
        }
    )
    if allowed_min is not None:
        metadata["target_word_count_min"] = allowed_min
    if allowed_max is not None:
        metadata["target_word_count_max"] = allowed_max
    if target is not None:
        metadata["target_word_count"] = target
    row = GeneratedReviewRow(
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
        parsed_ok=True,
        metadata_json=json.dumps(metadata, ensure_ascii=False, sort_keys=True),
    )
    return Candidate(
        cell_id=cell_id,
        split=key[0],
        review_id=key[1],
        kind=kind,
        row=row,
        current=current,
        in_interval=in_interval,
        interval_distance=interval_distance,
        target_distance=target_distance,
        repair_round=repair_round,
        attempt_number=attempt_number,
        seed=seed,
        lineage=lineage,
    )


def dedupe_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    out: list[Candidate] = []
    seen: set[str] = set()
    for candidate in sorted(candidates, key=candidate_sort_key):
        normalized = normalized_text(candidate.row.text)
        if normalized in seen:
            continue
        seen.add(normalized)
        out.append(candidate)
    return out


def candidate_sort_key(candidate: Candidate) -> tuple[Any, ...]:
    return (
        not candidate.current,
        not candidate.in_interval,
        candidate.interval_distance,
        candidate.target_distance,
        candidate.repair_round,
        candidate.attempt_number,
        candidate.seed,
        candidate.text_sha256,
    )


def initial_selection(
    inventory: CellInventory,
    *,
    augmentation_spec_dir: Path,
) -> dict[tuple[str, str], Candidate]:
    selected: dict[tuple[str, str], Candidate] = {}
    for split in ("train", "test"):
        for row in inventory.parent_rows[split]:
            key = (split, row.review_id)
            if key not in inventory.target_ids:
                selected[key] = parent_candidate(inventory.cell_id, key, row)
                continue
            candidates = inventory.candidates.get(key) or []
            if not candidates:
                raise FinalSelectionError(f"no eligible candidates for {inventory.cell_id}:{split}:{row.review_id}")
            selected[key] = sorted(candidates, key=candidate_sort_key)[0]

    spec_path = augmentation_spec_dir / f"{inventory.cell_id}.augmentation_manifest.json"
    if spec_path.exists():
        spec = load_json(spec_path)
        for entry in spec.get("augmentation_entries") or []:
            key = (str(entry["split"]), str(entry["review_id"]))
            augmentation_candidates = [item for item in inventory.candidates.get(key, []) if item.kind == "augmentation_attempt"]
            if not augmentation_candidates:
                continue
            selected[key] = sorted(
                augmentation_candidates,
                key=lambda item: (
                    not item.in_interval,
                    item.interval_distance,
                    item.target_distance,
                    item.attempt_number,
                    item.seed,
                    item.text_sha256,
                ),
            )[0]
    return selected


def parent_candidate(cell_id: str, key: tuple[str, str], row: GeneratedReviewRow) -> Candidate:
    return Candidate(
        cell_id=cell_id,
        split=key[0],
        review_id=key[1],
        kind="parent_untouched",
        row=row,
        current=True,
        in_interval=True,
        interval_distance=0,
        target_distance=0,
        repair_round=0,
        attempt_number=0,
        seed=0,
        lineage=f"{cell_id}:parent:{key[0]}:{key[1]}",
    )


def resolve_integrity_conflicts(
    selected: dict[str, dict[tuple[str, str], Candidate]],
    inventories: Mapping[str, CellInventory],
) -> None:
    for cell_id, inventory in inventories.items():
        for _ in range(1000):
            conflicts = selected_integrity_conflicts(inventory, selected[cell_id])
            if not conflicts:
                break
            changed = False
            for key in sorted(conflicts):
                current = selected[cell_id][key]
                alternatives = inventory.candidates.get(key, [])
                for candidate in sorted(alternatives, key=candidate_sort_key):
                    if normalized_text(candidate.row.text) == normalized_text(current.row.text):
                        continue
                    trial = dict(selected[cell_id])
                    trial[key] = with_reason(candidate, "integrity_conflict_resolution")
                    if conflict_count(inventory, trial) < conflict_count(inventory, selected[cell_id]):
                        selected[cell_id] = trial
                        changed = True
                        break
                if changed:
                    break
            if not changed:
                raise FinalSelectionError(f"cannot resolve integrity conflicts for {cell_id}: {sorted(conflicts)}")


def selected_integrity_conflicts(
    inventory: CellInventory,
    selected: Mapping[tuple[str, str], Candidate],
) -> set[tuple[str, str]]:
    human_norms = human_normalized_texts(inventory.parent_run_root)
    by_norm: dict[str, list[tuple[str, str]]] = defaultdict(list)
    conflicts: set[tuple[str, str]] = set()
    for key, candidate in selected.items():
        normalized = normalized_text(candidate.row.text)
        if not normalized:
            conflicts.add(key)
            continue
        by_norm[normalized].append(key)
        if normalized in human_norms:
            conflicts.add(key)
    for keys in by_norm.values():
        if len(keys) > 1:
            conflicts.update(sorted(keys)[1:])
    train_norms = {normalized_text(item.row.text) for key, item in selected.items() if key[0] == "train"}
    test_norms = {normalized_text(item.row.text) for key, item in selected.items() if key[0] == "test"}
    overlap = train_norms & test_norms
    if overlap:
        for key, candidate in selected.items():
            if normalized_text(candidate.row.text) in overlap and key[0] == "train":
                conflicts.add(key)
    return conflicts


def conflict_count(inventory: CellInventory, selected: Mapping[tuple[str, str], Candidate]) -> int:
    return len(selected_integrity_conflicts(inventory, selected))


def with_reason(candidate: Candidate, reason: str) -> Candidate:
    return Candidate(
        cell_id=candidate.cell_id,
        split=candidate.split,
        review_id=candidate.review_id,
        kind=candidate.kind,
        row=candidate.row,
        current=candidate.current,
        in_interval=candidate.in_interval,
        interval_distance=candidate.interval_distance,
        target_distance=candidate.target_distance,
        repair_round=candidate.repair_round,
        attempt_number=candidate.attempt_number,
        seed=candidate.seed,
        lineage=candidate.lineage,
        selection_reason=reason,
    )


def resolve_length_gates(
    selected: dict[str, dict[tuple[str, str], Candidate]],
    inventories: Mapping[str, CellInventory],
) -> None:
    for cell_id, inventory in inventories.items():
        report = verify_selected_cell(inventory, selected[cell_id])
        if report["length_gate"] == "pass" and report["non_tfidf_overall_sanity_gate"] == "pass":
            continue
        selected[cell_id] = improve_length_until_pass(inventory, selected[cell_id])
        report = verify_selected_cell(inventory, selected[cell_id])
        if report["length_gate"] != "pass" or report["non_tfidf_overall_sanity_gate"] != "pass":
            raise FinalSelectionError(f"cannot satisfy length/non-TFIDF gates for {cell_id}: {report['gates']}")


def improve_length_until_pass(
    inventory: CellInventory,
    current_selection: Mapping[tuple[str, str], Candidate],
) -> dict[tuple[str, str], Candidate]:
    selection = dict(current_selection)
    report = verify_selected_cell(inventory, selection)
    attempts = 0
    while report["length_gate"] != "pass":
        attempts += 1
        if attempts > 1000:
            raise FinalSelectionError(f"length improvement did not converge for {inventory.cell_id}")
        split, direction, threshold = length_direction(report)
        candidates = length_improvement_candidates(
            inventory,
            selection,
            split=split,
            direction=direction,
            threshold=threshold,
        )
        if not candidates:
            raise FinalSelectionError(f"no length-improving candidates for {inventory.cell_id}:{split}:{direction}")
        key, candidate = candidates[0]
        trial = dict(selection)
        trial[key] = with_reason(candidate, f"length_gate_median_{direction}")
        if conflict_count(inventory, trial) != 0:
            candidates = [(item_key, item_candidate) for item_key, item_candidate in candidates[1:] if conflict_count(inventory, {**selection, item_key: item_candidate}) == 0]
            if not candidates:
                raise FinalSelectionError(f"length fix would violate integrity for {inventory.cell_id}")
            key, candidate = candidates[0]
            trial = dict(selection)
            trial[key] = with_reason(candidate, f"length_gate_median_{direction}")
        selection = trial
        report = verify_selected_cell(inventory, selection)
    return selection


def length_direction(report: Mapping[str, Any]) -> tuple[str, str, int]:
    worst: tuple[float, str, str, int] | None = None
    for row in report["word_distribution"]:
        ratio = float(row["median_word_ratio_ai_vs_real"])
        if 0.90 <= ratio <= 1.10:
            continue
        distance = abs(ratio - 1.0)
        real_median = float(row["median_words_real"])
        if ratio < 0.90:
            direction = "expand"
            threshold = int(math.ceil(real_median * 0.90))
        else:
            direction = "shorten"
            threshold = int(math.floor(real_median * 1.10))
        candidate = (distance, str(row["split"]), direction, threshold)
        if worst is None or candidate > worst:
            worst = candidate
    if worst is None:
        raise FinalSelectionError("length gate failed without a median-ratio direction")
    return worst[1], worst[2], worst[3]


def length_improvement_candidates(
    inventory: CellInventory,
    selection: Mapping[tuple[str, str], Candidate],
    *,
    split: str,
    direction: str,
    threshold: int,
) -> list[tuple[tuple[str, str], Candidate]]:
    out: list[tuple[tuple[str, str], Candidate]] = []
    for key, current in selection.items():
        if key[0] != split or key not in inventory.target_ids:
            continue
        current_words = current.word_count
        for candidate in inventory.candidates.get(key, []):
            if normalized_text(candidate.row.text) == normalized_text(current.row.text):
                continue
            candidate_words = candidate.word_count
            if direction == "expand" and candidate_words <= current_words:
                continue
            if direction == "shorten" and candidate_words >= current_words:
                continue
            if direction == "expand" and candidate_words < threshold:
                continue
            if direction == "shorten" and candidate_words > threshold:
                continue
            out.append((key, candidate))
            break
    return sorted(
        out,
        key=lambda item: (
            not item[1].current,
            not item[1].in_interval,
            item[1].interval_distance,
            item[1].target_distance,
            -item[1].word_count if direction == "expand" else item[1].word_count,
            item[1].repair_round,
            item[1].attempt_number,
            item[1].seed,
            item[1].text_sha256,
        ),
    )


def build_selected_rows(
    inventory: CellInventory,
    selected: Mapping[tuple[str, str], Candidate],
) -> dict[str, list[GeneratedReviewRow]]:
    return {
        split: [selected[(split, row.review_id)].row for row in inventory.parent_rows[split]]
        for split in ("train", "test")
    }


def verify_selected_cell(
    inventory: CellInventory,
    selected: Mapping[tuple[str, str], Candidate],
) -> dict[str, Any]:
    selected_rows = build_selected_rows(inventory, selected)
    for split in ("train", "test"):
        parent_ids = [row.review_id for row in inventory.parent_rows[split]]
        selected_ids = [row.review_id for row in selected_rows[split]]
        if selected_ids != parent_ids:
            raise FinalSelectionError(f"{inventory.cell_id}:{split} ID/order changed")
    sanity = sanity_for_rows(inventory.parent_run_root, selected_rows)
    selected_targets = [selected[key] for key in sorted(inventory.target_ids)]
    unauthorized_changes = unauthorized_change_count(inventory, selected)
    return {
        "cell_id": inventory.cell_id,
        "final_run_id": inventory.final_run_id,
        "train_rows": len(selected_rows["train"]),
        "test_rows": len(selected_rows["test"]),
        "target_count": len(inventory.target_ids),
        "changed_from_current": sum(1 for candidate in selected_targets if not candidate.current),
        "final_augmentation_selected": sum(1 for candidate in selected_targets if candidate.kind == "augmentation_attempt"),
        "closest_valid_count": sum(1 for candidate in selected_targets if not candidate.in_interval),
        "closest_valid_rate": (sum(1 for candidate in selected_targets if not candidate.in_interval) / len(inventory.target_ids)) if inventory.target_ids else 0.0,
        "unauthorized_changes": unauthorized_changes,
        "integrity": sanity["integrity"],
        "gates": sanity["gates"],
        "length_gate": sanity["gates"]["length_gate"],
        "non_tfidf_overall_sanity_gate": sanity["non_tfidf_overall"],
        "word_distribution": sanity["word_distribution"],
        "word_count_summary": sanity["word_count_summary"],
    }


def unauthorized_change_count(
    inventory: CellInventory,
    selected: Mapping[tuple[str, str], Candidate],
) -> int:
    count = 0
    authorized_change_ids = inventory.authorized_change_ids or inventory.target_ids
    for key, candidate in selected.items():
        if key in authorized_change_ids:
            continue
        if candidate.row.to_dict() != inventory.parent_by_key[key].to_dict():
            count += 1
    return count


def sanity_for_rows(parent_run_root: Path, selected_rows: Mapping[str, list[GeneratedReviewRow]]) -> dict[str, Any]:
    artifacts = ArtifactPaths(parent_run_root)
    train_real = tuple(load_canonical_rows(artifacts.train_split, expected_split="train", expected_label="human"))
    test_real = tuple(load_canonical_rows(artifacts.test_split, expected_split="test", expected_label="human"))
    exemplar = tuple(load_canonical_rows(artifacts.exemplar_split))
    train_ai = tuple(selected_rows["train"])
    test_ai = tuple(selected_rows["test"])
    observations = {
        ("real", "train"): tuple(LengthObservation(row.text, row.language, {}) for row in train_real),
        ("ai_generated", "train"): tuple(LengthObservation(row.text, row.language, row.metadata_dict()) for row in train_ai),
        ("real", "test"): tuple(LengthObservation(row.text, row.language, {}) for row in test_real),
        ("ai_generated", "test"): tuple(LengthObservation(row.text, row.language, row.metadata_dict()) for row in test_ai),
    }
    word_count_summary = tuple(
        summarize_length_observations(source_type=source_type, split=split, observations=observations[(source_type, split)])
        for split in ("train", "test")
        for source_type in ("real", "ai_generated")
    )
    word_distribution = []
    for split in ("train", "test"):
        row, _warning = build_distribution_test_row(
            split=split,
            real_observations=observations[("real", split)],
            ai_observations=observations[("ai_generated", split)],
        )
        word_distribution.append(row)
    repetition_rows = (
        summarize_repetition_rows(source_type="real", split="train", rows=train_real),
        summarize_repetition_rows(source_type="ai_generated", split="train", rows=train_ai),
        summarize_repetition_rows(source_type="real", split="test", rows=test_real),
        summarize_repetition_rows(source_type="ai_generated", split="test", rows=test_ai),
    )
    human_norms = {normalized_text(row.text) for row in (*train_real, *test_real) if normalized_text(row.text)}
    exemplar_norms = {normalized_text(row.text) for row in exemplar if normalized_text(row.text)}
    norm_counts = Counter(normalized_text(row.text) for row in (*train_ai, *test_ai) if normalized_text(row.text))
    duplicate_rows = build_duplicate_template_report_rows(
        train_ai_rows=train_ai,
        test_ai_rows=test_ai,
        train_integrity_rows=synthetic_integrity_rows(train_ai, human_norms, exemplar_norms, norm_counts),
        test_integrity_rows=synthetic_integrity_rows(test_ai, human_norms, exemplar_norms, norm_counts),
    )
    gates = _build_gate_summary(
        distribution_rows=tuple(word_distribution),
        word_count_summary_rows=word_count_summary,
        repetition_rows=repetition_rows,
        duplicate_rows=duplicate_rows,
        tfidf_term_rows=tuple(),
    )
    non_tfidf = worst_gate((gates["length_gate"], gates["repetition_gate"], gates["duplicate_gate"]))
    train_norms = {normalized_text(row.text) for row in train_ai if normalized_text(row.text)}
    test_norms = {normalized_text(row.text) for row in test_ai if normalized_text(row.text)}
    return {
        "word_count_summary": word_count_summary,
        "word_distribution": tuple(word_distribution),
        "repetition_rows": repetition_rows,
        "duplicate_rows": duplicate_rows,
        "gates": gates,
        "non_tfidf_overall": non_tfidf,
        "integrity": {
            "normalized_duplicate_count": sum(count - 1 for count in norm_counts.values() if count > 1),
            "generated_human_overlap": sum(1 for normalized in norm_counts if normalized in human_norms),
            "train_test_overlap": len(train_norms & test_norms),
            "blank_count": sum(1 for row in (*train_ai, *test_ai) if not row.text.strip()),
        },
    }


def synthetic_integrity_rows(
    rows: Iterable[GeneratedReviewRow],
    human_norms: set[str],
    exemplar_norms: set[str],
    norm_counts: Counter[str],
) -> tuple[GeneratedIntegrityRow, ...]:
    out = []
    for row in rows:
        normalized = normalized_text(row.text)
        out.append(
            GeneratedIntegrityRow(
                generated_row=row,
                has_required_fields=True,
                is_blank_text=not bool(row.text.strip()),
                usable=True,
                usable_for_detector=True,
                detector_exclusion_reason=None,
                dup_exact_within_split=norm_counts[normalized] > 1,
                dup_exact_global=norm_counts[normalized] > 1,
                matches_exemplar_exact=normalized in exemplar_norms,
                matches_human_train_exact=normalized in human_norms,
                matches_human_test_exact=False,
                matches_any_human_exact=normalized in human_norms,
                language_check_applied=True,
                expected_script_present=True,
                unexpected_script_present=False,
                language_check_pass=True,
            )
        )
    return tuple(out)


def worst_gate(gates: Iterable[str]) -> str:
    order = {"pass": 0, "caution": 1, "fail": 2}
    return max(gates, key=lambda gate: order[gate])


def human_normalized_texts(parent_run_root: Path) -> set[str]:
    artifacts = ArtifactPaths(parent_run_root)
    out: set[str] = set()
    for path in (artifacts.train_split, artifacts.test_split, artifacts.exemplar_split):
        for row in load_canonical_rows(path):
            normalized = normalized_text(row.text)
            if normalized:
                out.add(normalized)
    return out


def build_mapping_rows(
    inventories: Mapping[str, CellInventory],
    selected: Mapping[str, Mapping[tuple[str, str], Candidate]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell_id in FINAL_CELL_ORDER:
        inventory = inventories[cell_id]
        for key in sorted(inventory.target_ids):
            candidate = selected[cell_id][key]
            rows.append(
                {
                    "cell": cell_id,
                    "split": key[0],
                    "review_id": key[1],
                    "lineage": canonical_mapping_lineage(candidate),
                    "text_sha256": candidate.text_sha256,
                    "normalized_sha256": candidate.normalized_sha256,
                    "word_count": candidate.word_count,
                    "in_interval": candidate.in_interval,
                }
            )
    return rows


def canonical_mapping_lineage(candidate: Candidate) -> str:
    if candidate.kind == "accepted":
        return (
            f"{candidate.cell_id}:accepted:{candidate.split}:{candidate.review_id}:"
            f"r{candidate.repair_round}:a{candidate.attempt_number}"
        )
    if candidate.kind == "augmentation_attempt":
        return (
            f"{candidate.cell_id}:final_augmentation1:{candidate.split}:{candidate.review_id}:"
            f"a{candidate.attempt_number}:seed{candidate.seed}"
        )
    if candidate.kind == "repair_attempt":
        return (
            f"{candidate.cell_id}:repair:{candidate.split}:{candidate.review_id}:"
            f"r{candidate.repair_round}:a{candidate.attempt_number}:seed{candidate.seed}"
        )
    return candidate.lineage


def materialize_final_matrix(
    *,
    repo_root: Path,
    parent_output_root: Path,
    repair_root: Path,
    final_root: Path,
    manifest_dir: Path,
    augmentation_spec_dir: Path,
    expected_mapping_hash: str = DEFAULT_EXPECTED_MAPPING_HASH,
    dry_run: bool = False,
) -> SelectionResult:
    if not dry_run and final_root.exists():
        raise FinalSelectionError(f"final root already exists: {final_root}")
    result = compute_final_selection(
        repo_root=repo_root,
        parent_output_root=parent_output_root,
        repair_root=repair_root,
        final_root=final_root,
        manifest_dir=manifest_dir,
        augmentation_spec_dir=augmentation_spec_dir,
    )
    if result.mapping_hash != expected_mapping_hash:
        raise FinalSelectionError(
            f"selected mapping hash mismatch: expected {expected_mapping_hash}, got {result.mapping_hash}"
        )
    if dry_run:
        return result
    final_root.mkdir(parents=True)
    for cell_id in FINAL_CELL_ORDER:
        materialize_cell(result.inventories[cell_id], result.selected[cell_id], result, repo_root=repo_root)
    write_json(final_root / "final_selection_summary.json", selection_summary_payload(result))
    return result


def materialize_cell(
    inventory: CellInventory,
    selected: Mapping[tuple[str, str], Candidate],
    result: SelectionResult,
    *,
    repo_root: Path,
) -> None:
    if inventory.final_run_root.exists():
        raise FinalSelectionError(f"final run root already exists: {inventory.final_run_root}")
    artifacts = ArtifactPaths(inventory.final_run_root)
    for directory in artifacts.required_directories():
        directory.mkdir(parents=True, exist_ok=True)
    parent_artifacts = ArtifactPaths(inventory.parent_run_root)
    for src, dst in (
        (parent_artifacts.exemplar_split, artifacts.exemplar_split),
        (parent_artifacts.train_split, artifacts.train_split),
        (parent_artifacts.test_split, artifacts.test_split),
        (parent_artifacts.split_summary, artifacts.split_summary),
    ):
        shutil.copy2(src, dst)
    selected_rows = build_selected_rows(inventory, selected)
    write_generated_csv(artifacts.generated_train_clean, selected_rows["train"])
    write_generated_csv(artifacts.generated_train_raw, selected_rows["train"])
    write_generated_csv(artifacts.generated_test_clean, selected_rows["test"])
    write_generated_csv(artifacts.generated_test_raw, selected_rows["test"])
    cell_mapping = [row for row in result.mapping if row["cell"] == inventory.cell_id]
    write_json(artifacts.generation_dir / "final_selected_candidate_mapping.json", cell_mapping)
    write_mapping_csv(artifacts.generation_dir / "final_selected_candidate_mapping.csv", cell_mapping)
    report = result.cell_reports[inventory.cell_id]
    generation_summary = {
        "schema_version": 1,
        "stage": "generation",
        "status": "complete",
        "run_id": inventory.final_run_id,
        "source": "strict_no_inference_final_selection",
        "selected_mapping_hash": result.mapping_hash,
        "candidate_count": result.candidate_count,
        "cell_report": report,
        "generated_train_clean_sha256": sha256_file(artifacts.generated_train_clean),
        "generated_test_clean_sha256": sha256_file(artifacts.generated_test_clean),
    }
    dump_yaml(artifacts.generation_summary, generation_summary)
    write_json(
        artifacts.config_dir / "final_materialization_provenance.json",
        {
            "schema_version": 1,
            "final_matrix_version": FINAL_MATRIX_VERSION,
            "implementation_git_commit": git_head(repo_root),
            "repo_root": str(repo_root),
            "parent_run_id": inventory.parent_run_id,
            "final_run_id": inventory.final_run_id,
            "parent_run_root": str(inventory.parent_run_root),
            "repair_run_root": str(inventory.repair_run_root),
            "selected_mapping_hash": result.mapping_hash,
            "candidate_count": result.candidate_count,
            "cell_report": report,
            "parent_hashes": {
                "generated_train_clean": sha256_file(parent_artifacts.generated_train_clean),
                "generated_test_clean": sha256_file(parent_artifacts.generated_test_clean),
            },
        },
    )
    write_final_resolved_config(inventory, artifacts)
    artifacts.cli_command.write_text("strict no-inference materialization\n", encoding="utf-8")
    artifacts.provenance.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": "strict_no_inference_final_selection",
                "selected_mapping_hash": result.mapping_hash,
                "implementation_git_commit": git_head(repo_root),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    for stage_name in ("load_and_split", "generate"):
        status_path = artifacts.stage_status_path(stage_name)
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text("complete\n", encoding="utf-8")


def write_mapping_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rows = list(rows)
    fieldnames = [
        "cell",
        "split",
        "review_id",
        "lineage",
        "text_sha256",
        "normalized_sha256",
        "word_count",
        "in_interval",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_final_resolved_config(inventory: CellInventory, artifacts: ArtifactPaths) -> None:
    parent_config = load_yaml(ArtifactPaths(inventory.parent_run_root).resolved_config)
    parent_config["run_id"] = inventory.final_run_id
    parent_config["out_root"] = str(inventory.final_run_root.parent)
    parent_config["run_root"] = str(inventory.final_run_root)
    parent_config["resume"] = True
    parent_config["overwrite"] = False
    parent_config["start_from"] = "integrity"
    parent_config["stop_after"] = "aggregate"
    parent_config["skip_detector"] = False
    parent_config["skip_single_judge"] = True
    parent_config["skip_pairwise"] = True
    parent_config["detector_backend"] = "tfidf_lr_word_char"
    parent_config["backend_device"] = "cpu"
    dump_yaml(artifacts.resolved_config, parent_config)


def selection_summary_payload(result: SelectionResult) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "final_matrix_version": FINAL_MATRIX_VERSION,
        "selected_mapping_hash": result.mapping_hash,
        "candidate_count": result.candidate_count,
        "final_augmentation_selected_count": result.final_augmentation_selected_count,
        "changed_from_current_count": result.changed_from_current_count,
        "closest_valid_count": result.closest_valid_count,
        "cell_reports": result.cell_reports,
    }


def git_head(repo_root: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if completed.returncode == 0:
        head = completed.stdout.strip()
        if head:
            return head

    head_path = repo_root / ".git"
    if head_path.is_file():
        text = head_path.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            head_path = (repo_root / text.split(":", 1)[1].strip()).resolve()
    if head_path.is_dir():
        head_ref = (head_path / "HEAD").read_text(encoding="utf-8").strip()
        if head_ref.startswith("ref:"):
            ref_path = head_path / head_ref.split(" ", 1)[1]
            return ref_path.read_text(encoding="utf-8").strip()
        return head_ref
    return "unknown"
