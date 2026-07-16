#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "unified_pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.data.schema import load_generated_rows
from unified_baseline.repair_generation import (
    AUGMENTATION_ATTEMPT_LOG,
    CHECKPOINT_NAME,
    DEFAULT_AUGMENTATION_ID,
    REPAIR_ATTEMPT_LOG,
    _allowed_word_interval,
    _digest_json,
    _final_sanity_normalized_text,
    _sha256_file,
    _sha256_text,
)


REPAIR_VERSION = "repair_v1"
AUGMENTATION_ID = DEFAULT_AUGMENTATION_ID
AUGMENTATION_ROUND = 1
OUTPUT_DIR = Path("unified_pipeline/configs/interim_f1/repair_v1_final_augmentation1")


FINAL_SET: dict[str, list[tuple[str, str]]] = {
    "english_qwen3": [("train:gen_train_maideup_en_review_0196", "primary")],
    "nepali_fs2_llama31": [
        *[(item, "primary") for item in (
            "train:gen_train_90", "train:gen_train_92", "train:gen_train_96", "train:gen_train_98",
            "train:gen_train_99", "train:gen_train_109", "train:gen_train_111", "train:gen_train_112",
            "train:gen_train_118", "train:gen_train_119", "train:gen_train_129", "train:gen_train_132",
            "train:gen_train_133", "train:gen_train_134", "train:gen_train_137", "train:gen_train_139",
            "train:gen_train_141", "train:gen_train_149", "train:gen_train_152", "train:gen_train_155",
            "train:gen_train_157", "train:gen_train_159", "train:gen_train_163", "train:gen_train_167",
            "test:gen_test_7", "test:gen_test_55", "test:gen_test_57", "test:gen_test_80",
            "test:gen_test_97", "test:gen_test_108", "test:gen_test_126", "test:gen_test_144",
            "test:gen_test_160", "test:gen_test_162", "test:gen_test_183", "test:gen_test_186",
        )],
        *[(item, "backup") for item in (
            "train:gen_train_171", "train:gen_train_176", "train:gen_train_178", "train:gen_train_181",
            "train:gen_train_182", "train:gen_train_185", "train:gen_train_191", "train:gen_train_192",
            "train:gen_train_197", "train:gen_train_200", "train:gen_train_203", "train:gen_train_205",
            "train:gen_train_206", "train:gen_train_208", "train:gen_train_211", "train:gen_train_213",
            "train:gen_train_214", "train:gen_train_216", "train:gen_train_220", "train:gen_train_229",
            "test:gen_test_187", "test:gen_test_189", "test:gen_test_196", "test:gen_test_202",
            "test:gen_test_215", "test:gen_test_217", "test:gen_test_218", "test:gen_test_222",
            "test:gen_test_234", "test:gen_test_235", "test:gen_test_243", "test:gen_test_253",
            "test:gen_test_268", "test:gen_test_285", "test:gen_test_289", "test:gen_test_291",
            "test:gen_test_300", "test:gen_test_307", "test:gen_test_313", "test:gen_test_315",
        )],
    ],
    "nepali_zs_qwen3": [
        *[(item, "primary") for item in ("train:gen_train_96", "train:gen_train_98", "train:gen_train_100", "train:gen_train_103")],
        *[(item, "backup") for item in (
            "train:gen_train_109", "train:gen_train_112", "train:gen_train_114", "train:gen_train_120",
            "train:gen_train_122", "train:gen_train_131", "train:gen_train_132", "train:gen_train_148",
            "train:gen_train_149", "train:gen_train_151", "train:gen_train_158", "train:gen_train_161",
            "train:gen_train_166", "train:gen_train_190", "train:gen_train_192", "train:gen_train_197",
            "train:gen_train_204", "train:gen_train_205", "train:gen_train_208", "train:gen_train_209",
        )],
    ],
    "nepali_fs2_qwen35": [("train:gen_train_473", "primary")],
}

MIN_SUCCESS = {
    "english_qwen3": {"train": {"primary_required": 1, "total_available": 1, "direction": "distinct"}},
    "nepali_fs2_llama31": {
        "train": {"primary_required": 24, "total_available": 44, "direction": "expand"},
        "test": {"primary_required": 12, "total_available": 32, "direction": "expand"},
    },
    "nepali_zs_qwen3": {"train": {"primary_required": 4, "total_available": 24, "direction": "shorten"}},
    "nepali_fs2_qwen35": {"train": {"primary_required": 1, "total_available": 1, "direction": "distinct"}},
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build final 102-ID candidate augmentation manifests.")
    parser.add_argument("--repair-root", default="unified_pipeline/runs/interim_f1_full_matrix_v2_repair_v1")
    parser.add_argument("--parent-output-root", default="unified_pipeline/runs/interim_f1_full_matrix_v2")
    parser.add_argument("--manifest-dir", default="unified_pipeline/configs/interim_f1/repair_v1")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    repair_root = Path(args.repair_root)
    parent_root = Path(args.parent_output_root)
    manifest_dir = Path(args.manifest_dir)
    output_dir = Path(args.output_dir)

    all_ids = [f"{cell}:{item}" for cell, values in FINAL_SET.items() for item, _kind in values]
    if len(all_ids) != 102 or len(set(all_ids)) != 102:
        raise SystemExit(f"final augmentation set must contain 102 unique IDs, got total={len(all_ids)} unique={len(set(all_ids))}")

    specs = {}
    for cell, items in FINAL_SET.items():
        specs[cell] = build_cell_spec(cell, items, repair_root, parent_root, manifest_dir)

    summary = {
        "schema_version": 1,
        "repair_version": REPAIR_VERSION,
        "augmentation_id": AUGMENTATION_ID,
        "augmentation_round": AUGMENTATION_ROUND,
        "final_authorized_generation_cycle": True,
        "target_counts": {
            "total": 102,
            "by_cell": {cell: len(items) for cell, items in FINAL_SET.items()},
            "by_cell_split": {cell: dict(Counter(item.split(":", 1)[0] for item, _kind in items)) for cell, items in FINAL_SET.items()},
        },
        "minimum_success_requirements": MIN_SUCCESS,
        "backup_policy": "Deterministic canonical-order backups are included so the minimum median-moving successes can be met despite partial augmentation failures.",
        "spec_hashes": {cell: spec["augmentation_spec_sha256"] for cell, spec in specs.items()},
        "attempt_log": AUGMENTATION_ATTEMPT_LOG,
        "creation_command": " ".join(sys.argv),
    }
    summary["summary_sha256"] = _digest_json({key: value for key, value in summary.items() if key != "summary_sha256"})
    if not args.write:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    for cell, spec in specs.items():
        write_json(output_dir / f"{cell}.augmentation_manifest.json", spec)
    write_json(output_dir / "augmentation_manifest_summary.json", summary)
    write_json(output_dir / "augmentation_generation_config.json", {
        "schema_version": 1,
        "repair_version": REPAIR_VERSION,
        "augmentation_id": AUGMENTATION_ID,
        "augmentation_round": AUGMENTATION_ROUND,
        "attempt_budget": 5,
        "output_format": "plain_text",
        "review_field": "Review",
    })
    (output_dir / "README.md").write_text(
        "# repair_v1_final_augmentation1\n\n"
        "Final authorized candidate-augmentation cycle. This appends candidate attempts only, "
        "does not materialize canonical CSVs, and records primary/backup targets for the later global selector.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_cell_spec(cell: str, items: list[tuple[str, str]], repair_root: Path, parent_root: Path, manifest_dir: Path) -> dict[str, Any]:
    manifest = load_json(manifest_dir / f"{cell}.repair_manifest.json")
    repair_run = repair_root / repair_run_id(manifest)
    parent_run = parent_root / manifest["parent_run_id"]
    repair_entries = {(entry["split"], entry["review_id"]): entry for entry in manifest["repair_entries"]}
    parent_rows = {
        split: {row.review_id: row for row in load_generated_rows(parent_run / "generation" / f"generated_{split}_clean.csv", allow_blank_text=True)}
        for split in ("train", "test")
    }
    attempts = attempts_by_key(repair_run / "generation" / REPAIR_ATTEMPT_LOG)
    unresolved = set(load_json(repair_run / "generation" / "repair_completion.json").get("unresolved") or [])
    entries = []
    seen = set()
    for value, designation in items:
        split, review_id = value.split(":", 1)
        key = (split, review_id)
        if key in seen:
            raise SystemExit(f"duplicate augmentation ID: {value}")
        seen.add(key)
        if review_id not in parent_rows[split]:
            raise SystemExit(f"augmentation ID missing from parent rows: {cell}:{value}")
        parent_row = parent_rows[split][review_id]
        if parent_row.label != "generated" or parent_row.split != split:
            raise SystemExit(f"augmentation ID has wrong source/label/split: {cell}:{value}")
        repair_entry = repair_entries.get(key) or synthetic_entry(cell, manifest, parent_row)
        original_min, original_max = _allowed_word_interval(repair_entry, parent_row)
        reason, direction, eff_min, eff_max, distinct_from = rule_for(cell, value, original_min, original_max)
        if eff_min > eff_max:
            raise SystemExit(f"impossible effective interval: {cell}:{value} {eff_min}-{eff_max}")
        eligible = eligible_attempts(attempts.get(key, []))
        selected = [attempt for attempt in eligible if attempt.get("selected_as_canonical_replacement")]
        entries.append({
            "cell_id": cell,
            "split": split,
            "review_id": review_id,
            "designation": designation,
            "augmentation_reason": reason,
            "direction": direction,
            "target_word_count": int(repair_entry["target_word_count"]),
            "allowed_word_count_min": original_min,
            "allowed_word_count_max": original_max,
            "effective_word_count_min": eff_min,
            "effective_word_count_max": eff_max,
            "augmentation_min_word_count": eff_min if eff_min != original_min else None,
            "augmentation_max_word_count": eff_max if eff_max != original_max else None,
            "distinct_from_review_ids": distinct_from,
            "existing_selected_candidate_sha256": _sha256_text(str(selected[-1]["parsed_text"])) if selected else None,
            "existing_candidate_sha256s": [_sha256_text(str(attempt["parsed_text"])) for attempt in eligible],
            "existing_candidate_normalized_sha256s": [_sha256_text(_final_sanity_normalized_text(attempt["parsed_text"])) for attempt in eligible],
            "is_authoritative_unresolved": value in unresolved,
            "candidate_acceptance_contract": {
                "parsed_nonblank_required": True,
                "language_required": True,
                "wrapper_valid_required": True,
                "original_interval_required": True,
                "effective_interval_required": True,
                "final_sanity_normalized_distinct_required": True,
                "canonical_materialization": False,
            },
        })
    spec = {
        "schema_version": 1,
        "repair_version": REPAIR_VERSION,
        "augmentation_id": AUGMENTATION_ID,
        "augmentation_round": AUGMENTATION_ROUND,
        "final_authorized_generation_cycle": True,
        "cell_id": cell,
        "parent_run_id": manifest["parent_run_id"],
        "full_repair_manifest_sha256": manifest["manifest_sha256"],
        "repair_checkpoint_sha256": _sha256_file(repair_run / "generation" / CHECKPOINT_NAME),
        "repair_attempt_log_sha256": _sha256_file(repair_run / "generation" / REPAIR_ATTEMPT_LOG),
        "augmentation_attempt_log": AUGMENTATION_ATTEMPT_LOG,
        "minimum_success_requirements": MIN_SUCCESS[cell],
        "target_counts": dict(Counter(entry["split"] for entry in entries), total=len(entries)),
        "seed_namespace": {
            "algorithm": "sha256_first_16_hex_mod_2^63",
            "fields": [
                "interim_f1_candidate_augmentation_seed_v1",
                "base_experiment_seed",
                "matrix_cell_id",
                "split",
                "review_id",
                "repair_version",
                "augmentation_id",
                "augmentation_round",
                "augmentation_attempt_number",
            ],
        },
        "augmentation_entries": entries,
    }
    spec["augmentation_spec_sha256"] = _digest_json({key: value for key, value in spec.items() if key != "augmentation_spec_sha256"})
    return spec


def rule_for(cell: str, key: str, original_min: int, original_max: int) -> tuple[str, str, int, int, list[str]]:
    if cell == "english_qwen3":
        return "normalized_collision_blocker", "distinct", original_min, original_max, ["train:gen_train_maideup_en_review_0698"]
    if cell == "nepali_fs2_llama31":
        return "pool_median_too_short", "expand", max(original_min, 12), original_max, []
    if cell == "nepali_zs_qwen3":
        return "pool_median_too_long", "shorten", original_min, min(original_max, 14), []
    if cell == "nepali_fs2_qwen35":
        return "completed_cell_normalized_duplicate", "distinct", original_min, original_max, ["train:gen_train_198"]
    raise AssertionError((cell, key))


def synthetic_entry(cell: str, manifest: dict[str, Any], parent_row: Any) -> dict[str, Any]:
    metadata = parent_row.metadata_dict()
    target = int(metadata.get("target_word_count") or metadata.get("actual_word_count") or count_words(parent_row.text, language=parent_row.language))
    return {
        "matrix_cell_id": cell,
        "parent_run_id": manifest["parent_run_id"],
        "repair_version": REPAIR_VERSION,
        "split": parent_row.split,
        "review_id": parent_row.review_id,
        "source_human_review_id": parent_row.source_human_review_id,
        "target_word_count": target,
        "repair_reasons": ["completed_cell_normalized_duplicate"],
        "original_generated_text_sha256": _sha256_text(parent_row.text),
    }


def eligible_attempts(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for attempt in attempts:
        reasons = [str(reason) for reason in attempt.get("rejection_reasons") or ()]
        if any(reason != "outside_original_allowed_word_interval" for reason in reasons):
            continue
        if not attempt.get("parsed_ok") or not str(attempt.get("parsed_text") or "").strip():
            continue
        if attempt.get("language_check_pass") is False or not attempt.get("wrapper_pass", False):
            continue
        if attempt.get("collision_pass") is False:
            continue
        out.append(attempt)
    return out


def attempts_by_key(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                out[(item["split"], item["review_id"])].append(item)
    return dict(out)


def repair_run_id(manifest: dict[str, Any]) -> str:
    return f"{str(manifest['parent_run_id']).rsplit('_v2', 1)[0]}_{REPAIR_VERSION}"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
