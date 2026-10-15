#!/usr/bin/env python3
"""Build the deterministic MAIDE-UP V2 detector overlay and matched population.

The frozen release is read only.  The implementation performs two bounded,
streaming passes and keeps only target metadata/bitmasks in memory.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from maideup_detector_protocol_v2 import (
    BACKENDS,
    LANGUAGES,
    REPLACEMENT_CHARACTER,
    SPLITS,
    DetectorProtocolError,
    canonical_json_bytes,
    iter_jsonl,
    population_hash,
    require,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "data/releases/maideup_multigen_v2_final_v1"
RELEASE_MANIFEST = RELEASE / "maideup_multigen_v2_final_release_manifest_v1.json"
MATCHED_TARGETS = RELEASE / "benchmarks/matched_core/matched_8_backend_targets_v1.jsonl"
MATCHED_LONGFORM = RELEASE / "benchmarks/matched_core/matched_8_backend_longform_v1.jsonl"
OUTPUT = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1"
EXPECTED_RELEASE_MANIFEST_SHA256 = "996fbe72068e03ce7e4d1f925d5f8e035bbae99a99bf5d4bd60e1ee4bb381a9b"
EXPECTED_MATCHED_TARGETS_SHA256 = "91b75d1ec3b08eee2a133468b87e2a97865a12f4e87172ea3a292c7bc6671b7a"
EXPECTED_MATCHED_LONGFORM_SHA256 = "00b88ecdb3eff9cff3addb1f83f2353c0f7e3c43ec79e0f2e202ca80209cdfaf"
SOURCE_BITS = {"human": 1, **{backend: 1 << (index + 1) for index, backend in enumerate(BACKENDS)}}
COMPLETE_SOURCE_MASK = sum(SOURCE_BITS.values())


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    count = 0
    with path.open("xb") as stream:
        for row in rows:
            stream.write(canonical_json_bytes(row))
            count += 1
        stream.flush()
        os.fsync(stream.fileno())
    return {"rows": count, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _write_json(path: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return {"bytes": len(payload), "sha256": sha256_file(path)}


def _source_name(row: Mapping[str, Any]) -> str:
    if row.get("detector_label") == "HUMAN":
        require(row.get("backend") is None, "human row unexpectedly has a backend")
        return "human"
    require(row.get("detector_label") == "GENERATED", "unknown detector label")
    backend = row.get("backend")
    require(backend in BACKENDS, f"unknown backend: {backend}")
    require(row.get("terminal_generation_status") == "accepted", "matched generated row is not accepted")
    return str(backend)


def build_detector_population(
    release_manifest_path: Path,
    matched_targets_path: Path,
    matched_longform_path: Path,
    output_dir: Path,
    expected_release_manifest_sha256: str | None = None,
    expected_matched_targets_sha256: str | None = None,
    expected_matched_longform_sha256: str | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    require(not output_dir.exists(), f"output collision: {output_dir}")
    inputs = {
        "release_manifest": release_manifest_path,
        "matched_targets": matched_targets_path,
        "matched_longform": matched_longform_path,
    }
    before = {name: sha256_file(path) for name, path in inputs.items()}
    expected = {
        "release_manifest": expected_release_manifest_sha256,
        "matched_targets": expected_matched_targets_sha256,
        "matched_longform": expected_matched_longform_sha256,
    }
    for name, digest in expected.items():
        if digest is not None:
            require(before[name] == digest, f"frozen input hash mismatch: {name}")
    release_manifest = json.loads(release_manifest_path.read_text(encoding="utf-8"))
    require(release_manifest.get("final_dataset_release_frozen") is True, "release is not frozen")

    targets: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(matched_targets_path):
        target_id = str(row["target_id"])
        require(target_id not in targets, f"duplicate matched target: {target_id}")
        require(row["language"] in LANGUAGES, f"invalid target language: {target_id}")
        require(row["original_split"] in SPLITS, f"invalid target split: {target_id}")
        require(set(row["generated_record_identities"]) == set(BACKENDS), f"backend coverage mismatch: {target_id}")
        targets[target_id] = {
            "target_id": target_id,
            "language": row["language"],
            "original_split": row["original_split"],
            "human_record_identity": row["human_record_identity"],
            "generated_record_identities": row["generated_record_identities"],
        }
    expected_target_count = int(release_manifest["matched_core"]["target_count"])
    require(len(targets) == expected_target_count, "matched target count differs from release manifest")

    seen_mask: dict[str, int] = defaultdict(int)
    offending: dict[str, list[dict[str, Any]]] = defaultdict(list)
    row_count = 0
    replacement_occurrences = 0
    for row in iter_jsonl(matched_longform_path):
        row_count += 1
        target_id = str(row["target_id"])
        require(target_id in targets, f"longform row outside matched target core: {target_id}")
        target = targets[target_id]
        require(row["language"] == target["language"], f"language mismatch: {row['record_id']}")
        require(row["original_split"] == target["original_split"], f"split mismatch: {row['record_id']}")
        source = _source_name(row)
        bit = SOURCE_BITS[source]
        require(not seen_mask[target_id] & bit, f"duplicate target/source row: {target_id}/{source}")
        seen_mask[target_id] |= bit
        expected_record = (
            target["human_record_identity"]
            if source == "human"
            else target["generated_record_identities"][source]
        )
        require(row["record_id"] == expected_record, f"record identity mismatch: {target_id}/{source}")
        text = row.get("rendered_review_text")
        require(isinstance(text, str), f"missing rendered detector text: {row['record_id']}")
        count = text.count(REPLACEMENT_CHARACTER)
        if count:
            replacement_occurrences += count
            offending[target_id].append(
                {
                    "record_id": row["record_id"],
                    "source": source,
                    "occurrences": count,
                }
            )
    require(row_count == expected_target_count * 9, "matched longform row count is not nine per target")
    incomplete = sorted(target for target in targets if seen_mask[target] != COMPLETE_SOURCE_MASK)
    require(not incomplete, f"matched targets lack complete source coverage: {incomplete[:5]}")

    ineligible = set(offending)
    eligible = set(targets) - ineligible
    split_before = Counter(row["original_split"] for row in targets.values())
    split_excluded = Counter(targets[target]["original_split"] for target in ineligible)
    split_after = Counter(targets[target]["original_split"] for target in eligible)
    language_before = Counter(row["language"] for row in targets.values())
    language_excluded = Counter(targets[target]["language"] for target in ineligible)
    language_after = Counter(targets[target]["language"] for target in eligible)
    offending_source_counts = Counter(
        item["source"] for target_items in offending.values() for item in target_items
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}_", dir=output_dir.parent) as stage_name:
        stage = Path(stage_name)
        overlay_path = stage / "detector_eligibility_overlay_v1.jsonl"
        overlay_record = _write_jsonl(
            overlay_path,
            (
                {
                    "schema_version": "maideup_detector_eligibility_overlay_v1",
                    "target_id": target_id,
                    "language": targets[target_id]["language"],
                    "original_split": targets[target_id]["original_split"],
                    "benchmark_matched_core_eligible": True,
                    "contains_u_fffd_in_any_realization": target_id in ineligible,
                    "detector_eligible": target_id in eligible,
                    "exclusion_reasons": ["u_fffd_in_target_realization"] if target_id in ineligible else [],
                    "offending_realizations": sorted(offending.get(target_id, []), key=lambda item: item["record_id"]),
                    "propagation_scope": "human_and_all_eight_generators_all_regimes_original_split",
                }
                for target_id in sorted(targets)
            ),
        )
        population_path = stage / "detector_matched_population_v1.jsonl"
        population_record = _write_jsonl(
            population_path,
            (
                {
                    "schema_version": "maideup_detector_matched_population_v1",
                    **targets[target_id],
                }
                for target_id in sorted(eligible)
            ),
        )
        manifest_path = stage / "detector_population_manifest_v1.json"
        counts = {
            "matched_core_targets_before_detector_quality_rule": len(targets),
            "u_fffd_ineligible_targets": len(ineligible),
            "u_fffd_offending_realization_rows": sum(len(value) for value in offending.values()),
            "u_fffd_codepoint_occurrences": replacement_occurrences,
            "u_fffd_offending_human_rows": offending_source_counts["human"],
            "u_fffd_offending_generated_rows": sum(
                offending_source_counts[backend] for backend in BACKENDS
            ),
            "u_fffd_offending_rows_by_backend": {
                backend: offending_source_counts[backend] for backend in BACKENDS
            },
            "detector_eligible_targets": len(eligible),
            "detector_eligible_human_rows": len(eligible),
            "detector_eligible_generated_rows": len(eligible) * len(BACKENDS),
            "detector_eligible_longform_rows": len(eligible) * (len(BACKENDS) + 1),
            "per_seen_source_models": len(LANGUAGES) * len(BACKENDS),
            "source_target_evaluation_cells_per_classifier": len(LANGUAGES) * len(BACKENDS) ** 2,
            "logo_models_per_classifier": len(LANGUAGES) * len(BACKENDS),
            "by_split": {
                split: {
                    "before": split_before[split],
                    "excluded": split_excluded[split],
                    "eligible": split_after[split],
                }
                for split in SPLITS
            },
            "by_language": {
                language: {
                    "before": language_before[language],
                    "excluded": language_excluded[language],
                    "eligible": language_after[language],
                }
                for language in LANGUAGES
            },
        }
        manifest = {
            "schema_version": "maideup_detector_population_manifest_v1",
            "policy_version": "maideup_detector_u_fffd_global_target_exclusion_v1",
            "verdict": "PASS",
            "policy": {
                "rule": "exclude target globally if any HUMAN or accepted GENERATED rendered realization contains U+FFFD",
                "repair_permitted": False,
                "scope": "human plus all eight generators; all detector regimes; frozen original split",
            },
            "frozen_inputs": {
                name: {"path": str(path), "sha256": before[name]}
                for name, path in inputs.items()
            },
            "artifacts": {
                "eligibility_overlay": {"path": overlay_path.name, **overlay_record},
                "matched_population": {"path": population_path.name, **population_record},
            },
            "population_hash": population_hash(eligible),
            "counts": counts,
            "integrity": {
                "source_release_rows_modified": 0,
                "target_split_changes": 0,
                "complete_eight_backend_coverage_for_every_eligible_target": True,
                "human_rows_per_eligible_target": 1,
                "generated_rows_per_eligible_target": 8,
            },
        }
        manifest_record = _write_json(manifest_path, manifest)
        manifest["manifest_file_sha256"] = manifest_record["sha256"]
        after = {name: sha256_file(path) for name, path in inputs.items()}
        require(after == before, "frozen source release changed during detector population build")
        os.replace(stage, output_dir)
    return {
        "output_dir": str(output_dir),
        "overlay_sha256": overlay_record["sha256"],
        "matched_population_sha256": population_record["sha256"],
        "population_hash": manifest["population_hash"],
        "counts": counts,
        "source_hashes_unchanged": True,
        "wall_time_seconds": time.monotonic() - started,
        "peak_rss_bytes": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if platform.system() == "Darwin" else 1024)
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-manifest", type=Path, default=RELEASE_MANIFEST)
    parser.add_argument("--matched-targets", type=Path, default=MATCHED_TARGETS)
    parser.add_argument("--matched-longform", type=Path, default=MATCHED_LONGFORM)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = build_detector_population(
        args.release_manifest,
        args.matched_targets,
        args.matched_longform,
        args.output_dir,
        EXPECTED_RELEASE_MANIFEST_SHA256 if args.release_manifest == RELEASE_MANIFEST else None,
        EXPECTED_MATCHED_TARGETS_SHA256 if args.matched_targets == MATCHED_TARGETS else None,
        EXPECTED_MATCHED_LONGFORM_SHA256 if args.matched_longform == MATCHED_LONGFORM else None,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DetectorProtocolError as exc:
        raise SystemExit(f"[FAILED CLOSED] {exc}") from exc
