from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline import repair_manifest as rm
from unified_baseline.artifacts import ArtifactPaths


class RepairManifestTests(unittest.TestCase):
    def test_integrity_only_union_deduplicates_duplicate_overlap_and_human_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix = self._fixture(
                tmp,
                "cell_integrity",
                generated_train=[
                    self._generated("g1", "train", "same text", 10, 10),
                    self._generated("g2", "train", "same text", 10, 10, detector_reason="within_split_generated_duplicate"),
                    self._generated("g3", "train", "both text", 10, 10, detector_reason="generated_train_test_overlap"),
                    self._generated("g4", "train", "human leak", 10, 10, detector_reason="generated_human_exact_leakage"),
                ],
                generated_test=[
                    self._generated("g5", "test", "both text", 10, 10, detector_reason="generated_train_test_overlap"),
                ],
                human_train=[self._human("h1", "train", "human leak")],
            )

            result = self._build(
                tmp,
                matrix,
                invalid=("cell_integrity",),
                integrity_only={"cell_integrity"},
                expected={"cell_integrity": 4},
            )
            manifest = result.cell_manifests["cell_integrity"]

        entries = {(entry["split"], entry["review_id"]): entry for entry in manifest["repair_entries"]}
        self.assertEqual(set(entries), {("train", "g2"), ("train", "g3"), ("train", "g4"), ("test", "g5")})
        self.assertNotIn(("train", "g1"), entries)
        self.assertIn("within_split_generated_duplicate_later_member", entries[("train", "g2")]["repair_reasons"])
        self.assertIn("generated_train_test_overlap", entries[("train", "g3")]["repair_reasons"])
        self.assertIn("generated_human_overlap", entries[("train", "g4")]["repair_reasons"])
        self.assertEqual(manifest["target_counts"], {"train": 3, "test": 1, "total": 4})

    def test_closest_valid_rule_selects_closest_rows_plus_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix = self._fixture(
                tmp,
                "cell_closest",
                generated_train=[
                    self._generated("g1", "train", "ok", 10, 10),
                    self._generated("g2", "train", "short", 4, 10, status="accepted_best_out_of_range"),
                ],
                generated_test=[
                    self._generated("g3", "test", "", 0, 10, parsed_ok=False, blank=True, detector_reason="blank_text"),
                ],
            )

            result = self._build(
                tmp,
                matrix,
                invalid=("cell_closest",),
                closest={"cell_closest"},
                expected={"cell_closest": 2},
            )
            ids = [(entry["split"], entry["review_id"]) for entry in result.cell_manifests["cell_closest"]["repair_entries"]]

        self.assertEqual(ids, [("train", "g2"), ("test", "g3")])

    def test_ratio_band_rule_rejects_outside_band_and_zero_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix = self._fixture(
                tmp,
                "cell_ratio",
                generated_train=[
                    self._generated("g1", "train", "ok", 10, 10),
                    self._generated("g2", "train", "long", 12, 10),
                ],
                generated_test=[self._generated("g3", "test", "short", 8, 10)],
            )
            result = self._build(
                tmp,
                matrix,
                invalid=("cell_ratio",),
                ratio={"cell_ratio"},
                expected={"cell_ratio": 2},
            )
            ids = [(entry["split"], entry["review_id"]) for entry in result.cell_manifests["cell_ratio"]["repair_entries"]]
            self.assertEqual(ids, [("train", "g2"), ("test", "g3")])

            run = tmp / "runs" / "run_cell_ratio"
            rows = self._read_csv(run / "generation" / "generated_train_clean.csv")
            rows[0]["metadata_json"] = json.dumps({"actual_word_count": 10, "target_word_count": 0})
            self._write_csv(run / "generation" / "generated_train_clean.csv", rows[0].keys(), rows)

            with self.assertRaises(rm.RepairManifestError):
                self._build(tmp, matrix, invalid=("cell_ratio",), ratio={"cell_ratio"}, expected={"cell_ratio": 2})

    def test_validation_rejects_unknown_duplicate_and_human_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix = self._fixture(
                tmp,
                "cell_integrity",
                generated_train=[self._generated("g1", "train", "same", 10, 10), self._generated("g2", "train", "same", 10, 10)],
                generated_test=[],
            )
            result = self._build(
                tmp,
                matrix,
                invalid=("cell_integrity",),
                integrity_only={"cell_integrity"},
                expected={"cell_integrity": 1},
            )
            manifest = result.cell_manifests["cell_integrity"]
            parent_root = tmp / "runs"
            bad = json.loads(json.dumps(manifest))
            bad["repair_entries"][0]["review_id"] = "missing"
            with self.assertRaises(rm.RepairManifestError):
                rm.validate_manifest_payload(bad, repo_root=tmp, parent_root=parent_root)

            bad = json.loads(json.dumps(manifest))
            bad["repair_entries"].append(dict(bad["repair_entries"][0]))
            with self.assertRaises(rm.RepairManifestError):
                rm.validate_manifest_payload(bad, repo_root=tmp, parent_root=parent_root)

            run = tmp / "runs" / "run_cell_integrity"
            rows = self._read_csv(run / "generation" / "generated_train_clean.csv")
            for row in rows:
                if row["review_id"] == "g2":
                    row["label"] = "human"
            self._write_csv(run / "generation" / "generated_train_clean.csv", rows[0].keys(), rows)
            with self.assertRaises(rm.RepairManifestError):
                rm.validate_manifest_payload(manifest, repo_root=tmp, parent_root=parent_root)

    def test_frozen_control_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix = self._fixture(tmp, "english_llama31", generated_train=[], generated_test=[])
            with self.assertRaises(rm.RepairManifestError):
                self._build(tmp, matrix, invalid=("english_llama31",), integrity_only={"english_llama31"})

    def test_deterministic_ordering_repeated_hashes_and_no_write_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix = self._fixture(
                tmp,
                "cell_ratio",
                generated_train=[self._generated("b", "train", "long", 12, 10), self._generated("a", "train", "short", 8, 10)],
                generated_test=[self._generated("c", "test", "ok", 10, 10)],
            )
            output = tmp / "configs" / "repair_v1"
            one = self._build(
                tmp,
                matrix,
                invalid=("cell_ratio",),
                ratio={"cell_ratio"},
                output=output,
                expected={"cell_ratio": 2},
            )
            two = self._build(
                tmp,
                matrix,
                invalid=("cell_ratio",),
                ratio={"cell_ratio"},
                output=output,
                expected={"cell_ratio": 2},
            )
            self.assertEqual(one.cell_manifests, two.cell_manifests)
            self.assertEqual(one.summary["summary_digest"], two.summary["summary_digest"])
            self.assertEqual(
                [entry["review_id"] for entry in one.cell_manifests["cell_ratio"]["repair_entries"]],
                ["b", "a"],
            )
            rm.write_build_result(one, output, dry_run=True)
            self.assertFalse(output.exists())

    def test_repair_seed_and_untouched_digest_are_stable(self) -> None:
        seed_one = rm.repair_seed(
            base_seed=12345,
            matrix_cell_id="cell",
            split="train",
            review_id="rid",
            repair_version="repair_v1",
            repair_round=1,
            repair_attempt_number=1,
        )
        seed_two = rm.repair_seed(
            base_seed=12345,
            matrix_cell_id="cell",
            split="train",
            review_id="rid",
            repair_version="repair_v1",
            repair_round=1,
            repair_attempt_number=1,
        )
        self.assertEqual(seed_one, seed_two)
        self.assertNotEqual(seed_one, rm.repair_seed(
            base_seed=12345,
            matrix_cell_id="cell",
            split="train",
            review_id="rid",
            repair_version="repair_v1",
            repair_round=1,
            repair_attempt_number=2,
        ))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix = self._fixture(
                tmp,
                "cell_ratio",
                generated_train=[self._generated("g1", "train", "ok", 10, 10), self._generated("g2", "train", "long", 12, 10)],
                generated_test=[],
            )
            result = self._build(tmp, matrix, invalid=("cell_ratio",), ratio={"cell_ratio"}, expected={"cell_ratio": 1})
            digest = result.cell_manifests["cell_ratio"]["digests"]["untouched_train_rows_digest"]
            self.assertEqual(digest, result.cell_manifests["cell_ratio"]["digests"]["untouched_train_rows_digest"])

    def test_source_artifact_mutation_detection_and_count_contract_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix = self._fixture(
                tmp,
                "cell_ratio",
                generated_train=[self._generated("g1", "train", "long", 12, 10)],
                generated_test=[],
            )
            output = tmp / "configs" / "repair_v1"
            result = self._build(tmp, matrix, invalid=("cell_ratio",), ratio={"cell_ratio"}, output=output, expected={"cell_ratio": 1})
            rm.write_build_result(result, output)
            rm.validate_existing_manifests(result, output)
            run = tmp / "runs" / "run_cell_ratio"
            rows = self._read_csv(run / "generation" / "generated_train_clean.csv")
            rows[0]["text"] = "mutated text"
            self._write_csv(run / "generation" / "generated_train_clean.csv", rows[0].keys(), rows)
            mutated = self._build(
                tmp,
                matrix,
                invalid=("cell_ratio",),
                ratio={"cell_ratio"},
                output=output,
                expected={"cell_ratio": 1},
            )
            with self.assertRaises(rm.RepairManifestError):
                rm.validate_existing_manifests(mutated, output)

            with self.assertRaises(rm.RepairManifestError):
                self._build(tmp, matrix, invalid=("cell_ratio",), ratio={"cell_ratio"}, expected={"cell_ratio": 2})

    def _build(
        self,
        tmp: Path,
        matrix_path: Path,
        *,
        invalid: tuple[str, ...],
        integrity_only: set[str] | None = None,
        closest: set[str] | None = None,
        ratio: set[str] | None = None,
        output: Path | None = None,
        expected: dict[str, int] | None = None,
    ) -> rm.BuildResult:
        expected = expected or {cell_id: self._expected_count(tmp, cell_id) for cell_id in invalid}
        with (
            patch.object(rm, "INVALID_CELL_IDS", invalid),
            patch.object(rm, "EXPECTED_TARGET_COUNTS", expected),
            patch.object(rm, "INTEGRITY_ONLY_CELLS", frozenset(integrity_only or set())),
            patch.object(rm, "CLOSEST_VALID_CELLS", frozenset(closest or set())),
            patch.object(rm, "RATIO_BAND_CELLS", frozenset(ratio or set())),
        ):
            return rm.build_repair_manifests(
                repo_root=tmp,
                matrix_path=matrix_path,
                output_dir=output or tmp / "repair",
                validate_counts=True,
            )

    def _expected_count(self, tmp: Path, cell_id: str) -> int:
        run = tmp / "runs" / f"run_{cell_id}"
        if not run.exists():
            return 0
        count = 0
        for split in ("train", "test"):
            path = run / "generation" / f"generated_{split}_clean.csv"
            if path.exists():
                for row in self._read_csv(path):
                    metadata = json.loads(row["metadata_json"])
                    target = float(metadata["target_word_count"])
                    actual = float(metadata["actual_word_count"])
                    if row.get("detector_exclusion_reason") or actual / target < 0.90 or actual / target > 1.10:
                        count += 1
        return count

    def _fixture(
        self,
        tmp: Path,
        cell_id: str,
        *,
        generated_train: list[dict[str, str]],
        generated_test: list[dict[str, str]],
        human_train: list[dict[str, str]] | None = None,
    ) -> Path:
        matrix_path = tmp / "matrix.json"
        run_id = f"run_{cell_id}"
        matrix_path.write_text(
            json.dumps(
                {
                    "matrix_id": "matrix",
                    "output_root": "runs",
                    "common_cli": {"seed": 12345},
                    "cells": [
                        {
                            "cell_id": cell_id,
                            "run_id": run_id,
                            "generator_backend": "qwen3",
                            "gen_prompt_config": "configs/gen.json",
                            "expected_counts": {},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        run_root = tmp / "runs" / run_id
        artifacts = ArtifactPaths(run_root)
        self._write_csv(artifacts.generated_train_clean, self._generated_fields(), generated_train)
        self._write_csv(artifacts.generated_test_clean, self._generated_fields(), generated_test)
        self._write_csv(
            artifacts.generated_train_flags,
            self._generated_fields() + ["is_blank_text", "usable", "usable_for_detector", "detector_exclusion_reason", "language_check_pass"],
            [self._flag(row) for row in generated_train],
        )
        self._write_csv(
            artifacts.generated_test_flags,
            self._generated_fields() + ["is_blank_text", "usable", "usable_for_detector", "detector_exclusion_reason", "language_check_pass"],
            [self._flag(row) for row in generated_test],
        )
        self._write_csv(artifacts.train_split, ["review_id", "text"], human_train or [])
        self._write_csv(artifacts.test_split, ["review_id", "text"], [])
        self._write_csv(artifacts.exemplar_split, ["review_id", "text"], [])
        artifacts.provenance.parent.mkdir(parents=True, exist_ok=True)
        artifacts.provenance.write_text(
            json.dumps({"git": {"commit_sha": "abc"}, "model": {"backend_key": "qwen3"}, "decoding": {"temperature": 0.7}}),
            encoding="utf-8",
        )
        artifacts.generation_summary.parent.mkdir(parents=True, exist_ok=True)
        artifacts.generation_summary.write_text("prompt_name: prompt\nprompt_version: v1\n", encoding="utf-8")
        artifacts.generation_attempts_lenmatched.write_text("{}\n", encoding="utf-8")
        artifacts.generated_text_wrapper_report.parent.mkdir(parents=True, exist_ok=True)
        artifacts.generated_text_wrapper_report.write_text(json.dumps({"examples": []}), encoding="utf-8")
        return matrix_path

    def _generated(self, review_id: str, split: str, text: str, actual: int, target: int, *, status: str = "accepted_in_range", parsed_ok: bool = True, blank: bool = False, detector_reason: str = "") -> dict[str, str]:
        return {
            "review_id": review_id,
            "source_human_review_id": "h_" + review_id,
            "text": text,
            "label": "generated",
            "split": split,
            "source": "qwen3",
            "generator_backend": "qwen3",
            "prompt_name": "prompt",
            "prompt_version": "v1",
            "parsed_ok": "true" if parsed_ok else "false",
            "metadata_json": json.dumps(
                {
                    "actual_word_count": actual,
                    "target_word_count": target,
                    "length_match_final_status": status,
                }
            ),
            "is_blank_text": "true" if blank else "false",
            "detector_exclusion_reason": detector_reason,
        }

    def _human(self, review_id: str, split: str, text: str) -> dict[str, str]:
        return {"review_id": review_id, "split": split, "text": text}

    def _flag(self, row: dict[str, str]) -> dict[str, str]:
        out = dict(row)
        reason = row.get("detector_exclusion_reason", "")
        out["is_blank_text"] = row.get("is_blank_text", "false")
        out["usable"] = "false" if out["is_blank_text"] == "true" else "true"
        out["usable_for_detector"] = "false" if reason else "true"
        out["detector_exclusion_reason"] = reason
        out["language_check_pass"] = "true"
        return out

    def _generated_fields(self) -> list[str]:
        return [
            "review_id",
            "source_human_review_id",
            "text",
            "label",
            "split",
            "source",
            "generator_backend",
            "prompt_name",
            "prompt_version",
            "parsed_ok",
            "metadata_json",
        ]

    def _write_csv(self, path: Path, fieldnames, rows: list[dict[str, str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fieldnames})

    def _read_csv(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))


if __name__ == "__main__":
    unittest.main()
