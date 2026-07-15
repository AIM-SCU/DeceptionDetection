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

from unified_baseline import repair_generation as rg
from unified_baseline import repair_manifest as rm
from unified_baseline.artifacts import ArtifactPaths
from unified_baseline.data.schema import GENERATED_COLUMNS, load_generated_rows


class RepairGenerationTests(unittest.TestCase):
    def test_successful_integrity_repair_preserves_untouched_rows_and_no_downstream_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            result = rg.run_repair_generation(
                **fx.run_kwargs(),
                generator=self._sequence_generator([self._ten_words("fresh")]),
            )

            self.assertEqual(result.outcome, "success")
            self.assertEqual(result.completed_count, 1)
            new_artifacts = ArtifactPaths(result.output_path)
            rows = list(load_generated_rows(new_artifacts.generated_train_clean))
            self.assertEqual([row.review_id for row in rows], ["gen_train_h1", "gen_train_h2"])
            self.assertEqual(rows[0].to_dict(), fx.parent_train_rows()[0])
            self.assertEqual(rows[1].text, self._ten_words("fresh"))
            self.assertFalse(new_artifacts.integrity_dir.exists())
            self.assertFalse(new_artifacts.detector_dir.exists())
            self.assertFalse(new_artifacts.eval_inputs_dir.exists())

    def test_ratio_closest_and_overlapping_reasons_require_strict_band(self) -> None:
        for rule in ("ratio", "closest", "overlap"):
            with self.subTest(rule=rule), tempfile.TemporaryDirectory() as tmpdir:
                fx = self._fixture(Path(tmpdir), rule=rule)
                result = rg.run_repair_generation(
                    **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=2)),
                    generator=self._sequence_generator([
                        "one two three four five six seven eight",
                        "one two three four five six seven eight nine ten",
                    ]),
                )
                self.assertEqual(result.outcome, "success")
                attempts = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)
                self.assertIn("length_ratio_out_of_range", attempts[0]["rejection_reasons"])
                self.assertTrue(attempts[1]["selected_as_canonical_replacement"])

    def test_rejects_invalid_outputs_and_aggregates_unresolved_without_canonical_merge(self) -> None:
        cases = [
            ("blank", ["   "], "blank_output"),
            ("parse", [""], "parse_failure"),
            ("wrong_language", ["यो राम्रो छ"], "wrong_language"),
            ("wrapper", ['{"Review": "wrapped text", "Review_Score": 5}'], "wrapper_invalid"),
            ("own_original", ["invalid duplicate text"], "reproduces_original_invalid_text"),
            ("human_collision", ["human collision text"], "text_collision:human"),
            ("untouched_collision", ["untouched text"], "text_collision:untouched_generated"),
        ]
        for name, outputs, expected_reason in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                fx = self._fixture(Path(tmpdir), rule="integrity", human_text="human collision text")
                result = rg.run_repair_generation(
                    **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=1)),
                    generator=self._sequence_generator(outputs),
                )
                self.assertEqual(result.outcome, "failed")
                self.assertEqual(result.unresolved, ("train:gen_train_h2",))
                self.assertFalse((result.output_path / "generation" / "generated_train_clean.csv").exists())
                attempt = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)[0]
                self.assertTrue(any(reason.startswith(expected_reason) for reason in attempt["rejection_reasons"]))

    def test_collision_between_two_accepted_replacements_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="two_targets")
            result = rg.run_repair_generation(
                **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=1)),
                generator=self._sequence_generator([self._ten_words("shared"), self._ten_words("shared")]),
            )
            self.assertEqual(result.outcome, "failed")
            self.assertEqual(result.unresolved, ("train:gen_train_h3",))
            attempts = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)
            self.assertTrue(attempts[0]["selected_as_canonical_replacement"])
            self.assertTrue(any(reason.startswith("text_collision:replacement") for reason in attempts[1]["rejection_reasons"]))

    def test_deterministic_retry_seeds_attempt_exhaustion_and_no_budget_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio")
            result = rg.run_repair_generation(
                **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=2)),
                generator=self._sequence_generator(["too short", "still short"]),
            )
            self.assertEqual(result.outcome, "failed")
            attempts = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)
            self.assertEqual(len(attempts), 2)
            self.assertNotEqual(attempts[0]["seed"], attempts[1]["seed"])
            self.assertEqual(attempts[0]["attempt_number"], 1)
            self.assertEqual(attempts[1]["attempt_number"], 2)

    def test_checkpoint_restart_skips_completed_and_matches_uninterrupted_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            fx1 = self._fixture(base / "restart", rule="two_targets")
            with self.assertRaises(rg.RepairGenerationError):
                rg.run_repair_generation(
                    **fx1.run_kwargs(),
                    generator=self._sequence_generator([self._ten_words("first"), self._ten_words("second")]),
                    stop_after_accepts=1,
                )
            resumed = rg.run_repair_generation(
                **fx1.run_kwargs(),
                generator=self._sequence_generator([self._ten_words("second")]),
            )

            fx2 = self._fixture(base / "fresh", rule="two_targets")
            fresh = rg.run_repair_generation(
                **fx2.run_kwargs(),
                generator=self._sequence_generator([self._ten_words("first"), self._ten_words("second")]),
            )

            self.assertEqual(
                (resumed.output_path / "generation" / "generated_train_clean.csv").read_bytes(),
                (fresh.output_path / "generation" / "generated_train_clean.csv").read_bytes(),
            )
            checkpoint = json.loads((resumed.output_path / "generation" / rg.CHECKPOINT_NAME).read_text())
            self.assertEqual(checkpoint["completed_count"], 2)

    def test_checkpoint_manifest_parent_and_output_safety_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            with self.assertRaises(rg.RepairGenerationError):
                rg.dry_run_repair_generation(**fx.dry_kwargs(cell_id="english_llama31"))

            with self.assertRaises(rg.RepairGenerationError):
                rg.dry_run_repair_generation(**fx.dry_kwargs(repair_output_root=fx.parent_output_root))

            manifest = json.loads(fx.manifest_path.read_text())
            manifest["target_counts"]["total"] = 999
            fx.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(rg.RepairGenerationError):
                rg.dry_run_repair_generation(**fx.dry_kwargs())

        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            rows = self._read_csv(fx.parent_run / "generation" / "generated_train_clean.csv")
            rows[0]["text"] = "mutated parent"
            self._write_csv(fx.parent_run / "generation" / "generated_train_clean.csv", rows[0].keys(), rows)
            with self.assertRaises(rg.RepairGenerationError):
                rg.dry_run_repair_generation(**fx.dry_kwargs())

        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            with self.assertRaises(rg.RepairGenerationError):
                rg.run_repair_generation(
                    **fx.run_kwargs(),
                    generator=self._sequence_generator([self._ten_words("first")]),
                    stop_after_accepts=1,
                )
            checkpoint = json.loads((fx.repair_run / "generation" / rg.CHECKPOINT_NAME).read_text())
            checkpoint["manifest_sha256"] = "bad"
            (fx.repair_run / "generation" / rg.CHECKPOINT_NAME).write_text(json.dumps(checkpoint), encoding="utf-8")
            with self.assertRaises(rg.RepairGenerationError):
                rg.run_repair_generation(**fx.run_kwargs(), generator=self._sequence_generator(["second"]))

    def test_dry_run_no_writes_and_reports_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio")
            result = rg.dry_run_repair_generation(**fx.dry_kwargs())
            self.assertEqual(result.target_counts["total"], 1)
            self.assertEqual(result.untouched_counts["train"], 1)
            self.assertFalse(fx.repair_output_root.exists())

    def _fixture(self, tmp: Path, *, rule: str, human_text: str = "") -> "_Fixture":
        tmp.mkdir(parents=True, exist_ok=True)
        parent_root = tmp / "runs" / "parents"
        run_id = "run_cell"
        parent_run = parent_root / run_id
        artifacts = ArtifactPaths(parent_run)
        train_rows = [
            self._generated_row("gen_train_h1", "h1", "untouched text", 10, 10),
            self._generated_row("gen_train_h2", "h2", "invalid duplicate text", 4 if rule in {"ratio", "overlap"} else 10, 10),
        ]
        expected_count = 1
        integrity_only = {"cell"}
        ratio = set()
        closest = set()
        if rule == "ratio":
            integrity_only = set()
            ratio = {"cell"}
        elif rule == "closest":
            integrity_only = set()
            closest = {"cell"}
            train_rows[1]["metadata_json"] = self._metadata(4, 10, status="accepted_best_out_of_range")
        elif rule == "overlap":
            ratio = {"cell"}
            train_rows[1]["detector_exclusion_reason"] = "detector_excluded"
        elif rule == "two_targets":
            expected_count = 2
            train_rows.append(self._generated_row("gen_train_h3", "h3", "another invalid", 10, 10, detector_reason="detector_excluded"))

        if rule in {"integrity", "two_targets"}:
            train_rows[1]["detector_exclusion_reason"] = "detector_excluded"

        self._write_csv(artifacts.generated_train_clean, GENERATED_COLUMNS, train_rows)
        self._write_csv(artifacts.generated_test_clean, GENERATED_COLUMNS, [])
        self._write_csv(artifacts.generated_train_flags, list(GENERATED_COLUMNS) + self._flag_fields(), [self._flag(row) for row in train_rows])
        self._write_csv(artifacts.generated_test_flags, list(GENERATED_COLUMNS) + self._flag_fields(), [])
        self._write_csv(artifacts.train_split, ["review_id", "text", "language", "domain"], [{"review_id": "h100", "text": human_text, "language": "english", "domain": "movie"}] if human_text else [])
        self._write_csv(artifacts.test_split, ["review_id", "text", "language", "domain"], [])
        self._write_csv(artifacts.exemplar_split, ["review_id", "text", "language", "domain"], [])
        artifacts.generation_attempts_lenmatched.parent.mkdir(parents=True, exist_ok=True)
        artifacts.generation_attempts_lenmatched.write_text("{}\n", encoding="utf-8")
        artifacts.provenance.parent.mkdir(parents=True, exist_ok=True)
        artifacts.provenance.write_text(json.dumps({"git": {"commit_sha": "abc"}, "model": {"backend_key": "fake"}, "decoding": {"temperature": 0.0}}), encoding="utf-8")
        artifacts.generation_summary.write_text("prompt_name: prompt\nprompt_version: v1\n", encoding="utf-8")
        artifacts.generated_text_wrapper_report.parent.mkdir(parents=True, exist_ok=True)
        artifacts.generated_text_wrapper_report.write_text(json.dumps({"examples": []}), encoding="utf-8")
        matrix_path = tmp / "matrix.json"
        matrix_path.write_text(
            json.dumps(
                {
                    "matrix_id": "matrix",
                    "output_root": str(parent_root.relative_to(tmp)),
                    "common_cli": {"seed": 123},
                    "cells": [
                        {
                            "cell_id": "cell",
                            "run_id": run_id,
                            "generator_backend": "fake",
                            "gen_prompt_config": "configs/prompt.json",
                            "language": "english",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        manifest_dir = tmp / "manifests"
        with (
            patch.object(rm, "INVALID_CELL_IDS", ("cell",)),
            patch.object(rm, "EXPECTED_TARGET_COUNTS", {"cell": expected_count}),
            patch.object(rm, "INTEGRITY_ONLY_CELLS", frozenset(integrity_only)),
            patch.object(rm, "CLOSEST_VALID_CELLS", frozenset(closest)),
            patch.object(rm, "RATIO_BAND_CELLS", frozenset(ratio)),
        ):
            result = rm.build_repair_manifests(repo_root=tmp, matrix_path=matrix_path, output_dir=manifest_dir)
            rm.write_build_result(result, manifest_dir)
        return _Fixture(
            tmp=tmp,
            matrix_path=matrix_path,
            manifest_path=manifest_dir / "cell.repair_manifest.json",
            parent_output_root=parent_root,
            parent_run=parent_run,
            repair_output_root=tmp / "runs" / "repair",
        )

    def _generated_row(self, review_id: str, human_id: str, text: str, actual: int, target: int, *, detector_reason: str = "") -> dict[str, str]:
        return {
            "review_id": review_id,
            "source_human_review_id": human_id,
            "text": text,
            "label": "generated",
            "split": "train",
            "language": "english",
            "domain": "movie",
            "sentiment": "positive",
            "source": "fake",
            "generator_backend": "fake",
            "prompt_name": "prompt",
            "prompt_version": "v1",
            "generation_attempt": "1",
            "raw_output": text,
            "parsed_ok": "true",
            "metadata_json": self._metadata(actual, target),
            "detector_exclusion_reason": detector_reason,
        }

    def _metadata(self, actual: int, target: int, *, status: str = "accepted_in_range") -> str:
        return json.dumps({"actual_word_count": actual, "target_word_count": target, "length_match_final_status": status}, sort_keys=True)

    def _flag(self, row: dict[str, str]) -> dict[str, str]:
        out = dict(row)
        reason = row.get("detector_exclusion_reason", "")
        out.update(
            {
                "has_required_fields": "true",
                "is_blank_text": "false",
                "usable": "true",
                "usable_for_detector": "false" if reason else "true",
                "detector_exclusion_reason": reason,
                "dup_exact_within_split": "false",
                "dup_exact_global": "false",
                "matches_exemplar_exact": "false",
                "matches_human_train_exact": "false",
                "matches_human_test_exact": "false",
                "matches_any_human_exact": "false",
                "language_check_applied": "true",
                "expected_script_present": "true",
                "unexpected_script_present": "false",
                "language_check_pass": "true",
            }
        )
        return out

    def _flag_fields(self) -> list[str]:
        return [
            "has_required_fields",
            "is_blank_text",
            "usable",
            "usable_for_detector",
            "detector_exclusion_reason",
            "dup_exact_within_split",
            "dup_exact_global",
            "matches_exemplar_exact",
            "matches_human_train_exact",
            "matches_human_test_exact",
            "matches_any_human_exact",
            "language_check_applied",
            "expected_script_present",
            "unexpected_script_present",
            "language_check_pass",
        ]

    def _sequence_generator(self, outputs: list[str]):
        values = list(outputs)

        def generate(entry, seed, attempt):
            del entry, seed, attempt
            if not values:
                return outputs[-1]
            return values.pop(0)

        return generate

    def _ten_words(self, prefix: str) -> str:
        return " ".join(f"{prefix}{index}" for index in range(10))

    def _write_csv(self, path: Path, fieldnames, rows: list[dict[str, str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fieldnames})

    def _read_csv(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def _read_jsonl(self, path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class _Fixture:
    def __init__(
        self,
        *,
        tmp: Path,
        matrix_path: Path,
        manifest_path: Path,
        parent_output_root: Path,
        parent_run: Path,
        repair_output_root: Path,
    ) -> None:
        self.tmp = tmp
        self.matrix_path = matrix_path
        self.manifest_path = manifest_path
        self.parent_output_root = parent_output_root
        self.parent_run = parent_run
        self.repair_output_root = repair_output_root
        self.repair_run = repair_output_root / "cell_repair_v1"

    def dry_kwargs(self, **overrides):
        payload = {
            "repo_root": self.tmp,
            "parent_matrix": self.matrix_path,
            "manifest_path": self.manifest_path,
            "cell_id": "cell",
            "parent_output_root": self.parent_output_root,
            "repair_output_root": self.repair_output_root,
            "config": rg.RepairGenerationConfig(),
        }
        payload.update(overrides)
        return payload

    def run_kwargs(self, **overrides):
        return self.dry_kwargs(**overrides)

    def parent_train_rows(self) -> list[dict]:
        return [row.to_dict() for row in load_generated_rows(self.parent_run / "generation" / "generated_train_clean.csv")]


if __name__ == "__main__":
    unittest.main()
