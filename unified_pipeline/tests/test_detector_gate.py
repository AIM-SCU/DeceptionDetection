from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.config import ResolvedConfig
from unified_baseline.data.schema import (
    CanonicalReviewRow,
    GeneratedReviewRow,
    write_canonical_csv,
    write_integrity_flags_csv,
)
from unified_baseline.eval_inputs.detector_inputs import build_detector_inputs
from unified_baseline.integrity.detector_gate import (
    DetectorGateInputRow,
    evaluate_detector_gate,
)
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext


class DetectorGateTests(unittest.TestCase):
    def test_generic_usable_can_be_false_for_detector_when_leaky(self) -> None:
        result = evaluate_detector_gate(
            train_rows=(self._gate_row("g1", "Human text", "train"),),
            test_rows=(self._gate_row("g2", "Clean generated", "test"),),
            exemplar_rows=(),
            human_train_rows=(self._human_row("h1", "Human text", "train"),),
            human_test_rows=(self._human_row("h2", "Different human", "test"),),
        )

        train_status = result.train_statuses[0]
        self.assertFalse(train_status.usable_for_detector)
        self.assertIn("generated_human_exact_leakage", train_status.detector_exclusion_reason or "")
        self.assertEqual(result.report["generated_vs_human_exact_leakage_count"], 1)

    def test_generated_train_test_overlap_is_excluded_and_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), "overlap")
            self._write_splits(context)
            self._write_integrity(
                context,
                train_rows=(
                    self._generated_integrity_row("g_train_clean", "Unique train generated", "train"),
                    self._generated_integrity_row("g_train_overlap", "  SAME  Generated Text ", "train"),
                ),
                test_rows=(
                    self._generated_integrity_row("g_test_clean", "Unique test generated", "test"),
                    self._generated_integrity_row("g_test_overlap", "same generated text", "test"),
                ),
            )

            build_detector_inputs(context)

            train_ids = self._read_ids(context.artifacts.detector_train)
            test_ids = self._read_ids(context.artifacts.detector_test)
            self.assertIn("g_train_clean", train_ids)
            self.assertIn("g_test_clean", test_ids)
            self.assertNotIn("g_train_overlap", train_ids)
            self.assertNotIn("g_test_overlap", test_ids)
            report = self._read_report(context)
            self.assertEqual(report["detector_validity_status"], "caution")
            self.assertEqual(report["generated_train_test_overlap_count"], 1)
            self.assertEqual(report["excluded_from_detector_train_count"], 1)
            self.assertEqual(report["excluded_from_detector_test_count"], 1)

    def test_within_test_duplicate_keeps_one_copy_for_detector(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), "within_duplicate")
            self._write_splits(context)
            self._write_integrity(
                context,
                train_rows=(self._generated_integrity_row("g_train_clean", "Unique train generated", "train"),),
                test_rows=(
                    self._generated_integrity_row("g_test_first", "Duplicate generated", "test"),
                    self._generated_integrity_row("g_test_second", " duplicate   generated ", "test"),
                    self._generated_integrity_row("g_test_clean", "Another generated", "test"),
                ),
            )

            build_detector_inputs(context)

            test_ids = self._read_ids(context.artifacts.detector_test)
            self.assertIn("g_test_first", test_ids)
            self.assertIn("g_test_clean", test_ids)
            self.assertNotIn("g_test_second", test_ids)
            report = self._read_report(context)
            self.assertEqual(report["generated_test_duplicate_count"], 1)
            self.assertEqual(report["excluded_from_detector_test_count"], 1)

    def test_generated_vs_human_exact_leakage_is_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), "human_leakage")
            self._write_splits(context)
            self._write_integrity(
                context,
                train_rows=(self._generated_integrity_row("g_train_clean", "Unique train generated", "train"),),
                test_rows=(
                    self._generated_integrity_row("g_test_leak", "Train human one", "test"),
                    self._generated_integrity_row("g_test_clean", "Unique test generated", "test"),
                ),
            )

            build_detector_inputs(context)

            test_ids = self._read_ids(context.artifacts.detector_test)
            self.assertNotIn("g_test_leak", test_ids)
            self.assertIn("g_test_clean", test_ids)
            report = self._read_report(context)
            self.assertEqual(report["generated_vs_human_exact_leakage_count"], 1)

    def test_generated_vs_exemplar_exact_leakage_is_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), "exemplar_leakage")
            self._write_splits(context)
            self._write_integrity(
                context,
                train_rows=(self._generated_integrity_row("g_train_clean", "Unique train generated", "train"),),
                test_rows=(
                    self._generated_integrity_row("g_test_leak", "Exemplar one", "test"),
                    self._generated_integrity_row("g_test_clean", "Unique test generated", "test"),
                ),
            )

            build_detector_inputs(context)

            test_ids = self._read_ids(context.artifacts.detector_test)
            self.assertNotIn("g_test_leak", test_ids)
            self.assertIn("g_test_clean", test_ids)
            report = self._read_report(context)
            self.assertEqual(report["generated_vs_exemplar_exact_leakage_count"], 1)

    def test_catastrophic_collapse_invalidates_detector_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), "collapse")
            self._write_splits(context)
            test_rows = tuple(
                self._generated_integrity_row(f"g_test_{index}", "Collapsed A" if index % 2 else "Collapsed B", "test")
                for index in range(30)
            )
            self._write_integrity(
                context,
                train_rows=(self._generated_integrity_row("g_train_clean", "Unique train generated", "train"),),
                test_rows=test_rows,
            )

            with self.assertRaisesRegex(ValueError, "low_unique_generated_test_ratio"):
                build_detector_inputs(context)

            report = self._read_report(context)
            self.assertEqual(report["detector_validity_status"], "invalid")
            self.assertIn("low_unique_generated_test_ratio", report["detector_validity_reasons"])
            self.assertIn("low_unique_generated_test_count", report["detector_validity_reasons"])

    def test_clean_data_builds_detector_inputs_and_preserves_text_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), "clean")
            self._write_splits(context)
            self._write_integrity(
                context,
                train_rows=(
                    self._generated_integrity_row(
                        "g_train_clean",
                        "Generated review text only",
                        "train",
                        metadata_json='{"Review_Score": 9, "generator": "qwen3"}',
                    ),
                ),
                test_rows=(
                    self._generated_integrity_row(
                        "g_test_clean",
                        "Another generated review",
                        "test",
                        metadata_json='{"source_type": "generated", "review_id": "g_test_clean"}',
                    ),
                ),
            )

            build_detector_inputs(context)

            report = self._read_report(context)
            self.assertEqual(report["detector_validity_status"], "valid")
            train_rows = self._read_rows(context.artifacts.detector_train)
            generated_rows = [row for row in train_rows if row["label"] == "generated"]
            self.assertEqual(generated_rows[0]["text"], "Generated review text only")
            self.assertNotIn("Review_Score", generated_rows[0]["text"])
            self.assertNotIn("source_type", generated_rows[0]["text"])
            self.assertNotIn("review_id", generated_rows[0]["text"])
            self.assertNotIn("generator", generated_rows[0]["text"])

    def test_human_train_test_overlap_invalidates_detector_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), "human_overlap")
            self._write_splits(context, human_test_text="Train human one")
            self._write_integrity(
                context,
                train_rows=(self._generated_integrity_row("g_train_clean", "Unique train generated", "train"),),
                test_rows=(self._generated_integrity_row("g_test_clean", "Unique test generated", "test"),),
            )

            with self.assertRaisesRegex(ValueError, "human_train_test_overlap"):
                build_detector_inputs(context)

            report = self._read_report(context)
            self.assertEqual(report["detector_validity_status"], "invalid")
            self.assertEqual(report["human_train_test_overlap_count"], 1)

    def _make_context(self, tmp: Path, run_id: str) -> RunContext:
        for filename in ("gen.json", "single.json", "pairwise.json"):
            (tmp / filename).write_text("{}", encoding="utf-8")
        human_dataset = tmp / "human.csv"
        split_manifest = tmp / "splits.json"
        human_dataset.write_text("review_id,text,language,domain,sentiment,source\n", encoding="utf-8")
        split_manifest.write_text(json.dumps({"exemplar": [], "train": [], "test": []}) + "\n", encoding="utf-8")

        context = RunContext(
            config=ResolvedConfig(
                run_id=run_id,
                language="english",
                domain="hotel_reviews",
                human_dataset=human_dataset,
                split_manifest=split_manifest,
                gen_prompt_config=tmp / "gen.json",
                single_judge_prompt_config=tmp / "single.json",
                pairwise_judge_prompt_config=tmp / "pairwise.json",
                generator_backend="mock_generator",
                judge_backend="mock_judge",
                single_judge_backend="mock_judge",
                pairwise_judge_backend="mock_judge",
                generator_temperature=0.7,
                generator_top_p=0.95,
                generator_max_new_tokens=128,
                judge_temperature=0.0,
                judge_top_p=1.0,
                judge_max_new_tokens=128,
                k_match=1,
                resume=False,
                overwrite=False,
                start_from=None,
                stop_after=None,
                skip_detector=False,
                skip_single_judge=False,
                skip_pairwise=False,
                seed=123,
                num_workers=1,
                test_retest_fraction=0.2,
                out_root=tmp / "runs",
                run_root=tmp / "runs" / run_id,
            ),
            logger=configure_logging(),
        )
        context.write_bootstrap_files("python test")
        return context

    def _write_splits(self, context: RunContext, *, human_test_text: str = "Test human one") -> None:
        write_canonical_csv(
            context.artifacts.exemplar_split,
            (self._human_row("e1", "Exemplar one", "exemplar"),),
        )
        write_canonical_csv(
            context.artifacts.train_split,
            (self._human_row("t1", "Train human one", "train"),),
        )
        write_canonical_csv(
            context.artifacts.test_split,
            (self._human_row("u1", human_test_text, "test"),),
        )

    def _write_integrity(
        self,
        context: RunContext,
        *,
        train_rows: tuple[dict[str, str], ...],
        test_rows: tuple[dict[str, str], ...],
    ) -> None:
        write_integrity_flags_csv(context.artifacts.generated_train_flags, train_rows)
        write_integrity_flags_csv(context.artifacts.generated_test_flags, test_rows)

    def _generated_integrity_row(
        self,
        review_id: str,
        text: str,
        split: str,
        *,
        metadata_json: str | None = None,
    ) -> dict[str, str | int | None]:
        row = GeneratedReviewRow(
            review_id=review_id,
            source_human_review_id=f"human_{review_id}",
            text=text,
            label="generated",
            split=split,
            language="english",
            domain="hotel_reviews",
            sentiment="POS",
            source="mock_generator",
            generator_backend="mock_generator",
            prompt_name="test_prompt",
            prompt_version="v1",
            generation_attempt=1,
            raw_output=text,
            parsed_ok=True,
            metadata_json=metadata_json,
        ).to_dict()
        row.update(
            {
                "has_required_fields": "true",
                "is_blank_text": "false",
                "usable": "true",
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
        return row

    def _human_row(self, review_id: str, text: str, split: str) -> CanonicalReviewRow:
        return CanonicalReviewRow(
            review_id=review_id,
            text=text,
            label="human",
            split=split,
            language="english",
            domain="hotel_reviews",
            sentiment="POS",
            source="human",
            metadata_json=None,
        )

    def _gate_row(self, review_id: str, text: str, split: str) -> DetectorGateInputRow:
        return DetectorGateInputRow(
            review_id=review_id,
            text=text,
            split=split,
            usable=True,
            has_required_fields=True,
            is_blank_text=False,
        )

    def _read_ids(self, path: Path) -> list[str]:
        return [row["review_id"] for row in self._read_rows(path)]

    def _read_rows(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def _read_report(self, context: RunContext) -> dict[str, object]:
        with context.artifacts.detector_leakage_report.open("r", encoding="utf-8") as handle:
            return json.load(handle)


if __name__ == "__main__":
    unittest.main()
