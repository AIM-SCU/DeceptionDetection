from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.config import ResolvedConfig
from unified_baseline.data.schema import (
    GENERATED_COLUMNS,
    INTEGRITY_FLAG_COLUMNS,
    CanonicalReviewRow,
    GeneratedReviewRow,
    write_canonical_csv,
    write_generated_csv,
)
from unified_baseline.integrity.duplicate_checks import check_duplicate_rows
from unified_baseline.integrity.generated_text_wrappers import detect_generated_text_wrapper
from unified_baseline.integrity.leakage_checks import check_leakage_rows
from unified_baseline.integrity.schema_checks import check_generated_row_schema
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext
from unified_baseline.stage_runner import integrity


class IntegrityMilestoneTests(unittest.TestCase):
    def test_exact_duplicate_flagging(self) -> None:
        train_rows = (
            self._generated_row("g1", "Same text", "train"),
            self._generated_row("g2", "Same text", "train"),
            self._generated_row("g3", "Unique train", "train"),
        )
        test_rows = (
            self._generated_row("g4", "Unique test", "test"),
            self._generated_row("g5", "Same text", "test"),
        )

        train_flags, test_flags = check_duplicate_rows(train_rows, test_rows)

        self.assertEqual([flag.dup_exact_within_split for flag in train_flags], [True, True, False])
        self.assertEqual([flag.dup_exact_global for flag in train_flags], [True, True, False])
        self.assertEqual([flag.dup_exact_within_split for flag in test_flags], [False, False])
        self.assertEqual([flag.dup_exact_global for flag in test_flags], [False, True])

    def test_exact_human_overlap_flagging(self) -> None:
        exemplar_rows = (self._human_row("e1", "नमुना पाठ", "exemplar"),)
        human_train_rows = (self._human_row("t1", "प्रशिक्षण चुहावट", "train"),)
        human_test_rows = (self._human_row("u1", "परीक्षण चुहावट", "test"),)
        train_rows = (
            self._generated_row("g1", "नमुना पाठ", "train"),
            self._generated_row("g2", "प्रशिक्षण चुहावट", "train"),
            self._generated_row("g3", "सफा प्रशिक्षण पाठ", "train"),
        )
        test_rows = (
            self._generated_row("g4", "परीक्षण चुहावट", "test"),
            self._generated_row("g5", "सफा परीक्षण पाठ", "test"),
        )

        train_flags, test_flags = check_leakage_rows(
            train_rows,
            test_rows,
            exemplar_rows,
            human_train_rows,
            human_test_rows,
        )

        self.assertEqual([flag.matches_exemplar_exact for flag in train_flags], [True, False, False])
        self.assertEqual([flag.matches_human_train_exact for flag in train_flags], [False, True, False])
        self.assertEqual([flag.matches_any_human_exact for flag in train_flags], [True, True, False])
        self.assertEqual([flag.matches_human_test_exact for flag in test_flags], [True, False])
        self.assertEqual([flag.matches_any_human_exact for flag in test_flags], [True, False])

    def test_blank_and_usable_flagging(self) -> None:
        blank_row = self._generated_row("g1", "   ", "train")
        usable_row = self._generated_row("g2", "A usable review", "train")

        blank_result = check_generated_row_schema(blank_row)
        usable_result = check_generated_row_schema(usable_row)

        self.assertTrue(blank_result.has_required_fields)
        self.assertTrue(blank_result.is_blank_text)
        self.assertFalse(blank_result.usable)
        self.assertTrue(usable_result.has_required_fields)
        self.assertFalse(usable_result.is_blank_text)
        self.assertTrue(usable_result.usable)

    def test_integrity_stage_writes_flags_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            run_root = tmp / "runs" / "integrity_smoke"

            human_csv = tmp / "human.csv"
            split_json = tmp / "splits.json"
            gen_prompt = tmp / "gen.json"
            single_prompt = tmp / "single.json"
            pairwise_prompt = tmp / "pairwise.json"
            for path in (gen_prompt, single_prompt, pairwise_prompt):
                path.write_text("{}", encoding="utf-8")

            config = ResolvedConfig(
                run_id="integrity_smoke",
                language="nepali",
                domain="movie_reviews",
                human_dataset=human_csv,
                split_manifest=split_json,
                gen_prompt_config=gen_prompt,
                single_judge_prompt_config=single_prompt,
                pairwise_judge_prompt_config=pairwise_prompt,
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
                k_match=3,
                resume=False,
                overwrite=False,
                start_from=None,
                stop_after=None,
                skip_detector=False,
                skip_single_judge=False,
                skip_pairwise=False,
                seed=12345,
                num_workers=1,
                test_retest_fraction=0.2,
                out_root=tmp / "runs",
                run_root=run_root,
            )
            logger = configure_logging()
            context = RunContext(config=config, logger=logger)
            context.write_bootstrap_files("python smoke")

            self._write_human_fixture_files(context)
            self._write_generated_fixture_files(context)
            context.write_yaml_file(context.artifacts.split_summary, {"status": "ok"})

            integrity(context)

            self.assertTrue(context.artifacts.generated_train_flags.exists())
            self.assertTrue(context.artifacts.generated_test_flags.exists())
            self.assertTrue(context.artifacts.integrity_summary.exists())
            self.assertTrue(context.artifacts.detector_leakage_report.exists())
            self.assertTrue(context.artifacts.generated_text_wrapper_report.exists())
            self.assertEqual(context.artifacts.stage_status_path("integrity").read_text(encoding="utf-8").strip(), "complete")

            with context.artifacts.generated_train_flags.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames or ()), tuple(GENERATED_COLUMNS) + tuple(INTEGRITY_FLAG_COLUMNS))

            with context.artifacts.integrity_summary.open("r", encoding="utf-8") as handle:
                summary = yaml.safe_load(handle)

            self.assertEqual(summary["train_row_count"], 4)
            self.assertEqual(summary["test_row_count"], 4)
            self.assertEqual(summary["train_usable_count"], 4)
            self.assertEqual(summary["train_blank_count"], 0)
            self.assertEqual(summary["train_dup_exact_within_split_count"], 2)
            self.assertEqual(summary["train_dup_exact_global_count"], 3)
            self.assertEqual(summary["train_matches_exemplar_exact_count"], 1)
            self.assertEqual(summary["train_matches_human_train_exact_count"], 1)
            self.assertEqual(summary["train_matches_human_test_exact_count"], 0)
            self.assertEqual(summary["train_matches_any_human_exact_count"], 2)
            self.assertEqual(summary["train_language_check_pass_count"], 4)
            self.assertEqual(summary["test_usable_count"], 4)
            self.assertEqual(summary["test_blank_count"], 0)
            self.assertEqual(summary["test_dup_exact_within_split_count"], 0)
            self.assertEqual(summary["test_dup_exact_global_count"], 2)
            self.assertEqual(summary["test_matches_exemplar_exact_count"], 0)
            self.assertEqual(summary["test_matches_human_train_exact_count"], 1)
            self.assertEqual(summary["test_matches_human_test_exact_count"], 1)
            self.assertEqual(summary["test_matches_any_human_exact_count"], 2)
            self.assertEqual(summary["test_language_check_pass_count"], 4)
            self.assertEqual(summary["detector_gate"]["detector_validity_status"], "invalid")
            self.assertIn("no_usable_generated_train_rows_for_detector", summary["detector_gate"]["detector_validity_reasons"])
            self.assertEqual(summary["generated_text_wrapper"]["status"], "pass")
            self.assertEqual(summary["generated_text_wrapper"]["suspicious_wrapper_count"], 0)

            with context.artifacts.detector_leakage_report.open("r", encoding="utf-8") as handle:
                detector_report = json.load(handle)
            self.assertEqual(detector_report["generated_train_test_overlap_count"], 2)
            self.assertEqual(detector_report["generated_vs_human_exact_leakage_count"], 4)
            self.assertEqual(detector_report["generated_vs_exemplar_exact_leakage_count"], 1)

    def test_generated_text_wrapper_detector_passes_clean_text(self) -> None:
        finding = detect_generated_text_wrapper(self._generated_row("g1", "A clean hotel review.", "train"))

        self.assertIsNone(finding)

    def test_generated_text_wrapper_detector_flags_json_text(self) -> None:
        finding = detect_generated_text_wrapper(
            self._generated_row("g1", '{"Review": "A wrapped review.", "Review_Score": 10}', "train")
        )

        self.assertIsNotNone(finding)
        assert finding is not None
        self.assertIn("contains_review_score", finding.reasons)
        self.assertIn("json_object_contains_review_field", finding.reasons)
        self.assertIn("Review", finding.json_keys)

    def test_mock_generator_wrapper_text_warns_without_breaking_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_integrity_context(Path(tmpdir), generator_backend="mock_generator")
            self._write_human_fixture_files(context)
            self._write_generated_fixture_files(context, wrapper_text=True)
            context.write_yaml_file(context.artifacts.split_summary, {"status": "ok"})

            integrity(context)

            self.assertEqual(context.stage_status("integrity"), "complete")
            with context.artifacts.generated_text_wrapper_report.open("r", encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertEqual(report["status"], "warning")
            self.assertEqual(report["policy"], "warn")
            self.assertGreater(report["suspicious_wrapper_count"], 0)
            self.assertTrue(report["examples"])

    def test_generated_text_wrapper_fail_policy_raises_after_writing_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_integrity_context(
                Path(tmpdir),
                generator_backend="qwen3",
                generated_text_wrapper_policy="fail",
            )
            self._write_human_fixture_files(context)
            self._write_generated_fixture_files(context, wrapper_text=True)
            context.write_yaml_file(context.artifacts.split_summary, {"status": "ok"})

            with self.assertRaisesRegex(ValueError, "wrapper leakage"):
                integrity(context)

            self.assertIsNone(context.stage_status("integrity"))
            self.assertTrue(context.artifacts.generated_text_wrapper_report.exists())
            with context.artifacts.generated_text_wrapper_report.open("r", encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["policy"], "fail")
            self.assertGreater(report["suspicious_wrapper_count"], 0)

    def _make_integrity_context(
        self,
        tmp: Path,
        *,
        generator_backend: str,
        generated_text_wrapper_policy: str = "warn",
    ) -> RunContext:
        run_root = tmp / "runs" / "integrity_wrapper_smoke"
        human_csv = tmp / "human.csv"
        split_json = tmp / "splits.json"
        gen_prompt = tmp / "gen.json"
        single_prompt = tmp / "single.json"
        pairwise_prompt = tmp / "pairwise.json"
        for path in (gen_prompt, single_prompt, pairwise_prompt):
            path.write_text("{}", encoding="utf-8")
        config = ResolvedConfig(
            run_id="integrity_wrapper_smoke",
            language="english",
            domain="hotel_reviews",
            human_dataset=human_csv,
            split_manifest=split_json,
            gen_prompt_config=gen_prompt,
            single_judge_prompt_config=single_prompt,
            pairwise_judge_prompt_config=pairwise_prompt,
            generator_backend=generator_backend,
            judge_backend="mock_judge",
            single_judge_backend="mock_judge",
            pairwise_judge_backend="mock_judge",
            generator_temperature=0.7,
            generator_top_p=0.95,
            generator_max_new_tokens=128,
            judge_temperature=0.0,
            judge_top_p=1.0,
            judge_max_new_tokens=128,
            k_match=3,
            resume=False,
            overwrite=False,
            start_from=None,
            stop_after=None,
            skip_detector=False,
            skip_single_judge=False,
            skip_pairwise=False,
            seed=12345,
            num_workers=1,
            test_retest_fraction=0.2,
            out_root=tmp / "runs",
            run_root=run_root,
            generated_text_wrapper_policy=generated_text_wrapper_policy,
        )
        context = RunContext(config=config, logger=configure_logging())
        context.write_bootstrap_files("python smoke")
        return context

    def _generated_row(self, review_id: str, text: str, split: str) -> GeneratedReviewRow:
        return GeneratedReviewRow(
            review_id=review_id,
            source_human_review_id=f"human_{review_id}",
            text=text,
            label="generated",
            split=split,
            language="nepali",
            domain="movie_reviews",
            sentiment="POS",
            source="mock_generator",
            generator_backend="mock_generator",
            prompt_name="fs5_nepali_v2",
            prompt_version="nepali_movie_fs5_v2",
            generation_attempt=1,
            raw_output='{"Review": "generated", "Review_Score": 8}',
            parsed_ok=True,
            metadata_json=None,
        )

    def _human_row(self, review_id: str, text: str, split: str) -> CanonicalReviewRow:
        return CanonicalReviewRow(
            review_id=review_id,
            text=text,
            label="human",
            split=split,
            language="nepali",
            domain="movie_reviews",
            sentiment="POS",
            source="human",
            metadata_json=None,
        )

    def _write_human_fixture_files(self, context: RunContext) -> None:
        write_canonical_csv(
            context.artifacts.exemplar_split,
            (
                self._human_row("e1", "नमुना पाठ", "exemplar"),
            ),
        )
        write_canonical_csv(
            context.artifacts.train_split,
            (
                self._human_row("t1", "प्रशिक्षण चुहावट", "train"),
                self._human_row("t2", "प्रशिक्षण सन्दर्भ", "train"),
            ),
        )
        write_canonical_csv(
            context.artifacts.test_split,
            (
                self._human_row("u1", "परीक्षण चुहावट", "test"),
                self._human_row("u2", "परीक्षण सन्दर्भ", "test"),
            ),
        )

    def _write_generated_fixture_files(self, context: RunContext, *, wrapper_text: bool = False) -> None:
        first_train_text = (
            '{"Review": "A wrapped clean field.", "Review_Score": 10}'
            if wrapper_text
            else "दोहोरो पाठ"
        )
        write_generated_csv(
            context.artifacts.generated_train_clean,
            (
                self._generated_row("g1", first_train_text, "train"),
                self._generated_row("g2", "दोहोरो पाठ", "train"),
                self._generated_row("g3", "नमुना पाठ", "train"),
                self._generated_row("g4", "प्रशिक्षण चुहावट", "train"),
            ),
        )
        write_generated_csv(
            context.artifacts.generated_test_clean,
            (
                self._generated_row("g5", "दोहोरो पाठ", "test"),
                self._generated_row("g6", "प्रशिक्षण चुहावट", "test"),
                self._generated_row("g7", "परीक्षण चुहावट", "test"),
                self._generated_row("g8", "सफा परीक्षण पाठ", "test"),
            ),
        )


if __name__ == "__main__":
    unittest.main()
