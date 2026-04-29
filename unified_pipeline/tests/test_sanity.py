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
    write_canonical_csv,
    write_integrity_flags_csv,
)
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext
from unified_baseline.stage_runner import STAGE_ORDER, run_pipeline, sanity


class SanityStageTests(unittest.TestCase):
    def test_stage_order_includes_sanity_before_eval_inputs(self) -> None:
        self.assertEqual(
            STAGE_ORDER,
            (
                "load_and_split",
                "generate",
                "integrity",
                "sanity",
                "build_eval_inputs",
                "detector",
                "single_judge",
                "pairwise",
                "aggregate",
            ),
        )

    def test_sanity_stage_writes_length_summaries_from_minimal_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="sanity_fixture")
            self._write_split_fixtures(context)
            self._write_generated_flag_fixtures(context)

            sanity(context)

            self.assertEqual(context.stage_status("sanity"), "complete")
            self.assertTrue(context.artifacts.sanity_summary_json.exists())
            self.assertTrue(context.artifacts.sanity_summary_md.exists())
            self.assertTrue(context.artifacts.sanity_word_count_summary.exists())
            self.assertTrue(context.artifacts.sanity_word_count_distribution_tests.exists())
            self.assertTrue(context.artifacts.sanity_repetition_metrics.exists())
            self.assertTrue(context.artifacts.sanity_duplicate_template_report.exists())
            self.assertTrue(context.artifacts.sanity_tfidf_term_distribution.exists())
            self.assertTrue(context.artifacts.sanity_tfidf_salient_terms.exists())

            summary = json.loads(context.artifacts.sanity_summary_json.read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "complete_non_blocking")
            self.assertTrue(summary["non_blocking"])
            self.assertEqual(summary["generated_sources_used"]["train"], "integrity_flags")
            for key in (
                "length_gate",
                "repetition_gate",
                "duplicate_gate",
                "tfidf_gate",
                "overall_sanity_gate",
            ):
                self.assertIn(summary[key], {"pass", "caution", "fail"})

            rows = self._load_csv(context.artifacts.sanity_word_count_summary)
            train_ai = self._find_summary_row(rows, source_type="ai_generated", split="train")
            self.assertEqual(train_ai["n"], "2")
            self.assertEqual(train_ai["length_within_target_range_rate"], "0.5")
            self.assertEqual(train_ai["accepted_by_length_match_rate"], "0.5")
            self.assertEqual(train_ai["accepted_best_out_of_range_count"], "1")
            self.assertEqual(train_ai["accepted_best_out_of_range_rate"], "0.5")
            self.assertEqual(train_ai["no_parsed_attempt_count"], "0")
            self.assertEqual(train_ai["mean_length_match_distance_to_range"], "1.5")

            test_ai = self._find_summary_row(rows, source_type="ai_generated", split="test")
            self.assertEqual(test_ai["n"], "1")
            self.assertEqual(test_ai["no_parsed_attempt_count"], "1")
            self.assertEqual(test_ai["no_parsed_attempt_rate"], "1")

            distribution_rows = self._load_csv(context.artifacts.sanity_word_count_distribution_tests)
            self.assertTrue(distribution_rows)
            self.assertIn("median_word_ratio_ai_vs_real", distribution_rows[0])

            repetition_rows = self._load_csv(context.artifacts.sanity_repetition_metrics)
            repetition_train_ai = self._find_summary_row(repetition_rows, source_type="ai_generated", split="train")
            self.assertIn("distinct_1", repetition_train_ai)
            self.assertIn("repeated_bigram_rate", repetition_train_ai)

            duplicate_rows = self._load_csv(context.artifacts.sanity_duplicate_template_report)
            duplicate_all = next(row for row in duplicate_rows if row["split"] == "all")
            self.assertEqual(duplicate_all["exact_duplicate_count"], "1")
            self.assertIn(duplicate_all["duplicate_template_warning_flag"], {"caution", "fail"})

            tfidf_rows = self._load_csv(context.artifacts.sanity_tfidf_term_distribution)
            salient_rows = self._load_csv(context.artifacts.sanity_tfidf_salient_terms)
            self.assertTrue(tfidf_rows)
            self.assertTrue(salient_rows)
            self.assertIn("diff_ai_minus_real", tfidf_rows[0])
            self.assertIn("direction", salient_rows[0])

            created_or_skipped = []
            for figure in summary["figures"].values():
                if figure["created"]:
                    created_or_skipped.append(Path(figure["path"]).exists())
                else:
                    created_or_skipped.append(bool(figure.get("reason")))
            self.assertTrue(all(created_or_skipped))

    def test_stop_after_sanity_runs_stage_and_skips_eval_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            config = self._make_context(
                tmp,
                run_id="sanity_stop_after",
                stop_after="sanity",
                human_dataset=tmp / "human.csv",
                split_manifest=tmp / "manifest.json",
                gen_prompt_config=tmp / "gen.json",
            ).config
            self._write_primary_smoke_inputs(config)

            context = RunContext(config=config, logger=configure_logging())
            context.write_bootstrap_files("python smoke")
            run_pipeline(context)

            self.assertEqual(context.stage_status("load_and_split"), "complete")
            self.assertEqual(context.stage_status("generate"), "complete")
            self.assertEqual(context.stage_status("integrity"), "complete")
            self.assertEqual(context.stage_status("sanity"), "complete")
            self.assertIsNone(context.stage_status("build_eval_inputs"))
            self.assertTrue(context.artifacts.sanity_summary_json.exists())
            self.assertTrue(context.artifacts.sanity_word_count_summary.exists())

    def _make_context(
        self,
        tmp: Path,
        *,
        run_id: str,
        stop_after: str | None = None,
        human_dataset: Path | None = None,
        split_manifest: Path | None = None,
        gen_prompt_config: Path | None = None,
    ) -> RunContext:
        single_prompt = tmp / "single.json"
        pairwise_prompt = tmp / "pairwise.json"
        single_prompt.write_text("{}", encoding="utf-8")
        pairwise_prompt.write_text("{}", encoding="utf-8")
        config = ResolvedConfig(
            run_id=run_id,
            language="english",
            domain="hotel_reviews",
            human_dataset=human_dataset or (tmp / "human.csv"),
            split_manifest=split_manifest or (tmp / "manifest.json"),
            gen_prompt_config=gen_prompt_config or (tmp / "gen.json"),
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
            k_match=1,
            resume=False,
            overwrite=False,
            start_from=None,
            stop_after=stop_after,
            skip_detector=False,
            skip_single_judge=False,
            skip_pairwise=False,
            seed=12345,
            num_workers=1,
            test_retest_fraction=0.2,
            out_root=tmp / "runs",
            run_root=tmp / "runs" / run_id,
        )
        return RunContext(config=config, logger=configure_logging())

    def _write_split_fixtures(self, context: RunContext) -> None:
        write_canonical_csv(
            context.artifacts.train_split,
            (
                CanonicalReviewRow("t1", "one two three", "human", "train", "english", "hotel_reviews", "POS", "human", None),
                CanonicalReviewRow("t2", "one two", "human", "train", "english", "hotel_reviews", "NEG", "human", None),
            ),
        )
        write_canonical_csv(
            context.artifacts.test_split,
            (
                CanonicalReviewRow("u1", "one two three four", "human", "test", "english", "hotel_reviews", "POS", "human", None),
            ),
        )

    def _write_generated_flag_fixtures(self, context: RunContext) -> None:
        write_integrity_flags_csv(
            context.artifacts.generated_train_flags,
            (
                self._generated_flag_row(
                    "g1",
                    "one two three",
                    "train",
                    metadata={
                        "length_within_target_range": True,
                        "accepted_by_length_match": True,
                        "length_match_final_status": "accepted_in_range",
                        "length_match_distance_to_range": 0,
                    },
                ),
                self._generated_flag_row(
                    "g2",
                    "one two three",
                    "train",
                    metadata={
                        "length_within_target_range": False,
                        "accepted_by_length_match": False,
                        "length_match_final_status": "accepted_best_out_of_range",
                        "length_match_distance_to_range": 3,
                    },
                ),
            ),
        )
        write_integrity_flags_csv(
            context.artifacts.generated_test_flags,
            (
                self._generated_flag_row(
                    "g3",
                    "",
                    "test",
                    parsed_ok=False,
                    metadata={
                        "accepted_by_length_match": False,
                        "length_match_final_status": "no_parsed_attempt",
                        "length_match_distance_to_range": 5,
                    },
                ),
            ),
        )

    def _generated_flag_row(
        self,
        review_id: str,
        text: str,
        split: str,
        *,
        parsed_ok: bool = True,
        metadata: dict[str, object] | None = None,
    ) -> dict[str, object]:
        row = {
            "review_id": review_id,
            "source_human_review_id": f"source_{review_id}",
            "text": text,
            "label": "generated",
            "split": split,
            "language": "english",
            "domain": "hotel_reviews",
            "sentiment": "POS",
            "source": "mock_generator",
            "generator_backend": "mock_generator",
            "prompt_name": "test_prompt",
            "prompt_version": "test_v1",
            "generation_attempt": 1,
            "raw_output": text,
            "parsed_ok": "true" if parsed_ok else "false",
            "metadata_json": json.dumps(metadata or {}, sort_keys=True),
        }
        row.update(
            {
                "has_required_fields": "true",
                "is_blank_text": "false" if text else "true",
                "usable": "true" if parsed_ok else "false",
                "usable_for_detector": "true" if parsed_ok else "false",
                "detector_exclusion_reason": "" if parsed_ok else "parser_failure",
                "dup_exact_within_split": "false",
                "dup_exact_global": "false",
                "matches_exemplar_exact": "false",
                "matches_human_train_exact": "false",
                "matches_human_test_exact": "false",
                "matches_any_human_exact": "false",
                "language_check_applied": "false",
                "expected_script_present": "true",
                "unexpected_script_present": "false",
                "language_check_pass": "true",
            }
        )
        return row

    def _write_primary_smoke_inputs(self, config: ResolvedConfig) -> None:
        config.human_dataset.write_text(
            "\n".join(
                [
                    "review_id,text,language,domain,sentiment,source",
                    "t1,A real train review,english,hotel_reviews,POS,human",
                    "u1,A real test review,english,hotel_reviews,NEG,human",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        config.split_manifest.write_text(
            json.dumps({"exemplar": [], "train": ["t1"], "test": ["u1"]}) + "\n",
            encoding="utf-8",
        )
        config.gen_prompt_config.write_text(
            json.dumps(
                {
                    "prompt_version": "sanity_test_v1",
                    "system_prompt": "Return JSON only.",
                    "user_prompt_templates": {
                        "POS": "Write a positive hotel review.",
                        "NEG": "Write a negative hotel review.",
                    },
                    "output_format": "json",
                    "assistant_payload_format": "json",
                    "review_field": "Review",
                    "score_field": "Review_Score",
                    "fewshot": {
                        "enabled": False,
                        "k": 0,
                        "train_csv": None,
                        "text_col": None,
                        "label_col": None,
                        "match_sentiment": True,
                        "seed_offset": 0,
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def _load_csv(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def _find_summary_row(
        self,
        rows: list[dict[str, str]],
        *,
        source_type: str,
        split: str,
    ) -> dict[str, str]:
        for row in rows:
            if row["source_type"] == source_type and row["split"] == split:
                return row
        raise AssertionError(f"missing summary row source_type={source_type!r} split={split!r}")


if __name__ == "__main__":
    unittest.main()
