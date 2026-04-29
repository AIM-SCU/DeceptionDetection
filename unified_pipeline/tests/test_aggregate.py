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

from unified_baseline.aggregate.summary_builder import PRIMARY_METRICS_COLUMNS, build_aggregate_summary
from unified_baseline.config import ResolvedConfig
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext
from unified_baseline.stage_runner import aggregate


class AggregateMilestoneTests(unittest.TestCase):
    def test_hierarchical_summary_is_built_from_fake_stage_yaml_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="aggregate_summary_smoke")
            self._write_core_artifacts(context, detector_mode="default")

            result = build_aggregate_summary(context)
            summary = result.summary

            self.assertEqual(summary["config"]["run_id"], "aggregate_summary_smoke")
            self.assertEqual(summary["config"]["prompt_language"], "nepali")
            self.assertEqual(summary["splits"]["train_count"], 1)
            self.assertEqual(summary["generation"]["train_clean_count"], 2)
            self.assertEqual(summary["integrity"]["train_usable_rate"], 1.0)
            self.assertEqual(summary["single_judge"]["ai_prob_gen"], 0.85)
            self.assertEqual(summary["single_judge"]["ai_prob_human"], 0.20)
            self.assertEqual(summary["pairwise"]["pairwise_H"], 0.625)
            self.assertEqual(summary["pairwise_reliability"]["swap_consistency_rate"], 0.5)
            self.assertEqual(summary["pairwise_control"]["control_real_vs_real"]["tie_rate"], 0.5)
            self.assertEqual(summary["detector"]["detector_xlmr_f1"], 0.81)
            self.assertEqual(summary["detector"]["detector_tfidf_word_f1"], 0.88)
            self.assertEqual(summary["detector"]["detector_tfidf_char_f1"], 0.89)
            self.assertEqual(summary["detector"]["detector_length_only_f1"], 0.62)

            self.assertEqual(result.run_summary_fieldnames[:8], (
                "config__run_id",
                "config__language",
                "config__domain",
                "config__human_dataset",
                "config__split_manifest",
                "config__gen_prompt_config",
                "config__single_judge_prompt_config",
                "config__pairwise_judge_prompt_config",
            ))
            self.assertIn("generation__train_clean_count", result.run_summary_fieldnames)
            self.assertIn("single_judge__ai_prob_gen", result.run_summary_fieldnames)
            self.assertIn("pairwise__pairwise_H", result.run_summary_fieldnames)
            self.assertIn("pairwise_reliability__swap_consistency_rate", result.run_summary_fieldnames)
            self.assertIn("pairwise_control__control_real_vs_real__tie_rate", result.run_summary_fieldnames)
            self.assertEqual(tuple(result.primary_metrics_fieldnames), PRIMARY_METRICS_COLUMNS)
            self.assertEqual(result.primary_metrics_row["judge_f1"], 1.0)
            self.assertEqual(result.primary_metrics_row["pairwise_H"], 0.625)
            self.assertEqual(result.primary_metrics_row["detector_tfidf_word_f1"], 0.88)

    def test_missing_optional_stage_outputs_do_not_crash_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="aggregate_missing_smoke")

            aggregate(context)

            self.assertTrue(context.artifacts.run_summary.exists())
            self.assertTrue(context.artifacts.run_summary_json.exists())
            self.assertTrue(context.artifacts.run_summary_row.exists())
            self.assertTrue(context.artifacts.primary_metrics_row.exists())
            self.assertEqual(context.stage_status("aggregate"), "complete")

            summary = yaml.safe_load(context.artifacts.run_summary.read_text(encoding="utf-8"))
            self.assertFalse(summary["stages"]["load_and_split"]["present"])
            self.assertFalse(summary["stages"]["generation"]["present"])
            self.assertFalse(summary["stages"]["single_judge"]["present"])
            self.assertFalse(summary["stages"]["pairwise"]["present"])

    def test_flattened_row_has_deterministic_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="aggregate_columns_smoke")
            self._write_core_artifacts(context, detector_mode="default")

            result = build_aggregate_summary(context)
            self._write_aggregate_outputs(context, result)
            with context.artifacts.run_summary_row.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                fieldnames = tuple(reader.fieldnames or ())

            self.assertEqual(fieldnames[:5], (
                "config__run_id",
                "config__language",
                "config__domain",
                "config__human_dataset",
                "config__split_manifest",
            ))
            self.assertLess(fieldnames.index("generation__train_clean_count"), fieldnames.index("generation__test_clean_count"))
            self.assertLess(
                fieldnames.index("pairwise_reliability__swap_consistency_rate"),
                fieldnames.index("pairwise_reliability__position_bias__overall_initial__parseable_raw_row_count"),
            )
            self.assertLess(
                fieldnames.index("pairwise_control__control_real_vs_real__raw_row_count"),
                fieldnames.index("pairwise_control__control_generated_vs_generated__raw_row_count"),
            )

    def test_detector_selected_f1_prefers_fewshot_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="aggregate_detector_smoke")
            self._write_core_artifacts(context, detector_mode="fewshot")

            result = build_aggregate_summary(context)

            self.assertEqual(result.selected_detector_source, "fewshot")
            self.assertEqual(result.selected_detector_f1, 0.91)
            self.assertEqual(result.summary["detector"]["selected_source"], "fewshot")
            self.assertEqual(result.summary["detector"]["selected_f1"], 0.91)
            self.assertEqual(result.primary_metrics_row["default_f1"], 0.81)
            self.assertEqual(result.primary_metrics_row["fewshot_f1"], 0.91)
            self.assertEqual(result.primary_metrics_row["detector_xlmr_f1"], 0.81)

            self._write_aggregate_outputs(context, result)
            primary_row = self._read_csv_row(context.artifacts.primary_metrics_row)
            self.assertEqual(primary_row["default_f1"], "0.81")
            self.assertEqual(primary_row["fewshot_f1"], "0.91")

    def test_single_judge_grouped_probabilities_are_computed_from_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="aggregate_single_judge_smoke")
            self._write_core_artifacts(context, detector_mode="default")

            result = build_aggregate_summary(context)
            self.assertAlmostEqual(result.summary["single_judge"]["ai_prob_gen"], 0.85)
            self.assertAlmostEqual(result.summary["single_judge"]["ai_prob_human"], 0.20)
            self.assertAlmostEqual(result.primary_metrics_row["ai_prob_gen"], 0.85)
            self.assertAlmostEqual(result.primary_metrics_row["ai_prob_human"], 0.20)

    def test_aggregate_stage_writes_all_expected_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="aggregate_stage_integration")
            self._write_core_artifacts(context, detector_mode="default")

            aggregate(context)

            self.assertTrue(context.artifacts.run_summary.exists())
            self.assertTrue(context.artifacts.run_summary_json.exists())
            self.assertTrue(context.artifacts.run_summary_row.exists())
            self.assertTrue(context.artifacts.primary_metrics_row.exists())
            self.assertEqual(context.stage_status("aggregate"), "complete")

            summary = yaml.safe_load(context.artifacts.run_summary.read_text(encoding="utf-8"))
            self.assertTrue(summary["stages"]["load_and_split"]["present"])
            self.assertTrue(summary["stages"]["generation"]["present"])
            self.assertTrue(summary["stages"]["integrity"]["present"])
            self.assertTrue(summary["stages"]["eval_inputs"]["present"])
            self.assertTrue(summary["stages"]["detector"]["present"])
            self.assertTrue(summary["stages"]["single_judge"]["present"])
            self.assertTrue(summary["stages"]["pairwise"]["present"])
            self.assertEqual(summary["aggregate"]["selected_detector_source"], "default")

    def _make_context(self, tmp: Path, *, run_id: str) -> RunContext:
        gen_prompt = tmp / "gen_prompt.json"
        single_prompt = tmp / "single_prompt.json"
        pairwise_prompt = tmp / "pairwise_prompt.json"
        for path in (gen_prompt, single_prompt, pairwise_prompt):
            path.write_text("{}", encoding="utf-8")

        human_dataset = tmp / "human.csv"
        split_manifest = tmp / "split_manifest.json"
        human_dataset.write_text("review_id,text,language,domain,sentiment,source\n", encoding="utf-8")
        split_manifest.write_text(json.dumps({"exemplar": [], "train": [], "test": []}) + "\n", encoding="utf-8")

        config = ResolvedConfig(
            run_id=run_id,
            language="nepali",
            domain="movie_reviews",
            human_dataset=human_dataset,
            split_manifest=split_manifest,
            gen_prompt_config=gen_prompt,
            single_judge_prompt_config=single_prompt,
            pairwise_judge_prompt_config=pairwise_prompt,
            generator_backend="qwen35",
            judge_backend="qwen35",
            single_judge_backend="qwen35",
            pairwise_judge_backend="qwen35",
            generator_temperature=0.7,
            generator_top_p=0.95,
            generator_max_new_tokens=128,
            judge_temperature=0.0,
            judge_top_p=1.0,
            judge_max_new_tokens=128,
            k_match=2,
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
            run_root=tmp / "runs" / run_id,
        )
        context = RunContext(config=config, logger=configure_logging())
        context.write_bootstrap_files("python smoke")
        return context

    def _write_core_artifacts(self, context: RunContext, *, detector_mode: str) -> None:
        self._write_split_artifacts(context)
        self._write_generation_artifacts(context)
        self._write_integrity_artifacts(context)
        self._write_eval_input_artifacts(context)
        self._write_detector_artifacts(context, detector_mode=detector_mode)
        self._write_single_judge_artifacts(context)
        self._write_pairwise_artifacts(context)

    def _write_split_artifacts(self, context: RunContext) -> None:
        split_rows = (
            {
                "review_id": "e1",
                "text": "Exemplar one",
                "label": "human",
                "split": "exemplar",
                "language": "nepali",
                "domain": "movie_reviews",
                "sentiment": "POS",
                "source": "human",
                "metadata_json": None,
            },
            {
                "review_id": "t1",
                "text": "Train one",
                "label": "human",
                "split": "train",
                "language": "nepali",
                "domain": "movie_reviews",
                "sentiment": "POS",
                "source": "human",
                "metadata_json": None,
            },
            {
                "review_id": "u1",
                "text": "Test one",
                "label": "human",
                "split": "test",
                "language": "nepali",
                "domain": "movie_reviews",
                "sentiment": "NEG",
                "source": "human",
                "metadata_json": None,
            },
        )
        self._write_csv(
            context.artifacts.exemplar_split,
            (
                "review_id",
                "text",
                "label",
                "split",
                "language",
                "domain",
                "sentiment",
                "source",
                "metadata_json",
            ),
            (split_rows[0],),
        )
        self._write_csv(
            context.artifacts.train_split,
            (
                "review_id",
                "text",
                "label",
                "split",
                "language",
                "domain",
                "sentiment",
                "source",
                "metadata_json",
            ),
            (split_rows[1],),
        )
        self._write_csv(
            context.artifacts.test_split,
            (
                "review_id",
                "text",
                "label",
                "split",
                "language",
                "domain",
                "sentiment",
                "source",
                "metadata_json",
            ),
            (split_rows[2],),
        )
        self._write_yaml(
            context.artifacts.split_summary,
            {
                "total_human_rows_loaded": 3,
                "total_human_rows_normalized": 3,
                "dropped_row_count": 0,
                "exemplar_count": 1,
                "train_count": 1,
                "test_count": 1,
                "unassigned_count": 0,
                "language": "nepali",
                "domain": "movie_reviews",
                "manifest_path": str(context.config.split_manifest),
                "human_dataset_path": str(context.config.human_dataset),
            },
        )

    def _write_generation_artifacts(self, context: RunContext) -> None:
        generation_summary = {
            "generator_backend": "qwen35",
            "generation_mode": "local",
            "prompt_name": "fs5_nepali_v2",
            "prompt_version": "nepali_movie_fs5_v2",
            "num_exemplars": 5,
            "train_target_count": 2,
            "test_target_count": 2,
            "train_raw_count": 2,
            "train_clean_count": 2,
            "test_raw_count": 2,
            "test_clean_count": 2,
            "train_parse_success_rate": 1.0,
            "test_parse_success_rate": 1.0,
            "prompt_config_path": str(context.config.gen_prompt_config),
            "prompt_generation_params": {
                "temperature": 0.7,
                "top_p": 0.95,
                "max_new_tokens": 128,
            },
            "split_artifacts": {
                "exemplar": str(context.artifacts.exemplar_split),
                "train": str(context.artifacts.train_split),
                "test": str(context.artifacts.test_split),
            },
            "generation_artifacts": {
                "train_raw": str(context.artifacts.generated_train_raw),
                "train_clean": str(context.artifacts.generated_train_clean),
                "test_raw": str(context.artifacts.generated_test_raw),
                "test_clean": str(context.artifacts.generated_test_clean),
            },
        }
        self._write_yaml(context.artifacts.generation_summary, generation_summary)
        generated_row = {
            "review_id": "g1",
            "source_human_review_id": "u1",
            "text": "Generated review text",
            "label": "generated",
            "split": "train",
            "language": "nepali",
            "domain": "movie_reviews",
            "sentiment": "POS",
            "source": "mock_generator",
            "generator_backend": "qwen35",
            "prompt_name": "fs5_nepali_v2",
            "prompt_version": "nepali_movie_fs5_v2",
            "generation_attempt": 1,
            "raw_output": "{\"Review\": \"Generated review text\"}",
            "parsed_ok": "true",
            "metadata_json": None,
        }
        self._write_csv(
            context.artifacts.generated_train_raw,
            tuple(generated_row.keys()),
            (generated_row, generated_row),
        )
        self._write_csv(
            context.artifacts.generated_train_clean,
            tuple(generated_row.keys()),
            (generated_row, generated_row),
        )
        self._write_csv(
            context.artifacts.generated_test_raw,
            tuple(generated_row.keys()),
            (generated_row, generated_row),
        )
        self._write_csv(
            context.artifacts.generated_test_clean,
            tuple(generated_row.keys()),
            (generated_row, generated_row),
        )

    def _write_integrity_artifacts(self, context: RunContext) -> None:
        integrity_summary = {
            "language": "nepali",
            "domain": "movie_reviews",
            "train_row_count": 2,
            "test_row_count": 2,
            "train_has_required_fields_count": 2,
            "train_has_required_fields_rate": 1.0,
            "train_usable_count": 2,
            "train_usable_rate": 1.0,
            "train_blank_count": 0,
            "train_blank_rate": 0.0,
            "train_dup_exact_within_split_count": 0,
            "train_dup_exact_within_split_rate": 0.0,
            "train_dup_exact_global_count": 0,
            "train_dup_exact_global_rate": 0.0,
            "train_matches_exemplar_exact_count": 0,
            "train_matches_human_train_exact_count": 0,
            "train_matches_human_test_exact_count": 0,
            "train_matches_any_human_exact_count": 0,
            "train_language_check_pass_count": 2,
            "train_language_check_pass_rate": 1.0,
            "test_has_required_fields_count": 2,
            "test_has_required_fields_rate": 1.0,
            "test_usable_count": 2,
            "test_usable_rate": 1.0,
            "test_blank_count": 0,
            "test_blank_rate": 0.0,
            "test_dup_exact_within_split_count": 0,
            "test_dup_exact_within_split_rate": 0.0,
            "test_dup_exact_global_count": 0,
            "test_dup_exact_global_rate": 0.0,
            "test_matches_exemplar_exact_count": 0,
            "test_matches_human_train_exact_count": 0,
            "test_matches_human_test_exact_count": 0,
            "test_matches_any_human_exact_count": 0,
            "test_language_check_pass_count": 2,
            "test_language_check_pass_rate": 1.0,
            "generation_artifacts": {
                "generated_train_clean": str(context.artifacts.generated_train_clean),
                "generated_test_clean": str(context.artifacts.generated_test_clean),
            },
            "split_artifacts": {
                "exemplar": str(context.artifacts.exemplar_split),
                "train": str(context.artifacts.train_split),
                "test": str(context.artifacts.test_split),
                "split_summary": str(context.artifacts.split_summary),
            },
        }
        self._write_yaml(context.artifacts.integrity_summary, integrity_summary)
        self._write_csv(
            context.artifacts.generated_train_flags,
            ("review_id", "usable"),
            ({"review_id": "g1", "usable": "true"}, {"review_id": "g2", "usable": "true"}),
        )
        self._write_csv(
            context.artifacts.generated_test_flags,
            ("review_id", "usable"),
            ({"review_id": "g3", "usable": "true"}, {"review_id": "g4", "usable": "true"}),
        )

    def _write_eval_input_artifacts(self, context: RunContext) -> None:
        self._write_csv(
            context.artifacts.detector_train,
            ("review_id", "text", "label"),
            (
                {"review_id": "t1", "text": "Train human", "label": "human"},
                {"review_id": "g1", "text": "Train generated", "label": "generated"},
            ),
        )
        self._write_csv(
            context.artifacts.detector_test,
            ("review_id", "text", "label"),
            (
                {"review_id": "u1", "text": "Test human", "label": "human"},
                {"review_id": "g2", "text": "Test generated", "label": "generated"},
            ),
        )
        self._write_csv(
            context.artifacts.single_judge_test,
            ("review_id", "text", "label"),
            (
                {"review_id": "u1", "text": "Test human", "label": "human"},
                {"review_id": "g2", "text": "Test generated", "label": "generated"},
            ),
        )
        self._write_csv(
            context.artifacts.pairwise_test_pairs,
            ("pair_id", "comparison_group_id", "pair_family", "swap_flag", "left_review_id", "right_review_id"),
            (
                {
                    "pair_id": "primary::g2::u1::swap0",
                    "comparison_group_id": "primary::g2::u1::k0",
                    "pair_family": "primary",
                    "swap_flag": "false",
                    "left_review_id": "g2",
                    "right_review_id": "u1",
                },
                {
                    "pair_id": "primary::g2::u1::swap1",
                    "comparison_group_id": "primary::g2::u1::k0",
                    "pair_family": "primary",
                    "swap_flag": "true",
                    "left_review_id": "u1",
                    "right_review_id": "g2",
                },
            ),
        )
        self._write_csv(
            context.artifacts.pairwise_control_real_vs_real,
            ("pair_id", "comparison_group_id", "pair_family", "swap_flag", "left_review_id", "right_review_id"),
            (
                {
                    "pair_id": "control_real_vs_real::u1::t1::swap0",
                    "comparison_group_id": "control_real_vs_real::u1::t1::k0",
                    "pair_family": "control_real_vs_real",
                    "swap_flag": "false",
                    "left_review_id": "u1",
                    "right_review_id": "t1",
                },
                {
                    "pair_id": "control_real_vs_real::u1::t1::swap1",
                    "comparison_group_id": "control_real_vs_real::u1::t1::k0",
                    "pair_family": "control_real_vs_real",
                    "swap_flag": "true",
                    "left_review_id": "t1",
                    "right_review_id": "u1",
                },
            ),
        )
        self._write_csv(
            context.artifacts.pairwise_control_generated_vs_generated,
            ("pair_id", "comparison_group_id", "pair_family", "swap_flag", "left_review_id", "right_review_id"),
            (
                {
                    "pair_id": "control_generated_vs_generated::g1::g2::swap0",
                    "comparison_group_id": "control_generated_vs_generated::g1::g2::k0",
                    "pair_family": "control_generated_vs_generated",
                    "swap_flag": "false",
                    "left_review_id": "g1",
                    "right_review_id": "g2",
                },
                {
                    "pair_id": "control_generated_vs_generated::g1::g2::swap1",
                    "comparison_group_id": "control_generated_vs_generated::g1::g2::k0",
                    "pair_family": "control_generated_vs_generated",
                    "swap_flag": "true",
                    "left_review_id": "g2",
                    "right_review_id": "g1",
                },
            ),
        )

    def _write_detector_artifacts(self, context: RunContext, *, detector_mode: str) -> None:
        self._write_csv(
            context.artifacts.detector_predictions,
            ("review_id", "pred_label", "prob_generated"),
            (
                {"review_id": "u1", "pred_label": "human", "prob_generated": "0.15"},
                {"review_id": "g2", "pred_label": "generated", "prob_generated": "0.85"},
            ),
        )
        if detector_mode == "fewshot":
            detector_payload = {
                "default_test_row_count": 2,
                "default_human_test_count": 1,
                "default_generated_test_count": 1,
                "default_accuracy": 0.75,
                "default_precision": 0.75,
                "default_recall": 0.75,
                "default_f1": 0.81,
                "default_auroc": 0.82,
                "fewshot_test_row_count": 2,
                "fewshot_human_test_count": 1,
                "fewshot_generated_test_count": 1,
                "fewshot_accuracy": 0.95,
                "fewshot_precision": 0.95,
                "fewshot_recall": 0.95,
                "fewshot_f1": 0.91,
                "fewshot_auroc": 0.92,
                "model_name_or_path": "xlm-roberta-base",
            }
        else:
            detector_payload = {
                "test_row_count": 2,
                "human_test_count": 1,
                "generated_test_count": 1,
                "accuracy": 0.75,
                "precision": 0.75,
                "recall": 0.75,
                "f1": 0.81,
                "auroc": 0.82,
                "model_name_or_path": "xlm-roberta-base",
            }
        self._write_yaml(context.artifacts.detector_metrics, detector_payload)
        backend_payloads = {
            "xlmr": {**detector_payload, "detector_backend": "xlmr", "detector_backend_family": "xlmr", "f1": 0.81, "roc_auc": 0.82},
            "tfidf_lr_word": {
                "detector_backend": "tfidf_lr_word",
                "detector_backend_family": "tfidf_lr",
                "analyzer": "word",
                "accuracy": 0.87,
                "f1": 0.88,
                "roc_auc": 0.90,
            },
            "tfidf_lr_char": {
                "detector_backend": "tfidf_lr_char",
                "detector_backend_family": "tfidf_lr",
                "analyzer": "char",
                "accuracy": 0.86,
                "f1": 0.89,
                "roc_auc": 0.91,
            },
            "length_only_lr": {
                "detector_backend": "length_only_lr",
                "detector_backend_family": "length_only",
                "analyzer": "none",
                "accuracy": 0.60,
                "f1": 0.62,
                "roc_auc": 0.65,
            },
        }
        for backend_name, payload in backend_payloads.items():
            self._write_yaml(context.artifacts.detector_dir / backend_name / "metrics.yaml", payload)

    def _write_single_judge_artifacts(self, context: RunContext) -> None:
        self._write_csv(
            context.artifacts.single_judge_predictions,
            (
                "review_id",
                "label",
                "prob_generated",
                "parse_success",
                "judge_backend",
                "judge_prompt_name",
                "judge_prompt_version",
                "split",
                "language",
                "domain",
                "source",
                "source_human_review_id",
                "generator_backend",
                "generation_prompt_name",
                "generation_prompt_version",
            ),
            (
                {
                    "review_id": "u1",
                    "label": "human",
                    "prob_generated": "0.20",
                    "parse_success": "true",
                    "judge_backend": "qwen35",
                    "judge_prompt_name": "judge_single_v3",
                    "judge_prompt_version": "nepali_movie_judge_single_qwen_v3",
                    "split": "test",
                    "language": "nepali",
                    "domain": "movie_reviews",
                    "source": "human",
                    "source_human_review_id": None,
                    "generator_backend": None,
                    "generation_prompt_name": None,
                    "generation_prompt_version": None,
                },
                {
                    "review_id": "g2",
                    "label": "generated",
                    "prob_generated": "0.85",
                    "parse_success": "true",
                    "judge_backend": "qwen35",
                    "judge_prompt_name": "judge_single_v3",
                    "judge_prompt_version": "nepali_movie_judge_single_qwen_v3",
                    "split": "test",
                    "language": "nepali",
                    "domain": "movie_reviews",
                    "source": "mock_generator",
                    "source_human_review_id": "u1",
                    "generator_backend": "qwen35",
                    "generation_prompt_name": "fs5_nepali_v2",
                    "generation_prompt_version": "nepali_movie_fs5_v2",
                },
            ),
        )
        self._write_yaml(
            context.artifacts.single_judge_metrics,
            {
                "test_row_count": 2,
                "human_test_count": 1,
                "generated_test_count": 1,
                "parse_success_count": 2,
                "parse_success_rate": 1.0,
                "scored_row_count": 2,
                "dropped_parse_failure_count": 0,
                "threshold_used": 0.5,
                "auroc": 1.0,
                "auroc_note": None,
                "accuracy": 1.0,
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "brier_score": 0.05,
                "ece": 0.1,
                "metrics_note": None,
            },
        )

    def _write_pairwise_artifacts(self, context: RunContext) -> None:
        self._write_csv(
            context.artifacts.pairwise_raw_decisions,
            ("judge_backend", "judge_prompt_name", "judge_prompt_version", "parse_success"),
            (
                {
                    "judge_backend": "qwen35",
                    "judge_prompt_name": "judge_pairwise_llama_v2_tie",
                    "judge_prompt_version": "nepali_movie_judge_pairwise_llama_v2_tie",
                    "parse_success": "true",
                },
            ),
        )
        self._write_csv(
            context.artifacts.pairwise_normalized_decisions,
            ("comparison_group_id", "pair_family", "normalized_outcome"),
            ({"comparison_group_id": "primary::g2::u1::k0", "pair_family": "primary", "normalized_outcome": "tie"},),
        )
        self._write_yaml(
            context.artifacts.pairwise_primary_metrics,
            {
                "W": 0.5,
                "T": 0.25,
                "H": 0.625,
                "primary_raw_row_count": 1,
                "primary_logical_comparison_count": 1,
                "primary_valid_comparison_count": 1,
                "primary_parse_success_count": 1,
                "primary_parse_success_rate": 1.0,
                "primary_swap_consistency_eligible_count": 1,
                "primary_swap_consistency_consistent_count": 1,
                "primary_swap_consistency_rate": 1.0,
                "primary_generated_win_count": 0,
                "primary_human_win_count": 0,
                "primary_tie_count": 1,
                "primary_tie_rate": 1.0,
            },
        )
        self._write_yaml(
            context.artifacts.pairwise_reliability,
            {
                "unit_definitions": {
                    "raw_row": "one executed judge input row",
                    "logical_comparison": "one underlying matchup represented by one unswapped row and one swapped row",
                    "cluster_unit": "generated_review_id",
                },
                "swap_consistency_primary": {
                    "logical_comparison_count": 1,
                    "eligible_logical_comparison_count": 1,
                    "consistent_logical_comparison_count": 1,
                    "inconsistent_logical_comparison_count": 0,
                    "swap_consistency_rate": 0.5,
                },
                "position_bias": {
                    "overall_initial": {
                        "parseable_raw_row_count": 2,
                        "decisive_raw_row_count": 2,
                        "left_choice_count": 1,
                        "right_choice_count": 1,
                        "tie_choice_count": 0,
                        "left_choice_rate_among_parseable": 0.5,
                        "right_choice_rate_among_parseable": 0.5,
                        "left_choice_rate_among_decisive": 0.5,
                        "right_choice_rate_among_decisive": 0.5,
                    },
                    "by_family": {
                        "primary": {
                            "parseable_raw_row_count": 2,
                            "decisive_raw_row_count": 2,
                            "left_choice_count": 1,
                            "right_choice_count": 1,
                            "tie_choice_count": 0,
                            "left_choice_rate_among_parseable": 0.5,
                            "right_choice_rate_among_parseable": 0.5,
                            "left_choice_rate_among_decisive": 0.5,
                            "right_choice_rate_among_decisive": 0.5,
                        },
                        "control_real_vs_real": {
                            "parseable_raw_row_count": 2,
                            "decisive_raw_row_count": 2,
                            "left_choice_count": 1,
                            "right_choice_count": 1,
                            "tie_choice_count": 0,
                            "left_choice_rate_among_parseable": 0.5,
                            "right_choice_rate_among_parseable": 0.5,
                            "left_choice_rate_among_decisive": 0.5,
                            "right_choice_rate_among_decisive": 0.5,
                        },
                        "control_generated_vs_generated": {
                            "parseable_raw_row_count": 2,
                            "decisive_raw_row_count": 2,
                            "left_choice_count": 1,
                            "right_choice_count": 1,
                            "tie_choice_count": 0,
                            "left_choice_rate_among_parseable": 0.5,
                            "right_choice_rate_among_parseable": 0.5,
                            "left_choice_rate_among_decisive": 0.5,
                            "right_choice_rate_among_decisive": 0.5,
                        },
                    },
                },
                "test_retest": {
                    "requested_fraction": 0.2,
                    "selected_logical_comparison_count": 1,
                    "compared_logical_comparison_count": 1,
                    "agreement_count": 1,
                    "disagreement_count": 0,
                    "agreement_rate": 1.0,
                    "initial_invalid_or_missing_count": 0,
                    "retest_invalid_or_missing_count": 0,
                },
                "tie_rate_reporting": {
                    "primary": {
                        "valid_logical_comparison_count": 1,
                        "tie_count": 1,
                        "tie_rate": 1.0,
                    },
                    "control_real_vs_real": {
                        "valid_logical_comparison_count": 1,
                        "tie_count": 1,
                        "tie_rate": 0.5,
                    },
                    "control_generated_vs_generated": {
                        "valid_logical_comparison_count": 1,
                        "tie_count": 0,
                        "tie_rate": 0.0,
                    },
                },
                "cluster_aware_primary": {
                    "cluster_unit": "generated_review_id",
                    "cluster_count": 1,
                    "valid_cluster_count": 1,
                    "clusters_without_valid_comparisons_count": 0,
                    "total_valid_logical_comparison_count": 1,
                    "min_valid_comparisons_per_cluster": 1,
                    "mean_valid_comparisons_per_cluster": 1.0,
                    "max_valid_comparisons_per_cluster": 1,
                    "cluster_level_mean_W": 0.5,
                    "cluster_level_mean_T": 0.25,
                    "cluster_level_mean_H": 0.625,
                },
            },
        )
        self._write_yaml(
            context.artifacts.pairwise_control_metrics,
            {
                "unit_definitions": {
                    "raw_row": "one executed judge input row",
                    "logical_comparison": "one underlying matchup represented by one unswapped row and one swapped row",
                },
                "control_real_vs_real": {
                    "pair_family": "control_real_vs_real",
                    "unit_definitions": {
                        "raw_row": "one executed judge input row",
                        "logical_comparison": "one underlying matchup represented by one unswapped row and one swapped row",
                    },
                    "raw_row_count": 2,
                    "logical_comparison_count": 1,
                    "valid_logical_comparison_count": 1,
                    "parse_success_count": 2,
                    "parse_success_rate": 1.0,
                    "swap_consistency_eligible_count": 1,
                    "swap_consistency_consistent_count": 1,
                    "swap_consistency_rate": 1.0,
                    "tie_count": 1,
                    "tie_rate": 0.5,
                    "first_review_win_count": 1,
                    "second_review_win_count": 0,
                    "position_bias_summary": {
                        "parseable_raw_row_count": 2,
                        "decisive_raw_row_count": 2,
                        "left_choice_count": 1,
                        "right_choice_count": 1,
                        "tie_choice_count": 0,
                        "left_choice_rate_among_parseable": 0.5,
                        "right_choice_rate_among_parseable": 0.5,
                        "left_choice_rate_among_decisive": 0.5,
                        "right_choice_rate_among_decisive": 0.5,
                    },
                },
                "control_generated_vs_generated": {
                    "pair_family": "control_generated_vs_generated",
                    "unit_definitions": {
                        "raw_row": "one executed judge input row",
                        "logical_comparison": "one underlying matchup represented by one unswapped row and one swapped row",
                    },
                    "raw_row_count": 2,
                    "logical_comparison_count": 1,
                    "valid_logical_comparison_count": 1,
                    "parse_success_count": 2,
                    "parse_success_rate": 1.0,
                    "swap_consistency_eligible_count": 1,
                    "swap_consistency_consistent_count": 1,
                    "swap_consistency_rate": 1.0,
                    "tie_count": 0,
                    "tie_rate": 0.0,
                    "first_review_win_count": 1,
                    "second_review_win_count": 0,
                    "position_bias_summary": {
                        "parseable_raw_row_count": 2,
                        "decisive_raw_row_count": 2,
                        "left_choice_count": 1,
                        "right_choice_count": 1,
                        "tie_choice_count": 0,
                        "left_choice_rate_among_parseable": 0.5,
                        "right_choice_rate_among_parseable": 0.5,
                        "left_choice_rate_among_decisive": 0.5,
                        "right_choice_rate_among_decisive": 0.5,
                    },
                },
            },
        )

    def _write_aggregate_outputs(self, context: RunContext, result) -> None:
        context.write_yaml_file(context.artifacts.run_summary, result.summary)
        context.artifacts.run_summary_json.write_text(
            json.dumps(result.summary, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        self._write_csv(context.artifacts.run_summary_row, result.run_summary_fieldnames, (result.run_summary_row,))
        self._write_csv(
            context.artifacts.primary_metrics_row,
            result.primary_metrics_fieldnames,
            (result.primary_metrics_row,),
        )

    def _write_csv(self, path: Path, fieldnames: tuple[str, ...], rows: tuple[dict[str, object], ...]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    def _write_yaml(self, path: Path, payload: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")

    def _read_csv_row(self, path: Path) -> dict[str, str]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        self.assertEqual(len(rows), 1)
        return rows[0]


if __name__ == "__main__":
    unittest.main()
