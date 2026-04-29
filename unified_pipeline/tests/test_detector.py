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

from unified_baseline.config import ResolvedConfig
from unified_baseline.data.schema import EvalInputReviewRow, write_eval_input_review_csv
from unified_baseline.detector.metrics import compute_detector_metrics
from unified_baseline.detector.runner import DETECTOR_PREDICTION_COLUMNS
from unified_baseline.detector.trainer import (
    DetectorPrediction,
    DetectorRunResult,
    detector_label_to_id,
    prepare_detector_datasets,
)
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext
from unified_baseline.stage_runner import detector


class FakeTokenizer:
    def __call__(self, texts, *, truncation: bool, max_length: int, padding: bool):
        del truncation
        del padding
        input_ids = []
        attention_masks = []
        for text in texts:
            token_count = max(1, min(max_length, len(text.split())))
            tokens = list(range(1, token_count + 1))
            input_ids.append(tokens)
            attention_masks.append([1] * len(tokens))
        return {"input_ids": input_ids, "attention_mask": attention_masks}


class DetectorMilestoneTests(unittest.TestCase):
    def test_detector_label_mapping_is_explicit_and_stable(self) -> None:
        self.assertEqual(detector_label_to_id("human"), 0)
        self.assertEqual(detector_label_to_id("generated"), 1)

    def test_detector_metrics_compute_expected_values_on_tiny_example(self) -> None:
        metrics = compute_detector_metrics(
            true_label_ids=[0, 0, 1, 1],
            pred_label_ids=[0, 1, 1, 1],
            prob_generated=[0.1, 0.7, 0.8, 0.9],
        )

        self.assertEqual(metrics["test_row_count"], 4)
        self.assertEqual(metrics["human_test_count"], 2)
        self.assertEqual(metrics["generated_test_count"], 2)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["precision"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1"], 0.8)
        self.assertAlmostEqual(metrics["auroc"], 1.0)
        self.assertIsNone(metrics["auroc_note"])

    def test_prepare_detector_datasets_handles_tiny_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_path = tmp / "detector_train.csv"
            test_path = tmp / "detector_test.csv"
            write_eval_input_review_csv(
                train_path,
                (
                    self._eval_row("train_human", "human train text", "human", "train"),
                    self._eval_row("train_generated", "generated train text", "generated", "train"),
                ),
            )
            write_eval_input_review_csv(
                test_path,
                (
                    self._eval_row("test_human", "human test text", "human", "test"),
                    self._eval_row("test_generated", "generated test text", "generated", "test"),
                ),
            )

            prepared = prepare_detector_datasets(
                detector_train_path=train_path,
                detector_test_path=test_path,
                tokenizer=FakeTokenizer(),
                max_length=8,
                validation_fraction=0.5,
                seed=123,
            )

            self.assertEqual(len(prepared.train.examples), 2)
            self.assertEqual(len(prepared.validation.examples), 2)
            self.assertEqual(len(prepared.test.examples), 2)
            self.assertIn("input_ids", prepared.train.encodings)
            self.assertIn("attention_mask", prepared.validation.encodings)
            self.assertEqual(prepared.test.label_ids, (0, 1))

    def test_detector_stage_writes_predictions_metrics_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="detector_stage_smoke")
            write_eval_input_review_csv(
                context.artifacts.detector_train,
                (
                    self._eval_row("train_human", "human train text", "human", "train"),
                    self._eval_row("train_generated", "generated train text", "generated", "train"),
                ),
            )
            write_eval_input_review_csv(
                context.artifacts.detector_test,
                (
                    self._eval_row("test_human", "human test text", "human", "test"),
                    self._eval_row("test_generated", "generated test text", "generated", "test"),
                ),
            )

            mocked_result = DetectorRunResult(
                predictions=(
                    DetectorPrediction(
                        example=self._detector_example("test_human", "human test text", "human", "test"),
                        pred_label="human",
                        pred_label_id=0,
                        prob_human=0.9,
                        prob_generated=0.1,
                    ),
                    DetectorPrediction(
                        example=self._detector_example("test_generated", "generated test text", "generated", "test"),
                        pred_label="generated",
                        pred_label_id=1,
                        prob_human=0.2,
                        prob_generated=0.8,
                    ),
                ),
                metrics={
                    "accuracy": 1.0,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                    "auroc": 1.0,
                    "test_row_count": 2,
                    "human_test_count": 1,
                    "generated_test_count": 1,
                },
            )

            with patch("unified_baseline.detector.runner.train_detector", return_value=mocked_result):
                detector(context)

            self.assertTrue(context.artifacts.detector_predictions.exists())
            self.assertTrue(context.artifacts.detector_metrics.exists())
            self.assertTrue(context.artifacts.detector_summary.exists())
            self.assertTrue(context.artifacts.detector_scoreboard.exists())
            self.assertTrue(context.artifacts.detector_train_fraction_ablation.exists())
            self.assertTrue((context.artifacts.detector_dir / "xlmr" / "predictions.csv").exists())
            self.assertTrue((context.artifacts.detector_dir / "xlmr" / "metrics.yaml").exists())
            self.assertEqual(context.stage_status("detector"), "complete")

            with context.artifacts.detector_predictions.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                self.assertEqual(tuple(reader.fieldnames or ()), DETECTOR_PREDICTION_COLUMNS)

            self.assertEqual([row["review_id"] for row in rows], ["test_human", "test_generated"])
            self.assertEqual([row["pred_label"] for row in rows], ["human", "generated"])

            metrics = self._read_serialized_mapping(context.artifacts.detector_metrics)
            self.assertEqual(metrics["test_row_count"], 2)
            self.assertEqual(metrics["accuracy"], 1.0)
            self.assertEqual(metrics["detector_backend"], "xlmr")

    def _make_context(self, tmp: Path, *, run_id: str) -> RunContext:
        for filename in ("gen.json", "single.json", "pairwise.json"):
            (tmp / filename).write_text("{}", encoding="utf-8")
        human_dataset = tmp / "human.csv"
        split_manifest = tmp / "splits.json"
        human_dataset.write_text("review_id,text,language,domain,sentiment,source\n", encoding="utf-8")
        split_manifest.write_text(json.dumps({"exemplar": [], "train": [], "test": []}) + "\n", encoding="utf-8")

        config = ResolvedConfig(
            run_id=run_id,
            language="nepali",
            domain="movie_reviews",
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
            generator_max_new_tokens=64,
            judge_temperature=0.0,
            judge_top_p=1.0,
            judge_max_new_tokens=64,
            k_match=2,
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
        )
        context = RunContext(config=config, logger=configure_logging())
        context.write_bootstrap_files("python smoke")
        return context

    def _eval_row(self, review_id: str, text: str, label: str, split: str) -> EvalInputReviewRow:
        return EvalInputReviewRow(
            review_id=review_id,
            text=text,
            label=label,
            split=split,
            language="nepali",
            domain="movie_reviews",
            sentiment="POS",
            source="human" if label == "human" else "mock_generator",
            metadata_json=None,
            source_human_review_id=None if label == "human" else "anchor_1",
            generator_backend=None if label == "human" else "mock_generator",
            prompt_name=None if label == "human" else "fs5_nepali_v2",
            prompt_version=None if label == "human" else "nepali_movie_fs5_v2",
        )

    def _detector_example(self, review_id: str, text: str, label: str, split: str):
        from unified_baseline.detector.trainer import DetectorExample

        return DetectorExample(
            review_id=review_id,
            text=text,
            label=label,
            label_id=detector_label_to_id(label),
            split=split,
            language="nepali",
            domain="movie_reviews",
            sentiment="POS",
            source="human" if label == "human" else "mock_generator",
            metadata_json=None,
            source_human_review_id=None if label == "human" else "anchor_1",
            generator_backend=None if label == "human" else "mock_generator",
            prompt_name=None if label == "human" else "fs5_nepali_v2",
            prompt_version=None if label == "human" else "nepali_movie_fs5_v2",
        )

    def _read_serialized_mapping(self, path: Path) -> dict[str, object]:
        raw = path.read_text(encoding="utf-8")
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            import yaml

            loaded = yaml.safe_load(raw)
        self.assertIsInstance(loaded, dict)
        return loaded


if __name__ == "__main__":
    unittest.main()
