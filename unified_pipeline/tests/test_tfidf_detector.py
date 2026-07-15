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
from unified_baseline.detector.runner import run_detector_stage, stratified_sample_detector_train_csv
from unified_baseline.detector.tfidf_lr import (
    build_tfidf_vectorizer,
    train_length_only_lr_detector,
    train_tfidf_lr_char_detector,
    train_tfidf_lr_word_detector,
)
from unified_baseline.detector.trainer import DetectorPrediction, DetectorRunResult
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext


class TfidfDetectorTests(unittest.TestCase):
    def test_word_tfidf_lr_fits_train_only_and_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_csv, test_csv = self._write_detector_fixture(tmp)
            config = self._make_config(tmp, detector_backend="tfidf_lr_word")
            output_dir = tmp / "detector" / "tfidf_lr_word"

            result = train_tfidf_lr_word_detector(train_csv, test_csv, config, output_dir)

            self.assertEqual(len(result.predictions), 4)
            self.assertEqual(result.metrics["detector_backend"], "tfidf_lr_word")
            self.assertEqual(result.metrics["detector_backend_family"], "tfidf_lr")
            self.assertEqual(result.metrics["analyzer"], "word")
            self.assertEqual(result.metrics["ngram_range"], [1, 2])
            self.assertEqual(result.metrics["n_train"], 2)
            self.assertEqual(result.metrics["n_test"], 4)
            self.assertEqual(result.metrics["tfidf_min_df"], 1)
            self.assertEqual(result.metrics["fit_transform_leakage_guard"], "vectorizer_fit_on_detector_train_only")

            top_rows = self._read_csv(output_dir / "top_coefficients.csv")
            self.assertTrue(top_rows)
            self.assertIn("ai_positive", {row["direction"] for row in top_rows})
            self.assertIn("real_negative", {row["direction"] for row in top_rows})
            self.assertEqual({row["analyzer"] for row in top_rows}, {"word"})
            self.assertNotIn("testonlytoken", {row["feature"] for row in top_rows})

    def test_char_tfidf_lr_fits_train_only_and_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_csv, test_csv = self._write_detector_fixture(tmp)
            config = self._make_config(tmp, detector_backend="tfidf_lr_char")
            vectorizer = build_tfidf_vectorizer(config, analyzer="char")
            output_dir = tmp / "detector" / "tfidf_lr_char"

            result = train_tfidf_lr_char_detector(train_csv, test_csv, config, output_dir)

            self.assertEqual(vectorizer.analyzer, "char")
            self.assertEqual(vectorizer.ngram_range, (3, 5))
            self.assertEqual(len(result.predictions), 4)
            self.assertEqual(result.metrics["detector_backend"], "tfidf_lr_char")
            self.assertEqual(result.metrics["detector_backend_family"], "tfidf_lr")
            self.assertEqual(result.metrics["analyzer"], "char")
            self.assertEqual(result.metrics["ngram_range"], [3, 5])
            top_rows = self._read_csv(output_dir / "top_coefficients.csv")
            self.assertTrue(top_rows)
            self.assertEqual({row["analyzer"] for row in top_rows}, {"char"})

    def test_length_only_lr_outputs_metrics_without_tfidf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_csv, test_csv = self._write_detector_fixture(tmp)
            config = self._make_config(tmp, detector_backend="length_only_lr")

            result = train_length_only_lr_detector(train_csv, test_csv, config, tmp / "detector" / "length_only_lr")

            self.assertEqual(len(result.predictions), 4)
            self.assertEqual(result.metrics["detector_backend"], "length_only_lr")
            self.assertEqual(result.metrics["detector_backend_family"], "length_only")
            self.assertEqual(result.metrics["analyzer"], "none")
            self.assertEqual(
                tuple(result.metrics["length_features"]),
                ("word_count", "char_count", "sentence_count", "average_token_length"),
            )

    def test_mock_json_wrapper_text_is_rejected_for_sklearn_detectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_csv = tmp / "detector_train.csv"
            test_csv = tmp / "detector_test.csv"
            write_eval_input_review_csv(
                train_csv,
                (
                    self._row("train_human", "clear human text", "human", "train"),
                    self._row(
                        "train_generated",
                        '{"Review": "mock text", "Review_Score": 8}',
                        "generated",
                        "train",
                        source="mock_generator",
                    ),
                ),
            )
            write_eval_input_review_csv(
                test_csv,
                (
                    self._row("test_human", "clear human test text", "human", "test"),
                    self._row("test_generated", "clear generated test text", "generated", "test"),
                ),
            )
            config = self._make_config(tmp, detector_backend="tfidf_lr_word")

            with self.assertRaisesRegex(ValueError, "mock-generated JSON-wrapper"):
                train_tfidf_lr_word_detector(train_csv, test_csv, config, tmp / "detector")

    def test_detector_dispatch_writes_backend_specific_outputs_and_summary(self) -> None:
        cases = {
            "xlmr": ("xlmr",),
            "tfidf_lr_word": ("tfidf_lr_word",),
            "tfidf_lr_char": ("tfidf_lr_char",),
            "tfidf_lr": ("tfidf_lr_word",),
            "tfidf_lr_word_char": ("tfidf_lr_word", "tfidf_lr_char"),
            "length_only_lr": ("length_only_lr",),
            "both": ("xlmr", "tfidf_lr_word"),
            "all": ("xlmr", "tfidf_lr_word", "tfidf_lr_char", "length_only_lr"),
        }
        for backend, expected_backends in cases.items():
            with self.subTest(backend=backend):
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp = Path(tmpdir)
                    context = self._make_context(tmp, detector_backend=backend)
                    self._write_detector_fixture(context.artifacts.eval_inputs_dir)
                    self._write_valid_leakage_report(context)

                    with (
                        patch(
                            "unified_baseline.detector.runner.train_detector",
                            return_value=self._mock_result("xlmr"),
                        ),
                        patch(
                            "unified_baseline.detector.runner.train_tfidf_lr_word_detector",
                            return_value=self._mock_result("tfidf_lr_word"),
                        ),
                        patch(
                            "unified_baseline.detector.runner.train_tfidf_lr_char_detector",
                            return_value=self._mock_result("tfidf_lr_char"),
                        ),
                        patch(
                            "unified_baseline.detector.runner.train_length_only_lr_detector",
                            return_value=self._mock_result("length_only_lr"),
                        ),
                    ):
                        result = run_detector_stage(context)

                    for expected in expected_backends:
                        self.assertTrue((context.artifacts.detector_dir / expected / "predictions.csv").exists())
                        self.assertTrue((context.artifacts.detector_dir / expected / "metrics.yaml").exists())
                    self.assertTrue(context.artifacts.detector_predictions.exists())
                    self.assertTrue(context.artifacts.detector_metrics.exists())
                    self.assertTrue(context.artifacts.detector_summary.exists())
                    self.assertTrue(context.artifacts.detector_scoreboard.exists())
                    self.assertTrue(context.artifacts.detector_train_fraction_ablation.exists())

                    summary = self._read_serialized_mapping(context.artifacts.detector_summary)
                    self.assertEqual(tuple(summary["executed_backends"]), expected_backends)
                    self.assertEqual(summary["alias_map"]["tfidf_lr"], "tfidf_lr_word")
                    scoreboard_rows = self._read_csv(context.artifacts.detector_scoreboard)
                    self.assertEqual(len(scoreboard_rows), len(expected_backends))
                    self.assertIn("predictions_path", scoreboard_rows[0])
                    if backend == "tfidf_lr":
                        self.assertEqual(result.metrics["detector_backend_alias_resolved_to"], "tfidf_lr_word")
                    if backend == "tfidf_lr_word_char":
                        self.assertEqual(result.metrics["detector_backend"], "tfidf_lr_word")
                        self.assertNotIn("xlmr", summary["executed_backends"])

    def test_train_fraction_ablation_writes_expected_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            context = self._make_context(
                tmp,
                detector_backend="tfidf_lr_word",
                detector_train_fractions=(0.5, 1.0),
                detector_fraction_seeds=(7,),
            )
            self._write_detector_fixture(context.artifacts.eval_inputs_dir)
            self._write_valid_leakage_report(context)

            run_detector_stage(context)

            rows = self._read_csv(context.artifacts.detector_train_fraction_ablation)
            self.assertEqual(len(rows), 2)
            self.assertEqual({row["detector_backend"] for row in rows}, {"tfidf_lr_word"})
            self.assertEqual({row["train_fraction"] for row in rows}, {"0.5", "1.0"})
            self.assertTrue(all(Path(row["metrics_path"]).exists() for row in rows))
            self.assertTrue(
                (
                    context.artifacts.detector_dir
                    / "ablations"
                    / "tfidf_lr_word"
                    / "fraction_0p5"
                    / "seed_7"
                    / "top_coefficients.csv"
                ).exists()
            )

    def test_stratified_sampling_preserves_both_labels_when_possible(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_csv = tmp / "detector_train.csv"
            sampled_csv = tmp / "sampled.csv"
            write_eval_input_review_csv(
                train_csv,
                (
                    self._row("h1", "human one", "human", "train"),
                    self._row("h2", "human two", "human", "train"),
                    self._row("g1", "generated one", "generated", "train"),
                    self._row("g2", "generated two", "generated", "train"),
                ),
            )

            sampled_count = stratified_sample_detector_train_csv(
                train_csv,
                sampled_csv,
                fraction=0.1,
                seed=123,
            )

            rows = self._read_csv(sampled_csv)
            self.assertEqual(sampled_count, 2)
            self.assertEqual({row["label"] for row in rows}, {"human", "generated"})

    def _write_detector_fixture(self, tmp: Path) -> tuple[Path, Path]:
        tmp.mkdir(parents=True, exist_ok=True)
        train_csv = tmp / "detector_train.csv"
        test_csv = tmp / "detector_test.csv"
        write_eval_input_review_csv(
            train_csv,
            (
                self._row("train_human_1", "warm staff calm lobby trainhuman", "human", "train"),
                self._row("train_generated_1", "synthetic phrase repeated trainai", "generated", "train"),
            ),
        )
        write_eval_input_review_csv(
            test_csv,
            (
                self._row("test_human_1", "warm quiet stay testonlytoken", "human", "test"),
                self._row("test_human_2", "helpful staff testonlytoken", "human", "test"),
                self._row("test_generated_1", "synthetic generic testonlytoken", "generated", "test"),
                self._row("test_generated_2", "generic repeated testonlytoken", "generated", "test"),
            ),
        )
        return train_csv, test_csv

    def _make_context(
        self,
        tmp: Path,
        *,
        detector_backend: str,
        detector_train_fractions: tuple[float, ...] = (),
        detector_fraction_seeds: tuple[int, ...] = (),
    ) -> RunContext:
        config = self._make_config(
            tmp,
            detector_backend=detector_backend,
            run_id=f"dispatch_{detector_backend}",
            detector_train_fractions=detector_train_fractions,
            detector_fraction_seeds=detector_fraction_seeds,
        )
        context = RunContext(config=config, logger=configure_logging())
        context.write_bootstrap_files("python smoke")
        return context

    def _make_config(
        self,
        tmp: Path,
        *,
        detector_backend: str,
        run_id: str = "tfidf_detector_test",
        detector_train_fractions: tuple[float, ...] = (),
        detector_fraction_seeds: tuple[int, ...] = (),
    ) -> ResolvedConfig:
        for filename in ("human.csv", "split.json", "gen.json", "single.json", "pairwise.json"):
            path = tmp / filename
            if not path.exists():
                path.write_text("{}\n" if filename.endswith(".json") else "review_id,text,language,domain,sentiment,source\n", encoding="utf-8")
        return ResolvedConfig(
            run_id=run_id,
            language="english",
            domain="hotel_reviews",
            human_dataset=tmp / "human.csv",
            split_manifest=tmp / "split.json",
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
            detector_backend=detector_backend,
            tfidf_min_df=2,
            tfidf_max_df=0.95,
            tfidf_max_features=50000,
            tfidf_lr_max_iter=1000,
            detector_train_fractions=detector_train_fractions,
            detector_fraction_seeds=detector_fraction_seeds,
        )

    def _row(
        self,
        review_id: str,
        text: str,
        label: str,
        split: str,
        *,
        source: str | None = None,
    ) -> EvalInputReviewRow:
        return EvalInputReviewRow(
            review_id=review_id,
            text=text,
            label=label,
            split=split,
            language="english",
            domain="hotel_reviews",
            sentiment="POS",
            source=source or ("human" if label == "human" else "qwen3"),
            metadata_json=None,
            source_human_review_id=None if label == "human" else "anchor_1",
            generator_backend=None if label == "human" else source or "qwen3",
            prompt_name=None if label == "human" else "maideup_baseline_prompt_family_v2",
            prompt_version=None if label == "human" else "maideup_baseline_prompt_family_v2",
        )

    def _mock_result(self, backend: str) -> DetectorRunResult:
        return DetectorRunResult(
            predictions=(
                DetectorPrediction(
                    example=self._detector_example("test_human", "human", "human", "test"),
                    pred_label="human",
                    pred_label_id=0,
                    prob_human=0.9,
                    prob_generated=0.1,
                ),
                DetectorPrediction(
                    example=self._detector_example("test_generated", "generated", "generated", "test"),
                    pred_label="generated",
                    pred_label_id=1,
                    prob_human=0.2,
                    prob_generated=0.8,
                ),
            ),
            metrics={"detector_backend": backend, "accuracy": 1.0},
        )

    def _detector_example(self, review_id: str, text: str, label: str, split: str):
        from unified_baseline.detector.trainer import DetectorExample, detector_label_to_id

        return DetectorExample(
            review_id=review_id,
            text=text,
            label=label,
            label_id=detector_label_to_id(label),
            split=split,
            language="english",
            domain="hotel_reviews",
            sentiment="POS",
            source="human" if label == "human" else "qwen3",
            metadata_json=None,
            source_human_review_id=None if label == "human" else "anchor_1",
            generator_backend=None if label == "human" else "qwen3",
            prompt_name=None if label == "human" else "maideup_baseline_prompt_family_v2",
            prompt_version=None if label == "human" else "maideup_baseline_prompt_family_v2",
        )

    def _write_valid_leakage_report(self, context: RunContext) -> None:
        context.artifacts.integrity_dir.mkdir(parents=True, exist_ok=True)
        context.artifacts.detector_leakage_report.write_text(
            json.dumps({"detector_validity_status": "valid"}) + "\n",
            encoding="utf-8",
        )

    def _read_csv(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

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
