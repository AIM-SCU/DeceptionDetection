from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.cli import build_parser, namespace_to_argv
from unified_baseline.config import (
    DEFAULT_DETECTOR_BACKEND,
    DEFAULT_DETECTOR_FRACTION_SEEDS,
    DEFAULT_DETECTOR_TRAIN_FRACTIONS,
    DEFAULT_GENERATED_TEXT_WRAPPER_POLICY,
    DEFAULT_LENGTH_MATCH_ACCEPT_BEST_ON_FAILURE,
    DEFAULT_LENGTH_MATCH_BEST_ATTEMPT_METRIC,
    DEFAULT_LENGTH_MATCH_ENFORCEMENT,
    DEFAULT_LENGTH_MATCH_GROUP_BY,
    DEFAULT_LENGTH_MATCH_MAX_ATTEMPTS,
    DEFAULT_LENGTH_MATCH_MODE,
    DEFAULT_LENGTH_MATCH_REFERENCE_SPLIT,
    DEFAULT_LENGTH_MATCH_TOLERANCE_MODE,
    DEFAULT_TFIDF_ANALYZER,
    DEFAULT_TFIDF_CHAR_MAX_DF,
    DEFAULT_TFIDF_CHAR_MAX_FEATURES,
    DEFAULT_TFIDF_CHAR_MIN_DF,
    DEFAULT_TFIDF_CHAR_NGRAM_MAX,
    DEFAULT_TFIDF_CHAR_NGRAM_MIN,
    DEFAULT_TFIDF_LOWERCASE,
    DEFAULT_TFIDF_LR_C,
    DEFAULT_TFIDF_LR_CLASS_WEIGHT,
    DEFAULT_TFIDF_LR_MAX_ITER,
    DEFAULT_TFIDF_MAX_DF,
    DEFAULT_TFIDF_MAX_FEATURES,
    DEFAULT_TFIDF_MIN_DF,
    DEFAULT_TFIDF_NGRAM_MAX,
    DEFAULT_TFIDF_NGRAM_MIN,
    DEFAULT_TFIDF_SUBLINEAR_TF,
    ResolvedConfig,
)


class CliConfigPhase2ATests(unittest.TestCase):
    def test_new_defaults_preserve_existing_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = build_parser()
            args = parser.parse_args(self._base_args(Path(tmpdir)))
            config = ResolvedConfig.from_namespace(args)

        self.assertEqual(config.length_match_mode, DEFAULT_LENGTH_MATCH_MODE)
        self.assertEqual(config.length_match_mode, "none")
        self.assertEqual(config.length_match_reference_split, DEFAULT_LENGTH_MATCH_REFERENCE_SPLIT)
        self.assertEqual(config.length_match_reference_split, "train")
        self.assertEqual(config.length_match_group_by, DEFAULT_LENGTH_MATCH_GROUP_BY)
        self.assertEqual(config.length_match_group_by, "language,sentiment")
        self.assertEqual(config.length_match_tolerance_mode, DEFAULT_LENGTH_MATCH_TOLERANCE_MODE)
        self.assertIsNone(config.length_match_min_words)
        self.assertIsNone(config.length_match_max_words)
        self.assertEqual(config.length_match_seed, config.seed)
        self.assertEqual(config.length_match_enforcement, DEFAULT_LENGTH_MATCH_ENFORCEMENT)
        self.assertEqual(config.length_match_enforcement, "none")
        self.assertEqual(config.length_match_max_attempts, DEFAULT_LENGTH_MATCH_MAX_ATTEMPTS)
        self.assertEqual(config.length_match_max_attempts, 1)
        self.assertEqual(
            config.length_match_accept_best_on_failure,
            DEFAULT_LENGTH_MATCH_ACCEPT_BEST_ON_FAILURE,
        )
        self.assertTrue(config.length_match_accept_best_on_failure)
        self.assertEqual(config.length_match_best_attempt_metric, DEFAULT_LENGTH_MATCH_BEST_ATTEMPT_METRIC)
        self.assertEqual(config.length_match_best_attempt_metric, "absolute_distance_to_range")
        self.assertEqual(config.detector_backend, DEFAULT_DETECTOR_BACKEND)
        self.assertEqual(config.detector_backend, "xlmr")
        self.assertEqual(config.detector_train_fractions, ())
        self.assertEqual(config.detector_fraction_seeds, ())
        self.assertEqual(config.generated_text_wrapper_policy, DEFAULT_GENERATED_TEXT_WRAPPER_POLICY)
        self.assertEqual(config.generated_text_wrapper_policy, "warn")
        self.assertIsNone(config.generator_adapter_path)
        self.assertEqual(config.tfidf_analyzer, DEFAULT_TFIDF_ANALYZER)
        self.assertEqual(config.tfidf_ngram_min, DEFAULT_TFIDF_NGRAM_MIN)
        self.assertEqual(config.tfidf_ngram_max, DEFAULT_TFIDF_NGRAM_MAX)
        self.assertEqual(config.tfidf_min_df, DEFAULT_TFIDF_MIN_DF)
        self.assertEqual(config.tfidf_max_df, DEFAULT_TFIDF_MAX_DF)
        self.assertEqual(config.tfidf_max_features, DEFAULT_TFIDF_MAX_FEATURES)
        self.assertEqual(config.tfidf_lowercase, DEFAULT_TFIDF_LOWERCASE)
        self.assertEqual(config.tfidf_sublinear_tf, DEFAULT_TFIDF_SUBLINEAR_TF)
        self.assertEqual(config.tfidf_char_ngram_min, DEFAULT_TFIDF_CHAR_NGRAM_MIN)
        self.assertEqual(config.tfidf_char_ngram_max, DEFAULT_TFIDF_CHAR_NGRAM_MAX)
        self.assertEqual(config.tfidf_char_min_df, DEFAULT_TFIDF_CHAR_MIN_DF)
        self.assertEqual(config.tfidf_char_max_df, DEFAULT_TFIDF_CHAR_MAX_DF)
        self.assertEqual(config.tfidf_char_max_features, DEFAULT_TFIDF_CHAR_MAX_FEATURES)
        self.assertEqual(config.tfidf_lr_c, DEFAULT_TFIDF_LR_C)
        self.assertEqual(config.tfidf_lr_max_iter, DEFAULT_TFIDF_LR_MAX_ITER)
        self.assertEqual(config.tfidf_lr_class_weight, DEFAULT_TFIDF_LR_CLASS_WEIGHT)

    def test_length_match_word_count_parses(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = build_parser()
            args = parser.parse_args(
                self._base_args(Path(tmpdir))
                + [
                    "--length_match_mode",
                    "word_count",
                    "--length_match_reference_split",
                    "all_human",
                    "--length_match_group_by",
                    "language,sentiment,domain",
                    "--length_match_tolerance_mode",
                    "relative_bucket",
                    "--length_match_min_words",
                    "5",
                    "--length_match_max_words",
                    "80",
                    "--length_match_seed",
                    "999",
                    "--length_match_enforcement",
                    "resample",
                    "--length_match_max_attempts",
                    "3",
                    "--no_length_match_accept_best_on_failure",
                    "--length_match_best_attempt_metric",
                    "absolute_distance_to_range",
                ]
            )
            config = ResolvedConfig.from_namespace(args)

        self.assertEqual(config.length_match_mode, "word_count")
        self.assertEqual(config.length_match_reference_split, "all_human")
        self.assertEqual(config.length_match_group_by, "language,sentiment,domain")
        self.assertEqual(config.length_match_tolerance_mode, "relative_bucket")
        self.assertEqual(config.length_match_min_words, 5)
        self.assertEqual(config.length_match_max_words, 80)
        self.assertEqual(config.length_match_seed, 999)
        self.assertEqual(config.length_match_enforcement, "resample")
        self.assertEqual(config.length_match_max_attempts, 3)
        self.assertFalse(config.length_match_accept_best_on_failure)
        self.assertEqual(config.length_match_best_attempt_metric, "absolute_distance_to_range")

    def test_empirical_distribution_match_options_parse(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = build_parser()
            args = parser.parse_args(
                self._base_args(Path(tmpdir))
                + [
                    "--length_match_mode",
                    "empirical_distribution",
                    "--length_match_enforcement",
                    "resample",
                    "--length_match_max_attempts",
                    "5",
                    "--distribution_match_word_abs_tolerance",
                    "6",
                    "--distribution_match_word_rel_tolerance",
                    "0.3",
                    "--distribution_match_char_abs_tolerance",
                    "40",
                    "--distribution_match_char_rel_tolerance",
                    "0.35",
                    "--distribution_match_sentence_tolerance",
                    "2",
                    "--no_distribution_match_require_section_presence",
                ]
            )
            config = ResolvedConfig.from_namespace(args)

        self.assertEqual(config.length_match_mode, "empirical_distribution")
        self.assertEqual(config.length_match_enforcement, "resample")
        self.assertEqual(config.length_match_max_attempts, 5)
        self.assertEqual(config.distribution_match_word_abs_tolerance, 6)
        self.assertEqual(config.distribution_match_word_rel_tolerance, 0.3)
        self.assertEqual(config.distribution_match_char_abs_tolerance, 40)
        self.assertEqual(config.distribution_match_char_rel_tolerance, 0.35)
        self.assertEqual(config.distribution_match_sentence_tolerance, 2)
        self.assertFalse(config.distribution_match_require_section_presence)

    def test_detector_backend_choices_parse(self) -> None:
        for backend in (
            "xlmr",
            "tfidf_lr_word",
            "tfidf_lr_char",
            "tfidf_lr",
            "tfidf_lr_word_char",
            "length_only_lr",
            "both",
            "all",
        ):
            with self.subTest(backend=backend):
                with tempfile.TemporaryDirectory() as tmpdir:
                    parser = build_parser()
                    args = parser.parse_args(
                        self._base_args(Path(tmpdir))
                        + [
                            "--detector_backend",
                            backend,
                            "--tfidf_analyzer",
                            "char",
                            "--tfidf_ngram_min",
                            "3",
                            "--tfidf_ngram_max",
                            "5",
                            "--tfidf_min_df",
                            "1",
                            "--tfidf_max_df",
                            "0.95",
                            "--tfidf_max_features",
                            "5000",
                            "--no_tfidf_lowercase",
                            "--no_tfidf_sublinear_tf",
                            "--tfidf_char_ngram_min",
                            "2",
                            "--tfidf_char_ngram_max",
                            "6",
                            "--tfidf_char_min_df",
                            "1",
                            "--tfidf_char_max_df",
                            "0.9",
                            "--tfidf_char_max_features",
                            "3000",
                            "--tfidf_lr_c",
                            "0.5",
                            "--tfidf_lr_max_iter",
                            "200",
                            "--tfidf_lr_class_weight",
                            "balanced",
                            "--detector_train_fractions",
                            "0.1,0.5,1.0",
                            "--detector_fraction_seeds",
                            "101,202",
                            "--generated_text_wrapper_policy",
                            "fail",
                        ]
                    )
                    config = ResolvedConfig.from_namespace(args)

                self.assertEqual(config.detector_backend, backend)
                self.assertEqual(config.tfidf_analyzer, "char")
                self.assertEqual(config.tfidf_ngram_min, 3)
                self.assertEqual(config.tfidf_ngram_max, 5)
                self.assertEqual(config.tfidf_min_df, 1)
                self.assertEqual(config.tfidf_max_df, 0.95)
                self.assertEqual(config.tfidf_max_features, 5000)
                self.assertFalse(config.tfidf_lowercase)
                self.assertFalse(config.tfidf_sublinear_tf)
                self.assertEqual(config.tfidf_char_ngram_min, 2)
                self.assertEqual(config.tfidf_char_ngram_max, 6)
                self.assertEqual(config.tfidf_char_min_df, 1)
                self.assertEqual(config.tfidf_char_max_df, 0.9)
                self.assertEqual(config.tfidf_char_max_features, 3000)
                self.assertEqual(config.tfidf_lr_c, 0.5)
                self.assertEqual(config.tfidf_lr_max_iter, 200)
                self.assertEqual(config.tfidf_lr_class_weight, "balanced")
                self.assertEqual(config.detector_train_fractions, (0.1, 0.5, 1.0))
                self.assertEqual(config.detector_fraction_seeds, (101, 202))
                self.assertEqual(config.generated_text_wrapper_policy, "fail")

    def test_generator_adapter_path_parses(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            adapter = tmp / "adapter"
            parser = build_parser()
            args = parser.parse_args(self._base_args(tmp) + ["--generator_adapter_path", str(adapter)])
            config = ResolvedConfig.from_namespace(args)

        self.assertEqual(config.generator_adapter_path, adapter)

    def test_invalid_choices_fail_clearly(self) -> None:
        invalid_cases = (
            ("--length_match_mode", "characters"),
            ("--length_match_reference_split", "validation"),
            ("--length_match_enforcement", "reject"),
            ("--length_match_best_attempt_metric", "ratio"),
            ("--detector_backend", "svm"),
            ("--tfidf_analyzer", "byte"),
            ("--tfidf_lr_class_weight", "auto"),
            ("--generated_text_wrapper_policy", "skip"),
        )
        for flag, value in invalid_cases:
            with self.subTest(flag=flag, value=value):
                with tempfile.TemporaryDirectory() as tmpdir:
                    parser = build_parser()
                    with self.assertRaises(SystemExit):
                        parser.parse_args(self._base_args(Path(tmpdir)) + [flag, value])

    def test_namespace_to_argv_round_trips_new_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = build_parser()
            args = parser.parse_args(
                self._base_args(Path(tmpdir))
                + [
                    "--length_match_mode",
                    "word_count",
                    "--length_match_enforcement",
                    "resample",
                    "--length_match_max_attempts",
                    "4",
                    "--no_length_match_accept_best_on_failure",
                    "--detector_backend",
                    "tfidf_lr",
                    "--tfidf_analyzer",
                    "char",
                    "--no_tfidf_lowercase",
                    "--no_tfidf_sublinear_tf",
                    "--tfidf_char_ngram_min",
                    "4",
                    "--detector_train_fractions",
                    "0.25,1.0",
                    "--detector_fraction_seeds",
                    "42",
                    "--generated_text_wrapper_policy",
                    "fail",
                    "--generator_adapter_path",
                    str(Path(tmpdir) / "adapter"),
                ]
            )
            reparsed = parser.parse_args(namespace_to_argv(args))
            config = ResolvedConfig.from_namespace(reparsed)

        self.assertEqual(config.length_match_mode, "word_count")
        self.assertEqual(config.length_match_enforcement, "resample")
        self.assertEqual(config.length_match_max_attempts, 4)
        self.assertFalse(config.length_match_accept_best_on_failure)
        self.assertEqual(config.detector_backend, "tfidf_lr")
        self.assertEqual(config.tfidf_analyzer, "char")
        self.assertFalse(config.tfidf_lowercase)
        self.assertFalse(config.tfidf_sublinear_tf)
        self.assertEqual(config.tfidf_char_ngram_min, 4)
        self.assertEqual(config.detector_train_fractions, (0.25, 1.0))
        self.assertEqual(config.detector_fraction_seeds, (42,))
        self.assertEqual(config.generated_text_wrapper_policy, "fail")
        self.assertEqual(config.generator_adapter_path, Path(tmpdir) / "adapter")

    def test_serialization_includes_new_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = build_parser()
            args = parser.parse_args(
                self._base_args(Path(tmpdir))
                + ["--length_match_mode", "word_count", "--detector_backend", "both"]
            )
            payload = ResolvedConfig.from_namespace(args).to_dict()

        self.assertEqual(payload["length_match_mode"], "word_count")
        self.assertEqual(payload["length_match_enforcement"], "none")
        self.assertEqual(payload["length_match_max_attempts"], 1)
        self.assertTrue(payload["length_match_accept_best_on_failure"])
        self.assertEqual(payload["length_match_best_attempt_metric"], "absolute_distance_to_range")
        self.assertEqual(payload["detector_backend"], "both")
        self.assertEqual(payload["generated_text_wrapper_policy"], "warn")
        self.assertEqual(payload["length_match_seed"], payload["seed"])
        self.assertIn("tfidf_analyzer", payload)
        self.assertIn("tfidf_sublinear_tf", payload)
        self.assertIn("tfidf_char_ngram_min", payload)
        self.assertIn("detector_train_fractions", payload)
        self.assertIn("generator_adapter_path", payload)

    def test_detector_train_fraction_defaults_seed_when_omitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = build_parser()
            args = parser.parse_args(
                self._base_args(Path(tmpdir))
                + ["--detector_train_fractions", "0.1,1.0"]
            )
            config = ResolvedConfig.from_namespace(args)

        self.assertEqual(config.detector_train_fractions, (0.1, 1.0))
        self.assertEqual(config.detector_fraction_seeds, (config.seed,))

    def test_invalid_detector_train_fraction_fails_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = build_parser()
            args = parser.parse_args(
                self._base_args(Path(tmpdir)) + ["--detector_train_fractions", "0,1.0"]
            )
            with self.assertRaisesRegex(ValueError, "detector_train_fractions"):
                ResolvedConfig.from_namespace(args)

    def test_invalid_length_match_max_attempts_fails_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = build_parser()
            args = parser.parse_args(
                self._base_args(Path(tmpdir)) + ["--length_match_max_attempts", "0"]
            )
            with self.assertRaisesRegex(ValueError, "length_match_max_attempts"):
                ResolvedConfig.from_namespace(args)

    def _base_args(self, tmp: Path) -> list[str]:
        return [
            "--run_id",
            "cli_config_test",
            "--language",
            "english",
            "--domain",
            "movie_reviews",
            "--human_dataset",
            str(tmp / "human.csv"),
            "--split_manifest",
            str(tmp / "split.json"),
            "--gen_prompt_config",
            str(tmp / "gen.json"),
            "--single_judge_prompt_config",
            str(tmp / "single.json"),
            "--pairwise_judge_prompt_config",
            str(tmp / "pairwise.json"),
            "--generator_backend",
            "mock_generator",
            "--judge_backend",
            "mock_judge",
            "--out_root",
            str(tmp / "runs"),
        ]


if __name__ == "__main__":
    unittest.main()
