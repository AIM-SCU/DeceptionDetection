from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_certified_f1_comparison import (  # noqa: E402
    AggregationError,
    evaluate_research_conclusions,
    metrics_from_labels,
    validate_cluster_mapping,
    validate_method_rows,
)


class CertifiedF1ComparisonTests(unittest.TestCase):
    def test_metrics_use_generated_as_positive_class(self) -> None:
        labels = [0, 0, 1, 1]
        predictions = [0, 1, 1, 0]
        scores = [0.1, 0.5, 0.9, 0.4]

        metrics = metrics_from_labels(labels, predictions, scores)

        self.assertEqual(metrics["TP"], 1)
        self.assertEqual(metrics["FP"], 1)
        self.assertEqual(metrics["TN"], 1)
        self.assertEqual(metrics["FN"], 1)
        self.assertAlmostEqual(metrics["binary_generated_f1"], 0.5)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)

    def test_cluster_mapping_requires_verified_human_source_pairs(self) -> None:
        rows = [
            {"review_id": "h1", "label": "human"},
            {"review_id": "g1", "label": "generated", "source_human_review_id": "h1"},
            {"review_id": "h2", "label": "human"},
            {"review_id": "g2", "label": "generated", "source_human_review_id": "h2"},
        ]

        clusters, info = validate_cluster_mapping(rows)

        self.assertEqual(clusters, [[0, 1], [2, 3]])
        self.assertTrue(info["valid"])
        self.assertEqual(info["cluster_size_distribution"], {"2": 2})

    def test_cluster_mapping_rejects_missing_source(self) -> None:
        rows = [
            {"review_id": "h1", "label": "human"},
            {"review_id": "g1", "label": "generated", "source_human_review_id": "missing"},
        ]

        with self.assertRaises(AggregationError):
            validate_cluster_mapping(rows)

    def test_validate_method_rows_requires_all_five_methods_per_population(self) -> None:
        rows = []
        for method in [
            "tfidf_lr_word",
            "tfidf_lr_char",
            "single_judge_qwen35",
            "single_judge_qwen3",
            "single_judge_llama31",
        ]:
            rows.append(
                {
                    "population": "english_llama31",
                    "method": method,
                    "language": "english",
                    "n": 320,
                    "TP": 160,
                    "FP": 0,
                    "TN": 160,
                    "FN": 0,
                }
            )

        with self.assertRaises(AggregationError):
            validate_method_rows(rows)

    def test_research_conclusion_across_both_languages(self) -> None:
        rows = [
            {
                "population": "english_llama31",
                "language": "english",
                "higher_primary_method_by_f1": "tfidf_lr_word",
            },
            {
                "population": "english_qwen3",
                "language": "english",
                "higher_primary_method_by_f1": "tfidf_lr_word",
            },
            {
                "population": "nepali_fs2_llama31",
                "language": "nepali",
                "higher_primary_method_by_f1": "tfidf_lr_word",
            },
        ]

        conclusion = evaluate_research_conclusions(rows)

        self.assertTrue(conclusion["competing_conclusions"]["both_languages"])
        self.assertEqual(
            conclusion["supported_research_direction_conclusion"],
            "LLM judges underperform TF-IDF across both languages.",
        )


if __name__ == "__main__":
    unittest.main()
