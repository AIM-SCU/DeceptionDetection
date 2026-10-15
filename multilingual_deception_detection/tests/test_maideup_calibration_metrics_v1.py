"""Small analytic cases only; no production artifacts are loaded."""

import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from maideup_calibration_metrics_v1 import (  # noqa: E402
    compute_bin_primitives, compute_top_label_ece, derive_bin_statistics,
    validate_ece_decomposition, validate_frozen_bin_assignment,
)


def row(bin_id, confidence, correct, valid=True):
    return {"valid_prediction": "True" if valid else "False",
            "ece_bin_id": str(bin_id) if valid else "",
            "normalized_top_label_confidence": str(confidence) if valid else "",
            "prediction_correct": str(correct) if valid else ""}


def cell(rows):
    sparse = compute_bin_primitives(rows)
    p = [sparse.get(b, [0, Decimal(0), 0]) for b in range(10)]
    n = sum(x[0] for x in p)
    s = [derive_bin_statistics(x[0], x[1], x[2], n) for x in p]
    ece = compute_top_label_ece(s)
    validate_ece_decomposition(p, s, n, sum(x[2] for x in p), ece)
    return p, s, ece


class TestTopLabelEce(unittest.TestCase):
    def test_perfectly_calibrated(self):
        # Ten predictions at 0.8, eight correct.
        _, _, ece = cell([row(6, "0.8", int(i < 8)) for i in range(10)])
        self.assertAlmostEqual(ece, 0)

    def test_completely_overconfident_incorrect(self):
        _, _, ece = cell([row(9, "1.0", 0)])
        self.assertEqual(ece, 1)

    def test_one_bin_populated(self):
        p, _, ece = cell([row(0, "0.5", 1), row(0, "0.5", 0)])
        self.assertEqual(sum(x[0] > 0 for x in p), 1)
        self.assertEqual(ece, 0)

    def test_several_populated_bins(self):
        p, _, ece = cell([row(0, "0.5", 1), row(4, "0.7", 0), row(9, "1.0", 1)])
        self.assertEqual(sum(x[0] > 0 for x in p), 3)
        self.assertAlmostEqual(ece, (0.5 + 0.7) / 3)

    def test_empty_bins_have_null_statistics(self):
        _, stats, _ = cell([row(9, "0.99", 1)])
        self.assertIsNone(stats[0]["mean_confidence"])
        self.assertIsNone(stats[0]["accuracy"])
        self.assertEqual(stats[0]["weighted_gap"], 0)

    def test_exact_historical_boundaries(self):
        edges = [Decimal("0.50") + Decimal("0.05") * b for b in range(11)]
        for b, edge in enumerate(edges):
            validate_frozen_bin_assignment(min(b, 9), edge, edges)
        with self.assertRaises(ValueError):
            validate_frozen_bin_assignment(0, Decimal("0.55"), edges)
        with self.assertRaises(ValueError):
            validate_frozen_bin_assignment(9, Decimal("1.0001"), edges)
        rows = [row(min(b, 9), str(edge), 1) for b, edge in enumerate(edges)]
        p, _, _ = cell(rows)
        self.assertEqual([x[0] for x in p], [1] * 9 + [2])
        self.assertEqual(p[0][1], Decimal("0.50"))
        self.assertEqual(p[9][1], Decimal("1.95"))

    def test_all_correct(self):
        _, _, ece = cell([row(0, "0.5", 1), row(9, "1", 1)])
        self.assertAlmostEqual(ece, 0.25)

    def test_all_incorrect(self):
        _, _, ece = cell([row(0, "0.5", 0), row(9, "1", 0)])
        self.assertAlmostEqual(ece, 0.75)

    def test_invalid_rows_excluded(self):
        p, _, ece = cell([row(0, "0.5", 1), row(5, "0.75", 0, valid=False)])
        self.assertEqual(sum(x[0] for x in p), 1)
        self.assertAlmostEqual(ece, 0.5)

    def test_manual_weighted_example(self):
        # Bin 0: accuracy 1/2, confidence 0.50, gap 0.
        # Bin 9: accuracy 0, confidence 0.95, gap 0.95; weight 1/3.
        _, _, ece = cell([row(0, "0.50", 1), row(0, "0.50", 0), row(9, "0.95", 0)])
        self.assertAlmostEqual(ece, float(Decimal("0.95") / 3))


if __name__ == "__main__":
    unittest.main()
