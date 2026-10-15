"""Historical ECE bin-edge checks without any metric computation."""

import importlib.util
import math
import unittest
from decimal import Decimal
from pathlib import Path


PATH = Path(__file__).resolve().parents[1] / "scripts/build_maideup_calibration_step_e3_v1.py"
spec = importlib.util.spec_from_file_location("calibration_e3", PATH)
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
EDGES = [Decimal("0.50") + Decimal("0.05") * i for i in range(11)]


class HistoricalBinAssignmentTests(unittest.TestCase):
    def test_all_exact_edges(self):
        for i, edge in enumerate(EDGES):
            with self.subTest(edge=str(edge)):
                self.assertEqual(module.bin_for(str(edge), EDGES), min(i, 9))

    def test_each_shared_boundary_neighbors(self):
        for i in range(1, 10):
            boundary = EDGES[i]
            with self.subTest(boundary=str(boundary)):
                self.assertEqual(module.bin_for(str(boundary.next_minus()), EDGES), i - 1)
                self.assertEqual(module.bin_for(str(boundary.next_plus()), EDGES), i)

    def test_all_bin_interiors_and_global_bounds(self):
        for i in range(10):
            midpoint = (EDGES[i] + EDGES[i + 1]) / 2
            with self.subTest(bin_id=i):
                self.assertEqual(module.bin_for(str(midpoint), EDGES), i)
        self.assertEqual(module.bin_for("0.50", EDGES), 0)
        self.assertEqual(module.bin_for("1.00", EDGES), 9)
        for value in ("0", "0.499999", "1.000001", "NaN", "Infinity"):
            with self.subTest(outside=value), self.assertRaises((ValueError, ArithmeticError)):
                module.bin_for(value, EDGES)


if __name__ == "__main__":
    unittest.main()
