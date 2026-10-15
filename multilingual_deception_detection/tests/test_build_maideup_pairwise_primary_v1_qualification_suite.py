import copy
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_maideup_pairwise_primary_v1_qualification_suite as s
import maideup_pairwise_primary_v1_protocol as p
import build_maideup_pairwise_primary_v1_trials as c4


def fixture():
    pairs, scores = [], {}
    for language in sorted(p.LANGUAGES):
        for sentiment in ("NEG", "POS"):
            for backend in c4.BACKENDS:
                for index in range(5):
                    number = len(pairs)
                    pid = f"pairwise_primary_v1::synthetic_{number:04d}"
                    pairs.append({"pair_id": pid, "language": language, "sentiment": sentiment,
                                  "assigned_generator": backend, "o1_orientation": "HUMAN_A" if index%2 else "AI_A"})
                    scores[pid] = {"context_utilization": number/1000, "length_imbalance": (799-number)/1000}
    return pairs, scores


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.pairs, self.scores = fixture()

    def test_exact_400_unique_with_categories(self):
        rows, shortfalls = s.select_suite(self.pairs, self.scores)
        self.assertEqual(len(rows), 400)
        self.assertEqual(len({r["pair_id"] for r in rows}), 400)
        self.assertEqual(dict(Counter(r["selection_reason"] for r in rows)),
                         {"balanced_core": 320, "context_stress": 40, "length_imbalance_stress": 40})
        self.assertEqual(shortfalls, [])

    def test_core_two_per_cell_and_both_orientations(self):
        rows, _ = s.select_suite(self.pairs, self.scores)
        cells = {}
        for row in rows:
            if row["selection_reason"] == "balanced_core":
                cells.setdefault(tuple(row["core_cell"]), []).append(row["o1_orientation"])
        self.assertEqual(len(cells), 160)
        self.assertTrue(all(set(v) == {"HUMAN_A", "AI_A"} for v in cells.values()))

    def test_deterministic_selection_and_frozen_order(self):
        a, _ = s.select_suite(self.pairs, self.scores)
        b, _ = s.select_suite(self.pairs, dict(reversed(list(self.scores.items()))))
        self.assertEqual(a, b)
        self.assertEqual([r["frozen_pair_order"] for r in a], sorted(r["frozen_pair_order"] for r in a))

    def test_stress_ranking_scores_and_nonoverlap(self):
        rows, _ = s.select_suite(self.pairs, self.scores)
        reasons = {r["pair_id"]: r["selection_reason"] for r in rows}
        context = [r for r in rows if r["selection_reason"] == "context_stress"]
        remainder = [pair for pair in self.pairs if reasons.get(pair["pair_id"]) != "balanced_core"]
        self.assertEqual({r["pair_id"] for r in context},
            {pair["pair_id"] for pair in sorted(remainder, key=lambda pair: -self.scores[pair["pair_id"]]["context_utilization"])[:40]})

    def test_tied_stress_uses_sha(self):
        for score in self.scores.values():
            score.update(context_utilization=0.2, length_imbalance=0.1)
        rows, _ = s.select_suite(self.pairs, self.scores)
        rows2, _ = s.select_suite(self.pairs, self.scores)
        self.assertEqual(rows, rows2)

    def test_missing_orientation_recorded_without_duplicate(self):
        for pair in self.pairs[:5]:
            pair["o1_orientation"] = "AI_A"
        rows, shortfalls = s.select_suite(self.pairs, self.scores)
        self.assertEqual(len(rows), 400)
        self.assertEqual(len(shortfalls), 1)
        self.assertEqual(shortfalls[0]["unavailable_orientation"], "HUMAN_A")

    def test_insufficient_cell_rejected(self):
        with self.assertRaises(p.ProtocolError):
            s.select_suite(self.pairs[4:], self.scores)

    def test_four_pass_membership_and_position_stability(self):
        rows, _ = s.select_suite(self.pairs, self.scores)
        ids = [r["pair_id"] for r in rows]
        for size in (1, 2, 4, 8, 16):
            groups = s.pair_batches(ids, size)
            self.assertEqual(sum(len(g) for g in groups), 400)
            self.assertTrue(all(len(g) == size for g in groups))
            for _ in range(4):
                self.assertEqual(s.pair_batches(ids, size), groups)

    def test_partial_batch(self):
        self.assertEqual(s.pair_batches(list(range(7)), 4), [[0,1,2,3],[4,5,6]])

    def test_packed_stress_largest_then_deterministic_hash(self):
        rows = [{"pair_id": "p"+str(i), "trial_id": "t"+str(i), "input_token_count": i//2} for i in range(10)]
        selected = s.packed_ids(rows, 4)
        self.assertEqual(set(selected), {"p6", "p7", "p8", "p9"})
        self.assertEqual(selected, s.packed_ids(rows[::-1], 4))

    def test_suite_records_are_nonscientific(self):
        rows, _ = s.select_suite(self.pairs, self.scores)
        self.assertTrue(all(r["scientific_use"] is False and r["qualification_only"] is True for r in rows))
        self.assertTrue(all("prediction" not in r and "correctness" not in r for r in rows))


if __name__ == "__main__":
    unittest.main()
