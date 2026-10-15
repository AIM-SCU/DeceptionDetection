"""Focused, standard-library tests for the new Checkpoint-2 contract only."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_maideup_pairwise_primary_v1_pairs as builder


def fixture(sizes=(1, 2, 7, 8, 9, 17)):
    """Distinct strata, including <8, divisible-by-eight, and odd remainders."""
    humans, ai = {}, {}
    for index, size in enumerate(sizes):
        for ordinal in range(size):
            target = f"fixture_{index:02d}_{ordinal:05d}"
            human = {"language": builder.LANGUAGES[index // 20], "city_name": builder.CITIES[(index // 2) % 10],
                     "hotel_name": "literal hotel", "sentiment": "POS" if index % 2 else "NEG",
                     "original_split": ("train", "validation", "test")[ordinal % 3],
                     "review_score": 6, "score_derived_sentiment": "NEG",
                     "sentiment_disagreement": bool(index % 2), "record_id": "human::" + target,
                     "rendered_review_sha256": hashlib.sha256(("HUMAN " + target).encode()).hexdigest(),
                     "source_file": "synthetic.csv", "source_data_row_index": ordinal + 1}
            humans[target] = human
            ai[target] = {}
            for g in builder.GENERATORS:
                text = "AI " + g + " " + target
                ai[target][g] = {"record_id": "generated::" + g + "::" + target,
                                 "rendered_review_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                 "terminal_generation_status": "accepted", "selected_attempt_number": 1,
                                 "selected_request_id": "request::" + g + "::" + target,
                                 "selected_seed": 123, "selected_source_artifact": "synthetic/attempts.jsonl",
                                 "selected_source_shard": {"record_number": ordinal + 1},
                                 "raw_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                 "candidate_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                 "normalization_applied": False, "generation_provenance_family": "synthetic"}
    return humans, ai


def source_rows(humans, ai):
    for target, h in humans.items():
        common = {"schema_version": "maideup_multigen_v2_final_review_row_v1", "target_id": target,
                  "matched_core_eligibility": True, "benchmark_eligible": True,
                  "benchmark_global_contamination_flag": False,
                  **{name: h[name] for name in builder.METADATA}}
        yield {**common, **h, "backend": None, "detector_label": "HUMAN", "rendered_review_text": "HUMAN " + target}
        for g, a in ai[target].items():
            yield {**common, **a, "backend": g, "detector_label": "GENERATED", "rendered_review_text": "AI " + g + " " + target}


def selector_rows(humans):
    return [{"schema_version": "maideup_detector_matched_population_v1", "target_id": t,
             "language": h["language"], "original_split": h["original_split"],
             "human_record_identity": "human::" + t,
             "generated_record_identities": {g: "generated::" + g + "::" + t for g in builder.GENERATORS}}
            for t, h in humans.items()]


class PairBuilderTests(unittest.TestCase):
    def test_frozen_identity_and_root_seed(self):
        digest = hashlib.sha256(b"MAIDEUP_PAIRWISE_PRIMARY_V1").digest()
        self.assertEqual(digest.hex(), "7d8271d01322a154bdcf567a04f663a40d0b84796f5064c98e50fc608b2f24ee")
        self.assertEqual(builder.EXPERIMENT_SHA256, digest.hex())
        self.assertEqual(builder.ROOT_SEED, 9043916140201550164)
        self.assertEqual(int.from_bytes(digest[:8], "big") & 0x7fffffffffffffff, builder.ROOT_SEED)

    def test_exact_derive_u63_payload_and_mask(self):
        payload = b"MAIDEUP_PAIRWISE_PRIMARY_V1|9043916140201550164|DECODING|pairwise_primary_v1::fixture|R1"
        expected = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & 0x7fffffffffffffff
        self.assertEqual(builder.derive_u63("DECODING", "pairwise_primary_v1::fixture", "R1"), expected)
        self.assertLessEqual(expected, 2**63 - 1)

    def test_namespace_separation(self):
        self.assertNotEqual(builder.hash_digest("GENERATOR_TARGET_ORDER", "x"),
                            builder.hash_digest("ORIENTATION_TARGET_ORDER", "x"))

    def test_unknown_namespace_and_delimiter_rejected(self):
        with self.assertRaises(builder.BuildError):
            builder.hash_digest("UNKNOWN", "x")
        with self.assertRaises(builder.BuildError):
            builder.hash_digest("DECODING", "a|b")

    def test_full_digest_order_and_literal_tie_breaker(self):
        items = ["z", "a", "m"]
        expected = sorted(items, key=lambda x: (hashlib.sha256(
            f"MAIDEUP_PAIRWISE_PRIMARY_V1|9043916140201550164|GENERATOR_TARGET_ORDER|{x}".encode()).digest(), x))
        self.assertEqual(builder.ranked(items, "GENERATOR_TARGET_ORDER"), expected)
        with patch.object(builder, "hash_digest", return_value=b"same"):
            self.assertEqual(builder.ranked(items, "GENERATOR_TARGET_ORDER"), ["a", "m", "z"])

    def test_global_generator_quotas_9599(self):
        quotas = builder.global_quotas(9599, builder.GENERATORS, "GENERATOR_GLOBAL_QUOTA")
        self.assertEqual(sorted(quotas.values()), [1199] + [1200] * 7)
        rank = sorted(builder.GENERATORS, key=lambda g: (hashlib.sha256(
            f"MAIDEUP_PAIRWISE_PRIMARY_V1|9043916140201550164|GENERATOR_GLOBAL_QUOTA|{g}".encode()).digest(), g))
        self.assertEqual(quotas[rank[-1]], 1199)

    def test_representative_9599_stratified_exact_assignment(self):
        h, a = fixture((47,) * 19 + (8706,))
        assignment, quotas, totals = builder.assign_generators(h)
        self.assertEqual(len(assignment), 9599)
        self.assertEqual(sorted(Counter(assignment.values()).values()), [1199] + [1200] * 7)
        self.assertEqual(dict(Counter(assignment.values())), totals)
        actual = defaultdict(Counter)
        for target, g in assignment.items():
            actual[builder.stratum_key(h[target])][g] += 1
        for s, q in quotas.items():
            self.assertEqual({g: actual[s][g] for g in builder.GENERATORS}, q)
            self.assertLessEqual(max(q.values()) - min(q.values()), 1)

    def test_deterministic_remainder_allocation_permuted_strata(self):
        sizes = {"one": 1, "seven": 7, "nine": 9, "seventeen": 17, "eight": 8}
        self.assertEqual(builder.allocate_remainders(sizes),
                         builder.allocate_remainders(dict(reversed(list(sizes.items())))))

    def test_many_small_remainder_strata_and_zero_remainders(self):
        for sizes in ({str(i): (i % 7) + 1 for i in range(200)}, {"a": 8, "b": 16}, {"a": 1}):
            quotas, totals = builder.allocate_remainders(sizes)
            self.assertEqual(sum(totals.values()), sum(sizes.values()))
            self.assertLessEqual(max(totals.values()) - min(totals.values()), 1)
            self.assertTrue(all(sum(quotas[s].values()) == n for s, n in sizes.items()))

    def test_flow_infeasibility_fails_without_relaxation(self):
        with patch.object(builder, "global_quotas", return_value={g: 7 if i == 0 else 0 for i, g in enumerate(builder.GENERATORS)}):
            with self.assertRaisesRegex(builder.BuildError, "infeasible"):
                builder.allocate_remainders({"one": 7})

    def test_target_assignment_independent_of_insertion_order(self):
        h, _ = fixture()
        self.assertEqual(builder.assign_generators(h), builder.assign_generators(dict(reversed(list(h.items())))))

    def test_orientation_even_odd_cells_and_global_balance(self):
        h, _ = fixture((1, 2, 3, 4))
        g = {t: builder.GENERATORS[0] for t in h}
        assignment, quotas, totals = builder.assign_orientations(h, g)
        self.assertEqual(totals, {"HUMAN_A": 5, "AI_A": 5})
        actual = defaultdict(Counter)
        for t, o in assignment.items():
            actual[builder.cell_key(h[t], g[t])][o] += 1
        for c, q in quotas.items():
            self.assertEqual({o: actual[c][o] for o in builder.ORIENTATIONS}, q)
            self.assertLessEqual(abs(q["HUMAN_A"] - q["AI_A"]), 1)
            if sum(q.values()) % 2 == 0:
                self.assertEqual(q["HUMAN_A"], q["AI_A"])

    def test_orientation_9599_exact_global_and_determinism(self):
        h, _ = fixture((9599,))
        g, _, _ = builder.assign_generators(h)
        first = builder.assign_orientations(h, g)
        self.assertEqual(sorted(first[2].values()), [4799, 4800])
        self.assertEqual(first, builder.assign_orientations(dict(reversed(list(h.items()))), g))

    def test_o2_exact_swap_for_both_orientations(self):
        h, a = fixture((1,))
        target = next(iter(h))
        for orientation in builder.ORIENTATIONS:
            row = builder.oriented_records(h[target], a[target][builder.GENERATORS[0]], orientation)
            for left, right in (("A", "B"), ("B", "A")):
                for suffix in ("_record_id", "_source", "_rendered_review_sha256"):
                    self.assertEqual(row["o2_review_" + left + suffix], row["o1_review_" + right + suffix])

    def test_repeat_seeds_distinct_and_exact_namespace_mapping(self):
        h, a = fixture()
        pairs, report = builder.construct_pairs(h, a)
        self.assertEqual(report["seeds"]["unique_numeric_seeds"], len(h) * 3)
        for row in pairs:
            self.assertEqual(len({row["seed_R1"], row["seed_R2"], row["seed_R3"]}), 3)
            for repeat in ("R1", "R2", "R3"):
                self.assertEqual(row["seed_" + repeat], builder.derive_u63("DECODING", row["pair_id"], repeat))

    def test_synthetic_numeric_collision_detection(self):
        for rows in ([{"pair_id": "p", "seed_R1": 1, "seed_R2": 1, "seed_R3": 3}],
                     [{"pair_id": "p", "seed_R1": 1, "seed_R2": 2, "seed_R3": 3},
                      {"pair_id": "q", "seed_R1": 4, "seed_R2": 2, "seed_R3": 6}]):
            with self.assertRaisesRegex(builder.BuildError, "collision"):
                builder.check_seed_uniqueness(rows)

    def test_synthetic_identity_collision_detection(self):
        with self.assertRaisesRegex(builder.BuildError, "identity"):
            builder.check_seed_uniqueness([{"pair_id": "p", "seed_R1": 1, "seed_R2": 2, "seed_R3": 3},
                                           {"pair_id": "p", "seed_R1": 4, "seed_R2": 5, "seed_R3": 6}])

    def test_selector_duplicate_target_rejection(self):
        h, _ = fixture((1,))
        rows = selector_rows(h)
        with tempfile.TemporaryDirectory(prefix="maideup_pairwise_unit_", dir="/tmp") as tmp:
            p = Path(tmp) / "selector.jsonl"
            p.write_bytes(b"".join(builder.canonical_bytes(r) for r in rows + rows))
            with self.assertRaisesRegex(builder.BuildError, "duplicate selector target"):
                builder.load_selector(p, expected_count=2)

    def test_selector_unique_count_and_identity_validation(self):
        h, _ = fixture((2,))
        with tempfile.TemporaryDirectory(prefix="maideup_pairwise_unit_", dir="/tmp") as tmp:
            p = Path(tmp) / "selector.jsonl"
            rows = selector_rows(h)
            p.write_bytes(b"".join(builder.canonical_bytes(r) for r in rows))
            self.assertEqual(len(builder.load_selector(p, expected_count=2)), 2)
            with self.assertRaisesRegex(builder.BuildError, "count mismatch"):
                builder.load_selector(p, expected_count=3)
            rows[0]["generated_record_identities"].pop(builder.GENERATORS[0])
            p.write_bytes(b"".join(builder.canonical_bytes(r) for r in rows))
            with self.assertRaisesRegex(builder.BuildError, "identities"):
                builder.load_selector(p, expected_count=2)

    def validate_fixture(self, alter=None):
        h, a = fixture((2,))
        rows = list(source_rows(h, a))
        if alter:
            alter(rows)
        selector = {t: (r["language"], r["original_split"]) for t, r in h.items()}
        return builder.validate_review_rows(iter(rows), selector)

    def test_stream_validation_and_permuted_row_order(self):
        h, a, n = self.validate_fixture()
        self.assertEqual(n, 18)
        h2, a2, n2 = self.validate_fixture(lambda rows: rows.reverse())
        self.assertEqual((h, a, n), (h2, a2, n2))

    def test_duplicate_human_release_rejection(self):
        with self.assertRaisesRegex(builder.BuildError, "duplicate HUMAN"):
            self.validate_fixture(lambda rows: rows.append(copy.deepcopy(rows[0])))

    def test_duplicate_generated_release_rejection(self):
        with self.assertRaisesRegex(builder.BuildError, "duplicate generated"):
            self.validate_fixture(lambda rows: rows.append(copy.deepcopy(rows[1])))

    def test_missing_human_release_rejection(self):
        with self.assertRaisesRegex(builder.BuildError, "missing HUMAN"):
            self.validate_fixture(lambda rows: rows.pop(0))

    def test_missing_generator_release_rejection(self):
        with self.assertRaisesRegex(builder.BuildError, "missing generator"):
            self.validate_fixture(lambda rows: rows.pop(1))

    def test_extra_generator_release_rejection(self):
        def alter(rows):
            row = copy.deepcopy(rows[1]); row["backend"] = "historical_backend"; rows.append(row)
        with self.assertRaisesRegex(builder.BuildError, "extra or unknown generator"):
            self.validate_fixture(alter)

    def test_nonaccepted_generator_rejection(self):
        def alter(rows):
            rows[1]["terminal_generation_status"] = "missing_after_retry_3"
        with self.assertRaisesRegex(builder.BuildError, "non-accepted"):
            self.validate_fixture(alter)

    def test_hash_corruption_rejected_without_normalization(self):
        def alter(rows):
            rows[0]["rendered_review_text"] += " "
        with self.assertRaisesRegex(builder.BuildError, "hash mismatch"):
            self.validate_fixture(alter)

    def test_metadata_mismatch_rejection(self):
        def alter(rows):
            rows[1]["city_name"] = "Paris"
        with self.assertRaisesRegex(builder.BuildError, "metadata mismatch"):
            self.validate_fixture(alter)

    def test_canonical_sentiment_disagreement_preserved(self):
        h, a = fixture((1, 1))
        pairs, report = builder.construct_pairs(h, a)
        pos = next(r for r in pairs if r["sentiment"] == "POS")
        self.assertEqual(pos["score_derived_sentiment"], "NEG")
        self.assertTrue(pos["sentiment_disagreement"])
        self.assertIn(pos["target_id"], report["sentiment_disagreement_targets_preserved"])

    def test_hotel_and_original_split_do_not_affect_assignments(self):
        h, a = fixture((17,))
        before, _ = builder.construct_pairs(h, a)
        h2 = copy.deepcopy(h)
        for t, r in h2.items():
            r["hotel_name"] = t; r["original_split"] = "test"
        after, _ = builder.construct_pairs(h2, a)
        fields = ("pair_id", "assigned_generator", "o1_orientation", "seed_R1", "seed_R2", "seed_R3")
        self.assertEqual([tuple(r[f] for f in fields) for r in before], [tuple(r[f] for f in fields) for r in after])

    def test_complete_pair_repeatability_and_schema(self):
        h, a = fixture()
        p1, r1 = builder.construct_pairs(h, a)
        p2, r2 = builder.construct_pairs(dict(reversed(list(h.items()))), dict(reversed(list(a.items()))))
        self.assertEqual((p1, r1), (p2, r2))
        self.assertEqual([r["target_id"] for r in p1], sorted(h))
        self.assertTrue(all(set(r) == set(builder.expected_contract()["pair_fields"]) for r in p1))
        self.assertTrue(all("rendered_review_text" not in r for r in p1))
        self.assertFalse(r1["independently_scientifically_frozen"])

    def test_separate_process_repeatability_pythonhashseed(self):
        code = "import hashlib; import test_build_maideup_pairwise_primary_v1_pairs as t; p,r=t.builder.construct_pairs(*t.fixture()); print(hashlib.sha256(b''.join(t.builder.canonical_bytes(x) for x in p)).hexdigest())"
        env = {**os.environ, "PYTHONPATH": str(ROOT / "tests") + os.pathsep + str(ROOT / "scripts"), "PYTHONDONTWRITEBYTECODE": "1"}
        results = [subprocess.check_output([sys.executable, "-B", "-c", code], env={**env, "PYTHONHASHSEED": seed}, text=True)
                   for seed in ("1", "987654")]
        self.assertEqual(results[0], results[1])

    def test_no_historical_scientific_inputs_or_runtime_imports(self):
        tree = ast.parse((ROOT / builder.BUILDER_PATH).read_text())
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import): imports.extend(alias.name for alias in node.names)
            if isinstance(node, ast.ImportFrom): imports.append(node.module)
        self.assertTrue(all(name in {"__future__", "hashlib", "json", "resource", "shlex", "subprocess", "sys", "collections", "pathlib"} for name in imports))
        self.assertEqual(builder.expected_contract()["historical_pairwise_scientific_inputs"], [])
        self.assertEqual(set(builder.INPUT_HASHES), {builder.SELECTOR, builder.POPULATION, builder.RELEASE_MANIFEST, builder.REVIEWS})
        self.assertTrue(all("pairwise" not in p for p in builder.INPUT_HASHES))

    def test_publish_exclusive_and_reproducible_pair_bytes(self):
        h, a = fixture((17,))
        pairs, report = builder.construct_pairs(h, a)
        with tempfile.TemporaryDirectory(prefix="maideup_pairwise_unit_", dir="/tmp") as tmp:
            out = Path(tmp) / "pairs"
            pair_hash, report_hash = builder.publish_artifacts(pairs, report, out)
            self.assertEqual(pair_hash, hashlib.sha256(b"".join(builder.canonical_bytes(r) for r in pairs)).hexdigest())
            self.assertEqual(report_hash, builder.sha256_file(out / "pair_manifest_build_report_v1.json"))
            with self.assertRaisesRegex(builder.BuildError, "existing production namespace"):
                builder.publish_artifacts(pairs, report, out)

    def test_bounded_jsonl_and_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory(prefix="maideup_pairwise_unit_", dir="/tmp") as tmp:
            p = Path(tmp) / "rows.jsonl"
            p.write_text('{"target_id":"a","target_id":"b"}\n')
            with self.assertRaisesRegex(builder.BuildError, "duplicate JSON"):
                list(builder.iter_jsonl(p))
            p.write_text('{"target_id":"too long"}\n')
            with patch.object(builder, "MAX_LINE_BYTES", 5):
                with self.assertRaisesRegex(builder.BuildError, "safe 4-MiB"):
                    list(builder.iter_jsonl(p))


if __name__ == "__main__":
    unittest.main()
