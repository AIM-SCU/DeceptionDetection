from __future__ import annotations

import ast
import copy
import hashlib
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from maideup_detector_analysis_contract_v1 import (  # noqa: E402
    ANALYSIS_CONTRACT_PAYLOAD_SHA256,
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    AnalysisContractError,
    bootstrap_rng,
    complete_regime_grid,
    cross_target_seen_deltas,
    generator_summaries,
    language_balanced_regime_mean,
    language_summaries,
    logo_seen_deltas,
    paired_classifier_deltas,
    percentile_interval,
    require_common_resample,
    resample_clustered_rows,
    stratified_target_resample,
    validate_analysis_contract,
)


LANGUAGES = ("L1", "L2")
GENERATORS = ("A", "B", "C")
GENERATORS8 = tuple(f"G{i}" for i in range(8))


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def cell(classifier: str, language: str, regime: str, source: str | None, target: str, heldout: str | None, value: float, metric: str = "generated_f1", population: str | None = None) -> dict[str, object]:
    return {
        "classifier": classifier,
        "language": language,
        "regime": regime,
        "source_generator": source,
        "target_generator": target,
        "heldout_generator": heldout,
        "test_population_sha256": population or digest(f"{language}:{target}:test"),
        "metric": metric,
        "value": value,
    }


def grid(languages: tuple[str, ...] = LANGUAGES, generators: tuple[str, ...] = GENERATORS, classifiers: tuple[str, ...] = ("logistic_regression",), metric: str = "generated_f1") -> list[dict[str, object]]:
    result = []
    for classifier_index, classifier in enumerate(classifiers):
        offset = classifier_index * 0.1
        for language_index, language in enumerate(languages):
            for generator_index, generator in enumerate(generators):
                base = offset + language_index + generator_index / 10
                result.append(cell(classifier, language, "seen", generator, generator, None, base, metric))
                result.append(cell(classifier, language, "logo", None, generator, generator, base + 0.05, metric))
            for source_index, source in enumerate(generators):
                for target_index, target in enumerate(generators):
                    if source != target:
                        result.append(cell(classifier, language, "cross_generator", source, target, None, offset + language_index + source_index / 10 + target_index / 100, metric))
    return result


class AggregationContractTests(unittest.TestCase):
    def test_seen_language_first_mean(self) -> None:
        cells = grid()
        expected = ((0.0 + 0.1 + 0.2) / 3 + (1.0 + 1.1 + 1.2) / 3) / 2
        self.assertAlmostEqual(language_balanced_regime_mean(cells, LANGUAGES, GENERATORS, "logistic_regression", "generated_f1", "seen"), expected)

    def test_cross_56_cell_language_mean(self) -> None:
        languages = ("L1", "L2")
        cells = grid(languages, GENERATORS8)
        indexed = complete_regime_grid(cells, languages, GENERATORS8, "logistic_regression", "generated_f1", "cross_generator")
        self.assertEqual(sum(key[0] == "L1" for key in indexed), 56)
        self.assertEqual(sum(key[0] == "L2" for key in indexed), 56)
        summaries = language_summaries(cells, languages, GENERATORS8, "logistic_regression", "generated_f1", "cross_generator")
        self.assertAlmostEqual(language_balanced_regime_mean(cells, languages, GENERATORS8, "logistic_regression", "generated_f1", "cross_generator"), sum(summaries.values()) / 2)

    def test_logo_language_first_mean(self) -> None:
        cells = grid()
        summaries = language_summaries(cells, LANGUAGES, GENERATORS, "logistic_regression", "generated_f1", "logo")
        self.assertAlmostEqual(language_balanced_regime_mean(cells, LANGUAGES, GENERATORS, "logistic_regression", "generated_f1", "logo"), (summaries["L1"] + summaries["L2"]) / 2)

    def test_equal_language_weighting(self) -> None:
        cells = grid()
        summaries = language_summaries(cells, LANGUAGES, GENERATORS, "logistic_regression", "generated_f1", "seen")
        self.assertAlmostEqual(language_balanced_regime_mean(cells, LANGUAGES, GENERATORS, "logistic_regression", "generated_f1", "seen"), 0.5 * summaries["L1"] + 0.5 * summaries["L2"])

    def test_row_count_weighting_rejected(self) -> None:
        cells = grid()
        with self.assertRaises(AnalysisContractError):
            language_balanced_regime_mean(cells, LANGUAGES, GENERATORS, "logistic_regression", "generated_f1", "seen", weighting="row_count")

    def test_row_count_field_rejected(self) -> None:
        cells = grid(); cells[0]["n_rows"] = 1000
        with self.assertRaises(AnalysisContractError):
            complete_regime_grid(cells, LANGUAGES, GENERATORS, "logistic_regression", "generated_f1", "seen")

    def test_missing_cell_fails_closed(self) -> None:
        cells = grid(); cells.remove(next(item for item in cells if item["regime"] == "seen"))
        with self.assertRaises(AnalysisContractError):
            language_balanced_regime_mean(cells, LANGUAGES, GENERATORS, "logistic_regression", "generated_f1", "seen")

    def test_duplicate_cell_fails_closed(self) -> None:
        cells = grid(); cells.append(copy.deepcopy(next(item for item in cells if item["regime"] == "seen")))
        with self.assertRaises(AnalysisContractError):
            complete_regime_grid(cells, LANGUAGES, GENERATORS, "logistic_regression", "generated_f1", "seen")

    def test_no_regime_composite(self) -> None:
        with self.assertRaises(AnalysisContractError):
            language_balanced_regime_mean(grid(), LANGUAGES, GENERATORS, "logistic_regression", "generated_f1", "all")

    def test_canonical_geometry_is_ten_by_eight(self) -> None:
        languages = tuple(f"L{i}" for i in range(10)); cells = grid(languages, GENERATORS8)
        self.assertEqual(len(complete_regime_grid(cells, languages, GENERATORS8, "logistic_regression", "generated_f1", "seen")), 80)
        self.assertEqual(len(complete_regime_grid(cells, languages, GENERATORS8, "logistic_regression", "generated_f1", "cross_generator")), 560)
        self.assertEqual(len(complete_regime_grid(cells, languages, GENERATORS8, "logistic_regression", "generated_f1", "logo")), 80)


class GeneratorSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.summaries = generator_summaries(grid(), LANGUAGES, GENERATORS, "logistic_regression", "generated_f1")

    def test_seen_generator_mean(self) -> None:
        self.assertAlmostEqual(self.summaries["seen_generator"]["B"], (0.1 + 1.1) / 2)

    def test_logo_heldout_generator_mean(self) -> None:
        self.assertAlmostEqual(self.summaries["logo_heldout_generator"]["B"], (0.15 + 1.15) / 2)

    def test_cross_source_generator_mean(self) -> None:
        expected = (((0.01 + 0.02) / 2) + ((1.01 + 1.02) / 2)) / 2
        self.assertAlmostEqual(self.summaries["cross_source_generator"]["A"], expected)

    def test_cross_target_generator_mean(self) -> None:
        expected = (((0.1 + 0.2) / 2) + ((1.1 + 1.2) / 2)) / 2
        self.assertAlmostEqual(self.summaries["cross_target_generator"]["A"], expected)

    def test_cross_ordered_pair_mean(self) -> None:
        self.assertAlmostEqual(self.summaries["cross_ordered_pair"][("A", "B")], (0.01 + 1.01) / 2)


class BootstrapContractTests(unittest.TestCase):
    def test_target_id_cluster_moves_human_generated_together(self) -> None:
        rows = [
            {"language": "L1", "target_id": target, "label": label, "value": f"{target}:{label}"}
            for target in ("t1", "t2") for label in (0, 1)
        ]
        sampled = resample_clustered_rows(rows, ("t2", "t2"), "L1")
        self.assertEqual([row["label"] for row in sampled], [0, 1, 0, 1])
        self.assertEqual([row["target_id"] for row in sampled], ["t2"] * 4)

    def test_incomplete_cluster_rejected(self) -> None:
        rows = [{"language": "L1", "target_id": "t1", "label": 0, "value": 1.0}]
        with self.assertRaises(AnalysisContractError): resample_clustered_rows(rows, ("t1",), "L1")

    def test_language_stratified_resampling(self) -> None:
        plan = stratified_target_resample({"L1": ("a", "b"), "L2": ("c", "d", "e")}, bootstrap_rng())
        self.assertEqual(set(plan), {"L1", "L2"})
        self.assertTrue(set(plan["L1"]) <= {"a", "b"})
        self.assertTrue(set(plan["L2"]) <= {"c", "d", "e"})

    def test_fixed_n_per_language(self) -> None:
        populations = {"L1": ("a", "b"), "L2": ("c", "d", "e")}
        plan = stratified_target_resample(populations, bootstrap_rng())
        self.assertEqual({key: len(value) for key, value in plan.items()}, {key: len(value) for key, value in populations.items()})

    def test_deterministic_seed(self) -> None:
        population = {"L1": tuple(f"t{i}" for i in range(20))}
        self.assertEqual(stratified_target_resample(population, bootstrap_rng()), stratified_target_resample(population, bootstrap_rng()))

    def test_noncanonical_seed_rejected(self) -> None:
        with self.assertRaises(AnalysisContractError): bootstrap_rng(9)

    def test_replicate_and_seed_constants(self) -> None:
        self.assertEqual((BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED), (10000, 12345))

    def test_common_lr_svc_resample(self) -> None:
        plan = stratified_target_resample({"L1": ("a", "b", "c")}, bootstrap_rng())
        require_common_resample([plan, copy.deepcopy(plan)])

    def test_common_regime_resample(self) -> None:
        plan = stratified_target_resample({"L1": ("a", "b", "c")}, bootstrap_rng())
        require_common_resample([plan, copy.deepcopy(plan), copy.deepcopy(plan)])

    def test_independent_pair_resampling_rejected(self) -> None:
        with self.assertRaises(AnalysisContractError): require_common_resample([{"L1": ("a", "b")}, {"L1": ("b", "a")}])

    def test_percentile_interval_linear(self) -> None:
        self.assertEqual(percentile_interval([0.0, 1.0, 2.0, 3.0, 4.0]), (0.1, 3.9))


class PairedComparisonTests(unittest.TestCase):
    def test_svc_minus_lr_sign(self) -> None:
        cells = grid(classifiers=("logistic_regression", "linear_svc"))
        deltas = paired_classifier_deltas(cells, "seen", "generated_f1")
        self.assertTrue(deltas and all(abs(item["delta"] - 0.1) < 1e-12 for item in deltas))

    def test_logo_minus_seen_sign(self) -> None:
        deltas = logo_seen_deltas(grid(), "logistic_regression", "generated_f1")
        self.assertTrue(deltas and all(abs(item["delta"] - 0.05) < 1e-12 for item in deltas))

    def test_cross_minus_target_seen_sign(self) -> None:
        cells = grid()
        deltas = cross_target_seen_deltas(cells, "logistic_regression", "generated_f1")
        first = next(item for item in deltas if item["language"] == "L1" and item["source_generator"] == "A" and item["target_generator"] == "B")
        self.assertAlmostEqual(first["delta"], 0.01 - 0.1)

    def test_wrong_logo_target_population_rejected(self) -> None:
        cells = grid(); logo = next(item for item in cells if item["regime"] == "logo"); logo["test_population_sha256"] = digest("wrong")
        with self.assertRaises(AnalysisContractError): logo_seen_deltas(cells, "logistic_regression", "generated_f1")

    def test_wrong_cross_target_matching_rejected(self) -> None:
        cells = grid(); cross = next(item for item in cells if item["regime"] == "cross_generator"); cross["test_population_sha256"] = digest("wrong")
        with self.assertRaises(AnalysisContractError): cross_target_seen_deltas(cells, "logistic_regression", "generated_f1")

    def test_wrong_classifier_population_pairing_rejected(self) -> None:
        cells = grid(classifiers=("logistic_regression", "linear_svc")); svc = next(item for item in cells if item["classifier"] == "linear_svc" and item["regime"] == "seen"); svc["test_population_sha256"] = digest("wrong")
        with self.assertRaises(AnalysisContractError): paired_classifier_deltas(cells, "seen", "generated_f1")


class ContractBoundaryTests(unittest.TestCase):
    def test_analysis_contract_is_valid_and_complete(self) -> None:
        value = validate_analysis_contract()
        self.assertEqual(value["analysis_contract_payload_sha256"], ANALYSIS_CONTRACT_PAYLOAD_SHA256)
        self.assertEqual(value["unresolved_pre_performance_scientific_choices"], [])

    def test_no_stage_m2_canonical_entrypoint_or_data_loader(self) -> None:
        path = ROOT / "scripts/maideup_detector_analysis_contract_v1.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
        forbidden = {"load_test_input", "canonical_run", "compute_metric_record", "fit", "predict", "predict_proba", "decision_function"}
        self.assertFalse({name.split(".")[-1] for name in names} & forbidden)

    def test_stage_m1_authority_hashes_unchanged(self) -> None:
        expected = {
            "data/evaluation/maideup_multigen_v2/detector_metrics_v1/metric_specification_v1.json": "13bca81a00e784bb7d857eb71c189f844e687204761f94f3bc44f720bc1980bf",
            "scripts/compute_maideup_detector_metrics_v1.py": "a45ae340c7e90fd12cd83a88cac34dba84e63042b4fec42dc103751a82f6009a",
            "scripts/maideup_detector_metrics_contract_v1.py": "bb9bbca4c5523efd69a38750afddb8647176a914e8a1d6bc53e358ae5e982239",
            "scripts/reconcile_maideup_detector_metrics_v1.py": "a9f01729a52cffab25b512abdd301f8a75bef8206ef384f42661781af658da5b",
        }
        for relative, digest_value in expected.items():
            self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), digest_value)

if __name__ == "__main__":
    unittest.main()
