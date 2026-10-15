from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "scripts"))

from compute_maideup_detector_analysis_v1 import (  # noqa: E402
    ANALYSIS_AUTHORIZATION_ENV,
    StageM2Error,
    confusion_contributions_by_target,
    naive_bootstrap_primary,
    optimized_bootstrap_primary,
    primary_metrics_from_confusion,
    publish_staged_directory,
    require_authorization,
)
from reconcile_maideup_detector_analysis_v1 import (  # noqa: E402
    ANALYSIS_CONTRACT_SHA256,
    EXECUTION_ID,
    METRIC_RECONCILIATION_SHA256,
    METRIC_SPECIFICATION_SHA256,
    PREDICTION_RECONCILIATION_SHA256,
    AnalysisReconciliationError,
    EXPECTED_JSON_COUNTS,
    validate_provenance,
)


IMPLEMENTATION_SHA = "a" * 64


def synthetic_rows() -> list[dict[str, object]]:
    predictions = {"t1": (0, 1), "t2": (1, 0), "t3": (0, 0)}
    rows = []
    for target, (human_prediction, generated_prediction) in predictions.items():
        rows.extend((
            {"target_id": target, "true_label": 0, "predicted_class": human_prediction},
            {"target_id": target, "true_label": 1, "predicted_class": generated_prediction},
        ))
    return rows


class OptimizedBootstrapTests(unittest.TestCase):
    def test_naive_and_weighted_bootstrap_are_exactly_equivalent(self) -> None:
        rows = synthetic_rows(); targets = ("t1", "t2", "t3")
        samples = (("t1", "t1", "t3"), ("t2", "t3", "t2"), ("t3", "t3", "t3"), ("t1", "t2", "t3"))
        weights = np.asarray([[sample.count(target) for target in targets] for sample in samples], dtype=np.int64)
        naive = naive_bootstrap_primary(rows, samples)
        optimized = optimized_bootstrap_primary(confusion_contributions_by_target(rows, targets), weights)
        for metric in ("generated_f1", "balanced_accuracy"):
            np.testing.assert_allclose(naive[metric], optimized[metric], rtol=0.0, atol=0.0)

    def test_target_contributions_are_two_rows_per_target(self) -> None:
        contributions = confusion_contributions_by_target(synthetic_rows(), ("t1", "t2", "t3"))
        np.testing.assert_array_equal(contributions.sum(axis=1), np.asarray([2, 2, 2]))

    def test_primary_metric_vector_is_finite(self) -> None:
        result = primary_metrics_from_confusion(np.asarray([[2, 0, 1, 1], [0, 2, 0, 2]], dtype=np.int64))
        self.assertTrue(all(np.isfinite(values).all() for values in result.values()))

    def test_exact_pcg64_seed_sequence(self) -> None:
        rng = np.random.Generator(np.random.PCG64(12345))
        self.assertEqual(rng.integers(0, 5, size=8).tolist(), [3, 1, 3, 1, 1, 3, 3, 3])


class StageM2BoundaryTests(unittest.TestCase):
    def test_authorization_fails_closed(self) -> None:
        with self.assertRaises(StageM2Error): require_authorization({})
        require_authorization({ANALYSIS_AUTHORIZATION_ENV: "YES"})

    def test_output_collision_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); staging = base / "staging"; output = base / "output"
            staging.mkdir(); output.mkdir()
            with self.assertRaises(StageM2Error): publish_staged_directory(staging, output)

    def test_provenance_hash_rejection(self) -> None:
        provenance = {
            "production_execution_id": EXECUTION_ID,
            "analysis_contract_sha256": ANALYSIS_CONTRACT_SHA256,
            "metric_specification_sha256": METRIC_SPECIFICATION_SHA256,
            "metric_reconciliation_sha256": METRIC_RECONCILIATION_SHA256,
            "prediction_reconciliation_sha256": PREDICTION_RECONCILIATION_SHA256,
            "analysis_implementation_sha256": IMPLEMENTATION_SHA,
        }
        validate_provenance(provenance, IMPLEMENTATION_SHA)
        provenance["analysis_contract_sha256"] = "b" * 64
        with self.assertRaises(AnalysisReconciliationError): validate_provenance(provenance, IMPLEMENTATION_SHA)

    def test_expected_output_identity_counts(self) -> None:
        self.assertEqual(EXPECTED_JSON_COUNTS, {
            "observed_regime_summaries_v1.json": 54,
            "language_summaries_v1.json": 540,
            "generator_summaries_v1.json": 1584,
            "primary_regime_bootstrap_cis_v1.json": 12,
            "classifier_paired_comparisons_v1.json": 6,
            "logo_seen_paired_comparisons_v1.json": 4,
            "cross_seen_paired_comparisons_v1.json": 4,
        })

    def test_no_raw_test_model_fit_or_inference_calls(self) -> None:
        forbidden = {"load_test_input", "fit", "fit_transform", "transform", "infer_prediction_group", "predict", "predict_proba", "decision_function"}
        for filename in ("compute_maideup_detector_analysis_v1.py", "reconcile_maideup_detector_analysis_v1.py"):
            tree = ast.parse((ROOT / "scripts" / filename).read_text(encoding="utf-8"))
            calls = {ast.unparse(node.func).split(".")[-1] for node in ast.walk(tree) if isinstance(node, ast.Call)}
            self.assertFalse(calls & forbidden, (filename, calls & forbidden))

    def test_compute_output_defines_no_nhst_or_multiplicity_fields(self) -> None:
        source = (ROOT / "scripts/compute_maideup_detector_analysis_v1.py").read_text(encoding="utf-8")
        for field in ('"p_value"', '"p_values"', '"significant"', '"multiplicity_adjustment"'):
            self.assertNotIn(field, source)

    def test_slurm_wrapper_is_singleton_cpu_only_and_gated(self) -> None:
        source = (ROOT / "slurm/run_maideup_detector_stage_m2_analysis_v1.sbatch").read_text(encoding="utf-8")
        for required in ("#SBATCH --nodes=1", "#SBATCH --ntasks=1", "#SBATCH --cpus-per-task=1", "#SBATCH --mem=8G", "#SBATCH --time=02:00:00", "MAIDEUP_DETECTOR_ANALYSIS_AUTHORIZED", "CUDA_VISIBLE_DEVICES=\"\""):
            self.assertIn(required, source)
        self.assertEqual(source.count("compute_maideup_detector_analysis_v1.py canonical"), 1)
        self.assertNotIn("--gres", source)


if __name__ == "__main__":
    unittest.main()
