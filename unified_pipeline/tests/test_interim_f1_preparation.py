from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.artifacts import ArtifactPaths
from unified_baseline.config import ResolvedConfig
from unified_baseline.data.schema import (
    CANONICAL_COLUMNS,
    EVAL_INPUT_REVIEW_COLUMNS,
    GENERATED_COLUMNS,
    INTEGRITY_FLAG_COLUMNS,
    PAIRWISE_EVAL_INPUT_COLUMNS,
)
from unified_baseline.provenance import (
    MATRIX_CONTRACT_ENV,
    build_matrix_contract,
    build_run_provenance,
    upsert_matrix_provenance,
)
from unified_baseline.runtime.model_registry import CheckpointMetadata, LocalModelSpec, ResolvedLocalModel
from unified_baseline.verification.cell_verifier import verify_cell


REPO_ROOT = Path(__file__).resolve().parents[2]
INTERIM_CONFIG_DIR = REPO_ROOT / "unified_pipeline" / "configs" / "interim_f1"


class InterimF1PreparationTests(unittest.TestCase):
    def test_full_matrix_has_nine_unique_cells_and_tfidf_word_char_detector(self) -> None:
        matrix = self._load_json(INTERIM_CONFIG_DIR / "full_matrix_v1.json")

        self.assertEqual(matrix["detector_backend"], "tfidf_lr_word_char")
        self.assertFalse(matrix["retry_policy"]["length_match_accept_best_on_failure"])
        self.assertEqual(len(matrix["cells"]), 9)
        self.assertEqual(len({cell["cell_id"] for cell in matrix["cells"]}), 9)
        self.assertEqual(len({cell["run_id"] for cell in matrix["cells"]}), 9)
        self.assertEqual(
            {cell["condition"] for cell in matrix["cells"]},
            {"english_lenmatched", "nepali_fs2_lenmatched", "nepali_zs_lenmatched"},
        )
        self.assertEqual(
            {cell["generator_backend"] for cell in matrix["cells"]},
            {"llama31", "qwen3", "qwen35"},
        )

    def test_full_matrix_v2_explicitly_authorizes_closest_valid_selection(self) -> None:
        matrix = self._load_json(INTERIM_CONFIG_DIR / "full_matrix_v2.json")

        self.assertEqual(matrix["matrix_id"], "interim_f1_full_matrix_v2")
        self.assertEqual(matrix["output_root"], "unified_pipeline/runs/interim_f1_full_matrix_v2")
        self.assertTrue(matrix["retry_policy"]["length_match_accept_best_on_failure"])
        self.assertEqual(matrix["retry_policy"]["length_match_max_attempts"], 5)
        contract = matrix["retry_policy"]["selection_policy_contract"]
        self.assertTrue(contract["allow_closest_valid_out_of_range"])
        self.assertTrue(contract["record_all_attempts"])
        self.assertEqual(len(matrix["cells"]), 9)
        self.assertEqual(len({cell["cell_id"] for cell in matrix["cells"]}), 9)
        self.assertEqual(len({cell["run_id"] for cell in matrix["cells"]}), 9)
        self.assertTrue(all(cell["run_id"].endswith("_v2") for cell in matrix["cells"]))

    def test_smoke_matrix_has_six_cells_and_tiny_contracts(self) -> None:
        matrix = self._load_json(INTERIM_CONFIG_DIR / "smoke_matrix_v1.json")

        self.assertEqual(matrix["run_mode"], "smoke")
        self.assertEqual(len(matrix["cells"]), 8)
        self.assertIn("smoke_english_llama31_v2", {cell["cell_id"] for cell in matrix["cells"]})
        self.assertIn("smoke_nepali_fs2_llama31_v2", {cell["cell_id"] for cell in matrix["cells"]})
        for cell in matrix["cells"]:
            self.assertEqual(cell["expected_counts"]["generated_train"], 3)
            self.assertEqual(cell["expected_counts"]["generated_test"], 3)
            self.assertEqual(cell["expected_counts"]["detector_test"], 6)
            self.assertEqual(cell["expected_counts"]["pairwise_swapped_physical_rows"], 18)

    def test_provenance_contains_required_fields_without_hashing_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text('{"model_type":"mock"}\n', encoding="utf-8")
            config = self._make_config(tmp)
            resolved = ResolvedLocalModel(
                spec=LocalModelSpec(
                    backend_name="qwen3",
                    default_path=model_path,
                    loader_kind="causal_lm",
                    expected_model_types=("mock",),
                    expected_architecture_markers=("Mock",),
                ),
                model_path=model_path,
                checkpoint=CheckpointMetadata(
                    config_path=model_path / "config.json",
                    model_type="mock",
                    architectures=("MockForCausalLM",),
                    torch_dtype="bfloat16",
                ),
            )

            with patch("unified_baseline.provenance.resolve_local_model", return_value=resolved):
                payload = json.loads(
                    build_run_provenance(
                        config=config,
                        cli_command="python run_unified_primary.py --help",
                        repo_root=tmp,
                    )
                )

        for key in (
            "git",
            "cli",
            "environment",
            "packages",
            "cuda",
            "model",
            "decoding",
            "random_seeds",
            "retry_policy",
            "input_split_contract",
            "started_at_utc",
            "completed_at_utc",
            "final_run_outcome",
            "final_verifier_outcome",
        ):
            self.assertIn(key, payload)
        self.assertEqual(payload["run"]["run_mode"], "full")
        self.assertIn("config.json", payload["model"]["metadata_files"])
        self.assertNotIn("model.safetensors", payload["model"]["metadata_files"])

    def test_cell_verifier_passes_tiny_smoke_with_nonapplicable_distribution_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp, run_mode="smoke", sanity_gate="fail")
            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertTrue(report.ok, report.to_dict())
        self.assertEqual(report.distribution_level_result["status"], "not_applicable_for_smoke_sample_size")

    def test_cell_verifier_rejects_same_tiny_population_as_full_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp, run_mode="full", sanity_gate="fail")
            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertFalse(report.ok)
        failed = {check["name"] for check in report.checks if not check["ok"]}
        self.assertIn("sanity_full_length_gate", failed)

    def test_cell_verifier_rejects_final_accepted_best_row_in_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp, run_mode="smoke", sanity_gate="fail")
            with (run_root / "generation" / "generated_test_clean.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["metadata_json"] = json.dumps({"length_match_final_status": "accepted_best_out_of_range"})
            self._write_csv(run_root / "generation" / "generated_test_clean.csv", rows[0].keys(), rows)
            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertFalse(report.ok)
        self.assertIn("accepted_best_final_rows", {check["name"] for check in report.checks if not check["ok"]})

    def test_cell_verifier_allows_authorized_full_closest_valid_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(
                tmp,
                run_mode="full",
                sanity_gate="pass",
                authorize_closest_valid=True,
                closest_valid_test_rows=1,
            )
            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertTrue(report.ok, report.to_dict())
        self.assertEqual(report.accepted_best_count, 1)
        self.assertEqual(report.in_range_count, 5)
        self.assertAlmostEqual(report.closest_valid_rate, 1 / 6)
        self.assertEqual(report.item_level_result["length_error_summary"]["test"]["closest_valid_count"], 1)

    def test_cell_verifier_fails_authorized_closest_valid_when_distribution_gate_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(
                tmp,
                run_mode="full",
                sanity_gate="fail",
                authorize_closest_valid=True,
                closest_valid_test_rows=1,
            )
            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertFalse(report.ok)
        failed = {check["name"] for check in report.checks if not check["ok"]}
        self.assertIn("sanity_full_length_gate", failed)

    def test_cell_verifier_fails_when_any_generated_row_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp, run_mode="full")
            with (run_root / "generation" / "generated_test_clean.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self._write_csv(run_root / "generation" / "generated_test_clean.csv", rows[0].keys(), rows[:-1])
            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertFalse(report.ok)
        failed = {check["name"] for check in report.checks if not check["ok"]}
        self.assertIn("generated_test_count", failed)

    def test_cell_verifier_fails_when_detector_exclusions_occur(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp, run_mode="full")
            with (run_root / "integrity" / "generated_test_flags.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["detector_exclusion_reason"] = "blank_after_parse"
            rows[0]["usable_for_detector"] = "false"
            self._write_csv(run_root / "integrity" / "generated_test_flags.csv", rows[0].keys(), rows)
            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertFalse(report.ok)
        failed = {check["name"] for check in report.checks if not check["ok"]}
        self.assertIn("detector_exclusions:test", failed)

    def test_cell_verifier_fails_when_closest_valid_was_not_authorized(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(
                tmp,
                run_mode="full",
                sanity_gate="pass",
                authorize_closest_valid=False,
                closest_valid_test_rows=1,
            )
            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertFalse(report.ok)
        failed = {check["name"] for check in report.checks if not check["ok"]}
        self.assertIn("accepted_best_final_rows", failed)

    def test_cell_verifier_rejects_failed_llama_v1_smokes(self) -> None:
        matrix_path = INTERIM_CONFIG_DIR / "smoke_matrix_v1.json"
        old_runs = (
            (
                "smoke_english_llama31",
                REPO_ROOT / "unified_pipeline/runs/interim_f1_full_matrix_v1_smoke/interim_f1_smoke_english_llama31_v1",
            ),
            (
                "smoke_nepali_fs2_llama31",
                REPO_ROOT / "unified_pipeline/runs/interim_f1_full_matrix_v1_smoke/interim_f1_smoke_nepali_fs2_llama31_v1",
            ),
        )
        for cell_id, run_root in old_runs:
            with self.subTest(cell_id=cell_id):
                self.assertTrue(run_root.exists())
                report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id=cell_id)
                self.assertFalse(report.ok)

    def test_cell_verifier_fails_missing_char_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp)
            (run_root / "detector" / "tfidf_lr_char" / "predictions.csv").unlink()

            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertFalse(report.ok)
        failed = {check["name"] for check in report.checks if not check["ok"]}
        self.assertIn("detector_predictions:tfidf_lr_char", failed)

    def test_cell_verifier_sees_matrix_cell_id_and_passes_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp, run_mode="full")

            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertTrue(report.ok, report.to_dict())
        checks = {check["name"]: check for check in report.checks}
        self.assertTrue(checks["provenance_matrix_contract"]["ok"])
        self.assertEqual(checks["provenance_matrix_contract"]["actual_cell_id"], "synthetic")

    def test_cell_verifier_fails_wrong_matrix_cell_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp, run_mode="full")
            self._mutate_provenance_matrix_cell_id(run_root, "wrong_cell")

            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertFalse(report.ok)
        checks = {check["name"]: check for check in report.checks}
        self.assertFalse(checks["provenance_matrix_contract"]["ok"])
        self.assertEqual(checks["provenance_matrix_contract"]["actual_cell_id"], "wrong_cell")

    def test_cell_verifier_fails_missing_matrix_cell_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp, run_mode="full")
            self._mutate_provenance_matrix_cell_id(run_root, None)

            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertFalse(report.ok)
        checks = {check["name"]: check for check in report.checks}
        self.assertFalse(checks["provenance_matrix_contract"]["ok"])
        self.assertIsNone(checks["provenance_matrix_contract"]["actual_cell_id"])

    def test_cell_verifier_accepts_final_materialized_mapping_without_attempt_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp, run_mode="full")
            artifacts = ArtifactPaths(run_root)
            artifacts.generation_attempts_lenmatched.unlink()
            self._write_final_materialization_contract(matrix_path, run_root)

            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertTrue(report.ok, report.to_dict())
        checks = {check["name"]: check for check in report.checks}
        self.assertTrue(checks["final_selected_mapping"]["ok"])
        self.assertTrue(checks["provenance_matrix_contract"]["ok"])
        self.assertNotIn("generation_attempt_log", checks)

    def test_cell_verifier_rejects_original_matrix_for_final_materialized_run_without_attempt_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp, run_mode="full")
            ArtifactPaths(run_root).generation_attempts_lenmatched.unlink()

            report = verify_cell(run_root=run_root, matrix_spec_path=matrix_path, cell_id="synthetic")

        self.assertFalse(report.ok)
        failed = {check["name"] for check in report.checks if not check["ok"]}
        self.assertIn("generation_attempt_log", failed)

    def test_final_downstream_validate_only_expands_production_commands_and_checks_mapping_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            final_root = tmp / "final"
            run_root = final_root / "interim_f1_synthetic_final_matrix_v1"
            provenance = run_root / "config" / "final_materialization_provenance.json"
            provenance.parent.mkdir(parents=True)
            provenance.write_text(json.dumps({"selected_mapping_hash": "a" * 64}), encoding="utf-8")
            matrix_path = final_root / "final_matrix_v1.json"
            matrix_path.write_text(
                json.dumps(
                    {
                        "matrix_id": "interim_f1_final_matrix_v1",
                        "run_mode": "full",
                        "common_cli": {"seed": 12345},
                        "cells": [
                            {
                                "cell_id": "synthetic",
                                "run_id": "interim_f1_synthetic_final_matrix_v1",
                                "language": "english",
                                "domain": "hotel_reviews",
                                "human_dataset": "human.csv",
                                "split_manifest": "split.json",
                                "gen_prompt_config": "gen.json",
                                "single_judge_prompt_config": "single.json",
                                "pairwise_judge_prompt_config": "pairwise.json",
                                "generator_backend": "qwen3",
                                "judge_backend": "qwen35",
                                "expected_counts": {},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "unified_pipeline/scripts/run_interim_f1_final_downstream.py"),
                    "--validate-only",
                    "--matrix",
                    str(matrix_path),
                    "--final-root",
                    str(final_root),
                    "--cell-id",
                    "synthetic",
                    "--expected-mapping-hash",
                    "a" * 64,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--start_from integrity", completed.stdout)
        self.assertIn("--stop_after aggregate", completed.stdout)
        self.assertIn("--detector_backend tfidf_lr_word_char", completed.stdout)
        self.assertIn("--skip_single_judge", completed.stdout)
        self.assertIn("--skip_pairwise", completed.stdout)
        self.assertIn("final_matrix_v1.json", completed.stdout)

    def test_final_single_judge_full_validate_only_expands_versioned_judge_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            final_root = tmp / "final"
            run_root = final_root / "interim_f1_synthetic_final_matrix_v1"
            provenance = run_root / "config" / "final_materialization_provenance.json"
            provenance.parent.mkdir(parents=True)
            provenance.write_text(json.dumps({"selected_mapping_hash": "b" * 64}), encoding="utf-8")
            matrix_path = final_root / "final_matrix_v1.json"
            matrix_path.write_text(
                json.dumps(
                    {
                        "matrix_id": "interim_f1_final_matrix_v1",
                        "run_mode": "full",
                        "common_cli": {"seed": 12345, "judge_max_new_tokens": 220},
                        "cells": [
                            {
                                "cell_id": "synthetic",
                                "run_id": "interim_f1_synthetic_final_matrix_v1",
                                "language": "english",
                                "domain": "hotel_reviews",
                                "human_dataset": "human.csv",
                                "split_manifest": "split.json",
                                "gen_prompt_config": "gen.json",
                                "single_judge_prompt_config": "single.json",
                                "pairwise_judge_prompt_config": "pairwise.json",
                                "generator_backend": "qwen3",
                                "judge_backend": "qwen35",
                                "expected_counts": {},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "unified_pipeline/scripts/run_interim_f1_final_single_judge.py"),
                    "--validate-only",
                    "--scope",
                    "full",
                    "--matrix",
                    str(matrix_path),
                    "--final-root",
                    str(final_root),
                    "--cell-id",
                    "synthetic",
                    "--judge-backend",
                    "llama31",
                    "--expected-mapping-hash",
                    "b" * 64,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("single-judge full:", completed.stdout)
        self.assertIn("cell_id=synthetic", completed.stdout)
        self.assertIn("judge_backend=llama31", completed.stdout)
        self.assertIn("run_id=interim_f1_synthetic_llama31_single_judge_full_v2", completed.stdout)
        self.assertIn("is_self_judge=false", completed.stdout)

    def test_final_single_judge_smoke_validate_only_is_limited_to_representative_cells(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            final_root = tmp / "final"
            matrix_path = final_root / "final_matrix_v1.json"
            for cell_id in ("english_qwen3", "nepali_fs2_qwen3"):
                provenance = final_root / f"interim_f1_{cell_id}_final_matrix_v1" / "config" / "final_materialization_provenance.json"
                provenance.parent.mkdir(parents=True)
                provenance.write_text(json.dumps({"selected_mapping_hash": "c" * 64}), encoding="utf-8")
            matrix_path.write_text(
                json.dumps(
                    {
                        "matrix_id": "interim_f1_final_matrix_v1",
                        "run_mode": "full",
                        "common_cli": {"seed": 12345},
                        "cells": [
                            {
                                "cell_id": "english_qwen3",
                                "run_id": "interim_f1_english_qwen3_final_matrix_v1",
                                "language": "english",
                                "domain": "hotel_reviews",
                                "single_judge_prompt_config": "single.json",
                                "generator_backend": "qwen3",
                                "judge_backend": "qwen35",
                            },
                            {
                                "cell_id": "nepali_fs2_qwen3",
                                "run_id": "interim_f1_nepali_fs2_qwen3_final_matrix_v1",
                                "language": "nepali",
                                "domain": "movie_reviews",
                                "single_judge_prompt_config": "single.json",
                                "generator_backend": "qwen3",
                                "judge_backend": "qwen35",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "unified_pipeline/scripts/run_interim_f1_final_single_judge.py"),
                    "--validate-only",
                    "--scope",
                    "smoke",
                    "--matrix",
                    str(matrix_path),
                    "--final-root",
                    str(final_root),
                    "--cell-id",
                    "english_qwen3",
                    "--judge-backend",
                    "qwen3",
                    "--expected-mapping-hash",
                    "c" * 64,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("single-judge smoke:", completed.stdout)
        self.assertIn("cell_id=english_qwen3", completed.stdout)
        self.assertIn("judge_backend=qwen3", completed.stdout)
        self.assertIn("per_label=2", completed.stdout)
        self.assertIn("/WAVE/datasets/oignat_lab/QWEN3", completed.stdout)

    def test_final_single_judge_v2_authorizes_three_judges_and_expected_mappings(self) -> None:
        smoke_script = (REPO_ROOT / "unified_pipeline/scripts/slurm/interim_f1_final_single_judge_smoke_v2_array.sbatch").read_text(encoding="utf-8")
        full_script = (REPO_ROOT / "unified_pipeline/scripts/slurm/interim_f1_final_single_judge_full_v2_array.sbatch").read_text(encoding="utf-8")

        self.assertIn("#SBATCH --array=0-5%3", smoke_script)
        self.assertIn("#SBATCH --array=0-26%3", full_script)
        for judge in ("qwen35", "qwen3", "llama31"):
            self.assertEqual(smoke_script.count(f"JUDGE_BACKEND={judge};"), 2)
            self.assertEqual(full_script.count(f"JUDGE_BACKEND={judge};"), 9)
        self.assertIn("CELL_ID=english_qwen3", smoke_script)
        self.assertIn("CELL_ID=nepali_fs2_qwen3", smoke_script)
        self.assertIn("interim_f1_final_single_judge_smoke_v2", smoke_script)
        self.assertIn("interim_f1_final_single_judge_full_v2", full_script)

    def test_final_single_judge_v1_launchers_are_marked_superseded(self) -> None:
        smoke_v1 = (REPO_ROOT / "unified_pipeline/scripts/slurm/interim_f1_final_single_judge_smoke_v1_array.sbatch").read_text(encoding="utf-8")
        full_v1 = (REPO_ROOT / "unified_pipeline/scripts/slurm/interim_f1_final_single_judge_full_v1_array.sbatch").read_text(encoding="utf-8")

        self.assertIn("Superseded by interim_f1_final_single_judge_smoke_v2_array.sbatch", smoke_v1)
        self.assertIn("Superseded by interim_f1_final_single_judge_full_v2_array.sbatch", full_v1)

    def test_bootstrap_provenance_preserves_matrix_contract_from_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text('{"model_type":"mock"}\n', encoding="utf-8")
            config = self._make_config(tmp)
            matrix_contract = {
                "matrix_id": "synthetic_matrix",
                "cell_id": "synthetic",
                "run_id": config.run_id,
                "run_mode": config.run_mode,
                "expected_counts": {"generated_train": 3},
                "retry_policy": {"length_match_max_attempts": 5},
            }
            resolved = ResolvedLocalModel(
                spec=LocalModelSpec(
                    backend_name="qwen3",
                    default_path=model_path,
                    loader_kind="causal_lm",
                    expected_model_types=("mock",),
                    expected_architecture_markers=("Mock",),
                ),
                model_path=model_path,
                checkpoint=CheckpointMetadata(
                    config_path=model_path / "config.json",
                    model_type="mock",
                    architectures=("MockForCausalLM",),
                    torch_dtype="bfloat16",
                ),
            )

            with (
                patch("unified_baseline.provenance.resolve_local_model", return_value=resolved),
                patch.dict(os.environ, {MATRIX_CONTRACT_ENV: json.dumps(matrix_contract)}),
            ):
                payload = json.loads(
                    build_run_provenance(config=config, cli_command="python run.py", repo_root=tmp)
                )

        self.assertEqual(payload["matrix"], matrix_contract)

    def test_pipeline_failure_records_completion_and_matrix_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, _ = self._write_verifier_fixture(tmp, run_mode="full")
            matrix = self._load_json(matrix_path)
            cell = matrix["cells"][0]
            provenance_path = tmp / "failed_run" / "config" / "provenance.json"
            contract = build_matrix_contract(matrix=matrix, cell=cell)

            upsert_matrix_provenance(
                provenance_path,
                matrix_contract=contract,
                repo_root=tmp,
                run_id="run",
                run_mode="full",
                final_run_outcome="pipeline_failed",
                final_verifier_outcome=None,
                completed=True,
            )
            payload = self._load_json(provenance_path)

        self.assertEqual(payload["final_run_outcome"], "pipeline_failed")
        self.assertIsNone(payload["final_verifier_outcome"])
        self.assertIsNotNone(payload["completed_at_utc"])
        self.assertEqual(payload["matrix"]["cell_id"], "synthetic")

    def test_verifier_failure_record_keeps_initial_matrix_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, _ = self._write_verifier_fixture(tmp, run_mode="full")
            matrix = self._load_json(matrix_path)
            cell = matrix["cells"][0]
            provenance_path = tmp / "run" / "config" / "provenance.json"
            contract = build_matrix_contract(matrix=matrix, cell=cell)
            upsert_matrix_provenance(
                provenance_path,
                matrix_contract=contract,
                repo_root=tmp,
                run_id="run",
                run_mode="full",
                final_run_outcome="pipeline_succeeded",
                final_verifier_outcome=None,
                completed=True,
            )
            initial_matrix = self._load_json(provenance_path)["matrix"]

            upsert_matrix_provenance(
                provenance_path,
                matrix_contract=contract,
                repo_root=tmp,
                run_id="run",
                run_mode="full",
                final_run_outcome="verification_failed",
                final_verifier_outcome="fail",
                completed=True,
            )
            payload = self._load_json(provenance_path)

        self.assertEqual(payload["final_run_outcome"], "verification_failed")
        self.assertEqual(payload["final_verifier_outcome"], "fail")
        self.assertEqual(payload["matrix"], initial_matrix)
        self.assertEqual(payload["matrix"]["cell_id"], "synthetic")

    def test_rerun_verification_does_not_change_scientific_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            matrix_path, run_root = self._write_verifier_fixture(tmp, run_mode="full")
            scientific_paths = self._scientific_artifact_paths(run_root)
            before = {path: self._sha256(path) for path in scientific_paths}

            report = verify_cell(
                run_root=run_root,
                matrix_spec_path=matrix_path,
                cell_id="synthetic",
                json_report_path=run_root / "verification" / "cell_verification.json",
                text_report_path=run_root / "verification" / "cell_verification.txt",
            )
            after = {path: self._sha256(path) for path in scientific_paths}

        self.assertTrue(report.ok, report.to_dict())
        self.assertEqual(after, before)

    def _load_json(self, path: Path) -> dict:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _make_config(self, tmp: Path) -> ResolvedConfig:
        for name in ("human.csv", "split.json", "gen.json", "single.json", "pairwise.json"):
            (tmp / name).write_text("{}\n", encoding="utf-8")
        return ResolvedConfig(
            run_id="test_run",
            language="english",
            domain="hotel_reviews",
            human_dataset=tmp / "human.csv",
            split_manifest=tmp / "split.json",
            gen_prompt_config=tmp / "gen.json",
            single_judge_prompt_config=tmp / "single.json",
            pairwise_judge_prompt_config=tmp / "pairwise.json",
            generator_backend="qwen3",
            judge_backend="qwen3",
            single_judge_backend="qwen3",
            pairwise_judge_backend="qwen3",
            generator_temperature=0.7,
            generator_top_p=0.95,
            generator_max_new_tokens=128,
            judge_temperature=0.0,
            judge_top_p=1.0,
            judge_max_new_tokens=128,
            k_match=3,
            resume=False,
            overwrite=False,
            start_from=None,
            stop_after="aggregate",
            skip_detector=False,
            skip_single_judge=True,
            skip_pairwise=True,
            seed=12345,
            num_workers=1,
            test_retest_fraction=0.2,
            out_root=tmp / "runs",
            run_root=tmp / "runs" / "test_run",
            length_match_mode="word_count",
            length_match_enforcement="resample",
            length_match_max_attempts=5,
            length_match_accept_best_on_failure=False,
            detector_backend="tfidf_lr_word_char",
        )

    def _write_verifier_fixture(
        self,
        tmp: Path,
        *,
        run_mode: str = "smoke",
        sanity_gate: str = "pass",
        authorize_closest_valid: bool = False,
        closest_valid_test_rows: int = 0,
    ) -> tuple[Path, Path]:
        run_root = tmp / "run"
        artifacts = ArtifactPaths(run_root)
        matrix_path = tmp / "matrix.json"
        retry_policy = {
            "length_match_mode": "word_count",
            "length_match_reference_split": "train",
            "length_match_enforcement": "resample",
            "length_match_max_attempts": 5,
            "length_match_accept_best_on_failure": authorize_closest_valid,
            "selection_policy_contract": {
                "allow_closest_valid_out_of_range": authorize_closest_valid,
                "record_all_attempts": True,
            },
            "generated_text_wrapper_policy": "fail",
        }
        matrix_path.write_text(
            json.dumps(
                {
                    "run_mode": run_mode,
                    "matrix_id": "synthetic_matrix",
                    "retry_policy": retry_policy,
                    "cells": [
                        {
                            "cell_id": "synthetic",
                            "run_id": "run",
                            "run_mode": run_mode,
                            "generator_backend": "qwen3",
                            "expected_counts": {
                                "human_train": 3,
                                "human_test": 3,
                                "human_exemplar": 3,
                                "generated_train": 3,
                                "generated_test": 3,
                                "detector_train": 6,
                                "detector_test": 6,
                                "single_input": 6,
                                "pairwise_primary_generated_clusters": 3,
                                "pairwise_primary_logical_comparisons": 9,
                                "pairwise_swapped_physical_rows": 18,
                            },
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        for stage, status in (
            ("load_and_split", "complete"),
            ("generate", "complete"),
            ("integrity", "complete"),
            ("sanity", "complete"),
            ("build_eval_inputs", "complete"),
            ("detector", "complete"),
            ("single_judge", "skipped"),
            ("pairwise", "skipped"),
            ("aggregate", "complete"),
        ):
            path = artifacts.stage_status_path(stage)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(status + "\n", encoding="utf-8")

        self._write_csv(artifacts.train_split, CANONICAL_COLUMNS, [self._canonical(f"htr{i}", "train") for i in range(3)])
        self._write_csv(artifacts.test_split, CANONICAL_COLUMNS, [self._canonical(f"hte{i}", "test") for i in range(3)])
        self._write_csv(
            artifacts.exemplar_split,
            CANONICAL_COLUMNS,
            [self._canonical(f"hex{i}", "exemplar") for i in range(3)],
        )
        generated_train = [self._generated(f"gtr{i}", "train") for i in range(3)]
        generated_test = [self._generated(f"gte{i}", "test") for i in range(3)]
        for index, row in enumerate(generated_train):
            row["metadata_json"] = self._length_metadata(index=index, status="accepted_in_range")
        for index, row in enumerate(generated_test):
            status = "accepted_best_out_of_range" if index < closest_valid_test_rows else "accepted_in_range"
            row["metadata_json"] = self._length_metadata(
                index=index,
                status=status,
                accept_best_on_failure=authorize_closest_valid,
            )
        self._write_csv(artifacts.generated_train_clean, GENERATED_COLUMNS, generated_train)
        self._write_csv(artifacts.generated_test_clean, GENERATED_COLUMNS, generated_test)
        self._write_csv(artifacts.generated_train_flags, GENERATED_COLUMNS + INTEGRITY_FLAG_COLUMNS, [self._flag(row) for row in generated_train])
        self._write_csv(artifacts.generated_test_flags, GENERATED_COLUMNS + INTEGRITY_FLAG_COLUMNS, [self._flag(row) for row in generated_test])
        attempt_rows = [
            self._attempt_row(row["review_id"], split=row["split"], metadata_json=row["metadata_json"])
            for row in generated_train + generated_test
        ]
        self._write_jsonl(artifacts.generation_attempts_lenmatched, attempt_rows)
        detector_train = [self._eval(f"htr{i}", "human", "train") for i in range(3)] + [
            self._eval(f"gtr{i}", "generated", "train") for i in range(3)
        ]
        detector_test = [self._eval(f"hte{i}", "human", "test") for i in range(3)] + [
            self._eval(f"gte{i}", "generated", "test") for i in range(3)
        ]
        self._write_csv(artifacts.detector_train, EVAL_INPUT_REVIEW_COLUMNS, detector_train)
        self._write_csv(artifacts.detector_test, EVAL_INPUT_REVIEW_COLUMNS, detector_test)
        self._write_csv(artifacts.single_judge_test, EVAL_INPUT_REVIEW_COLUMNS, detector_test)
        self._write_csv(artifacts.pairwise_test_pairs, PAIRWISE_EVAL_INPUT_COLUMNS, self._pairwise_rows())
        for backend in ("tfidf_lr_word", "tfidf_lr_char"):
            pred_path = artifacts.detector_dir / backend / "predictions.csv"
            rows = [
                {
                    **row,
                    "label_id": "0" if row["label"] == "human" else "1",
                    "pred_label": row["label"],
                    "pred_label_id": "0" if row["label"] == "human" else "1",
                    "prob_human": "0.9" if row["label"] == "human" else "0.1",
                    "prob_generated": "0.1" if row["label"] == "human" else "0.9",
                }
                for row in detector_test
            ]
            self._write_csv(
                pred_path,
                [
                    "review_id",
                    "text",
                    "label",
                    "label_id",
                    "pred_label",
                    "pred_label_id",
                    "prob_human",
                    "prob_generated",
                    "split",
                    "language",
                    "domain",
                    "sentiment",
                    "source",
                ],
                rows,
            )
            (artifacts.detector_dir / backend / "metrics.yaml").write_text("f1: 1.0\n", encoding="utf-8")
        artifacts.sanity_summary_json.parent.mkdir(parents=True, exist_ok=True)
        artifacts.sanity_summary_json.write_text(
            json.dumps(
                {
                    "status": "complete_non_blocking",
                    "non_blocking": True,
                    "length_gate": sanity_gate,
                    "overall_sanity_gate": sanity_gate,
                    "gates": {
                        "length_gate": sanity_gate,
                        "overall_sanity_gate": sanity_gate,
                        "duplicate_gate": sanity_gate,
                        "repetition_gate": "pass",
                        "tfidf_gate": "pass",
                    },
                }
            ),
            encoding="utf-8",
        )
        self._write_csv(
            artifacts.sanity_word_count_summary,
            [
                "source_type",
                "split",
                "n",
                "accepted_best_out_of_range_count",
                "accepted_best_out_of_range_rate",
                "mean_length_match_distance_to_range",
            ],
            [
                {
                    "source_type": "ai_generated",
                    "split": "train",
                    "n": "3",
                    "accepted_best_out_of_range_count": "0",
                    "accepted_best_out_of_range_rate": "0",
                    "mean_length_match_distance_to_range": "0",
                },
                {
                    "source_type": "ai_generated",
                    "split": "test",
                    "n": "3",
                    "accepted_best_out_of_range_count": str(closest_valid_test_rows),
                    "accepted_best_out_of_range_rate": str(closest_valid_test_rows / 3),
                    "mean_length_match_distance_to_range": "1",
                },
            ],
        )
        self._write_csv(
            artifacts.sanity_word_count_distribution_tests,
            [
                "split",
                "n_real",
                "n_ai",
                "median_word_ratio_ai_vs_real",
                "word_ks_statistic",
                "word_wasserstein_distance",
            ],
            [
                {
                    "split": "test",
                    "n_real": "3",
                    "n_ai": "3",
                    "median_word_ratio_ai_vs_real": "1.0",
                    "word_ks_statistic": "0",
                    "word_wasserstein_distance": "0",
                }
            ],
        )
        artifacts.provenance.parent.mkdir(parents=True, exist_ok=True)
        artifacts.provenance.write_text(
            json.dumps(
                {
                    "git": {},
                    "cli": {},
                    "environment": {},
                    "packages": {},
                    "cuda": {},
                    "model": {},
                    "decoding": {},
                    "random_seeds": {},
                    "retry_policy": retry_policy,
                    "input_split_contract": {},
                    "matrix": {
                        "matrix_id": "synthetic_matrix",
                        "cell_id": "synthetic",
                        "condition": "synthetic",
                        "expected_counts": {
                            "generated_train": 3,
                            "generated_test": 3,
                        },
                        "retry_policy": retry_policy,
                    },
                    "started_at_utc": "2026-07-15T00:00:00+00:00",
                    "completed_at_utc": "2026-07-15T00:01:00+00:00",
                    "final_run_outcome": "verified",
                    "final_verifier_outcome": "pass",
                    "run": {"run_id": "run", "generator_backend": "qwen3", "run_mode": run_mode},
                }
            ),
            encoding="utf-8",
        )
        return matrix_path, run_root

    def _mutate_provenance_matrix_cell_id(self, run_root: Path, value: str | None) -> None:
        path = ArtifactPaths(run_root).provenance
        payload = self._load_json(path)
        if value is None:
            payload["matrix"].pop("cell_id", None)
        else:
            payload["matrix"]["cell_id"] = value
        path.write_text(json.dumps(payload), encoding="utf-8")

    def _write_final_materialization_contract(self, matrix_path: Path, run_root: Path) -> None:
        matrix = self._load_json(matrix_path)
        matrix["matrix_id"] = "interim_f1_final_matrix_v1"
        matrix_path.write_text(json.dumps(matrix), encoding="utf-8")
        (run_root / "generation" / "final_selected_candidate_mapping.json").write_text("[]\n", encoding="utf-8")
        (run_root / "config" / "final_materialization_provenance.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "final_matrix_version": "final_matrix_v1",
                    "final_run_id": "run",
                    "selected_mapping_hash": "b" * 64,
                    "implementation_git_commit": "c" * 40,
                    "candidate_count": 6,
                    "cell_report": {
                        "cell_id": "synthetic",
                        "final_run_id": "run",
                        "target_count": 0,
                    },
                }
            ),
            encoding="utf-8",
        )

    def _scientific_artifact_paths(self, run_root: Path) -> list[Path]:
        artifacts = ArtifactPaths(run_root)
        return [
            artifacts.train_split,
            artifacts.test_split,
            artifacts.exemplar_split,
            artifacts.generated_train_clean,
            artifacts.generated_test_clean,
            artifacts.generated_train_flags,
            artifacts.generated_test_flags,
            artifacts.generation_attempts_lenmatched,
            artifacts.sanity_summary_json,
            artifacts.sanity_word_count_summary,
            artifacts.sanity_word_count_distribution_tests,
            artifacts.detector_train,
            artifacts.detector_test,
            artifacts.single_judge_test,
            artifacts.pairwise_test_pairs,
            artifacts.detector_dir / "tfidf_lr_word" / "predictions.csv",
            artifacts.detector_dir / "tfidf_lr_char" / "predictions.csv",
        ]

    def _sha256(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _canonical(self, review_id: str, split: str) -> dict[str, str]:
        return {
            "review_id": review_id,
            "text": f"{review_id} text",
            "label": "human",
            "split": split,
            "language": "english",
            "domain": "hotel_reviews",
            "sentiment": "POS",
            "source": "human",
            "metadata_json": "",
        }

    def _length_metadata(
        self,
        *,
        index: int,
        status: str,
        accept_best_on_failure: bool = False,
    ) -> str:
        target = 10 + index
        actual = target if status == "accepted_in_range" else target + 4
        return json.dumps(
            {
                "target_word_count": target,
                "target_word_count_min": target - 1,
                "target_word_count_max": target + 1,
                "actual_word_count": actual,
                "length_within_target_range": status == "accepted_in_range",
                "accepted_by_length_match": status == "accepted_in_range",
                "length_match_final_status": status,
                "length_match_distance_to_range": 0 if status == "accepted_in_range" else 3,
                "length_match_accept_best_on_failure": accept_best_on_failure,
            }
        )

    def _attempt_row(self, review_id: str, *, split: str, metadata_json: str) -> dict[str, object]:
        metadata = json.loads(metadata_json)
        return {
            "review_id": review_id,
            "split": split,
            "attempt_number": 1,
            "accepted_final": True,
            "rejection_reason": None
            if metadata["length_match_final_status"] == "accepted_in_range"
            else metadata["length_match_final_status"],
        }

    def _generated(self, review_id: str, split: str) -> dict[str, str]:
        return {
            "review_id": review_id,
            "source_human_review_id": review_id.replace("g", "h"),
            "text": f"{review_id} generated text",
            "label": "generated",
            "split": split,
            "language": "english",
            "domain": "hotel_reviews",
            "sentiment": "POS",
            "source": "qwen3",
            "generator_backend": "qwen3",
            "prompt_name": "prompt",
            "prompt_version": "v1",
            "generation_attempt": "1",
            "raw_output": "{}",
            "parsed_ok": "true",
            "metadata_json": "",
        }

    def _flag(self, row: dict[str, str]) -> dict[str, str]:
        return {
            **row,
            "has_required_fields": "true",
            "is_blank_text": "false",
            "usable": "true",
            "usable_for_detector": "true",
            "detector_exclusion_reason": "",
            "dup_exact_within_split": "false",
            "dup_exact_global": "false",
            "matches_exemplar_exact": "false",
            "matches_human_train_exact": "false",
            "matches_human_test_exact": "false",
            "matches_any_human_exact": "false",
            "language_check_applied": "true",
            "expected_script_present": "true",
            "unexpected_script_present": "false",
            "language_check_pass": "true",
        }

    def _eval(self, review_id: str, label: str, split: str) -> dict[str, str]:
        return {
            "review_id": review_id,
            "text": f"{review_id} text",
            "label": label,
            "split": split,
            "language": "english",
            "domain": "hotel_reviews",
            "sentiment": "POS",
            "source": "human" if label == "human" else "qwen3",
            "metadata_json": "",
            "source_human_review_id": "",
            "generator_backend": "" if label == "human" else "qwen3",
            "prompt_name": "",
            "prompt_version": "",
        }

    def _pairwise_rows(self) -> list[dict[str, str]]:
        rows = []
        for generated_index in range(3):
            for k_index in range(3):
                group = f"primary_gte{generated_index}_hte{k_index}_{k_index}"
                for swap_flag, left_label, right_label in (
                    ("false", "generated", "human"),
                    ("true", "human", "generated"),
                ):
                    rows.append(
                        {
                            "pair_id": f"{group}_{swap_flag}",
                            "comparison_group_id": group,
                            "pair_family": "primary",
                            "swap_flag": swap_flag,
                            "k_index": str(k_index),
                            "anchor_review_id": f"gte{generated_index}",
                            "anchor_label": "generated",
                            "generated_review_id": f"gte{generated_index}",
                            "human_review_id": f"hte{k_index}",
                            "left_review_id": f"gte{generated_index}" if left_label == "generated" else f"hte{k_index}",
                            "right_review_id": f"hte{k_index}" if right_label == "human" else f"gte{generated_index}",
                            "left_text": "left",
                            "right_text": "right",
                            "left_label": left_label,
                            "right_label": right_label,
                            "language": "english",
                            "domain": "hotel_reviews",
                            "sentiment": "POS",
                        }
                    )
        return rows

    def _write_csv(self, path: Path, fieldnames: list[str] | tuple[str, ...], rows: list[dict[str, str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fieldnames})

    def _write_jsonl(self, path: Path, rows: list[dict[str, object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    unittest.main()
