from __future__ import annotations

import importlib.util
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
REPO_ROOT = Path(__file__).resolve().parents[2]

from unified_baseline.cli import build_parser
from unified_baseline.config import ResolvedConfig
from unified_baseline.run_context import RunContext
from unified_baseline.runtime.local_generation import LocalChatModelRuntime, unload_all_local_chat_runtimes
from unified_baseline.runtime.runtime_lifecycle import (
    MIXED_BACKEND_MODE_IN_PROCESS,
    MIXED_BACKEND_MODE_STAGED_SUBPROCESS,
    LocalRuntimeIdentity,
)
from unified_baseline import stage_runner


class RuntimeLifecycleTests(unittest.TestCase):
    def tearDown(self) -> None:
        unload_all_local_chat_runtimes()

    def test_runtime_unload_is_safe_when_model_is_not_loaded(self) -> None:
        runtime = LocalChatModelRuntime(
            resolved_model=SimpleNamespace(
                spec=SimpleNamespace(backend_name="qwen3"),
                model_path=Path("/tmp/qwen3"),
            )
        )

        self.assertFalse(runtime.unload())
        self.assertFalse(runtime.unload())
        self.assertEqual(unload_all_local_chat_runtimes(), 0)

    def test_finalize_runtime_after_generate_unloads_when_next_backend_differs(self) -> None:
        context = RunContext(
            config=self._make_config(generator_backend="qwen3", judge_backend="qwen35"),
            logger=logging.getLogger("runtime_lifecycle_test"),
        )
        expected_next_identity = LocalRuntimeIdentity(
            backend_name="qwen35",
            model_path=Path("/WAVE/datasets/oignat_lab/QWEN3.5_9B"),
            device_preference="cuda",
        )

        with patch.object(stage_runner, "unload_loaded_local_runtimes", return_value=tuple()) as mock_unload:
            stage_runner._finalize_runtime_after_stage(
                context,
                stage_runner.STAGE_ORDER.index("generate"),
                stop_index=None,
            )

        mock_unload.assert_called_once_with(keep_identity=expected_next_identity)

    def test_auto_mode_resolves_same_and_mixed_backend_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            same_config = self._parse_config(tmp, generator_backend="qwen3", judge_backend="qwen3")
            mixed_config = self._parse_config(tmp, generator_backend="qwen3", judge_backend="qwen35")

        self.assertEqual(same_config.backend_topology, "same")
        self.assertEqual(same_config.resolved_mixed_backend_mode, MIXED_BACKEND_MODE_IN_PROCESS)
        self.assertEqual(mixed_config.backend_topology, "mixed")
        self.assertEqual(
            mixed_config.resolved_mixed_backend_mode,
            MIXED_BACKEND_MODE_STAGED_SUBPROCESS,
        )

    def test_staged_subprocess_command_builder_splits_at_build_eval_inputs(self) -> None:
        module = self._load_primary_script_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            args = build_parser().parse_args(
                self._base_cli_args(
                    tmp,
                    generator_backend="qwen3",
                    judge_backend="qwen35",
                )
            )

            first_command, second_command = module.build_staged_subprocess_commands(args)

        self.assertEqual(first_command[:2], [sys.executable, str(module.SCRIPT_PATH)])
        self.assertIn("--stop_after", first_command)
        self.assertIn("build_eval_inputs", first_command)
        self.assertIn("--mixed_backend_mode", first_command)
        self.assertIn("in_process", first_command)

        self.assertEqual(second_command[:2], [sys.executable, str(module.SCRIPT_PATH)])
        self.assertIn("--resume", second_command)
        self.assertIn("--mixed_backend_mode", second_command)
        self.assertIn("in_process", second_command)
        self.assertNotIn("--overwrite", second_command)
        self.assertNotIn("build_eval_inputs", second_command)

    def _parse_config(self, tmp: Path, *, generator_backend: str, judge_backend: str) -> ResolvedConfig:
        args = build_parser().parse_args(
            self._base_cli_args(
                tmp,
                generator_backend=generator_backend,
                judge_backend=judge_backend,
            )
        )
        return ResolvedConfig.from_namespace(args)

    def _base_cli_args(
        self,
        tmp: Path,
        *,
        generator_backend: str,
        judge_backend: str,
    ) -> list[str]:
        human_dataset = tmp / "human.csv"
        split_manifest = tmp / "splits.json"
        gen_prompt = tmp / "gen.json"
        single_prompt = tmp / "single.json"
        pairwise_prompt = tmp / "pairwise.json"

        human_dataset.write_text("review_id,text,language,domain,sentiment,source\n", encoding="utf-8")
        split_manifest.write_text('{"exemplar": [], "train": [], "test": []}\n', encoding="utf-8")
        gen_prompt.write_text("{}\n", encoding="utf-8")
        single_prompt.write_text("{}\n", encoding="utf-8")
        pairwise_prompt.write_text("{}\n", encoding="utf-8")

        return [
            "--run_id",
            "cli_smoke",
            "--language",
            "nepali",
            "--domain",
            "movie_reviews",
            "--human_dataset",
            str(human_dataset),
            "--split_manifest",
            str(split_manifest),
            "--gen_prompt_config",
            str(gen_prompt),
            "--single_judge_prompt_config",
            str(single_prompt),
            "--pairwise_judge_prompt_config",
            str(pairwise_prompt),
            "--generator_backend",
            generator_backend,
            "--judge_backend",
            judge_backend,
            "--backend_device",
            "cuda",
            "--out_root",
            str(tmp / "runs"),
            "--mixed_backend_mode",
            "auto",
        ]

    def _load_primary_script_module(self):
        primary_script_path = REPO_ROOT / "unified_pipeline" / "scripts" / "run_unified_primary.py"
        spec = importlib.util.spec_from_file_location(
            "unified_baseline_run_unified_primary",
            primary_script_path,
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _make_config(self, *, generator_backend: str, judge_backend: str) -> ResolvedConfig:
        tmp = Path("/tmp/runtime_lifecycle_test")
        return ResolvedConfig(
            run_id="runtime_lifecycle",
            language="nepali",
            domain="movie_reviews",
            human_dataset=tmp / "human.csv",
            split_manifest=tmp / "splits.json",
            gen_prompt_config=tmp / "gen.json",
            single_judge_prompt_config=tmp / "single.json",
            pairwise_judge_prompt_config=tmp / "pairwise.json",
            generator_backend=generator_backend,
            judge_backend=judge_backend,
            single_judge_backend=judge_backend,
            pairwise_judge_backend=judge_backend,
            generator_temperature=0.7,
            generator_top_p=0.95,
            generator_max_new_tokens=64,
            judge_temperature=0.0,
            judge_top_p=1.0,
            judge_max_new_tokens=64,
            k_match=1,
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
            run_root=tmp / "runs" / "runtime_lifecycle",
            backend_device="cuda",
        )


if __name__ == "__main__":
    unittest.main()
