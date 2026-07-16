from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import yaml

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT_CONFIG_PATH = REPO_ROOT / "configs" / "nepali" / "judge" / "judge_single_v3.json"

from unified_baseline.config import ResolvedConfig
from unified_baseline.data.schema import EvalInputReviewRow, write_eval_input_review_csv
from unified_baseline.judges.backend_registry import LocalJudgeBackend, SingleJudgeRequest
from unified_baseline.judges.metrics import (
    compute_expected_calibration_error,
    compute_single_judge_metrics,
)
from unified_baseline.judges.prompt_loader import load_single_judge_prompt
from unified_baseline.judges.single_runner import SINGLE_JUDGE_PREDICTION_COLUMNS, parse_single_judge_output
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext
from unified_baseline.runtime.chat_formatting import render_chat_prompt_with_diagnostics
from unified_baseline.stage_runner import single_judge


class SingleJudgeMilestoneTests(unittest.TestCase):
    def test_single_judge_metrics_compute_expected_values_on_tiny_example(self) -> None:
        metrics = compute_single_judge_metrics(
            true_label_ids=[0, 0, 1, 1],
            prob_generated=[0.1, 0.6, 0.7, 0.9],
            threshold=0.5,
            ece_bin_count=2,
        )

        self.assertEqual(metrics["test_row_count"], 4)
        self.assertEqual(metrics["parse_success_count"], 4)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["precision"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1"], 0.8)
        self.assertAlmostEqual(metrics["auroc"], 1.0)
        self.assertAlmostEqual(metrics["brier_score"], 0.1175)
        self.assertAlmostEqual(metrics["ece"], 0.075)
        self.assertIsNone(metrics["auroc_note"])

    def test_ece_uses_fixed_width_bins_and_ignores_empty_bins(self) -> None:
        ece = compute_expected_calibration_error(
            true_label_ids=[0, 1, 1, 1],
            prob_generated=[0.05, 0.15, 0.85, 0.95],
            bin_count=4,
        )
        self.assertAlmostEqual(ece, 0.25)

    def test_prompt_loader_preserves_observed_single_judge_prompt_format(self) -> None:
        prompt = load_single_judge_prompt(PROMPT_CONFIG_PATH, language="nepali")

        self.assertEqual(prompt.prompt_name, "judge_single_v3")
        self.assertEqual(prompt.prompt_version, "nepali_movie_judge_single_v3")
        self.assertEqual(prompt.output_format, "json")
        self.assertEqual(prompt.probability_field_name, "ai_probability")
        self.assertIsNone(prompt.prediction_field_name)
        self.assertEqual(prompt.confidence_field_name, "confidence")
        self.assertEqual(prompt.rationale_field_name, "rationale")
        self.assertAlmostEqual(prompt.default_threshold, 0.5)

        messages = prompt.render_messages(
            row_values={
                "review_text": "यो फिल्म राम्रो थियो।",
                "language": "nepali",
                "domain": "movie_reviews",
            }
        )
        self.assertEqual([message.role for message in messages], ["system", "user"])
        self.assertIn("ai_probability", messages[1].content)
        self.assertIn("यो फिल्म राम्रो थियो।", messages[1].content)

    def test_single_judge_parser_accepts_clean_json(self) -> None:
        prompt = load_single_judge_prompt(PROMPT_CONFIG_PATH, language="nepali")
        parsed = parse_single_judge_output(
            '{"ai_probability": 0.74, "confidence": 0.81, "rationale": "clear"}',
            prompt=prompt,
        )

        self.assertTrue(parsed.parse_success)
        self.assertAlmostEqual(parsed.prob_generated or 0.0, 0.74)
        self.assertAlmostEqual(parsed.prob_human or 0.0, 0.26)
        self.assertFalse(parsed.thinking_trace_stripped)
        self.assertFalse(parsed.unexpected_thinking_trace)

    def test_single_judge_parser_strips_think_blocks(self) -> None:
        prompt = load_single_judge_prompt(PROMPT_CONFIG_PATH, language="nepali")
        parsed = parse_single_judge_output(
            '<think>hidden</think>\n{"ai_probability": 0.12, "confidence": 0.60, "rationale": "ok"}',
            prompt=prompt,
        )

        self.assertTrue(parsed.parse_success)
        self.assertAlmostEqual(parsed.prob_generated or 0.0, 0.12)
        self.assertTrue(parsed.thinking_trace_stripped)
        self.assertTrue(parsed.unexpected_thinking_trace)
        self.assertIn("unexpected_thinking_trace=true", parsed.debug_note or "")

    def test_single_judge_parser_accepts_explanatory_prefix_before_json(self) -> None:
        prompt = load_single_judge_prompt(PROMPT_CONFIG_PATH, language="nepali")
        parsed = parse_single_judge_output(
            'Returning JSON now.\n{"ai_probability": 0.52, "confidence": 0.71, "rationale": "ok"}',
            prompt=prompt,
        )

        self.assertTrue(parsed.parse_success)
        self.assertAlmostEqual(parsed.prob_generated or 0.0, 0.52)
        self.assertFalse(parsed.thinking_trace_stripped)

    def test_single_judge_parser_rejects_invalid_json(self) -> None:
        prompt = load_single_judge_prompt(PROMPT_CONFIG_PATH, language="nepali")
        parsed = parse_single_judge_output(
            '{"ai_probability": 0.52, "confidence": 0.71,}',
            prompt=prompt,
        )

        self.assertFalse(parsed.parse_success)
        self.assertIsNotNone(parsed.parse_error)

    def test_single_judge_backend_passes_thinking_enabled_to_runtime(self) -> None:
        capture: dict[str, object] = {}

        class FakeRuntime:
            def generate_text(
                self,
                messages,
                *,
                seed,
                temperature,
                top_p,
                max_new_tokens,
                thinking_enabled=False,
                structured_output=False,
                extra_generation_params=None,
                diagnostic_label=None,
            ):
                capture["thinking_enabled"] = thinking_enabled
                capture["structured_output"] = structured_output
                capture["extra_generation_params"] = dict(extra_generation_params or {})
                capture["diagnostic_label"] = diagnostic_label
                return '{"ai_probability": 0.5, "confidence": 0.5, "rationale": "ok"}'

        fake_resolved_model = SimpleNamespace(spec=SimpleNamespace(backend_name="qwen3"), model_path=Path("/tmp"))
        backend = LocalJudgeBackend(resolved_model=fake_resolved_model, device_preference=None)
        prompt = load_single_judge_prompt(PROMPT_CONFIG_PATH, language="nepali")
        request = SingleJudgeRequest(
            prompt=prompt,
            messages=(SimpleNamespace(role="user", content="Judge this review."),),
            row=self._eval_row(
                "r1",
                "A grounded human review with concrete details.",
                "human",
            ),
            judge_backend="qwen3",
            seed=123,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=64,
            thinking_enabled=False,
            structured_output=True,
        )

        with patch("unified_baseline.judges.backend_registry.get_local_chat_runtime", return_value=FakeRuntime()):
            backend.judge(request)

        self.assertFalse(capture["thinking_enabled"])
        self.assertTrue(capture["structured_output"])
        self.assertEqual(capture["diagnostic_label"], "single_judge")

    def test_render_chat_prompt_passes_enable_thinking_false_via_variadic_kwargs(self) -> None:
        capture: dict[str, object] = {}

        class FakeTokenizer:
            def apply_chat_template(
                self,
                chat_messages,
                tokenize=False,
                add_generation_prompt=True,
                **kwargs,
            ):
                capture["tokenize"] = tokenize
                capture["add_generation_prompt"] = add_generation_prompt
                capture["kwargs"] = dict(kwargs)
                return "<|assistant|><think></think>"

        result = render_chat_prompt_with_diagnostics(
            FakeTokenizer(),
            [{"role": "user", "content": "Return JSON only."}],
            thinking_enabled=False,
        )

        self.assertEqual(capture["kwargs"], {"enable_thinking": False})
        self.assertTrue(result.enable_thinking_supported)
        self.assertTrue(result.enable_thinking_support_via_variadic_kwargs)
        self.assertTrue(result.enable_thinking_false_used)
        self.assertTrue(result.prompt_contains_think)

    def test_single_judge_stage_writes_predictions_metrics_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            prompt_path = tmp / "single_prompt.json"
            prompt_path.write_text(
                json.dumps(
                    {
                        "prompt_version": "fixture_single_judge_v1",
                        "system_prompt": (
                            "Return VALID JSON ONLY. Estimate ai_probability from the review text."
                        ),
                        "user_prompt_template": (
                            "Review text:\n\"\"\"\n{review_text}\n\"\"\"\n\n"
                            "Output JSON with exactly these keys:\n"
                            "{\n"
                            '  "ai_probability": number from 0 to 1,\n'
                            '  "confidence": number from 0 to 1,\n'
                            '  "rationale": string\n'
                            "}\n"
                        ),
                        "generation_params": {
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "max_new_tokens": 128,
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            context = self._make_context(tmp, run_id="single_judge_stage_smoke", prompt_path=prompt_path)
            write_eval_input_review_csv(
                context.artifacts.single_judge_test,
                (
                    self._eval_row(
                        "test_human",
                        "A grounded review with concrete details from the screening.",
                        "human",
                    ),
                    self._eval_row(
                        "test_generated",
                        "A lively movie review for the test split in nepali. "
                        "It carries a positive tone and is tied to source human review h1. "
                        "Selected exemplars: ex1, ex2.",
                        "generated",
                    ),
                ),
            )

            single_judge(context)

            self.assertTrue(context.artifacts.single_judge_predictions.exists())
            self.assertTrue(context.artifacts.single_judge_metrics.exists())
            self.assertTrue((context.artifacts.single_judge_dir / "checkpoint.json").exists())
            self.assertEqual(context.stage_status("single_judge"), "complete")

            with context.artifacts.single_judge_predictions.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                self.assertEqual(tuple(reader.fieldnames or ()), SINGLE_JUDGE_PREDICTION_COLUMNS)

            self.assertEqual([row["review_id"] for row in rows], ["test_human", "test_generated"])
            self.assertTrue(all(row["parse_success"] == "true" for row in rows))
            self.assertTrue(all(row["attempt_count"] == "1" for row in rows))
            for row in rows:
                probability = float(row["prob_generated"])
                self.assertGreaterEqual(probability, 0.0)
                self.assertLessEqual(probability, 1.0)

            with context.artifacts.single_judge_metrics.open("r", encoding="utf-8") as handle:
                metrics = yaml.safe_load(handle)
            self.assertEqual(metrics["test_row_count"], 2)
            self.assertEqual(metrics["parse_success_count"], 2)
            self.assertEqual(metrics["parse_success_rate"], 1.0)
            self.assertFalse(metrics["thinking_enabled"])
            self.assertEqual(metrics["thinking_trace_stripped_count"], 0)
            self.assertEqual(metrics["unexpected_thinking_trace_count"], 0)
            self.assertIn("auroc", metrics)

            checkpoint = json.loads((context.artifacts.single_judge_dir / "checkpoint.json").read_text(encoding="utf-8"))
            self.assertTrue(checkpoint["complete"])
            self.assertEqual(checkpoint["prediction_count"], 2)
            self.assertEqual(checkpoint["missing_count"], 0)
            self.assertIn("ece", metrics)
            self.assertIn("brier_score", metrics)

    def _make_context(self, tmp: Path, *, run_id: str, prompt_path: Path) -> RunContext:
        gen_prompt = tmp / "gen.json"
        pairwise_prompt = tmp / "pairwise.json"
        human_dataset = tmp / "human.csv"
        split_manifest = tmp / "splits.json"
        gen_prompt.write_text("{}", encoding="utf-8")
        pairwise_prompt.write_text("{}", encoding="utf-8")
        human_dataset.write_text("review_id,text,language,domain,sentiment,source\n", encoding="utf-8")
        split_manifest.write_text(json.dumps({"exemplar": [], "train": [], "test": []}) + "\n", encoding="utf-8")

        config = ResolvedConfig(
            run_id=run_id,
            language="nepali",
            domain="movie_reviews",
            human_dataset=human_dataset,
            split_manifest=split_manifest,
            gen_prompt_config=gen_prompt,
            single_judge_prompt_config=prompt_path,
            pairwise_judge_prompt_config=pairwise_prompt,
            generator_backend="mock_generator",
            judge_backend="mock_judge",
            single_judge_backend="mock_judge",
            pairwise_judge_backend="mock_judge",
            generator_temperature=0.7,
            generator_top_p=0.95,
            generator_max_new_tokens=64,
            judge_temperature=0.0,
            judge_top_p=1.0,
            judge_max_new_tokens=64,
            k_match=2,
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
            run_root=tmp / "runs" / run_id,
        )
        context = RunContext(config=config, logger=configure_logging())
        context.write_bootstrap_files("python smoke")
        return context

    def _eval_row(self, review_id: str, text: str, label: str) -> EvalInputReviewRow:
        return EvalInputReviewRow(
            review_id=review_id,
            text=text,
            label=label,
            split="test",
            language="nepali",
            domain="movie_reviews",
            sentiment="POS",
            source="human" if label == "human" else "mock_generator",
            metadata_json=None,
            source_human_review_id=None if label == "human" else "h1",
            generator_backend=None if label == "human" else "mock_generator",
            prompt_name=None if label == "human" else "fs5_nepali_v2",
            prompt_version=None if label == "human" else "nepali_movie_fs5_v2",
        )


if __name__ == "__main__":
    unittest.main()
