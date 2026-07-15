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
PAIRWISE_PROMPT_CONFIG_PATH = REPO_ROOT / "configs" / "nepali" / "judge" / "judge_pairwise_llama_v2_tie.json"

from unified_baseline.config import ResolvedConfig
from unified_baseline.data.schema import PairwiseEvalInputRow, write_pairwise_eval_input_csv
from unified_baseline.judges.backend_registry import LocalJudgeBackend, PairwiseJudgeRequest
from unified_baseline.judges.metrics import compute_pairwise_h
from unified_baseline.judges.pairwise_aggregate import (
    PAIRWISE_NORMALIZED_DECISION_COLUMNS,
    PAIRWISE_RAW_DECISION_COLUMNS,
    PairwiseRawDecisionRow,
    aggregate_pairwise_decisions,
)
from unified_baseline.judges.prompt_loader import load_pairwise_judge_prompt
from unified_baseline.judges.pairwise_runner import parse_pairwise_output
from unified_baseline.judges.reliability import (
    build_pairwise_reliability_summary,
    select_test_retest_comparison_group_ids,
)
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext
from unified_baseline.stage_runner import pairwise


class PairwiseMilestoneTests(unittest.TestCase):
    def test_pairwise_decision_normalization_maps_a_b_tie_to_final_outcomes(self) -> None:
        raw_rows = (
            self._raw_decision("cg_generated", "cg_generated::swap0", False, "A"),
            self._raw_decision("cg_generated", "cg_generated::swap1", True, "B"),
            self._raw_decision("cg_human", "cg_human::swap0", False, "B"),
            self._raw_decision("cg_human", "cg_human::swap1", True, "A"),
            self._raw_decision("cg_tie", "cg_tie::swap0", False, "TIE"),
            self._raw_decision("cg_tie", "cg_tie::swap1", True, "TIE"),
        )

        normalized_rows = aggregate_pairwise_decisions(raw_rows)
        outcomes = {row.comparison_group_id: row.normalized_outcome for row in normalized_rows}

        self.assertEqual(outcomes["cg_generated"], "generated_win")
        self.assertEqual(outcomes["cg_human"], "human_win")
        self.assertEqual(outcomes["cg_tie"], "tie")

    def test_pairwise_h_uses_w_plus_half_t(self) -> None:
        self.assertAlmostEqual(compute_pairwise_h(0.25, 0.50), 0.50)
        self.assertIsNone(compute_pairwise_h(None, 0.50))

    def test_swap_consistency_summary_counts_consistent_and_inconsistent_groups(self) -> None:
        normalized_rows = aggregate_pairwise_decisions(
            (
                self._raw_decision("cg_consistent", "cg_consistent::swap0", False, "A"),
                self._raw_decision("cg_consistent", "cg_consistent::swap1", True, "B"),
                self._raw_decision("cg_inconsistent", "cg_inconsistent::swap0", False, "A"),
                self._raw_decision("cg_inconsistent", "cg_inconsistent::swap1", True, "A"),
            )
        )

        reliability = build_pairwise_reliability_summary(
            raw_rows=tuple(),
            normalized_rows=normalized_rows,
            selected_test_retest_group_ids=tuple(),
            requested_test_retest_fraction=0.2,
        )
        swap_summary = reliability["swap_consistency_primary"]

        self.assertEqual(swap_summary["logical_comparison_count"], 2)
        self.assertEqual(swap_summary["eligible_logical_comparison_count"], 2)
        self.assertEqual(swap_summary["consistent_logical_comparison_count"], 1)
        self.assertEqual(swap_summary["inconsistent_logical_comparison_count"], 1)
        self.assertAlmostEqual(swap_summary["swap_consistency_rate"], 0.5)

    def test_test_retest_subset_selection_is_deterministic(self) -> None:
        primary_rows = []
        for index in range(6):
            comparison_group_id = f"primary::g{index}::h{index}::k0"
            primary_rows.extend(
                (
                    self._pairwise_input_row(comparison_group_id, swap_flag=False, pair_id=f"{comparison_group_id}::swap0"),
                    self._pairwise_input_row(comparison_group_id, swap_flag=True, pair_id=f"{comparison_group_id}::swap1"),
                )
            )

        first = select_test_retest_comparison_group_ids(primary_rows, global_seed=123, fraction=0.34)
        second = select_test_retest_comparison_group_ids(tuple(reversed(primary_rows)), global_seed=123, fraction=0.34)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)

    def test_pairwise_prompt_loader_preserves_observed_prompt_format(self) -> None:
        prompt = load_pairwise_judge_prompt(PAIRWISE_PROMPT_CONFIG_PATH, language="nepali")

        self.assertEqual(prompt.prompt_name, "judge_pairwise_llama_v2_tie")
        self.assertEqual(prompt.prompt_version, "nepali_movie_judge_pairwise_llama_v2_tie")
        self.assertEqual(prompt.decision_field_name, "more_human")
        self.assertEqual(prompt.decision_a_token, "A")
        self.assertEqual(prompt.decision_b_token, "B")
        self.assertEqual(prompt.decision_tie_token, "TIE")
        self.assertEqual(prompt.ai_probability_a_field_name, "ai_probability_A")
        self.assertEqual(prompt.ai_probability_b_field_name, "ai_probability_B")
        self.assertEqual(prompt.confidence_field_name, "confidence")
        self.assertEqual(prompt.rationale_field_name, "rationale")

        messages = prompt.render_messages(
            row_values={
                "review_a": "पहिलो समीक्षा",
                "review_b": "दोस्रो समीक्षा",
            }
        )
        self.assertEqual([message.role for message in messages], ["system", "user"])
        self.assertIn("more_human", messages[1].content)
        self.assertIn("पहिलो समीक्षा", messages[1].content)
        self.assertIn("दोस्रो समीक्षा", messages[1].content)

    def test_pairwise_parser_accepts_clean_json(self) -> None:
        prompt = load_pairwise_judge_prompt(PAIRWISE_PROMPT_CONFIG_PATH, language="nepali")
        parsed = parse_pairwise_output(
            '{"more_human": "A", "ai_probability_A": 0.25, "ai_probability_B": 0.80, "confidence": 0.71, "rationale": "ok"}',
            prompt=prompt,
        )

        self.assertTrue(parsed.parse_success)
        self.assertEqual(parsed.decision_raw, "A")
        self.assertAlmostEqual(parsed.ai_probability_a or 0.0, 0.25)
        self.assertAlmostEqual(parsed.ai_probability_b or 0.0, 0.80)
        self.assertFalse(parsed.thinking_trace_stripped)
        self.assertFalse(parsed.unexpected_thinking_trace)

    def test_pairwise_parser_strips_think_blocks(self) -> None:
        prompt = load_pairwise_judge_prompt(PAIRWISE_PROMPT_CONFIG_PATH, language="nepali")
        parsed = parse_pairwise_output(
            '<think>hidden</think>\n{"more_human": "B", "confidence": 0.61, "rationale": "ok"}',
            prompt=prompt,
        )

        self.assertTrue(parsed.parse_success)
        self.assertEqual(parsed.decision_raw, "B")
        self.assertTrue(parsed.thinking_trace_stripped)
        self.assertTrue(parsed.unexpected_thinking_trace)
        self.assertIn("unexpected_thinking_trace=true", parsed.debug_note or "")

    def test_pairwise_parser_accepts_explanatory_prefix_before_json(self) -> None:
        prompt = load_pairwise_judge_prompt(PAIRWISE_PROMPT_CONFIG_PATH, language="nepali")
        parsed = parse_pairwise_output(
            'Returning JSON.\n{"more_human": "TIE", "confidence": 0.55, "rationale": "close"}',
            prompt=prompt,
        )

        self.assertTrue(parsed.parse_success)
        self.assertEqual(parsed.decision_raw, "TIE")
        self.assertFalse(parsed.thinking_trace_stripped)

    def test_pairwise_parser_rejects_invalid_json(self) -> None:
        prompt = load_pairwise_judge_prompt(PAIRWISE_PROMPT_CONFIG_PATH, language="nepali")
        parsed = parse_pairwise_output(
            '{"more_human": "A", "confidence": 0.80,}',
            prompt=prompt,
        )

        self.assertFalse(parsed.parse_success)
        self.assertIsNotNone(parsed.parse_error)

    def test_pairwise_backend_passes_thinking_enabled_to_runtime(self) -> None:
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
            ):
                capture["thinking_enabled"] = thinking_enabled
                capture["structured_output"] = structured_output
                capture["extra_generation_params"] = dict(extra_generation_params or {})
                return '{"more_human": "A", "confidence": 0.5, "rationale": "ok"}'

        fake_resolved_model = SimpleNamespace(spec=SimpleNamespace(backend_name="qwen3"), model_path=Path("/tmp"))
        backend = LocalJudgeBackend(resolved_model=fake_resolved_model, device_preference=None)
        prompt = load_pairwise_judge_prompt(PAIRWISE_PROMPT_CONFIG_PATH, language="nepali")
        request = PairwiseJudgeRequest(
            prompt=prompt,
            messages=(SimpleNamespace(role="user", content="Compare these reviews."),),
            row=self._pairwise_input_row(
                "primary::g1::h1::k0",
                pair_id="primary::g1::h1::k0::swap0",
                swap_flag=False,
                generated_review_id="g1",
                human_review_id="h1",
            ),
            judge_backend="qwen3",
            seed=123,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=64,
            evaluation_pass="initial",
            thinking_enabled=False,
            structured_output=True,
        )

        with patch("unified_baseline.judges.backend_registry.get_local_chat_runtime", return_value=FakeRuntime()):
            backend.judge_pairwise(request)

        self.assertFalse(capture["thinking_enabled"])
        self.assertTrue(capture["structured_output"])

    def test_pairwise_stage_writes_all_artifacts_and_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            prompt_path = tmp / "pairwise_prompt.json"
            prompt_path.write_text(
                json.dumps(
                    {
                        "prompt_version": "fixture_pairwise_v1",
                        "system_prompt": "Return VALID JSON ONLY. Decide which review is more human-written.",
                        "user_prompt_template": (
                            "Review A:\n\"\"\"\n{review_a}\n\"\"\"\n\n"
                            "Review B:\n\"\"\"\n{review_b}\n\"\"\"\n\n"
                            "Output JSON with exactly these keys:\n"
                            "{\n"
                            '  "more_human": "A" or "B" or "TIE",\n'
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

            context = self._make_context(tmp, run_id="pairwise_stage_smoke", prompt_path=prompt_path)
            write_pairwise_eval_input_csv(
                context.artifacts.pairwise_test_pairs,
                (
                    self._pairwise_input_row(
                        "primary::g1::h1::k0",
                        pair_id="primary::g1::h1::k0::swap0",
                        swap_flag=False,
                        generated_review_id="g1",
                        human_review_id="h1",
                        left_review_id="g1",
                        right_review_id="h1",
                        left_text="A lively movie review for the test split in nepali. Selected exemplars: ex1, ex2.",
                        right_text="A grounded screening review with concrete details and lived experience.",
                        left_label="generated",
                        right_label="human",
                    ),
                    self._pairwise_input_row(
                        "primary::g1::h1::k0",
                        pair_id="primary::g1::h1::k0::swap1",
                        swap_flag=True,
                        generated_review_id="g1",
                        human_review_id="h1",
                        left_review_id="h1",
                        right_review_id="g1",
                        left_text="A grounded screening review with concrete details and lived experience.",
                        right_text="A lively movie review for the test split in nepali. Selected exemplars: ex1, ex2.",
                        left_label="human",
                        right_label="generated",
                    ),
                ),
            )
            write_pairwise_eval_input_csv(
                context.artifacts.pairwise_control_real_vs_real,
                (
                    self._pairwise_input_row(
                        "control_real_vs_real::h1::h2::k0",
                        pair_id="control_real_vs_real::h1::h2::k0::swap0",
                        pair_family="control_real_vs_real",
                        swap_flag=False,
                        generated_review_id="h1",
                        human_review_id="h2",
                        left_review_id="h1",
                        right_review_id="h2",
                        left_text="A grounded human review with concrete examples.",
                        right_text="Another grounded human review with a personal reaction.",
                        left_label="human",
                        right_label="human",
                    ),
                    self._pairwise_input_row(
                        "control_real_vs_real::h1::h2::k0",
                        pair_id="control_real_vs_real::h1::h2::k0::swap1",
                        pair_family="control_real_vs_real",
                        swap_flag=True,
                        generated_review_id="h1",
                        human_review_id="h2",
                        left_review_id="h2",
                        right_review_id="h1",
                        left_text="Another grounded human review with a personal reaction.",
                        right_text="A grounded human review with concrete examples.",
                        left_label="human",
                        right_label="human",
                    ),
                ),
            )
            write_pairwise_eval_input_csv(
                context.artifacts.pairwise_control_generated_vs_generated,
                (
                    self._pairwise_input_row(
                        "control_generated_vs_generated::g2::g3::k0",
                        pair_id="control_generated_vs_generated::g2::g3::k0::swap0",
                        pair_family="control_generated_vs_generated",
                        swap_flag=False,
                        generated_review_id="g2",
                        human_review_id="g3",
                        left_review_id="g2",
                        right_review_id="g3",
                        left_text="A warm movie review for the test split in nepali. Selected exemplars: ex3, ex4.",
                        right_text="A measured movie review for the test split in nepali. Selected exemplars: ex5, ex6.",
                        left_label="generated",
                        right_label="generated",
                    ),
                    self._pairwise_input_row(
                        "control_generated_vs_generated::g2::g3::k0",
                        pair_id="control_generated_vs_generated::g2::g3::k0::swap1",
                        pair_family="control_generated_vs_generated",
                        swap_flag=True,
                        generated_review_id="g2",
                        human_review_id="g3",
                        left_review_id="g3",
                        right_review_id="g2",
                        left_text="A measured movie review for the test split in nepali. Selected exemplars: ex5, ex6.",
                        right_text="A warm movie review for the test split in nepali. Selected exemplars: ex3, ex4.",
                        left_label="generated",
                        right_label="generated",
                    ),
                ),
            )

            pairwise(context)

            self.assertTrue(context.artifacts.pairwise_raw_decisions.exists())
            self.assertTrue(context.artifacts.pairwise_normalized_decisions.exists())
            self.assertTrue(context.artifacts.pairwise_primary_metrics.exists())
            self.assertTrue(context.artifacts.pairwise_reliability.exists())
            self.assertTrue(context.artifacts.pairwise_control_metrics.exists())
            self.assertEqual(context.stage_status("pairwise"), "complete")

            with context.artifacts.pairwise_raw_decisions.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                raw_rows = list(reader)
                self.assertEqual(tuple(reader.fieldnames or ()), PAIRWISE_RAW_DECISION_COLUMNS)
            with context.artifacts.pairwise_normalized_decisions.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                normalized_rows = list(reader)
                self.assertEqual(tuple(reader.fieldnames or ()), PAIRWISE_NORMALIZED_DECISION_COLUMNS)

            self.assertTrue(raw_rows)
            self.assertTrue(normalized_rows)
            self.assertIn("initial", {row["evaluation_pass"] for row in raw_rows})
            self.assertIn("retest", {row["evaluation_pass"] for row in raw_rows})
            self.assertTrue(all(row["parse_success"] == "true" for row in raw_rows))

            primary_metrics = yaml.safe_load(context.artifacts.pairwise_primary_metrics.read_text(encoding="utf-8"))
            reliability = yaml.safe_load(context.artifacts.pairwise_reliability.read_text(encoding="utf-8"))
            control_metrics = yaml.safe_load(context.artifacts.pairwise_control_metrics.read_text(encoding="utf-8"))

            self.assertIn("W", primary_metrics)
            self.assertIn("T", primary_metrics)
            self.assertIn("H", primary_metrics)
            self.assertIn("swap_consistency_primary", reliability)
            self.assertIn("position_bias", reliability)
            self.assertIn("test_retest", reliability)
            self.assertIn("tie_rate_reporting", reliability)
            self.assertIn("cluster_aware_primary", reliability)
            self.assertFalse(reliability["thinking_enabled"])
            self.assertEqual(reliability["thinking_trace_stripped_count"], 0)
            self.assertEqual(reliability["unexpected_thinking_trace_count"], 0)
            self.assertIn("control_real_vs_real", control_metrics)
            self.assertIn("control_generated_vs_generated", control_metrics)

    def _make_context(self, tmp: Path, *, run_id: str, prompt_path: Path) -> RunContext:
        gen_prompt = tmp / "gen.json"
        single_prompt = tmp / "single.json"
        human_dataset = tmp / "human.csv"
        split_manifest = tmp / "splits.json"
        gen_prompt.write_text("{}", encoding="utf-8")
        single_prompt.write_text("{}", encoding="utf-8")
        human_dataset.write_text("review_id,text,language,domain,sentiment,source\n", encoding="utf-8")
        split_manifest.write_text(json.dumps({"exemplar": [], "train": [], "test": []}) + "\n", encoding="utf-8")

        config = ResolvedConfig(
            run_id=run_id,
            language="nepali",
            domain="movie_reviews",
            human_dataset=human_dataset,
            split_manifest=split_manifest,
            gen_prompt_config=gen_prompt,
            single_judge_prompt_config=single_prompt,
            pairwise_judge_prompt_config=prompt_path,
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

    def _pairwise_input_row(
        self,
        comparison_group_id: str,
        *,
        pair_id: str | None = None,
        pair_family: str = "primary",
        swap_flag: bool,
        generated_review_id: str = "g1",
        human_review_id: str = "h1",
        left_review_id: str = "g1",
        right_review_id: str = "h1",
        left_text: str = "Left review",
        right_text: str = "Right review",
        left_label: str = "generated",
        right_label: str = "human",
    ) -> PairwiseEvalInputRow:
        return PairwiseEvalInputRow(
            pair_id=pair_id or f"{comparison_group_id}::{'swap1' if swap_flag else 'swap0'}",
            comparison_group_id=comparison_group_id,
            pair_family=pair_family,
            swap_flag=swap_flag,
            k_index=0,
            anchor_review_id=generated_review_id,
            anchor_label=left_label if not swap_flag else right_label,
            generated_review_id=generated_review_id,
            human_review_id=human_review_id,
            left_review_id=left_review_id,
            right_review_id=right_review_id,
            left_text=left_text,
            right_text=right_text,
            left_label=left_label,
            right_label=right_label,
            language="nepali",
            domain="movie_reviews",
            sentiment="POS",
        )

    def _raw_decision(self, comparison_group_id: str, pair_id: str, swap_flag: bool, decision_raw: str) -> PairwiseRawDecisionRow:
        decision_row_side = {
            "A": "left",
            "B": "right",
            "TIE": "tie",
        }[decision_raw]
        left_review_id = "gen" if not swap_flag else "hum"
        right_review_id = "hum" if not swap_flag else "gen"
        decision_target_review_id = (
            left_review_id if decision_row_side == "left" else right_review_id if decision_row_side == "right" else None
        )
        return PairwiseRawDecisionRow(
            pair_id=pair_id,
            comparison_group_id=comparison_group_id,
            pair_family="primary",
            evaluation_pass="initial",
            swap_flag=swap_flag,
            k_index=0,
            anchor_review_id="gen",
            generated_review_id="gen",
            human_review_id="hum",
            left_review_id=left_review_id,
            right_review_id=right_review_id,
            left_label="generated" if not swap_flag else "human",
            right_label="human" if not swap_flag else "generated",
            raw_judge_output=json.dumps({"more_human": decision_raw}),
            parse_success=True,
            parse_error=None,
            decision_raw=decision_raw,
            decision_row_side=decision_row_side,
            decision_target_review_id=decision_target_review_id,
            ai_probability_a=None,
            ai_probability_b=None,
            confidence=0.8,
            rationale="test",
            judge_backend="mock_judge",
            judge_prompt_name="fixture",
            judge_prompt_version="fixture_pairwise_v1",
            language="nepali",
            domain="movie_reviews",
            sentiment="POS",
        )


if __name__ == "__main__":
    unittest.main()
