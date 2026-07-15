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
PROMPT_CONFIG_PATH = REPO_ROOT / "configs" / "nepali" / "gen" / "fs5_nepali_v2.json"

from unified_baseline.cli import build_parser
from unified_baseline.config import ResolvedConfig
from unified_baseline.data.schema import GENERATED_COLUMNS, CanonicalReviewRow, load_generated_rows
from unified_baseline.generation.exemplar_selector import select_exemplars
from unified_baseline.generation.backend_registry import GenerationRequest, LocalGenerationBackend
from unified_baseline.generation.parser import parse_generation_output
from unified_baseline.generation.prompt_loader import load_generation_prompt
from unified_baseline.generation.length_matching import LengthTarget
from unified_baseline.generation.runner import (
    _augment_attempt_rows_with_exemplar_metadata,
    _build_generated_rows,
    _build_row_prompt_values,
    _parse_generation_response,
)
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext
from unified_baseline.runtime.chat_formatting import render_chat_prompt
from unified_baseline.stage_runner import generate, load_and_split


class SequenceGenerationBackend:
    name = "sequence_backend"
    mode = "mock"

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> str:
        self.requests.append(request)
        index = min(len(self.requests) - 1, len(self.outputs) - 1)
        return self.outputs[index]


def _simple_prompt_values(row: CanonicalReviewRow) -> dict[str, object]:
    return {
        "review_id": row.review_id,
        "source_human_review_id": row.review_id,
        "text": row.text,
        "review_text": row.text,
        "label": row.label,
        "split": row.split,
        "language": row.language,
        "domain": row.domain,
        "sentiment": row.sentiment,
        "source": row.source,
    }


class GenerationMilestoneTests(unittest.TestCase):
    def test_prompt_loader_preserves_existing_generation_prompt_format(self) -> None:
        prompt = load_generation_prompt(PROMPT_CONFIG_PATH, language="nepali")
        self.assertEqual(prompt.prompt_name, "fs5_nepali_v2")
        self.assertEqual(prompt.prompt_version, "nepali_movie_fs5_v2")
        self.assertTrue(prompt.fewshot.enabled)
        self.assertEqual(prompt.num_exemplars, 5)
        self.assertEqual(prompt.output_format, "json")
        self.assertEqual(prompt.assistant_payload_format, "json")
        self.assertIn("देवनागरीमा", prompt.system_prompt)
        self.assertIn("movie_reviews", prompt.user_prompt_for("POS", domain="movie_reviews"))
        self.assertEqual(prompt.review_field, "Review")
        self.assertEqual(prompt.score_field, "Review_Score")

    def test_exemplar_selection_is_deterministic(self) -> None:
        prompt = load_generation_prompt(PROMPT_CONFIG_PATH, language="nepali")
        exemplar_rows = self._build_exemplar_rows()
        target = exemplar_rows[0]
        first = select_exemplars(exemplar_rows, target, prompt, global_seed=12345)
        second = select_exemplars(exemplar_rows, target, prompt, global_seed=12345)
        self.assertEqual(first.exemplar_review_ids, second.exemplar_review_ids)
        self.assertEqual(len(first.exemplar_rows), prompt.num_exemplars)
        self.assertTrue(all(row.language == target.language for row in first.exemplar_rows))

    def test_kshot_zero_inserts_no_exemplar_assistant_messages(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_path = Path(tmpdir) / "k0.json"
            self._write_kshot_prompt_config(prompt_path, k=0)
            prompt = load_generation_prompt(prompt_path, language="english")
            target = self._english_target_row()

            messages = prompt.render_messages(
                target_values={"sentiment": "POS", "domain": "movie_reviews"},
                selected_exemplars=[],
                target_split="test",
                target_review_id=target.review_id,
                source_human_review_id=target.review_id,
            )

            self.assertEqual(prompt.num_exemplars, 0)
            self.assertEqual([message.role for message in messages], ["system", "user"])
            self.assertIn("Write a positive review", messages[-1].content)

    def test_kshot_two_preserves_two_exemplar_demonstrations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_path = Path(tmpdir) / "k2.json"
            self._write_kshot_prompt_config(prompt_path, k=2)
            prompt = load_generation_prompt(prompt_path, language="english")
            target = self._english_target_row()
            selected = select_exemplars(self._build_english_exemplar_rows(6), target, prompt, global_seed=11)
            messages = prompt.render_messages(
                target_values=_simple_prompt_values(target),
                selected_exemplars=[_simple_prompt_values(row) for row in selected.exemplar_rows],
                target_split="test",
                target_review_id=target.review_id,
                source_human_review_id=target.review_id,
            )

            self.assertEqual(len(selected.exemplar_rows), 2)
            self.assertEqual(sum(1 for message in messages if message.role == "assistant"), 2)

    def test_kshot_four_and_eight_insert_requested_exemplars_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            target = self._english_target_row()
            rows = self._build_english_exemplar_rows(10)
            for k in (4, 8):
                prompt_path = Path(tmpdir) / f"k{k}.json"
                self._write_kshot_prompt_config(prompt_path, k=k)
                prompt = load_generation_prompt(prompt_path, language="english")
                selected = select_exemplars(rows, target, prompt, global_seed=11)
                messages = prompt.render_messages(
                    target_values=_simple_prompt_values(target),
                    selected_exemplars=[_simple_prompt_values(row) for row in selected.exemplar_rows],
                    target_split="test",
                    target_review_id=target.review_id,
                    source_human_review_id=target.review_id,
                )

                self.assertEqual(len(selected.exemplar_rows), k)
                self.assertEqual(sum(1 for message in messages if message.role == "assistant"), k)

    def test_kshot_sentiment_matching_prefers_same_sentiment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_path = Path(tmpdir) / "k4.json"
            self._write_kshot_prompt_config(prompt_path, k=4)
            prompt = load_generation_prompt(prompt_path, language="english")
            target = self._english_target_row(sentiment="NEG")

            selected = select_exemplars(self._build_english_exemplar_rows(10), target, prompt, global_seed=7)

            self.assertEqual(len(selected.exemplar_rows), 4)
            self.assertTrue(all(row.sentiment == "NEG" for row in selected.exemplar_rows))

    def test_kshot_prevents_eval_split_exemplar_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_path = Path(tmpdir) / "k2.json"
            self._write_kshot_prompt_config(prompt_path, k=2)
            prompt = load_generation_prompt(prompt_path, language="english")
            target = self._english_target_row()
            rows = (
                CanonicalReviewRow("eval1", "Eval row", "human", "test", "english", "movie_reviews", "POS", "human", None),
                CanonicalReviewRow("ex1", "Exemplar row one", "human", "exemplar", "english", "movie_reviews", "POS", "human", None),
                CanonicalReviewRow("ex2", "Exemplar row two", "human", "exemplar", "english", "movie_reviews", "POS", "human", None),
            )

            selected = select_exemplars(rows, target, prompt, global_seed=5)

            self.assertEqual(selected.exemplar_review_ids, ("ex1", "ex2"))

    def test_kshot_insufficient_exemplar_fallback_is_deterministic_and_logged(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_path = Path(tmpdir) / "k8.json"
            self._write_kshot_prompt_config(prompt_path, k=8)
            prompt = load_generation_prompt(prompt_path, language="english")
            target = self._english_target_row()
            rows = self._build_english_exemplar_rows(3)

            first = select_exemplars(rows, target, prompt, global_seed=13)
            second = select_exemplars(rows, target, prompt, global_seed=13)

            self.assertEqual(first.exemplar_review_ids, second.exemplar_review_ids)
            self.assertEqual(len(first.exemplar_rows), 3)
            self.assertTrue(first.fallback_notes)

    def test_kshot_config_backward_compatibility_defaults_enabled_missing_k_to_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_path = Path(tmpdir) / "old.json"
            self._write_kshot_prompt_config(prompt_path, k=None)

            prompt = load_generation_prompt(prompt_path, language="english")

            self.assertTrue(prompt.fewshot.enabled)
            self.assertEqual(prompt.num_exemplars, 2)
            self.assertEqual(prompt.fewshot.selection_strategy, "random_same_sentiment")

    def test_phase9_condition_metadata_is_logged_without_changing_prompt_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_path = Path(tmpdir) / "phase9.json"
            self._write_kshot_prompt_config(prompt_path, k=2)
            payload = json.loads(prompt_path.read_text(encoding="utf-8"))
            payload.update(
                {
                    "phase9_condition_id": "english_qwen3_concrete_detail",
                    "artifact_target": "lack of concrete incident/domain detail",
                    "condition_family": "concrete_detail",
                    "base_config_path": "unified_pipeline/configs/english/gen/kshot/maideup_distmatched_qwen3_k2_random_v1.json",
                }
            )
            prompt_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            prompt = load_generation_prompt(prompt_path, language="english")
            target = self._english_target_row()
            parsed = parse_generation_output("A concrete review.", output_format="plain_text", review_field="Review")
            parsed_metadata = json.loads(parsed.metadata_json)

            _raw_row, clean_row = _build_generated_rows(
                prompt=prompt,
                target_row=target,
                split_name="test",
                generator_backend="qwen3",
                raw_output="A concrete review.",
                parsed=parsed,
                parsed_metadata=parsed_metadata,
                selected_exemplar_ids=("ex1", "ex2"),
                generated_text_for_metadata=parsed.text,
            )

            metadata = json.loads(clean_row.metadata_json or "{}")
            self.assertEqual(metadata["phase9_condition_id"], "english_qwen3_concrete_detail")
            self.assertEqual(metadata["artifact_target"], "lack of concrete incident/domain detail")
            self.assertEqual(metadata["condition_family"], "concrete_detail")
            self.assertIn("base_config_path", metadata)
            self.assertEqual(prompt.num_exemplars, 2)

    def test_phase9_attempt_rows_log_condition_and_exemplar_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_path = Path(tmpdir) / "phase9.json"
            self._write_kshot_prompt_config(prompt_path, k=2)
            payload = json.loads(prompt_path.read_text(encoding="utf-8"))
            payload.update(
                {
                    "phase9_condition_id": "english_qwen3_structure_variation",
                    "artifact_target": "smooth balanced review structure",
                    "condition_family": "structure_variation",
                }
            )
            prompt_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            prompt = load_generation_prompt(prompt_path, language="english")
            target = self._english_target_row(sentiment="POS")
            selected = select_exemplars(self._build_english_exemplar_rows(6), target, prompt, global_seed=19)

            attempt_rows = _augment_attempt_rows_with_exemplar_metadata(
                (
                    {
                        "review_id": "gen_train_target1",
                        "accepted_final": True,
                        "phase9_condition_id": payload["phase9_condition_id"],
                        "artifact_target": payload["artifact_target"],
                        "condition_family": payload["condition_family"],
                    },
                ),
                prompt=prompt,
                selected_exemplar_ids=selected.exemplar_review_ids,
                selected_exemplar_rows=selected.exemplar_rows,
            )

            attempt = attempt_rows[0]
            self.assertTrue(attempt["accepted_final"])
            self.assertEqual(attempt["phase9_condition_id"], "english_qwen3_structure_variation")
            self.assertEqual(attempt["fewshot_k"], 2)
            self.assertEqual(attempt["selected_exemplar_count"], 2)
            self.assertEqual(len(attempt["exemplar_ids"]), 2)
            self.assertEqual(len(attempt["exemplar_text_hashes"]), 2)
            self.assertEqual(len(attempt["exemplar_word_counts"]), 2)
            self.assertEqual(len(attempt["exemplar_char_counts"]), 2)
            self.assertEqual(attempt["exemplar_source_split"], ["exemplar", "exemplar"])

    def test_parser_extracts_review_field_from_json_output(self) -> None:
        result = parse_generation_output(
            '{"Review": "  An example review.  ", "Review_Score": 8, "extra": true}',
            output_format="json",
            review_field="Review",
        )
        self.assertTrue(result.parsed_ok)
        self.assertEqual(result.text, "An example review.")

    def test_cli_defaults_thinking_enabled_to_false_and_can_be_overridden(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            parser = build_parser()
            base_args = self._cli_base_args(tmp)

            default_args = parser.parse_args(base_args)
            self.assertFalse(default_args.thinking_enabled)
            default_config = ResolvedConfig.from_namespace(default_args)
            self.assertFalse(default_config.thinking_enabled)

            enabled_args = parser.parse_args(base_args + ["--enable_thinking"])
            self.assertTrue(enabled_args.thinking_enabled)
            enabled_config = ResolvedConfig.from_namespace(enabled_args)
            self.assertTrue(enabled_config.thinking_enabled)

            disabled_args = parser.parse_args(base_args + ["--disable_thinking"])
            self.assertFalse(disabled_args.thinking_enabled)
            disabled_config = ResolvedConfig.from_namespace(disabled_args)
            self.assertFalse(disabled_config.thinking_enabled)

    def test_render_chat_prompt_passes_enable_thinking_false_when_supported(self) -> None:
        class FakeTokenizer:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def apply_chat_template(
                self,
                chat_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=None,
            ):
                self.calls.append(
                    {
                        "tokenize": tokenize,
                        "add_generation_prompt": add_generation_prompt,
                        "enable_thinking": enable_thinking,
                    }
                )
                return "rendered"

        tokenizer = FakeTokenizer()
        rendered = render_chat_prompt(
            tokenizer,
            [{"role": "user", "content": "Write JSON only."}],
            thinking_enabled=False,
        )
        self.assertEqual(rendered, "rendered")
        self.assertEqual(tokenizer.calls[-1]["enable_thinking"], False)

        render_chat_prompt(
            tokenizer,
            [{"role": "user", "content": "Write JSON only."}],
            thinking_enabled=True,
        )
        self.assertIsNone(tokenizer.calls[-1]["enable_thinking"])

    def test_generation_parser_handles_clean_json_only(self) -> None:
        prompt = load_generation_prompt(PROMPT_CONFIG_PATH, language="nepali")
        raw_output = '{"Review": "यो फिल्म राम्रो थियो।", "Review_Score": 8}'
        parsed = _parse_generation_response(
            raw_output=raw_output,
            prompt=prompt,
            thinking_enabled=False,
        )

        self.assertTrue(parsed.parsed_ok)
        self.assertEqual(parsed.text, "यो फिल्म राम्रो थियो।")
        metadata = json.loads(parsed.metadata_json)
        self.assertFalse(metadata["thinking_enabled"])
        self.assertFalse(metadata["thinking_trace_stripped"])

    def test_generation_parser_strips_think_blocks_before_json(self) -> None:
        prompt = load_generation_prompt(PROMPT_CONFIG_PATH, language="nepali")
        raw_output = (
            "<think>Hidden reasoning</think>\n\n"
            '{"Review": "यो समीक्षा सफा छ।", "Review_Score": 9}'
        )
        parsed = _parse_generation_response(
            raw_output=raw_output,
            prompt=prompt,
            thinking_enabled=False,
        )

        self.assertTrue(parsed.parsed_ok)
        self.assertEqual(parsed.text, "यो समीक्षा सफा छ।")
        self.assertNotIn("<think>", parsed.text)
        self.assertNotIn("Review_Score", parsed.text)
        metadata = json.loads(parsed.metadata_json)
        self.assertTrue(metadata["thinking_trace_stripped"])
        self.assertTrue(metadata["unexpected_thinking_trace"])
        self.assertIn("unexpected_thinking_trace=true", metadata["debug_note"])

    def test_generation_parser_handles_explanatory_prefix_before_json(self) -> None:
        prompt = load_generation_prompt(PROMPT_CONFIG_PATH, language="nepali")
        raw_output = (
            "Here is the requested JSON.\n"
            '{"Review": "समीक्षा मात्रै राख्नुहोस्।", "Review_Score": 7}'
        )
        parsed = _parse_generation_response(
            raw_output=raw_output,
            prompt=prompt,
            thinking_enabled=False,
        )

        self.assertTrue(parsed.parsed_ok)
        self.assertEqual(parsed.text, "समीक्षा मात्रै राख्नुहोस्।")
        self.assertNotIn("Review", parsed.text)
        metadata = json.loads(parsed.metadata_json)
        self.assertFalse(metadata["thinking_trace_stripped"])

    def test_generation_parser_rejects_truncated_json_and_keeps_clean_text_blank(self) -> None:
        prompt = load_generation_prompt(PROMPT_CONFIG_PATH, language="nepali")
        raw_output = (
            "<think>Hidden reasoning</think>\n"
            '{"Review": "यो अपूर्ण छ।", "Review_Score": 8'
        )
        parsed = _parse_generation_response(
            raw_output=raw_output,
            prompt=prompt,
            thinking_enabled=False,
        )

        self.assertFalse(parsed.parsed_ok)
        self.assertEqual(parsed.text, "")
        metadata = json.loads(parsed.metadata_json)
        self.assertTrue(metadata["thinking_trace_stripped"])
        self.assertTrue(metadata["unexpected_thinking_trace"])

        raw_row, clean_row = _build_generated_rows(
            prompt=prompt,
            target_row=self._target_row(),
            split_name="test",
            generator_backend="qwen3",
            raw_output=raw_output,
            parsed=parsed,
            parsed_metadata=metadata,
            selected_exemplar_ids=("ex1", "ex2"),
        )

        self.assertIn("<think>", raw_row.text)
        self.assertEqual(clean_row.text, "")
        self.assertEqual(clean_row.raw_output, raw_output)
        self.assertFalse(clean_row.parsed_ok)

    def test_generate_stage_writes_raw_and_clean_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            human_csv = tmp / "human.csv"
            split_json = tmp / "splits.json"
            gen_json = PROMPT_CONFIG_PATH
            single_json = tmp / "single.json"
            pairwise_json = tmp / "pairwise.json"
            single_json.write_text("{}", encoding="utf-8")
            pairwise_json.write_text("{}", encoding="utf-8")
            self._write_human_csv(human_csv)
            self._write_manifest(split_json)

            config = ResolvedConfig(
                run_id="generation_smoke",
                language="nepali",
                domain="movie_reviews",
                human_dataset=human_csv,
                split_manifest=split_json,
                gen_prompt_config=gen_json,
                single_judge_prompt_config=single_json,
                pairwise_judge_prompt_config=pairwise_json,
                generator_backend="mock_generator",
                judge_backend="mock_judge",
                single_judge_backend="mock_judge",
                pairwise_judge_backend="mock_judge",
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
                stop_after=None,
                skip_detector=False,
                skip_single_judge=False,
                skip_pairwise=False,
                seed=12345,
                num_workers=1,
                test_retest_fraction=0.2,
                out_root=tmp / "runs",
                run_root=tmp / "runs" / "generation_smoke",
            )
            logger = configure_logging()
            context = RunContext(config=config, logger=logger)
            context.write_bootstrap_files("python smoke")
            load_and_split(context)
            generate(context)

            self.assertTrue(context.artifacts.generated_train_raw.exists())
            self.assertTrue(context.artifacts.generated_train_clean.exists())
            self.assertTrue(context.artifacts.generated_test_raw.exists())
            self.assertTrue(context.artifacts.generated_test_clean.exists())
            self.assertTrue(context.artifacts.generation_summary.exists())
            self.assertEqual(context.artifacts.stage_status_path("generate").read_text(encoding="utf-8").strip(), "complete")

            train_rows = load_generated_rows(context.artifacts.generated_train_raw)
            test_rows = load_generated_rows(context.artifacts.generated_test_raw)
            clean_train_rows = load_generated_rows(context.artifacts.generated_train_clean)
            clean_test_rows = load_generated_rows(context.artifacts.generated_test_clean)
            self.assertEqual(len(train_rows), 2)
            self.assertEqual(len(test_rows), 2)
            self.assertTrue(all(row.label == "generated" for row in train_rows + test_rows))
            self.assertTrue(all(row.source_human_review_id for row in train_rows + test_rows))
            self.assertTrue(all(row.text for row in train_rows + test_rows))
            self.assertTrue(all(row.text for row in clean_train_rows + clean_test_rows))
            self.assertTrue(all("<think>" not in row.text for row in clean_train_rows + clean_test_rows))
            self.assertTrue(all("Review_Score" not in row.text for row in clean_train_rows + clean_test_rows))
            for row in clean_train_rows + clean_test_rows:
                metadata = json.loads(row.metadata_json or "{}")
                self.assertNotIn("target_word_count", metadata)
                self.assertNotIn("length_match_mode", metadata)
                self.assertNotIn("row_generation_seed", metadata)
                self.assertIn("fewshot_k", metadata)
                self.assertIn("exemplar_ids", metadata)
                self.assertIn("exemplar_sentiments", metadata)
                self.assertIn("exemplar_word_counts", metadata)
                self.assertIn("exemplar_char_counts", metadata)
                self.assertIn("exemplar_text_hashes", metadata)
                self.assertIn("actual_word_count", metadata)
                self.assertIn("actual_char_count", metadata)
            self.assertFalse(context.artifacts.generation_attempts_lenmatched.exists())

            with context.artifacts.generation_summary.open("r", encoding="utf-8") as handle:
                summary = yaml.safe_load(handle)
            self.assertEqual(summary["generator_backend"], "mock_generator")
            self.assertEqual(summary["train_target_count"], 2)
            self.assertEqual(summary["test_target_count"], 2)
            self.assertEqual(summary["train_parse_success_rate"], 1.0)
            self.assertEqual(summary["test_parse_success_rate"], 1.0)
            self.assertFalse(summary["thinking_enabled"])
            self.assertEqual(summary["train_unexpected_thinking_trace_count"], 0)
            self.assertEqual(summary["test_unexpected_thinking_trace_count"], 0)

            with context.artifacts.generated_train_raw.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames or ()), GENERATED_COLUMNS)

    def test_length_match_word_count_adds_metadata_to_clean_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            human_csv = tmp / "human.csv"
            split_json = tmp / "splits.json"
            gen_json = tmp / "length_prompt.json"
            single_json = tmp / "single.json"
            pairwise_json = tmp / "pairwise.json"
            single_json.write_text("{}", encoding="utf-8")
            pairwise_json.write_text("{}", encoding="utf-8")
            self._write_human_csv(human_csv)
            self._write_manifest(split_json)
            self._write_length_prompt_config(gen_json)

            config = ResolvedConfig(
                run_id="generation_length_smoke",
                language="nepali",
                domain="movie_reviews",
                human_dataset=human_csv,
                split_manifest=split_json,
                gen_prompt_config=gen_json,
                single_judge_prompt_config=single_json,
                pairwise_judge_prompt_config=pairwise_json,
                generator_backend="mock_generator",
                judge_backend="mock_judge",
                single_judge_backend="mock_judge",
                pairwise_judge_backend="mock_judge",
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
                stop_after=None,
                skip_detector=False,
                skip_single_judge=False,
                skip_pairwise=False,
                seed=12345,
                num_workers=1,
                test_retest_fraction=0.2,
                out_root=tmp / "runs",
                run_root=tmp / "runs" / "generation_length_smoke",
                length_match_mode="word_count",
                length_match_reference_split="train",
                length_match_group_by="language,sentiment",
                length_match_seed=777,
            )
            logger = configure_logging()
            context = RunContext(config=config, logger=logger)
            context.write_bootstrap_files("python smoke")
            load_and_split(context)
            generate(context)

            clean_train_rows = load_generated_rows(context.artifacts.generated_train_clean)
            self.assertEqual(len(clean_train_rows), 2)
            metadata_payloads = [json.loads(row.metadata_json or "{}") for row in clean_train_rows]
            for metadata in metadata_payloads:
                self.assertEqual(metadata["length_match_mode"], "word_count")
                self.assertEqual(metadata["length_match_reference_split"], "train")
                self.assertIn("target_word_count", metadata)
                self.assertIn("target_word_count_min", metadata)
                self.assertIn("target_word_count_max", metadata)
                self.assertIn("target_char_count", metadata)
                self.assertIn("target_length_bucket", metadata)
                self.assertIn("length_match_profile_key", metadata)
                self.assertIn("source_distribution_group", metadata)
                self.assertIn("actual_word_count", metadata)
                self.assertIn("actual_char_count", metadata)
                self.assertIn("actual_length_bucket", metadata)
                self.assertIn("length_within_target_range", metadata)
                self.assertIn("row_generation_seed", metadata)
                self.assertIsInstance(metadata["length_within_target_range"], bool)

            self.assertGreater(len({metadata["row_generation_seed"] for metadata in metadata_payloads}), 1)

            with context.artifacts.generated_train_clean.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames or ()), GENERATED_COLUMNS)
            self.assertFalse(context.artifacts.generation_attempts_lenmatched.exists())

    def test_length_prompt_values_are_available_when_enabled(self) -> None:
        target = LengthTarget(
            target_word_count=18,
            target_word_count_min=13,
            target_word_count_max=23,
            target_char_count=90,
            target_length_bucket="short",
            length_match_mode="word_count",
            length_match_reference_split="train",
            length_match_profile_key="language=nepali|sentiment=pos",
            source_distribution_group="exact",
            row_generation_seed=987654321,
        )

        values = _build_row_prompt_values(self._target_row(), length_target=target)

        self.assertEqual(values["target_word_count"], 18)
        self.assertEqual(values["target_word_count_min"], 13)
        self.assertEqual(values["target_word_count_max"], 23)
        self.assertEqual(values["target_char_count"], 90)
        self.assertEqual(values["target_length_bucket"], "short")
        self.assertIn("13-23 words", values["length_instruction"])
        self.assertEqual(values["row_generation_seed"], 987654321)

    def test_length_resampling_retries_until_in_range(self) -> None:
        outputs = [
            '{"Review": "tiny", "Review_Score": 8}',
            '{"Review": "one two three four five six seven eight nine ten", "Review_Score": 8}',
        ]

        context, backend = self._run_length_enforcement_generation(outputs, max_attempts=3)

        self.assertEqual(len(backend.requests), 2)
        self.assertEqual([request.generation_attempt for request in backend.requests], [1, 2])
        self.assertNotEqual(backend.requests[0].seed, backend.requests[1].seed)

        attempts = self._load_jsonl(context.artifacts.generation_attempts_lenmatched)
        self.assertEqual(len(attempts), 2)
        self.assertFalse(attempts[0]["length_within_target_range"])
        self.assertTrue(attempts[1]["length_within_target_range"])
        self.assertFalse(attempts[0]["accepted_final"])
        self.assertTrue(attempts[1]["accepted_final"])
        self.assertEqual(attempts[0]["rejection_reason"], "out_of_range")
        self.assertIsNone(attempts[1]["rejection_reason"])

        clean_row = load_generated_rows(context.artifacts.generated_train_clean)[0]
        metadata = json.loads(clean_row.metadata_json or "{}")
        self.assertEqual(clean_row.generation_attempt, 2)
        self.assertTrue(metadata["accepted_by_length_match"])
        self.assertEqual(metadata["length_match_final_status"], "accepted_in_range")
        self.assertEqual(metadata["length_match_attempt_count"], 2)
        self.assertEqual(metadata["final_attempt_number"], 2)
        self.assertEqual(metadata["final_attempt_generation_seed"], backend.requests[1].seed)
        self.assertEqual(metadata["attempt_generation_seeds"], [request.seed for request in backend.requests])
        self.assertEqual(metadata["length_match_distance_to_range"], 0)

    def test_length_resampling_stops_after_first_in_range_attempt(self) -> None:
        outputs = [
            '{"Review": "one two three four five six seven eight nine ten", "Review_Score": 8}',
            '{"Review": "unused", "Review_Score": 8}',
        ]

        context, backend = self._run_length_enforcement_generation(outputs, max_attempts=3)

        self.assertEqual(len(backend.requests), 1)
        attempts = self._load_jsonl(context.artifacts.generation_attempts_lenmatched)
        self.assertEqual(len(attempts), 1)
        self.assertTrue(attempts[0]["accepted_final"])

        metadata = json.loads(load_generated_rows(context.artifacts.generated_train_clean)[0].metadata_json or "{}")
        self.assertTrue(metadata["accepted_by_length_match"])
        self.assertEqual(metadata["length_match_final_status"], "accepted_in_range")
        self.assertEqual(metadata["length_match_attempt_count"], 1)

    def test_length_resampling_accepts_best_out_of_range_after_max_attempts(self) -> None:
        outputs = [
            '{"Review": "one", "Review_Score": 8}',
            '{"Review": "one two", "Review_Score": 8}',
            '{"Review": "one two three", "Review_Score": 8}',
        ]

        context, backend = self._run_length_enforcement_generation(outputs, max_attempts=3)

        self.assertEqual(len(backend.requests), 3)
        attempts = self._load_jsonl(context.artifacts.generation_attempts_lenmatched)
        self.assertEqual([row["distance_to_range"] for row in attempts], [4, 3, 2])
        self.assertEqual([row["attempt_generation_seed"] for row in attempts], [request.seed for request in backend.requests])
        self.assertTrue(attempts[2]["accepted_final"])
        self.assertEqual(attempts[2]["rejection_reason"], "accepted_best_out_of_range")

        clean_row = load_generated_rows(context.artifacts.generated_train_clean)[0]
        metadata = json.loads(clean_row.metadata_json or "{}")
        self.assertEqual(clean_row.text, "one two three")
        self.assertFalse(metadata["accepted_by_length_match"])
        self.assertEqual(metadata["length_match_final_status"], "accepted_best_out_of_range")
        self.assertEqual(metadata["length_match_distance_to_range"], 2)
        self.assertEqual(metadata["final_attempt_number"], 3)

    def test_length_resampling_rejects_best_out_of_range_when_disabled(self) -> None:
        outputs = [
            '{"Review": "one", "Review_Score": 8}',
            '{"Review": "one two", "Review_Score": 8}',
            '{"Review": "one two three", "Review_Score": 8}',
        ]

        with self.assertRaisesRegex(RuntimeError, "accept_best_on_failure is false"):
            self._run_length_enforcement_generation(outputs, max_attempts=3, accept_best_on_failure=False)

    def test_length_resampling_records_no_parsed_attempt_status(self) -> None:
        outputs = ["not json", "still not json"]

        context, backend = self._run_length_enforcement_generation(outputs, max_attempts=2)

        self.assertEqual(len(backend.requests), 2)
        attempts = self._load_jsonl(context.artifacts.generation_attempts_lenmatched)
        self.assertEqual(len(attempts), 2)
        self.assertFalse(any(row["parsed_ok"] for row in attempts))
        self.assertTrue(attempts[-1]["accepted_final"])
        self.assertEqual(attempts[-1]["rejection_reason"], "no_parsed_attempt")

        with context.artifacts.generated_train_clean.open("r", encoding="utf-8", newline="") as handle:
            clean_row = next(csv.DictReader(handle))
        metadata = json.loads(clean_row["metadata_json"] or "{}")
        self.assertEqual(clean_row["parsed_ok"], "false")
        self.assertEqual(clean_row["text"], "")
        self.assertFalse(metadata["accepted_by_length_match"])
        self.assertEqual(metadata["length_match_final_status"], "no_parsed_attempt")

    def test_length_resampling_preserves_generated_csv_schema(self) -> None:
        context, _backend = self._run_length_enforcement_generation(
            ['{"Review": "one two three four five six seven eight nine ten", "Review_Score": 8}'],
            max_attempts=3,
        )

        with context.artifacts.generated_train_clean.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(tuple(reader.fieldnames or ()), GENERATED_COLUMNS)

    def test_empirical_distribution_generation_records_metadata_and_sidecar(self) -> None:
        output = '{"Review": "one two three four five six seven eight nine ten", "Review_Score": 8}'

        context, backend = self._run_distribution_enforcement_generation([output], max_attempts=2)

        self.assertEqual(len(backend.requests), 1)
        attempts = self._load_jsonl(context.artifacts.generation_attempts_distmatched)
        self.assertEqual(len(attempts), 1)
        self.assertTrue(attempts[0]["distribution_gate_pass"])
        self.assertTrue(attempts[0]["accepted_final"])
        self.assertEqual(attempts[0]["distribution_match_mode"], "empirical_distribution")
        self.assertEqual(attempts[0]["target_real_id"], "t1")
        self.assertEqual(attempts[0]["generated_word_count"], 10)
        self.assertFalse(context.artifacts.generation_attempts_lenmatched.exists())

        clean_row = load_generated_rows(context.artifacts.generated_train_clean)[0]
        metadata = json.loads(clean_row.metadata_json or "{}")
        self.assertEqual(metadata["distribution_match_mode"], "empirical_distribution")
        self.assertEqual(metadata["distribution_profile_id"], "t1")
        self.assertTrue(metadata["distribution_gate_pass"])
        self.assertEqual(metadata["distribution_gate_reason"], "pass")
        self.assertEqual(metadata["distribution_gate_attempt"], 1)
        self.assertEqual(metadata["distribution_gate_max_attempts"], 2)
        self.assertIn("distribution_gate_tolerances", metadata)
        self.assertIn("generated_char_count", metadata)
        self.assertIn("generated_sentence_count", metadata)
        self.assertEqual(metadata["target_review_score"], 8.0)

    def test_empirical_distribution_generation_retries_until_gate_passes(self) -> None:
        outputs = [
            '{"Review": "tiny", "Review_Score": 8}',
            '{"Review": "one two three four five six seven eight nine ten", "Review_Score": 8}',
        ]

        context, backend = self._run_distribution_enforcement_generation(outputs, max_attempts=3)

        self.assertEqual(len(backend.requests), 2)
        attempts = self._load_jsonl(context.artifacts.generation_attempts_distmatched)
        self.assertFalse(attempts[0]["distribution_gate_pass"])
        self.assertTrue(attempts[1]["distribution_gate_pass"])
        self.assertFalse(attempts[0]["accepted_final"])
        self.assertTrue(attempts[1]["accepted_final"])

        clean_row = load_generated_rows(context.artifacts.generated_train_clean)[0]
        metadata = json.loads(clean_row.metadata_json or "{}")
        self.assertTrue(metadata["accepted_by_distribution_match"])
        self.assertEqual(metadata["distribution_match_final_status"], "accepted_distribution_match")
        self.assertEqual(metadata["distribution_match_attempt_count"], 2)

    def test_generation_backend_passes_thinking_enabled_to_runtime(self) -> None:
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
                return '{"Review": "demo", "Review_Score": 5}'

        fake_resolved_model = SimpleNamespace(spec=SimpleNamespace(backend_name="qwen3"), model_path=Path("/tmp"))
        backend = LocalGenerationBackend(resolved_model=fake_resolved_model, device_preference=None)
        request = GenerationRequest(
            prompt_name="demo",
            prompt_version="demo_v1",
            review_field="Review",
            score_field="Review_Score",
            messages=(SimpleNamespace(role="user", content="Write JSON only."),),
            target_row=self._target_row(),
            selected_exemplar_ids=("ex1",),
            generation_attempt=1,
            generator_backend="qwen3",
            seed=123,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=64,
            thinking_enabled=False,
            structured_output=True,
        )

        with patch("unified_baseline.generation.backend_registry.get_local_chat_runtime", return_value=FakeRuntime()):
            backend.generate(request)

        self.assertFalse(capture["thinking_enabled"])
        self.assertTrue(capture["structured_output"])

    def _cli_base_args(self, tmp: Path) -> list[str]:
        human_dataset = tmp / "human.csv"
        split_manifest = tmp / "splits.json"
        gen_prompt = tmp / "gen.json"
        single_prompt = tmp / "single.json"
        pairwise_prompt = tmp / "pairwise.json"

        human_dataset.write_text("review_id,text,language,domain,sentiment,source\n", encoding="utf-8")
        split_manifest.write_text(json.dumps({"exemplar": [], "train": [], "test": []}) + "\n", encoding="utf-8")
        gen_prompt.write_text("{}", encoding="utf-8")
        single_prompt.write_text("{}", encoding="utf-8")
        pairwise_prompt.write_text("{}", encoding="utf-8")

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
            "mock_generator",
            "--judge_backend",
            "mock_judge",
            "--out_root",
            str(tmp / "runs"),
        ]

    def _build_exemplar_rows(self):
        from unified_baseline.data.schema import CanonicalReviewRow

        rows = [
            CanonicalReviewRow("ex1", "Positive 1", "human", "exemplar", "nepali", "movie_reviews", "POS", "human", None),
            CanonicalReviewRow("ex2", "Positive 2", "human", "exemplar", "nepali", "movie_reviews", "POS", "human", None),
            CanonicalReviewRow("ex3", "Positive 3", "human", "exemplar", "nepali", "movie_reviews", "POS", "human", None),
            CanonicalReviewRow("ex4", "Positive 4", "human", "exemplar", "nepali", "movie_reviews", "POS", "human", None),
            CanonicalReviewRow("ex5", "Positive 5", "human", "exemplar", "nepali", "movie_reviews", "POS", "human", None),
            CanonicalReviewRow("ex6", "Negative 1", "human", "exemplar", "nepali", "movie_reviews", "NEG", "human", None),
        ]
        return rows

    def _english_target_row(self, *, sentiment: str = "POS") -> CanonicalReviewRow:
        return CanonicalReviewRow(
            "target1",
            "A target review",
            "human",
            "test",
            "english",
            "movie_reviews",
            sentiment,
            "human",
            None,
        )

    def _build_english_exemplar_rows(self, count: int):
        rows = []
        for index in range(count):
            sentiment = "POS" if index % 2 == 0 else "NEG"
            rows.append(
                CanonicalReviewRow(
                    f"ex{index + 1}",
                    f"{sentiment} exemplar review {index + 1}",
                    "human",
                    "exemplar",
                    "english",
                    "movie_reviews",
                    sentiment,
                    "human",
                    None,
                )
            )
        return tuple(rows)

    def _write_kshot_prompt_config(self, path: Path, *, k: int | None) -> None:
        fewshot = {
            "enabled": True,
            "match_sentiment": True,
            "seed_offset": 0,
            "exemplar_selection_strategy": "random_same_sentiment",
            "exemplar_pool_split": "exemplar",
            "log_exemplar_ids": True,
            "log_exemplar_metadata": True,
        }
        if k is not None:
            fewshot["k"] = k
        path.write_text(
            json.dumps(
                {
                    "prompt_version": "kshot_test_v1",
                    "system_prompt": {"english": "Return plain review text."},
                    "user_prompt_templates": {
                        "POS": {"english": "Write a positive review for {domain}."},
                        "NEG": {"english": "Write a negative review for {domain}."},
                    },
                    "output_format": "plain_text",
                    "assistant_payload_format": "plain_text",
                    "fewshot": fewshot,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def _write_human_csv(self, path: Path) -> None:
        path.write_text(
            "\n".join(
                [
                    "review_id,text,language,domain,sentiment,source",
                    "ex1,Great pacing,nepali,movie_reviews,POS,human",
                    "ex2,Very engaging,nepali,movie_reviews,POS,human",
                    "ex3,Rich characters,nepali,movie_reviews,POS,human",
                    "ex4,Strong dialogue,nepali,movie_reviews,POS,human",
                    "ex5,Kept me interested,nepali,movie_reviews,POS,human",
                    "ex6,Too sentimental,nepali,movie_reviews,NEG,human",
                    "t1,A bit uneven,nepali,movie_reviews,NEG,human",
                    "t2,Still promising,nepali,movie_reviews,POS,human",
                    "u1,Too slow,nepali,movie_reviews,NEG,human",
                    "u2,Had charm,nepali,movie_reviews,POS,human",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    def _write_manifest(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "exemplar": ["ex1", "ex2", "ex3", "ex4", "ex5", "ex6"],
                    "train": ["t1", "t2"],
                    "test": ["u1", "u2"],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def _write_length_prompt_config(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "prompt_version": "length_placeholder_test_v1",
                    "system_prompt": "Return JSON only.",
                    "user_prompt_templates": {
                        "POS": (
                            "Write a positive review. {length_instruction} "
                            "Target={target_word_count}; bucket={target_length_bucket}; seed={row_generation_seed}."
                        ),
                        "NEG": (
                            "Write a negative review. {length_instruction} "
                            "Target={target_word_count}; bucket={target_length_bucket}; seed={row_generation_seed}."
                        ),
                    },
                    "output_format": "json",
                    "assistant_payload_format": "json",
                    "review_field": "Review",
                    "score_field": "Review_Score",
                    "fewshot": {
                        "enabled": False,
                        "k": 0,
                        "train_csv": None,
                        "text_col": None,
                        "label_col": None,
                        "match_sentiment": True,
                        "seed_offset": 0,
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def _run_length_enforcement_generation(
        self,
        outputs: list[str],
        *,
        max_attempts: int,
        accept_best_on_failure: bool = True,
    ) -> tuple[RunContext, SequenceGenerationBackend]:
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        tmp = Path(tmpdir.name)
        human_csv = tmp / "human.csv"
        split_json = tmp / "splits.json"
        gen_json = tmp / "length_prompt.json"
        single_json = tmp / "single.json"
        pairwise_json = tmp / "pairwise.json"
        single_json.write_text("{}", encoding="utf-8")
        pairwise_json.write_text("{}", encoding="utf-8")
        self._write_length_enforcement_human_csv(human_csv)
        self._write_length_enforcement_manifest(split_json)
        self._write_length_prompt_config(gen_json)

        config = ResolvedConfig(
            run_id="generation_length_resample_smoke",
            language="english",
            domain="movie_reviews",
            human_dataset=human_csv,
            split_manifest=split_json,
            gen_prompt_config=gen_json,
            single_judge_prompt_config=single_json,
            pairwise_judge_prompt_config=pairwise_json,
            generator_backend="sequence_backend",
            judge_backend="mock_judge",
            single_judge_backend="mock_judge",
            pairwise_judge_backend="mock_judge",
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
            stop_after=None,
            skip_detector=False,
            skip_single_judge=False,
            skip_pairwise=False,
            seed=12345,
            num_workers=1,
            test_retest_fraction=0.2,
            out_root=tmp / "runs",
            run_root=tmp / "runs" / "generation_length_resample_smoke",
            length_match_mode="word_count",
            length_match_reference_split="train",
            length_match_group_by="language,sentiment",
            length_match_seed=777,
            length_match_enforcement="resample",
            length_match_max_attempts=max_attempts,
            length_match_accept_best_on_failure=accept_best_on_failure,
        )
        logger = configure_logging()
        context = RunContext(config=config, logger=logger)
        context.write_bootstrap_files("python smoke")
        load_and_split(context)

        backend = SequenceGenerationBackend(outputs)
        with patch("unified_baseline.generation.runner.get_generation_backend", return_value=backend):
            generate(context)
        return context, backend

    def _run_distribution_enforcement_generation(
        self,
        outputs: list[str],
        *,
        max_attempts: int,
    ) -> tuple[RunContext, SequenceGenerationBackend]:
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        tmp = Path(tmpdir.name)
        human_csv = tmp / "human.csv"
        split_json = tmp / "splits.json"
        gen_json = tmp / "distribution_prompt.json"
        single_json = tmp / "single.json"
        pairwise_json = tmp / "pairwise.json"
        single_json.write_text("{}", encoding="utf-8")
        pairwise_json.write_text("{}", encoding="utf-8")
        self._write_distribution_human_csv(human_csv)
        self._write_length_enforcement_manifest(split_json)
        self._write_length_prompt_config(gen_json)

        config = ResolvedConfig(
            run_id="generation_distribution_resample_smoke",
            language="english",
            domain="movie_reviews",
            human_dataset=human_csv,
            split_manifest=split_json,
            gen_prompt_config=gen_json,
            single_judge_prompt_config=single_json,
            pairwise_judge_prompt_config=pairwise_json,
            generator_backend="sequence_backend",
            judge_backend="mock_judge",
            single_judge_backend="mock_judge",
            pairwise_judge_backend="mock_judge",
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
            stop_after=None,
            skip_detector=False,
            skip_single_judge=False,
            skip_pairwise=False,
            seed=12345,
            num_workers=1,
            test_retest_fraction=0.2,
            out_root=tmp / "runs",
            run_root=tmp / "runs" / "generation_distribution_resample_smoke",
            length_match_mode="empirical_distribution",
            length_match_reference_split="train",
            length_match_group_by="language,sentiment",
            length_match_seed=777,
            length_match_enforcement="resample",
            length_match_max_attempts=max_attempts,
        )
        logger = configure_logging()
        context = RunContext(config=config, logger=logger)
        context.write_bootstrap_files("python smoke")
        load_and_split(context)

        backend = SequenceGenerationBackend(outputs)
        with patch("unified_baseline.generation.runner.get_generation_backend", return_value=backend):
            generate(context)
        return context, backend

    def _write_length_enforcement_human_csv(self, path: Path) -> None:
        text = "one two three four five six seven eight nine ten"
        path.write_text(
            "\n".join(
                [
                    "review_id,text,language,domain,sentiment,source",
                    f"t1,{text},english,movie_reviews,POS,human",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    def _write_distribution_human_csv(self, path: Path) -> None:
        text = "one two three four five six seven eight nine ten"
        path.write_text(
            "\n".join(
                [
                    "review_id,text,language,domain,sentiment,source,review_score,upside_raw,downside_raw",
                    f"t1,{text},english,movie_reviews,POS,human,8,one two three four five,",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    def _write_length_enforcement_manifest(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "exemplar": [],
                    "train": ["t1"],
                    "test": [],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def _load_jsonl(self, path: Path) -> list[dict[str, object]]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _target_row(self) -> CanonicalReviewRow:
        return CanonicalReviewRow(
            review_id="t1",
            text="मानक मानवीय समीक्षा",
            label="human",
            split="test",
            language="nepali",
            domain="movie_reviews",
            sentiment="POS",
            source="human",
            metadata_json=None,
        )

    def _cli_base_args(self, tmp: Path) -> list[str]:
        human_dataset = tmp / "human.csv"
        split_manifest = tmp / "splits.json"
        gen_prompt = tmp / "gen.json"
        single_prompt = tmp / "single.json"
        pairwise_prompt = tmp / "pairwise.json"

        human_dataset.write_text("review_id,text,language,domain,sentiment,source\n", encoding="utf-8")
        split_manifest.write_text(json.dumps({"exemplar": [], "train": [], "test": []}) + "\n", encoding="utf-8")
        gen_prompt.write_text("{}", encoding="utf-8")
        single_prompt.write_text("{}", encoding="utf-8")
        pairwise_prompt.write_text("{}", encoding="utf-8")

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
            "mock_generator",
            "--judge_backend",
            "mock_judge",
            "--out_root",
            str(tmp / "runs"),
        ]


if __name__ == "__main__":
    unittest.main()
