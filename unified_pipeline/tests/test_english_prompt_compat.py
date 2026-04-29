from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
ENGLISH_PROMPT_V2_PATH = PROJECT_ROOT / "configs" / "english" / "gen" / "maideup_baseline_prompt_family_v2.json"
ENGLISH_LENMATCHED_PROMPT_V1_PATH = PROJECT_ROOT / "configs" / "english" / "gen" / "maideup_lenmatched_prompt_family_v1.json"
ENGLISH_SINGLE_JUDGE_V3_PATH = PROJECT_ROOT / "configs" / "english" / "judge" / "judge_single_v3.json"
ENGLISH_PAIRWISE_JUDGE_V3_TIE_PATH = PROJECT_ROOT / "configs" / "english" / "judge" / "judge_pairwise_v3_tie.json"
NEPALI_PROMPT_PATH = REPO_ROOT / "configs" / "nepali" / "gen" / "fs2_nepali_v3.json"
NEPALI_FS2_LENMATCHED_PROMPT_V1_PATH = REPO_ROOT / "configs" / "nepali" / "gen" / "fs2_nepali_lenmatched_v1.json"
NEPALI_ZS_LENMATCHED_PROMPT_V1_PATH = REPO_ROOT / "configs" / "nepali" / "gen" / "zs_nepali_lenmatched_v1.json"
CONVERTER_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "convert_maideup_split_manifest.py"

from unified_baseline.generation.parser import parse_generation_output
from unified_baseline.generation.prompt_loader import load_generation_prompt
from unified_baseline.judges.prompt_loader import load_pairwise_judge_prompt, load_single_judge_prompt


class EnglishPromptCompatibilityTests(unittest.TestCase):
    def test_english_prompt_v2_loads_in_plain_text_mode(self) -> None:
        prompt = load_generation_prompt(ENGLISH_PROMPT_V2_PATH, language="english")
        self.assertEqual(prompt.prompt_version, "maideup_baseline_prompt_family_v2")
        self.assertEqual(prompt.output_format, "plain_text")
        self.assertEqual(prompt.assistant_payload_format, "plain_text")
        self.assertTrue(prompt.fewshot.enabled)
        self.assertEqual(prompt.num_exemplars, 2)
        self.assertTrue(prompt.fewshot.match_sentiment)
        self.assertEqual(prompt.generation_params["temperature"], 1.0)
        self.assertEqual(prompt.generation_params["top_p"], 1.0)
        self.assertEqual(prompt.generation_params["max_new_tokens"], 160)
        self.assertEqual(prompt.generation_params["repetition_penalty"], 1.0)
        self.assertIn("Output only the review text and nothing else.", prompt.system_prompt)
        self.assertIn("{hotel_name}", prompt.user_prompt_for("POS"))

        messages = prompt.render_messages(
            target_values={
                "language": "english",
                "domain": "hotel_reviews",
                "sentiment": "POS",
                "hotel_name": "Hotel Alpha",
                "city_name": "Ankara",
            },
            selected_exemplars=[
                {
                    "review_id": "ex1",
                    "text": "The room was clean and the staff were kind.",
                    "score": 9,
                    "sentiment": "POS",
                    "hotel_name": "Hotel One",
                    "city_name": "Ankara",
                },
                {
                    "review_id": "ex2",
                    "text": "Great location and a comfortable bed.",
                    "score": 8,
                    "sentiment": "POS",
                    "hotel_name": "Hotel Two",
                    "city_name": "Ankara",
                },
            ],
            target_split="test",
            target_review_id="target1",
            source_human_review_id="target1",
        )
        self.assertEqual(len(messages), 6)
        self.assertEqual(messages[2].content, "The room was clean and the staff were kind.")
        self.assertEqual(messages[4].content, "Great location and a comfortable bed.")

    def test_existing_nepali_prompt_still_loads_in_json_mode(self) -> None:
        prompt = load_generation_prompt(NEPALI_PROMPT_PATH, language="nepali")
        self.assertEqual(prompt.output_format, "json")
        self.assertEqual(prompt.assistant_payload_format, "json")
        messages = prompt.render_messages(
            target_values={
                "language": "nepali",
                "domain": "movie_reviews",
                "sentiment": "POS",
            },
            selected_exemplars=[
                {
                    "review_id": "ex1",
                    "text": "यो फिल्म राम्रो लाग्यो।",
                    "score": 8,
                    "sentiment": "POS",
                    "domain": "movie_reviews",
                }
            ],
            target_split="test",
            target_review_id="target1",
            source_human_review_id="target1",
        )
        self.assertEqual(messages[2].content, '{"Review": "यो फिल्म राम्रो लाग्यो।", "Review_Score": 8}')

    def test_lenmatched_generation_prompts_load_and_render_length_instruction(self) -> None:
        cases = (
            (ENGLISH_LENMATCHED_PROMPT_V1_PATH, "english", True, "plain_text"),
            (NEPALI_FS2_LENMATCHED_PROMPT_V1_PATH, "nepali", True, "json"),
            (NEPALI_ZS_LENMATCHED_PROMPT_V1_PATH, "nepali", False, "json"),
        )
        for path, language, fewshot_enabled, output_format in cases:
            with self.subTest(path=path):
                prompt = load_generation_prompt(path, language=language)
                self.assertEqual(prompt.output_format, output_format)
                self.assertEqual(prompt.fewshot.enabled, fewshot_enabled)
                if fewshot_enabled:
                    self.assertEqual(prompt.num_exemplars, 2)
                else:
                    self.assertEqual(prompt.num_exemplars, 0)

                content = prompt.user_prompt_for(
                    "POS",
                    **self._length_template_values(language=language),
                )
                if language == "nepali":
                    self.assertIn("समीक्षा स्वाभाविक सुनिनुपर्छ र करिब 12-28 शब्दको हुनुपर्छ।", content)
                    self.assertNotIn("Keep the review roughly within this natural length range", content)
                    self.assertNotIn("{length_instruction}", content)
                else:
                    self.assertIn("12-28 words", content)
                    self.assertIn("Keep the review roughly within this natural length range", content)
                self.assertNotIn("exactly 20 words", content.lower())
                self.assertNotIn("must count words exactly", content.lower())

    def test_nepali_lenmatched_schema_and_fewshot_modes_are_preserved(self) -> None:
        fs2_prompt = load_generation_prompt(NEPALI_FS2_LENMATCHED_PROMPT_V1_PATH, language="nepali")
        zs_prompt = load_generation_prompt(NEPALI_ZS_LENMATCHED_PROMPT_V1_PATH, language="nepali")

        self.assertEqual(fs2_prompt.output_format, "json")
        self.assertEqual(fs2_prompt.assistant_payload_format, "json")
        self.assertEqual(fs2_prompt.review_field, "Review")
        self.assertEqual(fs2_prompt.score_field, "Review_Score")
        self.assertTrue(fs2_prompt.fewshot.enabled)
        self.assertEqual(fs2_prompt.num_exemplars, 2)

        self.assertEqual(zs_prompt.output_format, "json")
        self.assertEqual(zs_prompt.assistant_payload_format, "json")
        self.assertEqual(zs_prompt.review_field, "Review")
        self.assertEqual(zs_prompt.score_field, "Review_Score")
        self.assertFalse(zs_prompt.fewshot.enabled)
        self.assertEqual(zs_prompt.num_exemplars, 0)

    def test_english_single_judge_v3_loads_in_json_mode(self) -> None:
        prompt = load_single_judge_prompt(ENGLISH_SINGLE_JUDGE_V3_PATH, language="english")
        self.assertEqual(prompt.prompt_name, "judge_single_v3")
        self.assertEqual(prompt.prompt_version, "maideup_baseline_judge_single_v3")
        self.assertEqual(prompt.output_format, "json")
        self.assertEqual(prompt.probability_field_name, "ai_probability")
        self.assertIsNone(prompt.prediction_field_name)
        self.assertEqual(prompt.confidence_field_name, "confidence")
        self.assertEqual(prompt.rationale_field_name, "rationale")
        self.assertEqual(prompt.generation_params["temperature"], 0.2)
        self.assertEqual(prompt.generation_params["top_p"], 1.0)
        self.assertEqual(prompt.generation_params["max_new_tokens"], 220)

        messages = prompt.render_messages(
            row_values={
                "review_text": "The room was clean and the staff were friendly.",
                "language": "english",
                "domain": "hotel_reviews",
            }
        )
        self.assertEqual(len(messages), 2)
        self.assertIn("ai_probability", messages[1].content)
        self.assertIn("The room was clean and the staff were friendly.", messages[1].content)

    def test_english_pairwise_judge_v3_tie_loads_in_json_mode(self) -> None:
        prompt = load_pairwise_judge_prompt(ENGLISH_PAIRWISE_JUDGE_V3_TIE_PATH, language="english")
        self.assertEqual(prompt.prompt_name, "judge_pairwise_v3_tie")
        self.assertEqual(prompt.prompt_version, "maideup_baseline_judge_pairwise_v3_tie")
        self.assertEqual(prompt.output_format, "json")
        self.assertEqual(prompt.decision_field_name, "more_human")
        self.assertEqual(prompt.decision_a_token, "A")
        self.assertEqual(prompt.decision_b_token, "B")
        self.assertEqual(prompt.decision_tie_token, "TIE")
        self.assertIsNone(prompt.ai_probability_a_field_name)
        self.assertIsNone(prompt.ai_probability_b_field_name)
        self.assertEqual(prompt.confidence_field_name, "confidence")
        self.assertEqual(prompt.rationale_field_name, "rationale")
        self.assertEqual(prompt.generation_params["temperature"], 0.2)
        self.assertEqual(prompt.generation_params["top_p"], 1.0)
        self.assertEqual(prompt.generation_params["max_new_tokens"], 220)

        messages = prompt.render_messages(
            row_values={
                "review_a": "Left review",
                "review_b": "Right review",
            }
        )
        self.assertEqual(len(messages), 2)
        self.assertIn("more_human", messages[1].content)
        self.assertIn("Left review", messages[1].content)
        self.assertIn("Right review", messages[1].content)

    def test_parser_preserves_plain_text_for_english_mode(self) -> None:
        result = parse_generation_output(
            "  The location was excellent and the room felt very comfortable.  ",
            output_format="plain_text",
        )
        self.assertTrue(result.parsed_ok)
        self.assertEqual(result.text, "The location was excellent and the room felt very comfortable.")

    def test_parser_extracts_json_review_for_nepali_mode(self) -> None:
        result = parse_generation_output(
            '{"Review": "यो फिल्म रमाइलो थियो।", "Review_Score": 8}',
            output_format="json",
            review_field="Review",
        )
        self.assertTrue(result.parsed_ok)
        self.assertEqual(result.text, "यो फिल्म रमाइलो थियो।")

    def test_split_manifest_converter_produces_expected_json_shape(self) -> None:
        module = self._load_converter_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            input_csv = tmp / "split_manifest.csv"
            output_json = tmp / "split_manifest.json"
            input_csv.write_text(
                "\n".join(
                    [
                        "review_id,split_role,active_generation_target,fewshot_eligible,eval_eligible",
                        "r1,EXEMPLAR,0,1,0",
                        "r2,TRAIN,1,0,0",
                        "r3,EVAL,1,0,1",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            manifest = module.convert_split_manifest(input_csv, output_json)
            self.assertEqual(set(manifest.keys()), {"exemplar", "train", "test"})
            self.assertEqual(manifest["exemplar"], ["r1"])
            self.assertEqual(manifest["train"], ["r2"])
            self.assertEqual(manifest["test"], ["r3"])
            self.assertEqual(json.loads(output_json.read_text(encoding="utf-8")), manifest)

    def _load_converter_module(self):
        spec = importlib.util.spec_from_file_location("convert_maideup_split_manifest", CONVERTER_SCRIPT_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load converter script: {CONVERTER_SCRIPT_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _length_template_values(self, *, language: str) -> dict[str, object]:
        values: dict[str, object] = {
            "language": language,
            "domain": "hotel_reviews" if language == "english" else "movie_reviews",
            "target_word_count": 20,
            "target_word_count_min": 12,
            "target_word_count_max": 28,
            "target_char_count": 140,
            "target_length_bucket": "short",
            "length_instruction": "Keep the review roughly within this natural length range: 12-28 words.",
            "row_generation_seed": 123456,
        }
        if language == "english":
            values.update({"hotel_name": "Hotel Alpha", "city_name": "Ankara"})
        return values


if __name__ == "__main__":
    unittest.main()
