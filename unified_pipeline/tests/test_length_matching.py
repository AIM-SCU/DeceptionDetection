from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.generation.length_matching import (
    EMPIRICAL_DISTRIBUTION_MODE,
    GLOBAL_PROFILE_KEY,
    DistributionMatchTolerances,
    DistributionTargetProfile,
    LengthTarget,
    assign_distribution_target_profile,
    assign_target_length,
    build_distribution_prompt_values,
    build_length_profile,
    build_length_prompt_values,
    compute_length_bucket,
    compute_target_word_range,
    count_chars,
    count_sentences,
    count_words,
    evaluate_distribution_gate,
)


class LengthMatchingUtilityTests(unittest.TestCase):
    def test_count_words_handles_english_nepali_blank_none_and_nan(self) -> None:
        self.assertEqual(count_words("A clear short English review.", language="english"), 5)
        self.assertEqual(count_words("यो फिल्म निकै राम्रो थियो।", language="nepali"), 5)
        self.assertEqual(count_words("   "), 0)
        self.assertEqual(count_words(None), 0)
        self.assertEqual(count_words(float("nan")), 0)
        self.assertEqual(count_words(math.nan), 0)

    def test_count_chars_handles_unicode_and_blank_safely(self) -> None:
        self.assertEqual(count_chars("यो राम्रो छ"), len("यो राम्रो छ"))
        self.assertEqual(count_chars("  यो राम्रो छ  "), len("यो राम्रो छ"))
        self.assertEqual(count_chars(None), 0)

    def test_count_sentences_handles_simple_punctuation_and_blank(self) -> None:
        self.assertEqual(count_sentences("Great stay. Clean room! Would return?"), 3)
        self.assertEqual(count_sentences("राम्रो थियो। फेरि हेर्छु।"), 2)
        self.assertEqual(count_sentences(""), 0)
        self.assertEqual(count_sentences(None), 0)

    def test_compute_target_word_range_short_medium_and_long(self) -> None:
        self.assertEqual(compute_target_word_range(8), (3, 13))
        self.assertEqual(compute_target_word_range(20), (15, 25))
        self.assertEqual(compute_target_word_range(40), (30, 50))
        self.assertEqual(compute_target_word_range(100), (80, 120))
        self.assertEqual(compute_target_word_range(0), (1, 6))

    def test_compute_length_bucket_maps_expected_values(self) -> None:
        cases = {
            0: "blank",
            1: "very_short",
            10: "very_short",
            11: "short",
            25: "short",
            26: "medium",
            60: "medium",
            61: "long",
            120: "long",
            121: "very_long",
        }
        for word_count, expected in cases.items():
            with self.subTest(word_count=word_count):
                self.assertEqual(compute_length_bucket(word_count), expected)

    def test_build_length_profile_creates_exact_language_and_global_groups(self) -> None:
        rows = self._rows(
            ("en_pos_1", "one two three", "english", "positive"),
            ("en_pos_2", "one two three four", "english", "positive"),
            ("en_neg_1", "one two three four five", "english", "negative"),
            ("ne_pos_1", "एक दुई तीन", "nepali", "positive"),
        )
        profile = build_length_profile(rows)
        groups = profile["groups"]

        self.assertIn("language=english|sentiment=positive", groups)
        self.assertIn("language=english", groups)
        self.assertIn(GLOBAL_PROFILE_KEY, groups)
        self.assertEqual(groups["language=english|sentiment=positive"]["row_count"], 2)
        self.assertEqual(groups["language=english"]["row_count"], 3)
        self.assertEqual(groups[GLOBAL_PROFILE_KEY]["row_count"], 4)
        self.assertEqual(groups["language=nepali"]["char_counts"][0], len("एक दुई तीन"))

    def test_assign_target_length_is_deterministic(self) -> None:
        profile = build_length_profile(self._many_rows("english", "positive", count=8))
        target_row = self._row("target_1", "target text", "english", "positive")

        first = assign_target_length(target_row, profile, seed=123, split_name="test")
        second = assign_target_length(target_row, profile, seed=123, split_name="test")

        self.assertEqual(first, second)
        self.assertIsInstance(first, LengthTarget)
        self.assertEqual(first.length_match_mode, "word_count")
        self.assertEqual(first.length_match_reference_split, "train")
        self.assertEqual(first.length_match_profile_key, "language=english|sentiment=positive")

    def test_different_rows_can_receive_different_targets_with_same_seed(self) -> None:
        profile = build_length_profile(self._many_rows("english", "positive", count=20))
        targets = [
            assign_target_length(
                self._row(f"target_{index}", "target text", "english", "positive"),
                profile,
                seed=123,
                split_name="test",
            )
            for index in range(12)
        ]

        self.assertGreater(len({target.target_word_count for target in targets}), 1)
        self.assertGreater(len({target.row_generation_seed for target in targets}), 1)

    def test_fallback_from_missing_exact_group_uses_language_group(self) -> None:
        rows = (
            self._many_rows("english", "positive", count=5)
            + self._many_rows("english", "negative", count=5, start=20)
            + self._many_rows("nepali", "positive", count=5, start=40)
        )
        profile = build_length_profile(rows)
        target_row = self._row("target_neutral", "target text", "english", "neutral")

        target = assign_target_length(target_row, profile, seed=7, split_name="test")

        self.assertEqual(target.length_match_profile_key, "language=english")
        self.assertEqual(target.source_distribution_group, "language")

    def test_fallback_from_small_language_group_uses_global(self) -> None:
        rows = self._many_rows("english", "positive", count=7) + self._many_rows(
            "nepali", "positive", count=3, start=20
        )
        profile = build_length_profile(rows)
        target_row = self._row("target_nepali_negative", "target text", "nepali", "negative")

        target = assign_target_length(target_row, profile, seed=7, split_name="test")

        self.assertEqual(target.length_match_profile_key, GLOBAL_PROFILE_KEY)
        self.assertEqual(target.source_distribution_group, "global")

    def test_build_length_prompt_values_returns_expected_fields(self) -> None:
        target = LengthTarget(
            target_word_count=40,
            target_word_count_min=30,
            target_word_count_max=50,
            target_char_count=200,
            target_length_bucket="medium",
            length_match_mode="word_count",
            length_match_reference_split="train",
            length_match_profile_key="language=english|sentiment=positive",
            source_distribution_group="exact",
            row_generation_seed=123456,
        )

        values = build_length_prompt_values(target)

        self.assertEqual(values["target_word_count"], 40)
        self.assertEqual(values["target_word_count_min"], 30)
        self.assertEqual(values["target_word_count_max"], 50)
        self.assertEqual(values["target_char_count"], 200)
        self.assertEqual(values["target_length_bucket"], "medium")
        self.assertIn("30-50 words", values["length_instruction"])
        self.assertEqual(values["row_generation_seed"], 123456)

    def test_build_length_profile_records_distribution_profile_fields(self) -> None:
        row = self._row(
            "booking_1",
            "Great room. Slow wifi.",
            "english",
            "positive",
            metadata_json=json.dumps(
                {
                    "review_score": "8",
                    "upside_raw": "Great room.",
                    "downside_raw": "Slow wifi.",
                }
            ),
        )

        profile = build_length_profile((row,))
        observation = profile["groups"][GLOBAL_PROFILE_KEY]["observations"][0]

        self.assertEqual(observation["target_real_id"], "booking_1")
        self.assertEqual(observation["target_language"], "english")
        self.assertEqual(observation["target_sentiment"], "positive")
        self.assertEqual(observation["target_review_score"], 8.0)
        self.assertEqual(observation["target_score_bucket"], "positive")
        self.assertTrue(observation["target_upside_present"])
        self.assertTrue(observation["target_downside_present"])
        self.assertEqual(observation["target_upside_word_count"], 2)
        self.assertEqual(observation["target_downside_word_count"], 2)

    def test_assign_distribution_target_profile_is_deterministic(self) -> None:
        profile = build_length_profile(self._many_rows("english", "positive", count=8))
        target_row = self._row("target_1", "target text", "english", "positive")

        first = assign_distribution_target_profile(target_row, profile, seed=123, split_name="test")
        second = assign_distribution_target_profile(target_row, profile, seed=123, split_name="test")

        self.assertEqual(first, second)
        self.assertIsInstance(first, DistributionTargetProfile)
        self.assertEqual(first.distribution_match_mode, EMPIRICAL_DISTRIBUTION_MODE)
        self.assertEqual(first.length_match_profile_key, "language=english|sentiment=positive")
        self.assertIsNotNone(first.distribution_profile_id)

    def test_build_distribution_prompt_values_adds_natural_guidance(self) -> None:
        target = self._distribution_target(target_word_count=40, target_char_count=180, target_sentence_count=3)

        values = build_distribution_prompt_values(target)

        self.assertEqual(values["target_word_count"], 40)
        self.assertEqual(values["target_word_count_min"], 30)
        self.assertEqual(values["target_word_count_max"], 50)
        self.assertEqual(values["target_char_count"], 180)
        self.assertEqual(values["distribution_profile_id"], "real_1")
        self.assertIn("roughly 30-50 words", values["length_instruction"])
        self.assertIn("about 3 sentence", values["distribution_instruction"])

    def test_distribution_gate_passes_for_close_output(self) -> None:
        target = self._distribution_target(target_word_count=8, target_char_count=46, target_sentence_count=2)

        result = evaluate_distribution_gate(
            target,
            generated_text="one two three four. five six seven eight.",
            generated_sentiment="positive",
        )

        self.assertTrue(result.passed)
        self.assertEqual(result.reason, "pass")
        self.assertTrue(result.metadata["distribution_gate_pass"])
        self.assertEqual(result.metadata["generated_word_count"], 8)
        self.assertEqual(result.metadata["generated_sentence_count"], 2)

    def test_distribution_gate_fails_for_mismatched_length(self) -> None:
        target = self._distribution_target(target_word_count=40, target_char_count=220, target_sentence_count=4)

        result = evaluate_distribution_gate(target, generated_text="tiny", generated_sentiment="positive")

        self.assertFalse(result.passed)
        self.assertIn("word_count", result.reason)
        self.assertIn("char_count", result.reason)
        self.assertGreater(result.distance, 0)

    def test_distribution_gate_enforces_section_presence_when_generated_schema_has_sections(self) -> None:
        target = self._distribution_target(
            target_word_count=4,
            target_char_count=22,
            target_sentence_count=1,
            target_upside_present=True,
            target_downside_present=True,
        )

        passed = evaluate_distribution_gate(
            target,
            generated_text="good view bad wifi",
            generated_sentiment="positive",
            generated_payload={"upside_raw": "good view", "downside_raw": "bad wifi"},
        )
        failed = evaluate_distribution_gate(
            target,
            generated_text="good view bad wifi",
            generated_sentiment="positive",
            generated_payload={"upside_raw": "good view", "downside_raw": ""},
        )

        self.assertTrue(passed.passed)
        self.assertTrue(passed.metadata["distribution_gate_section_presence_checked"])
        self.assertFalse(failed.passed)
        self.assertIn("downside_presence", failed.reason)

    def _many_rows(
        self,
        language: str,
        sentiment: str,
        *,
        count: int,
        start: int = 0,
    ) -> tuple[SimpleNamespace, ...]:
        rows = []
        for offset in range(count):
            index = start + offset
            word_count = 5 + index
            rows.append(
                self._row(
                    f"{language}_{sentiment}_{index}",
                    " ".join(f"w{item}" for item in range(word_count)),
                    language,
                    sentiment,
                )
            )
        return tuple(rows)

    def _rows(self, *items: tuple[str, str, str, str]) -> tuple[SimpleNamespace, ...]:
        return tuple(self._row(review_id, text, language, sentiment) for review_id, text, language, sentiment in items)

    def _row(
        self,
        review_id: str,
        text: str,
        language: str,
        sentiment: str,
        metadata_json: str | None = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            review_id=review_id,
            text=text,
            language=language,
            sentiment=sentiment,
            domain="movie_reviews",
            split="train",
            metadata_json=metadata_json,
        )

    def _distribution_target(
        self,
        *,
        target_word_count: int,
        target_char_count: int,
        target_sentence_count: int,
        target_upside_present: bool | None = None,
        target_downside_present: bool | None = None,
    ) -> DistributionTargetProfile:
        return DistributionTargetProfile(
            target_real_id="real_1",
            target_language="english",
            target_sentiment="positive",
            target_char_count=target_char_count,
            target_word_count=target_word_count,
            target_sentence_count=target_sentence_count,
            target_review_score=8.0,
            target_score_bucket="positive",
            target_upside_present=target_upside_present,
            target_downside_present=target_downside_present,
            target_upside_char_count=None,
            target_downside_char_count=None,
            target_upside_word_count=None,
            target_downside_word_count=None,
            distribution_match_mode=EMPIRICAL_DISTRIBUTION_MODE,
            distribution_profile_id="real_1",
            length_match_reference_split="train",
            length_match_profile_key="language=english|sentiment=positive",
            source_distribution_group="exact",
            row_generation_seed=123456,
            tolerances=DistributionMatchTolerances(),
        )


if __name__ == "__main__":
    unittest.main()
