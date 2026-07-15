from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.generation.runner import count_words_chars_for_generated_review
from unified_baseline.runtime.local_generation import compute_generated_token_metadata


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    all_special_ids = [0, 1, 2]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [100 + index for index, _token in enumerate(str(text).split())]}


class GenerationTokenMetadataTests(unittest.TestCase):
    def test_decoder_only_full_sequence_counts_new_tokens(self) -> None:
        input_ids = np.array([[100 + index for index in range(10)]])
        generated = np.array([[100 + index for index in range(10)] + [200 + index for index in range(15)]])

        continuation, metadata = compute_generated_token_metadata(
            generated_sequences=generated,
            input_ids=input_ids,
            tokenizer=_FakeTokenizer(),
            max_new_tokens=512,
        )

        self.assertEqual(continuation.tolist(), [[200 + index for index in range(15)]])
        self.assertEqual(metadata["input_token_count"], 10)
        self.assertEqual(metadata["total_sequence_token_count"], 25)
        self.assertEqual(metadata["output_token_count"], 15)
        self.assertEqual(metadata["max_new_tokens_used"], 512)
        self.assertFalse(metadata["hit_token_cap"])

    def test_padded_full_sequence_counts_tokens_not_width(self) -> None:
        input_ids = np.array([[100 + index for index in range(10)]])
        generated_values = [100 + index for index in range(10)] + [200 + index for index in range(15)]
        generated_values.extend([0] * (522 - len(generated_values)))
        generated = np.array([generated_values])

        continuation, metadata = compute_generated_token_metadata(
            generated_sequences=generated,
            input_ids=input_ids,
            tokenizer=_FakeTokenizer(),
            max_new_tokens=512,
        )

        self.assertEqual(continuation.shape[-1], 512)
        self.assertEqual(metadata["input_token_count"], 10)
        self.assertEqual(metadata["total_sequence_token_count"], 25)
        self.assertEqual(metadata["output_token_count"], 15)
        self.assertNotEqual(metadata["output_token_count"], metadata["max_new_tokens_used"])
        self.assertFalse(metadata["hit_token_cap"])

    def test_output_only_padded_sequence_counts_generated_non_padding(self) -> None:
        input_ids = np.array([[100 + index for index in range(10)]])
        generated_only_values = [300 + index for index in range(40)] + [0] * (512 - 40)
        generated_only = np.array([generated_only_values])

        _continuation, metadata = compute_generated_token_metadata(
            generated_sequences=generated_only,
            input_ids=input_ids,
            tokenizer=_FakeTokenizer(),
            max_new_tokens=512,
        )

        self.assertEqual(metadata["generated_sequence_return_type"], "output_only_or_unknown")
        self.assertEqual(metadata["output_token_count"], 40)
        self.assertEqual(metadata["total_sequence_token_count"], 40)
        self.assertFalse(metadata["hit_token_cap"])

    def test_short_decoded_text_fallback_keeps_hit_token_cap_false_without_stale_warning(self) -> None:
        input_ids = np.array([[100 + index for index in range(10)]])
        generated = np.array([[100 + index for index in range(10)] + [200 + index for index in range(512)]])

        _continuation, metadata = compute_generated_token_metadata(
            generated_sequences=generated,
            input_ids=input_ids,
            tokenizer=_FakeTokenizer(),
            max_new_tokens=512,
            decoded_output_text="short decoded text",
        )

        self.assertEqual(metadata["direct_output_token_count"], 512)
        self.assertEqual(metadata["output_token_count_from_text"], 3)
        self.assertEqual(metadata["output_token_count"], 3)
        self.assertNotIn("token_count_warning", metadata)
        self.assertFalse(metadata["hit_token_cap"])

    def test_token_count_warning_present_when_final_count_disagrees_meaningfully(self) -> None:
        input_ids = np.array([[100 + index for index in range(10)]])
        generated = np.array([[100 + index for index in range(10)] + [200 + index for index in range(100)]])

        _continuation, metadata = compute_generated_token_metadata(
            generated_sequences=generated,
            input_ids=input_ids,
            tokenizer=_FakeTokenizer(),
            max_new_tokens=512,
            decoded_output_text="short decoded text",
        )

        self.assertEqual(metadata["direct_output_token_count"], 100)
        self.assertEqual(metadata["output_token_count_from_text"], 3)
        self.assertEqual(metadata["output_token_count"], 100)
        self.assertEqual(metadata["token_count_warning"], "output_token_count_disagrees_with_text_retokenized_count")

    def test_near_cap_real_generation_sets_hit_token_cap_true(self) -> None:
        input_ids = np.array([[101]])
        generated = np.array([[101] + [201 + index for index in range(510)] + [0, 0]])

        _continuation, metadata = compute_generated_token_metadata(
            generated_sequences=generated,
            input_ids=input_ids,
            tokenizer=_FakeTokenizer(),
            max_new_tokens=512,
        )

        self.assertEqual(metadata["output_token_count"], 510)
        self.assertTrue(metadata["hit_token_cap"])

    def test_actual_word_and_char_counts_populated_for_accepted_text(self) -> None:
        counts = count_words_chars_for_generated_review("Lovely hotel with kind staff.")

        self.assertEqual(counts["actual_word_count"], 5)
        self.assertEqual(counts["actual_char_count"], 29)
        self.assertEqual(counts["text_source"], "text")

    def test_structured_review_sections_yield_nonzero_counts(self) -> None:
        counts = count_words_chars_for_generated_review(
            {
                "upside": "Great location and staff.",
                "downside": "Breakfast was limited.",
                "review_score": 7,
            }
        )

        self.assertEqual(counts["text"], "Great location and staff.\nBreakfast was limited.")
        self.assertEqual(counts["actual_word_count"], 7)
        self.assertGreater(counts["actual_char_count"], 0)
        self.assertEqual(counts["text_source"], "structured_sections")


if __name__ == "__main__":
    unittest.main()
