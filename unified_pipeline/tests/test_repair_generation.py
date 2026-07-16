from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline import repair_generation as rg
from unified_baseline import repair_manifest as rm
from unified_baseline.artifacts import ArtifactPaths
from unified_baseline.data.schema import GENERATED_COLUMNS, load_generated_rows


class RepairGenerationTests(unittest.TestCase):
    def test_successful_integrity_repair_preserves_untouched_rows_and_no_downstream_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            result = rg.run_repair_generation(
                **fx.run_kwargs(),
                generator=self._sequence_generator([self._ten_words("fresh")]),
            )

            self.assertEqual(result.outcome, "success")
            self.assertEqual(result.completed_count, 1)
            new_artifacts = ArtifactPaths(result.output_path)
            rows = list(load_generated_rows(new_artifacts.generated_train_clean))
            self.assertEqual([row.review_id for row in rows], ["gen_train_h1", "gen_train_h2"])
            self.assertEqual(rows[0].to_dict(), fx.parent_train_rows()[0])
            self.assertEqual(rows[1].text, self._ten_words("fresh"))
            self.assertFalse(new_artifacts.integrity_dir.exists())
            self.assertFalse(new_artifacts.detector_dir.exists())
            self.assertFalse(new_artifacts.eval_inputs_dir.exists())

    def test_ratio_closest_and_overlapping_reasons_use_original_interval(self) -> None:
        for rule in ("ratio", "closest", "overlap"):
            with self.subTest(rule=rule), tempfile.TemporaryDirectory() as tmpdir:
                fx = self._fixture(Path(tmpdir), rule=rule)
                result = rg.run_repair_generation(
                    **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=2)),
                    generator=self._sequence_generator([
                        "one two three four",
                        "one two three four five",
                    ]),
                )
                self.assertEqual(result.outcome, "success")
                attempts = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)
                self.assertIn("outside_original_allowed_word_interval", attempts[0]["rejection_reasons"])
                self.assertEqual(attempts[0]["allowed_word_count_min"], 5)
                self.assertEqual(attempts[0]["allowed_word_count_max"], 15)
                self.assertTrue(attempts[1]["selected_as_canonical_replacement"])

    def test_rejects_invalid_outputs_and_aggregates_unresolved_without_canonical_merge(self) -> None:
        cases = [
            ("blank", ["   "], "blank_output"),
            ("parse", [""], "parse_failure"),
            ("wrong_language", ["यो राम्रो छ"], "wrong_language"),
            ("wrapper", ['{"Review": "wrapped text", "Review_Score": 5}'], "wrapper_invalid"),
            ("own_original", ["invalid duplicate text"], "reproduces_original_invalid_text"),
            ("human_collision", ["human collision text"], "text_collision:human"),
            ("untouched_collision", ["untouched text"], "text_collision:untouched_generated"),
        ]
        for name, outputs, expected_reason in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                fx = self._fixture(Path(tmpdir), rule="integrity", human_text="human collision text")
                result = rg.run_repair_generation(
                    **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=1)),
                    generator=self._sequence_generator(outputs),
                )
                self.assertEqual(result.outcome, "failed")
                self.assertEqual(result.unresolved, ("train:gen_train_h2",))
                self.assertFalse((result.output_path / "generation" / "generated_train_clean.csv").exists())
                attempt = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)[0]
                self.assertTrue(any(reason.startswith(expected_reason) for reason in attempt["rejection_reasons"]))

    def test_collision_between_two_accepted_replacements_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="two_targets")
            result = rg.run_repair_generation(
                **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=1)),
                generator=self._sequence_generator([self._ten_words("shared"), self._ten_words("shared")]),
            )
            self.assertEqual(result.outcome, "failed")
            self.assertEqual(result.unresolved, ("train:gen_train_h3",))
            attempts = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)
            self.assertTrue(attempts[0]["selected_as_canonical_replacement"])
            self.assertTrue(any(reason.startswith("text_collision:replacement") for reason in attempts[1]["rejection_reasons"]))

    def test_deterministic_retry_seeds_attempt_exhaustion_and_no_budget_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio")
            result = rg.run_repair_generation(
                **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=2)),
                generator=self._sequence_generator(["too short", "still short"]),
            )
            self.assertEqual(result.outcome, "failed")
            attempts = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)
            self.assertEqual(len(attempts), 2)
            self.assertNotEqual(attempts[0]["seed"], attempts[1]["seed"])
            self.assertEqual(attempts[0]["attempt_number"], 1)
            self.assertEqual(attempts[1]["attempt_number"], 2)

    def test_checkpoint_restart_skips_completed_and_matches_uninterrupted_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            fx1 = self._fixture(base / "restart", rule="two_targets")
            with self.assertRaises(rg.RepairGenerationError):
                rg.run_repair_generation(
                    **fx1.run_kwargs(),
                    generator=self._sequence_generator([self._ten_words("first"), self._ten_words("second")]),
                    stop_after_accepts=1,
                )
            resumed = rg.run_repair_generation(
                **fx1.run_kwargs(),
                generator=self._sequence_generator([self._ten_words("second")]),
            )

            fx2 = self._fixture(base / "fresh", rule="two_targets")
            fresh = rg.run_repair_generation(
                **fx2.run_kwargs(),
                generator=self._sequence_generator([self._ten_words("first"), self._ten_words("second")]),
            )

            self.assertEqual(
                (resumed.output_path / "generation" / "generated_train_clean.csv").read_bytes(),
                (fresh.output_path / "generation" / "generated_train_clean.csv").read_bytes(),
            )
            checkpoint = json.loads((resumed.output_path / "generation" / rg.CHECKPOINT_NAME).read_text())
            self.assertEqual(checkpoint["completed_count"], 2)

    def test_checkpoint_manifest_parent_and_output_safety_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            with self.assertRaises(rg.RepairGenerationError):
                rg.dry_run_repair_generation(**fx.dry_kwargs(cell_id="english_llama31"))

            with self.assertRaises(rg.RepairGenerationError):
                rg.dry_run_repair_generation(**fx.dry_kwargs(repair_output_root=fx.parent_output_root))

            manifest = json.loads(fx.manifest_path.read_text())
            manifest["target_counts"]["total"] = 999
            fx.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(rg.RepairGenerationError):
                rg.dry_run_repair_generation(**fx.dry_kwargs())

        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            rows = self._read_csv(fx.parent_run / "generation" / "generated_train_clean.csv")
            rows[0]["text"] = "mutated parent"
            self._write_csv(fx.parent_run / "generation" / "generated_train_clean.csv", rows[0].keys(), rows)
            with self.assertRaises(rg.RepairGenerationError):
                rg.dry_run_repair_generation(**fx.dry_kwargs())

        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            with self.assertRaises(rg.RepairGenerationError):
                rg.run_repair_generation(
                    **fx.run_kwargs(),
                    generator=self._sequence_generator([self._ten_words("first")]),
                    stop_after_accepts=1,
                )
            checkpoint = json.loads((fx.repair_run / "generation" / rg.CHECKPOINT_NAME).read_text())
            checkpoint["manifest_sha256"] = "bad"
            (fx.repair_run / "generation" / rg.CHECKPOINT_NAME).write_text(json.dumps(checkpoint), encoding="utf-8")
            with self.assertRaises(rg.RepairGenerationError):
                rg.run_repair_generation(**fx.run_kwargs(), generator=self._sequence_generator(["second"]))

    def test_dry_run_no_writes_and_reports_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio")
            result = rg.dry_run_repair_generation(**fx.dry_kwargs())
            self.assertEqual(result.target_counts["total"], 1)
            self.assertEqual(result.untouched_counts["train"], 1)
            self.assertFalse(fx.repair_output_root.exists())

    def test_production_adapter_resolves_qwen_reuses_backend_and_passes_repair_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio", backend="qwen3")
            calls = []
            ten_words = self._ten_words

            class Backend:
                name = "qwen3"
                mode = "local_transformers"

                def inspect_prompt_token_budget(self, messages, *, thinking_enabled=False):
                    del messages, thinking_enabled
                    return SimpleNamespace(prompt_token_count=64, context_window=4096)

                def count_text_tokens(self, text):
                    return len(str(text).split()) * 2

                def generate(self, request):
                    calls.append(request)
                    return ten_words("repair")

            with patch.object(rg, "get_generation_backend", return_value=Backend()) as loader:
                generator = rg.build_production_repair_generator(**fx.dry_kwargs())
                try:
                    result = rg.run_repair_generation(**fx.run_kwargs(), generator=generator)
                finally:
                    generator.close()

            self.assertEqual(result.outcome, "success")
            loader.assert_called_once()
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].generator_backend, "qwen3")
            self.assertEqual(calls[0].prompt_name, "prompt")
            self.assertEqual(calls[0].prompt_version, "v1")
            self.assertEqual(calls[0].temperature, 0.7)
            self.assertEqual(calls[0].top_p, 0.95)
            self.assertEqual(calls[0].max_new_tokens, 512)
            self.assertEqual(calls[0].seed, self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)[0]["seed"])
            attempt = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)[0]
            self.assertEqual(attempt["requested_parent_max_new_tokens"], 512)
            self.assertEqual(attempt["effective_target_aware_max_new_tokens"], 512)
            self.assertEqual(attempt["prompt_token_count"], 64)

    def test_production_adapter_resolves_llama_without_real_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio", backend="llama31", cell_id="nepali_fs2_llama31")

            class Backend:
                name = "llama31"
                mode = "local_transformers"

                def generate(self, request):
                    return self.name

            with patch.object(rg, "get_generation_backend", return_value=Backend()) as loader:
                generator = rg.build_production_repair_generator(**fx.dry_kwargs(cell_id="nepali_fs2_llama31"))
                generator.close()

            loader.assert_called_once()
            self.assertEqual(generator.backend.name, "llama31")

    def test_long_target_receives_target_aware_budget_without_changing_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio", backend="qwen3", target_words=548)
            calls = []

            class Backend:
                name = "qwen3"
                mode = "local_transformers"

                def inspect_prompt_token_budget(self, messages, *, thinking_enabled=False):
                    del messages, thinking_enabled
                    return SimpleNamespace(prompt_token_count=128, context_window=4096)

                def count_text_tokens(self, text):
                    return len(str(text).split()) * 2

                def generate(self, request):
                    calls.append(request)
                    return " ".join(f"repair{i}" for i in range(548))

            with patch.object(rg, "get_generation_backend", return_value=Backend()):
                generator = rg.build_production_repair_generator(**fx.dry_kwargs())
                try:
                    result = rg.run_repair_generation(**fx.run_kwargs(), generator=generator)
                finally:
                    generator.close()

            self.assertEqual(result.outcome, "success")
            self.assertEqual(len(calls), 1)
            self.assertGreater(calls[0].max_new_tokens, 512)
            self.assertEqual(calls[0].temperature, 0.7)
            self.assertEqual(calls[0].top_p, 0.95)
            attempt = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)[0]
            self.assertEqual(attempt["target_word_count"], 548)
            self.assertEqual(attempt["allowed_word_count_min"], 438)
            self.assertEqual(attempt["allowed_word_count_max"], 658)
            self.assertEqual(attempt["effective_target_aware_max_new_tokens"], calls[0].max_new_tokens)

    def test_target_aware_budget_context_overflow_fails_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio", backend="qwen3", target_words=548)
            calls = []

            class Backend:
                name = "qwen3"
                mode = "local_transformers"

                def inspect_prompt_token_budget(self, messages, *, thinking_enabled=False):
                    del messages, thinking_enabled
                    return SimpleNamespace(prompt_token_count=900, context_window=1000)

                def count_text_tokens(self, text):
                    return len(str(text).split()) * 2

                def generate(self, request):
                    calls.append(request)
                    return "should not run"

            with patch.object(rg, "get_generation_backend", return_value=Backend()):
                generator = rg.build_production_repair_generator(**fx.dry_kwargs())
                try:
                    with self.assertRaises(rg.RepairGenerationError):
                        rg.run_repair_generation(**fx.run_kwargs(), generator=generator)
                finally:
                    generator.close()
            self.assertEqual(calls, [])

    def test_production_adapter_retries_restart_and_validation_before_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            fx = self._fixture(base / "restart", rule="ratio", backend="qwen35")
            calls = []
            ten_words = self._ten_words

            class Backend:
                name = "qwen35"
                mode = "local_transformers"

                def inspect_prompt_token_budget(self, messages, *, thinking_enabled=False):
                    del messages, thinking_enabled
                    return SimpleNamespace(prompt_token_count=64, context_window=4096)

                def count_text_tokens(self, text):
                    return len(str(text).split()) * 2

                def generate(self, request):
                    calls.append(request)
                    if len(calls) == 1:
                        return "too short"
                    return ten_words("repair")

            with patch.object(rg, "get_generation_backend", return_value=Backend()) as loader:
                generator = rg.build_production_repair_generator(**fx.dry_kwargs())
                try:
                    result = rg.run_repair_generation(
                        **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=2)),
                        generator=generator,
                    )
                finally:
                    generator.close()

            self.assertEqual(result.outcome, "success")
            loader.assert_called_once()
            self.assertEqual(len(calls), 2)
            self.assertNotEqual(calls[0].seed, calls[1].seed)
            attempts = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)
            self.assertEqual([row["attempt_number"] for row in attempts], [1, 2])
            self.assertEqual([request.seed for request in calls], [row["seed"] for row in attempts])

            manifest = json.loads(fx.manifest_path.read_text())
            manifest["generator"]["backend"] = "llama31"
            manifest.pop("manifest_sha256", None)
            manifest["manifest_sha256"] = rg._digest_json(manifest)
            fx.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(rg, "get_generation_backend") as bad_loader:
                with self.assertRaises(rg.RepairGenerationError):
                    rg.build_production_repair_generator(**fx.dry_kwargs())
                bad_loader.assert_not_called()

    def test_length_feedback_retry_prompt_metadata_and_stop_after_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio", backend="qwen3")
            calls = []
            ten_words = self._ten_words

            class Backend:
                name = "qwen3"
                mode = "local_transformers"

                def inspect_prompt_token_budget(self, messages, *, thinking_enabled=False):
                    del thinking_enabled
                    calls.append(tuple(message.content for message in messages))
                    return SimpleNamespace(prompt_token_count=64, context_window=4096)

                def count_text_tokens(self, text):
                    return len(str(text).split()) * 2

                def generate(self, request):
                    if len(calls) == 1:
                        return "too short"
                    return ten_words("repair")

            with patch.object(rg, "get_generation_backend", return_value=Backend()):
                generator = rg.build_production_repair_generator(**fx.dry_kwargs())
                try:
                    result = rg.run_repair_generation(
                        **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=5)),
                        generator=generator,
                    )
                finally:
                    generator.close()

            self.assertEqual(result.outcome, "success")
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1][:-1])
            self.assertNotIn("Length-control retry", "\n".join(calls[0]))
            feedback = calls[1][-1]
            self.assertIn("Length-control retry", feedback)
            self.assertIn("previous valid draft was 2 words", feedback)
            self.assertIn("too short", feedback)
            self.assertIn("about 10 words", feedback)
            self.assertIn("within 5-15 words", feedback)
            self.assertIn("Preserve the requested sentiment/rating", feedback)
            self.assertIn("<previous_draft>\ntoo short\n</previous_draft>", feedback)
            attempts = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)
            self.assertEqual(len(attempts), 2)
            self.assertEqual(attempts[1]["retry_feedback_direction"], "expand")
            self.assertEqual(attempts[1]["retry_feedback_previous_word_count"], 2)
            self.assertEqual(attempts[1]["retry_feedback_target_word_count"], 10)
            self.assertEqual(attempts[1]["retry_feedback_allowed_word_count_min"], 5)
            self.assertEqual(attempts[1]["retry_feedback_allowed_word_count_max"], 15)
            self.assertEqual(attempts[1]["retry_feedback_template_language"], "english")
            self.assertEqual(attempts[1]["retry_feedback_template_version"], rg.LENGTH_FEEDBACK_TEMPLATE_VERSION)
            provenance = json.loads((result.output_path / "config" / rg.PROVENANCE_NAME).read_text())
            self.assertTrue(provenance["length_feedback_retry"]["enabled"])
            self.assertEqual(provenance["length_feedback_retry"]["attempt_budget"], 5)

    def test_length_feedback_shorten_repeated_feedback_and_seed_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio", backend="qwen3")
            calls = []

            class Backend:
                name = "qwen3"
                mode = "local_transformers"

                def inspect_prompt_token_budget(self, messages, *, thinking_enabled=False):
                    del thinking_enabled
                    calls.append(tuple(message.content for message in messages))
                    return SimpleNamespace(prompt_token_count=64, context_window=4096)

                def count_text_tokens(self, text):
                    return len(str(text).split()) * 2

                def generate(self, request):
                    return " ".join(f"long{i}" for i in range(20))

            with patch.object(rg, "get_generation_backend", return_value=Backend()):
                generator = rg.build_production_repair_generator(**fx.dry_kwargs())
                try:
                    result = rg.run_repair_generation(
                        **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=3)),
                        generator=generator,
                    )
                finally:
                    generator.close()

            self.assertEqual(result.outcome, "failed")
            self.assertEqual(len(calls), 3)
            self.assertNotIn("Length-control retry", "\n".join(calls[0]))
            self.assertIn("previous valid draft was 20 words", calls[1][-1])
            self.assertIn("too long", calls[1][-1])
            self.assertIn("previous valid draft was 20 words", calls[2][-1])
            attempts = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)
            self.assertEqual([row["attempt_number"] for row in attempts], [1, 2, 3])
            self.assertEqual([row["retry_feedback_direction"] for row in attempts], [None, "shorten", "shorten"])
            expected_seeds = [
                rm.repair_seed(
                    base_seed=123,
                    matrix_cell_id="cell",
                    split="train",
                    review_id="gen_train_h2",
                    repair_version="repair_v1",
                    repair_round=1,
                    repair_attempt_number=attempt,
                )
                for attempt in (1, 2, 3)
            ]
            self.assertEqual([row["seed"] for row in attempts], expected_seeds)

    def test_parse_language_and_collision_retries_use_authoritative_paths(self) -> None:
        cases = [
            ("parse", "", "Length-control retry"),
            ("language", "यो राम्रो छ", "Length-control retry"),
            ("collision", "human collision text", "substantively distinct"),
        ]
        for name, first_output, forbidden_text in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                fx = self._fixture(Path(tmpdir), rule="ratio", backend="qwen3", human_text="human collision text")
                calls = []

                class Backend:
                    name = "qwen3"
                    mode = "local_transformers"

                    def inspect_prompt_token_budget(self, messages, *, thinking_enabled=False):
                        del thinking_enabled
                        calls.append(tuple(message.content for message in messages))
                        return SimpleNamespace(prompt_token_count=64, context_window=4096)

                    def count_text_tokens(self, text):
                        return len(str(text).split()) * 2

                    def generate(self, request):
                        return first_output

                with patch.object(rg, "get_generation_backend", return_value=Backend()):
                    generator = rg.build_production_repair_generator(**fx.dry_kwargs())
                    try:
                        rg.run_repair_generation(
                            **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=2)),
                            generator=generator,
                        )
                    finally:
                        generator.close()

                self.assertEqual(len(calls), 2)
                retry_prompt = calls[1][-1] if len(calls[1]) > len(calls[0]) else ""
                if name == "collision":
                    self.assertIn(forbidden_text, retry_prompt)
                    self.assertIn("within 5-15 words", retry_prompt)
                else:
                    self.assertNotIn(forbidden_text, retry_prompt)

    def test_nepali_prompt_language_feedback_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio", backend="llama31", cell_id="nepali_fs2_llama31")
            prompt = json.loads((fx.tmp / "configs" / "prompt.json").read_text())
            prompt["system_prompt"] = {"nepali": "नेपालीमा समीक्षा लेख्नुहोस्।"}
            prompt["user_prompt_templates"] = {
                "positive": {"nepali": "सकारात्मक समीक्षा लेख्नुहोस्। {length_instruction}"},
                "negative": {"nepali": "नकारात्मक समीक्षा लेख्नुहोस्। {length_instruction}"},
            }
            (fx.tmp / "configs" / "prompt.json").write_text(json.dumps(prompt), encoding="utf-8")
            matrix = json.loads(fx.matrix_path.read_text())
            matrix["cells"][0]["language"] = "nepali"
            fx.matrix_path.write_text(json.dumps(matrix), encoding="utf-8")
            manifest = json.loads(fx.manifest_path.read_text())
            manifest["parent_matrix_sha256"] = rg._sha256_file(fx.matrix_path)
            manifest.pop("manifest_sha256", None)
            manifest["manifest_sha256"] = rg._digest_json(manifest)
            fx.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            calls = []

            class Backend:
                name = "llama31"
                mode = "local_transformers"

                def inspect_prompt_token_budget(self, messages, *, thinking_enabled=False):
                    del thinking_enabled
                    calls.append(tuple(message.content for message in messages))
                    return SimpleNamespace(prompt_token_count=64, context_window=4096)

                def count_text_tokens(self, text):
                    return len(str(text).split()) * 2

                def generate(self, request):
                    if len(calls) == 1:
                        return "एक दुई"
                    return " ".join(f"शब्द{i}" for i in range(10))

            with patch.object(rg, "get_generation_backend", return_value=Backend()):
                generator = rg.build_production_repair_generator(**fx.dry_kwargs(cell_id="nepali_fs2_llama31"))
                try:
                    result = rg.run_repair_generation(
                        **fx.run_kwargs(
                            cell_id="nepali_fs2_llama31",
                            config=rg.RepairGenerationConfig(attempt_budget=2),
                        ),
                        generator=generator,
                    )
                finally:
                    generator.close()

            self.assertIn("लम्बाइ-नियन्त्रण", calls[1][-1])
            attempts = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)
            self.assertEqual(attempts[1]["retry_feedback_template_language"], "nepali")

    def test_round2_continues_only_unresolved_and_preserves_round1_replacements(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="two_targets")
            first_text = self._ten_words("first")
            round1 = rg.run_repair_generation(
                **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=5)),
                generator=self._sequence_generator([first_text, "short", "short", "short", "short", "short"]),
            )
            self.assertEqual(round1.outcome, "failed")
            self.assertEqual(round1.unresolved, ("train:gen_train_h3",))
            round1_checkpoint = json.loads((fx.repair_run / "generation" / rg.CHECKPOINT_NAME).read_text())
            round1_completed = list(round1_checkpoint["completed"])
            calls = []

            def generate(entry, seed, attempt_number, retry_context=None):
                calls.append((entry["review_id"], seed, attempt_number, dict(retry_context or {})))
                return self._ten_words("second")

            round2_config = rg.RepairGenerationConfig(repair_round=2, attempt_budget=5)
            dry = rg.dry_run_repair_generation(**fx.dry_kwargs(config=round2_config))
            self.assertEqual(dry.active_round_target_count, 1)
            self.assertEqual(dry.round_unresolved_counts, {"train": 1})
            result = rg.run_repair_generation(
                **fx.run_kwargs(config=round2_config),
                generator=generate,
            )

            self.assertEqual(result.outcome, "success")
            self.assertEqual([call[0] for call in calls], ["gen_train_h3"])
            self.assertEqual(calls[0][2], 6)
            self.assertEqual(calls[0][3]["previous_attempt_number"], 5)
            expected_seed = rm.repair_seed(
                base_seed=123,
                matrix_cell_id="cell",
                split="train",
                review_id="gen_train_h3",
                repair_version="repair_v1",
                repair_round=2,
                repair_attempt_number=1,
            )
            self.assertEqual(calls[0][1], expected_seed)
            attempts = self._read_jsonl(result.output_path / "generation" / rg.REPAIR_ATTEMPT_LOG)
            self.assertEqual([row["attempt_number"] for row in attempts[-2:]], [5, 6])
            self.assertEqual(attempts[-1]["repair_round"], 2)
            self.assertEqual(attempts[-1]["round_local_attempt_number"], 1)
            self.assertEqual(attempts[-1]["cumulative_attempt_number"], 6)
            checkpoint = json.loads((fx.repair_run / "generation" / rg.CHECKPOINT_NAME).read_text())
            self.assertEqual(checkpoint["completed"][0]["replacement_text"], round1_completed[0]["replacement_text"])
            self.assertEqual(checkpoint["completed"][0]["replacement_text_sha256"], round1_completed[0]["replacement_text_sha256"])

    def test_round2_rejects_config_drift_successful_cells_and_resumes_materialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="two_targets")
            rg.run_repair_generation(
                **fx.run_kwargs(config=rg.RepairGenerationConfig(attempt_budget=5)),
                generator=self._sequence_generator([self._ten_words("first"), "short", "short", "short", "short", "short"]),
            )
            bad_config = rg.RepairGenerationConfig(repair_round=2, attempt_budget=5, output_format="json")
            with self.assertRaises(rg.RepairGenerationError):
                rg.dry_run_repair_generation(**fx.dry_kwargs(config=bad_config))

            round2_config = rg.RepairGenerationConfig(repair_round=2, attempt_budget=5)
            with self.assertRaises(rg.RepairGenerationError):
                rg.run_repair_generation(
                    **fx.run_kwargs(config=round2_config),
                    generator=self._sequence_generator([self._ten_words("second")]),
                    stop_after_accepts=1,
                )
            attempts_after_interrupt = self._read_jsonl(fx.repair_run / "generation" / rg.REPAIR_ATTEMPT_LOG)
            resumed = rg.run_repair_generation(
                **fx.run_kwargs(config=round2_config),
                generator=self._sequence_generator(["should not be generated"]),
            )
            self.assertEqual(resumed.outcome, "success")
            attempts_after_resume = self._read_jsonl(fx.repair_run / "generation" / rg.REPAIR_ATTEMPT_LOG)
            self.assertEqual(attempts_after_resume, attempts_after_interrupt)

        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            rg.run_repair_generation(
                **fx.run_kwargs(),
                generator=self._sequence_generator([self._ten_words("done")]),
            )
            with self.assertRaises(rg.RepairGenerationError):
                rg.dry_run_repair_generation(**fx.dry_kwargs(config=rg.RepairGenerationConfig(repair_round=2)))

    def test_cli_dry_run_default_and_execute_flag_are_loader_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="ratio", backend="llama31", cell_id="nepali_fs2_llama31")
            argv = [
                "--parent-matrix", str(fx.matrix_path),
                "--manifest", str(fx.manifest_path),
                "--cell-id", "nepali_fs2_llama31",
                "--parent-output-root", str(fx.parent_output_root),
                "--repair-output-root", str(fx.repair_output_root),
            ]
            with patch.object(rg, "get_generation_backend") as loader:
                self.assertEqual(rg.main(argv), 0)
                loader.assert_not_called()
            with self.assertRaises(SystemExit):
                rg.main([*argv, "--dry-run", "--execute"])

    def test_candidate_augmentation_dry_run_is_loader_safe_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            repair = rg.run_repair_generation(
                **fx.run_kwargs(),
                generator=self._sequence_generator([self._ten_words("repair")]),
            )
            spec_path = self._write_augmentation_spec(
                fx,
                [
                    self._augmentation_entry(
                        review_id="gen_train_h2",
                        target=10,
                        minimum=5,
                        maximum=15,
                        direction="expand",
                        augmentation_min=12,
                    )
                ],
            )
            generated_before = (repair.output_path / "generation" / "generated_train_clean.csv").read_bytes()
            attempt_log = repair.output_path / "generation" / rg.AUGMENTATION_ATTEMPT_LOG
            with patch.object(rg, "get_generation_backend") as loader:
                dry = rg.dry_run_candidate_augmentation(
                    repo_root=fx.tmp,
                    parent_matrix=fx.matrix_path,
                    manifest_path=fx.manifest_path,
                    augmentation_spec_path=spec_path,
                    cell_id="cell",
                    parent_output_root=fx.parent_output_root,
                    repair_output_root=fx.repair_output_root,
                )
                loader.assert_not_called()
            self.assertEqual(dry.target_counts, {"train": 1})
            self.assertFalse(attempt_log.exists())
            self.assertEqual((repair.output_path / "generation" / "generated_train_clean.csv").read_bytes(), generated_before)

    def test_candidate_augmentation_enforces_directional_constraints_and_no_canonical_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            repair = rg.run_repair_generation(
                **fx.run_kwargs(),
                generator=self._sequence_generator([self._ten_words("repair")]),
            )
            spec_path = self._write_augmentation_spec(
                fx,
                [
                    self._augmentation_entry(
                        review_id="gen_train_h2",
                        target=10,
                        minimum=5,
                        maximum=15,
                        direction="expand",
                        augmentation_min=12,
                    )
                ],
            )
            generated_before = (repair.output_path / "generation" / "generated_train_clean.csv").read_bytes()
            calls: list[dict] = []

            def generator(entry, seed, attempt, retry_context=None):
                calls.append({"entry": entry, "seed": seed, "attempt": attempt, "retry_context": retry_context})
                if attempt == 1:
                    return " ".join(f"short{index}" for index in range(11))
                return " ".join(f"enough{index}" for index in range(12))

            result = rg.run_candidate_augmentation(
                repo_root=fx.tmp,
                parent_matrix=fx.matrix_path,
                manifest_path=fx.manifest_path,
                augmentation_spec_path=spec_path,
                cell_id="cell",
                parent_output_root=fx.parent_output_root,
                repair_output_root=fx.repair_output_root,
                config=rg.AugmentationGenerationConfig(attempt_budget=5),
                generator=generator,
            )
            self.assertEqual(result.outcome, "success")
            self.assertEqual(result.accepted_count, 1)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0]["retry_context"]["direction"], "expand")
            self.assertIsNone(calls[0]["retry_context"]["previous_word_count"])
            self.assertEqual(calls[1]["retry_context"]["direction"], "expand")
            self.assertEqual(calls[1]["retry_context"]["previous_word_count"], 11)
            attempts = self._read_jsonl(repair.output_path / "generation" / rg.AUGMENTATION_ATTEMPT_LOG)
            self.assertIn("below_augmentation_min_word_count", attempts[0]["rejection_reasons"])
            self.assertTrue(attempts[1]["selected_as_augmentation_candidate"])
            self.assertEqual((repair.output_path / "generation" / "generated_train_clean.csv").read_bytes(), generated_before)

    def test_candidate_augmentation_distinct_collision_restart_and_failure_continue(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="two_targets")
            repair = rg.run_repair_generation(
                **fx.run_kwargs(),
                generator=self._sequence_generator([self._ten_words("repair2"), self._ten_words("repair3")]),
            )
            spec_path = self._write_augmentation_spec(
                fx,
                [
                    self._augmentation_entry(
                        review_id="gen_train_h2",
                        target=10,
                        minimum=5,
                        maximum=15,
                        direction="distinct",
                    ),
                    self._augmentation_entry(
                        review_id="gen_train_h3",
                        target=10,
                        minimum=5,
                        maximum=15,
                        direction="shorten",
                        augmentation_max=14,
                    ),
                ],
                total=2,
            )
            outputs = [self._ten_words("repair2")] * 5 + [" ".join(f"ok{index}" for index in range(14))]
            result = rg.run_candidate_augmentation(
                repo_root=fx.tmp,
                parent_matrix=fx.matrix_path,
                manifest_path=fx.manifest_path,
                augmentation_spec_path=spec_path,
                cell_id="cell",
                parent_output_root=fx.parent_output_root,
                repair_output_root=fx.repair_output_root,
                config=rg.AugmentationGenerationConfig(attempt_budget=5),
                generator=self._sequence_generator(outputs),
            )
            self.assertEqual(result.outcome, "failed")
            self.assertEqual(result.unresolved, ("train:gen_train_h2",))
            checkpoint = json.loads((repair.output_path / "generation" / rg.AUGMENTATION_CHECKPOINT_NAME).read_text(encoding="utf-8"))
            self.assertEqual(checkpoint["completed"][0]["review_id"], "gen_train_h3")
            self.assertIn("candidate_text", checkpoint["completed"][0])
            attempts = self._read_jsonl(repair.output_path / "generation" / rg.AUGMENTATION_ATTEMPT_LOG)
            self.assertTrue(all("text_collision:" in ",".join(attempts[index]["rejection_reasons"]) for index in range(5)))
            self.assertTrue(attempts[-1]["selected_as_augmentation_candidate"])

    def test_candidate_augmentation_rejects_impossible_interval_before_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fx = self._fixture(Path(tmpdir), rule="integrity")
            rg.run_repair_generation(
                **fx.run_kwargs(),
                generator=self._sequence_generator([self._ten_words("repair")]),
            )
            spec_path = self._write_augmentation_spec(
                fx,
                [
                    self._augmentation_entry(
                        review_id="gen_train_h2",
                        target=10,
                        minimum=5,
                        maximum=15,
                        direction="expand",
                        augmentation_min=16,
                    )
                ],
            )
            with self.assertRaises(rg.RepairGenerationError):
                rg.dry_run_candidate_augmentation(
                    repo_root=fx.tmp,
                    parent_matrix=fx.matrix_path,
                    manifest_path=fx.manifest_path,
                    augmentation_spec_path=spec_path,
                    cell_id="cell",
                    parent_output_root=fx.parent_output_root,
                    repair_output_root=fx.repair_output_root,
                )

    def _fixture(
        self,
        tmp: Path,
        *,
        rule: str,
        human_text: str = "",
        backend: str = "fake",
        cell_id: str = "cell",
        target_words: int = 10,
    ) -> "_Fixture":
        tmp.mkdir(parents=True, exist_ok=True)
        parent_root = tmp / "runs" / "parents"
        run_id = f"run_{cell_id}"
        parent_run = parent_root / run_id
        artifacts = ArtifactPaths(parent_run)
        train_rows = [
            self._generated_row("gen_train_h1", "h1", "untouched text", target_words, target_words, backend=backend),
            self._generated_row(
                "gen_train_h2",
                "h2",
                "invalid duplicate text",
                max(1, int(target_words * 0.5)) if rule in {"ratio", "overlap"} else target_words,
                target_words,
                backend=backend,
            ),
        ]
        expected_count = 1
        integrity_only = {"cell"}
        ratio = set()
        closest = set()
        if rule == "ratio":
            integrity_only = set()
            ratio = {"cell"}
        elif rule == "closest":
            integrity_only = set()
            closest = {"cell"}
            train_rows[1]["metadata_json"] = self._metadata(4, 10, status="accepted_best_out_of_range")
        elif rule == "overlap":
            ratio = {"cell"}
            train_rows[1]["detector_exclusion_reason"] = "detector_excluded"
        elif rule == "two_targets":
            expected_count = 2
            train_rows.append(self._generated_row("gen_train_h3", "h3", "another invalid", 10, 10, detector_reason="detector_excluded", backend=backend))

        if rule in {"integrity", "two_targets"}:
            train_rows[1]["detector_exclusion_reason"] = "detector_excluded"

        self._write_csv(artifacts.generated_train_clean, GENERATED_COLUMNS, train_rows)
        self._write_csv(artifacts.generated_test_clean, GENERATED_COLUMNS, [])
        self._write_csv(artifacts.generated_train_flags, list(GENERATED_COLUMNS) + self._flag_fields(), [self._flag(row) for row in train_rows])
        self._write_csv(artifacts.generated_test_flags, list(GENERATED_COLUMNS) + self._flag_fields(), [])
        human_rows = [
            {"review_id": "h1", "text": "human one positive text", "label": "human", "split": "train", "language": "english", "domain": "movie", "sentiment": "positive", "source": "fixture", "metadata_json": "{}"},
            {"review_id": "h2", "text": "human two positive text", "label": "human", "split": "train", "language": "english", "domain": "movie", "sentiment": "positive", "source": "fixture", "metadata_json": "{}"},
        ]
        if human_text:
            human_rows.append({"review_id": "h100", "text": human_text, "label": "human", "split": "train", "language": "english", "domain": "movie", "sentiment": "positive", "source": "fixture", "metadata_json": "{}"})
        self._write_csv(artifacts.train_split, ["review_id", "text", "label", "split", "language", "domain", "sentiment", "source", "metadata_json"], human_rows)
        self._write_csv(artifacts.test_split, ["review_id", "text", "label", "split", "language", "domain", "sentiment", "source", "metadata_json"], [])
        self._write_csv(
            artifacts.exemplar_split,
            ["review_id", "text", "label", "split", "language", "domain", "sentiment", "source", "metadata_json"],
            [
                {"review_id": "e1", "text": "example positive text", "label": "human", "split": "exemplar", "language": "english", "domain": "movie", "sentiment": "positive", "source": "fixture", "metadata_json": "{}"},
                {"review_id": "e2", "text": "second positive example", "label": "human", "split": "exemplar", "language": "english", "domain": "movie", "sentiment": "positive", "source": "fixture", "metadata_json": "{}"},
            ],
        )
        artifacts.generation_attempts_lenmatched.parent.mkdir(parents=True, exist_ok=True)
        artifacts.generation_attempts_lenmatched.write_text("{}\n", encoding="utf-8")
        artifacts.provenance.parent.mkdir(parents=True, exist_ok=True)
        artifacts.provenance.write_text(json.dumps({"git": {"commit_sha": "abc"}, "model": {"backend_key": backend}, "decoding": {"temperature": 0.0}}), encoding="utf-8")
        artifacts.generation_summary.write_text("prompt_name: prompt\nprompt_version: v1\n", encoding="utf-8")
        artifacts.generated_text_wrapper_report.parent.mkdir(parents=True, exist_ok=True)
        artifacts.generated_text_wrapper_report.write_text(json.dumps({"examples": []}), encoding="utf-8")
        prompt_path = tmp / "configs" / "prompt.json"
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(
            json.dumps(
                {
                    "prompt_version": "v1",
                    "system_prompt": "Write reviews.",
                    "user_prompt_templates": {
                        "positive": "Write a positive review. {length_instruction}",
                        "negative": "Write a negative review. {length_instruction}",
                    },
                    "output_format": "plain_text",
                    "assistant_payload_format": "plain_text",
                    "fewshot": {"enabled": False, "k": 0},
                    "generation_params": {"temperature": 0.7, "top_p": 0.95, "max_new_tokens": 512},
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        matrix_path = tmp / "matrix.json"
        matrix_path.write_text(
            json.dumps(
                {
                    "matrix_id": "matrix",
                    "output_root": str(parent_root.relative_to(tmp)),
                    "common_cli": {
                        "seed": 123,
                        "generator_temperature": 0.7,
                        "generator_top_p": 0.95,
                        "generator_max_new_tokens": 512,
                        "backend_device": "cuda",
                    },
                    "models": {
                        "llama31": {"local_path": "/tmp/llama31"},
                        "qwen3": {"local_path": "/tmp/qwen3"},
                        "qwen35": {"local_path": "/tmp/qwen35"},
                    },
                    "cells": [
                        {
                            "cell_id": cell_id,
                            "run_id": run_id,
                            "generator_backend": backend,
                            "gen_prompt_config": "configs/prompt.json",
                            "language": "english",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        manifest_dir = tmp / "manifests"
        with (
            patch.object(rm, "INVALID_CELL_IDS", (cell_id,)),
            patch.object(rm, "EXPECTED_TARGET_COUNTS", {cell_id: expected_count}),
            patch.object(rm, "INTEGRITY_ONLY_CELLS", frozenset({cell_id} if integrity_only else set())),
            patch.object(rm, "CLOSEST_VALID_CELLS", frozenset({cell_id} if closest else set())),
            patch.object(rm, "RATIO_BAND_CELLS", frozenset({cell_id} if ratio else set())),
        ):
            result = rm.build_repair_manifests(repo_root=tmp, matrix_path=matrix_path, output_dir=manifest_dir)
            rm.write_build_result(result, manifest_dir)
        return _Fixture(
            tmp=tmp,
            matrix_path=matrix_path,
            manifest_path=manifest_dir / f"{cell_id}.repair_manifest.json",
            parent_output_root=parent_root,
            parent_run=parent_run,
            repair_output_root=tmp / "runs" / "repair",
        )

    def _generated_row(self, review_id: str, human_id: str, text: str, actual: int, target: int, *, detector_reason: str = "", backend: str = "fake") -> dict[str, str]:
        return {
            "review_id": review_id,
            "source_human_review_id": human_id,
            "text": text,
            "label": "generated",
            "split": "train",
            "language": "english",
            "domain": "movie",
            "sentiment": "positive",
            "source": "fake",
            "generator_backend": backend,
            "prompt_name": "prompt",
            "prompt_version": "v1",
            "generation_attempt": "1",
            "raw_output": text,
            "parsed_ok": "true",
            "metadata_json": self._metadata(actual, target),
            "detector_exclusion_reason": detector_reason,
        }

    def _metadata(self, actual: int, target: int, *, status: str = "accepted_in_range") -> str:
        minimum, maximum = rg.compute_target_word_range(target)
        return json.dumps(
            {
                "actual_word_count": actual,
                "target_word_count": target,
                "target_word_count_min": minimum,
                "target_word_count_max": maximum,
                "length_match_final_status": status,
            },
            sort_keys=True,
        )

    def _flag(self, row: dict[str, str]) -> dict[str, str]:
        out = dict(row)
        reason = row.get("detector_exclusion_reason", "")
        out.update(
            {
                "has_required_fields": "true",
                "is_blank_text": "false",
                "usable": "true",
                "usable_for_detector": "false" if reason else "true",
                "detector_exclusion_reason": reason,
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
        )
        return out

    def _flag_fields(self) -> list[str]:
        return [
            "has_required_fields",
            "is_blank_text",
            "usable",
            "usable_for_detector",
            "detector_exclusion_reason",
            "dup_exact_within_split",
            "dup_exact_global",
            "matches_exemplar_exact",
            "matches_human_train_exact",
            "matches_human_test_exact",
            "matches_any_human_exact",
            "language_check_applied",
            "expected_script_present",
            "unexpected_script_present",
            "language_check_pass",
        ]

    def _sequence_generator(self, outputs: list[str]):
        values = list(outputs)

        def generate(entry, seed, attempt):
            del entry, seed, attempt
            if not values:
                return outputs[-1]
            return values.pop(0)

        return generate

    def _ten_words(self, prefix: str) -> str:
        return " ".join(f"{prefix}{index}" for index in range(10))

    def _augmentation_entry(
        self,
        *,
        review_id: str,
        target: int,
        minimum: int,
        maximum: int,
        direction: str,
        augmentation_min: int | None = None,
        augmentation_max: int | None = None,
    ) -> dict:
        return {
            "split": "train",
            "review_id": review_id,
            "cell_id": "cell",
            "designation": "primary",
            "augmentation_reason": f"test_{direction}",
            "direction": direction,
            "target_word_count": target,
            "allowed_word_count_min": minimum,
            "allowed_word_count_max": maximum,
            "augmentation_min_word_count": augmentation_min,
            "augmentation_max_word_count": augmentation_max,
            "effective_word_count_min": max(minimum, augmentation_min or minimum),
            "effective_word_count_max": min(maximum, augmentation_max or maximum),
            "existing_selected_candidate_sha256": "fixture",
            "existing_candidate_sha256s": [],
            "existing_candidate_normalized_sha256s": [],
        }

    def _write_augmentation_spec(self, fx: "_Fixture", entries: list[dict], *, total: int = 1) -> Path:
        repair_artifacts = ArtifactPaths(fx.repair_output_root / "cell_repair_v1")
        manifest = json.loads(fx.manifest_path.read_text(encoding="utf-8"))
        spec = {
            "schema_version": 1,
            "augmentation_id": rg.DEFAULT_AUGMENTATION_ID,
            "augmentation_round": 1,
            "repair_version": rg.REPAIR_VERSION,
            "cell_id": "cell",
            "parent_run_id": "run_cell",
            "full_repair_manifest_sha256": manifest["manifest_sha256"],
            "repair_checkpoint_sha256": rg._sha256_file(repair_artifacts.generation_dir / rg.CHECKPOINT_NAME),
            "repair_attempt_log_sha256": rg._sha256_file(repair_artifacts.generation_dir / rg.REPAIR_ATTEMPT_LOG),
            "target_counts": {"total": total, "train": total},
            "minimum_success_requirements": {"train": {"primary_required": total, "total_available": total}},
            "seed_namespace": {"fields": ["augmentation_round"]},
            "final_authorized_generation_cycle": True,
            "augmentation_entries": entries,
        }
        spec["augmentation_spec_sha256"] = rg._digest_json({key: value for key, value in spec.items() if key != "augmentation_spec_sha256"})
        spec_path = fx.tmp / "augmentation_manifest.json"
        spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True), encoding="utf-8")
        return spec_path

    def _write_csv(self, path: Path, fieldnames, rows: list[dict[str, str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fieldnames})

    def _read_csv(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def _read_jsonl(self, path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class _Fixture:
    def __init__(
        self,
        *,
        tmp: Path,
        matrix_path: Path,
        manifest_path: Path,
        parent_output_root: Path,
        parent_run: Path,
        repair_output_root: Path,
    ) -> None:
        self.tmp = tmp
        self.matrix_path = matrix_path
        self.manifest_path = manifest_path
        self.parent_output_root = parent_output_root
        self.parent_run = parent_run
        self.repair_output_root = repair_output_root
        self.repair_run = repair_output_root / "cell_repair_v1"

    def dry_kwargs(self, **overrides):
        payload = {
            "repo_root": self.tmp,
            "parent_matrix": self.matrix_path,
            "manifest_path": self.manifest_path,
            "cell_id": "cell",
            "parent_output_root": self.parent_output_root,
            "repair_output_root": self.repair_output_root,
            "config": rg.RepairGenerationConfig(),
        }
        payload.update(overrides)
        return payload

    def run_kwargs(self, **overrides):
        return self.dry_kwargs(**overrides)

    def parent_train_rows(self) -> list[dict]:
        return [row.to_dict() for row in load_generated_rows(self.parent_run / "generation" / "generated_train_clean.csv")]


if __name__ == "__main__":
    unittest.main()
