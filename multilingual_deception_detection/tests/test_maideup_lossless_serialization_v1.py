from __future__ import annotations

import copy
import hashlib
import inspect
import sys
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_maideup_lossless_serialization_v1 as audit  # noqa: E402
import maideup_lossless_serialization_v1 as normalization  # noqa: E402
import maideup_retry_policy_v2 as retry_policy  # noqa: E402
import run_maideup_generation as canonical  # noqa: E402
import run_maideup_generation_v5 as runtime  # noqa: E402


VALID = '{"Upside_Review":"good","Downside_Review":"bad"}'


class NormalizationGrammarTests(unittest.TestCase):
    def assert_normalizes(self, raw: str, candidate: str, form: str) -> None:
        result = normalization.normalize_output_serialization(raw)
        self.assertTrue(result.normalization_applied)
        self.assertEqual(result.raw_text, raw)
        self.assertEqual(result.candidate_text, candidate)
        self.assertEqual(result.normalization_matched_form, form)
        self.assertEqual(
            result.normalized_candidate_sha256,
            hashlib.sha256(candidate.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(
            canonical.strict_parse_output(candidate, "both_present").status,
            "success",
        )

    def test_all_permitted_forms_preserve_exact_interior(self) -> None:
        unicode_body = '{"Upside_Review":"좋아요","Downside_Review":"나빠요"}'
        multiline = '{\n  "Upside_Review": "good",\n  "Downside_Review": "bad"\n}'
        backticks = '{"Upside_Review":"ordinary ` and ``` text","Downside_Review":"bad"}'
        cases = (
            (f"```\n{VALID}\n```", VALID, "markdown_fence_unlabeled"),
            (f"```json\n{VALID}\n```", VALID, "markdown_fence_json"),
            (f"```\r\n{VALID}\r\n```", VALID, "markdown_fence_unlabeled"),
            (f"```json\r\n{VALID}\r\n```", VALID, "markdown_fence_json"),
            (f"  \n```json\n{VALID}\n```", VALID, "markdown_fence_json"),
            (f"```json\n{VALID}\n```\n  \n", VALID, "markdown_fence_json"),
            (f"\t\n```json\n{VALID}\n```", VALID, "markdown_fence_json"),
            (f"```json\n{multiline}\n```", multiline, "markdown_fence_json"),
            (f"```json\n{unicode_body}\n```", unicode_body, "markdown_fence_json"),
            (f"```json\n{backticks}\n```", backticks, "markdown_fence_json"),
        )
        for raw, candidate, form in cases:
            with self.subTest(raw=raw):
                self.assert_normalizes(raw, candidate, form)

    def test_normalization_does_not_apply_to_prohibited_outer_forms(self) -> None:
        cases = (
            f"```json {VALID} ```",
            f"````json\n{VALID}\n````",
            f"~~~json\n{VALID}\n~~~",
            f"```JSON\n{VALID}\n```",
            f"```Json\n{VALID}\n```",
            f"```javascript\n{VALID}\n```",
            f"``` json\n{VALID}\n```",
            f"```json \n{VALID}\n```",
            f"```json linenums\n{VALID}\n```",
            f" ```json\n{VALID}\n```",
            f"\t```json\n{VALID}\n```",
            f"```json \n{VALID}\n```",
            f"```json\n{VALID}\n ```",
            f"```json\n{VALID}\n``` ",
            f"```json\n{VALID}\n```\t",
            f"```json\n{VALID}",
            f"{VALID}\n```",
            f"prefix\n```json\n{VALID}\n```",
            f"```json\n{VALID}\n```\nsuffix",
            f"```json\n{VALID}\n```\n```json\n{VALID}\n```",
            f"```json\n{VALID}\n```\n{VALID}",
            "```json\n\n```",
            f"\ufeff```json\n{VALID}\n```",
            f"\u00a0\n```json\n{VALID}\n```",
            f"```json\r{VALID}\r```",
            f"```json\n```json\n{VALID}\n```\n```",
        )
        for raw in cases:
            with self.subTest(raw=raw):
                result = normalization.normalize_output_serialization(raw)
                self.assertFalse(result.normalization_applied)
                self.assertEqual(result.candidate_text, raw)
                self.assertEqual(result.normalized_candidate_sha256, result.raw_output_sha256)

    def test_nonempty_whitespace_interior_normalizes_then_parser_rejects(self) -> None:
        result = normalization.normalize_output_serialization("```json\n \n```")
        self.assertTrue(result.normalization_applied)
        self.assertEqual(result.candidate_text, " ")
        self.assertNotEqual(
            canonical.strict_parse_output(result.candidate_text, "both_present").status,
            "success",
        )

    def test_non_string_is_rejected_without_coercion(self) -> None:
        with self.assertRaises(TypeError):
            normalization.normalize_output_serialization(None)  # type: ignore[arg-type]


class CanonicalParserProtectionTests(unittest.TestCase):
    def test_valid_outer_wrapper_never_rescues_invalid_interior(self) -> None:
        cases = (
            ("{", "both_present"),
            ('{"Upside_Review":"unterminated}', "both_present"),
            ('{"Upside_Review":"broken\\x","Downside_Review":"bad"}', "both_present"),
            ('{"Upside_Review":"a","Upside_Review":"b","Downside_Review":"c"}', "both_present"),
            ('{"Upside_Review":"good"}', "both_present"),
            ('{"Upside_Review":"good","Downside_Review":"bad","Extra":"x"}', "both_present"),
            ('{"Up":"good","Downside_Review":"bad"}', "both_present"),
            ('{"Upside_Review":1,"Downside_Review":"bad"}', "both_present"),
            ('{"Upside_Review":null,"Downside_Review":"bad"}', "both_present"),
            ('{"Upside_Review":"good","Downside_Review":"bad"}', "upside_only"),
            (VALID + " trailing", "both_present"),
            (VALID + "\n" + VALID, "both_present"),
        )
        for interior, pattern in cases:
            with self.subTest(interior=interior, pattern=pattern):
                result = normalization.normalize_output_serialization(
                    f"```json\n{interior}\n```"
                )
                self.assertTrue(result.normalization_applied)
                self.assertNotEqual(
                    canonical.strict_parse_output(result.candidate_text, pattern).status,
                    "success",
                )


class ConfigurationAndIntegrationTests(unittest.TestCase):
    class FakeAdapter:
        model_fingerprint = "f" * 64
        native_chat_config = {"backend_native_chat_config_id": "maideup_backend_native_chat_v2"}
        last_native_chat_metadata: dict[str, object] = {}
        last_generation_token_metadata: dict[str, object] = {}
        last_seed_metadata: dict[str, object] = {}

        def __init__(
            self, raw: str, *, backend: str = "phi_4", max_reached: bool = False
        ) -> None:
            self.raw = raw
            self.max_reached = max_reached
            self.observed_request = None
            self.definition = canonical.AdapterDefinition(
                backend_key=backend,
                loader_family="causal_lm",
                model_class_name="AutoModelForCausalLM",
                text_input_path="tokenizer_direct",
                local_path="/nonexistent-test-checkpoint",
                expected_architecture="test",
            )

        def generate(self, request, *, generation_overrides=None):
            self.observed_request = copy.deepcopy(request)
            return canonical.GenerationResult(
                raw_model_output=self.raw,
                input_token_count=10,
                generated_token_count=1024 if self.max_reached else 20,
                max_new_tokens_reached=self.max_reached,
                finish_reason=None if self.max_reached else "native_eos",
                model_native_eos_token_id=[1],
                model_native_pad_token_id=0,
                effective_generation_kwargs={"max_new_tokens": 1024},
            )

    @staticmethod
    def request(backend: str, request_id: str = "request") -> dict[str, object]:
        return {
            "request_id": request_id,
            "source_human_review_id": "target",
            "backend_key": backend,
            "split": "train",
            "output_language": "English",
            "requested_sentiment": "POS",
            "section_pattern": "both_present",
            "length_mode": "narrow_symmetric",
            "generation_seed": 123,
            "prompt_version": "unchanged",
            "decoding_config_id": "maideup_multigen_shared_sampling_v1",
            "messages": [{"role": "user", "content": "unchanged"}],
            "message_bundle_sha256": "unchanged",
        }

    def setUp(self) -> None:
        self.runtime_config = runtime.validate_runtime_config(
            runtime.load_json(runtime.RUNTIME_CONFIG_PATH)
        )
        self.normalization_config = runtime.validate_normalization_config(
            runtime.load_json(runtime.NORMALIZATION_CONFIG_PATH)
        )
        self.decoding = canonical.validate_decoding_config(
            canonical.load_json(canonical.DECODING_CONFIG_PATH)
        )

    def test_config_and_implementation_agree(self) -> None:
        self.assertEqual(
            self.normalization_config["normalization_id"],
            normalization.NORMALIZATION_RULE_ID,
        )
        self.assertEqual(self.decoding["max_new_tokens"], 1024)
        self.assertEqual(
            list(inspect.signature(normalization.normalize_output_serialization).parameters),
            ["raw_text"],
        )

    def test_scientific_generation_contract_is_unchanged(self) -> None:
        expected_runtime = copy.deepcopy(runtime.v4.EXPECTED_RUNTIME_CONFIG)
        expected_runtime["runtime_config_id"] = "maideup_multigen_runtime_v5"
        expected_runtime["output_serialization_normalization_id"] = (
            normalization.NORMALIZATION_RULE_ID
        )
        self.assertEqual(self.runtime_config, expected_runtime)
        self.assertIs(runtime.strict_parse_output, canonical.strict_parse_output)
        self.assertEqual(runtime.PROMPT_PROTOCOL_PATH, runtime.v4.PROMPT_PROTOCOL_PATH)
        self.assertEqual(runtime.DECODING_CONFIG_PATH, runtime.v4.DECODING_CONFIG_PATH)
        self.assertEqual(runtime.NATIVE_CHAT_CONFIG_PATH, runtime.v4.NATIVE_CHAT_CONFIG_PATH)
        self.assertEqual(runtime.REGISTRY_PATH, runtime.v4.REGISTRY_PATH)
        self.assertEqual(self.decoding["max_new_tokens"], 1024)

        request = self.request("phi_4")
        request.update(
            {
                "target_identity": "target",
                "prompt_protocol": "unchanged",
                "prompt_contents": "unchanged",
                "exemplar_ids": ["e1", "e2"],
                "exemplar_text": ["one", "two"],
                "language_instruction": "English",
                "sentiment_instruction": "positive",
                "hotel_name": "Hotel",
                "city_name": "City",
                "length_instruction": "narrow_symmetric",
            }
        )
        original = copy.deepcopy(request)
        adapter = self.FakeAdapter(f"```json\n{VALID}\n```")
        original_checkpoint = adapter.definition.local_path
        runtime.process_one_request(
            request,
            adapter,  # type: ignore[arg-type]
            runtime_config=self.runtime_config,
            decoding_config=self.decoding,
        )
        self.assertEqual(request, original)
        self.assertEqual(adapter.observed_request, original)
        self.assertEqual(adapter.definition.local_path, original_checkpoint)

    def test_identical_post_generation_processing_for_all_eight_backends(self) -> None:
        raw = f"```json\n{VALID}\n```"
        for backend in runtime.BACKEND_KEYS:
            with self.subTest(backend=backend):
                request = self.request(backend)
                original = copy.deepcopy(request)
                adapter = self.FakeAdapter(raw, backend=backend)
                row = runtime.process_one_request(
                    request,
                    adapter,  # type: ignore[arg-type]
                    runtime_config=self.runtime_config,
                    decoding_config=self.decoding,
                )
                self.assertEqual(request, original)
                self.assertEqual(adapter.observed_request, original)
                self.assertEqual(row["raw_model_output"], raw)
                self.assertEqual(row["direct_raw_parser_result"]["status"], "json_parse_failure")
                self.assertEqual(row["post_normalization_parser_result"]["status"], "success")
                self.assertEqual(row["generation_status"], "success")
                self.assertEqual(row["terminal_selection_status"], "accepted")
                self.assertEqual(row["max_new_tokens"], 1024)
                self.assertTrue(runtime.REQUIRED_PROVENANCE_FIELDS <= set(row))

    def test_frozen_post_generation_operation_order(self) -> None:
        raw = f"```json\n{VALID}\n```"
        events: list[tuple[str, str]] = []
        real_hash = normalization.text_sha256
        real_normalize = normalization.normalize_output_serialization
        real_parse = runtime.strict_parse_output

        def observed_hash(text: str) -> str:
            events.append(("hash", text))
            return real_hash(text)

        def observed_parse(text: str, pattern: str):
            events.append(("parse", text))
            return real_parse(text, pattern)

        def observed_normalize(text: str):
            events.append(("normalize", text))
            return real_normalize(text)

        with (
            mock.patch.object(runtime.serialization, "text_sha256", observed_hash),
            mock.patch.object(runtime, "strict_parse_output", observed_parse),
            mock.patch.object(
                runtime.serialization,
                "normalize_output_serialization",
                observed_normalize,
            ),
        ):
            runtime.process_one_request(
                self.request("phi_4"),
                self.FakeAdapter(raw),  # type: ignore[arg-type]
                runtime_config=self.runtime_config,
                decoding_config=self.decoding,
            )
        self.assertEqual(
            events[:3], [("hash", raw), ("parse", raw), ("normalize", raw)]
        )

    def test_retry_identity_and_seed_policy_are_unchanged(self) -> None:
        request = self.request("phi_4")
        retry = retry_policy.make_retry_request(request, 1)
        self.assertEqual(retry["request_id"], "request__retry_1")
        self.assertEqual(retry["generation_seed"], retry_policy.retry_seed(123, "target", "phi_4", 1))
        for key in set(request) - {"request_id", "generation_seed"}:
            self.assertEqual(retry[key], request[key])
        adapter = self.FakeAdapter(f"```json\n{VALID}\n```")
        row = runtime.process_one_request(
            retry,
            adapter,  # type: ignore[arg-type]
            runtime_config=self.runtime_config,
            decoding_config=self.decoding,
        )
        self.assertEqual(row["attempt_number"], 1)

    def test_max_token_status_is_not_rescued(self) -> None:
        adapter = self.FakeAdapter(f"```json\n{VALID}\n```", max_reached=True)
        row = runtime.process_one_request(
            self.request("phi_4"),
            adapter,  # type: ignore[arg-type]
            runtime_config=self.runtime_config,
            decoding_config=self.decoding,
        )
        self.assertEqual(row["post_normalization_parser_result"]["status"], "success")
        self.assertEqual(row["generation_status"], "max_new_tokens_reached")
        self.assertEqual(row["terminal_selection_status"], "retry_required")


class ImmutableDiagnosticRegressionTests(unittest.TestCase):
    def test_phi_regression(self) -> None:
        result = audit.diagnostic_regression(audit.DIAGNOSTIC_PATHS["phi_4"])
        self.assertEqual(result["attempt_record_count"], 38)
        self.assertEqual(result["direct_raw_canonical_success_count"], 9)
        self.assertEqual(result["normalization_only_canonical_success_count"], 28)
        self.assertEqual(result["post_normalization_valid_attempt_count"], 37)
        self.assertEqual(result["post_normalization_invalid_attempt_count"], 1)
        self.assertEqual(result["terminal_counts"], {"accepted_at_0": 13, "accepted_at_1": 1})
        self.assertEqual(result["terminal_valid_count"], 14)
        self.assertEqual(result["terminal_missing_count"], 0)
        self.assertEqual(result["normalized_execution_call_count"], 15)
        self.assertEqual(result["retry_targets"], ["maideup_human_ko_0551"])
        korean = [
            row for row in result["attempts"]
            if row["target_id"] == "maideup_human_ko_0551"
        ]
        self.assertTrue(korean[0]["max_new_tokens_reached"])
        self.assertFalse(korean[0]["post_normalization_accepted"])
        self.assertEqual(korean[1]["normalization_matched_form"], "markdown_fence_json")
        self.assertTrue(korean[1]["post_normalization_accepted"])

    def test_pangea_regression(self) -> None:
        result = audit.diagnostic_regression(audit.DIAGNOSTIC_PATHS["pangea_7b"])
        self.assertEqual(result["attempt_record_count"], 17)
        self.assertEqual(result["direct_raw_canonical_success_count"], 14)
        self.assertEqual(result["normalization_applied_count"], 0)
        self.assertEqual(result["normalization_only_canonical_success_count"], 0)
        self.assertEqual(result["post_normalization_valid_attempt_count"], 14)
        self.assertEqual(result["terminal_counts"], {"accepted_at_0": 13, "accepted_at_3": 1})
        self.assertEqual(result["terminal_valid_count"], 14)
        self.assertEqual(result["terminal_missing_count"], 0)
        self.assertEqual(result["normalized_execution_call_count"], 17)
        for attempt in result["attempts"]:
            self.assertEqual(
                attempt["direct_raw_parser_status"],
                attempt["post_normalization_parser_status"],
            )
        korean = [
            row for row in result["attempts"]
            if row["target_id"] == "maideup_human_ko_0551"
        ]
        self.assertEqual(
            [row["post_normalization_parser_status"] for row in korean],
            ["json_parse_failure", "json_parse_failure", "output_schema_failure", "success"],
        )
        self.assertTrue(all(not row["normalization_applied"] for row in korean))

    def test_historical_failure_compatibility_is_exactly_fence_only(self) -> None:
        result = audit.historical_failure_compatibility()
        self.assertEqual(result["triage_record_count"], 2528)
        self.assertEqual(result["raw_records_inspected"], 2528)
        self.assertEqual(result["source_artifact_count"], 6)
        self.assertEqual(result["exact_normalization_valid_total"], 11)
        self.assertEqual(
            result["exact_normalization_valid_counts"],
            [
                {
                    "recovery_class": "R1_lossless_serialization_recovery",
                    "empirical_family": "markdown_fenced_valid_json",
                    "recovery_rule": "R1_markdown_fenced_json",
                    "count": 11,
                }
            ],
        )
        self.assertFalse(result["historical_raw_outputs_modified"])


if __name__ == "__main__":
    unittest.main()
