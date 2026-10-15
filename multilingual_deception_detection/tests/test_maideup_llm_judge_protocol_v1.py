from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from maideup_llm_judge_protocol_v1 import (  # noqa: E402
    BACKENDS,
    CallIdentity,
    JudgeProtocolError,
    JudgeResponseError,
    build_logo_nonself_allocation,
    hard_label_metrics,
    logo_allocation_id,
    mirrored_demonstration_order,
    p_ai_from_top_label,
    parse_judge_response,
    render_zero_shot_messages,
    retry_permitted,
    roc_auc_tie_aware,
    top_label_ece,
)


SHA = "a" * 64


def identity(**changes: object) -> CallIdentity:
    values: dict[str, object] = {
        "condition": "ZS_BINARY",
        "review_record_id": "human::target_1",
        "review_text_sha256": SHA,
        "judge_backend": BACKENDS[0],
        "judge_registry_entry_sha256": "b" * 64,
        "model_fingerprint_sha256": "c" * 64,
        "repository_revision": None,
        "prompt_sha256": "d" * 64,
        "demonstration_set_sha256": None,
        "demonstration_order_sha256": None,
        "tokenizer_config_sha256": "e" * 64,
        "chat_template_sha256": "f" * 64,
        "chat_template_interface": "tokenizer.apply_chat_template",
        "decoding_sha256": "1" * 64,
        "output_schema_sha256": "2" * 64,
    }
    values.update(changes)
    return CallIdentity(**values)  # type: ignore[arg-type]


class TestStrictParser:
    @pytest.mark.parametrize(
        "raw",
        [
            "{}",
            '{"label":"human"}',
            '{"label":"AI_GENERATED"}',
            '{"label":"HUMAN","extra":1}',
            '{"label":"HUMAN","label":"AI GENERATED"}',
            '```json\n{"label":"HUMAN"}\n```',
            'answer: {"label":"HUMAN"}',
            '{"label":"HUMAN"} trailing',
            '{"label":"HUMAN"',
        ],
    )
    def test_binary_rejects_non_exact_responses(self, raw: str) -> None:
        with pytest.raises(JudgeResponseError):
            parse_judge_response(raw, "ZS_BINARY")

    def test_binary_accepts_only_label_with_json_whitespace(self) -> None:
        assert parse_judge_response(' \n{"label":"AI GENERATED"}\t', "ZS_BINARY") == {
            "label": "AI GENERATED"
        }

    @pytest.mark.parametrize(
        "raw",
        [
            '{"label":"HUMAN"}',
            '{"label":"HUMAN","confidence":"0.75"}',
            '{"label":"HUMAN","confidence":true}',
            '{"label":"HUMAN","confidence":0.499}',
            '{"label":"HUMAN","confidence":1.001}',
            '{"label":"HUMAN","confidence":NaN}',
            '{"label":"HUMAN","confidence":Infinity}',
            '{"label":"HUMAN","confidence":0.7,"confidence":0.8}',
            '{"label":"HUMAN","confidence":0.7,"extra":0}',
        ],
    )
    def test_confidence_rejects_invalid_responses(self, raw: str) -> None:
        with pytest.raises(JudgeResponseError):
            parse_judge_response(raw, "ZS_CONFIDENCE")

    @pytest.mark.parametrize("confidence", ["0.50", "0.75", "1", "1.00"])
    def test_confidence_accepts_inclusive_json_number_range(self, confidence: str) -> None:
        parsed = parse_judge_response(
            f'{{"confidence":{confidence},"label":"HUMAN"}}', "ZS_CONFIDENCE"
        )
        assert parsed == {"label": "HUMAN", "confidence": float(confidence)}

    def test_retry_policy_separates_scientific_and_infrastructure_failures(self) -> None:
        assert retry_permitted("malformed_model_response") is False
        assert retry_permitted("infrastructure_failure") is True


def test_prompt_hash_and_literal_review_substitution() -> None:
    raw = (
        "SYSTEM PROMPT\n\nSystem bytes\n\n\nUSER PROMPT\n\n"
        "Review:\n{REVIEW_TEXT}\n"
    ).encode()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "prompt.txt"
        path.write_bytes(raw)
        messages = render_zero_shot_messages(
            path, "literal {braces}\nUSER PROMPT", hashlib.sha256(raw).hexdigest()
        )
    assert messages == [
        {"role": "system", "content": "System bytes\n"},
        {"role": "user", "content": "Review:\nliteral {braces}\nUSER PROMPT\n"},
    ]


class TestMetrics:
    def test_hard_metrics_use_ai_generated_as_positive_and_valid_coverage(self) -> None:
        rows = [
            {"truth_label": "AI GENERATED", "label": "AI GENERATED"},
            {"truth_label": "AI GENERATED", "label": "HUMAN"},
            {"truth_label": "HUMAN", "label": "AI GENERATED"},
            {"truth_label": "HUMAN", "label": "HUMAN"},
        ]
        result = hard_label_metrics(rows, expected_count=5)
        assert result["f1_ai_generated"] == pytest.approx(0.5)
        assert result["accuracy"] == pytest.approx(0.5)
        assert result["precision_ai_generated"] == pytest.approx(0.5)
        assert result["recall_ai_generated"] == pytest.approx(0.5)
        assert result["valid_output_coverage"] == pytest.approx(0.8)

    def test_top_label_probability_conversion(self) -> None:
        assert p_ai_from_top_label("AI GENERATED", 0.8) == pytest.approx(0.8)
        assert p_ai_from_top_label("HUMAN", 0.8) == pytest.approx(0.2)

    def test_top_label_ece_boundaries_and_final_bin(self) -> None:
        rows = [
            {"truth_label": "HUMAN", "label": "HUMAN", "confidence": 0.50},
            {"truth_label": "AI GENERATED", "label": "HUMAN", "confidence": 0.55},
            {"truth_label": "AI GENERATED", "label": "AI GENERATED", "confidence": 1.00},
        ]
        result = top_label_ece(rows)
        assert [row["bin_index"] for row in result["nonempty_bins"]] == [0, 1, 9]
        assert result["ece"] == pytest.approx((0.5 + 0.55 + 0.0) / 3)

    def test_auc_uses_p_ai_and_handles_ties(self) -> None:
        rows = [
            {"truth_label": "HUMAN", "label": "HUMAN", "confidence": 0.8},
            {"truth_label": "AI GENERATED", "label": "AI GENERATED", "confidence": 0.8},
        ]
        assert roc_auc_tie_aware(rows) == pytest.approx(1.0)
        assert roc_auc_tie_aware(rows[:1]) is None


class TestLogoAllocation:
    def test_complete_balanced_nonself_and_deterministic(self) -> None:
        targets = [f"target_{index:04d}" for index in range(1000)]
        for judge in BACKENDS:
            first = build_logo_nonself_allocation(targets, "English", judge)
            second = build_logo_nonself_allocation(reversed(targets), "English", judge)
            assert first == second
            assert len(first) == 1000
            assert len({row["target_id"] for row in first}) == 1000
            assert judge not in {row["generator_backend"] for row in first}
            counts = Counter(row["generator_backend"] for row in first)
            assert set(counts) == set(BACKENDS) - {judge}
            assert max(counts.values()) - min(counts.values()) == 1
            assert logo_allocation_id("English", judge, first) == logo_allocation_id(
                "English", judge, second
            )

    def test_exclusion_is_applied_before_balancing(self) -> None:
        targets = [f"target_{index}" for index in range(15)]
        rows = build_logo_nonself_allocation(targets, "French", BACKENDS[0], {"target_0"})
        assert len(rows) == 14
        assert "target_0" not in {row["target_id"] for row in rows}
        assert set(Counter(row["generator_backend"] for row in rows).values()) == {2}

    def test_duplicate_target_fails_closed(self) -> None:
        with pytest.raises(JudgeProtocolError):
            build_logo_nonself_allocation(["same", "same"], "French", BACKENDS[0])


def test_mirrored_order_alternates_and_is_condition_independent() -> None:
    humans = [f"human_{index}" for index in range(3)]
    generated = [f"ai_{index}" for index in range(3)]
    first = mirrored_demonstration_order(humans, generated, "English::source::target_1")
    second = mirrored_demonstration_order(humans, generated, "English::source::target_1")
    assert first == second
    assert set(first[::2]) in (set(humans), set(generated))
    assert set(first[1::2]) in (set(humans), set(generated))
    assert set(first[::2]) != set(first[1::2])


def test_call_id_changes_for_active_factors_and_excludes_regime_and_truth_by_design() -> None:
    base = identity()
    assert base.call_id == identity().call_id
    assert "regime" not in base.validated_payload()
    assert "truth_label" not in base.validated_payload()
    for field, value in (
        ("condition", "ZS_CONFIDENCE"),
        ("review_record_id", "generated::qwen35_9b::target_1"),
        ("judge_backend", BACKENDS[1]),
        ("prompt_sha256", "3" * 64),
        ("decoding_sha256", "4" * 64),
        ("output_schema_sha256", "5" * 64),
    ):
        assert replace(base, **{field: value}).call_id != base.call_id


def test_zero_shot_call_identity_rejects_demonstrations() -> None:
    with pytest.raises(JudgeProtocolError):
        identity(demonstration_set_sha256="9" * 64).call_id


def test_json_schema_files_match_parser_contract() -> None:
    binary = json.loads(
        (ROOT / "configs/judge/maideup_llm_judge_final_v1/response_schemas/zero_shot_binary_response_v1.schema.json").read_text()
    )
    confidence = json.loads(
        (ROOT / "configs/judge/maideup_llm_judge_final_v1/response_schemas/zero_shot_confidence_response_v1.schema.json").read_text()
    )
    assert binary["required"] == ["label"]
    assert binary["additionalProperties"] is False
    assert confidence["required"] == ["label", "confidence"]
    assert confidence["properties"]["confidence"]["minimum"] == 0.5
    assert confidence["properties"]["confidence"]["maximum"] == 1.0

