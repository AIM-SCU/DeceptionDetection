from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from maideup_llm_judge_serialization_v2 import (  # noqa: E402
    SerializationV2Error,
    parse_response_v2,
)
from reconcile_maideup_zero_shot_canary_v2 import (  # noqa: E402
    validate_runtime_template,
)


def parse(raw: str, condition: str = "ZS_BINARY"):
    return parse_response_v2(
        raw,
        condition,
        inference_call_id="call_test",
        source_attempt_id="attempt_test",
        serialization_contract_sha256="a" * 64,
        parser_contract_sha256="b" * 64,
    )


@pytest.mark.parametrize(
    ("raw", "condition", "form", "expected"),
    [
        ('{"label":"HUMAN"}', "ZS_BINARY", "bare_json", {"label": "HUMAN"}),
        ('{\n  "label": "AI GENERATED"\n}', "ZS_BINARY", "bare_json", {"label": "AI GENERATED"}),
        ('```json\n{\n  "label": "HUMAN"\n}\n```', "ZS_BINARY", "json_fence", {"label": "HUMAN"}),
        ('```json\n{\n  "label": "HUMAN",\n  "confidence": 0.85\n}\n```', "ZS_CONFIDENCE", "json_fence", {"label": "HUMAN", "confidence": 0.85}),
        ('{"label":"HUMAN","confidence":0.50}', "ZS_CONFIDENCE", "bare_json", {"label": "HUMAN", "confidence": 0.5}),
        ('{"label":"AI GENERATED","confidence":1.00}', "ZS_CONFIDENCE", "bare_json", {"label": "AI GENERATED", "confidence": 1.0}),
    ],
)
def test_valid_forms_and_both_schemas(raw, condition, form, expected):
    result = parse(raw, condition)
    assert result.serialization_form == form
    assert result.lossless_outer_unwrapping_occurred is (form == "json_fence")
    assert result.canonical_parsed_object == expected


@pytest.mark.parametrize(
    "raw",
    [
        'prose\n```json\n{"label":"HUMAN"}\n```',
        '```json\n{"label":"HUMAN"}\n```\nprose',
        '```\n{"label":"HUMAN"}\n```',
        '```JSON\n{"label":"HUMAN"}\n```',
        '```python\n{"label":"HUMAN"}\n```',
        '```json\n{"label":"HUMAN"}\n```\n```json\n{"label":"HUMAN"}\n```',
        '```json\n```json\n{"label":"HUMAN"}\n```\n```',
        '```json\n{"label":"HUMAN"}\n',
        '```json\r\n{"label":"HUMAN"}\r\n```',
    ],
)
def test_invalid_outer_serialization(raw):
    with pytest.raises(SerializationV2Error):
        parse(raw)


@pytest.mark.parametrize(
    ("raw", "condition"),
    [
        ('```json\n{"label":}\n```', "ZS_BINARY"),
        ('{"label":"HUMAN","label":"AI GENERATED"}', "ZS_BINARY"),
        ('{"label":"HUMAN","extra":1}', "ZS_BINARY"),
        ('{"label":"human"}', "ZS_BINARY"),
        ('{"label":"HUMAN","confidence":"0.85"}', "ZS_CONFIDENCE"),
        ('{"label":"HUMAN","confidence":0.49}', "ZS_CONFIDENCE"),
        ('{"label":"HUMAN","confidence":1.01}', "ZS_CONFIDENCE"),
        ('{"label":"HUMAN","confidence":NaN}', "ZS_CONFIDENCE"),
        ('{"label":"HUMAN"', "ZS_BINARY"),
        ('{"label":"HUMAN"}{"label":"HUMAN"}', "ZS_BINARY"),
    ],
)
def test_invalid_inner_json_or_schema(raw, condition):
    with pytest.raises(SerializationV2Error):
        parse(raw, condition)


def test_raw_provenance_is_byte_exact_and_values_are_not_changed():
    raw = '```json\n{\n  "label": "AI GENERATED",\n  "confidence": 0.50\n}\n```'
    result = parse(raw, "ZS_CONFIDENCE")
    assert result.original_raw_response == raw
    assert result.original_raw_response_sha256 == hashlib.sha256(raw.encode()).hexdigest()
    assert result.canonical_parsed_object == {"label": "AI GENERATED", "confidence": 0.5}
    assert result.inference_call_id == "call_test"
    assert result.parsing_artifact_id.startswith("parse_")


def test_legacy_empty_runtime_metadata_is_valid():
    assert validate_runtime_template("llama31_8b_instruct", {}, "tokenizer.apply_chat_template") is None
    assert validate_runtime_template("ministral_8b", {}, "tokenizer.apply_chat_template") is None
    assert validate_runtime_template("aya_expanse_8b", {}, "tokenizer.apply_chat_template") is None
    assert validate_runtime_template("command_r7b", {}, "tokenizer.apply_chat_template") is None


def test_genuine_template_mismatch_still_fails():
    assert validate_runtime_template("llama31_8b_instruct", {"template_interface": "wrong"}, "tokenizer.apply_chat_template") == "wrong_chat_template"
    assert validate_runtime_template("gemma3_12b", {}, "processor.apply_chat_template") == "wrong_chat_template"
