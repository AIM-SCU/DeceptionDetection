#!/usr/bin/env python3
"""Lossless serialization parser for MAIDE-UP single-review judge protocol v2."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maideup_llm_judge_protocol_v1 import (
    JudgeProtocolError,
    JudgeResponseError,
    canonical_json_bytes,
    parse_judge_response,
    scientific_hash,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]
SERIALIZATION_CONTRACT = ROOT / "configs/judge/maideup_llm_judge_serialization_v2/serialization_contract_v2.json"
PARSER_CONTRACT = ROOT / "configs/judge/maideup_llm_judge_serialization_v2/parser_contract_v2.json"
FENCE_PREFIX = "```json\n"
FENCE_SUFFIX = "\n```"
PARSING_ARTIFACT_DOMAIN = "maideup_single_judge_parsing_artifact_v2"


class SerializationV2Error(ValueError):
    def __init__(self, reason_category: str, message: str) -> None:
        super().__init__(message)
        self.reason_category = reason_category


@dataclass(frozen=True)
class ParsedResponseV2:
    inference_call_id: str
    source_attempt_id: str
    original_raw_response: str
    original_raw_response_sha256: str
    serialization_form: str
    lossless_outer_unwrapping_occurred: bool
    selected_json_text_sha256: str
    canonical_parsed_object: dict[str, Any]
    serialization_contract_sha256: str
    parser_contract_sha256: str
    parsing_artifact_id: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "maideup_single_judge_parsed_response_v2",
            **self.__dict__,
        }


def classify_serialization(raw_response: str) -> tuple[str, str, bool]:
    """Select the entire bare response or losslessly unwrap one exact JSON fence."""

    if not isinstance(raw_response, str):
        raise SerializationV2Error("raw_response_not_text", "raw response must be text")
    exact_boundary = raw_response.startswith(FENCE_PREFIX) and raw_response.endswith(FENCE_SUFFIX)
    if exact_boundary:
        inner = raw_response[len(FENCE_PREFIX) : -len(FENCE_SUFFIX)]
        if not inner:
            raise SerializationV2Error("empty_fenced_content", "exact JSON fence contains no inner text")
        if "```" in inner:
            raise SerializationV2Error("nested_or_multiple_fence", "inner fence markers are forbidden")
        return "json_fence", inner, True
    if "```" in raw_response:
        raise SerializationV2Error(
            "disallowed_fence_wrapper",
            "fence does not match the exact lowercase-json LF-only complete-response grammar",
        )
    return "bare_json", raw_response, False


def _strict_reason(exc: Exception) -> str:
    message = str(exc).casefold()
    if "keys must be exactly" in message or "duplicate json key" in message:
        return "strict_schema_keys"
    if "label must" in message:
        return "strict_invalid_label"
    if "confidence" in message:
        return "strict_invalid_confidence"
    return "strict_invalid_json"


def parse_response_v2(
    raw_response: str,
    condition: str,
    *,
    inference_call_id: str,
    source_attempt_id: str,
    serialization_contract_sha256: str | None = None,
    parser_contract_sha256: str | None = None,
) -> ParsedResponseV2:
    form, selected, unwrapped = classify_serialization(raw_response)
    try:
        parsed = parse_judge_response(selected, condition)
    except (JudgeResponseError, JudgeProtocolError) as exc:
        raise SerializationV2Error(_strict_reason(exc), str(exc)) from exc
    raw_sha256 = hashlib.sha256(raw_response.encode("utf-8")).hexdigest()
    serialization_hash = serialization_contract_sha256 or sha256_file(SERIALIZATION_CONTRACT)
    parser_hash = parser_contract_sha256 or sha256_file(PARSER_CONTRACT)
    identity = {
        "inference_call_id": inference_call_id,
        "source_attempt_id": source_attempt_id,
        "original_raw_response_sha256": raw_sha256,
        "serialization_contract_sha256": serialization_hash,
        "parser_contract_sha256": parser_hash,
    }
    return ParsedResponseV2(
        inference_call_id=inference_call_id,
        source_attempt_id=source_attempt_id,
        original_raw_response=raw_response,
        original_raw_response_sha256=raw_sha256,
        serialization_form=form,
        lossless_outer_unwrapping_occurred=unwrapped,
        selected_json_text_sha256=hashlib.sha256(selected.encode("utf-8")).hexdigest(),
        canonical_parsed_object=parsed,
        serialization_contract_sha256=serialization_hash,
        parser_contract_sha256=parser_hash,
        parsing_artifact_id=f"parse_{scientific_hash(PARSING_ARTIFACT_DOMAIN, identity)}",
    )


def canonical_parsed_object_bytes(result: ParsedResponseV2) -> bytes:
    return canonical_json_bytes(result.canonical_parsed_object)
