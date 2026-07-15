from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ..data.preprocess import normalize_text

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class GenerationParseResult:
    text: str
    parsed_ok: bool
    metadata_json: str


def _strip_code_fences(raw_output: str) -> str:
    text = raw_output.strip()
    if text.startswith("```") and text.endswith("```"):
        text = _CODE_FENCE_RE.sub("", text).strip()
    return text


def _extract_review_value(payload: Any, review_field: str) -> str | None:
    if not isinstance(payload, dict):
        return None

    for key, value in payload.items():
        if str(key) == review_field or str(key).casefold() == review_field.casefold():
            return normalize_text(value)
    return None


def parse_generation_output(
    raw_output: str,
    *,
    output_format: str = "json",
    review_field: str = "Review",
) -> GenerationParseResult:
    cleaned_raw = raw_output.strip()
    metadata: dict[str, Any] = {
        "output_format": output_format,
        "review_field": review_field,
        "raw_length": len(raw_output),
    }

    if output_format == "plain_text":
        text = normalize_text(cleaned_raw) or ""
        metadata["parsed_as_json"] = False
        metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        return GenerationParseResult(text=text, parsed_ok=bool(text), metadata_json=metadata_json)

    if output_format != "json":
        raise ValueError(f"unsupported generation output format: {output_format!r}")

    json_candidate = _strip_code_fences(cleaned_raw)
    try:
        payload = json.loads(json_candidate)
    except json.JSONDecodeError as exc:
        metadata["parsed_as_json"] = False
        metadata["json_error"] = str(exc)
        text = normalize_text(cleaned_raw) or ""
        metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        return GenerationParseResult(text=text, parsed_ok=False, metadata_json=metadata_json)

    review_text = _extract_review_value(payload, review_field)
    if review_text is None:
        metadata["parsed_as_json"] = False
        metadata["json_error"] = f"JSON output did not contain review field {review_field!r}"
        text = normalize_text(cleaned_raw) or ""
        metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        return GenerationParseResult(text=text, parsed_ok=False, metadata_json=metadata_json)

    metadata["parsed_as_json"] = True
    metadata["json_keys"] = sorted(payload.keys()) if isinstance(payload, dict) else []
    metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
    return GenerationParseResult(text=review_text, parsed_ok=True, metadata_json=metadata_json)
