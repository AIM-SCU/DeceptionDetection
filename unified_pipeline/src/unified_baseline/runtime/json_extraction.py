from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True, slots=True)
class ExtractedJsonObject:
    cleaned_text: str
    json_text: str
    payload: dict[str, Any]
    prefix_text: str
    removed_think_block_count: int


def extract_json_object(raw_output: str) -> ExtractedJsonObject:
    stripped = raw_output.strip()
    without_think, removed_think_block_count = strip_think_blocks(stripped)
    cleaned = without_think.strip()

    saw_unclosed_object = False
    last_decode_error: json.JSONDecodeError | None = None

    for start_index, character in enumerate(cleaned):
        if character != "{":
            continue

        end_index = _find_balanced_json_object_end(cleaned, start_index)
        if end_index is None:
            saw_unclosed_object = True
            continue

        candidate = cleaned[start_index : end_index + 1]
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_decode_error = exc
            continue

        if not isinstance(payload, dict):
            last_decode_error = None
            continue

        return ExtractedJsonObject(
            cleaned_text=cleaned,
            json_text=candidate,
            payload={str(key): value for key, value in payload.items()},
            prefix_text=cleaned[:start_index].strip(),
            removed_think_block_count=removed_think_block_count,
        )

    if saw_unclosed_object:
        raise ValueError("output appears truncated before a JSON object completed")
    if last_decode_error is not None:
        raise ValueError(f"output did not contain a valid JSON object: {last_decode_error}")
    raise ValueError("output did not contain a JSON object")


def strip_think_blocks(text: str) -> tuple[str, int]:
    cleaned = text
    removed_total = 0

    while True:
        cleaned, removed_count = _THINK_BLOCK_RE.subn("", cleaned)
        removed_total += removed_count
        if removed_count == 0:
            break

    return cleaned, removed_total


def _find_balanced_json_object_end(text: str, start_index: int) -> int | None:
    depth = 0
    in_string = False
    escape = False

    for index in range(start_index, len(text)):
        character = text[index]

        if in_string:
            if escape:
                escape = False
            elif character == "\\":
                escape = True
            elif character == '"':
                in_string = False
            continue

        if character == '"':
            in_string = True
            continue
        if character == "{":
            depth += 1
            continue
        if character == "}":
            depth -= 1
            if depth == 0:
                return index
            if depth < 0:
                return None

    return None
