#!/usr/bin/env python3
"""Universal lossless outer-serialization normalization for MAIDE-UP outputs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import NamedTuple


NORMALIZATION_RULE_ID = "maideup_lossless_serialization_v1"
OUTER_LINE_WHITESPACE = frozenset("\t\v\f ")
OPENING_FORMS = {
    "```": "markdown_fence_unlabeled",
    "```json": "markdown_fence_json",
}
CLOSING_FENCE = "```"


class _LogicalLine(NamedTuple):
    payload: str
    start: int
    payload_end: int
    delimiter: str | None
    end: int


@dataclass(frozen=True)
class NormalizationResult:
    """An immutable raw continuation and its derived parser candidate."""

    raw_text: str
    candidate_text: str
    normalization_applied: bool
    normalization_rule_id: str
    normalization_matched_form: str | None
    normalization_reason: str
    raw_output_sha256: str
    normalized_candidate_sha256: str


def text_sha256(text: str) -> str:
    """Hash the exact decoded string encoded as UTF-8 without transformations."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _logical_lines(text: str) -> list[_LogicalLine]:
    """Split only at LF and CRLF; a bare CR remains ordinary line payload."""
    lines: list[_LogicalLine] = []
    start = 0
    while True:
        lf = text.find("\n", start)
        if lf < 0:
            break
        if lf > start and text[lf - 1] == "\r":
            payload_end = lf - 1
            delimiter = "\r\n"
        else:
            payload_end = lf
            delimiter = "\n"
        lines.append(_LogicalLine(text[start:payload_end], start, payload_end, delimiter, lf + 1))
        start = lf + 1
    if start < len(text):
        lines.append(_LogicalLine(text[start:], start, len(text), None, len(text)))
    return lines


def _is_complete_outer_whitespace_line(line: _LogicalLine) -> bool:
    return line.delimiter is not None and all(
        character in OUTER_LINE_WHITESPACE for character in line.payload
    )


def _looks_like_nested_fence_line(payload: str) -> bool:
    """Reject additional Markdown fence lines without scanning ordinary backticks."""
    candidate = payload.lstrip(" \t")
    return candidate.startswith("```") or candidate.startswith("~~~")


def _not_applied(raw_text: str, reason: str) -> NormalizationResult:
    digest = text_sha256(raw_text)
    return NormalizationResult(
        raw_text=raw_text,
        candidate_text=raw_text,
        normalization_applied=False,
        normalization_rule_id=NORMALIZATION_RULE_ID,
        normalization_matched_form=None,
        normalization_reason=reason,
        raw_output_sha256=digest,
        normalized_candidate_sha256=digest,
    )


def normalize_output_serialization(raw_text: str) -> NormalizationResult:
    """Remove one exact, complete outer fence and nothing from its interior.

    Optional outer whitespace is recognized only on complete LF/CRLF-delimited
    lines. Fence-line payloads are compared exactly and are never stripped.
    """
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a decoded Python string")
    lines = _logical_lines(raw_text)
    if not lines:
        return _not_applied(raw_text, "empty_or_no_logical_lines")

    first = 0
    while first < len(lines) and _is_complete_outer_whitespace_line(lines[first]):
        first += 1
    if first >= len(lines):
        return _not_applied(raw_text, "outer_whitespace_only")

    opening = lines[first]
    matched_form = OPENING_FORMS.get(opening.payload)
    if matched_form is None or opening.delimiter is None:
        return _not_applied(raw_text, "opening_fence_line_not_exact")

    last = len(lines) - 1
    while last > first and _is_complete_outer_whitespace_line(lines[last]):
        last -= 1
    closing = lines[last]
    if closing.payload != CLOSING_FENCE:
        return _not_applied(raw_text, "closing_fence_line_not_exact")
    if last <= first + 1:
        return _not_applied(raw_text, "empty_interior")

    preceding = lines[last - 1]
    if preceding.delimiter not in {"\n", "\r\n"} or preceding.end != closing.start:
        return _not_applied(raw_text, "missing_closing_framing_newline")

    interior_lines = lines[first + 1 : last]
    if any(_looks_like_nested_fence_line(line.payload) for line in interior_lines):
        return _not_applied(raw_text, "additional_or_nested_fence_line")

    candidate_start = opening.end
    candidate_end = preceding.payload_end
    if candidate_end <= candidate_start:
        return _not_applied(raw_text, "empty_interior")
    candidate = raw_text[candidate_start:candidate_end]
    return NormalizationResult(
        raw_text=raw_text,
        candidate_text=candidate,
        normalization_applied=True,
        normalization_rule_id=NORMALIZATION_RULE_ID,
        normalization_matched_form=matched_form,
        normalization_reason="exact_complete_outer_markdown_fence",
        raw_output_sha256=text_sha256(raw_text),
        normalized_candidate_sha256=text_sha256(candidate),
    )
