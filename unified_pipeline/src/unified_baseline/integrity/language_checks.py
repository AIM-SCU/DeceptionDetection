from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from ..data.preprocess import normalize_text, normalize_token
from ..data.schema import GeneratedReviewRow

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass(frozen=True, slots=True)
class LanguageCheckResult:
    language_check_applied: bool
    expected_script_present: bool | None
    unexpected_script_present: bool | None
    language_check_pass: bool | None


def check_language_rows(rows: Sequence[GeneratedReviewRow], *, language: str) -> tuple[LanguageCheckResult, ...]:
    normalized_language = normalize_token(language) or ""
    if normalized_language in {"nepali", "nep"}:
        return tuple(_check_nepali_row(row.text) for row in rows)
    if normalized_language in {"english", "eng", "en"}:
        return tuple(_check_english_row(row.text) for row in rows)
    return tuple(
        LanguageCheckResult(
            language_check_applied=False,
            expected_script_present=None,
            unexpected_script_present=None,
            language_check_pass=None,
        )
        for _ in rows
    )


def _check_nepali_row(text: str | None) -> LanguageCheckResult:
    normalized = normalize_text(text) or ""
    expected_script_present = bool(DEVANAGARI_RE.search(normalized))
    unexpected_script_present = bool(LATIN_RE.search(normalized))
    return LanguageCheckResult(
        language_check_applied=True,
        expected_script_present=expected_script_present,
        unexpected_script_present=unexpected_script_present,
        language_check_pass=expected_script_present,
    )


def _check_english_row(text: str | None) -> LanguageCheckResult:
    normalized = normalize_text(text) or ""
    expected_script_present = bool(LATIN_RE.search(normalized))
    unexpected_script_present = bool(DEVANAGARI_RE.search(normalized))
    return LanguageCheckResult(
        language_check_applied=True,
        expected_script_present=expected_script_present,
        unexpected_script_present=unexpected_script_present,
        language_check_pass=expected_script_present,
    )
