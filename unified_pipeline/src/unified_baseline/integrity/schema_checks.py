from __future__ import annotations

from dataclasses import dataclass

from ..data.preprocess import normalize_optional_string, normalize_text, normalize_token
from ..data.schema import GeneratedReviewRow

_GENERATED_LABEL = normalize_token("generated")
_ALLOWED_SPLITS = {"train", "test"}


@dataclass(frozen=True, slots=True)
class SchemaCheckResult:
    has_required_fields: bool
    is_blank_text: bool
    usable: bool
    missing_fields: tuple[str, ...]


def check_generated_row_schema(row: GeneratedReviewRow) -> SchemaCheckResult:
    missing_fields: list[str] = []

    if normalize_optional_string(row.review_id) is None:
        missing_fields.append("review_id")
    if row.text is None:
        missing_fields.append("text")
    if normalize_optional_string(row.label) is None:
        missing_fields.append("label")
    elif normalize_token(row.label) != _GENERATED_LABEL:
        missing_fields.append("label")

    if normalize_optional_string(row.split) is None:
        missing_fields.append("split")
    elif normalize_token(row.split) not in _ALLOWED_SPLITS:
        missing_fields.append("split")

    if normalize_optional_string(row.language) is None:
        missing_fields.append("language")
    if normalize_optional_string(row.domain) is None:
        missing_fields.append("domain")
    if normalize_optional_string(row.source_human_review_id) is None:
        missing_fields.append("source_human_review_id")
    if normalize_optional_string(row.generator_backend) is None:
        missing_fields.append("generator_backend")
    if normalize_optional_string(row.prompt_name) is None:
        missing_fields.append("prompt_name")
    if normalize_optional_string(row.prompt_version) is None:
        missing_fields.append("prompt_version")

    normalized_text = normalize_text(row.text)
    is_blank_text = normalized_text is None
    has_required_fields = len(missing_fields) == 0
    usable = has_required_fields and not is_blank_text

    return SchemaCheckResult(
        has_required_fields=has_required_fields,
        is_blank_text=is_blank_text,
        usable=usable,
        missing_fields=tuple(missing_fields),
    )
