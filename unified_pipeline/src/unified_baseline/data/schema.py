from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .preprocess import normalize_optional_string, normalize_text, normalize_token

CANONICAL_COLUMNS: tuple[str, ...] = (
    "review_id",
    "text",
    "label",
    "split",
    "language",
    "domain",
    "sentiment",
    "source",
    "metadata_json",
)

GENERATED_COLUMNS: tuple[str, ...] = (
    "review_id",
    "source_human_review_id",
    "text",
    "label",
    "split",
    "language",
    "domain",
    "sentiment",
    "source",
    "generator_backend",
    "prompt_name",
    "prompt_version",
    "generation_attempt",
    "raw_output",
    "parsed_ok",
    "metadata_json",
)

EVAL_INPUT_REVIEW_COLUMNS: tuple[str, ...] = (
    "review_id",
    "text",
    "label",
    "split",
    "language",
    "domain",
    "sentiment",
    "source",
    "metadata_json",
    "source_human_review_id",
    "generator_backend",
    "prompt_name",
    "prompt_version",
)

INTEGRITY_FLAG_COLUMNS: tuple[str, ...] = (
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
)

PAIRWISE_EVAL_INPUT_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "comparison_group_id",
    "pair_family",
    "swap_flag",
    "k_index",
    "anchor_review_id",
    "anchor_label",
    "generated_review_id",
    "human_review_id",
    "left_review_id",
    "right_review_id",
    "left_text",
    "right_text",
    "left_label",
    "right_label",
    "language",
    "domain",
    "sentiment",
)

TEXT_COLUMN_ALIASES: tuple[str, ...] = ("text", "review", "review_text", "content", "body")
REVIEW_ID_COLUMN_ALIASES: tuple[str, ...] = ("review_id", "id", "row_id", "uid")
LANGUAGE_COLUMN_ALIASES: tuple[str, ...] = ("language", "lang")
DOMAIN_COLUMN_ALIASES: tuple[str, ...] = ("domain",)
SENTIMENT_COLUMN_ALIASES: tuple[str, ...] = ("sentiment", "polarity", "label_sentiment")
SOURCE_COLUMN_ALIASES: tuple[str, ...] = ("source",)
LABEL_COLUMN_ALIASES: tuple[str, ...] = ("label",)
SPLIT_COLUMN_ALIASES: tuple[str, ...] = ("split",)
METADATA_JSON_COLUMN_ALIASES: tuple[str, ...] = ("metadata_json", "metadata", "meta_json")

_COLUMN_NORMALIZATION_RE = re.compile(r"[\s\-]+")


def canonicalize_column_name(name: str) -> str:
    normalized = _COLUMN_NORMALIZATION_RE.sub("_", name.strip().lower())
    return re.sub(r"_+", "_", normalized)


def find_column_name(fieldnames: Iterable[str], aliases: Sequence[str]) -> str | None:
    canonical_lookup = {
        canonicalize_column_name(str(fieldname)): str(fieldname)
        for fieldname in fieldnames
        if fieldname is not None
    }
    for alias in aliases:
        match = canonical_lookup.get(canonicalize_column_name(alias))
        if match is not None:
            return match
    return None


def validate_required_fields(row: Mapping[str, Any], required_fields: Sequence[str], *, context: str) -> None:
    missing = [field for field in required_fields if normalize_optional_string(row.get(field)) is None]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{context}: missing required fields: {joined}")


def parse_metadata_json(metadata_json: str | None, *, context: str) -> dict[str, Any]:
    if normalize_optional_string(metadata_json) is None:
        return {}
    try:
        payload = json.loads(str(metadata_json))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{context}: invalid metadata_json: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"{context}: metadata_json must decode to a JSON object")
    return {str(key): value for key, value in payload.items()}


@dataclass(frozen=True, slots=True)
class CanonicalReviewRow:
    review_id: str
    text: str
    label: str
    split: str | None
    language: str
    domain: str
    sentiment: str | None
    source: str | None
    metadata_json: str | None

    def to_dict(self) -> dict[str, str | None]:
        return {column: getattr(self, column) for column in CANONICAL_COLUMNS}

    def with_split(self, split: str | None) -> "CanonicalReviewRow":
        return replace(self, split=split)

    def metadata_dict(self) -> dict[str, Any]:
        return parse_metadata_json(self.metadata_json, context=f"review_id={self.review_id}")


@dataclass(frozen=True, slots=True)
class GeneratedReviewRow:
    review_id: str
    source_human_review_id: str
    text: str
    label: str
    split: str
    language: str
    domain: str
    sentiment: str | None
    source: str | None
    generator_backend: str
    prompt_name: str
    prompt_version: str
    generation_attempt: int
    raw_output: str
    parsed_ok: bool
    metadata_json: str | None

    def to_dict(self) -> dict[str, str | int | None]:
        return {
            "review_id": self.review_id,
            "source_human_review_id": self.source_human_review_id,
            "text": self.text,
            "label": self.label,
            "split": self.split,
            "language": self.language,
            "domain": self.domain,
            "sentiment": self.sentiment,
            "source": self.source,
            "generator_backend": self.generator_backend,
            "prompt_name": self.prompt_name,
            "prompt_version": self.prompt_version,
            "generation_attempt": self.generation_attempt,
            "raw_output": self.raw_output,
            "parsed_ok": "true" if self.parsed_ok else "false",
            "metadata_json": self.metadata_json,
        }

    def metadata_dict(self) -> dict[str, Any]:
        return parse_metadata_json(self.metadata_json, context=f"generated review_id={self.review_id}")


@dataclass(frozen=True, slots=True)
class GeneratedIntegrityRow:
    generated_row: GeneratedReviewRow
    has_required_fields: bool
    is_blank_text: bool
    usable: bool
    usable_for_detector: bool
    detector_exclusion_reason: str | None
    dup_exact_within_split: bool
    dup_exact_global: bool
    matches_exemplar_exact: bool
    matches_human_train_exact: bool
    matches_human_test_exact: bool
    matches_any_human_exact: bool
    language_check_applied: bool
    expected_script_present: bool
    unexpected_script_present: bool
    language_check_pass: bool

    def __getattr__(self, name: str) -> Any:
        return getattr(self.generated_row, name)

    def to_dict(self) -> dict[str, str | int | None]:
        row = dict(self.generated_row.to_dict())
        row.update(
            {
                "has_required_fields": "true" if self.has_required_fields else "false",
                "is_blank_text": "true" if self.is_blank_text else "false",
                "usable": "true" if self.usable else "false",
                "usable_for_detector": "true" if self.usable_for_detector else "false",
                "detector_exclusion_reason": self.detector_exclusion_reason,
                "dup_exact_within_split": "true" if self.dup_exact_within_split else "false",
                "dup_exact_global": "true" if self.dup_exact_global else "false",
                "matches_exemplar_exact": "true" if self.matches_exemplar_exact else "false",
                "matches_human_train_exact": "true" if self.matches_human_train_exact else "false",
                "matches_human_test_exact": "true" if self.matches_human_test_exact else "false",
                "matches_any_human_exact": "true" if self.matches_any_human_exact else "false",
                "language_check_applied": "true" if self.language_check_applied else "false",
                "expected_script_present": "true" if self.expected_script_present else "false",
                "unexpected_script_present": "true" if self.unexpected_script_present else "false",
                "language_check_pass": "true" if self.language_check_pass else "false",
            }
        )
        return row


@dataclass(frozen=True, slots=True)
class EvalInputReviewRow:
    review_id: str
    text: str
    label: str
    split: str
    language: str
    domain: str
    sentiment: str | None
    source: str | None
    metadata_json: str | None
    source_human_review_id: str | None
    generator_backend: str | None
    prompt_name: str | None
    prompt_version: str | None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "review_id": self.review_id,
            "text": self.text,
            "label": self.label,
            "split": self.split,
            "language": self.language,
            "domain": self.domain,
            "sentiment": self.sentiment,
            "source": self.source,
            "metadata_json": self.metadata_json,
            "source_human_review_id": self.source_human_review_id,
            "generator_backend": self.generator_backend,
            "prompt_name": self.prompt_name,
            "prompt_version": self.prompt_version,
        }


@dataclass(frozen=True, slots=True)
class PairwiseEvalInputRow:
    pair_id: str
    comparison_group_id: str
    pair_family: str
    swap_flag: bool
    k_index: int
    anchor_review_id: str
    anchor_label: str
    generated_review_id: str
    human_review_id: str
    left_review_id: str
    right_review_id: str
    left_text: str
    right_text: str
    left_label: str
    right_label: str
    language: str
    domain: str
    sentiment: str | None

    def to_dict(self) -> dict[str, str | int | None]:
        return {
            "pair_id": self.pair_id,
            "comparison_group_id": self.comparison_group_id,
            "pair_family": self.pair_family,
            "swap_flag": "true" if self.swap_flag else "false",
            "k_index": self.k_index,
            "anchor_review_id": self.anchor_review_id,
            "anchor_label": self.anchor_label,
            "generated_review_id": self.generated_review_id,
            "human_review_id": self.human_review_id,
            "left_review_id": self.left_review_id,
            "right_review_id": self.right_review_id,
            "left_text": self.left_text,
            "right_text": self.right_text,
            "left_label": self.left_label,
            "right_label": self.right_label,
            "language": self.language,
            "domain": self.domain,
            "sentiment": self.sentiment,
        }


def _normalized_key_map(row: Mapping[str, Any]) -> dict[str, str]:
    key_map: dict[str, str] = {}
    for raw_key in row.keys():
        if raw_key is None:
            continue
        key = canonicalize_column_name(str(raw_key))
        key_map.setdefault(key, str(raw_key))
    return key_map


def _pick_row_value(row: Mapping[str, Any], aliases: Sequence[str]) -> Any | None:
    key_map = _normalized_key_map(row)
    for alias in aliases:
        raw_key = key_map.get(canonicalize_column_name(alias))
        if raw_key is not None:
            return row.get(raw_key)
    return None


def _generate_review_id(
    *,
    row_index: int | None,
    text: str,
    language: str,
    domain: str,
    sentiment: str | None,
    source: str | None,
) -> str:
    payload = {
        "row_index": row_index,
        "text": text,
        "language": language,
        "domain": domain,
        "sentiment": sentiment,
        "source": source,
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    index_fragment = f"{row_index:06d}" if row_index is not None else "000000"
    return f"auto_{index_fragment}_{digest}"


def normalize_review_row(
    raw_row: Mapping[str, Any],
    *,
    row_index: int | None = None,
    default_language: str | None = None,
    default_domain: str | None = None,
    default_label: str = "human",
) -> CanonicalReviewRow:
    context = f"row {row_index}" if row_index is not None else "row"

    text = normalize_text(_pick_row_value(raw_row, TEXT_COLUMN_ALIASES))
    if text is None:
        raise ValueError(f"{context}: missing required text")

    review_id = normalize_optional_string(_pick_row_value(raw_row, REVIEW_ID_COLUMN_ALIASES))
    language_value = normalize_optional_string(_pick_row_value(raw_row, LANGUAGE_COLUMN_ALIASES))
    domain_value = normalize_optional_string(_pick_row_value(raw_row, DOMAIN_COLUMN_ALIASES))
    sentiment = normalize_optional_string(_pick_row_value(raw_row, SENTIMENT_COLUMN_ALIASES))
    source = normalize_optional_string(_pick_row_value(raw_row, SOURCE_COLUMN_ALIASES))
    raw_label = normalize_optional_string(_pick_row_value(raw_row, LABEL_COLUMN_ALIASES))
    raw_metadata_json = normalize_optional_string(_pick_row_value(raw_row, METADATA_JSON_COLUMN_ALIASES))
    raw_split = normalize_optional_string(_pick_row_value(raw_row, SPLIT_COLUMN_ALIASES))

    if language_value is None:
        if default_language is None:
            raise ValueError(f"{context}: missing required language")
        language = default_language
    else:
        language = default_language or language_value
        if default_language is not None and normalize_token(language_value) != normalize_token(default_language):
            raise ValueError(f"{context}: language value {language_value!r} does not match configured language {default_language!r}")

    if domain_value is None:
        if default_domain is None:
            raise ValueError(f"{context}: missing required domain")
        domain = default_domain
    else:
        domain = default_domain or domain_value
        if default_domain is not None and normalize_token(domain_value) != normalize_token(default_domain):
            raise ValueError(f"{context}: domain value {domain_value!r} does not match configured domain {default_domain!r}")

    if review_id is None:
        review_id = _generate_review_id(
            row_index=row_index,
            text=text,
            language=language,
            domain=domain,
            sentiment=sentiment,
            source=source,
        )

    metadata: dict[str, Any] = {}
    used_keys = {
        canonicalize_column_name(alias)
        for alias in (
            *TEXT_COLUMN_ALIASES,
            *REVIEW_ID_COLUMN_ALIASES,
            *LANGUAGE_COLUMN_ALIASES,
            *DOMAIN_COLUMN_ALIASES,
            *SENTIMENT_COLUMN_ALIASES,
            *SOURCE_COLUMN_ALIASES,
            *LABEL_COLUMN_ALIASES,
            *SPLIT_COLUMN_ALIASES,
            *METADATA_JSON_COLUMN_ALIASES,
        )
    }
    for raw_key, raw_value in raw_row.items():
        if raw_key is None:
            continue
        canonical_key = canonicalize_column_name(str(raw_key))
        if canonical_key in used_keys:
            continue
        cleaned_value = normalize_optional_string(raw_value)
        if cleaned_value is not None:
            metadata[str(raw_key)] = cleaned_value

    if raw_label is not None and normalize_token(raw_label) != normalize_token(default_label):
        metadata.setdefault("input_label", raw_label)
    if raw_split is not None:
        metadata.setdefault("input_split", raw_split)

    metadata_json: str | None
    if raw_metadata_json is not None:
        metadata_json = raw_metadata_json
    elif metadata:
        metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
    else:
        metadata_json = None

    row = CanonicalReviewRow(
        review_id=review_id,
        text=text,
        label=default_label,
        split=None,
        language=language,
        domain=domain,
        sentiment=sentiment,
        source=source,
        metadata_json=metadata_json,
    )
    validate_required_fields(row.to_dict(), ("review_id", "text", "label", "language", "domain"), context=context)
    return row


def canonical_row_to_dict(row: CanonicalReviewRow) -> dict[str, str | None]:
    return row.to_dict()


def write_canonical_csv(path: Path, rows: Iterable[CanonicalReviewRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CANONICAL_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


def _parse_bool(value: Any, *, context: str) -> bool:
    text = normalize_optional_string(value)
    if text is None:
        raise ValueError(f"{context}: missing required boolean value")
    lowered = text.casefold()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"{context}: invalid boolean value {value!r}")


def _load_csv_rows(path: Path) -> csv.DictReader:
    handle = path.open("r", encoding="utf-8-sig", newline="")
    reader = csv.DictReader(handle)
    if reader.fieldnames is None:
        handle.close()
        raise ValueError(f"CSV file has no header row: {path}")
    return reader


def load_canonical_rows(path: Path, *, expected_split: str | None = None, expected_label: str | None = None) -> tuple[CanonicalReviewRow, ...]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"canonical CSV does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"canonical CSV is not a file: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"canonical CSV has no header row: {path}")
        missing_columns = [column for column in CANONICAL_COLUMNS if column not in reader.fieldnames]
        if missing_columns:
            raise ValueError(f"canonical CSV is missing required columns: {', '.join(missing_columns)}")

        rows: list[CanonicalReviewRow] = []
        for row_index, raw_row in enumerate(reader, start=2):
            context = f"{path} row {row_index}"
            row = CanonicalReviewRow(
                review_id=normalize_optional_string(raw_row.get("review_id")) or raise_value(f"{context}: missing review_id"),
                text=normalize_text(raw_row.get("text")) or raise_value(f"{context}: missing text"),
                label=normalize_optional_string(raw_row.get("label")) or raise_value(f"{context}: missing label"),
                split=normalize_optional_string(raw_row.get("split")),
                language=normalize_optional_string(raw_row.get("language")) or raise_value(f"{context}: missing language"),
                domain=normalize_optional_string(raw_row.get("domain")) or raise_value(f"{context}: missing domain"),
                sentiment=normalize_optional_string(raw_row.get("sentiment")),
                source=normalize_optional_string(raw_row.get("source")),
                metadata_json=normalize_optional_string(raw_row.get("metadata_json")),
            )
            if expected_split is not None and normalize_token(row.split) != normalize_token(expected_split):
                raise ValueError(f"{context}: expected split {expected_split!r} but found {row.split!r}")
            if expected_label is not None and normalize_token(row.label) != normalize_token(expected_label):
                raise ValueError(f"{context}: expected label {expected_label!r} but found {row.label!r}")
            rows.append(row)
    return tuple(rows)


def load_generated_rows(path: Path, *, allow_blank_text: bool = False) -> tuple[GeneratedReviewRow, ...]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"generated CSV does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"generated CSV is not a file: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"generated CSV has no header row: {path}")
        missing_columns = [column for column in GENERATED_COLUMNS if column not in reader.fieldnames]
        if missing_columns:
            raise ValueError(f"generated CSV is missing required columns: {', '.join(missing_columns)}")

        rows: list[GeneratedReviewRow] = []
        for row_index, raw_row in enumerate(reader, start=2):
            context = f"{path} row {row_index}"
            raw_text = normalize_text(raw_row.get("text"))
            if raw_text is None and not allow_blank_text:
                raise ValueError(f"{context}: missing text")
            row = GeneratedReviewRow(
                review_id=normalize_optional_string(raw_row.get("review_id")) or raise_value(f"{context}: missing review_id"),
                source_human_review_id=normalize_optional_string(raw_row.get("source_human_review_id"))
                or raise_value(f"{context}: missing source_human_review_id"),
                text=raw_text if raw_text is not None else "",
                label=normalize_optional_string(raw_row.get("label")) or raise_value(f"{context}: missing label"),
                split=normalize_optional_string(raw_row.get("split")) or raise_value(f"{context}: missing split"),
                language=normalize_optional_string(raw_row.get("language")) or raise_value(f"{context}: missing language"),
                domain=normalize_optional_string(raw_row.get("domain")) or raise_value(f"{context}: missing domain"),
                sentiment=normalize_optional_string(raw_row.get("sentiment")),
                source=normalize_optional_string(raw_row.get("source")),
                generator_backend=normalize_optional_string(raw_row.get("generator_backend"))
                or raise_value(f"{context}: missing generator_backend"),
                prompt_name=normalize_optional_string(raw_row.get("prompt_name")) or raise_value(f"{context}: missing prompt_name"),
                prompt_version=normalize_optional_string(raw_row.get("prompt_version"))
                or raise_value(f"{context}: missing prompt_version"),
                generation_attempt=int(normalize_optional_string(raw_row.get("generation_attempt"))
                or raise_value(f"{context}: missing generation_attempt")),
                raw_output=normalize_optional_string(raw_row.get("raw_output")) or "",
                parsed_ok=_parse_bool(raw_row.get("parsed_ok"), context=context),
                metadata_json=normalize_optional_string(raw_row.get("metadata_json")),
            )
            rows.append(row)
    return tuple(rows)


def load_generated_integrity_rows(path: Path) -> tuple[GeneratedIntegrityRow, ...]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"generated integrity CSV does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"generated integrity CSV is not a file: {path}")

    generated_rows = load_generated_rows(path, allow_blank_text=True)

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"generated integrity CSV has no header row: {path}")
        required_flag_columns = tuple(
            column
            for column in INTEGRITY_FLAG_COLUMNS
            if column not in {"usable_for_detector", "detector_exclusion_reason"}
        )
        missing_columns = [column for column in required_flag_columns if column not in reader.fieldnames]
        if missing_columns:
            raise ValueError(f"generated integrity CSV is missing required columns: {', '.join(missing_columns)}")

        records: list[GeneratedIntegrityRow] = []
        for row_index, (generated_row, raw_row) in enumerate(zip(generated_rows, reader), start=2):
            context = f"{path} row {row_index}"
            raw_review_id = normalize_optional_string(raw_row.get("review_id"))
            if raw_review_id is None:
                raise ValueError(f"{context}: missing review_id")
            if normalize_token(raw_review_id) != normalize_token(generated_row.review_id):
                raise ValueError(
                    f"{context}: review_id mismatch between generated row {generated_row.review_id!r} and integrity row {raw_review_id!r}"
                )

            usable = _parse_bool(raw_row.get("usable"), context=context)
            usable_for_detector_raw = normalize_optional_string(raw_row.get("usable_for_detector"))
            usable_for_detector = (
                usable
                if usable_for_detector_raw is None
                else _parse_bool(usable_for_detector_raw, context=context)
            )

            records.append(
                GeneratedIntegrityRow(
                    generated_row=generated_row,
                    has_required_fields=_parse_bool(raw_row.get("has_required_fields"), context=context),
                    is_blank_text=_parse_bool(raw_row.get("is_blank_text"), context=context),
                    usable=usable,
                    usable_for_detector=usable_for_detector,
                    detector_exclusion_reason=normalize_optional_string(raw_row.get("detector_exclusion_reason")),
                    dup_exact_within_split=_parse_bool(raw_row.get("dup_exact_within_split"), context=context),
                    dup_exact_global=_parse_bool(raw_row.get("dup_exact_global"), context=context),
                    matches_exemplar_exact=_parse_bool(raw_row.get("matches_exemplar_exact"), context=context),
                    matches_human_train_exact=_parse_bool(raw_row.get("matches_human_train_exact"), context=context),
                    matches_human_test_exact=_parse_bool(raw_row.get("matches_human_test_exact"), context=context),
                    matches_any_human_exact=_parse_bool(raw_row.get("matches_any_human_exact"), context=context),
                    language_check_applied=_parse_bool(raw_row.get("language_check_applied"), context=context),
                    expected_script_present=_parse_bool(raw_row.get("expected_script_present"), context=context),
                    unexpected_script_present=_parse_bool(raw_row.get("unexpected_script_present"), context=context),
                    language_check_pass=_parse_bool(raw_row.get("language_check_pass"), context=context),
                )
            )

        if len(records) != len(generated_rows):
            raise ValueError(
                f"generated integrity CSV row count changed while loading {path}: "
                f"expected {len(generated_rows)} rows, found {len(records)}"
            )

    return tuple(records)


def load_eval_input_review_rows(
    path: Path,
    *,
    expected_split: str | None = None,
    expected_labels: Sequence[str] | None = None,
) -> tuple[EvalInputReviewRow, ...]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"eval-input CSV does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"eval-input CSV is not a file: {path}")

    normalized_expected_labels = (
        {normalize_token(label) for label in expected_labels} if expected_labels is not None else None
    )

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"eval-input CSV has no header row: {path}")
        missing_columns = [column for column in EVAL_INPUT_REVIEW_COLUMNS if column not in reader.fieldnames]
        if missing_columns:
            raise ValueError(f"eval-input CSV is missing required columns: {', '.join(missing_columns)}")

        rows: list[EvalInputReviewRow] = []
        for row_index, raw_row in enumerate(reader, start=2):
            context = f"{path} row {row_index}"
            row = EvalInputReviewRow(
                review_id=normalize_optional_string(raw_row.get("review_id")) or raise_value(f"{context}: missing review_id"),
                text=normalize_text(raw_row.get("text")) or raise_value(f"{context}: missing text"),
                label=normalize_optional_string(raw_row.get("label")) or raise_value(f"{context}: missing label"),
                split=normalize_optional_string(raw_row.get("split")) or raise_value(f"{context}: missing split"),
                language=normalize_optional_string(raw_row.get("language")) or raise_value(f"{context}: missing language"),
                domain=normalize_optional_string(raw_row.get("domain")) or raise_value(f"{context}: missing domain"),
                sentiment=normalize_optional_string(raw_row.get("sentiment")),
                source=normalize_optional_string(raw_row.get("source")),
                metadata_json=normalize_optional_string(raw_row.get("metadata_json")),
                source_human_review_id=normalize_optional_string(raw_row.get("source_human_review_id")),
                generator_backend=normalize_optional_string(raw_row.get("generator_backend")),
                prompt_name=normalize_optional_string(raw_row.get("prompt_name")),
                prompt_version=normalize_optional_string(raw_row.get("prompt_version")),
            )
            if expected_split is not None and normalize_token(row.split) != normalize_token(expected_split):
                raise ValueError(f"{context}: expected split {expected_split!r} but found {row.split!r}")
            if normalized_expected_labels is not None and normalize_token(row.label) not in normalized_expected_labels:
                raise ValueError(
                    f"{context}: expected label to be one of {sorted(normalized_expected_labels)!r} but found {row.label!r}"
                )
            rows.append(row)

    return tuple(rows)


def load_pairwise_eval_input_rows(
    path: Path,
    *,
    expected_pair_families: Sequence[str] | None = None,
) -> tuple[PairwiseEvalInputRow, ...]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"pairwise eval-input CSV does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"pairwise eval-input CSV is not a file: {path}")

    normalized_expected_families = (
        {normalize_token(pair_family) for pair_family in expected_pair_families}
        if expected_pair_families is not None
        else None
    )

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"pairwise eval-input CSV has no header row: {path}")
        missing_columns = [column for column in PAIRWISE_EVAL_INPUT_COLUMNS if column not in reader.fieldnames]
        if missing_columns:
            raise ValueError(f"pairwise eval-input CSV is missing required columns: {', '.join(missing_columns)}")

        rows: list[PairwiseEvalInputRow] = []
        for row_index, raw_row in enumerate(reader, start=2):
            context = f"{path} row {row_index}"
            row = PairwiseEvalInputRow(
                pair_id=normalize_optional_string(raw_row.get("pair_id")) or raise_value(f"{context}: missing pair_id"),
                comparison_group_id=normalize_optional_string(raw_row.get("comparison_group_id"))
                or raise_value(f"{context}: missing comparison_group_id"),
                pair_family=normalize_optional_string(raw_row.get("pair_family"))
                or raise_value(f"{context}: missing pair_family"),
                swap_flag=_parse_bool(raw_row.get("swap_flag"), context=context),
                k_index=int(
                    normalize_optional_string(raw_row.get("k_index"))
                    or raise_value(f"{context}: missing k_index")
                ),
                anchor_review_id=normalize_optional_string(raw_row.get("anchor_review_id"))
                or raise_value(f"{context}: missing anchor_review_id"),
                anchor_label=normalize_optional_string(raw_row.get("anchor_label"))
                or raise_value(f"{context}: missing anchor_label"),
                generated_review_id=normalize_optional_string(raw_row.get("generated_review_id"))
                or raise_value(f"{context}: missing generated_review_id"),
                human_review_id=normalize_optional_string(raw_row.get("human_review_id"))
                or raise_value(f"{context}: missing human_review_id"),
                left_review_id=normalize_optional_string(raw_row.get("left_review_id"))
                or raise_value(f"{context}: missing left_review_id"),
                right_review_id=normalize_optional_string(raw_row.get("right_review_id"))
                or raise_value(f"{context}: missing right_review_id"),
                left_text=normalize_text(raw_row.get("left_text")) or raise_value(f"{context}: missing left_text"),
                right_text=normalize_text(raw_row.get("right_text")) or raise_value(f"{context}: missing right_text"),
                left_label=normalize_optional_string(raw_row.get("left_label"))
                or raise_value(f"{context}: missing left_label"),
                right_label=normalize_optional_string(raw_row.get("right_label"))
                or raise_value(f"{context}: missing right_label"),
                language=normalize_optional_string(raw_row.get("language")) or raise_value(f"{context}: missing language"),
                domain=normalize_optional_string(raw_row.get("domain")) or raise_value(f"{context}: missing domain"),
                sentiment=normalize_optional_string(raw_row.get("sentiment")),
            )
            if normalized_expected_families is not None and normalize_token(row.pair_family) not in normalized_expected_families:
                raise ValueError(
                    f"{context}: expected pair_family to be one of {sorted(normalized_expected_families)!r} "
                    f"but found {row.pair_family!r}"
                )
            rows.append(row)

    return tuple(rows)


def write_generated_csv(path: Path, rows: Iterable[GeneratedReviewRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(GENERATED_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


def write_integrity_flags_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(GENERATED_COLUMNS) + list(INTEGRITY_FLAG_COLUMNS)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_eval_input_review_csv(path: Path, rows: Iterable[EvalInputReviewRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EVAL_INPUT_REVIEW_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


def write_pairwise_eval_input_csv(path: Path, rows: Iterable[PairwiseEvalInputRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PAIRWISE_EVAL_INPUT_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


def raise_value(message: str) -> None:
    raise ValueError(message)
