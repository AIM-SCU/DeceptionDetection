from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .preprocess import normalize_optional_string
from .schema import (
    CanonicalReviewRow,
    TEXT_COLUMN_ALIASES,
    find_column_name,
    normalize_review_row,
)


@dataclass(frozen=True, slots=True)
class HumanDataset:
    path: Path
    rows: tuple[CanonicalReviewRow, ...]
    loaded_row_count: int
    normalized_row_count: int
    dropped_row_count: int

    @property
    def review_ids(self) -> tuple[str, ...]:
        return tuple(row.review_id for row in self.rows)


def _is_blank_row(raw_row: dict[str, str | None]) -> bool:
    return all(normalize_optional_string(value) is None for value in raw_row.values())


def load_human_dataset(
    path: Path,
    *,
    language: str | None = None,
    domain: str | None = None,
) -> HumanDataset:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"human dataset does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"human dataset is not a file: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"human dataset has no header row: {path}")
        if find_column_name(reader.fieldnames, TEXT_COLUMN_ALIASES) is None:
            raise ValueError(
                "human dataset must include a text column. "
                f"Supported aliases: {', '.join(TEXT_COLUMN_ALIASES)}"
            )

        rows: list[CanonicalReviewRow] = []
        loaded_row_count = 0
        dropped_row_count = 0
        seen_review_ids: set[str] = set()

        for row_index, raw_row in enumerate(reader, start=2):
            loaded_row_count += 1
            if _is_blank_row(raw_row):
                dropped_row_count += 1
                continue

            try:
                row = normalize_review_row(
                    raw_row,
                    row_index=row_index,
                    default_language=language,
                    default_domain=domain,
                )
            except ValueError as exc:
                message = str(exc)
                if "missing required text" in message:
                    dropped_row_count += 1
                    continue
                raise

            if row.review_id in seen_review_ids:
                raise ValueError(f"human dataset contains duplicate review_id values: {row.review_id}")
            seen_review_ids.add(row.review_id)
            rows.append(row)

    normalized_row_count = len(rows)
    return HumanDataset(
        path=path,
        rows=tuple(rows),
        loaded_row_count=loaded_row_count,
        normalized_row_count=normalized_row_count,
        dropped_row_count=dropped_row_count,
    )
