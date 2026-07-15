from __future__ import annotations

import json
from dataclasses import dataclass
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from .preprocess import normalize_optional_string
from .schema import CanonicalReviewRow

EXPECTED_SPLITS: tuple[str, ...] = ("exemplar", "train", "test")


@dataclass(frozen=True, slots=True)
class SplitManifest:
    path: Path
    exemplar_ids: tuple[str, ...]
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]

    @property
    def all_ids(self) -> tuple[str, ...]:
        return self.exemplar_ids + self.train_ids + self.test_ids

    def split_id_map(self) -> dict[str, str]:
        return {
            **{review_id: "exemplar" for review_id in self.exemplar_ids},
            **{review_id: "train" for review_id in self.train_ids},
            **{review_id: "test" for review_id in self.test_ids},
        }


@dataclass(frozen=True, slots=True)
class SplitAssignment:
    all_rows: tuple[CanonicalReviewRow, ...]
    exemplar: tuple[CanonicalReviewRow, ...]
    train: tuple[CanonicalReviewRow, ...]
    test: tuple[CanonicalReviewRow, ...]
    unassigned: tuple[CanonicalReviewRow, ...]

    @property
    def exemplar_count(self) -> int:
        return len(self.exemplar)

    @property
    def train_count(self) -> int:
        return len(self.train)

    @property
    def test_count(self) -> int:
        return len(self.test)

    @property
    def assigned_count(self) -> int:
        return self.exemplar_count + self.train_count + self.test_count

    @property
    def unassigned_count(self) -> int:
        return len(self.unassigned)


def _normalize_id_list(split_name: str, values: object) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"split manifest entry {split_name!r} must be a JSON array of review IDs")

    ids: list[str] = []
    for raw_value in values:
        review_id = normalize_optional_string(raw_value)
        if review_id is None:
            raise ValueError(f"split manifest entry {split_name!r} contains an empty review ID")
        ids.append(review_id)
    return tuple(ids)


def load_split_manifest(path: Path, *, valid_review_ids: Collection[str]) -> SplitManifest:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"split manifest does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"split manifest is not a file: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("split manifest must be a JSON object")

    keys = set(raw.keys())
    expected_keys = set(EXPECTED_SPLITS)
    missing_keys = expected_keys - keys
    extra_keys = keys - expected_keys
    if missing_keys or extra_keys:
        problems: list[str] = []
        if missing_keys:
            problems.append(f"missing keys: {', '.join(sorted(missing_keys))}")
        if extra_keys:
            problems.append(f"unexpected keys: {', '.join(sorted(extra_keys))}")
        raise ValueError("split manifest must contain exemplar, train, and test arrays; " + "; ".join(problems))

    exemplar_ids = _normalize_id_list("exemplar", raw["exemplar"])
    train_ids = _normalize_id_list("train", raw["train"])
    test_ids = _normalize_id_list("test", raw["test"])

    manifest = SplitManifest(
        path=path,
        exemplar_ids=exemplar_ids,
        train_ids=train_ids,
        test_ids=test_ids,
    )

    for split_name, split_ids in (
        ("exemplar", manifest.exemplar_ids),
        ("train", manifest.train_ids),
        ("test", manifest.test_ids),
    ):
        duplicate_ids = sorted({review_id for review_id in split_ids if split_ids.count(review_id) > 1})
        if duplicate_ids:
            raise ValueError(f"split manifest contains duplicate review IDs in {split_name}: {', '.join(duplicate_ids)}")

    overlap = sorted(
        set(manifest.exemplar_ids).intersection(manifest.train_ids)
        | set(manifest.exemplar_ids).intersection(manifest.test_ids)
        | set(manifest.train_ids).intersection(manifest.test_ids)
    )
    if overlap:
        raise ValueError(f"split manifest contains overlapping review IDs across splits: {', '.join(overlap)}")

    valid_id_set = {normalize_optional_string(review_id) for review_id in valid_review_ids}
    valid_id_set.discard(None)
    missing_ids = sorted(review_id for review_id in manifest.all_ids if review_id not in valid_id_set)
    if missing_ids:
        raise ValueError(
            "split manifest references review IDs that are missing from the human dataset: "
            + ", ".join(missing_ids)
        )

    return manifest


def assign_splits(rows: Sequence[CanonicalReviewRow], manifest: SplitManifest) -> SplitAssignment:
    id_to_split = manifest.split_id_map()
    exemplar_rows: list[CanonicalReviewRow] = []
    train_rows: list[CanonicalReviewRow] = []
    test_rows: list[CanonicalReviewRow] = []
    unassigned_rows: list[CanonicalReviewRow] = []
    all_rows: list[CanonicalReviewRow] = []

    for row in rows:
        split = id_to_split.get(row.review_id)
        assigned_row = row.with_split(split)
        all_rows.append(assigned_row)
        if split == "exemplar":
            exemplar_rows.append(assigned_row)
        elif split == "train":
            train_rows.append(assigned_row)
        elif split == "test":
            test_rows.append(assigned_row)
        else:
            unassigned_rows.append(assigned_row)

    return SplitAssignment(
        all_rows=tuple(all_rows),
        exemplar=tuple(exemplar_rows),
        train=tuple(train_rows),
        test=tuple(test_rows),
        unassigned=tuple(unassigned_rows),
    )
