from __future__ import annotations

import csv
import json
from pathlib import Path
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ..config import dump_yaml_text

try:  # pragma: no cover - exercised implicitly when PyYAML is installed.
    import yaml
except ImportError:  # pragma: no cover - fallback only used when PyYAML is unavailable.
    yaml = None


def load_serialized_artifact(path: Path) -> Any | None:
    path = Path(path)
    if not path.exists():
        return None
    raw_text = path.read_text(encoding="utf-8")
    if not raw_text.strip():
        return None
    if yaml is not None:
        return yaml.safe_load(raw_text)
    return json.loads(raw_text)


def load_mapping_artifact(path: Path) -> dict[str, Any] | None:
    payload = load_serialized_artifact(path)
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected a mapping artifact at {path}")
    return {str(key): value for key, value in payload.items()}


def load_csv_rows(path: Path) -> tuple[dict[str, Any], ...] | None:
    path = Path(path)
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return tuple()
        return tuple({str(key): value for key, value in row.items()} for row in reader)


def load_first_csv_row(path: Path) -> dict[str, Any] | None:
    rows = load_csv_rows(path)
    if not rows:
        return None
    return dict(rows[0])


def write_yaml_file(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_yaml_text(data), encoding="utf-8")


def write_json_file(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(data), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv_file(path: Path, *, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_cell_value(row.get(field)) for field in fieldnames})


def flatten_summary_row(
    summary: Mapping[str, Any],
    *,
    section_order: Sequence[str],
) -> tuple[tuple[str, ...], dict[str, Any]]:
    items: list[tuple[str, Any]] = []
    seen_sections: set[str] = set()
    for section_name in section_order:
        if section_name not in summary:
            continue
        _flatten_mapping(summary[section_name], prefix=section_name, items=items)
        seen_sections.add(section_name)

    for section_name, value in summary.items():
        if section_name in seen_sections:
            continue
        _flatten_value(value, prefix=section_name, items=items)

    fieldnames = tuple(key for key, _ in items)
    row = {key: value for key, value in items}
    return fieldnames, row


def _flatten_mapping(
    mapping: Mapping[str, Any],
    *,
    prefix: str,
    items: list[tuple[str, Any]],
) -> None:
    for key, value in mapping.items():
        child_prefix = f"{prefix}__{key}" if prefix else str(key)
        _flatten_value(value, prefix=child_prefix, items=items)


def _flatten_value(
    value: Any,
    *,
    prefix: str,
    items: list[tuple[str, Any]],
) -> None:
    if isinstance(value, Mapping):
        _flatten_mapping(value, prefix=prefix, items=items)
        return
    items.append((prefix, value))


def _csv_cell_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float)):
        return value
    return json.dumps(_to_jsonable(value), ensure_ascii=False, sort_keys=True)


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, set):
        return [_to_jsonable(item) for item in sorted(value, key=str)]
    return value
