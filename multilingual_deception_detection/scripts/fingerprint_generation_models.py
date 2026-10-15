#!/usr/bin/env python3
"""Create or verify deterministic fingerprints for the frozen generation models.

Hashing rules:

* Asset hashes are SHA-256 over raw file bytes, read in bounded chunks.
* A backend fingerprint is SHA-256 over compact, key-sorted UTF-8 JSON for
  its backend record with ``backend_fingerprint_sha256`` omitted.
* The release fingerprint is SHA-256 over compact, key-sorted UTF-8 JSON
  containing the schema version, registry hash, sorted approved keys, and
  sorted backend-key/backend-fingerprint pairs.
* The checksum file hashes the final indented, key-sorted manifest bytes.

No model classes are imported and no tensor data is deserialized.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Mapping, Sequence

from validate_generation_model_registry import (
    APPROVED_BACKEND_KEYS,
    APPROVED_MODEL_PARENT,
    DEFAULT_REGISTRY_PATH,
    RegistryValidationError,
    load_registry,
)


SCHEMA_VERSION = "model_fingerprints_v1"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNK_SIZE = 4 * 1024 * 1024
MAX_SAFETENSORS_HEADER_SIZE = 64 * 1024 * 1024
PARTIAL_SUFFIXES = (".part", ".partial", ".incomplete", ".tmp", ".download")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
INDEX_FILENAMES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
CANONICAL_SINGLE_WEIGHTS = ("model.safetensors", "pytorch_model.bin")
METADATA_FILENAMES = frozenset(
    {
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "processor_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "chat_template.json",
        "chat_template.jinja",
        *INDEX_FILENAMES,
    }
)
TOP_LEVEL_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "registry",
        "approved_backend_keys",
        "models",
        "release_fingerprint_sha256",
    }
)


class FingerprintError(ValueError):
    """Raised when a checkpoint closure or fingerprint is invalid."""


@dataclass(frozen=True)
class AssetSource:
    relative_path: str
    path: Path
    size_bytes: int


@dataclass(frozen=True)
class BackendInventory:
    backend_key: str
    entry: Mapping[str, Any]
    model_type: str
    architectures: tuple[str, ...]
    config_summary: Mapping[str, Any]
    weight_format: str
    index_asset: str | None
    declared_total_size_bytes: int | None
    declared_size_basis: str | None
    tensor_payload_size_bytes: int | None
    weight_assets: tuple[AssetSource, ...]
    metadata_assets: tuple[AssetSource, ...]
    unreferenced_weight_files: tuple[Mapping[str, Any], ...]
    cache_lock_files: tuple[Mapping[str, Any], ...]


@dataclass
class HashingStatistics:
    files_hashed: int = 0
    bytes_hashed: int = 0
    referenced_weight_bytes: int = 0


class _UniqueJSONObject(dict[str, Any]):
    pass


def _unique_object_pairs(pairs: list[tuple[str, Any]]) -> _UniqueJSONObject:
    result: _UniqueJSONObject = _UniqueJSONObject()
    for key, value in pairs:
        if key in result:
            raise FingerprintError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object_pairs)
    except (OSError, json.JSONDecodeError) as exc:
        raise FingerprintError(f"cannot read JSON file {path}: {exc}") from exc


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Hash a file with reads bounded by ``chunk_size``."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_under(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def _safe_relative_path(relative_path: str) -> PurePosixPath:
    if not isinstance(relative_path, str) or not relative_path:
        raise FingerprintError("asset path must be a nonempty string")
    pure = PurePosixPath(relative_path)
    if pure.is_absolute() or ".." in pure.parts or "." in pure.parts:
        raise FingerprintError(f"invalid asset path traversal: {relative_path!r}")
    if str(pure) != relative_path:
        raise FingerprintError(f"asset path is not canonical POSIX form: {relative_path!r}")
    return pure


def resolve_required_asset(root: Path, relative_path: str) -> Path:
    pure = _safe_relative_path(relative_path)
    candidate = root.joinpath(*pure.parts)
    if candidate.is_symlink() and not candidate.exists():
        raise FingerprintError(f"broken required symlink: {relative_path}")
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FingerprintError(f"required asset is missing: {relative_path}") from exc
    resolved_root = root.resolve(strict=True)
    if not _is_under(resolved, resolved_root):
        raise FingerprintError(f"required asset escapes checkpoint root: {relative_path}")
    if not resolved.is_file():
        raise FingerprintError(f"required asset is not a file: {relative_path}")
    return resolved


def _scan_checkpoint(root: Path) -> tuple[list[Path], list[Mapping[str, Any]]]:
    """Inventory without following directory symlinks."""
    resolved_root = root.resolve(strict=True)
    files: list[Path] = []
    cache_locks: list[Mapping[str, Any]] = []
    stack = [resolved_root]
    while stack:
        directory = stack.pop()
        with os.scandir(directory) as entries:
            for item in entries:
                path = Path(item.path)
                relative = path.relative_to(resolved_root).as_posix()
                lower_name = item.name.casefold()
                if lower_name.endswith(PARTIAL_SUFFIXES):
                    raise FingerprintError(f"partial-download file detected: {relative}")
                if item.is_symlink():
                    if not path.exists():
                        raise FingerprintError(f"broken symlink detected: {relative}")
                    target = path.resolve(strict=True)
                    if not _is_under(target, resolved_root):
                        raise FingerprintError(f"symlink escapes checkpoint root: {relative}")
                    if target.is_file():
                        files.append(path)
                    continue
                if item.is_dir(follow_symlinks=False):
                    stack.append(path)
                elif item.is_file(follow_symlinks=False):
                    files.append(path)
                    if lower_name.endswith(".lock") or ".cache" in path.parts:
                        if lower_name.endswith(".lock"):
                            cache_locks.append(
                                {
                                    "relative_path": relative,
                                    "size_bytes": path.stat().st_size,
                                }
                            )
    files.sort(key=lambda item: item.relative_to(resolved_root).as_posix())
    cache_locks.sort(key=lambda item: item["relative_path"])
    return files, cache_locks


def _asset_source(root: Path, relative_path: str) -> AssetSource:
    path = resolve_required_asset(root, relative_path)
    return AssetSource(relative_path, path, path.stat().st_size)


def _safetensors_payload_size(path: Path) -> int:
    size = path.stat().st_size
    with path.open("rb") as handle:
        raw_header_size = handle.read(8)
    if len(raw_header_size) != 8:
        raise FingerprintError(f"invalid safetensors header in {path}")
    header_size = struct.unpack("<Q", raw_header_size)[0]
    if header_size > MAX_SAFETENSORS_HEADER_SIZE or header_size + 8 > size:
        raise FingerprintError(f"invalid safetensors header size in {path}: {header_size}")
    return size - header_size - 8


def _index_weight_assets(
    root: Path, index_name: str
) -> tuple[
    str,
    tuple[AssetSource, ...],
    int | None,
    str | None,
    int | None,
]:
    index_path = resolve_required_asset(root, index_name)
    document = _read_json(index_path)
    if not isinstance(document, dict):
        raise FingerprintError(f"{index_name} must contain a JSON object")
    weight_map = document.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise FingerprintError(f"{index_name} has no nonempty weight_map")

    shard_names: set[str] = set()
    for tensor_name, shard_name in weight_map.items():
        if not isinstance(tensor_name, str) or not tensor_name:
            raise FingerprintError(f"{index_name} contains an invalid tensor key")
        if not isinstance(shard_name, str) or not shard_name:
            raise FingerprintError(f"{index_name} contains an invalid shard reference")
        _safe_relative_path(shard_name)
        expected_suffix = ".safetensors" if index_name.endswith("safetensors.index.json") else ".bin"
        if not shard_name.endswith(expected_suffix):
            raise FingerprintError(
                f"{index_name} references a shard with the wrong format: {shard_name}"
            )
        shard_names.add(shard_name)

    if len(shard_names) > len(weight_map):
        raise FingerprintError(f"{index_name} has an invalid unique shard set")
    assets = tuple(_asset_source(root, name) for name in sorted(shard_names))
    if len({asset.relative_path for asset in assets}) != len(assets):
        raise FingerprintError(f"{index_name} produces duplicate shard records")

    metadata = document.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise FingerprintError(f"{index_name}.metadata must be an object")
    declared = metadata.get("total_size")
    if declared is not None and (type(declared) is not int or declared < 0):
        raise FingerprintError(f"{index_name} has an invalid metadata.total_size")

    if index_name == "model.safetensors.index.json":
        weight_format = "safetensors_index"
        tensor_payload = sum(_safetensors_payload_size(asset.path) for asset in assets)
        basis = "safetensors_tensor_payload"
        if declared is not None and declared != tensor_payload:
            raise FingerprintError(
                f"{index_name} declared total_size {declared} does not match "
                f"safetensors tensor payload {tensor_payload}"
            )
    else:
        weight_format = "pytorch_bin_index"
        tensor_payload = None
        basis = "raw_file_bytes"
        actual = sum(asset.size_bytes for asset in assets)
        if declared is not None and declared != actual:
            raise FingerprintError(
                f"{index_name} declared total_size {declared} does not match "
                f"referenced shard bytes {actual}"
            )
    return weight_format, assets, declared, basis, tensor_payload


def _weight_closure(
    root: Path,
) -> tuple[
    str,
    str | None,
    tuple[AssetSource, ...],
    int | None,
    str | None,
    int | None,
]:
    indexes = [name for name in INDEX_FILENAMES if (root / name).exists()]
    if len(indexes) > 1:
        raise FingerprintError(f"multiple model weight indexes found in {root}")
    if indexes:
        index_name = indexes[0]
        weight_format, assets, declared, basis, tensor_payload = _index_weight_assets(
            root, index_name
        )
        return weight_format, index_name, assets, declared, basis, tensor_payload

    singles = [name for name in CANONICAL_SINGLE_WEIGHTS if (root / name).exists()]
    if len(singles) != 1:
        raise FingerprintError(
            f"checkpoint must have exactly one weight index or canonical single weight: {root}"
        )
    asset = _asset_source(root, singles[0])
    weight_format = "safetensors_single" if singles[0].endswith(".safetensors") else "pytorch_bin_single"
    tensor_payload = _safetensors_payload_size(asset.path) if weight_format == "safetensors_single" else None
    return weight_format, None, (asset,), None, None, tensor_payload


def _summary_value(config: Mapping[str, Any], field: str) -> Mapping[str, Any] | None:
    if field in config:
        return {"source": f"config.{field}", "value": config[field]}
    text_config = config.get("text_config")
    if isinstance(text_config, dict) and field in text_config:
        return {"source": f"config.text_config.{field}", "value": text_config[field]}
    return None


def _config_summary(config: Mapping[str, Any]) -> Mapping[str, Any]:
    return {
        field: _summary_value(config, field)
        for field in (
            "torch_dtype",
            "hidden_size",
            "num_hidden_layers",
            "vocab_size",
            "quantization_config",
        )
    }


def _metadata_sources(root: Path, index_asset: str | None) -> tuple[AssetSource, ...]:
    names: set[str] = set()
    for item in root.iterdir():
        if not item.is_file() and not item.is_symlink():
            continue
        name = item.name
        if (
            name in METADATA_FILENAMES
            or name.endswith("_config.json")
            or name.endswith(".model") and name.startswith("tokenizer")
        ):
            names.add(name)
    if index_asset:
        names.add(index_asset)
    if "config.json" not in names:
        raise FingerprintError(f"required metadata asset config.json is missing from {root}")
    if "tokenizer_config.json" not in names:
        raise FingerprintError(
            f"required metadata asset tokenizer_config.json is missing from {root}"
        )
    return tuple(_asset_source(root, name) for name in sorted(names))


def inspect_backend(entry: Mapping[str, Any]) -> BackendInventory:
    backend_key = str(entry["backend_key"])
    root = Path(str(entry["local_path"]))
    if not root.is_absolute():
        raise FingerprintError(f"{backend_key}: model root must be absolute")
    try:
        resolved_root = root.resolve(strict=True)
        approved_parent = APPROVED_MODEL_PARENT.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FingerprintError(f"{backend_key}: model root does not exist: {root}") from exc
    if not resolved_root.is_dir() or not resolved_root.is_relative_to(approved_parent):
        raise FingerprintError(
            f"{backend_key}: model root is outside {APPROVED_MODEL_PARENT}: {root}"
        )

    all_files, cache_locks = _scan_checkpoint(resolved_root)
    config = _read_json(resolve_required_asset(resolved_root, "config.json"))
    if not isinstance(config, dict):
        raise FingerprintError(f"{backend_key}: config.json must contain an object")
    model_type = config.get("model_type")
    architectures = config.get("architectures")
    if not isinstance(model_type, str):
        raise FingerprintError(f"{backend_key}: config.json model_type is invalid")
    if not isinstance(architectures, list) or not all(
        isinstance(item, str) for item in architectures
    ):
        raise FingerprintError(f"{backend_key}: config.json architectures is invalid")
    if model_type != entry["expected_model_type"]:
        raise FingerprintError(
            f"{backend_key}: config model_type {model_type!r} differs from registry"
        )
    if entry["expected_architecture"] not in architectures:
        raise FingerprintError(f"{backend_key}: registry architecture is absent from config")

    (
        weight_format,
        index_asset,
        weight_assets,
        declared_total,
        declared_basis,
        tensor_payload,
    ) = _weight_closure(resolved_root)
    metadata_assets = _metadata_sources(resolved_root, index_asset)

    referenced = {asset.relative_path for asset in weight_assets}
    unreferenced: list[Mapping[str, Any]] = []
    for path in all_files:
        if path.parent != resolved_root or not path.name.endswith(WEIGHT_SUFFIXES):
            continue
        relative = path.relative_to(resolved_root).as_posix()
        if relative not in referenced:
            unreferenced.append(
                {"relative_path": relative, "size_bytes": path.stat().st_size}
            )
    unreferenced.sort(key=lambda item: item["relative_path"])

    return BackendInventory(
        backend_key=backend_key,
        entry=entry,
        model_type=model_type,
        architectures=tuple(architectures),
        config_summary=_config_summary(config),
        weight_format=weight_format,
        index_asset=index_asset,
        declared_total_size_bytes=declared_total,
        declared_size_basis=declared_basis,
        tensor_payload_size_bytes=tensor_payload,
        weight_assets=weight_assets,
        metadata_assets=metadata_assets,
        unreferenced_weight_files=tuple(unreferenced),
        cache_lock_files=tuple(cache_locks),
    )


def require_approved_backend_keys(keys: Iterable[str]) -> list[str]:
    actual = list(keys)
    if len(actual) != 6 or len(set(actual)) != 6:
        raise FingerprintError("exactly six unique approved backend keys are required")
    expected = sorted(APPROVED_BACKEND_KEYS)
    if sorted(actual) != expected:
        raise FingerprintError(
            f"backend keys differ from approved set: expected={expected}, actual={sorted(actual)}"
        )
    return expected


def inspect_all_backends(entries: Sequence[Mapping[str, Any]]) -> list[BackendInventory]:
    require_approved_backend_keys(str(entry["backend_key"]) for entry in entries)
    return sorted(
        (inspect_backend(entry) for entry in entries),
        key=lambda item: item.backend_key,
    )


def _hash_asset(
    asset: AssetSource,
    hasher: Callable[[Path], str],
    statistics: HashingStatistics,
) -> Mapping[str, Any]:
    digest = hasher(asset.path)
    statistics.files_hashed += 1
    statistics.bytes_hashed += asset.size_bytes
    return {
        "relative_path": asset.relative_path,
        "size_bytes": asset.size_bytes,
        "sha256": digest,
    }


def backend_fingerprint(record: Mapping[str, Any]) -> str:
    payload = {
        key: value
        for key, value in record.items()
        if key != "backend_fingerprint_sha256"
    }
    return sha256_bytes(canonical_json_bytes(payload))


def release_fingerprint(manifest: Mapping[str, Any]) -> str:
    models = manifest.get("models")
    if not isinstance(models, list):
        raise FingerprintError("manifest models must be a list")
    pairs = []
    for model in models:
        if not isinstance(model, dict):
            raise FingerprintError("manifest model records must be objects")
        pairs.append(
            {
                "backend_key": model.get("backend_key"),
                "backend_fingerprint_sha256": model.get(
                    "backend_fingerprint_sha256"
                ),
            }
        )
    pairs.sort(key=lambda item: str(item["backend_key"]))
    payload = {
        "schema_version": manifest.get("schema_version"),
        "registry_sha256": (
            manifest.get("registry", {}).get("sha256")
            if isinstance(manifest.get("registry"), dict)
            else None
        ),
        "approved_backend_keys": sorted(manifest.get("approved_backend_keys", [])),
        "backends": pairs,
    }
    return sha256_bytes(canonical_json_bytes(payload))


def _model_record(
    inventory: BackendInventory,
    hasher: Callable[[Path], str],
    statistics: HashingStatistics,
) -> Mapping[str, Any]:
    metadata_records = sorted(
        (
            _hash_asset(asset, hasher, statistics)
            for asset in inventory.metadata_assets
        ),
        key=lambda item: item["relative_path"],
    )
    shard_records = sorted(
        (
            _hash_asset(asset, hasher, statistics)
            for asset in inventory.weight_assets
        ),
        key=lambda item: item["relative_path"],
    )
    actual_weight_bytes = sum(item["size_bytes"] for item in shard_records)
    statistics.referenced_weight_bytes += actual_weight_bytes
    record: dict[str, Any] = {
        "backend_key": inventory.backend_key,
        "display_name": inventory.entry["display_name"],
        "local_path": inventory.entry["local_path"],
        "detected_identity": inventory.entry["detected_identity"],
        "model_type": inventory.model_type,
        "architectures": list(inventory.architectures),
        "loader_family": inventory.entry["loader_family"],
        "modality": inventory.entry["modality"],
        "config_summary": inventory.config_summary,
        "weight_set": {
            "format": inventory.weight_format,
            "index_asset": inventory.index_asset,
            "declared_total_size_bytes": inventory.declared_total_size_bytes,
            "declared_size_basis": inventory.declared_size_basis,
            "actual_total_size_bytes": actual_weight_bytes,
            "tensor_payload_size_bytes": inventory.tensor_payload_size_bytes,
            "shard_count": len(shard_records),
            "shards": shard_records,
        },
        "metadata_assets": metadata_records,
        "unreferenced_weight_files": list(inventory.unreferenced_weight_files),
    }
    record["backend_fingerprint_sha256"] = backend_fingerprint(record)
    return record


def _registry_record(registry_path: Path, hasher: Callable[[Path], str]) -> Mapping[str, Any]:
    resolved_project = PROJECT_ROOT.resolve()
    resolved_registry = registry_path.resolve(strict=True)
    try:
        relative = resolved_registry.relative_to(resolved_project).as_posix()
    except ValueError as exc:
        raise FingerprintError(
            f"registry must be inside project root {resolved_project}: {registry_path}"
        ) from exc
    return {
        "relative_path": relative,
        "sha256": hasher(resolved_registry),
        "size_bytes": resolved_registry.stat().st_size,
    }


def build_manifest(
    entries: Sequence[Mapping[str, Any]],
    registry_path: Path,
    *,
    hasher: Callable[[Path], str] = sha256_file,
    progress: Callable[[BackendInventory, Mapping[str, Any]], None] | None = None,
) -> tuple[Mapping[str, Any], HashingStatistics]:
    inventories = inspect_all_backends(entries)
    statistics = HashingStatistics()
    registry = _registry_record(registry_path, hasher)
    statistics.files_hashed += 1
    statistics.bytes_hashed += int(registry["size_bytes"])

    models = []
    for inventory in inventories:
        record = _model_record(inventory, hasher, statistics)
        models.append(record)
        if progress is not None:
            progress(inventory, record)

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "registry": registry,
        "approved_backend_keys": sorted(APPROVED_BACKEND_KEYS),
        "models": models,
    }
    manifest["release_fingerprint_sha256"] = release_fingerprint(manifest)
    return manifest, statistics


def validate_recorded_fingerprints(manifest: Mapping[str, Any]) -> None:
    unknown = set(manifest) - TOP_LEVEL_MANIFEST_FIELDS
    missing = TOP_LEVEL_MANIFEST_FIELDS - set(manifest)
    if unknown or missing:
        raise FingerprintError(
            f"manifest top-level schema mismatch: unknown={sorted(unknown)}, missing={sorted(missing)}"
        )
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise FingerprintError("manifest schema_version mismatch")
    if not isinstance(manifest["approved_backend_keys"], list):
        raise FingerprintError("approved_backend_keys must be a list")
    require_approved_backend_keys(manifest["approved_backend_keys"])
    models = manifest["models"]
    if not isinstance(models, list):
        raise FingerprintError("models must be a list")
    require_approved_backend_keys(
        model.get("backend_key") if isinstance(model, dict) else ""
        for model in models
    )
    if [model["backend_key"] for model in models] != sorted(
        model["backend_key"] for model in models
    ):
        raise FingerprintError("model records are not sorted by backend_key")
    for model in models:
        expected = backend_fingerprint(model)
        if model.get("backend_fingerprint_sha256") != expected:
            raise FingerprintError(
                f"{model.get('backend_key')}: backend fingerprint mismatch"
            )
        weight_set = model.get("weight_set")
        if not isinstance(weight_set, dict) or not isinstance(
            weight_set.get("shards"), list
        ):
            raise FingerprintError(
                f"{model.get('backend_key')}: invalid weight_set structure"
            )
        shard_paths = [
            shard.get("relative_path") for shard in weight_set["shards"]
        ]
        if len(shard_paths) != len(set(shard_paths)):
            raise FingerprintError(
                f"{model.get('backend_key')}: duplicate recorded shard path"
            )
        for path in shard_paths:
            _safe_relative_path(path)
    expected_release = release_fingerprint(manifest)
    if manifest["release_fingerprint_sha256"] != expected_release:
        raise FingerprintError("release fingerprint mismatch")


def atomic_write(path: Path, content: bytes, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FingerprintError(f"refusing to overwrite existing output: {path}")
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temp_path, path)
        else:
            try:
                os.link(temp_path, path)
            except FileExistsError as exc:
                raise FingerprintError(
                    f"refusing to overwrite existing output: {path}"
                ) from exc
            temp_path.unlink()
    finally:
        if temp_path.exists():
            temp_path.unlink()


def checksum_line(manifest_bytes: bytes, manifest_name: str) -> bytes:
    return f"{sha256_bytes(manifest_bytes)}  {manifest_name}\n".encode("ascii")


def verify_checksum_file(manifest_path: Path, checksum_path: Path) -> None:
    manifest_bytes = manifest_path.read_bytes()
    try:
        line = checksum_path.read_text(encoding="ascii")
    except OSError as exc:
        raise FingerprintError(f"cannot read checksum file {checksum_path}: {exc}") from exc
    expected_line = checksum_line(manifest_bytes, manifest_path.name).decode("ascii")
    if line != expected_line:
        raise FingerprintError("manifest checksum file mismatch")


def verify_registry_record(manifest: Mapping[str, Any], registry_path: Path) -> None:
    recorded = manifest.get("registry")
    if not isinstance(recorded, dict):
        raise FingerprintError("manifest registry record is invalid")
    actual = _registry_record(registry_path, sha256_file)
    if recorded != actual:
        raise FingerprintError(
            f"registry byte-level fingerprint mismatch: recorded={recorded}, actual={actual}"
        )


def create_outputs(
    registry_path: Path,
    output_path: Path,
    checksum_output_path: Path,
    *,
    overwrite: bool,
) -> tuple[Mapping[str, Any], HashingStatistics, float]:
    if output_path.resolve() == checksum_output_path.resolve():
        raise FingerprintError("manifest and checksum outputs must differ")
    if not overwrite:
        for path in (output_path, checksum_output_path):
            if path.exists():
                raise FingerprintError(f"refusing to overwrite existing output: {path}")
    entries = load_registry(registry_path)
    started = time.monotonic()

    def report(inventory: BackendInventory, record: Mapping[str, Any]) -> None:
        weight_set = record["weight_set"]
        file_count = len(record["metadata_assets"]) + len(weight_set["shards"])
        print(
            f"[PASS] {inventory.backend_key}: files={file_count}, "
            f"shards={weight_set['shard_count']}, "
            f"referenced_weight_bytes={weight_set['actual_total_size_bytes']}, "
            f"informational_cache_locks={len(inventory.cache_lock_files)}"
        )

    manifest, statistics = build_manifest(
        entries, registry_path, progress=report
    )
    manifest_bytes = pretty_json_bytes(manifest)
    checksum_bytes = checksum_line(manifest_bytes, output_path.name)
    atomic_write(output_path, manifest_bytes, overwrite=overwrite)
    try:
        atomic_write(checksum_output_path, checksum_bytes, overwrite=overwrite)
    except Exception:
        if not overwrite and output_path.exists():
            output_path.unlink()
        raise
    elapsed = time.monotonic() - started
    print(
        f"Hashed {statistics.files_hashed} files, {statistics.bytes_hashed} bytes "
        f"in {elapsed:.3f} seconds"
    )
    print("6 fingerprints created, 0 failed")
    return manifest, statistics, elapsed


def verify_outputs(
    registry_path: Path,
    manifest_path: Path,
    checksum_path: Path,
) -> tuple[Mapping[str, Any], HashingStatistics, float]:
    entries = load_registry(registry_path)
    verify_checksum_file(manifest_path, checksum_path)
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, dict):
        raise FingerprintError("manifest root must be an object")
    validate_recorded_fingerprints(manifest)
    verify_registry_record(manifest, registry_path)

    started = time.monotonic()

    def report(inventory: BackendInventory, record: Mapping[str, Any]) -> None:
        weight_set = record["weight_set"]
        print(
            f"[PASS] {inventory.backend_key}: files="
            f"{len(record['metadata_assets']) + len(weight_set['shards'])}, "
            f"shards={weight_set['shard_count']}, "
            f"referenced_weight_bytes={weight_set['actual_total_size_bytes']}, "
            f"informational_cache_locks={len(inventory.cache_lock_files)}"
        )

    expected, statistics = build_manifest(entries, registry_path, progress=report)
    if manifest != expected:
        raise FingerprintError(
            "manifest content differs from the current registry/checkpoint load closure"
        )
    elapsed = time.monotonic() - started
    print(
        f"Rehashed {statistics.files_hashed} files, {statistics.bytes_hashed} bytes "
        f"in {elapsed:.3f} seconds"
    )
    print("6 fingerprints verified, 0 failed")
    return manifest, statistics, elapsed


def _offline_errors() -> list[str]:
    return [
        f"{name} must be set to 1"
        for name in (
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "PYTHONDONTWRITEBYTECODE",
        )
        if os.environ.get(name) != "1"
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checksum-output", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--checksum-file", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    errors = _offline_errors()
    create_mode = args.output is not None or args.checksum_output is not None
    verify_mode = args.verify is not None or args.checksum_file is not None
    if create_mode == verify_mode:
        errors.append("choose exactly one complete create or verify mode")
    if create_mode and (args.output is None or args.checksum_output is None):
        errors.append("create mode requires --output and --checksum-output")
    if verify_mode and (args.verify is None or args.checksum_file is None):
        errors.append("verify mode requires --verify and --checksum-file")
    if verify_mode and args.overwrite:
        errors.append("--overwrite is valid only in create mode")
    if errors:
        for error in errors:
            print(f"[FAIL] {error}")
        return 2

    try:
        if create_mode:
            create_outputs(
                args.registry,
                args.output,
                args.checksum_output,
                overwrite=args.overwrite,
            )
        else:
            verify_outputs(args.registry, args.verify, args.checksum_file)
    except (FingerprintError, RegistryValidationError, OSError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
