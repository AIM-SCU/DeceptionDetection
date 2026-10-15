#!/usr/bin/env python3
"""Validate MAIDE-UP registry v1 or v2 without loading model weights."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

import validate_generation_model_registry as v1


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "configs/generation/model_registry_v2.yaml"
FINAL_BACKEND_KEYS = (*v1.APPROVED_BACKEND_KEYS, "phi_4", "pangea_7b")
NEW_BACKEND_KEYS = ("phi_4", "pangea_7b")
ALLOWED_TOP_LEVEL_FIELDS = frozenset({"schema_version", "registry_id", "backends"})
NEW_COMMON_FIELDS = frozenset(
    {
        "backend_key",
        "display_name",
        "local_path",
        "local_snapshot_fingerprint_sha256",
        "snapshot_status",
        "detected_identity",
        "remote_repository",
        "checkpoint_revision",
        "checkpoint_transformers_version",
        "expected_model_type",
        "expected_architecture",
        "modality",
        "instruction_tuned",
        "loader_family",
        "model_class",
        "handler_family",
        "expected_tokenizer_class",
        "expected_processor_class",
        "tokenizer_required",
        "processor_required",
        "chat_template_required",
        "runtime_dtype",
        "context_limit",
        "model_native_eos_token_ids",
        "model_native_pad_token_id",
        "trust_remote_code",
        "enabled",
    }
)


class RegistryV2ValidationError(v1.RegistryValidationError):
    """A v2 registry or local metadata contract failed."""


@dataclass(frozen=True)
class LocalMetadataResult:
    backend_key: str
    status: str
    detail: str


NEW_BACKEND_CONTRACTS: dict[str, dict[str, Any]] = {
    "phi_4": {
        "display_name": "Phi-4",
        "local_snapshot_fingerprint_sha256": None,
        "snapshot_status": "pending_authorized_acquisition",
        "detected_identity": "microsoft/phi-4",
        "remote_repository": "microsoft/phi-4",
        "checkpoint_revision": "187ef0342fff0eb3333be9f00389385e95ef0b61",
        "runtime_stopping_policy_provenance": {
            "repository": "microsoft/phi-4",
            "revision": "2db69c1c3e91a05d2c64a3185acfbaf36f744e25",
            "effective_eos_token_ids": [100257, 100265],
        },
        "checkpoint_generation_eos_token_ids": [100265],
        "checkpoint_transformers_version": "4.47.0",
        "expected_model_type": "phi3",
        "expected_architecture": "Phi3ForCausalLM",
        "modality": "text_only",
        "instruction_tuned": True,
        "loader_family": "causal_lm",
        "model_class": "AutoModelForCausalLM",
        "handler_family": "tokenizer_direct",
        "expected_tokenizer_class": "GPT2Tokenizer",
        "expected_processor_class": None,
        "tokenizer_required": True,
        "processor_required": False,
        "chat_template_required": True,
        "runtime_dtype": "bfloat16",
        "context_limit": 16384,
        "model_native_eos_token_ids": [100257, 100265],
        "model_native_pad_token_id": 100349,
        "trust_remote_code": False,
        "enabled": True,
    },
    "pangea_7b": {
        "display_name": "Pangea-7B-HF",
        "local_snapshot_fingerprint_sha256": None,
        "snapshot_status": "pending_authorized_acquisition",
        "detected_identity": "neulab/Pangea-7B-hf",
        "remote_repository": "neulab/Pangea-7B-hf",
        "checkpoint_revision": "b53e887e55c8ed18e233c598510248272f0ba39e",
        "checkpoint_transformers_version": "4.45.2",
        "expected_model_type": "llava_next",
        "expected_architecture": "LlavaNextForConditionalGeneration",
        "expected_text_model_type": "qwen2",
        "expected_text_architecture": "Qwen2ForCausalLM",
        "modality": "multimodal_text_only_execution",
        "instruction_tuned": True,
        "loader_family": "llava_next_full_wrapper",
        "model_class": "LlavaNextForConditionalGeneration",
        "handler_family": "processor_text_only",
        "expected_tokenizer_class": "Qwen2Tokenizer",
        "expected_processor_class": "LlavaNextProcessor",
        "tokenizer_required": True,
        "processor_required": True,
        "chat_template_required": True,
        "runtime_dtype": "float16",
        "context_limit": 32768,
        "model_native_eos_token_ids": [151645],
        "model_native_pad_token_id": 151643,
        "image_token_id": 151646,
        "resize_token_embeddings": True,
        "trust_remote_code": False,
        "enabled": True,
    },
}


def _load_yaml(path: Path) -> Any:
    try:
        return yaml.load(path.read_text(encoding="utf-8"), Loader=v1.UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise RegistryV2ValidationError(f"cannot parse registry {path}: {exc}") from exc


def _validate_snapshot_fields(entry: Mapping[str, Any]) -> None:
    key = str(entry["backend_key"])
    local_path = entry["local_path"]
    fingerprint = entry["local_snapshot_fingerprint_sha256"]
    status = entry["snapshot_status"]
    if local_path is None:
        if fingerprint is not None or status != "pending_authorized_acquisition":
            raise RegistryV2ValidationError(
                f"{key}: unresolved snapshot must use null path/fingerprint and pending status"
            )
        return
    if not isinstance(local_path, str) or not Path(local_path).is_absolute():
        raise RegistryV2ValidationError(f"{key}: populated local_path must be absolute")
    resolved_parent = v1.APPROVED_MODEL_PARENT.resolve(strict=True)
    try:
        resolved = Path(local_path).resolve(strict=True)
    except FileNotFoundError as exc:
        raise RegistryV2ValidationError(f"{key}: populated local_path does not exist") from exc
    if not resolved.is_dir() or not resolved.is_relative_to(resolved_parent):
        raise RegistryV2ValidationError(f"{key}: populated local_path is not an approved directory")
    if status != "authorized_local_snapshot":
        raise RegistryV2ValidationError(f"{key}: populated snapshot status is invalid")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise RegistryV2ValidationError(f"{key}: populated fingerprint must be SHA-256")
    try:
        int(fingerprint, 16)
    except ValueError as exc:
        raise RegistryV2ValidationError(f"{key}: populated fingerprint is not hexadecimal") from exc


def validate_registry_v2_document(document: Any) -> list[dict[str, Any]]:
    if not isinstance(document, dict):
        raise RegistryV2ValidationError("registry root must be a mapping")
    if set(document) != ALLOWED_TOP_LEVEL_FIELDS:
        raise RegistryV2ValidationError("v2 registry top-level fields differ")
    if document["schema_version"] != 2:
        raise RegistryV2ValidationError("schema_version must be 2")
    if document["registry_id"] != "maideup_generation_model_registry_v2":
        raise RegistryV2ValidationError("registry_id differs")
    entries = document["backends"]
    if not isinstance(entries, list) or len(entries) != 8:
        raise RegistryV2ValidationError("v2 registry must contain exactly 8 entries")
    keys = tuple(entry.get("backend_key") for entry in entries if isinstance(entry, dict))
    if keys != FINAL_BACKEND_KEYS:
        raise RegistryV2ValidationError(
            f"v2 backend order/set differs: expected {FINAL_BACKEND_KEYS!r}, got {keys!r}"
        )

    legacy_entries = entries[: len(v1.APPROVED_BACKEND_KEYS)]
    # Delegate the historical contract to the untouched authoritative validator.
    v1.validate_registry_document({"schema_version": 1, "backends": legacy_entries})

    for entry in entries[len(v1.APPROVED_BACKEND_KEYS) :]:
        key = entry["backend_key"]
        expected = NEW_BACKEND_CONTRACTS[key]
        allowed = NEW_COMMON_FIELDS | frozenset(expected) | {"local_path"}
        if set(entry) != allowed:
            raise RegistryV2ValidationError(
                f"{key}: fields differ; missing={sorted(allowed - set(entry))}, "
                f"unknown={sorted(set(entry) - allowed)}"
            )
        comparable = {
            field: value
            for field, value in entry.items()
            if field
            not in {
                "backend_key",
                "local_path",
                "local_snapshot_fingerprint_sha256",
                "snapshot_status",
            }
        }
        fixed_expected = {
            field: value
            for field, value in expected.items()
            if field not in {"local_snapshot_fingerprint_sha256", "snapshot_status"}
        }
        if comparable != fixed_expected:
            differences = sorted(
                field
                for field in set(comparable) | set(fixed_expected)
                if comparable.get(field) != fixed_expected.get(field)
            )
            raise RegistryV2ValidationError(f"{key}: frozen v2 fields differ: {differences}")
        _validate_snapshot_fields(entry)
    return [dict(entry) for entry in entries]


def load_registry(path: Path | str = DEFAULT_REGISTRY_PATH) -> list[dict[str, Any]]:
    document = _load_yaml(Path(path))
    if isinstance(document, dict) and document.get("schema_version") == 1:
        return v1.validate_registry_document(document)
    return validate_registry_v2_document(document)


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryV2ValidationError(f"cannot read metadata {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RegistryV2ValidationError(f"metadata must be an object: {path}")
    return value


def _expect(value: Any, expected: Any, location: str) -> None:
    if value != expected:
        raise RegistryV2ValidationError(f"{location}: expected {expected!r}, got {value!r}")


def _token_id_for_content(tokenizer: Mapping[str, Any], content: str) -> int | None:
    values = tokenizer.get("added_tokens_decoder", {})
    if not isinstance(values, Mapping):
        return None
    for token_id, record in values.items():
        if isinstance(record, Mapping) and record.get("content") == content:
            try:
                return int(token_id)
            except (TypeError, ValueError):
                return None
    return None


def validate_new_backend_local_metadata(entry: Mapping[str, Any]) -> str:
    """Read only small JSON metadata files; never import or instantiate a model."""
    key = str(entry["backend_key"])
    if key not in NEW_BACKEND_KEYS:
        raise RegistryV2ValidationError(f"not a new v2 backend: {key}")
    if entry["local_path"] is None:
        raise RegistryV2ValidationError(f"{key}: authorized local snapshot is unresolved")
    root = Path(str(entry["local_path"]))
    config = _read_json(root / "config.json")
    generation = _read_json(root / "generation_config.json")
    tokenizer = _read_json(root / "tokenizer_config.json")
    _expect(config.get("model_type"), entry["expected_model_type"], f"{key}.model_type")
    _expect(config.get("architectures"), [entry["expected_architecture"]], f"{key}.architectures")
    _expect(config.get("torch_dtype"), entry["runtime_dtype"], f"{key}.torch_dtype")
    _expect(
        config.get("transformers_version"),
        entry["checkpoint_transformers_version"],
        f"{key}.checkpoint transformers version",
    )
    _expect(tokenizer.get("tokenizer_class"), entry["expected_tokenizer_class"], f"{key}.tokenizer_class")
    if not isinstance(tokenizer.get("chat_template"), str) or not tokenizer["chat_template"].strip():
        raise RegistryV2ValidationError(f"{key}: tokenizer chat_template is absent")
    generation_eos = generation.get("eos_token_id")
    normalized_eos = generation_eos if isinstance(generation_eos, list) else [generation_eos]
    checkpoint_eos = entry.get(
        "checkpoint_generation_eos_token_ids", entry["model_native_eos_token_ids"]
    )
    _expect(normalized_eos, checkpoint_eos, f"{key}.checkpoint generation eos")

    if key == "phi_4":
        policy = entry["runtime_stopping_policy_provenance"]
        _expect(
            policy.get("effective_eos_token_ids"),
            entry["model_native_eos_token_ids"],
            "phi_4.runtime stopping-policy eos",
        )
        _expect(config.get("max_position_embeddings"), entry["context_limit"], "phi_4.context")
        _expect(config.get("pad_token_id"), entry["model_native_pad_token_id"], "phi_4.pad")
    else:
        text = config.get("text_config")
        if not isinstance(text, Mapping):
            raise RegistryV2ValidationError("pangea_7b: nested text_config is absent")
        _expect(text.get("model_type"), entry["expected_text_model_type"], "pangea_7b.text model_type")
        _expect(text.get("architectures"), [entry["expected_text_architecture"]], "pangea_7b.text architectures")
        _expect(text.get("max_position_embeddings"), entry["context_limit"], "pangea_7b.text context")
        _expect(config.get("image_token_index"), entry["image_token_id"], "pangea_7b.image token")
        processor = _read_json(root / "processor_config.json")
        _expect(processor.get("processor_class"), entry["expected_processor_class"], "pangea_7b.processor_class")
        pad_content = tokenizer.get("pad_token")
        if isinstance(pad_content, Mapping):
            pad_content = pad_content.get("content")
        pad_id = _token_id_for_content(tokenizer, str(pad_content))
        _expect(pad_id, entry["model_native_pad_token_id"], "pangea_7b.pad token")
    return f"{key}: local metadata matches immutable v2 contract"


def validate_local_metadata(entries: Sequence[Mapping[str, Any]]) -> list[LocalMetadataResult]:
    results: list[LocalMetadataResult] = []
    for entry in entries:
        key = str(entry["backend_key"])
        if key not in NEW_BACKEND_KEYS:
            results.append(LocalMetadataResult(key, "legacy_frozen", "delegated to v1"))
        elif entry["local_path"] is None:
            results.append(LocalMetadataResult(key, "pending", "authorized snapshot unresolved"))
        else:
            try:
                detail = validate_new_backend_local_metadata(entry)
            except Exception as exc:
                results.append(LocalMetadataResult(key, "failed", str(exc)))
            else:
                results.append(LocalMetadataResult(key, "passed", detail))
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", nargs="?", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--require-local-new-backends", action="store_true")
    args = parser.parse_args(argv)
    try:
        entries = load_registry(args.registry)
        results = validate_local_metadata(entries)
        failures = [row for row in results if row.status == "failed"]
        pending = [row for row in results if row.status == "pending"]
        if args.require_local_new_backends and pending:
            raise RegistryV2ValidationError("new backend snapshots remain unresolved")
    except (OSError, RegistryV2ValidationError, v1.RegistryValidationError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    for row in results:
        print(f"[{row.status.upper()}] {row.backend_key}: {row.detail}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
