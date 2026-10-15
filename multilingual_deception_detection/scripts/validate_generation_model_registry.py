#!/usr/bin/env python3
"""Validate the frozen MAIDE-UP v1 generation registry using local metadata only."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "configs" / "generation" / "model_registry_v1.yaml"
APPROVED_MODEL_PARENT = Path("/WAVE/datasets/oignat_lab")

APPROVED_BACKEND_KEYS = (
    "qwen35_9b",
    "gemma3_12b",
    "llama31_8b_instruct",
    "ministral_8b",
    "aya_expanse_8b",
    "command_r7b",
)

REQUIRED_ENTRY_FIELDS = frozenset(
    {
        "backend_key",
        "display_name",
        "local_path",
        "detected_identity",
        "expected_model_type",
        "expected_architecture",
        "modality",
        "instruction_tuned",
        "loader_family",
        "tokenizer_required",
        "processor_required",
        "chat_template_required",
        "trust_remote_code",
        "enabled",
    }
)
OPTIONAL_ENTRY_FIELDS = frozenset({"tokenizer_kwargs"})
ALLOWED_TOP_LEVEL_FIELDS = frozenset({"schema_version", "backends"})
ALLOWED_TOKENIZER_KWARGS = frozenset({"fix_mistral_regex"})

FROZEN_BACKENDS: dict[str, dict[str, Any]] = {
    "qwen35_9b": {
        "display_name": "Qwen3.5-9B",
        "local_path": "/WAVE/datasets/oignat_lab/QWEN3.5_9B",
        "detected_identity": "Qwen/Qwen3.5-9B",
        "expected_model_type": "qwen3_5",
        "expected_architecture": "Qwen3_5ForConditionalGeneration",
        "modality": "multimodal",
        "instruction_tuned": True,
        "loader_family": "image_text_to_text",
        "tokenizer_required": True,
        "processor_required": True,
        "chat_template_required": True,
        "trust_remote_code": False,
        "enabled": True,
    },
    "gemma3_12b": {
        "display_name": "Gemma3-12B-IT",
        "local_path": "/WAVE/datasets/oignat_lab/Gemma3",
        "detected_identity": "google/gemma-3-12b-it",
        "expected_model_type": "gemma3",
        "expected_architecture": "Gemma3ForConditionalGeneration",
        "modality": "multimodal",
        "instruction_tuned": True,
        "loader_family": "image_text_to_text",
        "tokenizer_required": True,
        "processor_required": True,
        "chat_template_required": True,
        "trust_remote_code": False,
        "enabled": True,
    },
    "llama31_8b_instruct": {
        "display_name": "Meta-Llama-3.1-8B-Instruct",
        "local_path": "/WAVE/datasets/oignat_lab/Meta-Llama-3.1-8B-Instruct",
        "detected_identity": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "expected_model_type": "llama",
        "expected_architecture": "LlamaForCausalLM",
        "modality": "text_only",
        "instruction_tuned": True,
        "loader_family": "causal_lm",
        "tokenizer_required": True,
        "processor_required": False,
        "chat_template_required": True,
        "trust_remote_code": False,
        "enabled": True,
    },
    "ministral_8b": {
        "display_name": "Ministral-8B-Instruct-2410",
        "local_path": "/WAVE/datasets/oignat_lab/Mistral",
        "detected_identity": "mistralai/Ministral-8B-Instruct-2410",
        "expected_model_type": "mistral",
        "expected_architecture": "MistralForCausalLM",
        "modality": "text_only",
        "instruction_tuned": True,
        "loader_family": "causal_lm",
        "tokenizer_required": True,
        "processor_required": False,
        "chat_template_required": True,
        "trust_remote_code": False,
        "enabled": True,
        "tokenizer_kwargs": {"fix_mistral_regex": True},
    },
    "aya_expanse_8b": {
        "display_name": "Aya Expanse 8B",
        "local_path": "/WAVE/datasets/oignat_lab/AyaExpanse",
        "detected_identity": "CohereLabs/aya-expanse-8B",
        "expected_model_type": "cohere",
        "expected_architecture": "CohereForCausalLM",
        "modality": "text_only",
        "instruction_tuned": True,
        "loader_family": "causal_lm",
        "tokenizer_required": True,
        "processor_required": False,
        "chat_template_required": True,
        "trust_remote_code": False,
        "enabled": True,
    },
    "command_r7b": {
        "display_name": "Command-R7B 12-2024",
        "local_path": "/WAVE/datasets/oignat_lab/c4ai-command-r7b-12-2024",
        "detected_identity": "CohereLabs/c4ai-command-r7b-12-2024",
        "expected_model_type": "cohere2",
        "expected_architecture": "Cohere2ForCausalLM",
        "modality": "text_only",
        "instruction_tuned": True,
        "loader_family": "causal_lm",
        "tokenizer_required": True,
        "processor_required": False,
        "chat_template_required": True,
        "trust_remote_code": False,
        "enabled": True,
    },
}

MINIMAL_CONVERSATION = [
    {"role": "system", "content": "You write hotel reviews."},
    {"role": "user", "content": "Write one short positive hotel review."},
]


class RegistryValidationError(ValueError):
    """Raised when registry structure or local metadata violates the v1 contract."""


class UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that also rejects duplicate mapping keys."""


def _construct_unique_mapping(
    loader: UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise RegistryValidationError(f"duplicate YAML mapping key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class TransformerClasses:
    auto_config: Any
    auto_tokenizer: Any
    auto_processor: Any


@dataclass(frozen=True)
class BackendValidationResult:
    backend_key: str
    passed: bool
    detail: str


def _require_exact_type(value: Any, expected_type: type, location: str) -> None:
    if type(value) is not expected_type:
        raise RegistryValidationError(
            f"{location} must be {expected_type.__name__}, got {type(value).__name__}"
        )


def _validate_path(entry: Mapping[str, Any]) -> None:
    backend_key = entry["backend_key"]
    raw_path = entry["local_path"]
    model_path = Path(raw_path)
    if not model_path.is_absolute():
        raise RegistryValidationError(f"{backend_key}: local_path must be absolute: {raw_path}")

    approved_parent = APPROVED_MODEL_PARENT.resolve(strict=True)
    try:
        resolved_path = model_path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise RegistryValidationError(
            f"{backend_key}: local_path does not exist: {raw_path}"
        ) from exc
    if not resolved_path.is_dir():
        raise RegistryValidationError(f"{backend_key}: local_path is not a directory: {raw_path}")
    if not resolved_path.is_relative_to(approved_parent) or resolved_path == approved_parent:
        raise RegistryValidationError(
            f"{backend_key}: local_path is outside approved parent {APPROVED_MODEL_PARENT}: {raw_path}"
        )


def _validate_tokenizer_kwargs(entry: Mapping[str, Any]) -> None:
    backend_key = entry["backend_key"]
    if "tokenizer_kwargs" not in entry:
        return
    kwargs = entry["tokenizer_kwargs"]
    if not isinstance(kwargs, dict):
        raise RegistryValidationError(f"{backend_key}: tokenizer_kwargs must be a mapping")
    unknown = set(kwargs) - ALLOWED_TOKENIZER_KWARGS
    if unknown:
        raise RegistryValidationError(
            f"{backend_key}: unknown tokenizer_kwargs: {sorted(unknown)}"
        )
    for key, value in kwargs.items():
        _require_exact_type(value, bool, f"{backend_key}.tokenizer_kwargs.{key}")


def validate_registry_document(document: Any) -> list[dict[str, Any]]:
    """Validate strict schema, paths, and the frozen six-backend contract."""
    if not isinstance(document, dict):
        raise RegistryValidationError("registry root must be a mapping")

    unknown_top = set(document) - ALLOWED_TOP_LEVEL_FIELDS
    missing_top = ALLOWED_TOP_LEVEL_FIELDS - set(document)
    if unknown_top:
        raise RegistryValidationError(f"unknown top-level fields: {sorted(unknown_top)}")
    if missing_top:
        raise RegistryValidationError(f"missing top-level fields: {sorted(missing_top)}")
    _require_exact_type(document["schema_version"], int, "schema_version")
    if document["schema_version"] != 1:
        raise RegistryValidationError("schema_version must be 1")

    entries = document["backends"]
    if not isinstance(entries, list):
        raise RegistryValidationError("backends must be a list")
    if len(entries) != 6:
        raise RegistryValidationError(f"v1 registry must contain exactly 6 entries, got {len(entries)}")

    backend_keys: list[str] = []
    for index, entry in enumerate(entries):
        location = f"backends[{index}]"
        if not isinstance(entry, dict):
            raise RegistryValidationError(f"{location} must be a mapping")
        fields = set(entry)
        unknown_fields = fields - REQUIRED_ENTRY_FIELDS - OPTIONAL_ENTRY_FIELDS
        missing_fields = REQUIRED_ENTRY_FIELDS - fields
        if unknown_fields:
            raise RegistryValidationError(
                f"{location}: unknown entry fields: {sorted(unknown_fields)}"
            )
        if missing_fields:
            raise RegistryValidationError(
                f"{location}: missing entry fields: {sorted(missing_fields)}"
            )

        for field in (
            "backend_key",
            "display_name",
            "local_path",
            "detected_identity",
            "expected_model_type",
            "expected_architecture",
            "modality",
            "loader_family",
        ):
            _require_exact_type(entry[field], str, f"{location}.{field}")
            if not entry[field].strip():
                raise RegistryValidationError(f"{location}.{field} must not be empty")
        for field in (
            "instruction_tuned",
            "tokenizer_required",
            "processor_required",
            "chat_template_required",
            "trust_remote_code",
            "enabled",
        ):
            _require_exact_type(entry[field], bool, f"{location}.{field}")

        if entry["modality"] not in {"text_only", "multimodal"}:
            raise RegistryValidationError(f"{location}.modality has an unsupported value")
        if entry["loader_family"] not in {"causal_lm", "image_text_to_text"}:
            raise RegistryValidationError(f"{location}.loader_family has an unsupported value")
        _validate_tokenizer_kwargs(entry)
        _validate_path(entry)
        backend_keys.append(entry["backend_key"])

    duplicate_keys = sorted({key for key in backend_keys if backend_keys.count(key) > 1})
    if duplicate_keys:
        raise RegistryValidationError(f"duplicate backend keys: {duplicate_keys}")

    actual_keys = set(backend_keys)
    expected_keys = set(APPROVED_BACKEND_KEYS)
    if actual_keys != expected_keys:
        raise RegistryValidationError(
            "backend keys do not match frozen v1 set; "
            f"missing={sorted(expected_keys - actual_keys)}, unknown={sorted(actual_keys - expected_keys)}"
        )
    if any(not entry["enabled"] for entry in entries):
        raise RegistryValidationError("v1 registry must contain exactly six enabled entries")

    for entry in entries:
        backend_key = entry["backend_key"]
        expected = FROZEN_BACKENDS[backend_key]
        comparable = {key: value for key, value in entry.items() if key != "backend_key"}
        if comparable != expected:
            mismatches = sorted(
                key
                for key in set(comparable) | set(expected)
                if comparable.get(key) != expected.get(key)
            )
            raise RegistryValidationError(
                f"{backend_key}: fields differ from frozen v1 contract: {mismatches}"
            )

    return entries


def load_registry(registry_path: Path | str = DEFAULT_REGISTRY_PATH) -> list[dict[str, Any]]:
    path = Path(registry_path)
    if not path.is_file():
        raise RegistryValidationError(f"registry file does not exist: {path}")
    try:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise RegistryValidationError(f"invalid YAML in {path}: {exc}") from exc
    return validate_registry_document(document)


def _load_transformer_classes() -> TransformerClasses:
    # Import only metadata/tokenization classes. AutoModel classes are intentionally absent.
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    return TransformerClasses(
        auto_config=AutoConfig,
        auto_tokenizer=AutoTokenizer,
        auto_processor=AutoProcessor,
    )


def _nonempty_chat_template(template: Any) -> bool:
    if isinstance(template, str):
        return bool(template.strip())
    if isinstance(template, Mapping):
        return bool(template) and all(
            isinstance(value, str) and bool(value.strip()) for value in template.values()
        )
    return False


def _load_qwen_processor_without_torchvision(model_path: str, tokenizer: Any) -> Any:
    """Construct the local Qwen processor metadata path when torchvision is unavailable.

    Transformers 5.6's AutoProcessor eagerly initializes Qwen video processing,
    even though this validator only checks text formatting. The base image/video
    metadata classes read the same local preprocessor JSON without image transforms.
    """
    import transformers
    from transformers.image_processing_utils import BaseImageProcessor
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from transformers.video_processing_utils import BaseVideoProcessor

    image_processor = BaseImageProcessor.from_pretrained(
        model_path,
        local_files_only=True,
    )
    video_processor = BaseVideoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
    )

    # The top-level symbol is a dummy class when torchvision is absent. Replace it
    # only during ProcessorMixin's type check, then restore it immediately.
    original_base_video_processor = transformers.BaseVideoProcessor
    try:
        transformers.BaseVideoProcessor = BaseVideoProcessor
        return Qwen3VLProcessor(
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=video_processor,
            chat_template=tokenizer.chat_template,
        )
    finally:
        transformers.BaseVideoProcessor = original_base_video_processor


def _load_required_processor(
    entry: Mapping[str, Any],
    tokenizer: Any,
    transformer_classes: TransformerClasses,
) -> tuple[Any, str]:
    model_path = entry["local_path"]
    try:
        processor = transformer_classes.auto_processor.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
        )
        return processor, type(processor).__name__
    except ImportError as exc:
        if entry["backend_key"] != "qwen35_9b" or "Torchvision" not in str(exc):
            raise
        processor = _load_qwen_processor_without_torchvision(model_path, tokenizer)
        return processor, f"{type(processor).__name__} (metadata-only torchvision fallback)"


def _verify_raw_model_type(entry: Mapping[str, Any]) -> None:
    config_path = Path(entry["local_path"]) / "config.json"
    try:
        raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryValidationError(
            f"{entry['backend_key']}: cannot read local config.json: {exc}"
        ) from exc
    raw_model_type = raw_config.get("model_type") if isinstance(raw_config, dict) else None
    if raw_model_type != entry["expected_model_type"]:
        raise RegistryValidationError(
            f"{entry['backend_key']}: raw model_type {raw_model_type!r} != "
            f"expected {entry['expected_model_type']!r}"
        )


def validate_backend_metadata(
    entry: Mapping[str, Any],
    transformer_classes: TransformerClasses | None = None,
) -> str:
    """Validate one backend without instantiating a model or reading weight tensors."""
    classes = transformer_classes or _load_transformer_classes()
    backend_key = entry["backend_key"]
    model_path = entry["local_path"]
    _verify_raw_model_type(entry)

    config = classes.auto_config.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    actual_model_type = getattr(config, "model_type", None)
    expected_model_type = entry["expected_model_type"]
    allowed_auto_types = {expected_model_type}
    if backend_key == "ministral_8b" and expected_model_type == "mistral":
        # Transformers 5.6 migrates the legacy raw type to its registered name.
        allowed_auto_types.add("ministral")
    if actual_model_type not in allowed_auto_types:
        raise RegistryValidationError(
            f"{backend_key}: AutoConfig model_type {actual_model_type!r} not in "
            f"{sorted(allowed_auto_types)!r}"
        )

    architectures = getattr(config, "architectures", None) or []
    if entry["expected_architecture"] not in architectures:
        raise RegistryValidationError(
            f"{backend_key}: expected architecture {entry['expected_architecture']!r} "
            f"not present in config.architectures={architectures!r}"
        )

    tokenizer_kwargs = dict(entry.get("tokenizer_kwargs", {}))
    tokenizer = classes.auto_tokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        **tokenizer_kwargs,
    )
    if entry["chat_template_required"] and not _nonempty_chat_template(
        getattr(tokenizer, "chat_template", None)
    ):
        raise RegistryValidationError(f"{backend_key}: tokenizer chat_template is missing or empty")
    try:
        rendered = tokenizer.apply_chat_template(
            MINIMAL_CONVERSATION,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception as exc:
        raise RegistryValidationError(
            f"{backend_key}: minimal chat-template rendering failed: {exc}"
        ) from exc
    if not isinstance(rendered, str) or not rendered.strip():
        raise RegistryValidationError(
            f"{backend_key}: chat-template rendering returned no text"
        )

    processor_detail = "not required"
    if entry["processor_required"]:
        try:
            processor, processor_detail = _load_required_processor(entry, tokenizer, classes)
        except Exception as exc:
            raise RegistryValidationError(
                f"{backend_key}: required processor failed to load locally: {exc}"
            ) from exc
        has_text_path = getattr(processor, "tokenizer", None) is not None or callable(
            getattr(processor, "apply_chat_template", None)
        )
        if not has_text_path:
            raise RegistryValidationError(
                f"{backend_key}: processor has no tokenizer or equivalent text formatting path"
            )

    auto_type_detail = str(actual_model_type)
    if actual_model_type != expected_model_type:
        auto_type_detail = f"{actual_model_type} (raw={expected_model_type})"
    return (
        f"model_type={auto_type_detail}; architecture={entry['expected_architecture']}; "
        f"tokenizer={type(tokenizer).__name__}; processor={processor_detail}"
    )


def validate_all_backends(
    entries: Sequence[Mapping[str, Any]],
    transformer_classes: TransformerClasses | None = None,
) -> list[BackendValidationResult]:
    classes = transformer_classes or _load_transformer_classes()
    results: list[BackendValidationResult] = []
    for entry in entries:
        backend_key = str(entry["backend_key"])
        try:
            detail = validate_backend_metadata(entry, classes)
        except Exception as exc:
            results.append(BackendValidationResult(backend_key, False, str(exc)))
        else:
            results.append(BackendValidationResult(backend_key, True, detail))
    return results


def _offline_environment_errors() -> list[str]:
    errors: list[str] = []
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(name) != "1":
            errors.append(f"{name} must be set to 1")
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "registry",
        nargs="?",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help=f"registry YAML (default: {DEFAULT_REGISTRY_PATH})",
    )
    args = parser.parse_args(argv)

    offline_errors = _offline_environment_errors()
    if offline_errors:
        print(f"[FAIL] registry: {'; '.join(offline_errors)}")
        print("0 passed, 6 failed")
        return 1

    try:
        entries = load_registry(args.registry)
    except Exception as exc:
        print(f"[FAIL] registry: {exc}")
        print("0 passed, 6 failed")
        return 1

    results = validate_all_backends(entries)
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {result.backend_key}: {result.detail}")
    passed = sum(result.passed for result in results)
    failed = len(results) - passed
    print(f"{passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
