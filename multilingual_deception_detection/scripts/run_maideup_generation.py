#!/usr/bin/env python3
"""Shared, resumable six-backend MAIDE-UP generation runtime."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import render_maideup_generation_prompts as prompt_renderer
from validate_generation_model_registry import (
    APPROVED_BACKEND_KEYS,
    RegistryValidationError,
    load_registry,
    validate_all_backends,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_VERSION = "maideup_multigen_generation_runtime_v1"
RUNTIME_CONFIG_PATH = PROJECT_ROOT / "configs/generation/runtime_config_v1.json"
REGISTRY_PATH = PROJECT_ROOT / "configs/generation/model_registry_v1.yaml"
PROMPT_PROTOCOL_PATH = PROJECT_ROOT / "configs/generation/prompt_protocol_v1.json"
DECODING_CONFIG_PATH = PROJECT_ROOT / "configs/generation/decoding_config_v1.json"
FINGERPRINT_PATH = (
    PROJECT_ROOT
    / "data/manifests/maideup_multigen_v1/model_fingerprints_v1.json"
)
FINGERPRINT_CHECKSUM_PATH = (
    PROJECT_ROOT
    / "data/manifests/maideup_multigen_v1/model_fingerprints_v1.sha256"
)

BACKEND_KEYS = (
    "qwen35_9b",
    "gemma3_12b",
    "llama31_8b_instruct",
    "ministral_8b",
    "aya_expanse_8b",
    "command_r7b",
)
LOADER_CLASS_NAMES = {
    "image_text_to_text": "AutoModelForImageTextToText",
    "causal_lm": "AutoModelForCausalLM",
}
EXPECTED_RUNTIME_CONFIG = {
    "runtime_config_id": "maideup_multigen_runtime_v1",
    "device": "cuda",
    "dtype": "bfloat16",
    "local_files_only": True,
    "trust_remote_code": False,
    "low_cpu_mem_usage": True,
    "one_model_at_a_time": True,
    "strict_output_parsing": True,
    "automatic_json_repair": False,
    "retry_on_parse_failure": False,
    "retry_on_generation_failure": False,
    "flush_every_n_records": 1,
}
REQUEST_FIELDS = frozenset(
    {
        "request_id",
        "source_human_review_id",
        "backend_key",
        "split",
        "output_language",
        "requested_sentiment",
        "section_pattern",
        "length_mode",
        "generation_seed",
        "prompt_version",
        "decoding_config_id",
        "messages",
        "message_bundle_sha256",
    }
)
REQUEST_STRING_FIELDS = REQUEST_FIELDS - {
    "generation_seed",
    "messages",
}
OUTPUT_KEYS = ("Upside_Review", "Downside_Review")
ALLOWED_SPLITS = ("train", "validation", "test")
ALLOWED_STATUSES = (
    "success",
    "generation_error",
    "json_parse_failure",
    "output_schema_failure",
    "section_pattern_failure",
    "max_new_tokens_reached",
)
SHARED_DECODING_KEYS = prompt_renderer.SHARED_DECODING_KEYS
NATIVE_TOKEN_KEYS = ("eos_token_id", "pad_token_id")


class RuntimeContractError(ValueError):
    """A runtime configuration, request, or output contract failed."""


@dataclass(frozen=True)
class AdapterDefinition:
    backend_key: str
    loader_family: str
    model_class_name: str
    text_input_path: str
    local_path: str
    expected_architecture: str


@dataclass(frozen=True)
class ParseResult:
    parsed_output: dict[str, str | None] | None
    output_key_order_valid: bool | None
    status: str
    error_type: str | None
    error_message: str | None


@dataclass(frozen=True)
class GenerationResult:
    raw_model_output: str
    input_token_count: int
    generated_token_count: int
    max_new_tokens_reached: bool
    finish_reason: str | None
    model_native_eos_token_id: Any
    model_native_pad_token_id: Any
    effective_generation_kwargs: dict[str, Any]


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeContractError(f"cannot parse JSON {path}: {exc}") from exc


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def compact_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), sort_keys=False
        )
        + "\n"
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_runtime_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or dict(config) != EXPECTED_RUNTIME_CONFIG:
        raise RuntimeContractError(
            "runtime configuration differs from frozen runtime_config_v1"
        )
    if set(config) & set(SHARED_DECODING_KEYS):
        raise RuntimeContractError(
            "runtime configuration contains frozen shared sampling fields"
        )
    return dict(config)


def validate_decoding_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or dict(config) != prompt_renderer.EXPECTED_DECODING:
        raise RuntimeContractError(
            "decoding configuration differs from frozen shared configuration"
        )
    return dict(config)


def validate_prompt_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(protocol, Mapping) or dict(protocol) != prompt_renderer.EXPECTED_PROTOCOL:
        raise RuntimeContractError("prompt protocol differs from frozen protocol")
    return dict(protocol)


def effective_shared_generation_kwargs(
    decoding: Mapping[str, Any],
) -> dict[str, Any]:
    validate_decoding_config(decoding)
    return {key: decoding[key] for key in SHARED_DECODING_KEYS}


def reject_sampling_overrides(overrides: Mapping[str, Any] | None) -> None:
    if not overrides:
        return
    prohibited = sorted(set(overrides) & set(SHARED_DECODING_KEYS))
    if prohibited:
        raise RuntimeContractError(
            f"backend-specific shared sampling overrides are prohibited: {prohibited}"
        )


def load_fingerprints(path: Path = FINGERPRINT_PATH) -> dict[str, str]:
    manifest = load_json(path)
    if manifest.get("approved_backend_keys") != sorted(BACKEND_KEYS):
        raise RuntimeContractError("fingerprint backend key set differs")
    records = {
        record["backend_key"]: record["backend_fingerprint_sha256"]
        for record in manifest.get("models", [])
    }
    if set(records) != set(BACKEND_KEYS):
        raise RuntimeContractError("fingerprint records do not cover six backends")
    for backend, value in records.items():
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise RuntimeContractError(f"{backend}: invalid frozen fingerprint")
    return records


def verify_fingerprint_manifest_checksum(
    manifest_path: Path = FINGERPRINT_PATH,
    checksum_path: Path = FINGERPRINT_CHECKSUM_PATH,
) -> str:
    parts = checksum_path.read_text(encoding="ascii").strip().split()
    if (
        len(parts) != 2
        or parts[1] != manifest_path.name
        or parts[0] != sha256_file(manifest_path)
    ):
        raise RuntimeContractError("fingerprint manifest checksum mismatch")
    load_fingerprints(manifest_path)
    return parts[0]


def verify_checkpoint_fingerprints_this_job(
    registry_path: Path,
    manifest_path: Path = FINGERPRINT_PATH,
    checksum_path: Path = FINGERPRINT_CHECKSUM_PATH,
) -> None:
    """Perform the full checkpoint-closure verification once before a real run."""
    fingerprint_module = importlib.import_module("fingerprint_generation_models")
    fingerprint_module.verify_outputs(
        registry_path, manifest_path, checksum_path
    )


def resolve_adapter_definitions(
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, AdapterDefinition]:
    definitions: dict[str, AdapterDefinition] = {}
    for entry in entries:
        backend = str(entry["backend_key"])
        family = str(entry["loader_family"])
        if backend not in BACKEND_KEYS or family not in LOADER_CLASS_NAMES:
            raise RuntimeContractError(f"unsupported backend adapter: {backend}")
        definitions[backend] = AdapterDefinition(
            backend_key=backend,
            loader_family=family,
            model_class_name=LOADER_CLASS_NAMES[family],
            # Archived successful Qwen3.5/Gemma3 runs used their tokenizer
            # chat-template path for text-only prompts. Required processors are
            # validated separately during metadata-only validation.
            text_input_path="tokenizer",
            local_path=str(entry["local_path"]),
            expected_architecture=str(entry["expected_architecture"]),
        )
    if tuple(definitions) != BACKEND_KEYS:
        raise RuntimeContractError(
            "registry order or backend set differs from six-adapter contract"
        )
    return definitions


def checkpoint_sampling_differences(
    definition: AdapterDefinition, shared: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    path = Path(definition.local_path) / "generation_config.json"
    if not path.is_file():
        return {}
    local = load_json(path)
    return {
        key: {
            "checkpoint_default": local[key],
            "shared_override": shared[key],
        }
        for key in SHARED_DECODING_KEYS
        if key in local and local[key] != shared[key]
    }


def validate_messages(messages: Any) -> list[dict[str, str]]:
    if not isinstance(messages, list):
        raise RuntimeContractError("messages must be a list")
    try:
        prompt_renderer.validate_message_bundle(messages)
    except (prompt_renderer.ProtocolError, json.JSONDecodeError) as exc:
        raise RuntimeContractError(f"invalid frozen message bundle: {exc}") from exc
    return messages


def validate_request(
    request: Any,
    *,
    prompt_version: str,
    decoding_config_id: str,
) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise RuntimeContractError("request must be a JSON object")
    unknown = set(request) - REQUEST_FIELDS
    missing = REQUEST_FIELDS - set(request)
    if unknown:
        raise RuntimeContractError(f"unknown request fields: {sorted(unknown)}")
    if missing:
        raise RuntimeContractError(f"missing request fields: {sorted(missing)}")
    for field in REQUEST_STRING_FIELDS:
        if not isinstance(request[field], str) or not request[field]:
            raise RuntimeContractError(f"{field} must be a non-empty string")
    seed = request["generation_seed"]
    if (
        not isinstance(seed, int)
        or isinstance(seed, bool)
        or seed < 0
        or seed > 2**63 - 1
    ):
        raise RuntimeContractError("generation_seed must be an integer in [0, 2^63-1]")
    if request["backend_key"] not in BACKEND_KEYS:
        raise RuntimeContractError("unapproved backend_key")
    if request["split"] not in ALLOWED_SPLITS:
        raise RuntimeContractError("unsupported split")
    if request["output_language"] not in prompt_renderer.LANGUAGES:
        raise RuntimeContractError("unsupported output_language")
    if request["requested_sentiment"] not in prompt_renderer.SENTIMENTS:
        raise RuntimeContractError("unsupported requested_sentiment")
    if request["section_pattern"] not in prompt_renderer.SECTION_PATTERNS:
        raise RuntimeContractError("unsupported section_pattern")
    if request["length_mode"] not in prompt_renderer.LENGTH_MODES:
        raise RuntimeContractError("unsupported length_mode")
    if request["prompt_version"] != prompt_version:
        raise RuntimeContractError("prompt_version mismatch")
    if request["decoding_config_id"] != decoding_config_id:
        raise RuntimeContractError("decoding_config_id mismatch")
    messages = validate_messages(request["messages"])
    actual_hash = prompt_renderer.message_bundle_sha256(messages)
    if request["message_bundle_sha256"] != actual_hash:
        raise RuntimeContractError("message_bundle_sha256 mismatch")
    return request


def read_requests(
    path: Path, *, prompt_version: str, decoding_config_id: str
) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    raw = json.loads(line)
                    request = validate_request(
                        raw,
                        prompt_version=prompt_version,
                        decoding_config_id=decoding_config_id,
                    )
                except (json.JSONDecodeError, RuntimeContractError) as exc:
                    raise RuntimeContractError(
                        f"{path}:{line_number}: {exc}"
                    ) from exc
                request_id = request["request_id"]
                if request_id in seen:
                    raise RuntimeContractError(
                        f"duplicate request_id: {request_id}"
                    )
                seen.add(request_id)
                requests.append(request)
    except OSError as exc:
        raise RuntimeContractError(f"cannot read requests {path}: {exc}") from exc
    return requests


def strict_parse_output(raw_output: str, section_pattern: str) -> ParseResult:
    if not isinstance(raw_output, str):
        return ParseResult(
            None, None, "json_parse_failure", "TypeError", "decoded output is not text"
        )
    stripped = raw_output.strip()
    if stripped.startswith("```") or stripped.endswith("```"):
        return ParseResult(
            None,
            None,
            "json_parse_failure",
            "MarkdownFenceError",
            "markdown fences are prohibited",
        )
    try:
        pairs = json.loads(stripped, object_pairs_hook=list)
    except json.JSONDecodeError as exc:
        return ParseResult(
            None, None, "json_parse_failure", type(exc).__name__, str(exc)
        )
    if not isinstance(pairs, list) or any(
        not isinstance(item, tuple) or len(item) != 2 for item in pairs
    ):
        return ParseResult(
            None,
            None,
            "output_schema_failure",
            "OutputSchemaError",
            "output must be one JSON object",
        )
    keys = [key for key, _ in pairs]
    key_order_valid = keys == list(OUTPUT_KEYS)
    if len(set(keys)) != len(keys):
        return ParseResult(
            None,
            key_order_valid,
            "output_schema_failure",
            "OutputSchemaError",
            "duplicate output keys",
        )
    if set(keys) != set(OUTPUT_KEYS) or len(keys) != 2:
        return ParseResult(
            None,
            key_order_valid,
            "output_schema_failure",
            "OutputSchemaError",
            "output must contain exactly Upside_Review and Downside_Review",
        )
    output = dict(pairs)
    for key, value in output.items():
        if value is not None and not isinstance(value, str):
            return ParseResult(
                None,
                key_order_valid,
                "output_schema_failure",
                "OutputSchemaError",
                f"{key} must be a string or null",
            )
    expected = {
        "both_present": (True, True),
        "upside_only": (True, False),
        "downside_only": (False, True),
    }
    if section_pattern not in expected:
        raise RuntimeContractError("unknown section pattern for parser")
    for key, required in zip(OUTPUT_KEYS, expected[section_pattern]):
        value = output[key]
        if required and (value is None or not value.strip()):
            return ParseResult(
                None,
                key_order_valid,
                "section_pattern_failure",
                "SectionPatternError",
                f"{key} must be a non-empty string",
            )
        if not required and value is not None:
            return ParseResult(
                None,
                key_order_valid,
                "section_pattern_failure",
                "SectionPatternError",
                f"{key} must be null",
            )
    return ParseResult(
        output, key_order_valid, "success", None, None
    )


def _shape_width(value: Any) -> int:
    shape = getattr(value, "shape", None)
    if shape is not None:
        return int(shape[-1])
    first = value[0] if value and isinstance(value[0], (list, tuple)) else value
    return len(first)


def _first_row(value: Any) -> Any:
    if hasattr(value, "ndim") and int(value.ndim) == 1:
        return value
    return value[0]


def slice_generated_tokens(generated: Any, input_ids: Any) -> Any:
    sequences = getattr(generated, "sequences", generated)
    prompt_width = _shape_width(input_ids)
    sequence_width = _shape_width(sequences)
    if sequence_width < prompt_width:
        raise RuntimeContractError(
            "generated sequence is shorter than prompt token sequence"
        )
    try:
        return sequences[:, prompt_width:]
    except (TypeError, IndexError):
        return [_first_row(sequences)[prompt_width:]]


def count_tokens(value: Any) -> int:
    return _shape_width(value)


def move_inputs_to_device(
    inputs: Mapping[str, Any], device: str
) -> dict[str, Any]:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }


class BackendAdapter:
    """Lazy adapter; imports and model construction happen only in load()."""

    def __init__(
        self,
        definition: AdapterDefinition,
        runtime_config: Mapping[str, Any],
        decoding_config: Mapping[str, Any],
        model_fingerprint: str,
        *,
        dependency_loader: Callable[[str], Any] = importlib.import_module,
        fingerprints_verified: bool = False,
    ) -> None:
        self.definition = definition
        self.runtime_config = validate_runtime_config(runtime_config)
        self.decoding_config = validate_decoding_config(decoding_config)
        self.model_fingerprint = model_fingerprint
        self.dependency_loader = dependency_loader
        self.fingerprints_verified = fingerprints_verified
        self._torch: Any = None
        self._text_handler: Any = None
        self._model: Any = None
        self._device: Any = None
        self.last_seed_metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        if not self.fingerprints_verified:
            raise RuntimeContractError(
                "real model loading requires successful checkpoint fingerprint "
                "verification or a same-job verified marker"
            )
        transformers = self.dependency_loader("transformers")
        torch = self.dependency_loader("torch")
        model_path = self.definition.local_path
        tokenizer_kwargs: dict[str, Any] = {
            "local_files_only": self.runtime_config["local_files_only"],
            "trust_remote_code": self.runtime_config["trust_remote_code"],
        }
        if self.definition.backend_key == "ministral_8b":
            tokenizer_kwargs["fix_mistral_regex"] = True
        text_handler = transformers.AutoTokenizer.from_pretrained(
            model_path, **tokenizer_kwargs
        )
        if not callable(getattr(text_handler, "apply_chat_template", None)):
            raise RuntimeContractError(
                f"{self.definition.backend_key}: native chat template unavailable"
            )
        model_class = getattr(
            transformers, self.definition.model_class_name, None
        )
        if model_class is None:
            raise RuntimeContractError(
                f"{self.definition.model_class_name} is unavailable"
            )
        dtype = getattr(torch, self.runtime_config["dtype"], None)
        if dtype is None:
            raise RuntimeContractError("configured BF16 dtype is unavailable")
        model = model_class.from_pretrained(
            model_path,
            dtype=dtype,
            local_files_only=self.runtime_config["local_files_only"],
            trust_remote_code=self.runtime_config["trust_remote_code"],
            low_cpu_mem_usage=self.runtime_config["low_cpu_mem_usage"],
        )
        device = torch.device(self.runtime_config["device"])
        model.to(device)
        model.eval()
        self._torch = torch
        self._text_handler = text_handler
        self._model = model
        self._device = device

    def unload(self) -> bool:
        was_loaded = self.is_loaded
        torch = self._torch
        self._model = None
        self._text_handler = None
        self._device = None
        self._torch = None
        gc.collect()
        if torch is not None:
            cuda = getattr(torch, "cuda", None)
            if cuda is not None:
                try:
                    if cuda.is_available():
                        cuda.empty_cache()
                except Exception:
                    pass
        return was_loaded

    def prepare_text_only_inputs(
        self, messages: Sequence[Mapping[str, str]]
    ) -> dict[str, Any]:
        if not self.is_loaded:
            self.load()
        handler = self._text_handler
        try:
            text = handler.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = handler(text, return_tensors="pt")
        except Exception as exc:
            raise RuntimeContractError(
                f"{self.definition.backend_key}: native text-only prompt "
                f"preparation failed: {exc}"
            ) from exc
        if not isinstance(inputs, Mapping) or "input_ids" not in inputs:
            raise RuntimeContractError(
                f"{self.definition.backend_key}: text-only inputs lack input_ids"
            )
        image_keys = {
            "pixel_values",
            "pixel_values_videos",
            "image_grid_thw",
            "video_grid_thw",
        }
        present = sorted(image_keys & set(inputs))
        if present:
            raise RuntimeContractError(
                f"text-only input unexpectedly contains image tensors: {present}"
            )
        return move_inputs_to_device(dict(inputs), str(self._device))

    def _seed_generators(self, seed: int) -> Any:
        torch = self._torch
        cpu_generator = torch.Generator(device="cpu")
        cpu_generator.manual_seed(seed)
        cuda_generator = None
        active_generator = cpu_generator
        if str(self._device).startswith("cuda"):
            cuda_generator = torch.Generator(device=str(self._device))
            cuda_generator.manual_seed(seed)
            active_generator = cuda_generator
        # Transformers internals are not uniformly generator-local, so global
        # synchronization is retained alongside explicit request generators.
        torch.manual_seed(seed)
        if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.last_seed_metadata = {
            "effective_seed": seed,
            "cpu_generator_initialized": True,
            "cuda_generator_initialized": cuda_generator is not None,
            "global_seed_synchronized": True,
            "cross_backend_token_comparability_claimed": False,
        }
        return active_generator

    def generate(self, request: Mapping[str, Any]) -> GenerationResult:
        inputs = self.prepare_text_only_inputs(request["messages"])
        input_count = count_tokens(inputs["input_ids"])
        generator = self._seed_generators(request["generation_seed"])
        shared = effective_shared_generation_kwargs(self.decoding_config)
        native = {
            key: getattr(self._text_handler, key, None)
            for key in NATIVE_TOKEN_KEYS
        }
        call_kwargs = dict(shared)
        call_kwargs.update(
            {key: value for key, value in native.items() if value is not None}
        )
        call_kwargs["generator"] = generator
        with self._torch.inference_mode():
            generated = self._model.generate(**inputs, **call_kwargs)
        continuation = slice_generated_tokens(generated, inputs["input_ids"])
        generated_count = count_tokens(continuation)
        decoded = self._text_handler.batch_decode(
            continuation,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        raw = str(decoded[0]) if decoded else ""
        max_tokens = int(shared["max_new_tokens"])
        return GenerationResult(
            raw_model_output=raw,
            input_token_count=input_count,
            generated_token_count=generated_count,
            max_new_tokens_reached=generated_count == max_tokens,
            finish_reason=None,
            model_native_eos_token_id=native["eos_token_id"],
            model_native_pad_token_id=native["pad_token_id"],
            effective_generation_kwargs=shared,
        )


def completed_request_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeContractError(
                    f"{path}:{line_number}: corrupt completed output: {exc}"
                ) from exc
            request_id = row.get("request_id") if isinstance(row, dict) else None
            if not isinstance(request_id, str) or not request_id:
                raise RuntimeContractError(
                    f"{path}:{line_number}: missing completed request_id"
                )
            if request_id in seen:
                raise RuntimeContractError(
                    f"duplicate completed request_id: {request_id}"
                )
            seen.add(request_id)
    return seen


def _base_output(
    request: Mapping[str, Any],
    *,
    runtime_config_id: str,
    fingerprint: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    return {
        "request_id": request["request_id"],
        "source_human_review_id": request["source_human_review_id"],
        "backend_key": request["backend_key"],
        "split": request["split"],
        "output_language": request["output_language"],
        "requested_sentiment": request["requested_sentiment"],
        "section_pattern": request["section_pattern"],
        "length_mode": request["length_mode"],
        "generation_seed": request["generation_seed"],
        "prompt_version": request["prompt_version"],
        "decoding_config_id": request["decoding_config_id"],
        "runtime_config_id": runtime_config_id,
        "model_fingerprint": fingerprint,
        "message_bundle_sha256": request["message_bundle_sha256"],
        "started_status": "started",
        "raw_model_output": None,
        "parsed_output": None,
        "output_key_order_valid": None,
        "input_token_count": None,
        "generated_token_count": None,
        "max_new_tokens": max_new_tokens,
        "max_new_tokens_reached": False,
        "finish_reason": None,
        "generation_status": "generation_error",
        "error_type": None,
        "error_message": None,
    }


def process_one_request(
    request: Mapping[str, Any],
    adapter: BackendAdapter,
    *,
    runtime_config: Mapping[str, Any],
    decoding_config: Mapping[str, Any],
) -> dict[str, Any]:
    output = _base_output(
        request,
        runtime_config_id=runtime_config["runtime_config_id"],
        fingerprint=adapter.model_fingerprint,
        max_new_tokens=decoding_config["max_new_tokens"],
    )
    shared = effective_shared_generation_kwargs(decoding_config)
    checkpoint_differences = checkpoint_sampling_differences(
        adapter.definition, shared
    )
    output.update(
        {
            "shared_decoding_values": shared,
            "effective_generation_kwargs": shared,
            "checkpoint_sampling_differences": checkpoint_differences,
            "checkpoint_default_differed": bool(checkpoint_differences),
            "model_native_eos_token_id": None,
            "model_native_pad_token_id": None,
            "seed_metadata": None,
        }
    )
    try:
        result = adapter.generate(request)
        parsed = strict_parse_output(
            result.raw_model_output, request["section_pattern"]
        )
        output.update(
            {
                "raw_model_output": result.raw_model_output,
                "parsed_output": parsed.parsed_output,
                "output_key_order_valid": parsed.output_key_order_valid,
                "input_token_count": result.input_token_count,
                "generated_token_count": result.generated_token_count,
                "max_new_tokens_reached": result.max_new_tokens_reached,
                "finish_reason": result.finish_reason,
                "generation_status": (
                    "max_new_tokens_reached"
                    if result.max_new_tokens_reached
                    else parsed.status
                ),
                "error_type": parsed.error_type,
                "error_message": parsed.error_message,
                "effective_generation_kwargs": result.effective_generation_kwargs,
                "model_native_eos_token_id": result.model_native_eos_token_id,
                "model_native_pad_token_id": result.model_native_pad_token_id,
                "seed_metadata": dict(adapter.last_seed_metadata),
            }
        )
    except Exception as exc:
        output.update(
            {
                "generation_status": "generation_error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        )
    if output["generation_status"] not in ALLOWED_STATUSES:
        raise RuntimeContractError("internal generation status is invalid")
    return output


def deterministic_summary(
    requests: Sequence[Mapping[str, Any]],
    completed_before: set[str],
    output_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "runtime_version": RUNTIME_VERSION,
        "request_count": len(requests),
        "resumed_completed_count": len(
            {request["request_id"] for request in requests} & completed_before
        ),
        "written_record_count": len(output_rows),
        "status_counts": dict(
            sorted(Counter(row["generation_status"] for row in output_rows).items())
        ),
    }


def run_requests(
    requests: Sequence[dict[str, Any]],
    output_path: Path,
    summary_path: Path,
    *,
    definitions: Mapping[str, AdapterDefinition],
    runtime_config: Mapping[str, Any],
    decoding_config: Mapping[str, Any],
    fingerprints: Mapping[str, str],
    adapter_factory: Callable[..., BackendAdapter] = BackendAdapter,
    fingerprints_verified: bool,
) -> dict[str, Any]:
    completed = completed_request_ids(output_path)
    rows_written: list[dict[str, Any]] = []
    current_backend: str | None = None
    adapter: BackendAdapter | None = None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output_path.open("ab") as handle:
            for request in requests:
                if request["request_id"] in completed:
                    continue
                backend = request["backend_key"]
                if backend != current_backend:
                    if adapter is not None:
                        adapter.unload()
                    adapter = adapter_factory(
                        definitions[backend],
                        runtime_config,
                        decoding_config,
                        fingerprints[backend],
                        fingerprints_verified=fingerprints_verified,
                    )
                    current_backend = backend
                row = process_one_request(
                    request,
                    adapter,
                    runtime_config=runtime_config,
                    decoding_config=decoding_config,
                )
                handle.write(compact_json_bytes(row))
                handle.flush()
                os.fsync(handle.fileno())
                rows_written.append(row)
    finally:
        if adapter is not None:
            adapter.unload()
    summary = deterministic_summary(requests, completed, rows_written)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_name(f".{summary_path.name}.tmp")
    temporary.write_bytes(canonical_json_bytes(summary))
    os.replace(temporary, summary_path)
    return summary


def dry_run_validate(
    requests: Sequence[dict[str, Any]],
    definitions: Mapping[str, AdapterDefinition],
    *,
    report_path: Path | None = None,
) -> dict[str, Any]:
    unresolved = sorted(
        {request["backend_key"] for request in requests} - set(definitions)
    )
    if unresolved:
        raise RuntimeContractError(
            f"requests contain unavailable adapters: {unresolved}"
        )
    report = {
        "dry_run": True,
        "request_count": len(requests),
        "backend_keys": sorted({request["backend_key"] for request in requests}),
        "tokenizer_loaded": False,
        "processor_loaded": False,
        "model_loaded": False,
        "cuda_initialized": False,
        "generation_invoked": False,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_bytes(canonical_json_bytes(report))
    return report


def validate_runtime_metadata(
    registry_path: Path,
    runtime_config_path: Path,
    prompt_protocol_path: Path,
    decoding_config_path: Path,
) -> list[dict[str, Any]]:
    runtime = validate_runtime_config(load_json(runtime_config_path))
    protocol = validate_prompt_protocol(load_json(prompt_protocol_path))
    decoding = validate_decoding_config(load_json(decoding_config_path))
    del runtime, protocol
    entries = load_registry(registry_path)
    definitions = resolve_adapter_definitions(entries)
    verify_fingerprint_manifest_checksum()
    fingerprints = load_fingerprints()
    del fingerprints
    results = validate_all_backends(entries)
    failures = [result for result in results if not result.passed]
    if failures:
        raise RuntimeContractError(
            "; ".join(f"{item.backend_key}: {item.detail}" for item in failures)
        )
    transformers = importlib.import_module("transformers")
    rows: list[dict[str, Any]] = []
    shared = effective_shared_generation_kwargs(decoding)
    for result in results:
        definition = definitions[result.backend_key]
        model_class = getattr(
            transformers, definition.model_class_name, None
        )
        if model_class is None:
            raise RuntimeContractError(
                f"{definition.model_class_name} unavailable for {result.backend_key}"
            )
        rows.append(
            {
                "backend_key": result.backend_key,
                "loader_family": definition.loader_family,
                "model_class_name": definition.model_class_name,
                "model_class_available": True,
                "metadata_detail": result.detail,
                "shared_decoding_values": shared,
                "checkpoint_sampling_differences": checkpoint_sampling_differences(
                    definition, shared
                ),
                "model_instantiated": False,
                "cuda_allocated": False,
            }
        )
    return rows


def _environment_errors() -> list[str]:
    return [
        f"{name} must be set to 1"
        for name in (
            "PYTHONDONTWRITEBYTECODE",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
        )
        if os.environ.get(name) != "1"
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--runtime-config", type=Path, default=RUNTIME_CONFIG_PATH)
    parser.add_argument("--prompt-protocol", type=Path, default=PROMPT_PROTOCOL_PATH)
    parser.add_argument("--decoding-config", type=Path, default=DECODING_CONFIG_PATH)
    parser.add_argument("--validate-runtime", action="store_true")
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-report", type=Path)
    parser.add_argument("--verify-fingerprints-this-job", action="store_true")
    args = parser.parse_args(argv)
    errors = _environment_errors()
    if args.validate_runtime:
        if any(
            value is not None
            for value in (
                args.requests,
                args.output,
                args.summary,
                args.dry_run_report,
            )
        ) or args.dry_run:
            errors.append("--validate-runtime cannot be combined with execution options")
    else:
        if args.requests is None:
            errors.append("--requests is required")
        if args.dry_run:
            if args.output is not None or args.summary is not None:
                errors.append("dry-run must not specify generation output or summary")
        elif args.output is None or args.summary is None:
            errors.append("generation requires --output and --summary")
        if not args.dry_run and not args.verify_fingerprints_this_job:
            errors.append(
                "generation requires --verify-fingerprints-this-job"
            )
    if errors:
        for error in errors:
            print(f"[FAIL] {error}")
        return 2
    try:
        if args.validate_runtime:
            rows = validate_runtime_metadata(
                args.registry,
                args.runtime_config,
                args.prompt_protocol,
                args.decoding_config,
            )
            for row in rows:
                print(
                    f"[PASS] {row['backend_key']}: "
                    f"{row['model_class_name']}; {row['metadata_detail']}"
                )
            print("6 backend adapters validated, 0 failed")
            return 0
        runtime = validate_runtime_config(load_json(args.runtime_config))
        protocol = validate_prompt_protocol(load_json(args.prompt_protocol))
        decoding = validate_decoding_config(load_json(args.decoding_config))
        entries = load_registry(args.registry)
        definitions = resolve_adapter_definitions(entries)
        requests = read_requests(
            args.requests,
            prompt_version=protocol["prompt_version"],
            decoding_config_id=decoding["decoding_config_id"],
        )
        if args.dry_run:
            report = dry_run_validate(
                requests, definitions, report_path=args.dry_run_report
            )
            print(f"{report['request_count']} requests dry-run validated, 0 failed")
            return 0
        # Rehash the closure once for the run, never once per request.
        verify_fingerprint_manifest_checksum()
        verify_checkpoint_fingerprints_this_job(args.registry)
        run_requests(
            requests,
            args.output,
            args.summary,
            definitions=definitions,
            runtime_config=runtime,
            decoding_config=decoding,
            fingerprints=load_fingerprints(),
            fingerprints_verified=True,
        )
    except (
        RuntimeContractError,
        RegistryValidationError,
        OSError,
        KeyError,
        TypeError,
    ) as exc:
        print(f"[FAIL] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
