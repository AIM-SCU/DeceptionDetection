#!/usr/bin/env python3
"""Versioned eight-backend MAIDE-UP runtime with Phi-4 and Pangea adapters."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import run_maideup_generation as v1
import run_maideup_generation_v2 as v2
import run_maideup_generation_v3 as v3
import validate_generation_model_registry_v2 as registry_v2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_VERSION = "maideup_multigen_generation_runtime_v4"
RUNTIME_CONFIG_PATH = PROJECT_ROOT / "configs/generation/runtime_config_v4.json"
NATIVE_CHAT_CONFIG_PATH = PROJECT_ROOT / "configs/generation/backend_native_chat_v2.json"
REGISTRY_PATH = PROJECT_ROOT / "configs/generation/model_registry_v2.yaml"
PROMPT_PROTOCOL_PATH = v1.PROMPT_PROTOCOL_PATH
DECODING_CONFIG_PATH = v1.DECODING_CONFIG_PATH
BACKEND_KEYS = registry_v2.FINAL_BACKEND_KEYS
NEW_BACKENDS = registry_v2.NEW_BACKEND_KEYS
CONTEXT_LIMITS = {"phi_4": 16384, "pangea_7b": 32768}
IMAGE_TOKEN_IDS = {"pangea_7b": 151646}
EXPECTED_RUNTIME_CONFIG = {
    **v3.EXPECTED_RUNTIME_CONFIG,
    "runtime_config_id": "maideup_multigen_runtime_v4",
    "backend_native_chat_controls_version": "maideup_backend_native_chat_v2",
    "backend_runtime_overrides": {
        "phi_4": {
            "dtype": "bfloat16",
            "handler_family": "tokenizer_direct",
            "model_class": "AutoModelForCausalLM",
        },
        "pangea_7b": {
            "dtype": "float16",
            "handler_family": "processor_text_only",
            "model_class": "LlavaNextForConditionalGeneration",
        },
    },
}
EXPECTED_NATIVE_CHAT_CONFIG = {
    **v3.EXPECTED_NATIVE_CHAT_CONFIG,
    "backend_native_chat_config_id": "maideup_backend_native_chat_v2",
    "phi_4": {
        "template_interface": "tokenizer.apply_chat_template",
        "native_direct_tokenization": True,
        "add_generation_prompt": True,
        "semantic_messages_unchanged": True,
        "text_only": True,
        "model_native_eos_token_ids": [100257, 100265],
        "model_native_pad_token_id": 100349,
    },
    "pangea_7b": {
        "template_interface": "processor.tokenizer.apply_chat_template",
        "processor_call": "processor(text=rendered,images=None,return_tensors=pt)",
        "text_only": True,
        "semantic_messages_unchanged": True,
        "forbid_dummy_image": True,
        "no_image_inputs_required": True,
        "embedding_resize_required": True,
        "runtime_dtype": "float16",
        "model_class": "LlavaNextForConditionalGeneration",
        "image_token_id": 151646,
        "model_native_eos_token_ids": [151645],
        "model_native_pad_token_id": 151643,
    },
}

RuntimeContractError = v1.RuntimeContractError
AdapterDefinition = v1.AdapterDefinition
GenerationResult = v1.GenerationResult
load_json = v1.load_json
canonical_json_bytes = v1.canonical_json_bytes
compact_json_bytes = v1.compact_json_bytes
effective_shared_generation_kwargs = v1.effective_shared_generation_kwargs
slice_generated_tokens = v1.slice_generated_tokens
count_tokens = v1.count_tokens
move_inputs_to_device = v1.move_inputs_to_device
strict_parse_output = v1.strict_parse_output
continuation_token_metadata = v3.continuation_token_metadata


def validate_runtime_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or dict(config) != EXPECTED_RUNTIME_CONFIG:
        raise RuntimeContractError("runtime configuration differs from frozen runtime_config_v4")
    if set(config) & set(v1.SHARED_DECODING_KEYS):
        raise RuntimeContractError("runtime v4 contains shared decoding fields")
    if config["trust_remote_code"] is not False or config["local_files_only"] is not True:
        raise RuntimeContractError("runtime v4 must remain offline with trust_remote_code=false")
    return copy.deepcopy(dict(config))


def validate_native_chat_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or dict(config) != EXPECTED_NATIVE_CHAT_CONFIG:
        raise RuntimeContractError("backend-native chat v2 configuration differs")
    if any(
        isinstance(value, Mapping) and set(value) & set(v1.SHARED_DECODING_KEYS)
        for value in config.values()
    ):
        raise RuntimeContractError("native-chat configuration contains shared decoding fields")
    return copy.deepcopy(dict(config))


def resolve_adapter_definitions(
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, AdapterDefinition]:
    if tuple(entry.get("backend_key") for entry in entries) != BACKEND_KEYS:
        raise RuntimeContractError("registry order or backend set differs from v4 contract")
    legacy = v1.resolve_adapter_definitions(entries[: len(v1.BACKEND_KEYS)])
    definitions = dict(legacy)
    for entry in entries[len(v1.BACKEND_KEYS) :]:
        key = str(entry["backend_key"])
        definitions[key] = AdapterDefinition(
            backend_key=key,
            loader_family=str(entry["loader_family"]),
            model_class_name=str(entry["model_class"]),
            text_input_path=str(entry["handler_family"]),
            local_path="" if entry["local_path"] is None else str(entry["local_path"]),
            expected_architecture=str(entry["expected_architecture"]),
        )
    return definitions


def validate_request(
    request: Any, *, prompt_version: str, decoding_config_id: str
) -> dict[str, Any]:
    if not isinstance(request, dict) or request.get("backend_key") not in BACKEND_KEYS:
        raise RuntimeContractError("unapproved v4 backend_key")
    proxy = copy.deepcopy(request)
    if proxy["backend_key"] in NEW_BACKENDS:
        proxy["backend_key"] = "llama31_8b_instruct"
    v1.validate_request(
        proxy,
        prompt_version=prompt_version,
        decoding_config_id=decoding_config_id,
    )
    return request


def read_requests(
    path: Path, *, prompt_version: str, decoding_config_id: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = validate_request(
                    json.loads(line),
                    prompt_version=prompt_version,
                    decoding_config_id=decoding_config_id,
                )
            except (json.JSONDecodeError, RuntimeContractError) as exc:
                raise RuntimeContractError(f"{path}:{line_number}: {exc}") from exc
            if row["request_id"] in seen:
                raise RuntimeContractError(f"duplicate request_id: {row['request_id']}")
            seen.add(row["request_id"])
            rows.append(row)
    return rows


def _mapping_with_input_ids(value: Any, backend: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or "input_ids" not in value:
        raise RuntimeContractError(f"{backend}: text-only inputs lack input_ids")
    return dict(value)


def _first_token_row(value: Any) -> list[int]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list):
        raise RuntimeContractError("input token IDs are unavailable")
    return [int(item) for item in value]


def _image_input_keys(inputs: Mapping[str, Any]) -> list[str]:
    return sorted(
        key
        for key in inputs
        if "image" in key.casefold() or "pixel" in key.casefold()
    )


def render_phi_inputs(
    tokenizer: Any, messages: Sequence[Mapping[str, str]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    before = copy.deepcopy(list(messages))
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    if list(messages) != before:
        raise RuntimeContractError("phi_4: semantic messages were mutated")
    return _mapping_with_input_ids(inputs, "phi_4"), {
        "template_interface": "tokenizer.apply_chat_template",
        "native_direct_tokenization": True,
        "add_generation_prompt": True,
        "semantic_messages_unchanged": True,
        "text_only": True,
        "native_eos_token_ids": [100257, 100265],
        "native_pad_token_id": 100349,
    }


def render_pangea_inputs(
    processor: Any, messages: Sequence[Mapping[str, str]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    before = copy.deepcopy(list(messages))
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None or not callable(getattr(tokenizer, "apply_chat_template", None)):
        raise RuntimeContractError("pangea_7b: processor tokenizer/chat template unavailable")
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if not isinstance(rendered, str) or not rendered:
        raise RuntimeContractError("pangea_7b: native template returned no text")
    if "<image>" in rendered:
        raise RuntimeContractError("pangea_7b: rendered prompt contains prohibited image token")
    inputs = _mapping_with_input_ids(
        processor(text=rendered, images=None, return_tensors="pt"), "pangea_7b"
    )
    image_keys = _image_input_keys(inputs)
    if image_keys:
        raise RuntimeContractError(f"pangea_7b: text-only inputs contain image tensors: {image_keys}")
    if IMAGE_TOKEN_IDS["pangea_7b"] in _first_token_row(inputs["input_ids"]):
        raise RuntimeContractError("pangea_7b: input IDs contain prohibited image token")
    if list(messages) != before:
        raise RuntimeContractError("pangea_7b: semantic messages were mutated")
    return inputs, {
        "template_interface": "processor.tokenizer.apply_chat_template",
        "processor_images": None,
        "semantic_messages_unchanged": True,
        "text_only": True,
        "no_image_token": True,
        "no_image_input_tensors": True,
        "rendered_prompt_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "native_eos_token_ids": [151645],
        "native_pad_token_id": 151643,
    }


def enforce_context_limit(backend: str, input_tokens: int, max_new_tokens: int) -> None:
    limit = CONTEXT_LIMITS.get(backend)
    if limit is not None and input_tokens + max_new_tokens > limit:
        raise RuntimeContractError(
            f"{backend}: context overflow: {input_tokens} + {max_new_tokens} > {limit}"
        )


def _embedding_shape(model: Any) -> list[int] | None:
    getter = getattr(model, "get_input_embeddings", None)
    if not callable(getter):
        return None
    weight = getattr(getter(), "weight", None)
    shape = getattr(weight, "shape", None)
    return None if shape is None else [int(value) for value in shape]


class BackendAdapterV4(v3.BackendAdapterV3):
    """Runtime-v3 behavior plus the two reviewed architecture-specific branches."""

    def __init__(
        self,
        definition: AdapterDefinition,
        runtime_config: Mapping[str, Any],
        decoding_config: Mapping[str, Any],
        model_fingerprint: str,
        *,
        native_chat_config: Mapping[str, Any] | None = None,
        dependency_loader: Callable[[str], Any] = importlib.import_module,
        fingerprints_verified: bool = False,
    ) -> None:
        validated_runtime = validate_runtime_config(runtime_config)
        super().__init__(
            definition,
            v3.EXPECTED_RUNTIME_CONFIG,
            decoding_config,
            model_fingerprint,
            native_chat_config=v3.EXPECTED_NATIVE_CHAT_CONFIG,
            dependency_loader=dependency_loader,
            fingerprints_verified=fingerprints_verified,
        )
        self.runtime_config = validated_runtime
        self.native_chat_config = validate_native_chat_config(
            native_chat_config if native_chat_config is not None else load_json(NATIVE_CHAT_CONFIG_PATH)
        )

    def load(self) -> None:
        if self.definition.backend_key not in NEW_BACKENDS:
            super().load()
            return
        if self._load_blocker is not None:
            raise RuntimeContractError(self._load_blocker)
        if self.is_loaded:
            return
        if self._load_attempted:
            raise RuntimeContractError("prior model-load attempt failed; automatic retry is prohibited")
        self._load_attempted = True
        if not self.fingerprints_verified:
            raise RuntimeContractError("model loading requires same-job fingerprint verification")
        if not self.definition.local_path:
            raise RuntimeContractError(f"{self.definition.backend_key}: local snapshot path unresolved")
        transformers = self.dependency_loader("transformers")
        torch = self.dependency_loader("torch")
        common = {
            "local_files_only": True,
            "trust_remote_code": False,
        }
        backend = self.definition.backend_key
        if backend == "phi_4":
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.definition.local_path, **common
            )
            handler = tokenizer
        else:
            handler = transformers.AutoProcessor.from_pretrained(
                self.definition.local_path, **common
            )
            tokenizer = getattr(handler, "tokenizer", None)
            if tokenizer is None:
                raise RuntimeContractError("pangea_7b: processor lacks tokenizer")
        model_class = getattr(transformers, self.definition.model_class_name, None)
        if model_class is None:
            raise RuntimeContractError(f"{self.definition.model_class_name} is unavailable")
        override = self.runtime_config["backend_runtime_overrides"][backend]
        dtype = getattr(torch, override["dtype"], None)
        if dtype is None:
            raise RuntimeContractError(f"{backend}: configured dtype is unavailable")
        loaded = model_class.from_pretrained(
            self.definition.local_path,
            dtype=dtype,
            local_files_only=True,
            trust_remote_code=False,
            low_cpu_mem_usage=self.runtime_config["low_cpu_mem_usage"],
            output_loading_info=True,
        )
        model, loading_info = loaded if isinstance(loaded, tuple) and len(loaded) == 2 else (loaded, None)
        resize_diagnostics: dict[str, Any] = {}
        if backend == "pangea_7b":
            before = _embedding_shape(model)
            model.resize_token_embeddings(len(tokenizer))
            after = _embedding_shape(model)
            resize_diagnostics = {
                "embedding_resize_required": True,
                "embedding_resize_performed": True,
                "tokenizer_length": len(tokenizer),
                "input_embedding_shape_before": before,
                "input_embedding_shape_after": after,
            }
        device = torch.device(self.runtime_config["device"])
        model.to(device)
        model.eval()
        self._torch = torch
        self._transformers = transformers
        self._tokenizer = tokenizer
        self._text_handler = handler
        self._model = model
        self._device = device
        self.loading_diagnostics = {
            "backend_key": backend,
            "model_loaded": True,
            "configured_dtype": override["dtype"],
            "model_class": self.definition.model_class_name,
            **v2.summarize_loading_info(loading_info),
            **resize_diagnostics,
            "native_chat_configuration": copy.deepcopy(self.native_chat_config[backend]),
        }
        if self.loading_diagnostics.get("missing_text_model_key_count", 0):
            self._load_blocker = f"{backend}: required text-model keys are missing; backend is blocked"
            raise RuntimeContractError(self._load_blocker)

    def prepare_text_only_inputs(
        self, messages: Sequence[Mapping[str, str]]
    ) -> dict[str, Any]:
        if not self.is_loaded:
            self.load()
        backend = self.definition.backend_key
        if backend == "phi_4":
            inputs, metadata = render_phi_inputs(self._tokenizer, messages)
        elif backend == "pangea_7b":
            inputs, metadata = render_pangea_inputs(self._text_handler, messages)
        else:
            return super().prepare_text_only_inputs(messages)
        self.last_native_chat_metadata = metadata
        return move_inputs_to_device(inputs, str(self._device))

    def generate(
        self,
        request: Mapping[str, Any],
        *,
        generation_overrides: Mapping[str, Any] | None = None,
    ) -> GenerationResult:
        backend = self.definition.backend_key
        if backend not in NEW_BACKENDS:
            return super().generate(request, generation_overrides=generation_overrides)
        v2.reject_generation_overrides(generation_overrides)
        inputs = self.prepare_text_only_inputs(request["messages"])
        input_count = count_tokens(inputs["input_ids"])
        shared = effective_shared_generation_kwargs(self.decoding_config)
        enforce_context_limit(backend, input_count, int(shared["max_new_tokens"]))
        native = self.native_chat_config[backend]
        eos_ids = list(native["model_native_eos_token_ids"])
        pad_id = int(native["model_native_pad_token_id"])
        call_kwargs = {
            **shared,
            "eos_token_id": eos_ids,
            "pad_token_id": pad_id,
        }
        with v2.seeded_rng_scope(
            self._torch, self._device, request["generation_seed"]
        ) as seed_metadata:
            self.last_seed_metadata = {
                **seed_metadata,
                "torch_version": str(self._torch.__version__),
                "transformers_version": str(self._transformers.__version__),
            }
            with self._torch.inference_mode():
                generated = self._model.generate(**inputs, **call_kwargs)
        continuation = slice_generated_tokens(generated, inputs["input_ids"])
        token_metadata = continuation_token_metadata(
            continuation, pad_token_id=pad_id, eos_token_ids=eos_ids
        )
        self.last_generation_token_metadata = token_metadata
        decoded = self._tokenizer.batch_decode(
            [token_metadata["effective_generated_token_ids"]],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        raw = str(decoded[0]) if decoded else ""
        generated_count = token_metadata["effective_generated_token_count"]
        return GenerationResult(
            raw_model_output=raw,
            input_token_count=input_count,
            generated_token_count=generated_count,
            max_new_tokens_reached=(
                generated_count == int(shared["max_new_tokens"])
                and not token_metadata["native_eos_token_positions"]
            ),
            finish_reason="native_eos" if token_metadata["native_eos_token_positions"] else None,
            model_native_eos_token_id=eos_ids,
            model_native_pad_token_id=pad_id,
            effective_generation_kwargs=shared,
        )


def process_one_request(
    request: Mapping[str, Any],
    adapter: BackendAdapterV4,
    *,
    runtime_config: Mapping[str, Any],
    decoding_config: Mapping[str, Any],
) -> dict[str, Any]:
    return v3.process_one_request(
        request,
        adapter,
        runtime_config=runtime_config,
        decoding_config=decoding_config,
    )


def run_requests(
    requests: Sequence[dict[str, Any]],
    output_path: Path,
    summary_path: Path,
    *,
    definitions: Mapping[str, AdapterDefinition],
    runtime_config: Mapping[str, Any],
    decoding_config: Mapping[str, Any],
    fingerprints: Mapping[str, str],
    native_chat_config: Mapping[str, Any],
    fingerprints_verified: bool,
) -> dict[str, Any]:
    """Retain runtime-v3's fsync-per-row append/resume and provenance behavior."""
    summary = v3.run_requests(
        requests,
        output_path,
        summary_path,
        definitions=definitions,
        runtime_config=runtime_config,
        decoding_config=decoding_config,
        fingerprints=fingerprints,
        native_chat_config=native_chat_config,
        adapter_factory=BackendAdapterV4,
        fingerprints_verified=fingerprints_verified,
    )
    summary["runtime_version"] = RUNTIME_VERSION
    temporary = summary_path.with_name(f".{summary_path.name}.v4.tmp")
    temporary.write_bytes(canonical_json_bytes(summary))
    os.replace(temporary, summary_path)
    return summary


def dry_run_validate(
    requests: Sequence[Mapping[str, Any]], definitions: Mapping[str, AdapterDefinition]
) -> dict[str, Any]:
    if not requests:
        raise RuntimeContractError("v4 dry-run requires at least one request")
    observed = {str(row["backend_key"]) for row in requests}
    if not observed <= set(NEW_BACKENDS):
        raise RuntimeContractError("v4 addendum dry-run accepts only Phi/Pangea requests")
    unresolved = sorted(observed - set(definitions))
    if unresolved:
        raise RuntimeContractError(f"requests contain unavailable adapters: {unresolved}")
    return {
        "dry_run": True,
        "runtime_version": RUNTIME_VERSION,
        "request_count": len(requests),
        "backend_keys": sorted(observed),
        "model_loaded": False,
        "tokenizer_loaded": False,
        "processor_loaded": False,
        "cuda_initialized": False,
        "generation_invoked": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--runtime-config", type=Path, default=RUNTIME_CONFIG_PATH)
    parser.add_argument("--native-chat-config", type=Path, default=NATIVE_CHAT_CONFIG_PATH)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", required=True)
    args = parser.parse_args(argv)
    for name in ("PYTHONDONTWRITEBYTECODE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(name) != "1":
            print(f"[FAIL] {name} must be set to 1")
            return 2
    try:
        validate_runtime_config(load_json(args.runtime_config))
        validate_native_chat_config(load_json(args.native_chat_config))
        entries = registry_v2.load_registry(args.registry)
        definitions = resolve_adapter_definitions(entries)
        protocol = v1.validate_prompt_protocol(load_json(PROMPT_PROTOCOL_PATH))
        decoding = v1.validate_decoding_config(load_json(DECODING_CONFIG_PATH))
        requests = read_requests(
            args.requests,
            prompt_version=protocol["prompt_version"],
            decoding_config_id=decoding["decoding_config_id"],
        )
        report = dry_run_validate(requests, definitions)
    except (OSError, KeyError, TypeError, RuntimeContractError, registry_v2.RegistryV2ValidationError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(f"{report['request_count']} v4 addendum requests validated; no model loaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
