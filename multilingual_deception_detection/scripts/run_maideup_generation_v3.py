#!/usr/bin/env python3
"""Two-backend MAIDE-UP runtime with native Qwen/Gemma chat termination controls."""

from __future__ import annotations

import argparse
import copy
import importlib
import os
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import run_maideup_generation as v1
import run_maideup_generation_v2 as v2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_VERSION = "maideup_multigen_generation_runtime_v3"
RUNTIME_CONFIG_PATH = PROJECT_ROOT / "configs/generation/runtime_config_v3.json"
NATIVE_CHAT_CONFIG_PATH = (
    PROJECT_ROOT / "configs/generation/backend_native_chat_v1.json"
)
REGISTRY_PATH = v1.REGISTRY_PATH
PROMPT_PROTOCOL_PATH = v1.PROMPT_PROTOCOL_PATH
DECODING_CONFIG_PATH = v1.DECODING_CONFIG_PATH
SEED_CONTROL_MODE = v2.SEED_CONTROL_MODE
BLOCKED_BACKENDS = ("gemma3_12b", "qwen35_9b")
KNOWN_BACKENDS = (
    "aya_expanse_8b",
    "command_r7b",
    "gemma3_12b",
    "llama31_8b_instruct",
    "ministral_8b",
    "qwen35_9b",
)
EXPECTED_RUNTIME_CONFIG = {
    **v2.EXPECTED_RUNTIME_CONFIG,
    "runtime_config_id": "maideup_multigen_runtime_v3",
    "backend_native_chat_controls_version": "maideup_backend_native_chat_v1",
}
EXPECTED_NATIVE_CHAT_CONFIG = {
    "backend_native_chat_config_id": "maideup_backend_native_chat_v1",
    "qwen35_9b": {
        "template_interface": "tokenizer.apply_chat_template",
        "enable_thinking": False,
        "chat_template_mode": "direct_response",
        "text_only": True,
        "semantic_messages_unchanged": True,
    },
    "gemma3_12b": {
        "template_interface": "processor.apply_chat_template",
        "text_only": True,
        "model_native_eos_token_ids": [1, 106],
        "model_native_pad_token_id": 0,
    },
    "other_backends": {"unchanged_from_runtime_v2": True},
}

RuntimeContractError = v1.RuntimeContractError
AdapterDefinition = v1.AdapterDefinition
GenerationResult = v1.GenerationResult
load_json = v1.load_json
load_registry = v1.load_registry
canonical_json_bytes = v1.canonical_json_bytes
compact_json_bytes = v1.compact_json_bytes
read_requests = v1.read_requests
resolve_adapter_definitions = v1.resolve_adapter_definitions
validate_prompt_protocol = v1.validate_prompt_protocol
validate_decoding_config = v1.validate_decoding_config
effective_shared_generation_kwargs = v1.effective_shared_generation_kwargs
load_fingerprints = v1.load_fingerprints
verify_fingerprint_manifest_checksum = v1.verify_fingerprint_manifest_checksum
verify_checkpoint_fingerprints_this_job = v1.verify_checkpoint_fingerprints_this_job
completed_request_ids = v1.completed_request_ids
slice_generated_tokens = v1.slice_generated_tokens
count_tokens = v1.count_tokens
move_inputs_to_device = v1.move_inputs_to_device


def validate_runtime_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or dict(config) != EXPECTED_RUNTIME_CONFIG:
        raise RuntimeContractError(
            "runtime configuration differs from frozen runtime_config_v3"
        )
    if set(config) & set(v1.SHARED_DECODING_KEYS):
        raise RuntimeContractError(
            "runtime configuration contains frozen shared sampling fields"
        )
    if config["seed_control_mode"] != SEED_CONTROL_MODE:
        raise RuntimeContractError("runtime v3 seed control differs from runtime v2")
    if config["pass_explicit_generator_to_generate"] is not False:
        raise RuntimeContractError("runtime v3 prohibits explicit generator passing")
    return dict(config)


def validate_native_chat_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or dict(config) != EXPECTED_NATIVE_CHAT_CONFIG:
        raise RuntimeContractError("backend-native chat configuration differs")
    prohibited = set(v1.SHARED_DECODING_KEYS)
    if any(
        isinstance(value, Mapping) and set(value) & prohibited
        for value in config.values()
    ):
        raise RuntimeContractError(
            "backend-native chat configuration contains shared decoding fields"
        )
    return copy.deepcopy(dict(config))


def native_chat_entry_for_backend(
    config: Mapping[str, Any], backend_key: str
) -> dict[str, Any]:
    """Resolve the frozen native-chat entry without accepting malformed IDs."""
    if backend_key not in KNOWN_BACKENDS:
        raise RuntimeContractError(
            f"unknown or malformed backend ID for native-chat lookup: {backend_key!r}"
        )
    entry_key = (
        backend_key if backend_key in {"gemma3_12b", "qwen35_9b"}
        else "other_backends"
    )
    entry = config.get(entry_key)
    if not isinstance(entry, Mapping):
        raise RuntimeContractError(
            f"native-chat configuration lacks required entry: {entry_key}"
        )
    return copy.deepcopy(dict(entry))


def _template_source(handler: Any) -> str:
    template = getattr(handler, "chat_template", None)
    if isinstance(template, str):
        return template
    getter = getattr(handler, "get_chat_template", None)
    if callable(getter):
        value = getter()
        if isinstance(value, str):
            return value
    raise RuntimeContractError("native chat template source is unavailable")


def render_qwen_direct_response(
    tokenizer: Any, messages: Sequence[Mapping[str, str]]
) -> tuple[str, dict[str, Any]]:
    source = _template_source(tokenizer)
    if "enable_thinking" not in source:
        raise RuntimeContractError(
            "qwen35_9b: local template does not support enable_thinking"
        )
    before = copy.deepcopy(list(messages))
    default = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    direct = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if list(messages) != before:
        raise RuntimeContractError("qwen35_9b: semantic messages were mutated")
    if not isinstance(default, str) or not isinstance(direct, str):
        raise RuntimeContractError("qwen35_9b: native template did not render text")
    if default == direct:
        raise RuntimeContractError(
            "qwen35_9b: enable_thinking=false did not alter native formatting"
        )
    expected_default = "<|im_start|>assistant\n<think>\n"
    expected_direct = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if not default.endswith(expected_default) or not direct.endswith(expected_direct):
        raise RuntimeContractError(
            "qwen35_9b: local direct-response template suffix is unexpected"
        )
    if default[: -len(expected_default)] != direct[: -len(expected_direct)]:
        raise RuntimeContractError(
            "qwen35_9b: native thinking control altered semantic prompt text"
        )
    if "/no_think" in direct:
        raise RuntimeContractError("qwen35_9b: prohibited /no_think injection")
    return direct, {
        "template_interface": "tokenizer.apply_chat_template",
        "chat_template_mode": "direct_response",
        "enable_thinking": False,
        "semantic_messages_unchanged": True,
        "native_control_formatting_only": True,
        "text_only": True,
    }


def render_gemma_processor_inputs(
    processor: Any,
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    before = copy.deepcopy(list(messages))
    processor_messages = [
        {
            "role": str(message["role"]),
            "content": [{"type": "text", "text": str(message["content"])}],
        }
        for message in messages
    ]
    tokenizer_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    processor_text = processor.apply_chat_template(
        processor_messages, tokenize=False, add_generation_prompt=True
    )
    if tokenizer_text != processor_text:
        raise RuntimeContractError(
            "gemma3_12b: processor and tokenizer native renderings differ"
        )
    inputs = processor.apply_chat_template(
        processor_messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    )
    if not isinstance(inputs, Mapping) or "input_ids" not in inputs:
        raise RuntimeContractError(
            "gemma3_12b: processor text-only rendering lacks input_ids"
        )
    if list(messages) != before:
        raise RuntimeContractError("gemma3_12b: semantic messages were mutated")
    return dict(inputs), {
        "template_interface": "processor.apply_chat_template",
        "processor_tokenizer_rendering_equal": True,
        "semantic_messages_unchanged": True,
        "text_only": True,
        "native_eos_token_ids": [1, 106],
        "native_pad_token_id": 0,
    }


def build_generation_call_kwargs(
    decoding_config: Mapping[str, Any],
    backend_key: str,
    text_handler: Any,
    native_chat_config: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    v2.reject_generation_overrides(overrides)
    call_kwargs = dict(effective_shared_generation_kwargs(decoding_config))
    if backend_key == "gemma3_12b":
        gemma = native_chat_config["gemma3_12b"]
        call_kwargs["eos_token_id"] = list(gemma["model_native_eos_token_ids"])
        call_kwargs["pad_token_id"] = gemma["model_native_pad_token_id"]
    else:
        for key in v1.NATIVE_TOKEN_KEYS:
            value = getattr(text_handler, key, None)
            if value is not None:
                call_kwargs[key] = value
    if set(call_kwargs) & {"generator", "seed"}:
        raise RuntimeContractError("runtime v3 generated prohibited seed kwargs")
    return call_kwargs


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
        raise RuntimeContractError("generated continuation token IDs are unavailable")
    return [int(item) for item in value]


def continuation_token_metadata(
    continuation: Any, *, pad_token_id: int | None, eos_token_ids: Sequence[int]
) -> dict[str, Any]:
    raw_ids = _first_token_row(continuation)
    effective_ids = list(raw_ids)
    if pad_token_id is not None:
        while effective_ids and effective_ids[-1] == pad_token_id:
            effective_ids.pop()
    eos_positions = [
        index
        for index, token_id in enumerate(effective_ids)
        if token_id in set(eos_token_ids)
    ]
    return {
        "raw_continuation_width": len(raw_ids),
        "effective_generated_token_ids": effective_ids,
        "effective_generated_token_count": len(effective_ids),
        "trailing_pad_token_count": len(raw_ids) - len(effective_ids),
        "native_eos_token_positions": eos_positions,
        "final_32_generated_token_ids": effective_ids[-32:],
    }


class BackendAdapterV3(v2.BackendAdapterV2):
    """V2 adapter with native Qwen direct mode and Gemma processor/EOS controls."""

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
            v2.EXPECTED_RUNTIME_CONFIG,
            decoding_config,
            model_fingerprint,
            dependency_loader=dependency_loader,
            fingerprints_verified=fingerprints_verified,
        )
        self.runtime_config = validated_runtime
        self.native_chat_config = validate_native_chat_config(
            native_chat_config
            if native_chat_config is not None
            else load_json(NATIVE_CHAT_CONFIG_PATH)
        )
        self._tokenizer: Any = None
        self.last_native_chat_metadata: dict[str, Any] = {}
        self.last_generation_token_metadata: dict[str, Any] = {}

    def load(self) -> None:
        super().load()
        self._tokenizer = self._text_handler
        if self.definition.backend_key == "gemma3_12b":
            processor = self._transformers.AutoProcessor.from_pretrained(
                self.definition.local_path,
                local_files_only=self.runtime_config["local_files_only"],
                trust_remote_code=self.runtime_config["trust_remote_code"],
            )
            if not callable(getattr(processor, "apply_chat_template", None)):
                raise RuntimeContractError(
                    "gemma3_12b: processor chat template unavailable"
                )
            self._text_handler = processor
        self.loading_diagnostics["native_chat_configuration"] = (
            native_chat_entry_for_backend(
                self.native_chat_config, self.definition.backend_key
            )
        )

    def unload(self) -> bool:
        self._tokenizer = None
        return super().unload()

    def prepare_text_only_inputs(
        self, messages: Sequence[Mapping[str, str]]
    ) -> dict[str, Any]:
        if not self.is_loaded:
            self.load()
        if self.definition.backend_key == "qwen35_9b":
            text, metadata = render_qwen_direct_response(self._tokenizer, messages)
            inputs = self._tokenizer(text, return_tensors="pt")
        elif self.definition.backend_key == "gemma3_12b":
            inputs, metadata = render_gemma_processor_inputs(
                self._text_handler, self._tokenizer, messages
            )
        else:
            return super().prepare_text_only_inputs(messages)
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
        self.last_native_chat_metadata = metadata
        return move_inputs_to_device(dict(inputs), str(self._device))

    def generate(
        self,
        request: Mapping[str, Any],
        *,
        generation_overrides: Mapping[str, Any] | None = None,
    ) -> GenerationResult:
        inputs = self.prepare_text_only_inputs(request["messages"])
        input_count = count_tokens(inputs["input_ids"])
        shared = effective_shared_generation_kwargs(self.decoding_config)
        call_kwargs = build_generation_call_kwargs(
            self.decoding_config,
            self.definition.backend_key,
            self._tokenizer,
            self.native_chat_config,
            generation_overrides,
        )
        eos_value = call_kwargs.get("eos_token_id")
        eos_ids = (
            [int(item) for item in eos_value]
            if isinstance(eos_value, (list, tuple))
            else ([] if eos_value is None else [int(eos_value)])
        )
        pad_id = call_kwargs.get("pad_token_id")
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
            continuation,
            pad_token_id=None if pad_id is None else int(pad_id),
            eos_token_ids=eos_ids,
        )
        self.last_generation_token_metadata = token_metadata
        effective_ids = token_metadata["effective_generated_token_ids"]
        decoder = self._tokenizer
        decoded = decoder.batch_decode(
            [effective_ids],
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
            finish_reason=(
                "native_eos"
                if token_metadata["native_eos_token_positions"]
                else None
            ),
            model_native_eos_token_id=eos_ids,
            model_native_pad_token_id=pad_id,
            effective_generation_kwargs=shared,
        )


def process_one_request(
    request: Mapping[str, Any],
    adapter: BackendAdapterV3,
    *,
    runtime_config: Mapping[str, Any],
    decoding_config: Mapping[str, Any],
) -> dict[str, Any]:
    row = v2.process_one_request(
        request,
        adapter,
        runtime_config=runtime_config,
        decoding_config=decoding_config,
    )
    row.update(
        {
            "backend_native_chat_config_id": (
                adapter.native_chat_config["backend_native_chat_config_id"]
            ),
            "native_chat_metadata": copy.deepcopy(
                adapter.last_native_chat_metadata
            ),
            "generation_token_metadata": {
                key: copy.deepcopy(value)
                for key, value in adapter.last_generation_token_metadata.items()
                if key != "effective_generated_token_ids"
            },
        }
    )
    return row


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
    adapter_factory: Callable[..., BackendAdapterV3] = BackendAdapterV3,
    fingerprints_verified: bool,
) -> dict[str, Any]:
    completed = completed_request_ids(output_path)
    rows_written: list[dict[str, Any]] = []
    loading_diagnostics: dict[str, Any] = {}
    current_backend: str | None = None
    adapter: BackendAdapterV3 | None = None
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def capture_and_unload() -> None:
        nonlocal adapter
        if adapter is not None:
            loading_diagnostics[adapter.definition.backend_key] = dict(
                adapter.loading_diagnostics
            )
            adapter.unload()

    try:
        with output_path.open("ab") as handle:
            for request in requests:
                if request["request_id"] in completed:
                    continue
                backend = request["backend_key"]
                if backend != current_backend:
                    capture_and_unload()
                    adapter = adapter_factory(
                        definitions[backend],
                        runtime_config,
                        decoding_config,
                        fingerprints[backend],
                        native_chat_config=native_chat_config,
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
        capture_and_unload()
    summary = {
        "runtime_version": RUNTIME_VERSION,
        "request_count": len(requests),
        "resumed_completed_count": len(
            {request["request_id"] for request in requests} & completed
        ),
        "written_record_count": len(rows_written),
        "status_counts": dict(
            sorted(Counter(row["generation_status"] for row in rows_written).items())
        ),
        "backend_loading_diagnostics": {
            key: loading_diagnostics[key] for key in sorted(loading_diagnostics)
        },
    }
    temporary = summary_path.with_name(f".{summary_path.name}.tmp")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_bytes(canonical_json_bytes(summary))
    os.replace(temporary, summary_path)
    return summary


def dry_run_validate(
    requests: Sequence[dict[str, Any]],
    definitions: Mapping[str, AdapterDefinition],
) -> dict[str, Any]:
    if len(requests) != 10:
        raise RuntimeContractError(
            f"runtime-v3 blocked-backend smoke requires 10 requests, got {len(requests)}"
        )
    counts = Counter(request["backend_key"] for request in requests)
    if counts != Counter({"gemma3_12b": 5, "qwen35_9b": 5}):
        raise RuntimeContractError(
            "runtime-v3 requests must contain five Gemma and five Qwen rows"
        )
    observed = []
    for request in requests:
        if not observed or observed[-1] != request["backend_key"]:
            observed.append(request["backend_key"])
    if tuple(observed) != BLOCKED_BACKENDS:
        raise RuntimeContractError("runtime-v3 backend order differs")
    unresolved = sorted(set(counts) - set(definitions))
    if unresolved:
        raise RuntimeContractError(f"requests contain unavailable adapters: {unresolved}")
    return {
        "dry_run": True,
        "runtime_version": RUNTIME_VERSION,
        "runtime_config_id": EXPECTED_RUNTIME_CONFIG["runtime_config_id"],
        "backend_native_chat_config_id": (
            EXPECTED_NATIVE_CHAT_CONFIG["backend_native_chat_config_id"]
        ),
        "seed_control_mode": SEED_CONTROL_MODE,
        "explicit_generator_passed": False,
        "request_count": 10,
        "backend_keys": list(BLOCKED_BACKENDS),
        "model_loaded": False,
        "cuda_initialized": False,
        "generation_invoked": False,
    }


def validate_runtime_metadata(
    registry_path: Path,
    runtime_config_path: Path,
    native_chat_config_path: Path,
    prompt_protocol_path: Path,
    decoding_config_path: Path,
) -> list[dict[str, Any]]:
    validate_runtime_config(load_json(runtime_config_path))
    native = validate_native_chat_config(load_json(native_chat_config_path))
    validate_prompt_protocol(load_json(prompt_protocol_path))
    decoding = validate_decoding_config(load_json(decoding_config_path))
    entries = load_registry(registry_path)
    definitions = resolve_adapter_definitions(entries)
    verify_fingerprint_manifest_checksum()
    transformers = importlib.import_module("transformers")
    rows = []
    sample_messages = [
        {"role": "system", "content": "Preserve this semantic message."},
        {"role": "user", "content": "Return the requested object."},
    ]
    for backend in BLOCKED_BACKENDS:
        definition = definitions[backend]
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            definition.local_path,
            local_files_only=True,
            trust_remote_code=False,
        )
        if backend == "qwen35_9b":
            _, metadata = render_qwen_direct_response(tokenizer, sample_messages)
        else:
            processor = transformers.AutoProcessor.from_pretrained(
                definition.local_path,
                local_files_only=True,
                trust_remote_code=False,
            )
            _, metadata = render_gemma_processor_inputs(
                processor, tokenizer, sample_messages
            )
        rows.append(
            {
                "backend_key": backend,
                "model_class_name": definition.model_class_name,
                "template_metadata": metadata,
                "native_chat_config": native[backend],
                "shared_decoding_values": effective_shared_generation_kwargs(
                    decoding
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
    parser.add_argument(
        "--native-chat-config", type=Path, default=NATIVE_CHAT_CONFIG_PATH
    )
    parser.add_argument("--prompt-protocol", type=Path, default=PROMPT_PROTOCOL_PATH)
    parser.add_argument("--decoding-config", type=Path, default=DECODING_CONFIG_PATH)
    parser.add_argument("--validate-runtime", action="store_true")
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-fingerprints-this-job", action="store_true")
    args = parser.parse_args(argv)
    errors = _environment_errors()
    if args.validate_runtime:
        if args.requests or args.output or args.summary or args.dry_run:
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
            errors.append("generation requires --verify-fingerprints-this-job")
    if errors:
        for error in errors:
            print(f"[FAIL] {error}")
        return 2
    try:
        if args.validate_runtime:
            rows = validate_runtime_metadata(
                args.registry,
                args.runtime_config,
                args.native_chat_config,
                args.prompt_protocol,
                args.decoding_config,
            )
            for row in rows:
                print(
                    f"[PASS] {row['backend_key']}: "
                    f"{row['native_chat_config']['template_interface']}"
                )
            print("2 blocked-backend runtime-v3 adapters validated, 0 failed")
            return 0
        runtime = validate_runtime_config(load_json(args.runtime_config))
        native = validate_native_chat_config(load_json(args.native_chat_config))
        protocol = validate_prompt_protocol(load_json(args.prompt_protocol))
        decoding = validate_decoding_config(load_json(args.decoding_config))
        definitions = resolve_adapter_definitions(load_registry(args.registry))
        requests = read_requests(
            args.requests,
            prompt_version=protocol["prompt_version"],
            decoding_config_id=decoding["decoding_config_id"],
        )
        report = dry_run_validate(requests, definitions)
        if args.dry_run:
            print(
                f"{report['request_count']} blocked-backend requests validated "
                "with runtime v3, 0 failed"
            )
            return 0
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
            native_chat_config=native,
            fingerprints_verified=True,
        )
    except (
        RuntimeContractError,
        v1.RegistryValidationError,
        OSError,
        KeyError,
        TypeError,
    ) as exc:
        print(f"[FAIL] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
