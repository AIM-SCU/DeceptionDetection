#!/usr/bin/env python3
"""Corrected, resumable MAIDE-UP generation runtime using scoped RNG seeding."""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import run_maideup_generation as v1


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_VERSION = "maideup_multigen_generation_runtime_v2"
RUNTIME_CONFIG_PATH = PROJECT_ROOT / "configs/generation/runtime_config_v2.json"
REGISTRY_PATH = v1.REGISTRY_PATH
PROMPT_PROTOCOL_PATH = v1.PROMPT_PROTOCOL_PATH
DECODING_CONFIG_PATH = v1.DECODING_CONFIG_PATH
FINGERPRINT_PATH = v1.FINGERPRINT_PATH
FINGERPRINT_CHECKSUM_PATH = v1.FINGERPRINT_CHECKSUM_PATH
SEED_CONTROL_MODE = "fork_rng_manual_seed_v1"
EXPECTED_RUNTIME_CONFIG = {
    **v1.EXPECTED_RUNTIME_CONFIG,
    "runtime_config_id": "maideup_multigen_runtime_v2",
    "seed_control_mode": SEED_CONTROL_MODE,
    "pass_explicit_generator_to_generate": False,
}
PROHIBITED_GENERATION_OVERRIDE_KEYS = frozenset(
    {"generator", "seed", *v1.SHARED_DECODING_KEYS}
)

# Stable aliases preserve the reviewed v1 contracts without editing v1.
RuntimeContractError = v1.RuntimeContractError
AdapterDefinition = v1.AdapterDefinition
GenerationResult = v1.GenerationResult
BACKEND_KEYS = v1.BACKEND_KEYS
ALLOWED_STATUSES = v1.ALLOWED_STATUSES
NATIVE_TOKEN_KEYS = v1.NATIVE_TOKEN_KEYS
load_json = v1.load_json
canonical_json_bytes = v1.canonical_json_bytes
compact_json_bytes = v1.compact_json_bytes
load_registry = v1.load_registry
resolve_adapter_definitions = v1.resolve_adapter_definitions
verify_fingerprint_manifest_checksum = v1.verify_fingerprint_manifest_checksum
verify_checkpoint_fingerprints_this_job = v1.verify_checkpoint_fingerprints_this_job
load_fingerprints = v1.load_fingerprints
validate_prompt_protocol = v1.validate_prompt_protocol
validate_decoding_config = v1.validate_decoding_config
effective_shared_generation_kwargs = v1.effective_shared_generation_kwargs
checkpoint_sampling_differences = v1.checkpoint_sampling_differences
read_requests = v1.read_requests
strict_parse_output = v1.strict_parse_output
slice_generated_tokens = v1.slice_generated_tokens
count_tokens = v1.count_tokens
move_inputs_to_device = v1.move_inputs_to_device
completed_request_ids = v1.completed_request_ids


def validate_runtime_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or dict(config) != EXPECTED_RUNTIME_CONFIG:
        raise RuntimeContractError(
            "runtime configuration differs from frozen runtime_config_v2"
        )
    if set(config) & set(v1.SHARED_DECODING_KEYS):
        raise RuntimeContractError(
            "runtime configuration contains frozen shared sampling fields"
        )
    if config["seed_control_mode"] != SEED_CONTROL_MODE:
        raise RuntimeContractError("unrecognized RNG seed-control mode")
    if config["pass_explicit_generator_to_generate"] is not False:
        raise RuntimeContractError("runtime v2 prohibits explicit generator passing")
    return dict(config)


def reject_generation_overrides(overrides: Mapping[str, Any] | None) -> None:
    if not overrides:
        return
    prohibited = sorted(set(overrides) & PROHIBITED_GENERATION_OVERRIDE_KEYS)
    if prohibited:
        raise RuntimeContractError(
            f"generation overrides are prohibited in runtime v2: {prohibited}"
        )
    unknown = sorted(set(overrides))
    if unknown:
        raise RuntimeContractError(
            f"unrecognized generation overrides in runtime v2: {unknown}"
        )


def active_cuda_device_index(torch: Any, device: Any) -> int | None:
    if not str(device).startswith("cuda"):
        return None
    index = getattr(device, "index", None)
    if index is None:
        index = torch.cuda.current_device()
    if not isinstance(index, int) or index < 0:
        raise RuntimeContractError("active CUDA device index is invalid")
    return index


@contextlib.contextmanager
def seeded_rng_scope(
    torch: Any, device: Any, seed: int
) -> Iterable[dict[str, Any]]:
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise RuntimeContractError("generation seed must be a nonnegative integer")
    cuda_index = active_cuda_device_index(torch, device)
    devices = [] if cuda_index is None else [cuda_index]
    with torch.random.fork_rng(devices=devices, device_type="cuda"):
        # torch.manual_seed is the installed-runtime seed control accepted by
        # Transformers generation. No torch.Generator enters model.generate.
        torch.manual_seed(seed)
        if cuda_index is not None:
            with torch.cuda.device(cuda_index):
                torch.cuda.manual_seed(seed)
        yield {
            "effective_seed": seed,
            "seed_control_mode": SEED_CONTROL_MODE,
            "fork_rng_entered": True,
            "active_cuda_device_index": cuda_index,
            "explicit_generator_passed": False,
            "cross_version_reproducibility_claimed": False,
            "cross_gpu_reproducibility_claimed": False,
            "cross_model_reproducibility_claimed": False,
        }


def build_generation_call_kwargs(
    decoding_config: Mapping[str, Any],
    text_handler: Any,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    reject_generation_overrides(overrides)
    shared = effective_shared_generation_kwargs(decoding_config)
    call_kwargs = dict(shared)
    call_kwargs.update(
        {
            key: value
            for key in NATIVE_TOKEN_KEYS
            if (value := getattr(text_handler, key, None)) is not None
        }
    )
    if set(call_kwargs) & {"generator", "seed"}:
        raise RuntimeContractError("runtime v2 generated prohibited seed kwargs")
    return call_kwargs


def _loading_key_group(key: str) -> str:
    lowered = key.lower()
    if "vision" in lowered:
        return "vision_tower"
    if "projector" in lowered or "multi_modal" in lowered:
        return "projector"
    if (
        "language_model" in lowered
        or "text_model" in lowered
        or lowered.startswith("model.layers.")
        or lowered.startswith("model.embed_tokens.")
        or lowered.startswith("lm_head.")
    ):
        return "text_tower"
    return "other"


def summarize_loading_info(
    loading_info: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(loading_info, Mapping):
        return {
            "output_loading_info_available": False,
            "missing_key_counts_by_group": {},
            "unexpected_key_counts_by_group": {},
            "missing_text_model_key_count": None,
            "error_messages": [],
        }
    summary: dict[str, Any] = {"output_loading_info_available": True}
    for source, destination in (
        ("missing_keys", "missing_key_counts_by_group"),
        ("unexpected_keys", "unexpected_key_counts_by_group"),
    ):
        keys = [str(key) for key in loading_info.get(source, [])]
        counts = Counter(_loading_key_group(key) for key in keys)
        summary[destination] = dict(sorted(counts.items()))
        summary[f"{source}_examples"] = {
            group: sorted(key for key in keys if _loading_key_group(key) == group)[:5]
            for group in sorted(counts)
        }
    summary["missing_text_model_key_count"] = summary[
        "missing_key_counts_by_group"
    ].get("text_tower", 0)
    summary["error_messages"] = [
        str(item) for item in loading_info.get("error_msgs", [])
    ][:5]
    return summary


class BackendAdapterV2:
    """V2 lazy adapter with scoped seeding and one-per-load diagnostics."""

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
        self._transformers: Any = None
        self._text_handler: Any = None
        self._model: Any = None
        self._device: Any = None
        self._load_attempted = False
        self._load_blocker: str | None = None
        self.last_seed_metadata: dict[str, Any] = {}
        self.loading_diagnostics: dict[str, Any] = {
            "backend_key": definition.backend_key,
            "model_loaded": False,
            "output_loading_info_available": False,
        }

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._load_blocker is not None:
            raise RuntimeContractError(self._load_blocker)
        if self.is_loaded:
            return
        if self._load_attempted:
            raise RuntimeContractError(
                f"{self.definition.backend_key}: prior model-load attempt failed; "
                "automatic load retry is prohibited"
            )
        self._load_attempted = True
        if not self.fingerprints_verified:
            raise RuntimeContractError(
                "real model loading requires successful checkpoint fingerprint "
                "verification or a same-job verified marker"
            )
        transformers = self.dependency_loader("transformers")
        torch = self.dependency_loader("torch")
        tokenizer_kwargs: dict[str, Any] = {
            "local_files_only": self.runtime_config["local_files_only"],
            "trust_remote_code": self.runtime_config["trust_remote_code"],
        }
        if self.definition.backend_key == "ministral_8b":
            tokenizer_kwargs["fix_mistral_regex"] = True
        text_handler = transformers.AutoTokenizer.from_pretrained(
            self.definition.local_path, **tokenizer_kwargs
        )
        if not callable(getattr(text_handler, "apply_chat_template", None)):
            raise RuntimeContractError(
                f"{self.definition.backend_key}: native chat template unavailable"
            )
        model_class = getattr(transformers, self.definition.model_class_name, None)
        if model_class is None:
            raise RuntimeContractError(
                f"{self.definition.model_class_name} is unavailable"
            )
        dtype = getattr(torch, self.runtime_config["dtype"], None)
        if dtype is None:
            raise RuntimeContractError("configured BF16 dtype is unavailable")
        loaded = model_class.from_pretrained(
            self.definition.local_path,
            dtype=dtype,
            local_files_only=self.runtime_config["local_files_only"],
            trust_remote_code=self.runtime_config["trust_remote_code"],
            low_cpu_mem_usage=self.runtime_config["low_cpu_mem_usage"],
            output_loading_info=True,
        )
        if isinstance(loaded, tuple) and len(loaded) == 2:
            model, loading_info = loaded
        else:
            model, loading_info = loaded, None
        device = torch.device(self.runtime_config["device"])
        model.to(device)
        model.eval()
        self._torch = torch
        self._transformers = transformers
        self._text_handler = text_handler
        self._model = model
        self._device = device
        self.loading_diagnostics = {
            "backend_key": self.definition.backend_key,
            "model_loaded": True,
            "configured_dtype": self.runtime_config["dtype"],
            **summarize_loading_info(loading_info),
        }
        if self.loading_diagnostics.get("missing_text_model_key_count", 0):
            self._load_blocker = (
                f"{self.definition.backend_key}: required text-model keys are "
                "missing; backend is blocked"
            )
            raise RuntimeContractError(self._load_blocker)

    def unload(self) -> bool:
        was_loaded = self.is_loaded
        torch = self._torch
        self._model = None
        self._text_handler = None
        self._device = None
        self._torch = None
        self._transformers = None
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
            self.decoding_config, self._text_handler, generation_overrides
        )
        native = {
            key: getattr(self._text_handler, key, None) for key in NATIVE_TOKEN_KEYS
        }
        with seeded_rng_scope(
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
        generated_count = count_tokens(continuation)
        decoded = self._text_handler.batch_decode(
            continuation,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        raw = str(decoded[0]) if decoded else ""
        return GenerationResult(
            raw_model_output=raw,
            input_token_count=input_count,
            generated_token_count=generated_count,
            max_new_tokens_reached=generated_count == int(shared["max_new_tokens"]),
            finish_reason=None,
            model_native_eos_token_id=native["eos_token_id"],
            model_native_pad_token_id=native["pad_token_id"],
            effective_generation_kwargs=shared,
        )


def _base_output(
    request: Mapping[str, Any],
    *,
    runtime_config: Mapping[str, Any],
    fingerprint: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    row = v1._base_output(
        request,
        runtime_config_id=runtime_config["runtime_config_id"],
        fingerprint=fingerprint,
        max_new_tokens=max_new_tokens,
    )
    row.update(
        {
            "seed_control_mode": runtime_config["seed_control_mode"],
            "explicit_generator_passed": False,
            "torch_version": None,
            "transformers_version": None,
        }
    )
    return row


def process_one_request(
    request: Mapping[str, Any],
    adapter: BackendAdapterV2,
    *,
    runtime_config: Mapping[str, Any],
    decoding_config: Mapping[str, Any],
) -> dict[str, Any]:
    output = _base_output(
        request,
        runtime_config=runtime_config,
        fingerprint=adapter.model_fingerprint,
        max_new_tokens=decoding_config["max_new_tokens"],
    )
    shared = effective_shared_generation_kwargs(decoding_config)
    differences = checkpoint_sampling_differences(adapter.definition, shared)
    output.update(
        {
            "shared_decoding_values": shared,
            "effective_generation_kwargs": shared,
            "checkpoint_sampling_differences": differences,
            "checkpoint_default_differed": bool(differences),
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
    if adapter.last_seed_metadata:
        output.update(
            {
                "seed_metadata": dict(adapter.last_seed_metadata),
                "torch_version": adapter.last_seed_metadata["torch_version"],
                "transformers_version": adapter.last_seed_metadata[
                    "transformers_version"
                ],
            }
        )
    if output["generation_status"] not in ALLOWED_STATUSES:
        raise RuntimeContractError("internal generation status is invalid")
    return output


def run_requests(
    requests: Sequence[dict[str, Any]],
    output_path: Path,
    summary_path: Path,
    *,
    definitions: Mapping[str, AdapterDefinition],
    runtime_config: Mapping[str, Any],
    decoding_config: Mapping[str, Any],
    fingerprints: Mapping[str, str],
    adapter_factory: Callable[..., BackendAdapterV2] = BackendAdapterV2,
    fingerprints_verified: bool,
) -> dict[str, Any]:
    completed = completed_request_ids(output_path)
    rows_written: list[dict[str, Any]] = []
    loading_diagnostics: dict[str, Any] = {}
    current_backend: str | None = None
    adapter: BackendAdapterV2 | None = None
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
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_name(f".{summary_path.name}.tmp")
    temporary.write_bytes(canonical_json_bytes(summary))
    os.replace(temporary, summary_path)
    return summary


def dry_run_validate(
    requests: Sequence[dict[str, Any]],
    definitions: Mapping[str, AdapterDefinition],
) -> dict[str, Any]:
    unresolved = sorted(
        {request["backend_key"] for request in requests} - set(definitions)
    )
    if unresolved:
        raise RuntimeContractError(
            f"requests contain unavailable adapters: {unresolved}"
        )
    return {
        "dry_run": True,
        "runtime_version": RUNTIME_VERSION,
        "runtime_config_id": EXPECTED_RUNTIME_CONFIG["runtime_config_id"],
        "seed_control_mode": SEED_CONTROL_MODE,
        "explicit_generator_passed": False,
        "request_count": len(requests),
        "backend_keys": sorted({request["backend_key"] for request in requests}),
        "model_loaded": False,
        "cuda_initialized": False,
        "generation_invoked": False,
    }


def validate_runtime_metadata(
    registry_path: Path,
    runtime_config_path: Path,
    prompt_protocol_path: Path,
    decoding_config_path: Path,
) -> list[dict[str, Any]]:
    validate_runtime_config(load_json(runtime_config_path))
    validate_prompt_protocol(load_json(prompt_protocol_path))
    decoding = validate_decoding_config(load_json(decoding_config_path))
    entries = load_registry(registry_path)
    definitions = resolve_adapter_definitions(entries)
    verify_fingerprint_manifest_checksum()
    load_fingerprints()
    results = v1.validate_all_backends(entries)
    failures = [result for result in results if not result.passed]
    if failures:
        raise RuntimeContractError(
            "; ".join(f"{item.backend_key}: {item.detail}" for item in failures)
        )
    transformers = importlib.import_module("transformers")
    shared = effective_shared_generation_kwargs(decoding)
    rows = []
    for result in results:
        definition = definitions[result.backend_key]
        if getattr(transformers, definition.model_class_name, None) is None:
            raise RuntimeContractError(
                f"{definition.model_class_name} unavailable for {result.backend_key}"
            )
        rows.append(
            {
                "backend_key": result.backend_key,
                "model_class_name": definition.model_class_name,
                "metadata_detail": result.detail,
                "shared_decoding_values": shared,
                "seed_control_mode": SEED_CONTROL_MODE,
                "explicit_generator_passed": False,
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
                args.prompt_protocol,
                args.decoding_config,
            )
            for row in rows:
                print(
                    f"[PASS] {row['backend_key']}: {row['model_class_name']}; "
                    f"{row['metadata_detail']}"
                )
            print("6 runtime-v2 backend adapters validated, 0 failed")
            return 0
        runtime = validate_runtime_config(load_json(args.runtime_config))
        protocol = validate_prompt_protocol(load_json(args.prompt_protocol))
        decoding = validate_decoding_config(load_json(args.decoding_config))
        definitions = resolve_adapter_definitions(load_registry(args.registry))
        requests = read_requests(
            args.requests,
            prompt_version=protocol["prompt_version"],
            decoding_config_id=decoding["decoding_config_id"],
        )
        if args.dry_run:
            report = dry_run_validate(requests, definitions)
            print(
                f"{report['request_count']} requests validated with runtime v2 "
                "in dry-run, 0 failed"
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
