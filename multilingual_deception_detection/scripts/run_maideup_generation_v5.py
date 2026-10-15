#!/usr/bin/env python3
"""Eight-backend MAIDE-UP runtime with frozen lossless serialization v1."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import maideup_lossless_serialization_v1 as serialization
import run_maideup_generation as v1
import run_maideup_generation_v4 as v4
import validate_generation_model_registry_v2 as registry_v2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_VERSION = "maideup_multigen_generation_runtime_v5"
RUNTIME_CONFIG_PATH = PROJECT_ROOT / "configs/generation/runtime_config_v5.json"
NORMALIZATION_CONFIG_PATH = (
    PROJECT_ROOT / "configs/generation/output_serialization_normalization_v1.json"
)
NATIVE_CHAT_CONFIG_PATH = v4.NATIVE_CHAT_CONFIG_PATH
REGISTRY_PATH = v4.REGISTRY_PATH
PROMPT_PROTOCOL_PATH = v4.PROMPT_PROTOCOL_PATH
DECODING_CONFIG_PATH = v4.DECODING_CONFIG_PATH
BACKEND_KEYS = v4.BACKEND_KEYS
EXPECTED_RUNTIME_CONFIG = {
    **v4.EXPECTED_RUNTIME_CONFIG,
    "runtime_config_id": "maideup_multigen_runtime_v5",
    "output_serialization_normalization_id": serialization.NORMALIZATION_RULE_ID,
}
EXPECTED_NORMALIZATION_CONFIG = {
    "normalization_id": serialization.NORMALIZATION_RULE_ID,
    "version": 1,
    "backend_independent": True,
    "applies_before_every_canonical_parse": True,
    "raw_continuation_immutable": True,
}

RuntimeContractError = v1.RuntimeContractError
AdapterDefinition = v1.AdapterDefinition
GenerationResult = v1.GenerationResult
load_json = v1.load_json
canonical_json_bytes = v1.canonical_json_bytes
compact_json_bytes = v1.compact_json_bytes
strict_parse_output = v1.strict_parse_output
resolve_adapter_definitions = v4.resolve_adapter_definitions
read_requests = v4.read_requests
validate_native_chat_config = v4.validate_native_chat_config


def validate_runtime_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or dict(config) != EXPECTED_RUNTIME_CONFIG:
        raise RuntimeContractError("runtime configuration differs from frozen runtime_config_v5")
    if set(config) & set(v1.SHARED_DECODING_KEYS):
        raise RuntimeContractError("runtime v5 contains shared decoding fields")
    if config["output_serialization_normalization_id"] != serialization.NORMALIZATION_RULE_ID:
        raise RuntimeContractError("runtime v5 normalization identity differs")
    return copy.deepcopy(dict(config))


def validate_normalization_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping):
        raise RuntimeContractError("normalization configuration must be a JSON object")
    for key, expected in EXPECTED_NORMALIZATION_CONFIG.items():
        if config.get(key) != expected:
            raise RuntimeContractError(f"normalization configuration differs at {key}")
    openings = config.get("opening_fence_forms")
    observed_openings = {
        item.get("line_payload"): item.get("id")
        for item in openings
        if isinstance(item, Mapping)
    } if isinstance(openings, list) else {}
    if observed_openings != serialization.OPENING_FORMS:
        raise RuntimeContractError("normalization opening forms differ from implementation")
    if config.get("closing_fence", {}).get("line_payload") != serialization.CLOSING_FENCE:
        raise RuntimeContractError("normalization closing fence differs from implementation")
    payload_points = config.get("outer_whitespace", {}).get("line_payload_codepoints")
    expected_points = [f"U+{ord(character):04X}" for character in "\t\v\f "]
    if payload_points != expected_points:
        raise RuntimeContractError("normalization outer-line whitespace differs")
    delimiters = {
        tuple(item.get("codepoints", []))
        for item in config.get("line_delimiters", [])
        if isinstance(item, Mapping)
    }
    if delimiters != {("U+000A",), ("U+000D", "U+000A")}:
        raise RuntimeContractError("normalization line delimiters differ")
    wrapper_requirement = config.get("outer_wrapper_requirement", {})
    if wrapper_requirement != {
        "additional_content_outside_wrapper_prohibited": True,
        "exactly_one_wrapper": True,
        "fence_lines_compared_without_stripping": True,
        "inline_fences_prohibited": True,
        "multiple_or_nested_fence_blocks_prohibited": True,
    }:
        raise RuntimeContractError("normalization outer-wrapper requirement differs")
    if config.get("nonmatching_behavior") != {
        "candidate_equals_raw_exactly": True,
        "normalization_applied": False,
        "secondary_strategy_prohibited": True,
    }:
        raise RuntimeContractError("normalization nonmatching behavior differs")
    required = set(config.get("provenance_fields_required_per_attempt", []))
    if not REQUIRED_PROVENANCE_FIELDS <= required:
        raise RuntimeContractError("normalization configuration lacks required provenance fields")
    return copy.deepcopy(dict(config))


REQUIRED_PROVENANCE_FIELDS = frozenset(
    {
        "backend_key",
        "source_human_review_id",
        "request_id",
        "attempt_number",
        "generation_seed",
        "raw_model_output",
        "raw_output_sha256",
        "normalization_rule_id",
        "normalization_applied",
        "normalization_matched_form",
        "normalized_candidate_sha256",
        "direct_raw_parser_result",
        "post_normalization_parser_result",
        "parser_failure_category",
        "terminal_selection_status",
        "generation_configuration_identity",
        "max_new_tokens",
    }
)


class BackendAdapterV5(v4.BackendAdapterV4):
    """Runtime-v4 model behavior under the explicitly versioned v5 contract."""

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
        validated = validate_runtime_config(runtime_config)
        super().__init__(
            definition,
            v4.EXPECTED_RUNTIME_CONFIG,
            decoding_config,
            model_fingerprint,
            native_chat_config=native_chat_config,
            dependency_loader=dependency_loader,
            fingerprints_verified=fingerprints_verified,
        )
        self.runtime_config = validated


def _parser_record(result: Any) -> dict[str, Any]:
    return {
        "status": result.status,
        "parsed_output": copy.deepcopy(result.parsed_output),
        "output_key_order_valid": result.output_key_order_valid,
        "error_type": result.error_type,
        "error_message": result.error_message,
    }


def attempt_number_from_request_id(request_id: str) -> int:
    match = re.search(r"__retry_([123])$", request_id)
    return int(match.group(1)) if match else 0


def process_one_request(
    request: Mapping[str, Any],
    adapter: BackendAdapterV5,
    *,
    runtime_config: Mapping[str, Any],
    decoding_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Generate once, preserve raw output, normalize, and parse the candidate."""
    row = v4.v2._base_output(
        request,
        runtime_config=runtime_config,
        fingerprint=adapter.model_fingerprint,
        max_new_tokens=decoding_config["max_new_tokens"],
    )
    attempt_number = attempt_number_from_request_id(str(request["request_id"]))
    shared = v1.effective_shared_generation_kwargs(decoding_config)
    differences = v1.checkpoint_sampling_differences(adapter.definition, shared)
    row.update(
        {
            "attempt_number": attempt_number,
            "normalization_rule_id": serialization.NORMALIZATION_RULE_ID,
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
        raw = result.raw_model_output
        # Frozen order: preserve raw -> hash raw -> parse raw -> normalize -> hash/parse candidate.
        raw_output_sha256 = serialization.text_sha256(raw)
        direct = strict_parse_output(raw, str(request["section_pattern"]))
        normalized = serialization.normalize_output_serialization(raw)
        if normalized.raw_output_sha256 != raw_output_sha256:
            raise RuntimeContractError("raw continuation changed during normalization")
        post = strict_parse_output(
            normalized.candidate_text, str(request["section_pattern"])
        )
        effective_status = (
            "max_new_tokens_reached" if result.max_new_tokens_reached else post.status
        )
        row.update(
            {
                "raw_model_output": raw,
                "raw_output_sha256": raw_output_sha256,
                "normalization_applied": normalized.normalization_applied,
                "normalization_matched_form": normalized.normalization_matched_form,
                "normalization_reason": normalized.normalization_reason,
                "normalized_candidate_sha256": normalized.normalized_candidate_sha256,
                "direct_raw_parser_result": _parser_record(direct),
                "post_normalization_parser_result": _parser_record(post),
                "parsed_output": copy.deepcopy(post.parsed_output),
                "output_key_order_valid": post.output_key_order_valid,
                "input_token_count": result.input_token_count,
                "generated_token_count": result.generated_token_count,
                "max_new_tokens_reached": result.max_new_tokens_reached,
                "finish_reason": result.finish_reason,
                "generation_status": effective_status,
                "error_type": post.error_type,
                "error_message": post.error_message,
                "effective_generation_kwargs": result.effective_generation_kwargs,
                "model_native_eos_token_id": result.model_native_eos_token_id,
                "model_native_pad_token_id": result.model_native_pad_token_id,
                "parser_failure_category": (
                    None if effective_status == "success" else effective_status
                ),
                "terminal_selection_status": (
                    "accepted"
                    if effective_status == "success"
                    else ("missing" if attempt_number == 3 else "retry_required")
                ),
            }
        )
    except Exception as exc:
        row.update(
            {
                "generation_status": "generation_error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "raw_output_sha256": None,
                "normalization_applied": False,
                "normalization_matched_form": None,
                "normalization_reason": "no_raw_continuation",
                "normalized_candidate_sha256": None,
                "direct_raw_parser_result": None,
                "post_normalization_parser_result": None,
                "parser_failure_category": "generation_error",
                "terminal_selection_status": (
                    "missing" if attempt_number == 3 else "retry_required"
                ),
            }
        )
    if adapter.last_seed_metadata:
        row.update(
            {
                "seed_metadata": dict(adapter.last_seed_metadata),
                "torch_version": adapter.last_seed_metadata["torch_version"],
                "transformers_version": adapter.last_seed_metadata["transformers_version"],
            }
        )
    row.update(
        {
            "backend_native_chat_config_id": adapter.native_chat_config[
                "backend_native_chat_config_id"
            ],
            "native_chat_metadata": copy.deepcopy(adapter.last_native_chat_metadata),
            "generation_token_metadata": {
                key: copy.deepcopy(value)
                for key, value in adapter.last_generation_token_metadata.items()
                if key != "effective_generated_token_ids"
            },
        }
    )
    row["generation_configuration_identity"] = {
        "runtime_config_id": runtime_config["runtime_config_id"],
        "decoding_config_id": request["decoding_config_id"],
        "model_fingerprint": adapter.model_fingerprint,
        "max_new_tokens": decoding_config["max_new_tokens"],
    }
    missing = REQUIRED_PROVENANCE_FIELDS - set(row)
    if missing:
        raise RuntimeContractError(f"runtime v5 output lacks provenance fields: {sorted(missing)}")
    if row["generation_status"] not in v1.ALLOWED_STATUSES:
        raise RuntimeContractError("internal generation status is invalid")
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
    fingerprints_verified: bool,
) -> dict[str, Any]:
    """Run v5 processing with v3's fsync-per-record resume behavior."""
    completed = v1.completed_request_ids(output_path)
    rows_written: list[dict[str, Any]] = []
    loading_diagnostics: dict[str, Any] = {}
    current_backend: str | None = None
    adapter: BackendAdapterV5 | None = None
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def capture_and_unload() -> None:
        nonlocal adapter
        if adapter is not None:
            loading_diagnostics[adapter.definition.backend_key] = dict(adapter.loading_diagnostics)
            adapter.unload()

    try:
        with output_path.open("ab") as handle:
            for request in requests:
                if request["request_id"] in completed:
                    continue
                backend = request["backend_key"]
                if backend != current_backend:
                    capture_and_unload()
                    adapter = BackendAdapterV5(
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
        "normalization_rule_id": serialization.NORMALIZATION_RULE_ID,
        "request_count": len(requests),
        "resumed_completed_count": len(
            {request["request_id"] for request in requests} & completed
        ),
        "written_record_count": len(rows_written),
        "raw_parser_status_counts": dict(
            sorted(
                Counter(
                    row["direct_raw_parser_result"]["status"]
                    for row in rows_written
                    if row["direct_raw_parser_result"] is not None
                ).items()
            )
        ),
        "post_normalization_status_counts": dict(
            sorted(Counter(row["generation_status"] for row in rows_written).items())
        ),
        "normalization_applied_count": sum(
            row["normalization_applied"] is True for row in rows_written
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
    requests: Sequence[Mapping[str, Any]], definitions: Mapping[str, AdapterDefinition]
) -> dict[str, Any]:
    if not requests:
        raise RuntimeContractError("v5 dry-run requires at least one request")
    observed = {str(row["backend_key"]) for row in requests}
    if not observed <= set(BACKEND_KEYS):
        raise RuntimeContractError("v5 requests contain an unapproved backend")
    unresolved = sorted(observed - set(definitions))
    if unresolved:
        raise RuntimeContractError(f"requests contain unavailable adapters: {unresolved}")
    return {
        "dry_run": True,
        "runtime_version": RUNTIME_VERSION,
        "normalization_rule_id": serialization.NORMALIZATION_RULE_ID,
        "request_count": len(requests),
        "backend_keys": sorted(observed),
        "model_loaded": False,
        "tokenizer_loaded": False,
        "generation_invoked": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--runtime-config", type=Path, default=RUNTIME_CONFIG_PATH)
    parser.add_argument("--normalization-config", type=Path, default=NORMALIZATION_CONFIG_PATH)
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
        validate_normalization_config(load_json(args.normalization_config))
        validate_native_chat_config(load_json(args.native_chat_config))
        definitions = resolve_adapter_definitions(registry_v2.load_registry(args.registry))
        protocol = v1.validate_prompt_protocol(load_json(PROMPT_PROTOCOL_PATH))
        decoding = v1.validate_decoding_config(load_json(DECODING_CONFIG_PATH))
        if decoding["max_new_tokens"] != 1024:
            raise RuntimeContractError("v5 requires max_new_tokens=1024")
        requests = read_requests(
            args.requests,
            prompt_version=protocol["prompt_version"],
            decoding_config_id=decoding["decoding_config_id"],
        )
        report = dry_run_validate(requests, definitions)
    except (OSError, KeyError, TypeError, RuntimeContractError, registry_v2.RegistryV2ValidationError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
