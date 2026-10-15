#!/usr/bin/env python3
"""Adaptively qualify batch sizes 2/4/8/16 against frozen batch-1 outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from maideup_llm_judge_protocol_v1 import (
    BACKENDS,
    ZERO_SHOT_CONDITIONS,
    canonical_json_bytes,
    render_zero_shot_messages,
)
from maideup_llm_judge_serialization_v2 import parse_response_v2
from reconcile_maideup_zero_shot_canary_v2 import validate_runtime_template


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT / "configs/judge/maideup_llm_judge_batching_qualification_v1/protocol_v1.json"
)
BUNDLE = ROOT / "configs/judge/maideup_llm_judge_final_v1"
CANARY = (
    ROOT
    / "data/manifests/maideup_llm_judge_zero_shot_canary_v1/canary_input_manifest_v1.json"
)
STRESS = (
    ROOT
    / "data/manifests/maideup_llm_judge_batching_qualification_v1/length_stress_reviews_v1.json"
)
OUTPUT = ROOT / "reports/maideup_llm_judge_batching_qualification_v1"


class BatchQualificationError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise BatchQualificationError(message)


def tokens(value: Any) -> list[int]:
    value = (
        value.detach().cpu().tolist() if hasattr(value, "detach") else value.tolist()
    )
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(item) for item in value]


def left_pad_token_rows(
    rows: Sequence[Sequence[int]], pad_token_id: int
) -> tuple[list[list[int]], list[list[int]], list[int]]:
    require(bool(rows) and all(bool(row) for row in rows), "empty token row/batch")
    widths = [len(row) for row in rows]
    maximum = max(widths)
    padded = [[pad_token_id] * (maximum - len(row)) + list(row) for row in rows]
    masks = [[0] * (maximum - len(row)) + [1] * len(row) for row in rows]
    return padded, masks, widths


def extract_continuations(
    rows: Sequence[Sequence[int]],
    padded_prompt_width: int,
    pad_token_id: int,
    eos_token_ids: Sequence[int],
) -> list[dict[str, Any]]:
    eos = set(eos_token_ids)
    results = []
    for row in rows:
        continuation = list(row[padded_prompt_width:])
        positions = [index for index, value in enumerate(continuation) if value in eos]
        if positions:
            effective = continuation[: positions[0] + 1]
        else:
            effective = list(continuation)
            while effective and effective[-1] == pad_token_id:
                effective.pop()
        results.append(
            {
                "effective_generated_token_ids": effective,
                "native_eos_token_positions": [
                    i for i, v in enumerate(effective) if v in eos
                ],
                "raw_continuation_width": len(continuation),
                "trailing_batch_pad_tokens": len(continuation) - len(effective),
            }
        )
    return results


def chunks(rows: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(canonical_json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())


def append_row(stream: Any, value: Mapping[str, Any]) -> None:
    stream.write(canonical_json_bytes(value))
    stream.flush()
    os.fsync(stream.fileno())


def is_oom_error(exc: Exception, torch: Any) -> bool:
    return (
        isinstance(exc, torch.cuda.OutOfMemoryError)
        or "out of memory" in str(exc).casefold()
    )


def cuda_memory_statistics(torch: Any) -> dict[str, Any]:
    total = torch.cuda.get_device_properties(0).total_memory
    allocated = torch.cuda.max_memory_allocated(0)
    reserved = torch.cuda.max_memory_reserved(0)
    memory_stats = (
        torch.cuda.memory_stats(0)
        if callable(getattr(torch.cuda, "memory_stats", None))
        else {}
    )
    allocation_retries = int(memory_stats.get("num_alloc_retries", 0))
    allocator_ooms = int(memory_stats.get("num_ooms", 0))
    return {
        "peak_allocated_cuda_bytes": allocated,
        "peak_reserved_cuda_bytes": reserved,
        "total_gpu_vram_bytes": total,
        "peak_allocated_fraction": allocated / total,
        "peak_reserved_fraction": reserved / total,
        "safe_memory_headroom": reserved / total <= 0.85,
        "cuda_allocation_retries": allocation_retries,
        "cuda_allocator_ooms": allocator_ooms,
        "allocator_instability_detected": allocation_retries > 0 or allocator_ooms > 0,
    }


def compare(reference: Mapping[str, Any], raw: str, parsed: Any) -> dict[str, Any]:
    reference_call_id = (
        reference.get("scientific_call_id")
        or reference.get("call_id")
        or reference.get("qualification_case_id")
    )
    require(reference_call_id is not None, "reference lacks call/case ID")
    reference_parsed = parse_response_v2(
        reference["raw_response"],
        reference["condition"],
        inference_call_id=reference_call_id,
        source_attempt_id=reference.get(
            "attempt_id", reference.get("qualification_attempt_id", "reference")
        ),
    )
    old = reference_parsed.canonical_parsed_object
    new = parsed.canonical_parsed_object
    return {
        "raw_text_equal": raw == reference["raw_response"],
        "reference_raw_sha256_valid": hashlib.sha256(
            reference["raw_response"].encode()
        ).hexdigest()
        == reference["raw_response_sha256"],
        "raw_sha256_equal": hashlib.sha256(raw.encode()).hexdigest()
        == reference["raw_response_sha256"],
        "parsed_object_equal": new == old,
        "label_equal": new["label"] == old["label"],
        "confidence_equal": new.get("confidence") == old.get("confidence"),
        "serialization_form_equal": parsed.serialization_form
        == reference_parsed.serialization_form,
    }


def load_qualification_references(path: Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    references = {row["qualification_case_id"]: row for row in rows}
    require(len(references) == len(rows), "duplicate qualification reference case ID")
    return references


def validate_prepared_input_keys(
    backend: str, prepared: Mapping[str, Any]
) -> None:
    allowed = {"input_ids", "attention_mask"}
    if backend == "gemma3_12b":
        allowed.add("token_type_ids")
    require(
        set(prepared).issubset(allowed),
        f"unsupported batched input keys: {sorted(prepared)}",
    )
    if backend == "gemma3_12b":
        require(
            "token_type_ids" in prepared,
            "frozen Gemma processor output lacks token_type_ids",
        )


def prepare_batch(
    adapter: Any,
    calls: Sequence[Mapping[str, Any]],
    model: Mapping[str, Any],
    torch: Any,
) -> tuple[dict[str, Any], list[int], list[dict[str, Any]], int]:
    rows = []
    token_type_rows = []
    metadata = []
    for call in calls:
        prepared = adapter.prepare_text_only_inputs(call["messages"])
        validate_prepared_input_keys(model["backend_id"], prepared)
        token_row = tokens(prepared["input_ids"])
        if "attention_mask" in prepared:
            require(
                tokens(prepared["attention_mask"]) == [1] * len(token_row),
                "single-example attention mask is not all attended",
            )
        if "token_type_ids" in prepared:
            token_type_row = tokens(prepared["token_type_ids"])
            require(
                len(token_type_row) == len(token_row),
                "Gemma token_type_ids length differs from input_ids",
            )
            require(
                all(value == 0 for value in token_type_row),
                "Gemma text-only token_type_ids contain a non-text token type",
            )
            token_type_rows.append(token_type_row)
        rows.append(token_row)
        metadata.append(dict(adapter.last_native_chat_metadata))
        require(
            validate_runtime_template(
                model["backend_id"], metadata[-1], model["chat_template_interface"]
            )
            is None,
            "wrong_chat_template",
        )
    native_pad = model.get("native_pad_token_id")
    pad = int(
        native_pad if native_pad is not None else model["native_eos_token_ids"][-1]
    )
    padded, masks, widths = left_pad_token_rows(rows, pad)
    require(
        all(
            width + 64 <= min(8192, model.get("native_context_limit_tokens") or 8192)
            for width in widths
        ),
        "context_limit_failure",
    )
    device = adapter._device
    batched_inputs = {
        "input_ids": torch.tensor(padded, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(masks, dtype=torch.long, device=device),
    }
    if token_type_rows:
        require(
            len(token_type_rows) == len(rows),
            "Gemma token_type_ids are missing from part of the batch",
        )
        padded_token_types, _, token_type_widths = left_pad_token_rows(
            token_type_rows, 0
        )
        require(
            token_type_widths == widths,
            "Gemma token_type_ids widths differ from input_ids",
        )
        batched_inputs["token_type_ids"] = torch.tensor(
            padded_token_types, dtype=torch.long, device=device
        )
    return batched_inputs, widths, metadata, pad


def execute_condition(
    adapter: Any,
    torch: Any,
    model: Mapping[str, Any],
    calls: Sequence[Mapping[str, Any]],
    references: Mapping[str, Any] | None,
    batch_size: int,
    output_dir: Path,
    asset_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    result_path = output_dir / "raw_and_comparison.jsonl"
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    generated_tokens = 0
    output_rows = 0
    batch_observations = []
    inference_elapsed = 0.0
    error = None
    oom = False
    all_equal = True
    all_valid = True
    any_output_truncated = False
    max_prompt = 0
    try:
        reset_accumulated = getattr(torch.cuda, "reset_accumulated_memory_stats", None)
        if callable(reset_accumulated):
            reset_accumulated()
        with result_path.open("xb") as stream:
            for group in chunks(calls, batch_size):
                group_started = time.monotonic()
                inputs, widths, chat_metadata, pad_id = prepare_batch(
                    adapter, group, model, torch
                )
                max_prompt = max(max_prompt, max(widths))
                eos_ids = [int(value) for value in model["native_eos_token_ids"]]
                kwargs = {
                    "do_sample": False,
                    "max_new_tokens": 64,
                    "eos_token_id": eos_ids,
                    "pad_token_id": pad_id,
                }
                with torch.inference_mode():
                    generated = adapter._model.generate(**inputs, **kwargs)
                generated_rows = generated.detach().cpu().tolist()
                continuations = extract_continuations(
                    generated_rows, len(inputs["input_ids"][0]), pad_id, eos_ids
                )
                require(
                    len(continuations) == len(group),
                    "batch output cardinality mismatch",
                )
                decoded = adapter._tokenizer.batch_decode(
                    [row["effective_generated_token_ids"] for row in continuations],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                group_inference_elapsed = time.monotonic() - group_started
                inference_elapsed += group_inference_elapsed
                batch_observations.append(
                    {
                        "actual_batch_size": len(group),
                        "inference_elapsed_seconds": group_inference_elapsed,
                        "calls_per_second": len(group) / group_inference_elapsed,
                    }
                )
                for call, raw, token_data, width, chat in zip(
                    group, decoded, continuations, widths, chat_metadata, strict=True
                ):
                    try:
                        parsed = parse_response_v2(
                            str(raw),
                            call["condition"],
                            inference_call_id=call["call_id"],
                            source_attempt_id=f"batchqual_{model['backend_id']}_{batch_size}_{call['call_id']}",
                            serialization_contract_sha256=asset_metadata[
                                "serialization_contract_sha256"
                            ],
                            parser_contract_sha256=asset_metadata[
                                "parser_contract_sha256"
                            ],
                        )
                        comparison = (
                            None
                            if references is None
                            else compare(references[call["call_id"]], str(raw), parsed)
                        )
                        equivalent = (
                            None if comparison is None else all(comparison.values())
                        )
                        if equivalent is not None:
                            all_equal &= equivalent
                        parsed_object = parsed.canonical_parsed_object
                        form = parsed.serialization_form
                        parser_id = parsed.parsing_artifact_id
                        parse_error = None
                    except Exception as parse_exc:
                        comparison = None
                        equivalent = False
                        parsed_object = None
                        form = None
                        parser_id = None
                        parse_error = f"{type(parse_exc).__name__}: {parse_exc}"
                        all_equal = False
                        all_valid = False
                    output_truncated = (
                        len(token_data["effective_generated_token_ids"]) == 64
                        and not token_data["native_eos_token_positions"]
                    )
                    any_output_truncated |= output_truncated
                    row = {
                        "schema_version": "maideup_batching_qualification_result_v1",
                        "qualification_case_id": call["call_id"],
                        "scientific_call_id": call.get("scientific_call_id"),
                        "qualification_attempt_id": (
                            f"batchqual_{model['backend_id']}_{batch_size}_{call['call_id']}"
                        ),
                        "qualification_only": True,
                        "backend": model["backend_id"],
                        "condition": call["condition"],
                        "batch_size_candidate": batch_size,
                        "scientific_retry": False,
                        "raw_response": str(raw),
                        "raw_response_sha256": hashlib.sha256(
                            str(raw).encode()
                        ).hexdigest(),
                        "parsed_response": parsed_object,
                        "serialization_form": form,
                        "parsing_artifact_id": parser_id,
                        "parse_error": parse_error,
                        "reference_comparison": comparison,
                        "scientifically_equivalent": equivalent,
                        "input_token_count": width,
                        "padded_prompt_width": len(inputs["input_ids"][0]),
                        "continuation": token_data,
                        "output_truncated": output_truncated,
                        "native_chat_metadata": chat,
                        "effective_generation_kwargs": kwargs,
                    }
                    append_row(stream, row)
                    output_rows += 1
                    generated_tokens += len(token_data["effective_generated_token_ids"])
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        oom = is_oom_error(exc, torch)
        all_valid = False
        if oom:
            torch.cuda.empty_cache()
    elapsed = time.monotonic() - started
    memory = cuda_memory_statistics(torch)
    full_batch_rates = [
        row["calls_per_second"]
        for row in batch_observations
        if row["actual_batch_size"] == batch_size
    ]
    full_batch_rate_cv = (
        statistics.stdev(full_batch_rates) / statistics.mean(full_batch_rates)
        if len(full_batch_rates) >= 2 and statistics.mean(full_batch_rates) > 0
        else None
    )
    unusual_variance = full_batch_rate_cv is not None and full_batch_rate_cv > 0.25
    safe = (
        not oom
        and error is None
        and all_valid
        and all_equal
        and not any_output_truncated
        and memory["safe_memory_headroom"]
        and not memory["allocator_instability_detected"]
        and output_rows == len(calls)
    )
    measurement = {
        "schema_version": "maideup_batching_measurement_v1",
        "backend": model["backend_id"],
        "condition": calls[0]["condition"],
        "batch_size_candidate": batch_size,
        "calls_expected": len(calls),
        "calls_observed": output_rows,
        "elapsed_seconds": elapsed,
        "elapsed_scope": "end to end including parsing and durable output persistence",
        "inference_elapsed_seconds": inference_elapsed,
        "inference_elapsed_scope": "prompt preparation, generation, and decoding; excludes parsing and persistence",
        "calls_per_second": (
            output_rows / inference_elapsed if inference_elapsed else None
        ),
        "reviews_per_second": (
            output_rows / inference_elapsed if inference_elapsed else None
        ),
        "end_to_end_calls_per_second": output_rows / elapsed if elapsed else None,
        "generated_tokens": generated_tokens,
        "generated_tokens_per_second": (
            generated_tokens / inference_elapsed if inference_elapsed else None
        ),
        "batch_observations": batch_observations,
        "full_batch_calls_per_second_coefficient_of_variation": full_batch_rate_cv,
        "unusually_large_runtime_variance": unusual_variance,
        "maximum_prompt_tokens": max_prompt,
        **memory,
        "host_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "host_peak_rss_scope": "process lifetime through this candidate",
        "oom": oom,
        "error": error,
        "all_serialization_valid": all_valid,
        "any_output_truncated": any_output_truncated,
        "all_reference_raw_byte_identical": all_equal
        if references is not None
        else None,
        "gpu_utilization_sampling": None,
        "gpu_utilization_sampling_reason": "no external monitoring process launched",
        "qualified": safe,
    }
    write_json(output_dir / "measurement.json", measurement)
    return measurement


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    if (
        job_id is None
        or os.environ.get("BACKEND") != args.backend
        or os.environ.get("CUDA_VISIBLE_DEVICES") in {None, "", "NoDevFiles"}
    ):
        print("[FAIL] batching qualification requires matching GPU SLURM job")
        return 2
    backend_root = args.output_root / args.backend
    try:
        asset = json.loads(
            (backend_root / "frozen_asset_verification.json").read_text()
        )
        require(
            asset.get("slurm_job_id") == job_id
            and asset.get("all_assets_verified_this_job") is True,
            "same-job assets missing",
        )
        canary = json.loads(CANARY.read_text())
        calls = [
            {**row, "scientific_call_id": row["call_id"]}
            for row in canary["calls"]
            if row["judge_backend"] == args.backend
        ]
        references = {
            row.get("scientific_call_id", row.get("call_id")): row
            for row in (
                json.loads(line)
                for line in (ROOT / asset["batch_1_reference_path"])
                .read_text()
                .splitlines()
            )
        }
        require(len(references) == 40, "reference count mismatch")
        registry = json.loads((BUNDLE / "judge_registry_v1.json").read_text())
        model = next(
            row for row in registry["models"] if row["backend_id"] == args.backend
        )
        reference_summary = {}
        for condition in ZERO_SHOT_CONDITIONS:
            condition_references = [
                references[row["call_id"]]
                for row in calls
                if row["condition"] == condition
            ]
            reference_elapsed = sum(
                row["elapsed_seconds"] for row in condition_references
            )
            reference_tokens = sum(
                row["generated_token_count"] for row in condition_references
            )
            reference_summary[condition] = {
                "calls": 20,
                "elapsed_seconds": reference_elapsed,
                "elapsed_scope": "sum of frozen single-example inference elapsed_seconds",
                "calls_per_second": 20 / reference_elapsed,
                "reviews_per_second": 20 / reference_elapsed,
                "generated_tokens": reference_tokens,
                "generated_tokens_per_second": reference_tokens / reference_elapsed,
                "cuda_memory_metrics": None,
                "cuda_memory_metrics_reason": (
                    "not present in frozen reference; batch 1 was not rerun"
                ),
            }
        write_json(
            backend_root / "reference_batch_1_summary.json",
            {
                "schema_version": "maideup_batching_reference_summary_v1",
                "backend": args.backend,
                "batch_1_rerun": False,
                "conditions": reference_summary,
            },
        )
        import run_maideup_generation as generation_v1
        import run_maideup_generation_v4 as generation_v4
        import validate_generation_model_registry_v2 as registry_v2

        torch = __import__("torch")
        require(torch.cuda.is_available(), "CUDA unavailable")
        load_started = time.monotonic()
        definitions = generation_v4.resolve_adapter_definitions(
            registry_v2.load_registry(generation_v4.REGISTRY_PATH)
        )
        adapter = generation_v4.BackendAdapterV4(
            definitions[args.backend],
            generation_v4.load_json(generation_v4.RUNTIME_CONFIG_PATH),
            generation_v1.load_json(generation_v1.DECODING_CONFIG_PATH),
            model["model_fingerprint_sha256"],
            native_chat_config=generation_v4.load_json(
                generation_v4.NATIVE_CHAT_CONFIG_PATH
            ),
            fingerprints_verified=True,
        )
        adapter.load()
        load_seconds = time.monotonic() - load_started
        measurements = []
        qualified = [1]
        progression = []
        previous_rate = min(
            20 / reference_summary[c]["elapsed_seconds"] for c in ZERO_SHOT_CONDITIONS
        )
        previous_memory = None
        plateau = False
        for size in (2, 4, 8, 16):
            size_rows = []
            for condition in ZERO_SHOT_CONDITIONS:
                condition_calls = [
                    row for row in calls if row["condition"] == condition
                ]
                size_rows.append(
                    execute_condition(
                        adapter,
                        torch,
                        model,
                        condition_calls,
                        references,
                        size,
                        backend_root / f"batch_{size}" / condition,
                        asset,
                    )
                )
            measurements.extend(size_rows)
            if not all(row["qualified"] for row in size_rows):
                progression.append(
                    {
                        "batch_size": size,
                        "qualified": False,
                        "stop_reason": "candidate failed a condition safety/equivalence gate",
                    }
                )
                break
            qualified.append(size)
            rate = min(row["calls_per_second"] for row in size_rows)
            gain = rate / previous_rate - 1
            memory = max(row["peak_reserved_fraction"] for row in size_rows)
            materially_higher_memory = previous_memory is not None and (
                memory - previous_memory >= 0.05
                or (previous_memory > 0 and memory / previous_memory - 1 >= 0.10)
            )
            progression.append(
                {
                    "batch_size": size,
                    "qualified": True,
                    "conservative_calls_per_second": rate,
                    "throughput_gain_over_previous_qualified_size": gain,
                    "maximum_peak_reserved_fraction": memory,
                    "materially_higher_memory_than_previous_qualified_size": (
                        materially_higher_memory
                    ),
                    "throughput_regression": gain < 0,
                    "runtime_variance_flagged": any(
                        row["unusually_large_runtime_variance"] for row in size_rows
                    ),
                }
            )
            previous_rate = rate
            previous_memory = memory
            if gain < 0 or (gain < 0.10 and materially_higher_memory):
                plateau = True
                progression[-1]["stop_reason"] = (
                    "throughput regression"
                    if gain < 0
                    else "throughput gain below 10% with materially higher reserved VRAM"
                )
                break
        canary_selected = (
            qualified[-2] if plateau and len(qualified) > 1 else qualified[-1]
        )
        stress = json.loads(STRESS.read_text())["reviews"]
        stress_measurements = []
        prompts = json.loads((BUNDLE / "prompt_registry_v1.json").read_text())[
            "prompts"
        ]
        stress_calls_by_condition = {}
        for condition in ZERO_SHOT_CONDITIONS:
            prompt = prompts[condition]
            stress_calls_by_condition[condition] = [
                {
                    "call_id": f"stress_{args.backend}_{condition}_{index:02d}_{review['rendered_review_sha256']}",
                    "scientific_call_id": None,
                    "condition": condition,
                    "messages": render_zero_shot_messages(
                        ROOT / prompt["path"],
                        review["rendered_review_text"],
                        prompt["raw_sha256"],
                    ),
                }
                for index, review in enumerate(stress)
            ]
        stress_reference = {}
        stress_qualified = []
        for stress_size in [size for size in qualified if size <= canary_selected]:
            size_stress_measurements = []
            for condition in ZERO_SHOT_CONDITIONS:
                result_dir = (
                    backend_root / "length_stress" / f"batch_{stress_size}" / condition
                )
                size_stress_measurements.append(
                    execute_condition(
                        adapter,
                        torch,
                        model,
                        stress_calls_by_condition[condition],
                        stress_reference.get(condition),
                        stress_size,
                        result_dir,
                        asset,
                    )
                )
                if stress_size == 1:
                    stress_reference[condition] = load_qualification_references(
                        result_dir / "raw_and_comparison.jsonl"
                    )
            stress_measurements.extend(size_stress_measurements)
            if not all(row["qualified"] for row in size_stress_measurements):
                break
            stress_qualified.append(stress_size)
        selected = stress_qualified[-1] if stress_qualified else None
        adapter.unload()
        recommendation = {
            "schema_version": "maideup_batching_size_recommendation_v1",
            "backend": args.backend,
            "canary_selected_batch_size": canary_selected,
            "selected_batch_size_after_live_measurement": selected,
            "candidate_sizes_qualified": qualified,
            "throughput_plateau_detected": plateau,
            "adaptive_progression": progression,
            "both_conditions_required": True,
            "selection_scope": "one conservative backend-wide batch size",
            "length_stress_batch_sizes_qualified": stress_qualified,
            "length_stress_fallback_applied": selected != canary_selected,
            "length_stress_safe": selected is not None,
            "length_stress_batch_1_generated_as_qualification_only_baseline": True,
            "final_recommendation_available": selected is not None,
            "batched_inference_qualified": selected is not None and selected > 1,
            "larger_size_follow_up_warranted": (
                selected == 16
                and bool(progression)
                and progression[-1].get(
                    "throughput_gain_over_previous_qualified_size", 0
                )
                >= 0.10
                and progression[-1].get("maximum_peak_reserved_fraction", 1) <= 0.70
            ),
        }
        write_json(backend_root / "batch_size_recommendation.json", recommendation)
        passed = recommendation["final_recommendation_available"]
        summary = {
            "schema_version": "maideup_batching_backend_qualification_summary_v1",
            "backend": args.backend,
            "model_load_seconds": load_seconds,
            "measurements": measurements,
            "stress_measurements": stress_measurements,
            "recommendation": recommendation,
            "production_runner_modified": False,
            "status": "PASS" if passed else "NO-GO",
        }
        write_json(backend_root / "qualification_summary.json", summary)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
