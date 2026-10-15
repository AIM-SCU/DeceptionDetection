#!/usr/bin/env python3
"""Qualify few-shot batching cells against fresh exact batch-1 references."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from maideup_llm_judge_serialization_v2 import parse_response_v2
from reconcile_maideup_zero_shot_canary_v2 import validate_runtime_template


ROOT = Path(__file__).resolve().parents[1]
QUAL_ROOT = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_batching_qualification_v1"
RUNTIME = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_runtime_bundle_v1"
BACKENDS = (
    "qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b",
    "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b",
)
CONDITIONS = ("FS_BINARY", "FS_CONFIDENCE")
FAMILIES = ("SEEN_CROSS", "LOGO_NONSELF")
BASE_CANDIDATES = (1, 2, 4, 8, 16)


class QualificationError(RuntimeError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise QualificationError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def tokens(value: Any) -> list[int]:
    value = value.detach().cpu().tolist() if hasattr(value, "detach") else value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(item) for item in value]


def chunks(rows: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def left_pad(rows: Sequence[Sequence[int]], pad: int) -> tuple[list[list[int]], list[list[int]], list[int]]:
    require(rows and all(rows), "empty token row/batch")
    widths = [len(row) for row in rows]
    maximum = max(widths)
    return (
        [[pad] * (maximum - len(row)) + list(row) for row in rows],
        [[0] * (maximum - len(row)) + [1] * len(row) for row in rows],
        widths,
    )


def extract(rows: Sequence[Sequence[int]], prompt_width: int, pad: int, eos_ids: Sequence[int]) -> list[dict[str, Any]]:
    eos = set(eos_ids)
    result = []
    for row in rows:
        continuation = list(row[prompt_width:])
        position = next((index for index, token in enumerate(continuation) if token in eos), None)
        if position is not None:
            effective = continuation[: position + 1]
        else:
            effective = list(continuation)
            while effective and effective[-1] == pad:
                effective.pop()
        result.append({
            "effective_generated_token_ids": effective,
            "native_eos_token_positions": [i for i, token in enumerate(effective) if token in eos],
            "raw_continuation_width": len(continuation),
            "trailing_batch_pad_tokens": len(continuation) - len(effective),
        })
    return result


def validate_prepared(backend: str, prepared: Mapping[str, Any]) -> None:
    allowed = {"input_ids", "attention_mask"}
    if backend == "gemma3_12b":
        allowed.add("token_type_ids")
    require(set(prepared).issubset(allowed), f"unsupported prepared keys: {sorted(prepared)}")
    require(backend != "gemma3_12b" or "token_type_ids" in prepared, "Gemma token_type_ids missing")


def prepare_batch(adapter: Any, calls: Sequence[Mapping[str, Any]], model: Mapping[str, Any], torch: Any) -> tuple[dict[str, Any], list[int], list[dict[str, Any]], int]:
    rows: list[list[int]] = []
    token_types: list[list[int]] = []
    metadata: list[dict[str, Any]] = []
    for call in calls:
        prepared = adapter.prepare_text_only_inputs(call["rendered_messages"])
        validate_prepared(model["backend_id"], prepared)
        row = tokens(prepared["input_ids"])
        if "attention_mask" in prepared:
            require(tokens(prepared["attention_mask"]) == [1] * len(row), "single-request attention mask invalid")
        if "token_type_ids" in prepared:
            types = tokens(prepared["token_type_ids"])
            require(len(types) == len(row) and all(value == 0 for value in types), "Gemma text token types invalid")
            token_types.append(types)
        rows.append(row)
        metadata.append(dict(adapter.last_native_chat_metadata))
        require(validate_runtime_template(model["backend_id"], metadata[-1], model["chat_template_interface"]) is None, "wrong chat template")
    pad = int(model["native_pad_token_id"] if model.get("native_pad_token_id") is not None else model["native_eos_token_ids"][-1])
    padded, masks, widths = left_pad(rows, pad)
    context_limit = min(8192, model.get("native_context_limit_tokens") or 8192)
    require(all(width + 64 <= context_limit for width in widths), "context limit failure")
    inputs = {
        "input_ids": torch.tensor(padded, dtype=torch.long, device=adapter._device),
        "attention_mask": torch.tensor(masks, dtype=torch.long, device=adapter._device),
    }
    if token_types:
        require(len(token_types) == len(rows), "partial Gemma token types")
        padded_types, _, type_widths = left_pad(token_types, 0)
        require(type_widths == widths, "Gemma token width mismatch")
        inputs["token_type_ids"] = torch.tensor(padded_types, dtype=torch.long, device=adapter._device)
    return inputs, widths, metadata, pad


def parse(raw: str, condition: str, request_id: str, attempt_id: str) -> tuple[dict[str, Any] | None, str | None, str | None]:
    mapped = "ZS_BINARY" if condition == "FS_BINARY" else "ZS_CONFIDENCE"
    try:
        result = parse_response_v2(
            raw,
            mapped,
            inference_call_id=request_id,
            source_attempt_id=attempt_id,
            parser_contract_sha256="ea4f1624fce63949fad4bed0885590b7130b60ab8b1526af1baa86d89b144afc",
        )
        return result.canonical_parsed_object, result.serialization_form, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def cuda_stats(torch: Any) -> dict[str, Any]:
    total = int(torch.cuda.get_device_properties(0).total_memory)
    stats = torch.cuda.memory_stats(0)
    allocated = int(torch.cuda.max_memory_allocated(0))
    reserved = int(torch.cuda.max_memory_reserved(0))
    return {
        "peak_allocated_cuda_bytes": allocated,
        "peak_reserved_cuda_bytes": reserved,
        "total_gpu_vram_bytes": total,
        "peak_allocated_fraction": allocated / total,
        "peak_reserved_fraction": reserved / total,
        "vram_headroom_fraction": 1 - reserved / total,
        "cuda_allocation_retries": int(stats.get("num_alloc_retries", 0)),
        "cuda_allocator_ooms": int(stats.get("num_ooms", 0)),
    }


def is_oom(exc: Exception, torch: Any) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).casefold()


def execute(
    adapter: Any,
    torch: Any,
    model: Mapping[str, Any],
    calls: Sequence[Mapping[str, Any]],
    batch_size: int,
    output_dir: Path,
    references: Mapping[str, Mapping[str, Any]] | None,
    phase: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    output_dir.mkdir(parents=True, exist_ok=False)
    # Candidate-level reserved-memory headroom must not include inactive cache
    # retained from an earlier cell/candidate in this long-lived model process.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    reset = getattr(torch.cuda, "reset_accumulated_memory_stats", None)
    if callable(reset):
        reset()
    rows: list[dict[str, Any]] = []
    error = None
    oom = False
    inference_seconds = 0.0
    input_tokens = 0
    generated_tokens = 0
    occupancy: list[int] = []
    batch_rates: list[float] = []
    started = time.monotonic()
    try:
        for group in chunks(calls, batch_size):
            inputs, widths, chat, pad = prepare_batch(adapter, group, model, torch)
            eos = [int(value) for value in model["native_eos_token_ids"]]
            kwargs = {"do_sample": False, "max_new_tokens": 64, "eos_token_id": eos, "pad_token_id": pad}
            group_started = time.monotonic()
            with torch.inference_mode():
                generated = adapter._model.generate(**inputs, **kwargs)
            elapsed = time.monotonic() - group_started
            inference_seconds += elapsed
            occupancy.append(len(group))
            batch_rates.append(len(group) / elapsed)
            continuation = extract(generated.detach().cpu().tolist(), len(inputs["input_ids"][0]), pad, eos)
            require(len(continuation) == len(group), "output cardinality mismatch")
            decoded = adapter._tokenizer.batch_decode(
                [item["effective_generated_token_ids"] for item in continuation],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for call, raw, token_data, width, native_chat in zip(group, decoded, continuation, widths, chat):
                attempt = f"fewshot_batchqual_{model['backend_id']}_{phase}_b{batch_size}_{call['request_id']}"
                parsed, form, parse_error = parse(str(raw), call["condition"], call["request_id"], attempt)
                reference = references.get(call["request_id"]) if references is not None else None
                comparison = None if reference is None else {
                    "generated_token_ids_equal": token_data["effective_generated_token_ids"] == reference["generated_token_ids"],
                    "raw_text_equal": str(raw) == reference["raw_response"],
                    "parsed_object_equal": parsed == reference["parsed_response"],
                    "parse_error_equal": parse_error == reference["parse_error"],
                }
                row = {
                    "schema_version": "maideup_few_shot_batching_observation_v1",
                    "phase": phase,
                    "request_id": call["request_id"],
                    "backend": model["backend_id"],
                    "condition": call["condition"],
                    "prompt_family": call["relationship_prompt_family"],
                    "batch_size": batch_size,
                    "input_token_count": width,
                    "padded_prompt_width": len(inputs["input_ids"][0]),
                    "generated_token_ids": token_data["effective_generated_token_ids"],
                    "raw_response": str(raw),
                    "raw_response_sha256": hashlib.sha256(str(raw).encode()).hexdigest(),
                    "parsed_response": parsed,
                    "serialization_form": form,
                    "parse_error": parse_error,
                    "comparison_to_batch_1": comparison,
                    "native_chat_metadata": native_chat,
                    "effective_eos_token_ids": eos,
                    "effective_pad_token_id": pad,
                    "continuation_metadata": token_data,
                }
                rows.append(row)
                input_tokens += width
                generated_tokens += len(token_data["effective_generated_token_ids"])
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        oom = is_oom(exc, torch)
        if oom:
            torch.cuda.empty_cache()
    wall = time.monotonic() - started
    ids = [row["request_id"] for row in rows]
    expected_ids = [row["request_id"] for row in calls]
    missing = sorted(set(expected_ids) - set(ids))
    duplicates = sorted(request_id for request_id, count in Counter(ids).items() if count > 1)
    alignment_errors = sum(left != right for left, right in zip(expected_ids, ids)) + abs(len(expected_ids) - len(ids))
    token_mismatches = sum(not row["comparison_to_batch_1"]["generated_token_ids_equal"] for row in rows) if references is not None else 0
    raw_mismatches = sum(not row["comparison_to_batch_1"]["raw_text_equal"] for row in rows) if references is not None else 0
    parsed_mismatches = sum(not (row["comparison_to_batch_1"]["parsed_object_equal"] and row["comparison_to_batch_1"]["parse_error_equal"]) for row in rows) if references is not None else 0
    memory = cuda_stats(torch)
    allocator_unstable = memory["cuda_allocation_retries"] > 0 or memory["cuda_allocator_ooms"] > 0
    qualified = (
        error is None and not oom and len(rows) == len(calls) and not missing and not duplicates
        and alignment_errors == 0 and token_mismatches == 0 and raw_mismatches == 0
        and parsed_mismatches == 0 and memory["peak_reserved_fraction"] <= 0.85 and not allocator_unstable
    )
    measurement = {
        "schema_version": "maideup_few_shot_batching_measurement_v1",
        "phase": phase,
        "backend": model["backend_id"],
        "condition": calls[0]["condition"],
        "prompt_family": calls[0]["relationship_prompt_family"],
        "batch_size": batch_size,
        "requests_expected": len(calls),
        "requests_observed": len(rows),
        "missing_requests": missing,
        "duplicate_requests": duplicates,
        "request_alignment_errors": alignment_errors,
        "token_id_mismatches": token_mismatches,
        "raw_text_mismatches": raw_mismatches,
        "parsed_output_mismatches": parsed_mismatches,
        "reference_parser_invalid_count": sum(reference["parse_error"] is not None for reference in references.values()) if references is not None else None,
        "candidate_parser_invalid_count": sum(row["parse_error"] is not None for row in rows),
        "inference_seconds": inference_seconds,
        "wall_seconds": wall,
        "requests_per_second": len(rows) / inference_seconds if inference_seconds else None,
        "generated_tokens_per_second": generated_tokens / inference_seconds if inference_seconds else None,
        "input_tokens_per_second": input_tokens / inference_seconds if inference_seconds else None,
        "average_batch_occupancy": statistics.mean(occupancy) if occupancy else None,
        "padding_overhead_fraction": 1 - input_tokens / sum(row["padded_prompt_width"] for row in rows) if rows else None,
        "batch_rate_coefficient_of_variation": statistics.stdev(batch_rates) / statistics.mean(batch_rates) if len(batch_rates) > 1 else None,
        "input_token_minimum": min((row["input_token_count"] for row in rows), default=None),
        "input_token_maximum": max((row["input_token_count"] for row in rows), default=None),
        "generated_tokens": generated_tokens,
        "oom": oom,
        "error": error,
        "allocator_instability": allocator_unstable,
        **memory,
        "host_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "qualified": qualified,
    }
    with (output_dir / "observations.jsonl").open("xb") as stream:
        for row in rows:
            stream.write(canonical(row))
    write_json(output_dir / "measurement.json", measurement)
    references_out = {
        row["request_id"]: {
            "generated_token_ids": row["generated_token_ids"],
            "raw_response": row["raw_response"],
            "parsed_response": row["parsed_response"],
            "parse_error": row["parse_error"],
        }
        for row in rows
    }
    return measurement, references_out


def percentile(values: Sequence[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def profile_tokens(adapter: Any, model: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_language: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for row in rows:
        prepared = adapter.prepare_text_only_inputs(row["rendered_messages"])
        validate_prepared(model["backend_id"], prepared)
        width = len(tokens(prepared["input_ids"]))
        grouped[(row["condition"], row["relationship_prompt_family"])].append({"request_id": row["request_id"], "tokens": width})
        by_language[(row["condition"], row["relationship_prompt_family"], row["language"])].append(width)
    cells = {}
    for key, observations in sorted(grouped.items()):
        values = [row["tokens"] for row in observations]
        cells["/".join(key)] = {
            "count": len(values), "minimum": min(values), "p25": percentile(values, .25),
            "median": percentile(values, .50), "p75": percentile(values, .75),
            "p90": percentile(values, .90), "p95": percentile(values, .95),
            "p99": percentile(values, .99), "maximum": max(values),
            "maximum_request_id": max(observations, key=lambda row: (row["tokens"], row["request_id"]))["request_id"],
        }
    language = {
        "/".join(key): {"count": len(values), "p95": percentile(values, .95), "maximum": max(values)}
        for key, values in sorted(by_language.items())
    }
    return {"schema_version": "maideup_few_shot_token_length_profile_v1", "backend": model["backend_id"], "cells": cells, "by_language": language}


def warm_up(adapter: Any, torch: Any, model: Mapping[str, Any], call: Mapping[str, Any]) -> None:
    inputs, _, _, pad = prepare_batch(adapter, [call], model, torch)
    kwargs = {"do_sample": False, "max_new_tokens": 64, "eos_token_id": model["native_eos_token_ids"], "pad_token_id": pad}
    with torch.inference_mode():
        adapter._model.generate(**inputs, **kwargs)
    torch.cuda.synchronize()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--output-root", type=Path, default=QUAL_ROOT)
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    require(job_id is not None and os.environ.get("CUDA_VISIBLE_DEVICES") not in {None, "", "NoDevFiles"}, "GPU SLURM allocation required")
    backend_root = args.output_root / "runs" / args.backend
    require(not backend_root.exists(), f"output exists: {backend_root}")
    backend_root.mkdir(parents=True)
    manifest = json.loads((args.output_root / "panel_manifest.json").read_text())
    require(sha256_file(args.output_root / "qualification_panel.jsonl") == manifest["qualification_panel_sha256"], "qualification panel hash mismatch")
    require(sha256_file(args.output_root / "token_profile_panel.jsonl") == manifest["token_profile_panel_sha256"], "profile panel hash mismatch")
    fingerprint = json.loads((args.output_root / "fingerprints" / f"{args.backend}.json").read_text())
    require(fingerprint.get("slurm_job_id") == job_id and fingerprint.get("verified_this_job") is True, "same-job fingerprint verification missing")
    models = json.loads((RUNTIME / "model_contract.json").read_text())["models"]
    model = next(row for row in models if row["backend_id"] == args.backend)
    require(fingerprint["backend_fingerprint_sha256"] == model["model_fingerprint_sha256"], "model fingerprint differs from few-shot contract")
    panel = [row for row in load_jsonl(args.output_root / "qualification_panel.jsonl") if row["judge_backend"] == args.backend]
    profile_panel = [row for row in load_jsonl(args.output_root / "token_profile_panel.jsonl") if row["judge_backend"] == args.backend]
    require(len(panel) == 4 * 32, "backend qualification panel cardinality mismatch")

    import run_maideup_generation as generation_v1
    import run_maideup_generation_v4 as generation_v4
    import validate_generation_model_registry_v2 as registry_v2
    torch = __import__("torch")
    require(torch.cuda.is_available(), "CUDA unavailable")
    definitions = generation_v4.resolve_adapter_definitions(registry_v2.load_registry(generation_v4.REGISTRY_PATH))
    adapter = generation_v4.BackendAdapterV4(
        definitions[args.backend],
        generation_v4.load_json(generation_v4.RUNTIME_CONFIG_PATH),
        generation_v1.load_json(generation_v1.DECODING_CONFIG_PATH),
        model["model_fingerprint_sha256"],
        native_chat_config=generation_v4.load_json(generation_v4.NATIVE_CHAT_CONFIG_PATH),
        fingerprints_verified=True,
    )
    load_started = time.monotonic()
    adapter.load()
    load_seconds = time.monotonic() - load_started
    token_profile = profile_tokens(adapter, model, profile_panel)
    write_json(backend_root / "token_length_profile.json", token_profile)
    warm_up(adapter, torch, model, panel[0])
    results: list[dict[str, Any]] = []
    decisions: dict[str, Any] = {}
    for condition in CONDITIONS:
        for family in FAMILIES:
            cell_name = f"{condition}__{family}"
            calls = [row for row in panel if row["condition"] == condition and row["relationship_prompt_family"] == family]
            calls.sort(key=lambda row: hashlib.sha256(f"maideup_few_shot_batchqual_execution_order_v1\0{row['request_id']}".encode()).hexdigest())
            require(len(calls) == 32, f"cell panel cardinality mismatch: {cell_name}")
            b1, references = execute(adapter, torch, model, calls, 1, backend_root / cell_name / "batch_1", None, "EQUIVALENCE_THROUGHPUT")
            require(b1["qualified"], f"batch-1 reference failed: {cell_name}")
            results.append(b1)
            passing = [1]
            previous = b1
            candidates = [2, 4, 8, 16]
            for size in candidates:
                measurement, _ = execute(adapter, torch, model, calls, size, backend_root / cell_name / f"batch_{size}", references, "EQUIVALENCE_THROUGHPUT")
                results.append(measurement)
                if not measurement["qualified"]:
                    break
                passing.append(size)
                previous = measurement
            if passing[-1] == 16:
                b16 = next(row for row in results if row["condition"] == condition and row["prompt_family"] == family and row["batch_size"] == 16 and row["phase"] == "EQUIVALENCE_THROUGHPUT")
                b8 = next(row for row in results if row["condition"] == condition and row["prompt_family"] == family and row["batch_size"] == 8 and row["phase"] == "EQUIVALENCE_THROUGHPUT")
                gain = b16["requests_per_second"] / b8["requests_per_second"] - 1
                if b16["peak_reserved_fraction"] <= .70 and gain >= .10 and not b16["allocator_instability"]:
                    b32, _ = execute(adapter, torch, model, calls, 32, backend_root / cell_name / "batch_32", references, "EQUIVALENCE_THROUGHPUT")
                    results.append(b32)
                    if b32["qualified"]:
                        passing.append(32)
            maximum = passing[-1]
            recommended = maximum
            if len(passing) >= 2:
                latest = next(row for row in results if row["condition"] == condition and row["prompt_family"] == family and row["batch_size"] == maximum and row["phase"] == "EQUIVALENCE_THROUGHPUT")
                prior_size = passing[-2]
                prior = next(row for row in results if row["condition"] == condition and row["prompt_family"] == family and row["batch_size"] == prior_size and row["phase"] == "EQUIVALENCE_THROUGHPUT")
                gain = latest["requests_per_second"] / prior["requests_per_second"] - 1
                materially_more_memory = latest["peak_reserved_fraction"] - prior["peak_reserved_fraction"] >= .05 or (prior["peak_reserved_fraction"] and latest["peak_reserved_fraction"] / prior["peak_reserved_fraction"] - 1 >= .10)
                if gain < 0 or (gain < .10 and materially_more_memory):
                    recommended = prior_size
            token_width = {}
            for call in calls:
                prepared = adapter.prepare_text_only_inputs(call["rendered_messages"])
                token_width[call["request_id"]] = len(tokens(prepared["input_ids"]))
            stress_calls = sorted(calls, key=lambda row: (-token_width[row["request_id"]], row["request_id"]))[:16]
            stress_references = {row["request_id"]: references[row["request_id"]] for row in stress_calls}
            stress, _ = execute(adapter, torch, model, stress_calls, recommended, backend_root / cell_name / f"stress_batch_{recommended}", stress_references, "UPPER_TAIL_STRESS")
            results.append(stress)
            if not stress["qualified"]:
                fallback = [size for size in passing if size < recommended]
                recommended = fallback[-1] if fallback else 1
                stress, _ = execute(adapter, torch, model, stress_calls, recommended, backend_root / cell_name / f"stress_fallback_batch_{recommended}", stress_references, "UPPER_TAIL_STRESS_FALLBACK")
                results.append(stress)
            repeat_calls = calls[:8]
            repeat_references = {row["request_id"]: references[row["request_id"]] for row in repeat_calls}
            repeat, _ = execute(adapter, torch, model, repeat_calls, recommended, backend_root / cell_name / f"reproducibility_batch_{recommended}", repeat_references, "REPRODUCIBILITY_SPOT_CHECK")
            results.append(repeat)
            decisions[cell_name] = {
                "maximum_passing_batch_size": maximum,
                "recommended_batch_size": recommended,
                "candidate_batch_sizes_passing": passing,
                "upper_tail_stress_pass": stress["qualified"],
                "reproducibility_pass": repeat["qualified"],
                "highest_stress_input_tokens": stress["input_token_maximum"],
                "effective_eos_token_ids": [int(value) for value in model["native_eos_token_ids"]],
            }
    adapter.unload()
    passed = all(row["upper_tail_stress_pass"] and row["reproducibility_pass"] for row in decisions.values())
    summary = {
        "schema_version": "maideup_few_shot_batching_backend_summary_v1",
        "backend": args.backend,
        "slurm_job_id": job_id,
        "gpu_name": torch.cuda.get_device_name(0),
        "model_load_seconds": load_seconds,
        "effective_eos_token_ids": [int(value) for value in model["native_eos_token_ids"]],
        "pangea_text_only_path": args.backend == "pangea_7b",
        "cells": decisions,
        "measurements": results,
        "status": "PASS" if passed else "FAIL",
        "production_authorized": False,
    }
    write_json(backend_root / "backend_summary.json", summary)
    print(json.dumps({"backend": args.backend, "status": summary["status"], "cells": decisions}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
