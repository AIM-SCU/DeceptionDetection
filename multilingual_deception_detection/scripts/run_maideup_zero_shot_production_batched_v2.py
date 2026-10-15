#!/usr/bin/env python3
"""Run or safely resume one production shard with frozen qualified batching."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import resource
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import run_maideup_zero_shot_production_shard_v1 as v1
from maideup_llm_judge_protocol_v1 import (
    render_zero_shot_messages,
    scientific_hash,
)
from maideup_llm_judge_serialization_v2 import SerializationV2Error, parse_response_v2
from reconcile_maideup_zero_shot_canary_v2 import validate_runtime_template
from run_maideup_judge_batching_qualification_v1 import (
    chunks,
    extract_continuations,
    prepare_batch,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "reports/maideup_llm_judge_zero_shot_production_v1"
CONFIG_ROOT = (
    ROOT / "configs/judge/maideup_llm_judge_zero_shot_production_batched_v2"
)
PROTOCOL = CONFIG_ROOT / "production_protocol_v2.json"
BATCH_REGISTRY = CONFIG_ROOT / "batch_registry_v2.json"
EXECUTION_LAYER_VERSION = "maideup_zero_shot_production_batched_v2"

BACKENDS = v1.BACKENDS
ZERO_SHOT_CONDITIONS = v1.ZERO_SHOT_CONDITIONS
ProductionRuntimeError = v1.ProductionRuntimeError
require = v1.require
atomic_json = v1.atomic_json
append_attempt = v1.append_attempt
expected_calls = v1.expected_calls
resume_state = v1.resume_state
jsonl = v1.jsonl


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_batch_registry(path: Path = BATCH_REGISTRY) -> dict[str, Any]:
    registry = json.loads(path.read_text())
    require(
        registry.get("schema_version")
        == "maideup_zero_shot_production_batch_registry_v2",
        "wrong batch registry schema",
    )
    require(set(registry.get("backends", {})) == set(BACKENDS), "batch registry backend mismatch")
    for backend, record in registry["backends"].items():
        size = record.get("selected_batch_size")
        require(type(size) is int and size >= 1, f"invalid batch size for {backend}")
        evidence = ROOT / record["qualification_summary_path"]
        require(sha256_file(evidence) == record["qualification_summary_sha256"], f"qualification evidence mismatch: {backend}")
        summary = json.loads(evidence.read_text())
        recommendation = summary.get("recommendation", {})
        require(summary.get("status") == "PASS", f"qualification is not PASS: {backend}")
        require(recommendation.get("selected_batch_size_after_live_measurement") == size, f"qualified batch selection mismatch: {backend}")
        require(recommendation.get("length_stress_safe") is True, f"length stress is not safe: {backend}")
    return registry


def qualified_batch_size(registry: Mapping[str, Any], backend: str) -> int:
    require(backend in registry["backends"], f"backend absent from batch registry: {backend}")
    return int(registry["backends"][backend]["selected_batch_size"])


def validate_configured_batch_size(
    registry: Mapping[str, Any], backend: str, configured: int
) -> None:
    selected = qualified_batch_size(registry, backend)
    require(configured == selected, f"unqualified configured batch size for {backend}: {configured}; expected {selected}")


def execution_id(backend: str, condition: str, shard_id: int, job_id: str) -> str:
    payload = {
        "backend": backend,
        "condition": condition,
        "execution_layer_version": EXECUTION_LAYER_VERSION,
        "shard_id": shard_id,
        "slurm_job_id": job_id,
    }
    return f"execution_{scientific_hash('maideup_zero_shot_production_execution_v2', payload)}"


def attempt_id(
    call_id: str, attempt_number: int, current_execution_id: str
) -> str:
    payload = {
        "scientific_call_id": call_id,
        "attempt_number": attempt_number,
        "execution_id": current_execution_id,
    }
    return f"attempt_{scientific_hash('maideup_zero_shot_production_attempt_v2', payload)}"


def batch_execution_id(
    current_execution_id: str, batch_ordinal: int, call_ids: Sequence[str]
) -> str:
    payload = {
        "execution_id": current_execution_id,
        "batch_ordinal": batch_ordinal,
        "scientific_call_ids": list(call_ids),
    }
    return f"batch_{scientific_hash('maideup_zero_shot_production_batch_v2', payload)}"


def validate_run_metadata(
    metadata: Mapping[str, Any],
    backend: str,
    condition: str,
    shard_id: int,
    job_id: str,
    model_hash: str,
    science_config: Mapping[str, Any],
    registry: Mapping[str, Any],
) -> None:
    require(metadata.get("all_assets_verified_this_job") is True, "same-job verification missing")
    require(metadata.get("slurm_job_id") == job_id, "same-job verification mismatch")
    require(metadata.get("backend") == backend and metadata.get("condition") == condition and metadata.get("shard_id") == shard_id, "run metadata topology mismatch")
    require(metadata.get("prompt_sha256") == science_config["frozen_inputs"][f"{condition}_prompt_sha256"], "prompt hash mismatch")
    require(metadata.get("parser_contract_sha256") == science_config["serialization_v2"]["parser_contract_sha256"], "parser contract mismatch")
    require(metadata.get("serialization_contract_sha256") == science_config["serialization_v2"]["serialization_contract_sha256"], "serialization contract mismatch")
    require(metadata.get("model_fingerprint_sha256") == model_hash, "model fingerprint mismatch")
    require(metadata.get("execution_layer_version") == EXECUTION_LAYER_VERSION, "wrong execution layer")
    require(metadata.get("execution_id") == execution_id(backend, condition, shard_id, job_id), "execution identity mismatch")
    require(metadata.get("qualified_batching_execution_layer") is True, "wrong execution layer mode")
    configured = metadata.get("configured_batch_size")
    require(type(configured) is int, "run metadata lacks configured batch size")
    validate_configured_batch_size(registry, backend, configured)
    require(metadata.get("single_example_inference") is (configured == 1), "single-example mode mismatch")
    require(metadata.get("batching") is (configured > 1), "batching mode mismatch")
    require(metadata.get("batch_registry_sha256") == sha256_file(BATCH_REGISTRY), "batch registry hash mismatch")
    protocol = json.loads(PROTOCOL.read_text())
    require(
        metadata.get("batching_implementation_sha256")
        == protocol["qualified_batching_implementation"]["sha256"],
        "batching implementation hash mismatch",
    )
    require(
        metadata.get("production_runner_sha256")
        == protocol["production_runner"]["sha256"],
        "production runner hash mismatch",
    )


def _single_generation(
    adapter: Any,
    torch: Any,
    model: Mapping[str, Any],
    messages: Sequence[Mapping[str, str]],
) -> list[dict[str, Any]]:
    inputs = adapter.prepare_text_only_inputs(messages)
    problem = validate_runtime_template(
        model["backend_id"],
        adapter.last_native_chat_metadata,
        model["chat_template_interface"],
    )
    require(problem is None, str(problem))
    input_ids = v1._tokens(inputs["input_ids"])
    require(
        len(input_ids) + 64
        <= min(8192, model.get("native_context_limit_tokens") or 8192),
        "context_limit_failure",
    )
    eos_ids = [int(value) for value in model["native_eos_token_ids"]]
    pad_id = model.get("native_pad_token_id")
    kwargs: dict[str, Any] = {
        "do_sample": False,
        "max_new_tokens": 64,
        "eos_token_id": eos_ids,
    }
    if pad_id is not None:
        kwargs["pad_token_id"] = int(pad_id)
    with torch.inference_mode():
        generated = adapter._model.generate(**inputs, **kwargs)
    effective = v1._tokens(generated)[len(input_ids) :]
    if pad_id is not None:
        while effective and effective[-1] == int(pad_id):
            effective.pop()
    eos_positions = [
        index for index, token in enumerate(effective) if token in set(eos_ids)
    ]
    raw = adapter._tokenizer.decode(
        effective,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return [
        {
            "raw_response": str(raw),
            "generated_token_ids": effective,
            "input_token_count": len(input_ids),
            "native_eos_token_positions": eos_positions,
            "output_truncated": len(effective) == 64 and not eos_positions,
            "native_chat_metadata": dict(adapter.last_native_chat_metadata),
            "effective_generation_kwargs": kwargs,
            "continuation": None,
        }
    ]


def generate_call_batch(
    adapter: Any,
    torch: Any,
    model: Mapping[str, Any],
    calls: Sequence[Mapping[str, Any]],
    configured_batch_size: int,
) -> list[dict[str, Any]]:
    require(1 <= len(calls) <= configured_batch_size, "invalid actual batch size")
    if configured_batch_size == 1:
        require(len(calls) == 1, "batch-1 path received multiple calls")
        return _single_generation(adapter, torch, model, calls[0]["messages"])
    inputs, widths, chat_metadata, pad_id = prepare_batch(adapter, calls, model, torch)
    eos_ids = [int(value) for value in model["native_eos_token_ids"]]
    kwargs = {
        "do_sample": False,
        "max_new_tokens": 64,
        "eos_token_id": eos_ids,
        "pad_token_id": pad_id,
    }
    with torch.inference_mode():
        generated = adapter._model.generate(**inputs, **kwargs)
    continuations = extract_continuations(
        generated.detach().cpu().tolist(),
        len(inputs["input_ids"][0]),
        pad_id,
        eos_ids,
    )
    require(len(continuations) == len(calls), "batch output cardinality mismatch")
    decoded = adapter._tokenizer.batch_decode(
        [row["effective_generated_token_ids"] for row in continuations],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    require(len(decoded) == len(calls), "decoded output cardinality mismatch")
    results = []
    for raw, token_data, width, chat in zip(
        decoded, continuations, widths, chat_metadata, strict=True
    ):
        effective = token_data["effective_generated_token_ids"]
        eos_positions = token_data["native_eos_token_positions"]
        results.append(
            {
                "raw_response": str(raw),
                "generated_token_ids": effective,
                "input_token_count": width,
                "native_eos_token_positions": eos_positions,
                "output_truncated": len(effective) == 64 and not eos_positions,
                "native_chat_metadata": chat,
                "effective_generation_kwargs": kwargs,
                "continuation": token_data,
            }
        )
    return results


def _load_pending_sources(
    calls: Mapping[str, Mapping[str, Any]],
    pending: set[str],
    source_path: Path,
) -> dict[str, dict[str, Any]]:
    needed = {
        calls[call_id]["review"]["review_record_id"] for call_id in pending
    }
    sources = {
        row["record_id"]: row for row in jsonl(source_path) if row["record_id"] in needed
    }
    require(set(sources) == needed, "pending review source rows are missing")
    return sources


def _base_attempt(
    *,
    call_id: str,
    attempt_number: int,
    metadata: Mapping[str, Any],
    backend: str,
    condition: str,
    shard_id: int,
    job_id: str,
    current_execution_id: str,
    configured_batch_size: int,
    actual_batch_size: int,
    batch_ordinal: int,
    batch_member_index: int,
    current_batch_execution_id: str,
    batch_call_ids: Sequence[str],
) -> dict[str, Any]:
    return {
        "schema_version": "maideup_zero_shot_production_attempt_v2",
        "execution_layer_version": EXECUTION_LAYER_VERSION,
        "execution_id": current_execution_id,
        "scientific_call_id": call_id,
        "attempt_id": attempt_id(call_id, attempt_number, current_execution_id),
        "attempt_number": attempt_number,
        "slurm_job_id": job_id,
        "backend": backend,
        "condition": condition,
        "shard_id": shard_id,
        "configured_batch_size": configured_batch_size,
        "actual_batch_size": actual_batch_size,
        "batch_ordinal": batch_ordinal,
        "batch_member_index": batch_member_index,
        "batch_execution_id": current_batch_execution_id,
        "batch_scientific_call_ids": list(batch_call_ids),
        "batch_registry_sha256": metadata["batch_registry_sha256"],
        "batching_implementation_sha256": metadata[
            "batching_implementation_sha256"
        ],
        "production_runner_sha256": metadata["production_runner_sha256"],
        "prompt_sha256": metadata["prompt_sha256"],
        "serialization_contract_sha256": metadata["serialization_contract_sha256"],
        "parser_contract_sha256": metadata["parser_contract_sha256"],
        "model_fingerprint_sha256": metadata["model_fingerprint_sha256"],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    job_id = os.environ.get("SLURM_JOB_ID")
    require(job_id is not None and os.environ.get("CUDA_VISIBLE_DEVICES") not in {None, "", "NoDevFiles"}, "production inference requires a GPU SLURM allocation")
    require(os.environ.get("BACKEND") == args.backend and os.environ.get("CONDITION") == args.condition, "environment topology mismatch")
    registry = load_batch_registry()
    configured_batch_size = qualified_batch_size(registry, args.backend)
    validate_configured_batch_size(registry, args.backend, configured_batch_size)
    shard_root = args.output_root / args.condition / args.backend / f"shard_{args.shard_id:02d}"
    execution_root = shard_root / "executions" / job_id
    metadata = json.loads((execution_root / "run_metadata.json").read_text())
    calls, models, prompts, _ = expected_calls(args.backend, args.condition, args.shard_id)
    science_config = json.loads(v1.CONFIG.read_text())
    validate_run_metadata(metadata, args.backend, args.condition, args.shard_id, job_id, models[args.backend]["model_fingerprint_sha256"], science_config, registry)
    current_execution_id = execution_id(args.backend, args.condition, args.shard_id, job_id)
    attempts_path = shard_root / "attempts.jsonl"
    lock_path = shard_root / ".writer.lock"
    started = time.monotonic()
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ProductionRuntimeError("another writer owns this shard") from exc
        old_rows = list(jsonl(attempts_path)) if attempts_path.exists() else []
        state = resume_state(old_rows, set(calls), args.backend, args.condition, args.shard_id)
        pending = {call_id for call_id, (action, _) in state.items() if action == "run"}
        adapter: Any = None
        torch: Any = None
        load_error: str | None = None
        if pending:
            try:
                import run_maideup_generation as generation_v1
                import run_maideup_generation_v4 as generation_v4
                import validate_generation_model_registry_v2 as registry_v2

                torch = __import__("torch")
                require(torch.cuda.is_available(), "CUDA unavailable")
                definitions = generation_v4.resolve_adapter_definitions(
                    registry_v2.load_registry(generation_v4.REGISTRY_PATH)
                )
                model = models[args.backend]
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
            except Exception as exc:
                load_error = f"{type(exc).__name__}: {exc}"
        source_path = ROOT / science_config["frozen_inputs"]["review_source"]["path"]
        sources = _load_pending_sources(calls, pending, source_path)
        pending_items = []
        for call_id, expected in calls.items():
            if call_id not in pending:
                continue
            source = sources[expected["review"]["review_record_id"]]
            require(hashlib.sha256(source["rendered_review_text"].encode()).hexdigest() == expected["review"]["review_text_sha256"], "review text hash mismatch")
            messages = render_zero_shot_messages(
                ROOT / prompts[args.condition]["path"],
                source["rendered_review_text"],
                prompts[args.condition]["raw_sha256"],
            )
            pending_items.append(
                {"call_id": call_id, "condition": args.condition, "messages": messages}
            )
        written = 0
        batches_completed = 0
        with attempts_path.open("ab") as stream:
            for batch_ordinal, group in enumerate(
                chunks(pending_items, configured_batch_size), start=1
            ):
                group = list(group)
                call_ids = [row["call_id"] for row in group]
                actual_batch_size = len(group)
                current_batch_id = batch_execution_id(
                    current_execution_id, batch_ordinal, call_ids
                )
                batch_started = time.monotonic()
                generation_error = load_error
                generated_rows: list[dict[str, Any]] = []
                if generation_error is None:
                    try:
                        generated_rows = generate_call_batch(
                            adapter,
                            torch,
                            models[args.backend],
                            group,
                            configured_batch_size,
                        )
                    except Exception as exc:
                        generation_error = f"{type(exc).__name__}: {exc}"
                batch_elapsed = time.monotonic() - batch_started
                require(generation_error is not None or len(generated_rows) == actual_batch_size, "generation result mapping mismatch")
                for member_index, call in enumerate(group):
                    call_id = call["call_id"]
                    number = state[call_id][1]
                    base = _base_attempt(
                        call_id=call_id,
                        attempt_number=number,
                        metadata=metadata,
                        backend=args.backend,
                        condition=args.condition,
                        shard_id=args.shard_id,
                        job_id=job_id,
                        current_execution_id=current_execution_id,
                        configured_batch_size=configured_batch_size,
                        actual_batch_size=actual_batch_size,
                        batch_ordinal=batch_ordinal,
                        batch_member_index=member_index,
                        current_batch_execution_id=current_batch_id,
                        batch_call_ids=call_ids,
                    )
                    if generation_error is not None:
                        row = {
                            **base,
                            "status": "infrastructure_failure",
                            "raw_response": None,
                            "raw_response_sha256": None,
                            "error": generation_error,
                        }
                    else:
                        generated_row = generated_rows[member_index]
                        raw = generated_row["raw_response"]
                        raw_hash = hashlib.sha256(raw.encode()).hexdigest()
                        common = {
                            **base,
                            **generated_row,
                            "raw_response_sha256": raw_hash,
                            "generated_token_count": len(
                                generated_row["generated_token_ids"]
                            ),
                        }
                        if generated_row["output_truncated"]:
                            row = {
                                **common,
                                "status": "model_invalid",
                                "parsed_response": None,
                                "serialization_form": None,
                                "parsing_artifact_id": None,
                                "invalid_reason_category": "output_truncation",
                                "invalid_reason": "generation reached max_new_tokens without native EOS",
                            }
                        else:
                            try:
                                parsed = parse_response_v2(
                                    raw,
                                    args.condition,
                                    inference_call_id=call_id,
                                    source_attempt_id=base["attempt_id"],
                                    serialization_contract_sha256=metadata[
                                        "serialization_contract_sha256"
                                    ],
                                    parser_contract_sha256=metadata[
                                        "parser_contract_sha256"
                                    ],
                                )
                                row = {
                                    **common,
                                    "status": "completed_valid",
                                    "parsed_response": parsed.canonical_parsed_object,
                                    "serialization_form": parsed.serialization_form,
                                    "parsing_artifact_id": parsed.parsing_artifact_id,
                                    "selected_json_text_sha256": parsed.selected_json_text_sha256,
                                }
                            except SerializationV2Error as exc:
                                row = {
                                    **common,
                                    "status": "model_invalid",
                                    "parsed_response": None,
                                    "serialization_form": None,
                                    "parsing_artifact_id": None,
                                    "invalid_reason_category": exc.reason_category,
                                    "invalid_reason": str(exc),
                                }
                            except Exception as exc:
                                row = {
                                    **common,
                                    "status": "infrastructure_failure",
                                    "parsed_response": None,
                                    "serialization_form": None,
                                    "parsing_artifact_id": None,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                    row["elapsed_seconds"] = batch_elapsed
                    row["elapsed_scope"] = "shared batch generation elapsed; identical for all members of this batch"
                    written += 1
                    append_attempt(stream, row, durable=False)
                stream.flush()
                os.fsync(stream.fileno())
                batches_completed += 1
                atomic_json(
                    shard_root / "progress.json",
                    {
                        "schema_version": "maideup_zero_shot_production_batch_progress_v2",
                        "execution_id": current_execution_id,
                        "job_id": job_id,
                        "attempt_rows_before": len(old_rows),
                        "attempt_rows_written": written,
                        "batches_durably_persisted": batches_completed,
                        "last_batch_execution_id": current_batch_id,
                        "last_scientific_call_id": call_ids[-1],
                    },
                )
        if adapter is not None:
            adapter.unload()
        all_rows = list(jsonl(attempts_path))
        final_state = resume_state(all_rows, set(calls), args.backend, args.condition, args.shard_id)
        status_counts = Counter(row["status"] for row in all_rows)
        terminal_count = sum(action == "skip" for action, _ in final_state.values())
        pending_count = len(calls) - terminal_count
        summary = {
            "schema_version": "maideup_zero_shot_production_shard_summary_v2",
            "execution_layer_version": EXECUTION_LAYER_VERSION,
            "execution_id": current_execution_id,
            "configured_batch_size": configured_batch_size,
            "backend": args.backend,
            "condition": args.condition,
            "shard_id": args.shard_id,
            "expected": len(calls),
            "terminal": terminal_count,
            "pending": pending_count,
            "attempt_rows": len(all_rows),
            "attempt_rows_written_this_job": written,
            "batches_durably_persisted_this_job": batches_completed,
            "status_counts": dict(sorted(status_counts.items())),
            "performance_metrics_computed": False,
            "status": "COMPLETE" if pending_count == 0 else "INCOMPLETE",
        }
        atomic_json(shard_root / "progress.json", summary)
        atomic_json(shard_root / "shard_summary.json", summary)
        atomic_json(
            execution_root / "termination.json",
            {
                **summary,
                "elapsed_seconds": time.monotonic() - started,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "unmanaged_child_or_background_processes": False,
            },
        )
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--condition", choices=ZERO_SHOT_CONDITIONS, required=True)
    parser.add_argument("--shard-id", type=int, choices=range(8), required=True)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    try:
        report = run(args)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
