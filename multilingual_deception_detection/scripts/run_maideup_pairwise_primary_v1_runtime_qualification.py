#!/usr/bin/env python3
"""SLURM-only tokenizer sweeps and non-scientific native inference evidence.

ML packages are imported only after the allocation guard. B=1 sampling is
unmodified native Transformers. Candidates intercept only native multinomial
draws, retaining one seeded CUDA stream per example and all native generation
logits processors, cache, position, EOS, and stopping behavior.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import build_maideup_pairwise_primary_v1_trials as c4
import build_maideup_pairwise_primary_v1_qualification_suite as suite
import maideup_pairwise_primary_v1_protocol as p
from maideup_pairwise_primary_v1_protocol import require

ROOT = suite.ROOT
REPORT = ROOT / suite.REPORT_REL


def tensor_hash(value):
    return p.text_sha(p.compact_json(value.detach().cpu().tolist()))


def values_hash(value):
    return p.text_sha(p.compact_json(value))


def allocation_guard():
    require(os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES"),
            "model/tokenizer qualification requires a SLURM GPU allocation")
    require(os.environ.get("SLURMD_NODENAME") or os.environ.get("SLURM_JOB_NODELIST"), "compute node identity missing")


def qualification_flag(row):
    return dict(row, schema_version="maideup_pairwise_primary_qualification_evidence_v1",
                experiment_id=p.EXPERIMENT_ID, scientific_use=False, qualification_only=True)


def registry_model(backend):
    registry = c4.read_json(ROOT / c4.CONFIG_REL / "judge_runtime_registry_v1.json")
    judge = next(j for j in registry["judges"] if j["canonical_backend_id"] == backend)
    return judge, judge["model_binding"]


def verify_fingerprint(backend, directory):
    path = directory / "fingerprint_verification.json"
    command = [sys.executable, "-B", str(ROOT / "scripts/verify_maideup_judge_backend_fingerprint_v1.py"),
               "--backend", backend, "--output", str(path)]
    result = subprocess.run(command, capture_output=True, text=True)
    c4.write_json(directory / "fingerprint_command.json", {"command": command, "returncode": result.returncode,
                                                            "stdout": result.stdout, "stderr": result.stderr})
    require(result.returncode == 0, "checkpoint fingerprint verification failed: " + result.stdout + result.stderr)
    record = c4.read_json(path)
    require(record["verified_this_job"] is True and record["slurm_job_id"] == os.environ["SLURM_JOB_ID"], "fingerprint verification identity")
    require(record["backend_fingerprint_sha256"] == registry_model(backend)[1]["model_fingerprint_sha256"], "fingerprint drift")
    return record


def machine_metadata(torch, transformers, model):
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]
    result = subprocess.run(["nvidia-smi", "--id=" + visible,
                             "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True)
    fields = [x.strip() for x in result.stdout.strip().split(",")]
    require(len(fields) == 4, "GPU identity query")
    props = torch.cuda.get_device_properties(0)
    return {"torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "cuda_version": torch.version.cuda, "driver_version": fields[2], "gpu_model": fields[1],
            "gpu_uuid": fields[0], "gpu_total_vram_bytes": props.total_memory,
            "slurm_job_id": os.environ["SLURM_JOB_ID"], "cuda_device": "cuda:0",
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "model_id": model["repository"], "local_checkpoint": model["local_path"],
            "model_fingerprint_sha256": model["model_fingerprint_sha256"],
            "dtype": model["runtime_dtype"], "tokenizer_class": model["tokenizer_class"],
            "tokenizer_config_sha256": model["tokenizer_config_sha256"],
            "chat_template_source": model["chat_template_source"],
            "chat_template_sha256": model["chat_template_value_sha256"],
            "qualification_contract_sha256": suite.verify_implementation(),
            "repository_revision": model["repository_revision"]}


def supported_context(model):
    config = c4.read_json(Path(model["local_path"]) / "config.json")
    text_config = config.get("text_config", config)
    limits = []
    for location, obj in (("config.json", config), ("config.json:text_config", text_config)):
        value = obj.get("max_position_embeddings")
        if type(value) is int and 64 < value < 10**8:
            limits.append({"basis": location + ":max_position_embeddings", "tokens": value})
    tokenizer_config = c4.read_json(Path(model["local_path"]) / "tokenizer_config.json")
    value = tokenizer_config.get("model_max_length")
    if type(value) is int and 64 < value < 10**8:
        limits.append({"basis": "tokenizer_config.json:model_max_length (finite)", "tokens": value})
    if not limits:
        allocation_guard()
        from transformers import AutoConfig
        realized = AutoConfig.from_pretrained(model["local_path"], local_files_only=True, trust_remote_code=False)
        text = getattr(realized, "text_config", realized)
        value = getattr(text, "max_position_embeddings", None)
        require(type(value) is int and 64 < value < 10**8, "STOP: no authoritative finite realized context limit")
        module = sys.modules[type(text).__module__]
        source_path = Path(module.__file__)
        limits.append({"basis": "realized native AutoConfig.text_config:max_position_embeddings (installed class default when omitted from JSON)",
                       "tokens": value, "configuration_class": type(text).__name__,
                       "configuration_source_path": str(source_path), "configuration_source_sha256": c4.file_sha(source_path)})
    source = c4.read_json(ROOT / c4.JUDGE_REL)
    limits.append({"basis": str(c4.JUDGE_REL) + ":operational_context_limit_tokens", "tokens": source["operational_context_limit_tokens"]})
    return min(x["tokens"] for x in limits), limits


def load_adapter(backend, weights):
    """Use the frozen existing native preparation route for sweep and inference."""
    import torch
    import transformers
    import run_maideup_generation as v1
    import run_maideup_generation_v4 as v4
    import validate_generation_model_registry_v2 as registry
    definitions = v4.resolve_adapter_definitions(registry.load_registry(v4.REGISTRY_PATH))
    model = registry_model(backend)[1]
    if weights:
        adapter = v4.BackendAdapterV4(definitions[backend], v4.load_json(v4.RUNTIME_CONFIG_PATH),
            v1.load_json(v1.DECODING_CONFIG_PATH), model["model_fingerprint_sha256"],
            native_chat_config=v4.load_json(v4.NATIVE_CHAT_CONFIG_PATH), fingerprints_verified=True)
        # Only loading/preparation is reused. Historical generation/decoding is never called.
        adapter.load()
        adapter._model.eval()
        require(str(next(adapter._model.parameters()).dtype).removeprefix("torch.") == model["runtime_dtype"], "runtime dtype drift")
    else:
        common = {"local_files_only": True, "trust_remote_code": False}
        if backend == "ministral_8b":
            common["fix_mistral_regex"] = True
        if backend == "pangea_7b":
            handler = transformers.AutoProcessor.from_pretrained(model["local_path"], **common)
            tokenizer = handler.tokenizer
        else:
            tokenizer = transformers.AutoTokenizer.from_pretrained(model["local_path"], **common)
            handler = (transformers.AutoProcessor.from_pretrained(model["local_path"], **common)
                       if backend == "gemma3_12b" else tokenizer)
        adapter = object.__new__(v4.BackendAdapterV4)
        adapter.definition = definitions[backend]
        adapter._model = object()  # is_loaded=True; prevents the inherited preparation method loading weights.
        adapter._tokenizer = tokenizer
        adapter._text_handler = handler
        adapter._device = "cpu"
        adapter.last_native_chat_metadata = {}
    return adapter, torch, transformers


def logical_messages(messages):
    result = []
    for row in messages:
        content = row["content"]
        if isinstance(content, list):
            require(len(content) == 1 and content[0]["type"] == "text", "unexpected processor message")
            content = content[0]["text"]
        result.append({"role": row["role"], "content": content})
    return result


def native_inputs(adapter, row, reviews):
    messages = p.messages_for_execution(row, reviews)
    before = copy.deepcopy(messages)
    observations, restorations = [], []
    for handler in (adapter._tokenizer, adapter._text_handler):
        if any(handler is existing for existing, _ in restorations):
            continue
        original = handler.apply_chat_template
        def intercept(message_arg, *args, _original=original, **kwargs):
            require(logical_messages(message_arg) == before, "FAIL: adapter inserted/altered semantic instructions")
            require(kwargs.get("add_generation_prompt") is True, "generation prompt not enabled")
            require(kwargs.get("truncation", False) is False, "input truncation enabled")
            value = _original(message_arg, *args, **kwargs)
            observations.append({"kwargs": {k: v for k, v in kwargs.items() if isinstance(v, (str, int, bool, type(None)))},
                                 "rendered_chat_sha256": p.text_sha(value) if isinstance(value, str) else None})
            return value
        restorations.append((handler, original))
        handler.apply_chat_template = intercept
    try:
        inputs = adapter.prepare_text_only_inputs(messages)
    finally:
        for handler, original in restorations:
            handler.apply_chat_template = original
    require(messages == before and observations, "native preparation mutation/no template call")
    if adapter.definition.backend_key == "qwen35_9b":
        require(any(o["kwargs"].get("enable_thinking") is False for o in observations), "Qwen thinking not disabled")
        require(adapter.last_native_chat_metadata.get("enable_thinking") is False, "Qwen actual native metadata")
    require(inputs["input_ids"].shape[0] == 1, "native single-example shape")
    require(not any("pixel" in key or "image" in key for key in inputs), "unexpected image input")
    require("past_key_values" not in inputs, "fresh context violation")
    return inputs, observations


def review_store():
    rows = list(c4.jsonl(ROOT / c4.DATA_REL / "blind_review_store_v1.jsonl"))
    require(len(rows) == 19198, "blind store population")
    result = {}
    for row in rows:
        p.validate_blind_record(row)
        require(row["blind_review_key"] not in result, "duplicate blind review")
        result[row["blind_review_key"]] = row
    return result


def percentile(values, fraction):
    ordered = sorted(values)
    # Nearest-rank percentile; median uses the ordinary even-sample average.
    if fraction == 0.5:
        n = len(ordered)
        return (ordered[(n-1)//2] + ordered[n//2])/2
    return ordered[max(0, math.ceil(len(ordered)*fraction)-1)]


def run_sweep(backend):
    allocation_guard()
    before = suite.verify_frozen()
    directory = REPORT / backend / "sweep"
    directory.mkdir(parents=True, exist_ok=False)
    fingerprint = verify_fingerprint(backend, directory)
    model = registry_model(backend)[1]
    limit, basis = supported_context(model)
    adapter, torch, transformers = load_adapter(backend, weights=False)
    machine = machine_metadata(torch, transformers, model)
    c4.write_json(directory / "machine.json", machine)
    reviews = review_store()
    review_lengths = {key: len(adapter._tokenizer(r["rendered_review_text"], add_special_tokens=False,
                                                truncation=False)["input_ids"]) for key, r in reviews.items()}
    counts, max_ids, first, repeats = [], [], {}, Counter()
    started = time.monotonic()
    records_path = directory / "native_inputs.jsonl"
    with records_path.open("xb") as handle:
        for row in c4.jsonl(ROOT / c4.DATA_REL / "execution_trial_manifest_v1.jsonl"):
            inputs, calls = native_inputs(adapter, row, reviews)
            ids = inputs["input_ids"][0].detach().cpu().tolist()
            mask = inputs.get("attention_mask")
            if mask is not None:
                require(mask.shape == inputs["input_ids"].shape and bool((mask == 1).all()), "single-example attention/truncation")
            count = len(ids)
            require(count + 64 <= limit, "STOP: context overflow: " + row["trial_id"])
            input_hash = values_hash(ids)
            identity = (input_hash, tensor_hash(mask) if mask is not None else None)
            if row["pass_order"] == 1:
                first[row["pair_id"]] = identity
            elif row["pass_order"] in (3, 4):
                require(identity == first[row["pair_id"]], "FAIL: repeat native input differs")
                repeats[row["pair_id"]] += 1
            evidence = qualification_flag({"judge_id": "pairwise_primary_v1::" + backend,
                "trial_id": row["trial_id"], "pair_id": row["pair_id"], "pass_id": row["pass_id"],
                "pass_order": row["pass_order"], "orientation": row["orientation"], "repeat_id": row["repeat_id"],
                "input_token_count": count, "input_ids_sha256": input_hash,
                "attention_mask_sha256": identity[1], "review_A_blind_key": row["review_A_blind_key"],
                "review_B_blind_key": row["review_B_blind_key"], "review_A_token_count": review_lengths[row["review_A_blind_key"]],
                "review_B_token_count": review_lengths[row["review_B_blind_key"]],
                "user_content_sha256": row["user_content_sha256"], "messages_sha256": row["messages_sha256"],
                "native_template_calls": calls, "supported_context_limit": limit})
            c4.write_row(handle, evidence)
            counts.append(count)
            if len(counts) % 2000 == 0:
                print(backend, "native trials swept", len(counts), flush=True)
    require(len(counts) == 38396 and len(repeats) == 9599 and set(repeats.values()) == {2}, "full native sweep accounting")
    maximum = max(counts)
    max_ids = [r["trial_id"] for r in c4.jsonl(records_path) if r["input_token_count"] == maximum]
    summary = qualification_flag({"status": "PASS", "judge_id": "pairwise_primary_v1::" + backend,
        "trials_swept": len(counts), "min_tokens": min(counts), "median_tokens": percentile(counts, 0.5),
        "p95_tokens": percentile(counts, 0.95), "p99_tokens": percentile(counts, 0.99), "max_tokens": maximum,
        "maximum_trial_ids": max_ids, "supported_context_limit": limit, "context_basis": basis,
        "max_context_utilization": (maximum+64)/limit, "truncations": 0, "context_failures": 0,
        "native_template_status": "PASS", "rendered_chat_qualification_status": "PASS",
        "o1_repeat_input_matches": 9599, "records_sha256": c4.file_sha(records_path),
        "fingerprint_verification_sha256": c4.file_sha(directory / "fingerprint_verification.json"),
        "wall_seconds": time.monotonic()-started, "machine": machine, "frozen_upstream_before": before,
        "frozen_upstream_after": suite.verify_frozen()})
    c4.write_json(directory / "summary.json", summary)
    print(backend, "full native sweep PASS", flush=True)


def qualification_rows(backend):
    meta = c4.read_json(ROOT / suite.SUITE_META_REL)
    require(c4.file_sha(ROOT / suite.SUITE_REL) == meta["suite_sha256"], "suite drift")
    pair_ids = [r["pair_id"] for r in c4.jsonl(ROOT / suite.SUITE_REL)]
    require(len(pair_ids) == 400 and len(set(pair_ids)) == 400, "suite count")
    selected = set(pair_ids)
    rows = [r for r in c4.jsonl(ROOT / c4.DATA_REL / "execution_trial_manifest_v1.jsonl") if r["pair_id"] in selected]
    require(len(rows) == 1600, "qualification trial count")
    inputs = {r["trial_id"]: r for r in c4.jsonl(REPORT / backend / "sweep/native_inputs.jsonl") if r["pair_id"] in selected}
    require(len(inputs) == 1600, "suite native input accounting")
    return pair_ids, rows, inputs


def pad_rows(rows, pad_id):
    width = max(len(row) for row in rows)
    return ([[pad_id]*(width-len(row)) + list(row) for row in rows],
            [[0]*(width-len(row)) + [1]*len(row) for row in rows])


def continuation_ids(ids, prompt_width, eos_ids):
    result = list(ids[prompt_width:])
    for index, token in enumerate(result):
        if token in eos_ids:
            return result[:index+1]
    return result


@contextmanager
def independent_sampling(torch, seeds, device, eos_ids, pad_id):
    """Candidate-only native sampler hook; B=1 reference never enters this scope."""
    streams = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    draws, finished = [0]*len(seeds), [False]*len(seeds)
    native = torch.multinomial
    def sample(probs, num_samples, replacement=False, *, generator=None, out=None):
        require(num_samples == 1 and generator is None and out is None and probs.shape[0] == len(streams),
                "unsupported native sampling invocation")
        tokens = []
        for position, stream in enumerate(streams):
            if finished[position]:
                value = torch.full((1, 1), pad_id, dtype=torch.long, device=probs.device)
            else:
                value = native(probs[position:position+1], num_samples=1, replacement=replacement, generator=stream)
                draws[position] += 1
                finished[position] = int(value.item()) in eos_ids
            tokens.append(value)
        return torch.cat(tokens, dim=0)
    torch.multinomial = sample
    try:
        yield {"streams": streams, "draw_counts": draws, "finished": finished}
    finally:
        torch.multinomial = native


def generation_groups(pair_ids, rows, inputs, size):
    by_pair_pass = {(r["pair_id"], r["pass_order"]): r for r in rows}
    for order in range(1, 5):
        for index, batch in enumerate(suite.pair_batches(pair_ids, size)):
            yield f"B{size}_MAIN" if size > 1 else "REFERENCE", f"P{order}_batch_{index:04d}", [by_pair_pass[(pid, order)] for pid in batch]
    if size > 1:
        remainder = 9599 % size
        for order in range(1, 5):
            tail = pair_ids[:remainder]
            yield f"B{size}_TAIL", f"P{order}_tail", [by_pair_pass[(pid, order)] for pid in tail]
            lengths = [inputs[by_pair_pass[(pid, order)]["trial_id"]] for pid in pair_ids]
            packed = suite.packed_ids(lengths, size)
            yield f"B{size}_PACKED", f"P{order}_packed", [by_pair_pass[(pid, order)] for pid in packed]


def make_batch(torch, prepared, pad_id):
    require(all(set(x) == set(prepared[0]) for x in prepared), "native input fields differ across examples")
    ids = [x["input_ids"][0].detach().cpu().tolist() for x in prepared]
    padded, masks = pad_rows(ids, pad_id)
    device = prepared[0]["input_ids"].device
    batch = {"input_ids": torch.tensor(padded, dtype=torch.long, device=device),
             "attention_mask": torch.tensor(masks, dtype=torch.long, device=device)}
    width = len(padded[0])
    for key in set(prepared[0]) - {"input_ids", "attention_mask"}:
        values = []
        for native, original in zip(prepared, ids):
            value = native[key]
            require(len(value.shape) == 2 and list(value.shape) == [1, len(original)]
                    and key not in {"position_ids", "cache_position", "past_key_values"},
                    "candidate native auxiliary field unsupported: " + key)
            values.append([0]*(width-len(original)) + value[0].detach().cpu().tolist())
        batch[key] = torch.tensor(values, dtype=prepared[0][key].dtype, device=device)
    for original, padded_row, mask in zip(ids, padded, masks):
        require([token for token, m in zip(padded_row, mask) if m] == original, "padding input preservation")
    return batch, width


def run_generation(backend, run_id, size):
    allocation_guard()
    before = suite.verify_frozen()
    directory = REPORT / backend / run_id
    directory.mkdir(parents=True, exist_ok=False)
    fingerprint = verify_fingerprint(backend, directory)
    pair_ids, rows, sweep_inputs = qualification_rows(backend)
    reviews = review_store()
    judge, model = registry_model(backend)
    adapter, torch, transformers = load_adapter(backend, weights=True)
    machine = machine_metadata(torch, transformers, model)
    c4.write_json(directory / "machine.json", machine)
    kwargs = p.generation_kwargs(model["native_eos_token_ids"], model["native_pad_token_id"])
    eos_ids = model["native_eos_token_ids"]
    pad_id = model["native_pad_token_id"] if model["native_pad_token_id"] is not None else eos_ids[0]
    require(adapter._model.training is False, "model not eval")
    # No injected logits processors or constrained decoding; reject incompatible checkpoint defaults.
    cfg = adapter._model.generation_config
    for name, neutral in (("repetition_penalty", 1.0), ("encoder_repetition_penalty", 1.0),
                          ("no_repeat_ngram_size", 0), ("min_new_tokens", 0), ("min_length", 0),
                          ("min_p", None), ("typical_p", 1.0), ("epsilon_cutoff", 0.0),
                          ("eta_cutoff", 0.0), ("bad_words_ids", None), ("force_words_ids", None)):
        actual = getattr(cfg, name, neutral)
        require(actual is None or actual == neutral, "STOP: nonneutral checkpoint generation default: " + name)
    started = time.monotonic()
    completed, cap_hits = 0, 0
    torch.cuda.reset_peak_memory_stats()
    records_path = directory / "raw_generations.jsonl"
    with records_path.open("xb") as handle:
        for group_run, batch_id, group in generation_groups(pair_ids, rows, sweep_inputs, size):
            prepared = []
            for row in group:
                native, calls = native_inputs(adapter, row, reviews)
                ids = native["input_ids"][0].detach().cpu().tolist()
                expected = sweep_inputs[row["trial_id"]]
                require(values_hash(ids) == expected["input_ids_sha256"], "native sweep/inference input drift")
                prepared.append(native)
            if len(group) == 1:
                batch, width = prepared[0], int(prepared[0]["input_ids"].shape[-1])
            else:
                batch, width = make_batch(torch, prepared, pad_id)
            require("past_key_values" not in batch, "fresh generation context violated")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            call_started = time.monotonic()
            if size == 1 or len(group) == 1:
                seed = group[0]["decoding_seed"]
                with torch.inference_mode():
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed(seed)
                    applied_seeds = [torch.cuda.initial_seed()]
                    require(applied_seeds == [seed], "actual CUDA seed differs")
                    # Nothing stochastic between final reset and native generation.
                    generated = adapter._model.generate(**batch, **kwargs)
                draw_counts = None
                seeding = "torch.manual_seed; torch.cuda.manual_seed immediately before native generate"
            else:
                with torch.inference_mode(), independent_sampling(torch, [r["decoding_seed"] for r in group],
                                                                batch["input_ids"].device, eos_ids, pad_id) as rng:
                    applied_seeds = [stream.initial_seed() for stream in rng["streams"]]
                    require(applied_seeds == [r["decoding_seed"] for r in group], "per-example generator seed differs")
                    generated = adapter._model.generate(**batch, **kwargs)
                draw_counts = list(rng["draw_counts"])
                seeding = "independent seeded CUDA Generator per trial; native one-row multinomial"
            torch.cuda.synchronize()
            elapsed = time.monotonic()-call_started
            memory = {"peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
                      "total_vram_bytes": machine["gpu_total_vram_bytes"], "wall_seconds": elapsed,
                      "cuda_errors": [], "oom": False}
            require(generated.shape[0] == len(group), "generation returned wrong sequence count")
            for position, row in enumerate(group):
                tokens = continuation_ids(generated[position].detach().cpu().tolist(), width, eos_ids)
                require(0 < len(tokens) <= 64, "continuation length/slicing")
                raw = adapter._tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                parsed = p.response_record(raw)
                cap_hit = len(tokens) == 64 and tokens[-1] not in eos_ids
                cap_hits += int(cap_hit)
                evidence = qualification_flag({"judge_id": judge["pairwise_judge_id"], "trial_id": row["trial_id"],
                    "pair_id": row["pair_id"], "pass_id": row["pass_id"], "orientation": row["orientation"],
                    "repeat_id": row["repeat_id"], "frozen_seed": row["decoding_seed"], "applied_seed": applied_seeds[position],
                    "seed_method": seeding, "rng_implementation": "Torch CUDA Generator", "rng_version": torch.__version__,
                    "cuda_device": machine["cuda_device"], "fresh_context": True,
                    "batch_size": size, "effective_batch_size": len(group), "batch_id": batch_id,
                    "batch_position": position, "run_identity": run_id if size == 1 else group_run,
                    "gpu_uuid": machine["gpu_uuid"], "slurm_job_id": machine["slurm_job_id"],
                    "model_fingerprint_sha256": model["model_fingerprint_sha256"], "dtype": model["runtime_dtype"],
                    "input_token_count": sweep_inputs[row["trial_id"]]["input_token_count"],
                    "input_ids_sha256": sweep_inputs[row["trial_id"]]["input_ids_sha256"],
                    "padded_input_ids_sha256": tensor_hash(batch["input_ids"][position:position+1]),
                    "attention_mask_sha256": tensor_hash(batch["attention_mask"][position:position+1]) if "attention_mask" in batch else None,
                    "padded_prompt_width": width, "padding_side": "left" if len(group)>1 else "unbatched native",
                    "generated_continuation_token_ids": tokens, "continuation_sha256": values_hash(tokens),
                    "continuation_length": len(tokens), "raw_decoded_response": raw, "raw_response_sha256": p.text_sha(raw),
                    "parser_status": parsed["status"], "parsed_assignment": parsed["parsed_output"],
                    "attempt_number": 1, "attempt_status": "completed_generation", "infrastructure_error": None,
                    "stop_reason": "native_eos" if tokens[-1] in eos_ids else "max_new_tokens", "cap_hit": cap_hit,
                    "sampling_draw_count": draw_counts[position] if draw_counts is not None else len(tokens),
                    "effective_generation_kwargs": kwargs, "memory_timing": memory})
                c4.write_row(handle, evidence)
                completed += 1
            handle.flush()
            if completed % 100 == 0:
                print(backend, run_id, "completed qualification generations", completed, flush=True)
    expected_count = 1600 if size == 1 else 1600+4*(9599 % size)+4*size
    require(completed == expected_count, "qualification generation accounting")
    c4.write_json(directory / "summary.json", qualification_flag({"status": "COMPLETE_REQUIRES_INDEPENDENT_AUDIT",
        "run_identity": run_id, "judge_id": judge["pairwise_judge_id"], "batch_size": size,
        "expected": expected_count, "completed_generation": completed, "terminal_infrastructure_failure": 0,
        "cap_hits": cap_hits, "wall_seconds": time.monotonic()-started,
        "records_sha256": c4.file_sha(records_path), "fingerprint_verification_sha256": c4.file_sha(directory / "fingerprint_verification.json"),
        "machine": machine, "suite_sha256": c4.file_sha(ROOT / suite.SUITE_REL),
        "frozen_upstream_before": before, "frozen_upstream_after": suite.verify_frozen()}))
    adapter.unload()


def orchestrate(backend):
    allocation_guard()
    for run_id in ("B1_REFERENCE_A", "B1_REFERENCE_B"):
        subprocess.run([sys.executable, "-B", __file__, "--stage", "reference", "--backend", backend,
                        "--run-id", run_id], check=True)
    import audit_maideup_pairwise_primary_v1_runtime_qualification as audit
    reference = audit.audit_backend(backend, require_candidates=False)
    require(reference["b1_reproducibility"]["exact_matches"] == 1600, "STOP: B1 same-seed reproducibility failure")
    for size in (2, 4, 8, 16):
        subprocess.run([sys.executable, "-B", __file__, "--stage", "candidate", "--backend", backend,
                        "--batch-size", str(size), "--run-id", f"B{size}"], check=True)
        result = audit.audit_backend(backend, require_candidates=False)
        if result["candidates"][str(size)]["result"] != "PASS":
            print(backend, "stopping larger candidates after B", size, "technical qualification failure", flush=True)
            break
    audit.audit_backend(backend, require_candidates=True, persist=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("sweep", "qualify", "reference", "candidate"))
    parser.add_argument("--backend", required=True, choices=c4.BACKENDS)
    parser.add_argument("--run-id")
    parser.add_argument("--batch-size", type=int, choices=(2, 4, 8, 16))
    args = parser.parse_args()
    allocation_guard()
    suite.verify_implementation()
    if args.stage == "sweep":
        run_sweep(args.backend)
    elif args.stage == "qualify":
        orchestrate(args.backend)
    else:
        require(args.run_id in ("B1_REFERENCE_A", "B1_REFERENCE_B") if args.stage == "reference"
                else args.run_id == f"B{args.batch_size}", "run identity")
        run_generation(args.backend, args.run_id, 1 if args.stage == "reference" else args.batch_size)


if __name__ == "__main__":
    args_backend = "unknown"
    try:
        main()
    except Exception as exc:
        # Preserve failure evidence; never retry an invalid output, mismatch, or OOM.
        if "--backend" in sys.argv:
            args_backend = sys.argv[sys.argv.index("--backend")+1]
        failure = REPORT / args_backend / ("failure_" + str(time.time_ns()) + ".json")
        c4.write_json(failure, qualification_flag({"status": "STOP", "error_type": type(exc).__name__,
                      "error": str(exc), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "argv": sys.argv}))
        raise
