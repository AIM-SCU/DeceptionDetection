#!/usr/bin/env python3
"""Independent qualification authority; derive decisions from raw evidence.

Does not import the runtime runner or trust its PASS/result/selected-size fields.
No scientific outcomes or label summaries are computed.
"""

from collections import Counter
import json
from pathlib import Path

import build_maideup_pairwise_primary_v1_trials as c4
import build_maideup_pairwise_primary_v1_qualification_suite as suite
import maideup_pairwise_primary_v1_protocol as p
from maideup_pairwise_primary_v1_protocol import require

ROOT = suite.ROOT
REPORT = ROOT / suite.REPORT_REL


def exact_comparison(reference, candidate):
    return {
        "token_ids": reference["generated_continuation_token_ids"] == candidate["generated_continuation_token_ids"],
        "continuation_length": reference["continuation_length"] == candidate["continuation_length"],
        "raw_response_bytes": reference["raw_decoded_response"].encode("utf-8") == candidate["raw_decoded_response"].encode("utf-8"),
        "parser_status": reference["parser_status"] == candidate["parser_status"],
        "parsed_assignment": reference["parsed_assignment"] == candidate["parsed_assignment"]}


def resource_pass(peak_reserved, physical_total):
    require(type(peak_reserved) is int and type(physical_total) is int
            and peak_reserved >= 0 and physical_total > 0, "invalid memory evidence")
    return 10*peak_reserved <= 9*physical_total


def selected_batch(candidates):
    require(candidates.get("1", {}).get("result") == "PASS", "B1 reference does not qualify")
    selected = 1
    failed = False
    for size in (2, 4, 8, 16):
        record = candidates.get(str(size))
        if failed:
            require(record is None or record["tested"] is False, "larger candidate tested after failure")
            continue
        require(record is not None and record["tested"] is True, "sequential candidate missing")
        if record["result"] == "PASS":
            selected = size
        else:
            failed = True
    return selected


def load_unique(path, identity_fields):
    result = {}
    for row in c4.jsonl(path):
        key = tuple(row[field] for field in identity_fields)
        require(key not in result, "duplicate qualification identity")
        result[key] = row
    return result


def require_complete_identities(observed, expected):
    require(set(observed) == set(expected), "missing/extra qualification identities")


def validate_generation(row, trial, model, native):
    require(row["scientific_use"] is False and row["qualification_only"] is True, "qualification isolation flags")
    for field in ("trial_id", "pair_id", "pass_id", "orientation", "repeat_id"):
        require(row[field] == trial[field], "raw qualification identity: " + field)
    require(row["frozen_seed"] == trial["decoding_seed"] and row["applied_seed"] == trial["decoding_seed"], "applied seed mismatch")
    require(row["fresh_context"] is True and row["attempt_number"] == 1, "fresh context/attempt identity")
    require(row["model_fingerprint_sha256"] == model["model_fingerprint_sha256"]
            and row["dtype"] == model["runtime_dtype"], "checkpoint/dtype mismatch")
    require(row["input_ids_sha256"] == native["input_ids_sha256"]
            and row["input_token_count"] == native["input_token_count"], "native input mismatch")
    require(row["attempt_status"] == "completed_generation" and row["infrastructure_error"] is None, "unresolved infrastructure failure")
    tokens = row["generated_continuation_token_ids"]
    require(type(tokens) is list and all(type(t) is int and t >= 0 for t in tokens)
            and len(tokens) == row["continuation_length"] and 0 < len(tokens) <= 64, "continuation representation")
    require(p.text_sha(p.compact_json(tokens)) == row["continuation_sha256"], "continuation hash mismatch")
    require(p.text_sha(row["raw_decoded_response"]) == row["raw_response_sha256"], "raw response hash mismatch")
    parsed = p.response_record(row["raw_decoded_response"])
    require(parsed["status"] == row["parser_status"] and parsed["parsed_output"] == row["parsed_assignment"], "parser evidence mismatch")
    expected_kwargs = p.generation_kwargs(model["native_eos_token_ids"], model["native_pad_token_id"])
    require(row["effective_generation_kwargs"] == expected_kwargs, "decoding drift")
    require(row["sampling_draw_count"] == len(tokens), "finished stream sampling draws")
    return row


def expected_candidate_plan(pair_ids, trials, native, size):
    """Independent grouping/tail/packed reconstruction, without runner imports."""
    by_pair_pass = {(r["pair_id"], r["pass_order"]): r for r in trials.values()}
    result = {}
    for order in range(1, 5):
        for index, start in enumerate(range(0, len(pair_ids), size)):
            group = pair_ids[start:start+size]
            for position, pid in enumerate(group):
                trial = by_pair_pass[(pid, order)]
                result[(f"B{size}_MAIN", f"P{order}_batch_{index:04d}", trial["trial_id"])] = (position, len(group))
        tail = pair_ids[:9599 % size]
        for position, pid in enumerate(tail):
            trial = by_pair_pass[(pid, order)]
            result[(f"B{size}_TAIL", f"P{order}_tail", trial["trial_id"])] = (position, len(tail))
        ordered = sorted((by_pair_pass[(pid, order)] for pid in pair_ids),
                         key=lambda r: (-native[r["trial_id"]]["input_token_count"],
                         suite.rank("QUALIFICATION_PACKED", r["trial_id"]), r["trial_id"]))[:size]
        for position, trial in enumerate(ordered):
            result[(f"B{size}_PACKED", f"P{order}_packed", trial["trial_id"])] = (position, size)
    return result


def audit_sweep(backend, execution):
    directory = REPORT / backend / "sweep"
    summary = c4.read_json(directory / "summary.json")
    native = {}
    count, max_count, repeats = 0, 0, Counter()
    first = {}
    sentinel = object()
    import itertools
    for expected, row in itertools.zip_longest(execution.values(), c4.jsonl(directory / "native_inputs.jsonl"), fillvalue=sentinel):
        require(expected is not sentinel and row is not sentinel, "full sweep missing/extra rows")
        require(row["trial_id"] == expected["trial_id"] and row["pair_id"] == expected["pair_id"], "full sweep identity/order")
        require(row["scientific_use"] is False and row["qualification_only"] is True, "sweep isolation")
        require(row["judge_id"] == "pairwise_primary_v1::" + backend, "sweep judge")
        for side in ("A", "B"):
            require(row[f"review_{side}_blind_key"] == expected[f"review_{side}_blind_key"], "sweep exact swap/content")
        require(row["user_content_sha256"] == expected["user_content_sha256"]
                and row["messages_sha256"] == expected["messages_sha256"], "sweep prompt binding")
        require(row["input_token_count"]+64 <= summary["supported_context_limit"], "sweep context overflow")
        for call in row["native_template_calls"]:
            require(call["kwargs"].get("add_generation_prompt") is True, "native generation prompt")
        if backend == "qwen35_9b":
            require(any(call["kwargs"].get("enable_thinking") is False for call in row["native_template_calls"]), "Qwen thinking proof")
        identity = (row["input_ids_sha256"], row["attention_mask_sha256"])
        if expected["pass_order"] == 1:
            first[row["pair_id"]] = identity
        elif expected["pass_order"] in (3, 4):
            require(identity == first[row["pair_id"]], "native repeated input differs")
            repeats[row["pair_id"]] += 1
        count += 1
        max_count = max(max_count, row["input_token_count"])
        native[row["trial_id"]] = row
    require(count == 38396 and len(repeats) == 9599 and set(repeats.values()) == {2}, "native sweep counts")
    require(max_count == summary["max_tokens"] and summary["truncations"] == 0 and summary["context_failures"] == 0, "sweep summary inconsistent")
    require(c4.file_sha(directory / "native_inputs.jsonl") == summary["records_sha256"], "sweep record hash drift")
    return native


def audit_backend(backend, require_candidates=True, persist=False):
    before = suite.verify_frozen()
    contract_sha = suite.verify_implementation()
    source = c4.read_json(ROOT / c4.CONFIG_REL / "judge_runtime_registry_v1.json")
    model = next(j["model_binding"] for j in source["judges"] if j["canonical_backend_id"] == backend)
    execution = {r["trial_id"]: r for r in c4.jsonl(ROOT / c4.DATA_REL / "execution_trial_manifest_v1.jsonl")}
    require(len(execution) == 38396, "execution population")
    native_all = audit_sweep(backend, execution)
    suite_meta = c4.read_json(ROOT / suite.SUITE_META_REL)
    require(c4.file_sha(ROOT / suite.SUITE_REL) == suite_meta["suite_sha256"], "suite integrity")
    suite_rows = list(c4.jsonl(ROOT / suite.SUITE_REL))
    pair_ids = [r["pair_id"] for r in suite_rows]
    require(len(pair_ids) == 400 and len(set(pair_ids)) == 400, "suite pairs")
    require(dict(Counter(r["selection_reason"] for r in suite_rows)) == {
            "balanced_core": 320, "context_stress": 40, "length_imbalance_stress": 40}, "suite categories")
    pair_set = set(pair_ids)
    trials = {key: row for key, row in execution.items() if row["pair_id"] in pair_set}
    require(len(trials) == 1600, "qualification universe")
    inputs = {key: native_all[key] for key in trials}
    references, evidence, machine_ids = {}, [], set()
    b1_peak, physical_total, cap_hits = 0, None, 0
    for run_id in ("B1_REFERENCE_A", "B1_REFERENCE_B"):
        directory = REPORT / backend / run_id
        records_path = directory / "raw_generations.jsonl"
        records = load_unique(records_path, ("trial_id",))
        require_complete_identities((key[0] for key in records), trials)
        fingerprint = c4.read_json(directory / "fingerprint_verification.json")
        require(fingerprint["verified_this_job"] is True and fingerprint["backend_fingerprint_sha256"] == model["model_fingerprint_sha256"], "fingerprint inconsistency")
        machine = c4.read_json(directory / "machine.json")
        require(machine["qualification_contract_sha256"] == contract_sha, "runtime binding drift")
        machine_ids.add(machine["gpu_uuid"])
        evidence.append({"path": str(records_path.relative_to(ROOT)), "sha256": c4.file_sha(records_path),
                         "fingerprint_evidence_sha256": c4.file_sha(directory / "fingerprint_verification.json")})
        by_trial = {}
        for key, row in records.items():
            tid = key[0]
            validate_generation(row, trials[tid], model, inputs[tid])
            require(row["batch_size"] == 1 and row["effective_batch_size"] == 1
                    and row["batch_position"] == 0 and row["run_identity"] == run_id, "B1 run identity")
            require(row["gpu_uuid"] == machine["gpu_uuid"] and row["slurm_job_id"] == machine["slurm_job_id"], "GPU/job identity")
            require("torch.manual_seed" in row["seed_method"], "B1 native seed mechanism")
            b1_peak = max(b1_peak, row["memory_timing"]["peak_reserved_vram_bytes"])
            total = row["memory_timing"]["total_vram_bytes"]
            require(physical_total is None or physical_total == total, "physical VRAM changed")
            physical_total = total
            cap_hits += int(row["cap_hit"])
            by_trial[tid] = row
        references[run_id] = by_trial
    require(len(machine_ids) == 1, "STOP: fresh B1 processes used different physical GPUs")
    mismatch_counts = Counter()
    mismatched_ids = []
    for tid in trials:
        comparison = exact_comparison(references["B1_REFERENCE_A"][tid], references["B1_REFERENCE_B"][tid])
        if not all(comparison.values()):
            mismatched_ids.append(tid)
        for field, equal in comparison.items():
            mismatch_counts[field] += int(not equal)
    b1_matches = 1600-len(mismatched_ids)
    require(b1_matches == 1600, "STOP: B1 reproducibility mismatch count=" + str(len(mismatched_ids)))
    require(resource_pass(b1_peak, physical_total), "STOP: B1 VRAM safety failed")
    # Confirm per-pair trial seeds operationally, without examining label changes.
    for pid in pair_ids:
        rows = [references["B1_REFERENCE_A"][pid+"::"+suffix] for suffix in ("O1R1", "O2R1", "O1R2", "O1R3")]
        require(rows[0]["applied_seed"] == rows[1]["applied_seed"], "shared R1 application")
        require(len({rows[index]["applied_seed"] for index in (0, 2, 3)}) == 3, "distinct retest seeds applied")
    candidates = {"1": {"tested": True, "result": "PASS", "exact_matches": 1600,
                        "mismatch_count": 0, "resource": "PASS", "tail": "NOT_APPLICABLE",
                        "packed_stress": "covered by B1 suite references", "peak_reserved_vram_bytes": b1_peak,
                        "physical_vram_bytes": physical_total, "headroom_fraction": 1-b1_peak/physical_total}}
    prior_failure = False
    for size in (2, 4, 8, 16):
        directory = REPORT / backend / f"B{size}"
        records_path = directory / "raw_generations.jsonl"
        if not records_path.exists():
            if prior_failure:
                candidates[str(size)] = {"tested": False, "result": "NOT TESTED AFTER PRIOR FAILURE"}
            elif require_candidates:
                raise p.ProtocolError("sequential candidate absent: B" + str(size))
            continue
        require(not prior_failure, "larger candidate executed after prior failure")
        fingerprint = c4.read_json(directory / "fingerprint_verification.json")
        require(fingerprint["verified_this_job"] is True and fingerprint["backend_fingerprint_sha256"] == model["model_fingerprint_sha256"], "candidate fingerprint drift")
        records = load_unique(records_path, ("run_identity", "batch_id", "trial_id"))
        plan = expected_candidate_plan(pair_ids, trials, inputs, size)
        require_complete_identities(records, plan)
        evidence.append({"path": str(records_path.relative_to(ROOT)), "sha256": c4.file_sha(records_path),
                         "fingerprint_evidence_sha256": c4.file_sha(directory / "fingerprint_verification.json")})
        matches, totals, mismatch_ids = Counter(), Counter(), []
        peak, packed_peak, allocated_peak, wall, tokens = 0, 0, 0, 0.0, 0
        batches_seen = set()
        for key, row in records.items():
            run_id, batch_id, tid = key
            validate_generation(row, trials[tid], model, inputs[tid])
            position, effective = plan[key]
            require((row["batch_position"], row["effective_batch_size"], row["batch_size"]) == (position, effective, size), "fixed batch membership/position")
            require(row["gpu_uuid"] in machine_ids, "candidate changed GPU")
            require(not row["memory_timing"]["oom"] and not row["memory_timing"]["cuda_errors"], "candidate CUDA infrastructure failure")
            comparison = exact_comparison(references["B1_REFERENCE_A"][tid], row)
            totals[run_id] += 1
            matches[run_id] += int(all(comparison.values()))
            if not all(comparison.values()):
                mismatch_ids.append({"run_identity": run_id, "trial_id": tid,
                                     "mismatched_fields": [k for k, equal in comparison.items() if not equal]})
            memory = row["memory_timing"]
            require(memory["total_vram_bytes"] == physical_total, "candidate physical VRAM changed")
            peak = max(peak, memory["peak_reserved_vram_bytes"])
            allocated_peak = max(allocated_peak, memory["peak_allocated_vram_bytes"])
            if run_id.endswith("PACKED"):
                packed_peak = max(packed_peak, memory["peak_reserved_vram_bytes"])
            if (run_id, batch_id) not in batches_seen:
                batches_seen.add((run_id, batch_id))
                wall += memory["wall_seconds"]
            tokens += row["continuation_length"]
        main_run, tail_run, packed_run = (f"B{size}_"+kind for kind in ("MAIN", "TAIL", "PACKED"))
        require(totals[main_run] == 1600 and totals[tail_run] == 4*(9599 % size)
                and totals[packed_run] == 4*size, "candidate accounting")
        safe = resource_pass(packed_peak, physical_total) and resource_pass(peak, physical_total)
        passed = len(mismatch_ids) == 0 and safe
        candidates[str(size)] = {"tested": True, "result": "PASS" if passed else "FAIL",
            "exact_matches": matches[main_run], "mismatch_count": len(mismatch_ids),
            "tail": "PASS" if matches[tail_run] == totals[tail_run] else "FAIL",
            "packed_stress": "PASS" if matches[packed_run] == totals[packed_run] else "FAIL",
            "resource": "PASS" if safe else "FAIL", "peak_reserved_vram_bytes": peak,
            "packed_peak_reserved_vram_bytes": packed_peak, "peak_allocated_vram_bytes": allocated_peak,
            "physical_vram_bytes": physical_total, "headroom_fraction": 1-peak/physical_total,
            "examples_per_second": len(records)/wall if wall else None,
            "generated_tokens_per_second": tokens/wall if wall else None,
            "wall_seconds": wall, "expected": len(plan), "completed_generation": len(records),
            "terminal_infrastructure_failure": 0, "mismatches": mismatch_ids,
            "stop_reason": None if passed else "exact generation mismatch or VRAM threshold failure"}
        prior_failure = not passed
    selected = selected_batch(candidates) if require_candidates else None
    result = {"schema_version": "maideup_pairwise_primary_independent_qualification_audit_v1",
              "status": "PASS" if require_candidates else "B1_PASS_CANDIDATES_IN_PROGRESS",
              "judge_id": "pairwise_primary_v1::"+backend, "qualification_only": True, "scientific_use": False,
              "model_fingerprint_sha256": model["model_fingerprint_sha256"],
              "suite_sha256": suite_meta["suite_sha256"], "selected_batch_size": selected,
              "b1_reproducibility": {"reference_a_trials": 1600, "reference_b_trials": 1600,
                   "exact_matches": b1_matches, "token_mismatches": mismatch_counts["token_ids"],
                   "raw_response_mismatches": mismatch_counts["raw_response_bytes"],
                   "fingerprint_match": True, "same_gpu_uuid": True, "gpu_uuid": next(iter(machine_ids))},
              "seed_control": {"distinct_retest_seeds_applied_pairs": 400, "shared_r1_applied_pairs": 400,
                               "fresh_context_generations": 3200},
              "candidates": candidates, "evidence": evidence, "cap_hit_count_b1_references": cap_hits,
              "accounting": {"missing": 0, "duplicates": 0, "unresolved_infrastructure": 0},
              "frozen_upstream_before": before, "frozen_upstream_after": suite.verify_frozen()}
    if persist:
        c4.write_json(REPORT / backend / "independent_audit.json", result)
    return result


def main():
    before = suite.verify_frozen()
    reports = []
    for backend in c4.BACKENDS:
        # Recompute from raw records even when a compute-node audit already exists.
        result = audit_backend(backend, require_candidates=True)
        directory = REPORT / backend
        path = directory / "final_independent_audit.json"
        c4.write_json(path, result)
        reports.append({"judge_id": result["judge_id"], "selected_batch_size": result["selected_batch_size"],
                        "model_fingerprint_sha256": result["model_fingerprint_sha256"],
                        "qualification_suite_sha256": result["suite_sha256"],
                        "independent_audit_path": str(path.relative_to(ROOT)), "independent_audit_sha256": c4.file_sha(path),
                        "evidence": result["evidence"], "vram_evidence": result["candidates"][str(result["selected_batch_size"])]})
    audit_path = REPORT / "independent_audit_summary.json"
    c4.write_json(audit_path, {"status": "PASS", "experiment_id": p.EXPERIMENT_ID, "judges": reports,
                             "frozen_upstream_before": before, "frozen_upstream_after": suite.verify_frozen(),
                             "scientific_use": False, "qualification_only": True})
    batch_rel = c4.CONFIG_REL / "qualified_batch_registry_v1.json"
    c4.write_json(ROOT / batch_rel, {"schema_version": "maideup_pairwise_primary_qualified_batch_registry_v1",
        "experiment_id": p.EXPERIMENT_ID, "status": "RUNTIME_QUALIFIED", "production_authorized": False,
        "judges": reports, "independent_audit_sha256": c4.file_sha(audit_path)})
    bindings = [suite.CONTRACT_REL, suite.SUITE_REL, suite.SUITE_META_REL, batch_rel,
                Path("scripts/build_maideup_pairwise_primary_v1_qualification_suite.py"),
                Path("scripts/run_maideup_pairwise_primary_v1_runtime_qualification.py"),
                Path("scripts/audit_maideup_pairwise_primary_v1_runtime_qualification.py"),
                Path("tests/test_build_maideup_pairwise_primary_v1_qualification_suite.py"),
                Path("tests/test_run_maideup_pairwise_primary_v1_runtime_qualification.py"),
                Path("tests/test_audit_maideup_pairwise_primary_v1_runtime_qualification.py"),
                Path("slurm/run_maideup_pairwise_primary_v1_runtime_qualification.sbatch")]
    bindings += sorted(path.relative_to(ROOT) for path in REPORT.rglob("*") if path.is_file())
    manifest = {"schema_version": "maideup_pairwise_primary_checkpoint5_qualification_manifest_v1",
                "experiment_id": p.EXPERIMENT_ID, "status": "RUNTIME_QUALIFIED_NOT_PRODUCTION_AUTHORIZED",
                "production_authorized": False, "qualification_only": True, "scientific_use": False,
                "frozen_upstream": suite.verify_frozen(), "checkpoint6_started": False,
                "artifacts": [{"path": str(path), "sha256": c4.file_sha(ROOT / path)} for path in bindings]}
    c4.write_json(ROOT / c4.CONFIG_REL / "checkpoint5_runtime_qualification_manifest_v1.json", manifest)
    print(json.dumps({"status": "PASS", "selected_batches": {j["judge_id"]: j["selected_batch_size"] for j in reports}}))


if __name__ == "__main__":
    main()
