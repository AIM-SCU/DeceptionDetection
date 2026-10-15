#!/usr/bin/env python3
"""Deterministic, output-independent Checkpoint-5 suite and integrity gates."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import build_maideup_pairwise_primary_v1_trials as c4
import maideup_pairwise_primary_v1_protocol as p
from maideup_pairwise_primary_v1_protocol import require

ROOT = Path(__file__).resolve().parents[1]
REPORT_REL = Path("reports/maideup_pairwise_primary_v1/checkpoint5_runtime_qualification_v1/attempt_2")
BUNDLE_SHA = "646019497a6cc1ea6f45f345a51d4af285d6db41bb480a26e70f5fb3e235d931"
CONTRACT_REL = c4.CONFIG_REL / "runtime_qualification_contract_v2.json"
SUITE_REL = c4.DATA_REL / "qualification_suite_v1.jsonl"
SUITE_META_REL = c4.DATA_REL / "qualification_suite_manifest_v1.json"
CONFIG_REL = c4.CONFIG_REL


def verify_frozen():
    hashes, freeze = c4.verify_upstream()
    bundle_path = ROOT / CONFIG_REL / "checkpoint4_bundle_manifest_v1.json"
    require(c4.file_sha(bundle_path) == BUNDLE_SHA, "Checkpoint-4 bundle drift")
    bundle = c4.read_json(bundle_path)
    require(bundle["status"] == "BUILT_NOT_QUALIFIED", "Checkpoint-4 status")
    for item in bundle["artifacts"] + bundle["static_runtime_source_bindings"] + [bundle["source_judge_registry"]]:
        path = Path(item["path"])
        require(c4.file_sha(path if path.is_absolute() else ROOT / path) == item["sha256"], "upstream drift: " + str(path))
    hashes[str(CONFIG_REL / "checkpoint4_bundle_manifest_v1.json")] = BUNDLE_SHA
    return hashes


def rank(namespace, *parts):
    return p.text_sha("|".join((p.EXPERIMENT_ID, str(p.ROOT_SEED), namespace) + tuple(str(x) for x in parts)))


def verify_implementation():
    value = c4.read_json(ROOT / CONTRACT_REL)
    for item in value["implementation_bindings"]:
        require(c4.file_sha(ROOT / item["path"]) == item["sha256"], "qualification implementation drift: " + item["path"])
    return c4.file_sha(ROOT / CONTRACT_REL)


def select_suite(pairs, stress):
    """stress contains native-input scores only, never predictions."""
    groups = defaultdict(list)
    for pair in pairs:
        groups[(pair["language"], pair["sentiment"], pair["assigned_generator"])].append(pair)
    require(len(groups) == 160, "expected 160 core cells")
    selected, shortfalls = {}, []
    for cell in sorted(groups):
        candidates = groups[cell]
        cell_key = p.compact_json(list(cell))
        ordered = sorted(candidates, key=lambda pair: (rank("QUALIFICATION_CORE", cell_key, pair["pair_id"]), pair["pair_id"]))
        require(len(ordered) >= 2, "core cell lacks two distinct pairs")
        chosen = []
        for orientation in ("HUMAN_A", "AI_A"):
            eligible = [pair for pair in ordered if pair["o1_orientation"] == orientation and pair not in chosen]
            if eligible:
                chosen.append(eligible[0])
            else:
                chosen.append(next(pair for pair in ordered if pair not in chosen))
                shortfalls.append({"cell": list(cell), "unavailable_orientation": orientation})
        for pair in chosen:
            selected[pair["pair_id"]] = {
                "selection_reason": "balanced_core", "core_cell": list(cell),
                "selection_sha256_rank": rank("QUALIFICATION_CORE", cell_key, pair["pair_id"]),
                "selection_rank_in_cell": ordered.index(pair) + 1}
    require(len(selected) == 320, "balanced core count")
    for category, score_field, namespace in (("context_stress", "context_utilization", "QUALIFICATION_CONTEXT_STRESS"),
                                              ("length_imbalance_stress", "length_imbalance", "QUALIFICATION_IMBALANCE_STRESS")):
        remaining = [pair for pair in pairs if pair["pair_id"] not in selected]
        require(all(pair["pair_id"] in stress for pair in remaining), "missing native stress score")
        ordered = sorted(remaining, key=lambda pair: (-stress[pair["pair_id"]][score_field],
                         rank(namespace, pair["pair_id"]), pair["pair_id"]))
        require(len(ordered) >= 40, "insufficient stress population")
        for position, pair in enumerate(ordered[:40], 1):
            selected[pair["pair_id"]] = {"selection_reason": category, "core_cell": None,
                "selection_sha256_rank": rank(namespace, pair["pair_id"]),
                "stress_score": stress[pair["pair_id"]][score_field], "stress_rank": position}
    rows = []
    for position, pair in enumerate(pairs):
        if pair["pair_id"] in selected:
            rows.append(dict(selected[pair["pair_id"]], schema_version="maideup_pairwise_primary_qualification_pair_v1",
                experiment_id=p.EXPERIMENT_ID, pair_id=pair["pair_id"], o1_orientation=pair["o1_orientation"],
                frozen_pair_order=position, scientific_use=False, qualification_only=True))
    require(len(rows) == 400 and len({r["pair_id"] for r in rows}) == 400, "suite membership")
    return rows, shortfalls


def pair_batches(pair_ids, size):
    require(size in (1, 2, 4, 8, 16), "candidate size")
    return [pair_ids[i:i+size] for i in range(0, len(pair_ids), size)]


def packed_ids(rows, size):
    return [r["pair_id"] for r in sorted(rows, key=lambda r: (-r["input_token_count"],
              rank("QUALIFICATION_PACKED", r["trial_id"]), r["trial_id"]))[:size]]


def contract():
    implementation_paths = [
        "scripts/build_maideup_pairwise_primary_v1_qualification_suite.py",
        "scripts/run_maideup_pairwise_primary_v1_runtime_qualification.py",
        "scripts/audit_maideup_pairwise_primary_v1_runtime_qualification.py",
        "tests/test_build_maideup_pairwise_primary_v1_qualification_suite.py",
        "tests/test_run_maideup_pairwise_primary_v1_runtime_qualification.py",
        "tests/test_audit_maideup_pairwise_primary_v1_runtime_qualification.py",
        "slurm/run_maideup_pairwise_primary_v1_runtime_qualification.sbatch",
        "scripts/verify_maideup_judge_backend_fingerprint_v1.py",
        "scripts/fingerprint_generation_models.py",
        "scripts/validate_generation_model_registry.py",
        "scripts/validate_generation_model_registry_v2.py",
        "configs/generation/decoding_config_v1.json"]
    gemma_config_source = c4.TRANSFORMERS / "models/gemma3/configuration_gemma3.py"
    return {"schema_version": "maideup_pairwise_primary_runtime_qualification_contract_v1",
            "qualification_implementation_revision": 2,
            "initial_attempt_preserved": "reports/maideup_pairwise_primary_v1/checkpoint5_runtime_qualification_v1",
            "implementation_bindings": [{"path": path, "sha256": c4.file_sha(ROOT / path)} for path in implementation_paths]
                + [{"path": str(gemma_config_source), "sha256": c4.file_sha(gemma_config_source)}],
            "experiment_id": p.EXPERIMENT_ID, "root_seed": p.ROOT_SEED,
            "qualification_only": True, "scientific_use": False, "production_authorized": False,
            "frozen_upstream": verify_frozen(), "candidate_batch_sizes": [1, 2, 4, 8, 16],
            "candidate_order_rule": "ascending; first equivalence/resource failure stops all larger candidates",
            "reference": "unmodified native model.generate at B=1, two fresh Python processes/model loads on one GPU allocation",
            "per_example_rng": "candidate only: scoped native torch.multinomial interception; one CUDA Generator per trial, native one-row draws; finished streams draw no more tokens",
            "core_hash_namespace": "QUALIFICATION_CORE",
            "context_tiebreak_namespace": "QUALIFICATION_CONTEXT_STRESS",
            "imbalance_tiebreak_namespace": "QUALIFICATION_IMBALANCE_STRESS",
            "packed_tiebreak_namespace": "QUALIFICATION_PACKED",
            "core_cells": "language x sentiment x assigned_generator; prefer one HUMAN_A and one AI_A",
            "review_imbalance_formula": "abs(A_review_tokens-B_review_tokens)/max(A_review_tokens,B_review_tokens,1); max across eight native tokenizers; symmetric in HUMAN/AI",
            "context_stress_formula": "max((native_input_tokens+64)/supported_context_limit) across all judges and O1/O2",
            "suite_counts": {"balanced_core": 320, "context_stress": 40, "length_imbalance_stress": 40},
            "qualification_trials_per_judge": 1600, "full_sweep_trials_per_judge": 38396,
            "context_reserve": 64, "context_basis": "minimum of finite local text/model context limits (including realized native AutoConfig defaults when omitted from JSON) and existing 8192-token registry operational cap; ignore tokenizer sentinels",
            "generation_kwargs": p.GENERATION_KWARGS,
            "decode_path": "tokenizer.decode(continuation_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)",
            "seed_method": "torch.manual_seed(S); torch.cuda.manual_seed(S), immediately before native generation",
            "fresh_context": "new native input and model.generate call; no past_key_values or prior messages supplied",
            "vram_reserved_fraction_max": 0.90, "tail_pair_selection": "first (9599 mod B) suite pairs in frozen pair order",
            "packed_selection": "per judge and pass, B largest suite native input lengths with SHA tie-break",
            "raw_output_policy": "retain model-invalid; no repair, reprompt, or validity-based tuning",
            "infrastructure_retry_policy": "no automatic retries; preserve each attempt; mismatch/OOM never transient",
            "checkpoint6_started": False}


def main():
    verify_frozen()
    verify_implementation()
    stress = defaultdict(lambda: {"context_utilization": 0.0, "length_imbalance": 0.0})
    sweep_bindings = []
    for backend in c4.BACKENDS:
        directory = ROOT / REPORT_REL / backend / "sweep"
        summary = c4.read_json(directory / "summary.json")
        require(summary["status"] == "PASS" and summary["trials_swept"] == 38396
                and summary["truncations"] == 0 and summary["context_failures"] == 0
                and summary["o1_repeat_input_matches"] == 9599, "sweep not complete: " + backend)
        records = directory / "native_inputs.jsonl"
        require(c4.file_sha(records) == summary["records_sha256"], "sweep hash drift")
        count = 0
        for row in c4.jsonl(records):
            count += 1
            score = stress[row["pair_id"]]
            score["context_utilization"] = max(score["context_utilization"], (row["input_token_count"]+64)/summary["supported_context_limit"])
            a, bb = row["review_A_token_count"], row["review_B_token_count"]
            score["length_imbalance"] = max(score["length_imbalance"], abs(a-bb)/max(a,bb,1))
        require(count == 38396, "sweep accounting")
        sweep_bindings.append({"backend_id": backend, "path": str(records.relative_to(ROOT)),
                               "sha256": c4.file_sha(records), "summary_sha256": c4.file_sha(directory / "summary.json")})
    pairs = list(c4.jsonl(ROOT / c4.PAIR_REL))
    rows, shortfalls = select_suite(pairs, stress)
    with (ROOT / SUITE_REL).open("xb") as handle:
        for row in rows:
            c4.write_row(handle, row)
    meta = {"schema_version": "maideup_pairwise_primary_qualification_suite_manifest_v1",
            "experiment_id": p.EXPERIMENT_ID, "qualification_only": True, "scientific_use": False,
            "suite_path": str(SUITE_REL), "suite_sha256": c4.file_sha(ROOT / SUITE_REL),
            "pairs": 400, "category_counts": dict(Counter(r["selection_reason"] for r in rows)),
            "orientation_counts": dict(Counter(r["o1_orientation"] for r in rows)),
            "orientation_shortfalls": shortfalls, "source_sweeps": sweep_bindings,
            "qualification_contract_sha256": c4.file_sha(ROOT / CONTRACT_REL), "frozen_upstream": verify_frozen()}
    c4.write_json(ROOT / SUITE_META_REL, meta)
    print(json.dumps({"status": "PASS", "suite_sha256": meta["suite_sha256"],
                      "category_counts": meta["category_counts"], "orientation_shortfalls": len(shortfalls)}))


if __name__ == "__main__":
    main()
