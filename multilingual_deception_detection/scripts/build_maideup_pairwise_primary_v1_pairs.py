#!/usr/bin/env python3
"""Construct Checkpoint-2 pairs only; no trials, prompts, inference, or freeze.

Standard library only. Stream the release, retain at most 9,599 HUMAN and
76,792 compact GENERATED records, and discard text after verifying its hash.
The remainder network has at most 200 strata, eight generators, and unit
stratum-generator edges. Edmonds-Karp gives an exact, deterministic solution.
"""
from __future__ import annotations

import hashlib
import json
import resource
import shlex
import subprocess
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

EXPERIMENT_ID = "MAIDEUP_PAIRWISE_PRIMARY_V1"
EXPERIMENT_SHA256 = "7d8271d01322a154bdcf567a04f663a40d0b84796f5064c98e50fc608b2f24ee"
ROOT_SEED = 9043916140201550164
BUILDER_VERSION = "maideup_pairwise_primary_pairs_builder_v1"
CONTRACT_VERSION = "maideup_pairwise_primary_experiment_contract_v1"
HASH_VERSION = "maideup_pairwise_primary_hash_v1"
SCHEMA_VERSION = "maideup_pairwise_primary_pair_row_v1"
EXPECTED_TARGETS = 9599
GENERATORS = (
    "qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b",
    "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b",
)
ORIENTATIONS = ("HUMAN_A", "AI_A")
LANGUAGES = ("Chinese", "English", "French", "German", "Italian", "Korean",
             "Romanian", "Russian", "Spanish", "Turkish")
CITIES = ("Ankara", "Beijing", "Berlin", "Bucharest", "Madrid", "New Delhi",
          "Paris", "Rome", "Seoul", "Washington")
NAMESPACES = (
    "GENERATOR_GLOBAL_QUOTA", "GENERATOR_REMAINDER_STRATUM",
    "GENERATOR_REMAINDER_EDGE", "GENERATOR_REMAINDER_SINK",
    "GENERATOR_TARGET_ORDER", "GENERATOR_SLOT_ORDER",
    "ORIENTATION_GLOBAL_QUOTA", "ORIENTATION_ODD_CELL",
    "ORIENTATION_TARGET_ORDER", "DECODING",
)
ROOT = Path(__file__).resolve().parents[1]
SELECTOR = "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_matched_population_v1.jsonl"
POPULATION = "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_population_manifest_v1.json"
RELEASE_MANIFEST = "data/releases/maideup_multigen_v2_final_v1/maideup_multigen_v2_final_release_manifest_v1.json"
REVIEWS = "data/releases/maideup_multigen_v2_final_v1/benchmarks/matched_core/matched_8_backend_longform_v1.jsonl"
INPUT_HASHES = {
    SELECTOR: "c566c25ba57b7080bea0390fe36032da2b0a317ade73ff52a889080f16c906f1",
    POPULATION: "62644bcdd6eba5c6016c8db99efea03bd32e4fb6ac1d4405264eca37a663f95d",
    RELEASE_MANIFEST: "996fbe72068e03ce7e4d1f925d5f8e035bbae99a99bf5d4bd60e1ee4bb381a9b",
    REVIEWS: "00b88ecdb3eff9cff3addb1f83f2353c0f7e3c43ec79e0f2e202ca80209cdfaf",
}
CONTRACT_PATH = "configs/judge/maideup_pairwise_primary_v1/experiment_contract_v1.json"
BUILDER_PATH = "scripts/build_maideup_pairwise_primary_v1_pairs.py"
TEST_PATH = "tests/test_build_maideup_pairwise_primary_v1_pairs.py"
OUTPUT_DIR = "data/manifests/maideup_pairwise_primary_v1"
PAIR_PATH = OUTPUT_DIR + "/pair_manifest_v1.jsonl"
REPORT_PATH = OUTPUT_DIR + "/pair_manifest_build_report_v1.json"
MAX_LINE_BYTES = 4 * 1024 * 1024
METADATA = ("language", "city_name", "hotel_name", "sentiment", "original_split",
            "review_score", "score_derived_sentiment", "sentiment_disagreement")
AI_PROVENANCE = ("terminal_generation_status", "selected_attempt_number",
                 "selected_request_id", "selected_seed", "selected_source_artifact",
                 "selected_source_shard", "raw_sha256", "candidate_sha256",
                 "normalization_applied", "generation_provenance_family")


class BuildError(ValueError):
    """A frozen invariant failed; do not repair or relax it."""


def require(condition, message):
    if not condition:
        raise BuildError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def hash_digest(namespace, *parts):
    require(namespace in NAMESPACES, "unregistered hash namespace")
    require(all(isinstance(part, str) and "|" not in part for part in parts),
            "hash parts must be literal strings without the payload delimiter")
    payload = "|".join((EXPERIMENT_ID, str(ROOT_SEED), namespace, *parts))
    return hashlib.sha256(payload.encode("utf-8")).digest()


def derive_u63(namespace, *parts):
    return int.from_bytes(hash_digest(namespace, *parts)[:8], "big") & 0x7fffffffffffffff


def ranked(values, namespace, *context):
    return sorted(values, key=lambda identity: (hash_digest(namespace, *context, identity), identity))


def stratum_key(metadata):
    return json.dumps([metadata[name] for name in ("language", "city_name", "sentiment")],
                      ensure_ascii=False, separators=(",", ":"))


def cell_key(metadata, generator):
    return json.dumps([metadata[name] for name in ("language", "city_name", "sentiment")]
                      + [generator], ensure_ascii=False, separators=(",", ":"))


def global_quotas(total, identities, namespace):
    base, remainder = divmod(total, len(identities))
    extra = set(ranked(identities, namespace)[:remainder])
    return {identity: base + int(identity in extra) for identity in identities}


def allocate_remainders(stratum_sizes):
    """Exact bipartite max flow, with deterministic ordering of every edge."""
    require(bool(stratum_sizes) and all(type(n) is int and n > 0 for n in stratum_sizes.values()),
            "strata must have positive integer sizes")
    totals = global_quotas(sum(stratum_sizes.values()), GENERATORS, "GENERATOR_GLOBAL_QUOTA")
    common_base = sum(n // len(GENERATORS) for n in stratum_sizes.values())
    demand = {g: totals[g] - common_base for g in GENERATORS}
    require(all(n >= 0 for n in demand.values()), "negative global remainder demand")
    graph = defaultdict(list)

    def edge(left, right, capacity):
        forward = [right, len(graph[right]), capacity]
        reverse = [left, len(graph[left]), 0]
        graph[left].append(forward)
        graph[right].append(reverse)
        return forward

    source, sink = ("source",), ("sink",)
    slots = {}
    for s in ranked(stratum_sizes, "GENERATOR_REMAINDER_STRATUM"):
        node = ("stratum", s)
        edge(source, node, stratum_sizes[s] % len(GENERATORS))
        for g in ranked(GENERATORS, "GENERATOR_REMAINDER_EDGE", s):
            slots[s, g] = edge(node, ("generator", g), 1)
    for g in ranked(GENERATORS, "GENERATOR_REMAINDER_SINK"):
        edge(("generator", g), sink, demand[g])
    needed = sum(n % len(GENERATORS) for n in stratum_sizes.values())
    require(needed == sum(demand.values()), "remainder demands do not sum to supply")
    flow = 0
    while flow < needed:
        parents = {source: None}
        queue = deque([source])
        while queue and sink not in parents:
            left = queue.popleft()
            for index, item in enumerate(graph[left]):
                right, _, capacity = item
                if capacity and right not in parents:
                    parents[right] = (left, index)
                    queue.append(right)
        require(sink in parents, "exact stratum/global quotas are infeasible; no relaxation allowed")
        amount = needed - flow
        node = sink
        while node != source:
            left, index = parents[node]
            amount = min(amount, graph[left][index][2])
            node = left
        node = sink
        while node != source:
            left, index = parents[node]
            item = graph[left][index]
            item[2] -= amount
            graph[node][item[1]][2] += amount
            node = left
        flow += amount
    quotas = {s: {g: n // len(GENERATORS) + (1 - slots[s, g][2])
                  for g in GENERATORS} for s, n in stratum_sizes.items()}
    for s, n in stratum_sizes.items():
        require(sum(quotas[s].values()) == n and max(quotas[s].values()) - min(quotas[s].values()) <= 1,
                "stratum quota invariant failed")
    require({g: sum(q[g] for q in quotas.values()) for g in GENERATORS} == totals,
            "global quota invariant failed")
    return quotas, totals


def assign_generators(humans):
    strata = defaultdict(list)
    for target, row in humans.items():
        strata[stratum_key(row)].append(target)
    quotas, totals = allocate_remainders({s: len(targets) for s, targets in strata.items()})
    assignment = {}
    for s in sorted(strata):
        targets = ranked(strata[s], "GENERATOR_TARGET_ORDER", s)
        slots = [(g, index) for g in GENERATORS for index in range(quotas[s][g])]
        slots.sort(key=lambda item: (hash_digest("GENERATOR_SLOT_ORDER", s, item[0], str(item[1])), item))
        require(len(targets) == len(slots), "target/slot count mismatch")
        assignment.update((target, slot[0]) for target, slot in zip(targets, slots))
    require(set(assignment) == set(humans), "missing or extra generator assignment")
    require(dict(Counter(assignment.values())) == {g: n for g, n in totals.items() if n},
            "generator assignment does not match exact global quotas")
    return assignment, quotas, totals


def assign_orientations(humans, generators):
    cells = defaultdict(list)
    for target, row in humans.items():
        cells[cell_key(row, generators[target])].append(target)
    global_counts = global_quotas(len(humans), ORIENTATIONS, "ORIENTATION_GLOBAL_QUOTA")
    base = sum(len(targets) // 2 for targets in cells.values())
    odd_cells = ranked([c for c, targets in cells.items() if len(targets) % 2], "ORIENTATION_ODD_CELL")
    human_extras = global_counts["HUMAN_A"] - base
    require(0 <= human_extras <= len(odd_cells), "orientation quotas infeasible")
    human_odd = set(odd_cells[:human_extras])
    quotas, assignment = {}, {}
    for c in sorted(cells):
        targets = ranked(cells[c], "ORIENTATION_TARGET_ORDER", c)
        h = len(targets) // 2 + int(c in human_odd)
        quotas[c] = {"HUMAN_A": h, "AI_A": len(targets) - h}
        require(abs(h - (len(targets) - h)) <= 1, "cell orientation imbalance")
        assignment.update((target, "HUMAN_A" if index < h else "AI_A")
                          for index, target in enumerate(targets))
    require(dict(Counter(assignment.values())) == {o: n for o, n in global_counts.items() if n},
            "global orientation assignment mismatch")
    return assignment, quotas, global_counts


def reject_duplicate_json_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON object key")
        result[key] = value
    return result


def iter_jsonl(path):
    with Path(path).open("rb") as stream:
        number = 0
        while True:
            raw = stream.readline(MAX_LINE_BYTES + 1)
            if not raw:
                break
            number += 1
            require(len(raw) <= MAX_LINE_BYTES, "JSONL row exceeds safe 4-MiB bound")
            require(raw.strip(), "blank JSONL row")
            try:
                row = json.loads(raw.decode("utf-8"), object_pairs_hook=reject_duplicate_json_keys)
            except (UnicodeError, ValueError) as exc:
                raise BuildError(f"{path}:{number}: {exc}") from exc
            require(isinstance(row, dict), "JSONL row must be an object")
            yield row


def read_json(path):
    require(Path(path).stat().st_size < 8 * 1024 * 1024, "unexpectedly large coordinating JSON")
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_json_keys)


def load_selector(path, expected_count=EXPECTED_TARGETS):
    selector = {}
    for row in iter_jsonl(path):
        target = row.get("target_id")
        require(isinstance(target, str) and target and "|" not in target, "invalid target identity")
        require(target not in selector, "duplicate selector target")
        require(row.get("schema_version") == "maideup_detector_matched_population_v1", "selector schema mismatch")
        require(row.get("human_record_identity") == "human::" + target, "HUMAN selector identity mismatch")
        require(row.get("generated_record_identities") == {g: "generated::" + g + "::" + target for g in GENERATORS},
                "selector generator identities mismatch")
        require(row.get("language") in LANGUAGES and row.get("original_split") in ("train", "validation", "test"),
                "selector metadata mismatch")
        selector[target] = (row["language"], row["original_split"])
        require(len(selector) <= expected_count <= EXPECTED_TARGETS, "selector exceeds bounded target count")
    require(len(selector) == expected_count, "selector target count mismatch")
    return selector


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_review_rows(rows, selector):
    """Validate every eligible realization; retain no review text."""
    humans, ai = {}, {target: {} for target in selector}
    verified_texts = 0
    for row in rows:
        target = row.get("target_id")
        if target not in selector:
            continue
        require(row.get("schema_version") == "maideup_multigen_v2_final_review_row_v1", "release row schema mismatch")
        require(row.get("matched_core_eligibility") is True and row.get("benchmark_eligible") is True,
                "eligible target has an ineligible release realization")
        require(not row.get("benchmark_global_contamination_flag"), "contaminated eligible realization")
        require(all(name in row for name in METADATA), "missing canonical target metadata")
        metadata = tuple(row[name] for name in METADATA)
        require((row["language"], row["original_split"]) == selector[target], "selector/release metadata mismatch")
        require(row["city_name"] in CITIES and row["sentiment"] in ("NEG", "POS"), "unexpected canonical stratum values")
        require(isinstance(row["hotel_name"], str) and row["hotel_name"].strip(), "missing hotel provenance")
        require(type(row["sentiment_disagreement"]) is bool, "invalid sentiment disagreement flag")
        require(row["sentiment_disagreement"] == (row["sentiment"] != row["score_derived_sentiment"]),
                "sentiment disagreement flag mismatch")
        text = row.get("rendered_review_text")
        require(isinstance(text, str) and text and "\ufffd" not in text, "empty or U+FFFD eligible text")
        text_hash = row.get("rendered_review_sha256")
        require(is_sha256(text_hash) and hashlib.sha256(text.encode("utf-8")).hexdigest() == text_hash,
                "rendered-review hash mismatch")
        verified_texts += 1
        label = row.get("detector_label")
        if label == "HUMAN":
            require(row.get("backend") is None, "HUMAN backend must be null")
            require(target not in humans, "duplicate HUMAN target realization")
            require(row.get("record_id") == "human::" + target, "HUMAN record identity mismatch")
            humans[target] = {name: row[name] for name in METADATA}
            humans[target].update(record_id=row["record_id"], rendered_review_sha256=text_hash,
                                  source_file=row.get("source_file"), source_data_row_index=row.get("source_data_row_index"))
        else:
            require(label == "GENERATED", "unexpected release source label")
            generator = row.get("backend")
            require(generator in GENERATORS, "extra or unknown generator")
            require(generator not in ai[target], "duplicate generated target realization")
            require(row.get("record_id") == "generated::" + generator + "::" + target, "AI record identity mismatch")
            require(all(name in row for name in AI_PROVENANCE), "missing selected AI provenance")
            require(row["terminal_generation_status"] == "accepted", "non-accepted final AI realization")
            require(type(row["selected_attempt_number"]) is int and 0 <= row["selected_attempt_number"] <= 3,
                    "unexpected selected attempt")
            require(isinstance(row["selected_request_id"], str) and row["selected_request_id"], "missing selected request")
            require(type(row["selected_seed"]) is int and row["selected_seed"] >= 0, "missing selected seed")
            require(isinstance(row["selected_source_artifact"], str) and row["selected_source_artifact"], "missing selected source")
            require(isinstance(row["selected_source_shard"], dict), "missing selected shard provenance")
            require(is_sha256(row["raw_sha256"]) and is_sha256(row["candidate_sha256"]), "invalid selected source hashes")
            require(type(row["normalization_applied"]) is bool and row["generation_provenance_family"], "invalid selection provenance")
            ai[target][generator] = {name: row[name] for name in AI_PROVENANCE}
            ai[target][generator].update(record_id=row["record_id"], rendered_review_sha256=text_hash, _metadata=metadata)
    require(set(humans) == set(selector), "missing HUMAN target realization")
    for target, records in ai.items():
        require(set(records) == set(GENERATORS), f"missing generator realization for {target}")
        expected = tuple(humans[target][name] for name in METADATA)
        for record in records.values():
            require(record.pop("_metadata") == expected, "HUMAN/AI target metadata mismatch")
    require(verified_texts == len(selector) * 9, "eligible review count mismatch")
    return humans, ai, verified_texts


def oriented_records(human, ai, orientation):
    require(orientation in ORIENTATIONS, "invalid orientation")
    h = (human["record_id"], "HUMAN", human["rendered_review_sha256"])
    a = (ai["record_id"], "AI", ai["rendered_review_sha256"])
    first, second = (h, a) if orientation == "HUMAN_A" else (a, h)
    result = {}
    for prefix, record in (("o1_review_A", first), ("o1_review_B", second),
                           ("o2_review_A", second), ("o2_review_B", first)):
        result[prefix + "_record_id"], result[prefix + "_source"], result[prefix + "_rendered_review_sha256"] = record
    return result


def check_seed_uniqueness(pair_rows):
    identities, numbers = set(), set()
    for row in pair_rows:
        pair_numbers = []
        for repeat in ("R1", "R2", "R3"):
            identity = (row["pair_id"], repeat)
            seed = row["seed_" + repeat]
            require(identity not in identities, "duplicate pair-repeat seed identity")
            require(type(seed) is int and 0 <= seed <= 0x7fffffffffffffff, "seed outside unsigned 63-bit range")
            require(seed not in numbers, "numeric decoding seed collision; no collision resolution allowed")
            identities.add(identity)
            numbers.add(seed)
            pair_numbers.append(seed)
        require(len(set(pair_numbers)) == 3, "within-pair decoding seed collision")
    return {"expected": len(pair_rows) * 3, "pair_repeat_identities": len(identities),
            "unique_numeric_seeds": len(numbers), "within_pair_collisions": 0,
            "global_numeric_collisions": 0, "status": "PASS"}


def construct_pairs(humans, ai):
    require(set(humans) == set(ai), "HUMAN/AI target universe mismatch")
    require(all(set(records) == set(GENERATORS) for records in ai.values()), "missing or extra generator")
    assignment, generator_quotas, generator_totals = assign_generators(humans)
    orientations, orientation_quotas, orientation_totals = assign_orientations(humans, assignment)
    pairs = []
    for target in sorted(humans):
        human = humans[target]
        generator = assignment[target]
        generated = ai[target][generator]
        pair_id = "pairwise_primary_v1::" + target
        row = {"schema_version": SCHEMA_VERSION, "experiment_id": EXPERIMENT_ID,
               "builder_version": BUILDER_VERSION, "contract_version": CONTRACT_VERSION,
               "hash_contract_version": HASH_VERSION, "root_seed": ROOT_SEED,
               "pair_id": pair_id, "target_id": target,
               **{name: human[name] for name in METADATA},
               "human_source_file": human.get("source_file"),
               "human_source_data_row_index": human.get("source_data_row_index"),
               "stratum_key": stratum_key(human), "human_record_id": human["record_id"],
               "human_rendered_review_sha256": human["rendered_review_sha256"],
               "assigned_generator": generator, "ai_record_id": generated["record_id"],
               "ai_rendered_review_sha256": generated["rendered_review_sha256"],
               "ai_selection_provenance": {name: generated[name] for name in AI_PROVENANCE},
               "orientation_cell_key": cell_key(human, generator),
               "o1_orientation": orientations[target],
               **oriented_records(human, generated, orientations[target]),
               **{"seed_" + repeat: derive_u63("DECODING", pair_id, repeat) for repeat in ("R1", "R2", "R3")}}
        pairs.append(row)
    observed_generator_counts = defaultdict(Counter)
    observed_orientation_counts = defaultdict(Counter)
    for row in pairs:
        observed_generator_counts[row["stratum_key"]][row["assigned_generator"]] += 1
        observed_orientation_counts[row["orientation_cell_key"]][row["o1_orientation"]] += 1
    require({s: {g: counts[g] for g in GENERATORS} for s, counts in observed_generator_counts.items()} == generator_quotas,
            "observed per-stratum generator counts differ from exact quotas")
    require({c: {o: counts[o] for o in ORIENTATIONS} for c, counts in observed_orientation_counts.items()} == orientation_quotas,
            "observed per-cell orientation counts differ from exact quotas")
    require({r["target_id"] for r in pairs} == set(humans) and len(pairs) == len(humans),
            "output target membership mismatch")
    seed_report = check_seed_uniqueness(pairs)
    swap_count = sum(all(row["o2_review_" + left + suffix] == row["o1_review_" + right + suffix]
                         for left, right in (("A", "B"), ("B", "A"))
                         for suffix in ("_record_id", "_source", "_rendered_review_sha256")) for row in pairs)
    require(swap_count == len(humans), "O2 is not an exact O1 swap")
    require(len({row["pair_id"] for row in pairs}) == len(humans), "duplicate pair identity")
    report = {
        "human_targets": len(humans), "pair_rows": len(pairs), "duplicate_targets": 0,
        "missing_targets": 0, "unexpected_targets": 0,
        "per_generator": generator_totals,
        "per_language": dict(sorted(Counter(r["language"] for r in pairs).items())),
        "per_city": dict(sorted(Counter(r["city_name"] for r in pairs).items())),
        "per_sentiment": dict(sorted(Counter(r["sentiment"] for r in pairs).items())),
        "generator_strata": [{"stratum_key": s, "targets": sum(q.values()), "counts": q}
                             for s, q in sorted(generator_quotas.items())],
        "maximum_stratum_generator_imbalance": max(max(q.values()) - min(q.values()) for q in generator_quotas.values()),
        "o1_global_counts": orientation_totals,
        "orientation_cells": [{"orientation_cell_key": c, "targets": sum(q.values()), "counts": q}
                              for c, q in sorted(orientation_quotas.items())],
        "maximum_cell_orientation_imbalance": max(abs(q["HUMAN_A"] - q["AI_A"]) for q in orientation_quotas.values()),
        "o2_exact_swaps": swap_count, "seeds": seed_report,
        "sentiment_disagreement_targets_preserved": [r["target_id"] for r in pairs if r["sentiment_disagreement"]],
        "invariants_status": "PASS", "independently_scientifically_frozen": False,
    }
    return pairs, report


def verify_input_bindings(root=ROOT):
    for relative, expected in INPUT_HASHES.items():
        if relative != REVIEWS:
            require(sha256_file(root / relative) == expected, "frozen input hash mismatch: " + relative)
    population = read_json(root / POPULATION)
    require(population["verdict"] == "PASS" and population["counts"]["detector_eligible_targets"] == EXPECTED_TARGETS,
            "detector population manifest mismatch")
    require(population["artifacts"]["matched_population"]["sha256"] == INPUT_HASHES[SELECTOR], "selector parent binding mismatch")
    require(population["frozen_inputs"]["release_manifest"]["sha256"] == INPUT_HASHES[RELEASE_MANIFEST], "release parent binding mismatch")
    require(population["frozen_inputs"]["matched_longform"]["sha256"] == INPUT_HASHES[REVIEWS], "review parent binding mismatch")
    for name, relative in (("release_manifest", RELEASE_MANIFEST), ("matched_longform", REVIEWS)):
        require(Path(population["frozen_inputs"][name]["path"]).resolve() == (root / relative).resolve(),
                "parent source path resolves to a different project")
    release = read_json(root / RELEASE_MANIFEST)
    require(release["final_dataset_release_frozen"] is True and release["generation_complete"] is True,
            "release is not frozen/completed")
    artifact_path = "benchmarks/matched_core/matched_8_backend_longform_v1.jsonl"
    artifacts = [r for r in release["release_artifacts"] if r["path"] == artifact_path]
    require(len(artifacts) == 1, "ambiguous matched-core release artifact")
    artifact = artifacts[0]
    require(artifact["sha256"] == INPUT_HASHES[REVIEWS] and artifact["rows"] == 87057,
            "release review binding mismatch")
    require((root / REVIEWS).stat().st_size == artifact["bytes"], "release review byte size mismatch")
    return [{"path": path, "sha256": digest,
             "verification": "recorded_frozen_hash_bound_to_verified_manifests; eligible_row_text_hashes_verified"
             if path == REVIEWS else "file_sha256_recomputed_matches"}
            for path, digest in INPUT_HASHES.items()]


def expected_contract():
    """Machine-readable, independently readable definition of this checkpoint."""
    contract = {
        "schema_version": CONTRACT_VERSION, "experiment_id": EXPERIMENT_ID,
        "experiment_id_sha256": EXPERIMENT_SHA256, "root_seed": ROOT_SEED,
        "builder_version": BUILDER_VERSION, "pair_schema_version": SCHEMA_VERSION,
        "checkpoint_scope": "pair_manifest_only; not independently frozen until Checkpoint 3",
        "expected_targets": EXPECTED_TARGETS, "generators": list(GENERATORS),
        "canonical_metadata": {"strata": ["language", "city_name", "sentiment"],
                               "sentiment": "source canonical sentiment unchanged",
                               "hotel_name": "provenance only, never an assignment stratum",
                               "original_split": "provenance only; all splits included",
                               "languages": list(LANGUAGES), "cities": list(CITIES)},
        "authoritative_inputs": [{"path": p, "sha256": h} for p, h in INPUT_HASHES.items()],
        "hash_contract": {"version": HASH_VERSION,
                          "payload": "MAIDEUP_PAIRWISE_PRIMARY_V1|9043916140201550164|<namespace>|<part1>|<part2>|...",
                          "encoding": "UTF-8, no trailing LF", "digest": "SHA-256",
                          "derive_u63": "first 8 digest bytes, big-endian, & 0x7fffffffffffffff",
                          "rank": "full digest ascending, literal identity as final tie-breaker",
                          "namespaces": list(NAMESPACES),
                          "delimiter_policy": "reject literal pipe in hash parts; no escaping or normalization"},
        "compound_keys": "compact UTF-8 JSON arrays, ensure_ascii=false; literal field strings unchanged",
        "pair_identity": "pairwise_primary_v1::<target_id>", "output_order": "lexicographic target_id",
        "generator_allocation": {
            "global": "floor(N/8) each; first N%8 hash-ranked generators under GENERATOR_GLOBAL_QUOTA receive +1",
            "strata": "floor(N_s/8) each plus exact bipartite max-flow extras",
            "flow": "source->stratum cap N_s%8; stratum->generator cap 1; generator->sink global remaining demand",
            "flow_algorithm": "Edmonds-Karp BFS, first discovered augmenting path; require full flow",
            "edge_order": "strata GENERATOR_REMAINDER_STRATUM; local edges GENERATOR_REMAINDER_EDGE(stratum_key,generator); sink GENERATOR_REMAINDER_SINK",
            "targets": "rank GENERATOR_TARGET_ORDER(stratum_key,target_id)",
            "slots": "unique (generator,zero-based ordinal); rank GENERATOR_SLOT_ORDER(stratum_key,generator,str(ordinal)); tuple final tie-breaker; zip targets to slots"},
        "orientation_allocation": {
            "cells": ["language", "city_name", "sentiment", "assigned_generator"],
            "global": "floor(N/2) each; first N%2 hash-ranked orientations under ORIENTATION_GLOBAL_QUOTA receive +1",
            "odd_cells": "rank ORIENTATION_ODD_CELL(cell_key); first global_HUMAN_A-sum(floor(cell_size/2)) receive HUMAN_A extra",
            "targets": "rank ORIENTATION_TARGET_ORDER(cell_key,target_id); first cell HUMAN_A quota get HUMAN_A, remainder AI_A",
            "O2": "mechanical exact swap of O1 record IDs, source labels, and rendered-text hashes"},
        "decoding_seeds": {"derive": "derive_u63(DECODING,pair_id,repeat)", "repeats": ["R1", "R2", "R3"],
                           "future_mapping_only": {"O1-R1": "seed_R1", "O2-R1": "seed_R1", "O1-R2": "seed_R2", "O1-R3": "seed_R3"},
                           "collision_policy": "STOP/FAIL on any duplicate identity or numeric collision; no resolution"},
        "source_policy": "exactly one HUMAN plus one accepted final row per frozen generator for every selector target; verify exact rendered text hashes and all metadata; retain no text",
        "pair_fields": ["schema_version", "experiment_id", "builder_version", "contract_version", "hash_contract_version", "root_seed",
                        "pair_id", "target_id", *METADATA, "human_source_file", "human_source_data_row_index",
                        "stratum_key", "human_record_id", "human_rendered_review_sha256", "assigned_generator",
                        "ai_record_id", "ai_rendered_review_sha256", "ai_selection_provenance", "orientation_cell_key", "o1_orientation",
                        *[prefix + suffix for prefix in ("o1_review_A", "o1_review_B", "o2_review_A", "o2_review_B")
                          for suffix in ("_record_id", "_source", "_rendered_review_sha256")], "seed_R1", "seed_R2", "seed_R3"],
        "source_labels": ["HUMAN", "AI"], "source_labels_judge_visible": False,
        "historical_pairwise_scientific_inputs": [], "overwrite_permitted": False,
        "runtime_rng_used": False, "inference_permitted": False, "slurm_submission_permitted": False,
        "report_self_hash": "detached; computed after writing and reported by CLI to avoid circular hashing",
    }
    properties = {name: {"type": "string"} for name in contract["pair_fields"]}
    for name in ("root_seed", "review_score", "seed_R1", "seed_R2", "seed_R3"):
        properties[name] = {"type": "integer"}
    properties["human_source_file"] = {"type": ["string", "null"]}
    properties["human_source_data_row_index"] = {"type": ["integer", "null"]}
    properties["sentiment_disagreement"] = {"type": "boolean"}
    properties["ai_selection_provenance"] = {"type": "object", "required": list(AI_PROVENANCE),
                                            "additionalProperties": False,
                                            "properties": {name: {} for name in AI_PROVENANCE}}
    properties["schema_version"]["const"] = SCHEMA_VERSION
    properties["experiment_id"]["const"] = EXPERIMENT_ID
    properties["root_seed"]["const"] = ROOT_SEED
    properties["assigned_generator"]["enum"] = list(GENERATORS)
    properties["sentiment"]["enum"] = ["NEG", "POS"]
    properties["o1_orientation"]["enum"] = list(ORIENTATIONS)
    for name in properties:
        if name.endswith("_source"):
            properties[name]["enum"] = ["HUMAN", "AI"]
        if name.endswith("_sha256"):
            properties[name]["pattern"] = "^[0-9a-f]{64}$"
        if name.startswith("seed_R"):
            properties[name].update(minimum=0, maximum=0x7fffffffffffffff)
    contract["pair_row_schema"] = {"$schema": "https://json-schema.org/draft/2020-12/schema",
                                   "title": SCHEMA_VERSION, "type": "object", "additionalProperties": False,
                                   "required": contract["pair_fields"], "properties": properties}
    return contract


def publish_artifacts(pairs, report, output_dir):
    """Exclusive creation; an existing namespace is a STOP, never an overwrite."""
    output_dir = Path(output_dir)
    require(not output_dir.exists(), "unexpected existing production namespace; STOP")
    output_dir.mkdir(parents=True, exist_ok=False)
    pair_path = output_dir / "pair_manifest_v1.jsonl"
    report_path = output_dir / "pair_manifest_build_report_v1.json"
    with pair_path.open("xb") as stream:
        for row in pairs:
            stream.write(canonical_bytes(row))
    report["pair_manifest"] = {"path": PAIR_PATH, "rows": len(pairs), "sha256": sha256_file(pair_path)}
    if "execution_safety" in report:
        report["execution_safety"]["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        require(report["execution_safety"]["peak_rss_kib"] < 2 * 1024 * 1024, "measured RSS exceeds audit ceiling")
    with report_path.open("xb") as stream:
        stream.write(canonical_bytes(report))
    return report["pair_manifest"]["sha256"], sha256_file(report_path)


def main():
    require(len(sys.argv) == 1, "no input overrides or alternative scientific populations permitted")
    require(not (ROOT / OUTPUT_DIR).exists(), "unexpected existing production namespace; STOP")
    require(hashlib.sha256(EXPERIMENT_ID.encode()).hexdigest() == EXPERIMENT_SHA256, "experiment identity mismatch")
    contract = read_json(ROOT / CONTRACT_PATH)
    require(contract == expected_contract(), "experiment contract differs from implemented frozen definition")
    input_bindings = verify_input_bindings()
    selector = load_selector(ROOT / SELECTOR)
    humans, ai, text_count = validate_review_rows(iter_jsonl(ROOT / REVIEWS), selector)
    pairs, report = construct_pairs(humans, ai)
    require(len(pairs) == EXPECTED_TARGETS, "production pair count mismatch")
    require(sorted(report["per_generator"].values()) == [1199] + [1200] * 7, "production generator totals mismatch")
    require(sorted(report["o1_global_counts"].values()) == [4799, 4800], "production orientation totals mismatch")
    require(set(report["per_language"]) == set(LANGUAGES), "production language universe mismatch")
    report.update(
        schema_version="maideup_pairwise_primary_pair_build_report_v1", experiment_id=EXPERIMENT_ID,
        experiment_id_sha256=EXPERIMENT_SHA256, root_seed=ROOT_SEED, hash_contract_version=HASH_VERSION,
        builder_version=BUILDER_VERSION, contract_version=CONTRACT_VERSION, status="PASS",
        expected_targets=EXPECTED_TARGETS, input_bindings=input_bindings,
        validated_eligible_review_rows=text_count, validated_ai_rows=len(selector) * 8,
        eligible_text_hashes_verified=text_count, source_metadata_mismatches=0,
        generator_stratum_count=len(report["generator_strata"]), orientation_cell_count=len(report["orientation_cells"]),
        command=shlex.join(["python3", "-B", *sys.argv]),
        artifacts={"builder": {"path": BUILDER_PATH, "sha256": sha256_file(ROOT / BUILDER_PATH)},
                   "tests": {"path": TEST_PATH, "sha256": sha256_file(ROOT / TEST_PATH)},
                   "experiment_contract": {"path": CONTRACT_PATH, "sha256": sha256_file(ROOT / CONTRACT_PATH)}},
        environmental_git_context={"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                                   "head_content_addresses_project": False},
        execution_safety={"strategy": "sequential bounded JSONL streaming; compact eligible metadata/provenance only; exact small max-flow; no full texts retained",
                          "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          "inference": False, "model_loading": False, "gpu": False,
                          "slurm_submission": False, "multiprocessing": False},
        deviations=[], checkpoint_3_validation_performed=False,
    )
    require(report["execution_safety"]["peak_rss_kib"] < 2 * 1024 * 1024, "measured RSS exceeds audit ceiling")
    pair_hash, report_hash = publish_artifacts(pairs, report, ROOT / OUTPUT_DIR)
    print(json.dumps({"status": "PASS", "pair_rows": len(pairs), "per_generator": report["per_generator"],
                      "o1_global_counts": report["o1_global_counts"], "peak_rss_kib": report["execution_safety"]["peak_rss_kib"],
                      "pair_manifest_sha256": pair_hash, "build_report_sha256": report_hash}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (BuildError, OSError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "STOP", "reason": str(exc)}), file=sys.stderr)
        sys.exit(1)
