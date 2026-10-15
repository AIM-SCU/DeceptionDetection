#!/usr/bin/env python3
"""Freeze an outcome-blind ZS LOGO analysis slice, then check call availability."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from maideup_llm_judge_protocol_v1 import BACKENDS, LANGUAGES, ZERO_SHOT_CONDITIONS, build_logo_nonself_allocation, sha256_file
from build_maideup_zero_shot_production_index_v1 import call_record, load_context

OUT = ROOT / "docs/experiments/maideup_heatmap_step1_v1"
STEM = "zs_logo_analysis_allocation_freeze_v1"
POP = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_matched_population_v1.jsonl"
INDEX = ROOT / "data/manifests/maideup_llm_judge_zero_shot_production_v1/canonical_review_index_v1.jsonl"
REGISTRY = ROOT / "configs/judge/maideup_llm_judge_final_v1/judge_registry_v1.json"
CONFIG = ROOT / "configs/judge/maideup_llm_judge_zero_shot_production_v1/production_protocol_v1.json"
ALGORITHM = ROOT / "scripts/maideup_llm_judge_protocol_v1.py"
EXPECTED_HASHES = {
    POP: "c566c25ba57b7080bea0390fe36032da2b0a317ade73ff52a889080f16c906f1",
    INDEX: "a38c53286b0f5c19a5fd5cb7ada2837ee88ed479ef06bf8df6e7ea309e9b140c",
    REGISTRY: "eac89893de0d122c1201e7d9dbd889a074707c9885c4cde8299fd4dc5e3c1c0f",
    ALGORITHM: "5dbcba89728d070b6975c858e895f93c3662f76fb33a944238230b91e50271d4",
}
FIELDS = ["language", "judge_backend", "target_id", "generator_backend", "human_review_record_id", "generated_review_record_id"]


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_inputs():
    for path, expected in EXPECTED_HASHES.items():
        require(sha256_file(path) == expected, f"hash mismatch: {path}")
    registry = json.loads(REGISTRY.read_text())
    require(tuple(registry["backend_order"]) == BACKENDS, "registry/order mismatch")
    config = json.loads(CONFIG.read_text())
    require(config["frozen_inputs"]["primary_population"]["sha256"] == EXPECTED_HASHES[POP], "population not production-bound")
    manifest = json.loads((INDEX.parent / "production_index_manifest_v1.json").read_text())
    require(manifest["review_index"]["sha256"] == EXPECTED_HASHES[INDEX], "review index not production-bound")
    return config, manifest


def freeze():
    require(not any((OUT / f"{STEM}{suffix}").exists() for suffix in (".csv", "_manifest.json", "_validation.json", ".sha256")), "freeze already exists")
    check_inputs()
    population = {}
    by_language = defaultdict(list)
    for row in rows(POP):
        tid, language = row["target_id"], row["language"]
        require(tid not in population and language in LANGUAGES, "duplicate/invalid target")
        require(set(row["generated_record_identities"]) == set(BACKENDS), "population generator coverage")
        population[tid] = row
        by_language[language].append(tid)
    require(len(population) == 9599, "population count")
    reviews = {}
    review_count = Counter()
    for row in rows(INDEX):
        tid = row["target_id"]
        require(tid in population and row["language"] == population[tid]["language"], "out-of-population review")
        key = (tid, row["source_generator_backend"])
        require(key not in reviews, "duplicate review key")
        expected_id = population[tid]["human_record_identity"] if key[1] is None else population[tid]["generated_record_identities"][key[1]]
        require(row["review_record_id"] == expected_id, "review identity mismatch")
        reviews[key] = row["review_record_id"]
        review_count[tid] += 1
    require(len(reviews) == 86391 and all(v == 9 for v in review_count.values()), "review coverage")
    tmp = OUT / f".{STEM}.csv.tmp"
    counts = Counter()
    with tmp.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        for language in LANGUAGES:
            for judge in BACKENDS:
                assignments = build_logo_nonself_allocation(by_language[language], language, judge, ())
                require(len(assignments) == len(by_language[language]), "allocation coverage")
                require({r["target_id"] for r in assignments} == set(by_language[language]), "allocation target mismatch")
                quota = Counter(r["generator_backend"] for r in assignments)
                require(set(quota) == set(BACKENDS) - {judge} and max(quota.values()) - min(quota.values()) <= 1, "nonself/quota mismatch")
                for item in assignments:
                    tid, generator = item["target_id"], item["generator_backend"]
                    require(generator != judge and tid in population, "invalid assignment")
                    writer.writerow(dict(language=language, judge_backend=judge, target_id=tid, generator_backend=generator,
                                         human_review_record_id=reviews[(tid, None)], generated_review_record_id=reviews[(tid, generator)]))
                    counts[(language, judge, generator)] += 1
    require(sum(counts.values()) == 8 * 9599, "allocation row count")
    path = OUT / f"{STEM}.csv"
    tmp.replace(path)
    digest = sha256_file(path)
    manifest = {
        "schema_version": STEM, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "historical_production_allocation_found": False, "historical_production_binding": False,
        "created_after_inference": True, "allocation_algorithm_preexisting_and_frozen": True,
        "allocation_selected_using_predictions": False, "canonical_final_analysis_allocation": True,
        "historical_recovery": "FAIL: bounded search found no production-bound LOGO selection",
        "allocation_algorithm": {"path": str(ALGORITHM.relative_to(ROOT)), "sha256": EXPECTED_HASHES[ALGORITHM], "function": "build_logo_nonself_allocation"},
        "target_source": {"path": str(POP.relative_to(ROOT)), "sha256": EXPECTED_HASHES[POP]},
        "review_index": {"path": str(INDEX.relative_to(ROOT)), "sha256": EXPECTED_HASHES[INDEX]},
        "backend_registry": {"path": str(REGISTRY.relative_to(ROOT)), "sha256": EXPECTED_HASHES[REGISTRY]},
        "production_config": {"path": str(CONFIG.relative_to(ROOT)), "sha256": sha256_file(CONFIG)},
        "freeze_script": {"path": str(Path(__file__).relative_to(ROOT)), "sha256": sha256_file(Path(__file__))},
        "allocation_rules": "SHA-256 domain-separated ordering; no RNG seed; seven nonself generators; balanced floor(N/7) quotas and hashed remainder; zero exclusions; same assignment for both conditions",
        "exclusion_policy": "No zero-shot exclusions: all 9,599 targets bound to the completed universal production index are retained; no zero-shot exclusion manifest is bound to that index.",
        "language_order": list(LANGUAGES), "backend_order": list(BACKENDS), "row_count": 76792,
        "allocation_csv_sha256": digest, "git_commit": None,
    }
    (OUT / f"{STEM}_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (OUT / f"{STEM}.sha256").write_text(f"{digest}  {STEM}.csv\n")
    print(json.dumps({"frozen_rows": 76792, "sha256": digest, "peak_in_memory_reviews": len(reviews)}))


def validate():
    check_inputs()
    manifest = json.loads((OUT / f"{STEM}_manifest.json").read_text())
    require(sha256_file(OUT / f"{STEM}.csv") == manifest["allocation_csv_sha256"], "frozen allocation changed")
    config = json.loads(CONFIG.read_text())
    models, prompts, decoding_hash = load_context(config)
    db = sqlite3.connect(OUT / f".{STEM}_calls.sqlite3")
    try:
        db.execute("CREATE TABLE required (call_id TEXT PRIMARY KEY, condition TEXT, judge TEXT, role TEXT, terminal_status TEXT)")
        target_seen = set()
        counts = Counter()
        with (OUT / f"{STEM}.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = (row["language"], row["judge_backend"], row["target_id"])
                require(key not in target_seen, "duplicate allocation key")
                target_seen.add(key)
                for condition in ZERO_SHOT_CONDITIONS:
                    for role, review_id in (("HUMAN", row["human_review_record_id"]), ("AI GENERATED", row["generated_review_record_id"])):
                        # Text SHA is fetched below from the bound index, never from predictions.
                        counts[(condition, role)] += 1
        require(len(target_seen) == 76792, "allocation key count")
        review_by_id = {r["review_record_id"]: r for r in rows(INDEX)}
        require(len(review_by_id) == 86391, "review index duplicate")
        pending = []
        with (OUT / f"{STEM}.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                for condition in ZERO_SHOT_CONDITIONS:
                    for role, review_id in (("HUMAN", row["human_review_record_id"]), ("AI GENERATED", row["generated_review_record_id"])):
                        review = review_by_id[review_id]
                        require(review["target_id"] == row["target_id"] and review["language"] == row["language"], "review-to-allocation mismatch")
                        require(review["source_generator_backend"] == (None if role == "HUMAN" else row["generator_backend"]), "review role mismatch")
                        call = call_record(review, row["judge_backend"], condition, models, prompts, decoding_hash)
                        pending.append((call["call_id"], condition, row["judge_backend"], role, None))
                        if len(pending) == 5000:
                            db.executemany("INSERT INTO required VALUES (?,?,?,?,?)", pending); pending.clear()
        if pending:
            db.executemany("INSERT INTO required VALUES (?,?,?,?,?)", pending)
        db.commit()
        require(db.execute("SELECT COUNT(*) FROM required").fetchone()[0] == 307168, "required key count")
        observed = Counter()
        duplicate_terminal = Counter()
        attempt_count = 0
        root = ROOT / "reports/maideup_llm_judge_zero_shot_production_v1"
        for condition in ZERO_SHOT_CONDITIONS:
            for judge in BACKENDS:
                for shard in range(8):
                    path = root / condition / judge / f"shard_{shard:02d}" / "attempts.jsonl"
                    require(path.is_file(), f"missing attempt shard: {path}")
                    for attempt in rows(path):
                        attempt_count += 1
                        require(attempt["condition"] == condition and attempt["backend"] == judge, "attempt path identity mismatch")
                        status = attempt["status"]
                        require(status in {"completed_valid", "model_invalid", "infrastructure_failure"}, "unknown status")
                        if status == "infrastructure_failure":
                            continue
                        call_id = attempt["scientific_call_id"]
                        found = db.execute("SELECT terminal_status FROM required WHERE call_id=?", (call_id,)).fetchone()
                        if found is not None:
                            if found[0] is not None:
                                duplicate_terminal[condition] += 1
                            else:
                                db.execute("UPDATE required SET terminal_status=? WHERE call_id=?", (status, call_id))
                                observed[(condition, status)] += 1
        missing = dict(db.execute("SELECT condition, COUNT(*) FROM required WHERE terminal_status IS NULL GROUP BY condition").fetchall())
        invalid = dict(db.execute("SELECT condition, COUNT(*) FROM required WHERE terminal_status='model_invalid' GROUP BY condition").fetchall())
        result = {
            "schema_version": f"{STEM}_validation", "allocation_csv_sha256": manifest["allocation_csv_sha256"],
            "canonical_allocation_required_keys": {c: 153584 for c in ZERO_SHOT_CONDITIONS},
            "universal_production_keys": {c: 691128 for c in ZERO_SHOT_CONDITIONS},
            "observed_required_terminal_keys": {c: sum(observed[(c, s)] for s in ("completed_valid", "model_invalid")) for c in ZERO_SHOT_CONDITIONS},
            "missing_required_keys": {c: missing.get(c, 0) for c in ZERO_SHOT_CONDITIONS},
            "duplicate_required_terminal_keys": {c: duplicate_terminal[c] for c in ZERO_SHOT_CONDITIONS},
            "selected_terminal_invalid": {c: invalid.get(c, 0) for c in ZERO_SHOT_CONDITIONS},
            "selected_valid": {c: observed[(c, "completed_valid")] for c in ZERO_SHOT_CONDITIONS},
            "attempt_rows_scanned": attempt_count,
            "availability_not_historical_correspondence": True,
        }
        require(all(v == 0 for v in result["missing_required_keys"].values()), "required production call missing")
        require(all(v == 0 for v in result["duplicate_required_terminal_keys"].values()), "duplicate required terminal")
        result["verdict"] = "PASS"
        (OUT / f"{STEM}_validation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, sort_keys=True))
    finally:
        db.close()
        (OUT / f".{STEM}_calls.sqlite3").unlink(missing_ok=True)


if __name__ == "__main__":
    require(len(sys.argv) == 2 and sys.argv[1] in {"freeze", "validate"}, "usage: freeze|validate")
    (freeze if sys.argv[1] == "freeze" else validate)()
