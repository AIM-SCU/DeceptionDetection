#!/usr/bin/env python3
"""Outcome-blind, on-disk population comparisons for the 60-heatmap pipeline."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from maideup_llm_judge_protocol_v1 import BACKENDS, LANGUAGES, build_logo_nonself_allocation, sha256_file

STEP1 = ROOT / "docs/experiments/maideup_heatmap_step1_v1"
STEP2 = ROOT / "data/evaluation/maideup_heatmap_step2_v1"
OUT = ROOT / "data/evaluation/maideup_heatmap_step3a_v1"
EXCLUSIONS = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_deterministic_freeze_v1/demo_target_exclusions.csv"
FS_FREEZE = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_deterministic_freeze_v1/freeze_manifest.json"
ZS_ALLOC = STEP1 / "zs_logo_analysis_allocation_freeze_v1.csv"
METHODS = ("TRADITIONAL", "ZS_BINARY", "ZS_CONFIDENCE", "FS_BINARY", "FS_CONFIDENCE")
REGIMES = ("SEEN", "CROSS", "LOGO")
INVENTORY_FIELDS = ["method", "condition", "analysis_regime", "language", "cell_row_backend", "cell_col_backend",
                    "n_assigned", "n_valid", "n_invalid", "n_human_assigned", "n_ai_assigned", "n_human_valid",
                    "n_ai_valid", "n_unique_targets", "n_unique_reviews", "assigned_population_hash", "human_population_hash",
                    "ai_population_hash", "valid_population_hash"]
COMPARE_FIELDS = ["comparison_id", "comparison_type", "left_method", "right_method", "analysis_regime", "language",
                  "cell_row_backend", "cell_col_backend", "left_n", "right_n", "intersection_n", "left_only_n",
                  "right_only_n", "exact_assigned_population_match", "left_valid_n", "right_valid_n", "valid_intersection_n",
                  "left_valid_only_n", "right_valid_only_n", "exact_valid_population_match"]
DIFF_FIELDS = ["comparison_id", "comparison_type", "difference_scope", "side", "left_method", "right_method",
               "analysis_regime", "language", "cell_row_backend", "cell_col_backend", "target_id", "review_id",
               "true_label", "cause"]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def obs_key(language, target_id, review_id, true_label):
    """Canonical UTF-8 JSON array, no spaces or ASCII escaping; no prediction fields."""
    return json.dumps([language, target_id, review_id, true_label], ensure_ascii=False, separators=(",", ":"))


def fixture():
    one = obs_key("English", "t", "human::t", "HUMAN")
    require(one == '["English","t","human::t","HUMAN"]', "serialization fixture")
    require(obs_key("English", "t", "generated::a::t", "AI GENERATED") != one, "class/review identity fixture")
    left = [("a", 1), ("c", 0)]
    right = [("b", 1), ("c", 1)]
    require(list(merge_pairs(iter(left), iter(right))) == [("a", 1, None), ("b", None, 1), ("c", 0, 1)], "merge fixture")
    print("tiny identity and sorted-merge fixtures: PASS")


def merge_pairs(left, right):
    a = next(left, None); b = next(right, None)
    while a is not None or b is not None:
        if b is None or (a is not None and a[0] < b[0]):
            yield a[0], a[1], None; a = next(left, None)
        elif a is None or b[0] < a[0]:
            yield b[0], None, b[1]; b = next(right, None)
        else:
            yield a[0], a[1], b[1]; a = next(left, None); b = next(right, None)


class GzipCSV:
    def __init__(self, path, fields):
        self.raw = path.open("xb")
        self.gz = gzip.GzipFile(fileobj=self.raw, mode="wb", filename="", mtime=0)
        self.text = io.TextIOWrapper(self.gz, encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.text, fields, lineterminator="\n")
        self.writer.writeheader()
        self.count = 0

    def write(self, row):
        self.writer.writerow(row); self.count += 1

    def close(self):
        self.text.close(); self.raw.close()


def load_exclusions():
    rows = list(csv.DictReader(EXCLUSIONS.open(newline="", encoding="utf-8")))
    require(len(rows) == 70, "FS exclusion manifest count")
    primary = {r["target_id"] for r in rows if r["in_primary_scored_population"] == "yes"}
    require(len(primary) == 35 and all(int(r["scored_rows_excluded"]) == 9 for r in rows if r["target_id"] in primary), "FS primary exclusion count/rows")
    freeze = json.loads(FS_FREEZE.read_text())
    require(freeze["scored_population"]["exclusion_targets_in_primary_population"] == 35 and freeze["scored_population"]["remaining_by_class"]["HUMAN"] == 9564, "FS freeze mismatch")
    return primary


def build_database(db, step2, excluded):
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE observations (cell_id INTEGER NOT NULL, obs TEXT NOT NULL, target TEXT NOT NULL, review TEXT NOT NULL, truth TEXT NOT NULL, valid INTEGER NOT NULL, PRIMARY KEY(cell_id, obs)) WITHOUT ROWID")
    db.execute("CREATE TABLE projected (method TEXT NOT NULL, regime TEXT NOT NULL, obs TEXT NOT NULL, PRIMARY KEY(method, regime, obs)) WITHOUT ROWID")
    cells = {}; cell_ids = {}; counts = Counter(); excluded_seen = Counter()
    fs_logo_targets = defaultdict(set)
    for method in METHODS:
        path = ROOT / step2["outputs"][method]["path"]
        require(sha256_file(path) == step2["outputs"][method]["sha256"], "Step-2 output hash changed")
        n = 0
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                n += 1
                regime, language = row["analysis_regime"], row["language"]
                require(regime in REGIMES and language in LANGUAGES and row["method"] == method, "Step-2 row identity")
                truth, target, review = row["true_label"], row["target_id"], row["review_id"]
                require(truth in {"HUMAN", "AI GENERATED"} and row["valid_prediction"] in {"True", "False"}, "labels/validity")
                valid = int(row["valid_prediction"] == "True")
                ck = (method, regime, language, row["cell_row_backend"], row["cell_col_backend"])
                if ck not in cells:
                    cid = len(cells) + 1; cells[ck] = cid; cell_ids[cid] = ck
                cid = cells[ck]
                obs = obs_key(language, target, review, truth)
                db.execute("INSERT INTO observations VALUES (?,?,?,?,?,?)", (cid, obs, target, review, truth, valid))
                db.execute("INSERT OR IGNORE INTO projected VALUES (?,?,?)", (method, regime, obs))
                counts[(method, regime)] += 1
                if method.startswith("FS_") and regime == "LOGO" and truth == "AI GENERATED":
                    fs_logo_targets[(language, row["cell_col_backend"])].add(target)
                if target in excluded:
                    excluded_seen[(method, regime)] += 1
        require(n == step2["outputs"][method]["rows"], "Step-2 physical row count")
        db.commit()
    return cells, cell_ids, counts, excluded_seen, fs_logo_targets


def inventory_for(db, cell_ids):
    result = {}; rows = []
    for cid, (method, regime, language, row_backend, col_backend) in sorted(cell_ids.items(), key=lambda kv: kv[1]):
        counts = Counter(); targets = set(); reviews = set()
        hashes = {k: hashlib.sha256() for k in ("assigned", "human", "ai", "valid")}
        for obs, target, review, truth, valid in db.execute("SELECT obs,target,review,truth,valid FROM observations WHERE cell_id=? ORDER BY obs", (cid,)):
            encoded = (obs + "\n").encode("utf-8")
            hashes["assigned"].update(encoded)
            hashes["human" if truth == "HUMAN" else "ai"].update(encoded)
            if valid: hashes["valid"].update(encoded)
            counts[(truth, valid)] += 1; targets.add(target); reviews.add(review)
        assigned = sum(counts.values()); n_valid = counts[("HUMAN", 1)] + counts[("AI GENERATED", 1)]
        row = dict(method=method, condition="logistic_regression" if method == "TRADITIONAL" else method,
                   analysis_regime=regime, language=language, cell_row_backend=row_backend, cell_col_backend=col_backend,
                   n_assigned=assigned, n_valid=n_valid, n_invalid=assigned-n_valid,
                   n_human_assigned=counts[("HUMAN", 0)]+counts[("HUMAN", 1)],
                   n_ai_assigned=counts[("AI GENERATED", 0)]+counts[("AI GENERATED", 1)],
                   n_human_valid=counts[("HUMAN", 1)], n_ai_valid=counts[("AI GENERATED", 1)],
                   n_unique_targets=len(targets), n_unique_reviews=len(reviews),
                   assigned_population_hash=hashes["assigned"].hexdigest(), human_population_hash=hashes["human"].hexdigest(),
                   ai_population_hash=hashes["ai"].hexdigest(), valid_population_hash=hashes["valid"].hexdigest())
        rows.append(row); result[(method, regime, language, row_backend, col_backend)] = row
    return rows, result


def stream_cell(db, cid):
    for obs, valid in db.execute("SELECT obs,valid FROM observations WHERE cell_id=? ORDER BY obs", (cid,)):
        yield obs, valid


def stream_projection(db, method, regime):
    for (obs,) in db.execute("SELECT obs FROM projected WHERE method=? AND regime=? ORDER BY obs", (method, regime)):
        yield obs, 1


def compare(left, right, meta, diff_writer, excluded, compare_valid=True):
    summary = Counter()
    for obs, lv, rv in merge_pairs(iter(left), iter(right)):
        present_l, present_r = lv is not None, rv is not None
        valid_l, valid_r = (lv == 1, rv == 1) if compare_valid else (False, False)
        summary["left_n"] += present_l; summary["right_n"] += present_r
        summary["intersection_n"] += present_l and present_r
        summary["left_valid_n"] += valid_l; summary["right_valid_n"] += valid_r
        summary["valid_intersection_n"] += valid_l and valid_r
        if present_l != present_r or valid_l != valid_r:
            language, target, review, truth = json.loads(obs)
            if present_l == present_r and valid_l != valid_r:
                cause = "terminal_invalidity"
            elif meta["comparison_type"] == "ZS_VS_FS":
                cause = "frozen_fs_demo_target_exclusion" if target in excluded else (
                    "frozen_logo_reallocation_after_fs_exclusions" if meta["analysis_regime"] == "LOGO" and truth == "AI GENERATED" else "UNEXPLAINED")
            elif meta["comparison_type"] == "BINARY_VS_CONFIDENCE":
                cause = "terminal_invalidity" if present_l == present_r and valid_l != valid_r else "UNEXPLAINED_ASSIGNED"
            else:
                cause = "detector_test_vs_judge_scored_population_or_logo_slice"
            for scope, differs, lflag, rflag in (("ASSIGNED", present_l != present_r, present_l, present_r),
                                                ("VALID", valid_l != valid_r, valid_l, valid_r)):
                if differs:
                    side = "LEFT_ONLY" if lflag else "RIGHT_ONLY"
                    diff_writer.write({**{k: meta[k] for k in ("comparison_id", "comparison_type", "left_method", "right_method", "analysis_regime", "language", "cell_row_backend", "cell_col_backend")},
                                       "difference_scope": scope, "side": side, "target_id": target, "review_id": review,
                                       "true_label": truth, "cause": cause})
    summary["left_only_n"] = summary["left_n"] - summary["intersection_n"]
    summary["right_only_n"] = summary["right_n"] - summary["intersection_n"]
    summary["left_valid_only_n"] = summary["left_valid_n"] - summary["valid_intersection_n"]
    summary["right_valid_only_n"] = summary["right_valid_n"] - summary["valid_intersection_n"]
    require(summary["intersection_n"]+summary["left_only_n"]==summary["left_n"] and summary["intersection_n"]+summary["right_only_n"]==summary["right_n"], "intersection arithmetic")
    return {**meta, **{k: summary[k] for k in ("left_n", "right_n", "intersection_n", "left_only_n", "right_only_n")},
            **{k: (summary[k] if compare_valid else None) for k in ("left_valid_n", "right_valid_n", "valid_intersection_n", "left_valid_only_n", "right_valid_only_n")},
            "exact_assigned_population_match": summary["left_only_n"] == summary["right_only_n"] == 0,
            "exact_valid_population_match": (summary["left_valid_only_n"] == summary["right_valid_only_n"] == 0) if compare_valid else None}


def build():
    require(not OUT.exists(), "Step-3A output namespace already exists")
    step2_manifest_path = STEP2 / "heatmap_step2_manifest_v1.json"
    step2 = json.loads(step2_manifest_path.read_text())
    require(step2["status"] == "PASS", "Step 2 not passed")
    require(sha256_file(ZS_ALLOC) == step2["zs_logo_allocation_sha256"], "ZS allocation hash")
    excluded = load_exclusions()
    OUT.mkdir(parents=True)
    db_path = OUT / ".population.sqlite3"
    db = sqlite3.connect(db_path)
    inventory_out = GzipCSV(OUT / "heatmap_step3a_population_inventory_v1.csv.gz", INVENTORY_FIELDS)
    comparisons_out = GzipCSV(OUT / "heatmap_step3a_population_comparisons_v1.csv.gz", COMPARE_FIELDS)
    differences_out = GzipCSV(OUT / "heatmap_step3a_population_differences_v1.csv.gz", DIFF_FIELDS)
    try:
        cells, cell_ids, source_counts, excluded_seen, fs_logo_targets = build_database(db, step2, excluded)
        expected_counts = json.loads((STEP2 / "heatmap_step2_validation_v1.json").read_text())["rows_by_method_regime"]
        require({f"{m}/{r}": source_counts[(m,r)] for m in METHODS for r in REGIMES} == {k:int(v) for k,v in expected_counts.items()}, "Step-2 regime totals")
        require(len(cells) == 3600, "primitive cell count")
        # Explain FS LOGO membership from its preexisting post-exclusion allocator.
        retained_by_language = defaultdict(set)
        for language, judge, target in ((r["language"], r["judge_backend"], r["target_id"])
                                        for r in csv.DictReader(ZS_ALLOC.open(newline="", encoding="utf-8"))):
            if target not in excluded: retained_by_language[language].add(target)
        expected_fs_logo = {}
        for language in LANGUAGES:
            for judge in BACKENDS:
                allocation = build_logo_nonself_allocation(retained_by_language[language], language, judge)
                for item in allocation:
                    expected_fs_logo[(language, judge, item["target_id"])] = item["generator_backend"]
        require(len(expected_fs_logo) == 8*9564, "FS LOGO expected count")
        for method in ("FS_BINARY", "FS_CONFIDENCE"):
            for language in LANGUAGES:
                for judge in BACKENDS:
                    cid = cells[(method, "LOGO", language, "", judge)]
                    actual = {}
                    for target, review, truth in db.execute("SELECT target,review,truth FROM observations WHERE cell_id=?", (cid,)):
                        if truth == "AI GENERATED":
                            generator = review.split("::", 2)[1]
                            actual[target] = generator
                    require(len(actual) == len(retained_by_language[language]), "FS LOGO AI count")
                    require(all(expected_fs_logo[(language,judge,target)] == generator for target,generator in actual.items()), "FS LOGO allocation differs from frozen post-exclusion rule")
        inventory_rows, inventory_map = inventory_for(db, cell_ids)
        for row in inventory_rows: inventory_out.write(row)
        # Recompute every population hash from the on-disk source as a deterministic rerun check.
        second_rows, _ = inventory_for(db, cell_ids)
        require(inventory_rows == second_rows, "nondeterministic population hashes")
        require(sum(int(r["n_assigned"]) for r in inventory_rows) == sum(source_counts.values()), "inventory total")
        comparison_tallies = Counter(); cause_counts = Counter()
        pairings = [("ZS_BINARY", "ZS_CONFIDENCE", "BINARY_VS_CONFIDENCE"),
                    ("FS_BINARY", "FS_CONFIDENCE", "BINARY_VS_CONFIDENCE"),
                    ("ZS_BINARY", "FS_BINARY", "ZS_VS_FS"),
                    ("ZS_CONFIDENCE", "FS_CONFIDENCE", "ZS_VS_FS")]
        for left_method, right_method, ctype in pairings:
            for regime in REGIMES:
                for language in LANGUAGES:
                    for row_backend in ([""] if regime == "LOGO" else BACKENDS):
                        for col_backend in (BACKENDS if regime == "CROSS" else ([row_backend] if regime == "SEEN" else BACKENDS)):
                            if regime == "CROSS" and row_backend == col_backend: continue
                            cell_key = (regime, language, row_backend, col_backend)
                            lc = cells[(left_method, *cell_key)]; rc = cells[(right_method, *cell_key)]
                            meta = dict(comparison_id=f"{left_method}__{right_method}__{regime}__{language}__{row_backend}__{col_backend}",
                                        comparison_type=ctype, left_method=left_method, right_method=right_method,
                                        analysis_regime=regime, language=language, cell_row_backend=row_backend, cell_col_backend=col_backend)
                            result = compare(stream_cell(db,lc), stream_cell(db,rc), meta, differences_out, excluded)
                            comparisons_out.write(result)
                            comparison_tallies[(ctype,regime,"left_only")] += result["left_only_n"]
                            comparison_tallies[(ctype,regime,"right_only")] += result["right_only_n"]
        # Detector/judge: direct Seen cells share evaluated generator; Cross/LOGO axis roles differ,
        # so only the deduplicated regime-level review projection is intrinsically aligned.
        for judge_method in METHODS[1:]:
            for language in LANGUAGES:
                for backend in BACKENDS:
                    lc = cells[("TRADITIONAL", "SEEN", language, backend, backend)]
                    rc = cells[(judge_method, "SEEN", language, backend, backend)]
                    meta = dict(comparison_id=f"TRADITIONAL__{judge_method}__SEEN__{language}__{backend}",
                                comparison_type="DETECTOR_JUDGE_SEEN_CELL", left_method="TRADITIONAL", right_method=judge_method,
                                analysis_regime="SEEN", language=language, cell_row_backend=backend, cell_col_backend=backend)
                    comparisons_out.write(compare(stream_cell(db,lc), stream_cell(db,rc), meta, differences_out, excluded))
            for regime in REGIMES:
                meta = dict(comparison_id=f"TRADITIONAL__{judge_method}__{regime}__PANEL_PROJECTION",
                            comparison_type="DETECTOR_JUDGE_PANEL_PROJECTION", left_method="TRADITIONAL", right_method=judge_method,
                            analysis_regime=regime, language="ALL", cell_row_backend="", cell_col_backend="")
                comparisons_out.write(compare(stream_projection(db,"TRADITIONAL",regime), stream_projection(db,judge_method,regime), meta, differences_out, excluded, compare_valid=False))
        for writer in (inventory_out, comparisons_out, differences_out): writer.close()
        db.close(); db_path.unlink()
        # Difference reasons are validated from the written bounded artifact.
        with gzip.open(OUT / "heatmap_step3a_population_differences_v1.csv.gz", "rt", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["comparison_type"] == "ZS_VS_FS":
                    cause_counts[f"{row['difference_scope']}/{row['cause']}"] += 1
                    require(row["cause"] != "UNEXPLAINED", "unexplained ZS/FS observation difference")
        validation = {
            "status": "PASS", "schema_version": "maideup_heatmap_step3a_validation_v1",
            "step2_rows_accounted": sum(source_counts.values()), "primitive_cells": len(cells),
            "excluded_fs_primary_targets": len(excluded), "excluded_target_rows_seen_by_method_regime": {f"{m}/{r}": excluded_seen[(m,r)] for m in METHODS for r in REGIMES},
            "fs_logo_allocations_match_frozen_post_exclusion_algorithm": True,
            "population_hashes_deterministic_on_second_pass": True,
            "comparison_intersection_arithmetic": True,
            "unexplained_zs_fs_difference_records": 0,
            "zs_fs_difference_records_by_cause_and_scope": dict(cause_counts),
            "artifact_rows": {"inventory": inventory_out.count, "comparisons": comparisons_out.count, "differences": differences_out.count},
            "no_prediction_fields_read": True, "no_cross_matrix_cells": True,
        }
        (OUT / "heatmap_step3a_validation_v1.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
        manifest = {
            "schema_version": "maideup_heatmap_step3a_manifest_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS", "step1_contract": {"path": relative(STEP1 / "heatmap_contract_v1.yaml"), "sha256": sha256_file(STEP1 / "heatmap_contract_v1.yaml")},
            "step2_schema": {"path": relative(STEP2 / "heatmap_step2_canonical_schema_v1.json"), "sha256": sha256_file(STEP2 / "heatmap_step2_canonical_schema_v1.json")},
            "step2_manifest": {"path": relative(step2_manifest_path), "sha256": sha256_file(step2_manifest_path)},
            "step2_validation": {"path": relative(STEP2 / "heatmap_step2_validation_v1.json"), "sha256": sha256_file(STEP2 / "heatmap_step2_validation_v1.json")},
            "zs_logo_allocation": {"path": relative(ZS_ALLOC), "sha256": sha256_file(ZS_ALLOC)},
            "fs_exclusions": {"path": relative(EXCLUSIONS), "sha256": sha256_file(EXCLUSIONS)},
            "fs_freeze_manifest": {"path": relative(FS_FREEZE), "sha256": sha256_file(FS_FREEZE)},
            "comparison_script": {"path": relative(Path(__file__)), "sha256": sha256_file(Path(__file__))},
            "observation_identity": ["language", "target_id", "review_id", "true_label"],
            "cell_identity": ["method", "analysis_regime", "language", "cell_row_backend", "cell_col_backend"],
            "hash_serialization": "For each identity: UTF-8 JSON array [language,target_id,review_id,true_label], ensure_ascii=false, compact separators, followed by LF; sort serialized identities lexicographically and SHA-256 concatenate. Valid hash uses valid subset only.",
            "artifacts": {name: {"path": relative(OUT / filename), "rows": writer.count, "sha256": sha256_file(OUT / filename)} for name, filename, writer in
                          (("inventory","heatmap_step3a_population_inventory_v1.csv.gz",inventory_out),
                           ("comparisons","heatmap_step3a_population_comparisons_v1.csv.gz",comparisons_out),
                           ("differences","heatmap_step3a_population_differences_v1.csv.gz",differences_out))},
            "validation": {"path": relative(OUT / "heatmap_step3a_validation_v1.json"), "sha256": sha256_file(OUT / "heatmap_step3a_validation_v1.json")},
        }
        (OUT / "heatmap_step3a_manifest_v1.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"status": "PASS", "artifact_rows": validation["artifact_rows"], "zs_fs_causes": cause_counts}, sort_keys=True))
    finally:
        for writer in (inventory_out, comparisons_out, differences_out):
            if not writer.text.closed: writer.close()
        try: db.close()
        except Exception: pass


if __name__ == "__main__":
    require(len(sys.argv) == 2 and sys.argv[1] in {"fixture", "build"}, "usage: fixture|build")
    (fixture if sys.argv[1] == "fixture" else build)()
