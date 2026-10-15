#!/usr/bin/env python3
"""Compute secondary sensitivity metrics from frozen Step-3B identities."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from build_maideup_heatmap_step3c_v1 import (
    BACKENDS, LANGUAGES, METHODS, ROOT, GzipCSV, direct_f1, independent_metric,
    require, serialized_obs, serialized_prediction, sha,
)

S2 = ROOT / "data/evaluation/maideup_heatmap_step2_v1"
S3B = ROOT / "data/evaluation/maideup_heatmap_step3b_v1"
S3C = ROOT / "data/evaluation/maideup_heatmap_step3c_v1"
OUT = ROOT / "data/evaluation/maideup_heatmap_step3d_v1"
FAMILIES = ("DETECTOR_ANCHORED_SEEN", "DETECTOR_ANCHORED_CROSS", "FS_ANCHORED_LOGO")
JUDGES = METHODS[1:]
EXPECTED = {FAMILIES[0]: 15456, FAMILIES[1]: 108192, FAMILIES[2]: 153024}
EXPECTED_CELLS = {FAMILIES[0]: 400, FAMILIES[1]: 2800, FAMILIES[2]: 320}
FIELDS = ["analysis_namespace", "metric_row_id", "method", "condition", "analysis_regime", "language",
          "cell_row_backend", "cell_col_backend", "n_assigned", "n_valid", "n_invalid", "n_human_assigned",
          "n_ai_assigned", "n_human_valid", "n_ai_valid", "tp_ai", "fp_ai", "tn_ai", "fn_ai",
          "precision_ai", "recall_ai", "f1_ai", "assigned_population_hash", "valid_population_hash",
          "prediction_population_hash", "native_metric_row_id", "native_f1_ai",
          "f1_difference_matched_minus_native", "step3b_identity_sha256", "step3b_policy_sha256"]


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def csv_write(path, fields, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def native_key(family, method, lang, row, col):
    if family == FAMILIES[2]:
        return (method, "LOGO", lang, "", col)
    if method == "TRADITIONAL" and family == FAMILIES[1]:
        return (method, "CROSS", lang, col, row)
    return (method, "SEEN" if family == FAMILIES[0] else "CROSS", lang, row, col)


def add(db, family, method, r, source_regime, source_row, source_col, cell_row, cell_col):
    obs = serialized_obs(r["language"], r["target_id"], r["review_id"], r["true_label"])
    db.execute("INSERT INTO assigned VALUES (?,?,?,?,?,?,?,?,?,?,?,NULL,NULL,0)",
               (family, method, r["language"], cell_row, cell_col, obs, r["true_label"],
                source_regime, source_row, source_col, r["review_id"]))


def build():
    require(not OUT.exists(), "Step-3D package already exists")
    policy = S3B / "heatmap_step3b_metric_population_contract_v1.yaml"
    frozen_path = S3B / "heatmap_step3b_matched_population_manifest_v1.json"
    frozen = json.loads(frozen_path.read_text())
    step2_path = S2 / "heatmap_step2_manifest_v1.json"
    step2 = json.loads(step2_path.read_text())
    step3c_path = S3C / "heatmap_step3c_manifest_v1.json"
    step3c = json.loads(step3c_path.read_text())
    require(step2["status"] == step3c["status"] == "PASS", "upstream status")
    require("detector_judge_logo_matched_analysis: NOT_DEFINED" in policy.read_text(), "Step-3B policy changed")
    require(frozen["selection_uses_prediction_or_validity_fields"] is False, "outcome-blind freeze")
    for family in FAMILIES:
        meta = frozen["files"][family]
        require(meta["rows"] == EXPECTED[family] and sha(ROOT / meta["path"]) == meta["sha256"],
                f"frozen population hash/count: {family}")
    for method in METHODS:
        meta = step2["outputs"][method]
        require(sha(ROOT / meta["path"]) == meta["sha256"], f"Step-2 hash: {method}")
    native_path = S3C / "heatmap_step3c_primitive_metrics_v1.csv.gz"
    require(sha(native_path) == step3c["outputs"]["primitive_metrics"]["sha256"], "native ledger hash")
    native = {(r["method"], r["analysis_regime"], r["language"], r["cell_row_backend"], r["cell_col_backend"]): r
              for r in rows(native_path)}
    require(len(native) == 3600, "native metric cells")

    OUT.mkdir()
    db_path = OUT / ".matched_index.sqlite3"
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE assigned (family TEXT, method TEXT, language TEXT, cell_row TEXT, cell_col TEXT, "
               "obs TEXT, truth TEXT, source_regime TEXT, source_row TEXT, source_col TEXT, review TEXT, "
               "pred TEXT, valid INTEGER, found INTEGER NOT NULL, "
               "PRIMARY KEY(family,method,language,cell_row,cell_col,obs)) WITHOUT ROWID")
    try:
        identity_counts = Counter()
        for family in FAMILIES:
            for r in rows(ROOT / frozen["files"][family]["path"]):
                identity_counts[family] += 1
                if family == FAMILIES[2]:
                    judge = r["judge_backend"]
                    require(r["fs_source_regime"] == "LOGO" and r["zs_cell_col_backend"] == judge,
                            f"LOGO source roles: {r}")
                    for method in JUDGES:
                        if method.startswith("FS_"):
                            add(db, family, method, r, "LOGO", "", judge, "", judge)
                        else:
                            add(db, family, method, r, r["zs_source_regime"],
                                r["zs_cell_row_backend"], judge, "", judge)
                else:
                    regime = "SEEN" if family == FAMILIES[0] else "CROSS"
                    source, target = r["detector_source_backend"], r["detector_target_backend"]
                    judge = r["judge_backend"]
                    require(r["judge_evaluated_backend"] == target and judge == source and
                            ((source == target) == (regime == "SEEN")), f"detector roles: {r}")
                    add(db, family, "TRADITIONAL", r, regime, source, target, target, judge)
                    for method in JUDGES:
                        add(db, family, method, r, regime, target, judge, target, judge)
            require(identity_counts[family] == EXPECTED[family], f"identity rows: {family}")
            db.commit()
        expected_assignments = sum(EXPECTED[f] * (4 if f == FAMILIES[2] else 5) for f in FAMILIES)
        require(db.execute("SELECT COUNT(*) FROM assigned").fetchone()[0] == expected_assignments,
                "frozen assignment cardinality")
        db.execute("CREATE INDEX source_lookup ON assigned(method,source_regime,language,source_row,source_col,obs)")
        db.commit()

        source_matches = Counter()
        for method in METHODS:
            meta = step2["outputs"][method]
            scanned = 0
            for r in rows(ROOT / meta["path"]):
                scanned += 1
                obs = serialized_obs(r["language"], r["target_id"], r["review_id"], r["true_label"])
                valid = r["valid_prediction"]
                require(valid in {"True", "False"}, f"validity field: {method}")
                pred = r["pred_label"]
                require(pred in {"HUMAN", "AI GENERATED"} if valid == "True" else pred == "",
                        f"prediction label: {method}")
                before = db.total_changes
                db.execute("UPDATE assigned SET pred=?,valid=?,found=found+1 WHERE method=? AND source_regime=? "
                           "AND language=? AND source_row=? AND source_col=? AND obs=?",
                           (pred, int(valid == "True"), method, r["analysis_regime"], r["language"],
                            r["cell_row_backend"], r["cell_col_backend"], obs))
                source_matches[method] += db.total_changes - before
            require(scanned == meta["rows"], f"Step-2 physical row count: {method}")
            db.commit()
        require(sum(source_matches.values()) == expected_assignments, "source match count")
        bad = db.execute("SELECT family,method,language,cell_row,cell_col,obs,found FROM assigned "
                         "WHERE found<>1 LIMIT 1").fetchone()
        require(bad is None, f"missing/duplicate canonical source: {bad}")

        writer = GzipCSV(OUT / "heatmap_step3d_matched_primitive_metrics_v1.csv.gz", FIELDS)
        metrics = {}
        max_delta = 0.0
        query = "SELECT obs,truth,pred,valid FROM assigned WHERE family=? AND method=? AND language=? "
        query += "AND cell_row=? AND cell_col=? ORDER BY obs"
        cell_query = "SELECT DISTINCT family,method,language,cell_row,cell_col FROM assigned"
        cell_order = {f: i for i, f in enumerate(FAMILIES)}
        cells = sorted(db.execute(cell_query).fetchall(), key=lambda x:(cell_order[x[0]], METHODS.index(x[1]),
                       LANGUAGES.index(x[2]), BACKENDS.index(x[3]) if x[3] else -1, BACKENDS.index(x[4])))
        require(Counter(c[0] for c in cells) == Counter(EXPECTED_CELLS), "matched cell cardinality")
        for family, method, lang, cell_row, cell_col in cells:
            counts = Counter(); codes = bytearray()
            hashes = {name: hashlib.sha256() for name in ("assigned", "valid", "prediction")}
            for obs, truth, pred, valid in db.execute(query, (family, method, lang, cell_row, cell_col)):
                counts["n_assigned"] += 1
                counts["n_ai_assigned" if truth == "AI GENERATED" else "n_human_assigned"] += 1
                hashes["assigned"].update((obs + "\n").encode())
                if valid:
                    counts["n_valid"] += 1
                    counts["n_ai_valid" if truth == "AI GENERATED" else "n_human_valid"] += 1
                    if truth == "AI GENERATED": counts["tp_ai" if pred == "AI GENERATED" else "fn_ai"] += 1
                    else: counts["fp_ai" if pred == "AI GENERATED" else "tn_ai"] += 1
                    hashes["valid"].update((obs + "\n").encode())
                    language, target, review, _ = json.loads(obs)
                    hashes["prediction"].update((serialized_prediction(language, target, review, truth, pred) + "\n").encode())
                    codes.append(((truth == "AI GENERATED") << 1) | (pred == "AI GENERATED"))
                else:
                    counts["n_invalid"] += 1
            tp, fp, tn, fn = (counts[x] for x in ("tp_ai", "fp_ai", "tn_ai", "fn_ai"))
            independent_counts, independent_f1 = independent_metric(codes)
            f1 = direct_f1(tp, fp, fn)
            max_delta = max(max_delta, abs(independent_f1 - f1))
            require(independent_counts == (tp, fp, tn, fn) and abs(independent_f1 - f1) <= 1e-15,
                    f"independent metric: {family}/{method}/{lang}/{cell_row}/{cell_col}")
            require(counts["n_assigned"] == counts["n_valid"] + counts["n_invalid"] and
                    counts["n_valid"] == tp + fp + tn + fn and
                    counts["n_ai_valid"] == tp + fn and counts["n_human_valid"] == tn + fp and
                    counts["n_assigned"] == counts["n_ai_assigned"] + counts["n_human_assigned"],
                    f"count invariant: {family}/{method}/{lang}/{cell_row}/{cell_col}")
            nk = native_key(family, method, lang, cell_row, cell_col)
            require(nk in native, f"native link: {family}/{method}/{lang}/{cell_row}/{cell_col}")
            native_row = native[nk]
            key = (family, method, lang, cell_row, cell_col)
            row_id = "matched_" + hashlib.sha256(("maideup_heatmap_step3d_cell_v1\x00" +
                     json.dumps(key, separators=(",", ":"))).encode()).hexdigest()
            row = {"analysis_namespace": "MATCHED_COMPARISON_SENSITIVITY", "metric_row_id": row_id,
                   "method": method, "condition": "logistic_regression" if method == "TRADITIONAL" else method,
                   "analysis_regime": family, "language": lang, "cell_row_backend": cell_row,
                   "cell_col_backend": cell_col, **{x: counts[x] for x in FIELDS if x.startswith("n_")},
                   "tp_ai": tp, "fp_ai": fp, "tn_ai": tn, "fn_ai": fn,
                   "precision_ai": tp / (tp + fp) if tp + fp else 0.0,
                   "recall_ai": tp / (tp + fn) if tp + fn else 0.0, "f1_ai": f1,
                   "assigned_population_hash": hashes["assigned"].hexdigest(),
                   "valid_population_hash": hashes["valid"].hexdigest(),
                   "prediction_population_hash": hashes["prediction"].hexdigest(),
                   "native_metric_row_id": native_row["metric_row_id"], "native_f1_ai": native_row["f1_ai"],
                   "f1_difference_matched_minus_native": f1 - float(native_row["f1_ai"]),
                   "step3b_identity_sha256": frozen["files"][family]["sha256"],
                   "step3b_policy_sha256": sha(policy)}
            writer.write(row); metrics[key] = row
        writer.close()
        require(writer.count == 3520, "primitive row total")
        for family, lang, cell_row, cell_col in {(k[0], k[2], k[3], k[4]) for k in metrics}:
            group = [metrics[(family, m, lang, cell_row, cell_col)] for m in
                     (JUDGES if family == FAMILIES[2] else METHODS)]
            require(len({r["assigned_population_hash"] for r in group}) == 1,
                    f"assigned hash mismatch: {family}/{lang}/{cell_row}/{cell_col}")

        prompt = []; detector = []
        for family in FAMILIES:
            for lang in LANGUAGES:
                for cell_row in (BACKENDS if family != FAMILIES[2] else ("",)):
                    for cell_col in BACKENDS:
                        if family == FAMILIES[0] and cell_row != cell_col: continue
                        if family == FAMILIES[1] and cell_row == cell_col: continue
                        base = (family, lang, cell_row, cell_col)
                        for zs, fs in (("ZS_BINARY", "FS_BINARY"), ("ZS_CONFIDENCE", "FS_CONFIDENCE")):
                            z, f = (metrics[(family, m, lang, cell_row, cell_col)] for m in (zs, fs))
                            prompt.append({"analysis_namespace": "MATCHED_COMPARISON_SENSITIVITY", "analysis_regime": family,
                                           "language": lang, "cell_row_backend": cell_row, "cell_col_backend": cell_col,
                                           "zs_method": zs, "fs_method": fs, "zs_metric_row_id": z["metric_row_id"],
                                           "fs_metric_row_id": f["metric_row_id"],
                                           "common_assigned_population_hash": z["assigned_population_hash"],
                                           "assigned_population_equal": True, "zs_n_valid": z["n_valid"],
                                           "fs_n_valid": f["n_valid"], "zs_f1_ai": z["f1_ai"], "fs_f1_ai": f["f1_ai"],
                                           "delta_f1_fs_minus_zs": f["f1_ai"] - z["f1_ai"]})
                        if family != FAMILIES[2]:
                            t = metrics[(family, "TRADITIONAL", lang, cell_row, cell_col)]
                            for method in JUDGES:
                                j = metrics[(family, method, lang, cell_row, cell_col)]
                                detector.append({"analysis_namespace": "MATCHED_COMPARISON_SENSITIVITY",
                                                 "analysis_regime": family, "language": lang,
                                                 "cell_row_backend": cell_row, "cell_col_backend": cell_col,
                                                 "traditional_metric_row_id": t["metric_row_id"], "judge_metric_row_id": j["metric_row_id"],
                                                 "judge_method": method, "common_assigned_population_hash": t["assigned_population_hash"],
                                                 "traditional_n_valid": t["n_valid"], "judge_n_valid": j["n_valid"],
                                                 "traditional_f1_ai": t["f1_ai"], "judge_f1_ai": j["f1_ai"],
                                                 "delta_f1_judge_minus_traditional": j["f1_ai"] - t["f1_ai"]})
        require(len(prompt) == 1440 and len(detector) == 2560, "comparison counts")
        csv_write(OUT / "heatmap_step3d_prompt_comparisons_v1.csv", list(prompt[0]), prompt)
        csv_write(OUT / "heatmap_step3d_detector_judge_comparisons_v1.csv", list(detector[0]), detector)
        db.close(); db_path.unlink()
        validation = {"schema_version": "maideup_heatmap_step3d_validation_v1", "status": "PASS",
                      "analysis_namespace": "MATCHED_COMPARISON_SENSITIVITY", "primitive_cells": writer.count,
                      "primitive_cells_by_namespace": dict(Counter(k[0] for k in metrics)),
                      "frozen_identity_rows": dict(identity_counts), "source_matches_by_method": dict(source_matches),
                      "prompt_comparisons": len(prompt), "detector_judge_comparisons": len(detector),
                      "all_source_rows_matched_once": True, "all_assigned_hashes_match": True,
                      "all_count_invariants_pass": True, "independent_f1_tolerance": 1e-15,
                      "max_independent_f1_absolute_difference": max_delta,
                      "detector_anchored_logo_created": False, "cross_diagonal_primitive_created": False,
                      "heatmaps_generated": False}
        dump(OUT / "heatmap_step3d_validation_v1.json", validation)
        audit = ("# Step 3D matched-population sensitivity audit\n\n"
                 "Status: PASS. This package contains secondary matched results only.\n\n"
                 "Step-3B frozen identity files were verified by SHA-256 before metric computation. "
                 "Step-2 canonical predictions were joined by frozen role and observation identity. "
                 "Assigned membership was retained through terminal invalid predictions. "
                 "Each F1 was computed from integer confusion counts and checked against the "
                 "independent Step-3C harmonic precision/recall calculation at 1e-15 tolerance.\n\n"
                 "Primitive cells: 3,520 (Seen 400; Cross 2,800; FS LOGO 320). "
                 "Prompt comparisons: 1,440. Detector–judge comparisons: 2,560. "
                 "No Cross diagonal primitive or detector–judge LOGO comparison was created. "
                 "Native Step-3C metrics remain unchanged. No heatmaps were generated.\n")
        (OUT / "heatmap_step3d_audit_v1.md").write_text(audit)
        output_paths = sorted(p for p in OUT.iterdir() if p.is_file())
        manifest = {"schema_version": "maideup_heatmap_step3d_manifest_v1", "status": "PASS",
                    "analysis_namespace": "MATCHED_COMPARISON_SENSITIVITY",
                    "governing_inputs": {str(p.relative_to(ROOT)): sha(p) for p in
                         (policy, frozen_path, step2_path, step3c_path)},
                    "frozen_population_hashes": {f: frozen["files"][f]["sha256"] for f in FAMILIES},
                    "outputs": {p.name: {"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size,
                                         "sha256": sha(p)} for p in output_paths}}
        dump(OUT / "heatmap_step3d_manifest_v1.json", manifest)
        output_paths.append(OUT / "heatmap_step3d_manifest_v1.json")
        (OUT / "heatmap_step3d_checksums.sha256").write_text("".join(
            f"{sha(p)}  {p.name}\n" for p in output_paths))
        print(json.dumps({"status": "PASS", "primitive_cells": writer.count,
                          "prompt_comparisons": len(prompt), "detector_judge_comparisons": len(detector)}))
    finally:
        db.close()


if __name__ == "__main__":
    build()
