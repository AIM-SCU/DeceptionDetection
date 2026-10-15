#!/usr/bin/env python3
"""Freeze outcome-blind matched-population identities for Step 3B."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEP1 = ROOT / "docs/experiments/maideup_heatmap_step1_v1"
STEP2 = ROOT / "data/evaluation/maideup_heatmap_step2_v1"
STEP3A = ROOT / "data/evaluation/maideup_heatmap_step3a_v1"
OUT = ROOT / "data/evaluation/maideup_heatmap_step3b_v1"
JUDGES = ("ZS_BINARY", "ZS_CONFIDENCE", "FS_BINARY", "FS_CONFIDENCE")
FAMILIES = ("DETECTOR_ANCHORED_SEEN", "DETECTOR_ANCHORED_CROSS", "FS_ANCHORED_LOGO")
DET_FIELDS = ["language", "detector_source_backend", "detector_target_backend", "judge_evaluated_backend",
              "judge_backend", "target_id", "review_id", "true_label"]
LOGO_FIELDS = ["language", "judge_backend", "target_id", "review_id", "true_label", "generator_backend",
               "zs_source_regime", "zs_cell_row_backend", "zs_cell_col_backend", "fs_source_regime"]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def obs(row):
    return json.dumps([row["language"], row["target_id"], row["review_id"], row["true_label"]],
                      ensure_ascii=False, separators=(",", ":"))


def fixture():
    d = {"analysis_regime": "CROSS", "language": "English", "source_backend": "train_B", "target_backend": "generated_A",
         "target_id": "t", "review_id": "generated::generated_A::t", "true_label": "AI GENERATED"}
    assert detector_mapping(d) == ("generated_A", "train_B")
    h = {"true_label": "HUMAN", "cell_col_backend": "judge_B", "cell_row_backend": "", "analysis_regime": "LOGO"}
    a = {"true_label": "AI GENERATED", "target_backend": "generator_A", "cell_col_backend": "judge_B", "analysis_regime": "LOGO"}
    assert zs_logo_source(h) == ("LOGO", "", "judge_B")
    assert zs_logo_source(a) == ("CROSS", "generator_A", "judge_B")
    print("tiny Cross role and FS-anchored LOGO source fixtures: PASS")


def detector_mapping(row):
    if row["analysis_regime"] == "SEEN":
        require(row["source_backend"] == row["target_backend"], "detector Seen rule")
        return row["target_backend"], row["target_backend"]
    require(row["analysis_regime"] == "CROSS" and row["source_backend"] != row["target_backend"], "detector Cross rule")
    # Detector train B / test A -> judge evaluates A / judge B.
    return row["target_backend"], row["source_backend"]


def zs_logo_source(row):
    judge = row["cell_col_backend"]
    if row["true_label"] == "HUMAN":
        return "LOGO", "", judge
    generator = row["target_backend"]
    require(generator and generator != judge, "FS LOGO nonself")
    return "CROSS", generator, judge


class GzipCSV:
    def __init__(self, path, fields):
        self.path = path
        self.raw = path.open("xb")
        self.gz = gzip.GzipFile(fileobj=self.raw, mode="wb", filename="", mtime=0)
        self.text = io.TextIOWrapper(self.gz, encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.text, fields, lineterminator="\n")
        self.writer.writeheader(); self.count = 0

    def write(self, row):
        self.writer.writerow(row); self.count += 1

    def close(self):
        self.text.close(); self.raw.close()


def source_rows(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def build():
    require(not OUT.exists(), "Step-3B namespace already exists")
    s2_path = STEP2 / "heatmap_step2_manifest_v1.json"
    s3_path = STEP3A / "heatmap_step3a_manifest_v1.json"
    s2 = json.loads(s2_path.read_text()); s3 = json.loads(s3_path.read_text())
    require(s2["status"] == s3["status"] == "PASS", "prior gate not passed")
    require(s2["zs_logo_allocation_sha256"] == sha(STEP1 / "zs_logo_analysis_allocation_freeze_v1.csv"), "ZS allocation changed")
    for method, meta in s2["outputs"].items():
        require(sha(ROOT / meta["path"]) == meta["sha256"], f"Step-2 {method} changed")
    OUT.mkdir(parents=True)
    db_path = OUT / ".selection.sqlite3"
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE anchors (family TEXT, language TEXT, dsource TEXT, dtarget TEXT, judge TEXT, target TEXT, review TEXT, truth TEXT, obs TEXT, PRIMARY KEY(family,language,dsource,dtarget,judge,obs)) WITHOUT ROWID")
    db.execute("CREATE TABLE needed (family TEXT, method TEXT, language TEXT, judge TEXT, evaluated TEXT, obs TEXT, source_regime TEXT, found INTEGER DEFAULT 0, PRIMARY KEY(family,method,language,judge,evaluated,obs)) WITHOUT ROWID")
    # One detector identity per native detector cell and tested review.
    detector_n = Counter()
    for row in source_rows(ROOT / s2["outputs"]["TRADITIONAL"]["path"]):
        regime = row["analysis_regime"]
        if regime not in {"SEEN", "CROSS"}: continue
        family = f"DETECTOR_ANCHORED_{regime}"
        evaluated, judge = detector_mapping(row)
        identity = obs(row)
        db.execute("INSERT INTO anchors VALUES (?,?,?,?,?,?,?,?,?)", (family,row["language"],row["source_backend"],row["target_backend"],judge,row["target_id"],row["review_id"],row["true_label"],identity))
        detector_n[family] += 1
        for method in JUDGES:
            db.execute("INSERT INTO needed VALUES (?,?,?,?,?,?,?,0)", (family,method,row["language"],judge,evaluated,identity,regime))
    require(detector_n == Counter({"DETECTOR_ANCHORED_SEEN":15456,"DETECTOR_ANCHORED_CROSS":108192}), "detector anchor counts")
    db.commit()
    # FS_BINARY LOGO is the condition-independent FS assignment anchor.
    fs_logo_n = 0
    for row in source_rows(ROOT / s2["outputs"]["FS_BINARY"]["path"]):
        if row["analysis_regime"] != "LOGO": continue
        source_regime, evaluated, judge = zs_logo_source(row)
        identity = obs(row)
        generator = row["target_backend"]
        db.execute("INSERT INTO anchors VALUES (?,?,?,?,?,?,?,?,?)", ("FS_ANCHORED_LOGO",row["language"],"",generator,judge,row["target_id"],row["review_id"],row["true_label"],identity))
        fs_logo_n += 1
        for method in JUDGES:
            db.execute("INSERT INTO needed VALUES (?,?,?,?,?,?,?,0)", ("FS_ANCHORED_LOGO",method,row["language"],judge,evaluated,identity,
                                                                      source_regime if method.startswith("ZS_") else "LOGO"))
    require(fs_logo_n == 153024, "FS LOGO anchor count")
    db.commit()
    # Materialize sorted immutable identity files. No prediction or validity fields are read.
    writers = {
        "DETECTOR_ANCHORED_SEEN": GzipCSV(OUT / "detector_anchored_seen_population_v1.csv.gz", DET_FIELDS),
        "DETECTOR_ANCHORED_CROSS": GzipCSV(OUT / "detector_anchored_cross_population_v1.csv.gz", DET_FIELDS),
        "FS_ANCHORED_LOGO": GzipCSV(OUT / "fs_anchored_logo_population_v1.csv.gz", LOGO_FIELDS),
    }
    try:
        for family, language, dsource, dtarget, judge, target, review, truth in db.execute("SELECT family,language,dsource,dtarget,judge,target,review,truth FROM anchors ORDER BY family,language,dsource,dtarget,judge,obs"):
            if family == "FS_ANCHORED_LOGO":
                source_regime = "LOGO" if truth == "HUMAN" else "CROSS"
                writers[family].write({"language":language,"judge_backend":judge,"target_id":target,"review_id":review,"true_label":truth,
                                       "generator_backend":dtarget,"zs_source_regime":source_regime,"zs_cell_row_backend":dtarget if truth != "HUMAN" else "",
                                       "zs_cell_col_backend":judge,"fs_source_regime":"LOGO"})
            else:
                writers[family].write({"language":language,"detector_source_backend":dsource,"detector_target_backend":dtarget,
                                       "judge_evaluated_backend":dtarget,"judge_backend":judge,"target_id":target,"review_id":review,"true_label":truth})
        for writer in writers.values(): writer.close()
        # Exact coverage: each needed observation has precisely one canonical source row.
        scanned = Counter(); matched = Counter()
        for method in JUDGES:
            for row in source_rows(ROOT / s2["outputs"][method]["path"]):
                regime = row["analysis_regime"]
                if regime not in {"SEEN", "CROSS", "LOGO"}: continue
                identity = obs(row)
                language, judge = row["language"], row["cell_col_backend"]
                if regime in {"SEEN", "CROSS"}:
                    family = f"DETECTOR_ANCHORED_{regime}"
                    evaluated = row["cell_row_backend"]
                    expected = db.execute("SELECT evaluated,source_regime FROM needed WHERE family=? AND method=? AND language=? AND judge=? AND evaluated=? AND obs=?", (family,method,language,judge,evaluated,identity)).fetchone()
                    if expected is not None:
                        require(expected == (evaluated,regime), "detector/judge cell role mapping mismatch")
                        db.execute("UPDATE needed SET found=found+1 WHERE family=? AND method=? AND language=? AND judge=? AND evaluated=? AND obs=?", (family,method,language,judge,evaluated,identity))
                        matched[(family,method)] += 1
                if method.startswith("FS_") and regime == "LOGO":
                    family = "FS_ANCHORED_LOGO"
                    evaluated = row["target_backend"]
                    expected = db.execute("SELECT source_regime FROM needed WHERE family=? AND method=? AND language=? AND judge=? AND evaluated=? AND obs=?", (family,method,language,judge,evaluated,identity)).fetchone()
                    if expected is not None:
                        require(expected[0] == "LOGO", "FS LOGO source regime")
                        db.execute("UPDATE needed SET found=found+1 WHERE family=? AND method=? AND language=? AND judge=? AND evaluated=? AND obs=?", (family,method,language,judge,evaluated,identity))
                        matched[(family,method)] += 1
                if method.startswith("ZS_") and regime in {"CROSS", "LOGO"}:
                    family = "FS_ANCHORED_LOGO"
                    evaluated = row["cell_row_backend"]
                    expected = db.execute("SELECT evaluated,source_regime FROM needed WHERE family=? AND method=? AND language=? AND judge=? AND evaluated=? AND obs=?", (family,method,language,judge,evaluated,identity)).fetchone()
                    if expected is not None and expected == (evaluated,regime):
                        db.execute("UPDATE needed SET found=found+1 WHERE family=? AND method=? AND language=? AND judge=? AND evaluated=? AND obs=?", (family,method,language,judge,evaluated,identity))
                        matched[(family,method)] += 1
                scanned[method] += 1
            db.commit()
        expected_per_method = {"DETECTOR_ANCHORED_SEEN":15456,"DETECTOR_ANCHORED_CROSS":108192,"FS_ANCHORED_LOGO":153024}
        require(db.execute("SELECT COUNT(*) FROM needed WHERE found<>1").fetchone()[0] == 0, "missing or duplicate matched source row")
        for family in FAMILIES:
            for method in JUDGES:
                require(matched[(family,method)] == expected_per_method[family], f"coverage mismatch: {family}/{method}")
        require(all(scanned[m] == s2["outputs"][m]["rows"] for m in JUDGES), "judge scan count")
        coverage = {family:{m:matched[(family,m)] for m in JUDGES} for family in FAMILIES}
        db.close(); db_path.unlink()
        selection_manifest = {
            "schema_version":"maideup_heatmap_step3b_matched_population_manifest_v1",
            "selection_uses_prediction_or_validity_fields":False,
            "detector_anchor_source":"Step-2 TRADITIONAL TEST Seen/Cross assigned rows",
            "cross_role_mapping":"detector train B/test A -> judge evaluated A/judge B; transpose role positions, preserve scientific meanings",
            "fs_logo_anchor_source":"Step-2 FS_BINARY LOGO assigned rows; Step-3A proves FS_BINARY and FS_CONFIDENCE assigned equality",
            "fs_logo_zs_lookup":"HUMAN from ZS LOGO for same judge/target; AI from ZS CROSS at generated backend G and judge J, where G is frozen FS LOGO generator",
            "matching_precedes_validity_filtering":True,
            "files":{family:{"path":rel(writers[family].path),"rows":writers[family].count,"sha256":sha(writers[family].path)} for family in FAMILIES},
            "exact_source_coverage":coverage,
            "uncovered_or_duplicate_required_source_rows":0,
        }
        selection_path = OUT / "heatmap_step3b_matched_population_manifest_v1.json"
        selection_path.write_text(json.dumps(selection_manifest,indent=2,sort_keys=True)+"\n")
        validation = {"status":"PASS","schema_version":"maideup_heatmap_step3b_validation_v1",
                      "frozen_step2_hashes_verified":True,"detector_anchor_counts":dict(detector_n),"fs_logo_anchor_count":fs_logo_n,
                      "coverage":coverage,"uncovered_or_duplicate_required_source_rows":0,"outcome_fields_read":False,
                      "detector_judge_logo_matched_analysis":"NOT_DEFINED"}
        validation_path = OUT / "heatmap_step3b_validation_v1.json"
        validation_path.write_text(json.dumps(validation,indent=2,sort_keys=True)+"\n")
        print(json.dumps({"status":"PASS","anchor_rows":{f:writers[f].count for f in FAMILIES},"coverage":coverage},sort_keys=True))
    finally:
        for writer in writers.values():
            if not writer.text.closed: writer.close()
        try: db.close()
        except Exception: pass


if __name__ == "__main__":
    require(len(sys.argv) == 2 and sys.argv[1] in {"fixture","build"}, "usage: fixture|build")
    (fixture if sys.argv[1] == "fixture" else build)()
