#!/usr/bin/env python3
"""Freeze E3 calibration populations and bin membership; compute no ECE."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/evaluation/maideup_calibration_step_e3_v1"
E1B = ROOT / "data/evaluation/maideup_calibration_step_e1b_v1"
E2 = ROOT / "data/evaluation/maideup_calibration_step_e2_v1"
S2 = ROOT / "data/evaluation/maideup_heatmap_step2_v1"
S3B = ROOT / "data/evaluation/maideup_heatmap_step3b_v1"
S3C = ROOT / "data/evaluation/maideup_heatmap_step3c_v1"
S3D = ROOT / "data/evaluation/maideup_heatmap_step3d_v1"
CONDITIONS = ("ZS_CONFIDENCE", "FS_CONFIDENCE")
REGIMES = ("SEEN", "CROSS", "LOGO")
NATIVE = "PROTOCOL_NATIVE"
MATCHED = "MATCHED_SENSITIVITY"
HIST = "HISTORICAL_ZS_ADVISOR_RECONCILIATION"


def require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(path: str, expected: str) -> Path:
    p = ROOT / path
    require(p.is_file() and sha(p) == expected, f"frozen hash mismatch: {path}")
    return p


def jarray(values: list[Any]) -> str:
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))


def observation(row: dict[str, str]) -> str:
    return jarray([row["language"], row["target_id"], row["review_id"], row["truth_label"]])


def bin_for(confidence: str, edges: list[Decimal]) -> int:
    """Exact frozen Decimal(str(parser_float)) assignment; zero-based bin ID."""
    value = Decimal(confidence)
    require(edges[0] <= value <= edges[-1], "valid confidence outside historical bins")
    index = len(edges) - 2 if value == edges[-1] else int((value - edges[0]) / Decimal("0.05"))
    require(0 <= index < len(edges) - 1 and edges[index] <= value, "bin lower bound mismatch")
    require(value < edges[index + 1] or (index == len(edges) - 2 and value == edges[-1]), "bin upper bound mismatch")
    return index


class CsvGz:
    def __init__(self, path: Path, fields: list[str]):
        self.path = path
        self.fields = fields
        self.raw = path.open("xb")
        self.gz = gzip.GzipFile(fileobj=self.raw, mode="wb", filename="", mtime=0, compresslevel=6)
        self.text = io.TextIOWrapper(self.gz, encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.text, fieldnames=fields, lineterminator="\n")
        self.writer.writeheader()
        self.n = 0

    def write(self, row: dict[str, Any]) -> None:
        self.writer.writerow(row)
        self.n += 1

    def close(self) -> None:
        self.text.close()
        self.raw.close()


MEM_FIELDS = ["condition", "analysis_namespace", "matched_population", "analysis_regime", "source_regime",
              "language", "source_language", "cell_row_backend", "cell_col_backend", "canonical_row_key", "target_id", "review_id",
              "truth_label", "predicted_label", "prediction_correct", "normalized_top_label_confidence",
              "valid_prediction", "invalid_reason", "ece_bin_id", "ece_bin_lower", "ece_bin_upper",
              "cell_id", "source_artifact", "source_row_key"]
CELL_FIELDS = ["condition", "analysis_namespace", "matched_population", "analysis_regime", "language",
               "cell_row_backend", "cell_col_backend", "n_assigned", "n_valid", "n_invalid",
               "n_human_assigned", "n_ai_assigned", "n_human_valid", "n_ai_valid",
               "n_correct_valid", "n_incorrect_valid", "assigned_population_hash", "valid_population_hash",
               "bin_membership_hash"]
BIN_FIELDS = ["condition", "analysis_namespace", "matched_population", "analysis_regime", "language",
              "cell_row_backend", "cell_col_backend", "ece_bin_id", "ece_bin_lower", "ece_bin_upper", "n_assigned_to_bin"]
HIST_FIELDS = ["historical_cell_id", "historical_group", "judge_backend", "language", "generator_backend",
               "n_assigned", "n_valid", "n_invalid", "assigned_population_hash", "valid_population_hash", "bin_membership_hash"]
X_FIELDS = ["condition", "canonical_row_key", "review_id", "judge_backend", "regime", "source_call_id",
            "classification_valid", "calibration_valid", "validity_category", "classification_invalid_reason",
            "calibration_invalid_reason", "raw_prediction_evidence", "raw_confidence_evidence",
            "raw_parser_failure_category", "source_artifact", "source_row_key"]


def cell_id(namespace: str, population: str, condition: str, regime: str, language: str, row: str, col: str) -> str:
    return jarray([namespace, population, condition, regime, language, row, col])


def load_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    e1b_manifest = json.loads((E1B / "maideup_calibration_step_e1b_manifest_v1.json").read_text())
    for item in e1b_manifest["inputs"] + e1b_manifest["outputs"]:
        checked(item["path"], item["sha256"])
    contract = json.loads((E1B / "maideup_calibration_step_e1b_contract_v1.json").read_text())
    require(contract["primary_ece_definition"]["name"] == "TOP_LABEL_ECE", "wrong E1B metric")
    e2m = json.loads((E2 / "maideup_calibration_step_e2_manifest_v1.json").read_text())
    checked(e2m["contract_path"], e2m["contract_sha256"])
    for field in ("schema", "validation", "audit", "script"):
        checked(e2m[f"{field}_path"], e2m[f"{field}_sha256"])
    for entry in e2m["outputs"].values():
        checked(entry["path"], entry["sha256"])
    e2v = json.loads((E2 / "maideup_calibration_step_e2_validation_v1.json").read_text())
    require(e2v["status"] == "PASS" and e2v["physical_readback_pass"], "E2 validation incomplete")
    s3b = json.loads((S3B / "heatmap_step3b_matched_population_manifest_v1.json").read_text())
    for entry in s3b["files"].values():
        checked(entry["path"], entry["sha256"])
    return contract, e2m, e2v, s3b


def load_f1_invalid() -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    s2m = json.loads((S2 / "heatmap_step2_manifest_v1.json").read_text())
    path = checked(s2m["outputs"]["ZS_CONFIDENCE"]["path"], s2m["outputs"]["ZS_CONFIDENCE"]["sha256"])
    f1: dict[str, dict[str, str]] = {}
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["valid_prediction"] != "True":
                key = jarray([row["condition"], row["analysis_regime"], row["source_record_id"], row["cell_row_backend"] or None])
                require(key not in f1, "duplicate F1 invalid key")
                f1[key] = row
    require(len(f1) == 7, "F1 invalid analysis-row count is not seven")
    registry_path = ROOT / "reports/maideup_llm_judge_zero_shot_canonical_audit_v1/terminal_invalid_records.csv"
    parser = {}
    with registry_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            parser[row["scientific_call_id"]] = row["parser_failure_category"]
    require(len(parser) == 6, "terminal-invalid raw-call registry count is not six")
    return f1, parser


def load_matched(db: sqlite3.Connection, manifest: dict[str, Any]) -> dict[str, int]:
    db.execute("CREATE TABLE expected (population TEXT, condition TEXT, source_regime TEXT, language TEXT, source_row TEXT, judge TEXT, target TEXT, review TEXT, truth TEXT, logical_regime TEXT, logical_row TEXT, selected INTEGER DEFAULT 0, PRIMARY KEY(population,condition,source_regime,language,source_row,judge,target,review,truth)) WITHOUT ROWID")
    counts = Counter()
    for pop, entry in manifest["files"].items():
        with gzip.open(ROOT / entry["path"], "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                for condition in CONDITIONS:
                    if pop == "FS_ANCHORED_LOGO":
                        source_regime = row["zs_source_regime"] if condition == "ZS_CONFIDENCE" else row["fs_source_regime"]
                        source_row = row["zs_cell_row_backend"] if condition == "ZS_CONFIDENCE" else ""
                        judge = row["judge_backend"]
                        logical_regime, logical_row = "LOGO", ""
                    else:
                        source_regime = "SEEN" if pop == "DETECTOR_ANCHORED_SEEN" else "CROSS"
                        source_row = row["judge_evaluated_backend"]
                        judge = row["judge_backend"]
                        logical_regime, logical_row = source_regime, source_row
                    args = (pop, condition, source_regime, row["language"], source_row, judge,
                            row["target_id"], row["review_id"], row["true_label"], logical_regime, logical_row)
                    try:
                        db.execute("INSERT INTO expected(population,condition,source_regime,language,source_row,judge,target,review,truth,logical_regime,logical_row) VALUES (?,?,?,?,?,?,?,?,?,?,?)", args)
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f"duplicate Step-3B matched identity: {args}") from exc
                    counts[(pop, condition)] += 1
    for pop, entry in manifest["files"].items():
        for condition in CONDITIONS:
            require(counts[(pop, condition)] == entry["rows"], f"Step-3B identity count mismatch: {pop}/{condition}")
    db.execute("CREATE INDEX expected_lookup ON expected(condition,source_regime,language,source_row,judge,target,review,truth)")
    db.commit()
    return {f"{p}/{c}": n for (p, c), n in sorted(counts.items())}


def emit_member(writer: CsvGz, db: sqlite3.Connection, counters: dict[str, Counter[str]], bins: Counter[tuple[str, int]],
                row: dict[str, str], namespace: str, population: str, logical_regime: str,
                logical_row: str, edges: list[Decimal], logical_language: str | None = None) -> None:
    condition = row["condition"]
    language, col = logical_language or row["language"], row["cell_col_backend"]
    cid = cell_id(namespace, population, condition, logical_regime, language, logical_row, col)
    valid = row["valid_prediction"] == "True"
    require(row["valid_prediction"] in {"True", "False"}, "E2 validity encoding changed")
    value = row["normalized_top_label_confidence"]
    bin_id = bin_for(value, edges) if valid else None
    require(not valid or row["prediction_correct"] in {"0", "1"}, "valid correctness domain mismatch")
    require(valid or (value == row["prediction_correct"] == row["predicted_label_canonical"] == ""), "invalid E2 canonical values not null")
    obs = observation(row)
    db.execute("INSERT INTO hash_rows VALUES (?,?,?,?,?)", (cid, obs, int(valid), value if valid else None, bin_id))
    count = counters.setdefault(cid, Counter())
    count["assigned"] += 1
    count["human_assigned" if row["truth_label"] == "HUMAN" else "ai_assigned"] += 1
    if valid:
        count["valid"] += 1
        count["human_valid" if row["truth_label"] == "HUMAN" else "ai_valid"] += 1
        count["correct_valid" if row["prediction_correct"] == "1" else "incorrect_valid"] += 1
        bins[(cid, bin_id)] += 1  # type: ignore[arg-type]
    else:
        count["invalid"] += 1
    writer.write({"condition": condition, "analysis_namespace": namespace, "matched_population": population,
            "analysis_regime": logical_regime, "source_regime": row["regime"], "language": language,
            "source_language": row["language"],
            "cell_row_backend": logical_row, "cell_col_backend": col, "canonical_row_key": row["canonical_key"],
            "target_id": row["target_id"], "review_id": row["review_id"], "truth_label": row["truth_label"],
            "predicted_label": row["predicted_label_canonical"], "prediction_correct": row["prediction_correct"],
            "normalized_top_label_confidence": value, "valid_prediction": row["valid_prediction"],
            "invalid_reason": row["invalid_reason"], "ece_bin_id": bin_id,
            "ece_bin_lower": str(edges[bin_id]) if bin_id is not None else None,
            "ece_bin_upper": str(edges[bin_id + 1]) if bin_id is not None else None,
            "cell_id": cid, "source_artifact": row["source_artifact"], "source_row_key": row["source_row_key"]})


def freeze_hashes(db: sqlite3.Connection, counters: dict[str, Counter[str]]) -> dict[str, tuple[str, str, str]]:
    """Hash sorted scientific identities and sorted (identity,confidence,bin) tuples."""
    hashes: dict[str, tuple[str, str, str]] = {}
    cursor = db.execute("SELECT cell_id,obs,valid,confidence,bin_id FROM hash_rows ORDER BY cell_id,obs")
    current = None
    assigned = valid_hash = bin_hash = None
    seen = valid_seen = 0
    for cid, obs, is_valid, confidence, bin_id in cursor:
        if cid != current:
            if current is not None:
                require(seen == counters[current]["assigned"] and valid_seen == counters[current]["valid"], f"hash stream count mismatch: {current}")
                hashes[current] = (assigned.hexdigest(), valid_hash.hexdigest(), bin_hash.hexdigest())
            current = cid
            assigned, valid_hash, bin_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
            seen = valid_seen = 0
        obs_line = (obs + "\n").encode("utf-8")
        assigned.update(obs_line)
        seen += 1
        if is_valid:
            valid_hash.update(obs_line)
            bin_hash.update((jarray([json.loads(obs), confidence, bin_id]) + "\n").encode("utf-8"))
            valid_seen += 1
    if current is not None:
        require(seen == counters[current]["assigned"] and valid_seen == counters[current]["valid"], f"hash stream count mismatch: {current}")
        hashes[current] = (assigned.hexdigest(), valid_hash.hexdigest(), bin_hash.hexdigest())
    require(len(hashes) == len(counters), "hashed cell coverage mismatch")
    return hashes


def compare_f1_hashes(path: Path, namespace: str, population_from_regime: dict[str, str],
                      counters: dict[str, Counter[str]], hashes: dict[str, tuple[str, str, str]]) -> int:
    seen = set()
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] not in CONDITIONS:
                continue
            frozen_regime = row["analysis_regime"]
            pop = population_from_regime[frozen_regime]
            logical_regime = ("LOGO" if frozen_regime == "FS_ANCHORED_LOGO" else
                              "SEEN" if frozen_regime == "DETECTOR_ANCHORED_SEEN" else
                              "CROSS" if frozen_regime == "DETECTOR_ANCHORED_CROSS" else frozen_regime)
            cid = cell_id(namespace, pop, row["condition"], logical_regime, row["language"], row["cell_row_backend"], row["cell_col_backend"])
            require(cid in hashes and cid not in seen, f"F1 cell absent/duplicate: {cid}")
            seen.add(cid)
            require(int(row["n_assigned"]) == counters[cid]["assigned"] and int(row["n_valid"]) == counters[cid]["valid"], f"F1 support mismatch: {cid}")
            require((row["assigned_population_hash"], row["valid_population_hash"]) == hashes[cid][:2], f"F1 population hash mismatch: {cid}")
    expected = 1440
    require(len(seen) == expected, f"F1 cell count mismatch: {path}")
    return len(seen)


def validate_membership_readback(paths: dict[str, Path], edges: list[Decimal]) -> dict[str, dict[str, int]]:
    """Independently scan written membership rows and reassign their bins."""
    result = {}
    for name, path in paths.items():
        counts = {"assigned": 0, "valid": 0, "invalid": 0}
        with gzip.open(path, "rt", newline="") as stream:
            reader = csv.DictReader(stream)
            require(reader.fieldnames == MEM_FIELDS, f"membership header mismatch: {name}")
            for row in reader:
                counts["assigned"] += 1
                if row["valid_prediction"] == "True":
                    counts["valid"] += 1
                    index = bin_for(row["normalized_top_label_confidence"], edges)
                    require(row["ece_bin_id"] == str(index), f"readback bin ID mismatch: {row['canonical_row_key']}")
                    require(row["ece_bin_lower"] == str(edges[index]) and row["ece_bin_upper"] == str(edges[index+1]), "readback bin edges mismatch")
                else:
                    require(row["valid_prediction"] == "False" and row["ece_bin_id"] == row["ece_bin_lower"] == row["ece_bin_upper"] == "", f"invalid row binned: {row['canonical_row_key']}")
                    counts["invalid"] += 1
        result[name] = counts
    return result


def verify_historical_overall_hashes(e2m: dict[str, Any], edges: list[Decimal],
                                     hashes: dict[str, tuple[str, str, str]]) -> int:
    """Second route from E2 rows to the eight historical overall group hashes."""
    groups: dict[str, list[tuple[str, bool, str, int | None]]] = defaultdict(list)
    path = ROOT / e2m["outputs"]["ZS_CONFIDENCE"]["path"]
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["regime"] == "LOGO":
                continue
            if row["truth_label"] == "HUMAN" and row["regime"] != "SEEN":
                continue
            valid = row["valid_prediction"] == "True"
            confidence = row["normalized_top_label_confidence"] if valid else ""
            groups[row["judge_backend"]].append((observation(row), valid, confidence,
                bin_for(confidence, edges) if valid else None))
    require(len(groups) == 8, "historical overall judge count mismatch")
    for judge, records in groups.items():
        require(len(records) == 86391, f"historical overall assigned count mismatch: {judge}")
        assigned, valid_hash, bin_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
        for obs, valid, confidence, bin_id in sorted(records, key=lambda x: x[0]):
            line = (obs + "\n").encode("utf-8")
            assigned.update(line)
            if valid:
                valid_hash.update(line)
                bin_hash.update((jarray([json.loads(obs), confidence, bin_id]) + "\n").encode("utf-8"))
        cid = cell_id(HIST, "OVERALL_UNIQUE", "ZS_CONFIDENCE", "ALL_UNIQUE", "ALL", "", judge)
        require(hashes[cid] == (assigned.hexdigest(), valid_hash.hexdigest(), bin_hash.hexdigest()), f"historical overall independent hash mismatch: {judge}")
    return len(groups)


def build() -> None:
    require(not OUT.exists(), "E3 output directory exists; immutable build refuses overwrite")
    test = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_maideup_calibration_step_e3_v1.py"], cwd=ROOT, capture_output=True, text=True)
    require(test.returncode == 0, f"E3 boundary tests failed: {test.stdout} {test.stderr}")
    contract, e2m, e2v, s3b = load_inputs()
    rule = contract["primary_ece_definition"]
    edges = [Decimal(str(x)) for x in rule["bin_edges"]]
    require(rule["number_of_bins"] == len(edges) - 1 == 10 and rule["bin_index_algorithm"].startswith("Convert parsed numeric confidence"), "E1B bin rule drift")
    f1_invalid, parser_failures = load_f1_invalid()
    OUT.mkdir()
    db = sqlite3.connect(OUT / ".e3_work.sqlite3")
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA cache_size=-32000")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("CREATE TABLE hash_rows (cell_id TEXT, obs TEXT, valid INTEGER, confidence TEXT, bin_id INTEGER)")
    expected_counts = load_matched(db, s3b)
    native_w = CsvGz(OUT / "maideup_calibration_step_e3_native_bin_membership_v1.csv.gz", MEM_FIELDS)
    matched_w = CsvGz(OUT / "maideup_calibration_step_e3_matched_bin_membership_v1.csv.gz", MEM_FIELDS)
    hist_w = CsvGz(OUT / "maideup_calibration_step_e3_historical_zs_bin_membership_v1.csv.gz", MEM_FIELDS)
    counters: dict[str, Counter[str]] = {}
    bin_counts: Counter[tuple[str, int]] = Counter()
    crosswalk = []
    source_counts = Counter()
    matched_by_population = Counter()
    try:
        for condition in CONDITIONS:
            entry = e2m["outputs"][condition]
            with gzip.open(ROOT / entry["path"], "rt", newline="") as stream:
                for row in csv.DictReader(stream):
                    require(row["condition"] == condition and row["regime"] in REGIMES, "E2 condition/regime mismatch")
                    source_counts[condition] += 1
                    emit_member(native_w, db, counters, bin_counts, row, NATIVE, "", row["regime"], row["cell_row_backend"], edges)
                    args = (condition, row["regime"], row["language"], row["cell_row_backend"], row["cell_col_backend"],
                            row["target_id"], row["review_id"], row["truth_label"])
                    matches = db.execute("SELECT population,logical_regime,logical_row FROM expected WHERE condition=? AND source_regime=? AND language=? AND source_row=? AND judge=? AND target=? AND review=? AND truth=?", args).fetchall()
                    for pop, logical_regime, logical_row in matches:
                        emit_member(matched_w, db, counters, bin_counts, row, MATCHED, pop, logical_regime, logical_row, edges)
                        db.execute("UPDATE expected SET selected=selected+1 WHERE population=? AND condition=? AND source_regime=? AND language=? AND source_row=? AND judge=? AND target=? AND review=? AND truth=?", (pop, *args))
                        matched_by_population[(pop, condition)] += 1
                    if condition == "ZS_CONFIDENCE" and row["regime"] != "LOGO":
                        unique = row["truth_label"] == "AI GENERATED" or row["regime"] == "SEEN"
                        if unique:
                            emit_member(hist_w, db, counters, bin_counts, row, HIST, "OVERALL_UNIQUE", "ALL_UNIQUE", "", edges, logical_language="ALL")
                            emit_member(hist_w, db, counters, bin_counts, row, HIST, "LANGUAGE_UNIQUE", "ALL_UNIQUE", "", edges)
                        emit_member(hist_w, db, counters, bin_counts, row, HIST, "GENERATOR_PAIR", "PAIR", row["cell_row_backend"], edges, logical_language="ALL")
                        emit_member(hist_w, db, counters, bin_counts, row, HIST, "LANGUAGE_GENERATOR_PAIR", "PAIR", row["cell_row_backend"], edges)
                    if condition == "ZS_CONFIDENCE" and row["valid_prediction"] == "False":
                        key = row["canonical_key"]
                        require(key in f1_invalid, f"E2 invalid missing from frozen F1: {key}")
                        f1row = f1_invalid[key]
                        require(f1row["review_id"] == row["review_id"] and f1row["pred_label"] == "", "F1 invalid row identity/label mismatch")
                        require(f1row["valid_prediction"] == "False" and f1row["confidence"] == "", "F1 invalid row validity mismatch")
                        call = row["call_id"]
                        require(call in parser_failures and parser_failures[call] == "strict_invalid_confidence", "raw parser category mismatch")
                        require(row["predicted_label_raw"] == "HUMAN" and Decimal(row["raw_confidence"]) == 0, "known raw invalid evidence mismatch")
                        crosswalk.append({"condition": condition, "canonical_row_key": key, "review_id": row["review_id"],
                            "judge_backend": row["judge_backend"], "regime": row["regime"], "source_call_id": call,
                            "classification_valid": False, "calibration_valid": False, "validity_category": "A_BOTH_INVALID",
                            "classification_invalid_reason": f1row["invalid_reason"], "calibration_invalid_reason": row["invalid_reason"],
                            "raw_prediction_evidence": row["predicted_label_raw"], "raw_confidence_evidence": row["raw_confidence_representation"],
                            "raw_parser_failure_category": parser_failures[call], "source_artifact": row["source_artifact"], "source_row_key": row["source_row_key"]})
                    if source_counts[condition] % 250000 == 0:
                        db.commit()
                        print(f"{condition}: {source_counts[condition]:,} E2 rows indexed", flush=True)
        for writer in (native_w, matched_w, hist_w):
            writer.close()
        require(len(crosswalk) == 7 and len({x["source_call_id"] for x in crosswalk}) == 6, "7-row/6-call validity discrepancy unresolved")
        require(all(source_counts[c] == e2m["outputs"][c]["rows"] for c in CONDITIONS), "E2 source row count mismatch")
        missing = db.execute("SELECT COUNT(*) FROM expected WHERE selected=0").fetchone()[0]
        duplicate = db.execute("SELECT COUNT(*) FROM expected WHERE selected>1").fetchone()[0]
        require(missing == duplicate == 0, f"Step-3B matched source coverage mismatch: missing={missing}, duplicate={duplicate}")
        for key, count in expected_counts.items():
            pop, condition = key.split("/")
            require(matched_by_population[(pop, condition)] == count, f"Step-3B selected count mismatch: {key}")
        db.commit()
        db.execute("CREATE UNIQUE INDEX hash_rows_unique ON hash_rows(cell_id,obs)")
        hashes = freeze_hashes(db, counters)
        db.close()
        (OUT / ".e3_work.sqlite3").unlink()
    finally:
        for writer in (native_w, matched_w, hist_w):
            if not writer.text.closed:
                writer.close()
        try:
            db.close()
        except Exception:
            pass
    native_inventory = CsvGz(OUT / "maideup_calibration_step_e3_native_cell_inventory_v1.csv.gz", CELL_FIELDS)
    matched_inventory = CsvGz(OUT / "maideup_calibration_step_e3_matched_cell_inventory_v1.csv.gz", CELL_FIELDS)
    hist_inventory = CsvGz(OUT / "maideup_calibration_step_e3_historical_zs_population_v1.csv.gz", HIST_FIELDS)
    native_bins = CsvGz(OUT / "maideup_calibration_step_e3_native_cell_bin_counts_v1.csv.gz", BIN_FIELDS)
    matched_bins = CsvGz(OUT / "maideup_calibration_step_e3_matched_cell_bin_counts_v1.csv.gz", BIN_FIELDS)
    try:
        for cid in sorted(counters):
            namespace, pop, condition, regime, language, row, col = json.loads(cid)
            count = counters[cid]
            require(count["assigned"] == count["valid"] + count["invalid"], f"assigned/valid invariant: {cid}")
            require(count["valid"] == count["correct_valid"] + count["incorrect_valid"], f"correctness count invariant: {cid}")
            require(sum(bin_counts[(cid, b)] for b in range(len(edges)-1)) == count["valid"], f"bin coverage invariant: {cid}")
            assigned_hash, valid_hash, bin_hash = hashes[cid]
            if namespace == HIST:
                hist_inventory.write({"historical_cell_id": cid, "historical_group": pop, "judge_backend": col,
                    "language": language if pop in {"LANGUAGE_UNIQUE", "LANGUAGE_GENERATOR_PAIR"} else "ALL",
                    "generator_backend": row if "GENERATOR_PAIR" in pop else "ALL", "n_assigned": count["assigned"],
                    "n_valid": count["valid"], "n_invalid": count["invalid"],
                    "assigned_population_hash": assigned_hash, "valid_population_hash": valid_hash, "bin_membership_hash": bin_hash})
                continue
            values = {"condition": condition, "analysis_namespace": namespace, "matched_population": pop,
                "analysis_regime": regime, "language": language, "cell_row_backend": row, "cell_col_backend": col,
                "n_assigned": count["assigned"], "n_valid": count["valid"], "n_invalid": count["invalid"],
                "n_human_assigned": count["human_assigned"], "n_ai_assigned": count["ai_assigned"],
                "n_human_valid": count["human_valid"], "n_ai_valid": count["ai_valid"],
                "n_correct_valid": count["correct_valid"], "n_incorrect_valid": count["incorrect_valid"],
                "assigned_population_hash": assigned_hash, "valid_population_hash": valid_hash,
                "bin_membership_hash": bin_hash}
            (native_inventory if namespace == NATIVE else matched_inventory).write(values)
            for b in range(len(edges)-1):
                (native_bins if namespace == NATIVE else matched_bins).write({**{k: values[k] for k in BIN_FIELDS[:7]},
                    "ece_bin_id": b, "ece_bin_lower": str(edges[b]), "ece_bin_upper": str(edges[b+1]),
                    "n_assigned_to_bin": bin_counts[(cid, b)]})
    finally:
        for writer in (native_inventory, matched_inventory, hist_inventory, native_bins, matched_bins):
            writer.close()
    require(native_inventory.n == matched_inventory.n == 1440, "native/matched cell count mismatch")
    require(native_bins.n == matched_bins.n == 14400, "native/matched cell-bin count mismatch")
    require(hist_inventory.n == 792, "historical group geometry mismatch")
    require(native_w.n == sum(e2m["outputs"][c]["rows"] for c in CONDITIONS), "native row count mismatch")
    require(matched_w.n == sum(expected_counts.values()), "matched row count mismatch")
    # Exact frozen F1 assigned/valid hashes provide an independent population oracle.
    s3cm = json.loads((S3C / "heatmap_step3c_manifest_v1.json").read_text())
    s3dm = json.loads((S3D / "heatmap_step3d_manifest_v1.json").read_text())
    native_f1 = checked(s3cm["outputs"]["primitive_metrics"]["path"], s3cm["outputs"]["primitive_metrics"]["sha256"]) if isinstance(s3cm.get("outputs"), dict) and "primitive_metrics" in s3cm["outputs"] else S3C / "heatmap_step3c_primitive_metrics_v1.csv.gz"
    matched_f1_entry = s3dm["outputs"]["heatmap_step3d_matched_primitive_metrics_v1.csv.gz"]
    matched_f1 = checked(matched_f1_entry["path"], matched_f1_entry["sha256"])
    native_f1_cells = compare_f1_hashes(native_f1, NATIVE, {r:"" for r in REGIMES}, counters, hashes)
    matched_f1_cells = compare_f1_hashes(matched_f1, MATCHED,
        {"DETECTOR_ANCHORED_SEEN":"DETECTOR_ANCHORED_SEEN", "DETECTOR_ANCHORED_CROSS":"DETECTOR_ANCHORED_CROSS", "FS_ANCHORED_LOGO":"FS_ANCHORED_LOGO"}, counters, hashes)
    paired = 0
    for cid, value in hashes.items():
        namespace, pop, condition, regime, language, row, col = json.loads(cid)
        if namespace != MATCHED or condition != "ZS_CONFIDENCE":
            continue
        other = cell_id(MATCHED, pop, "FS_CONFIDENCE", regime, language, row, col)
        require(other in hashes and hashes[other][0] == value[0], f"matched ZS/FS assigned hash mismatch: {cid}")
        paired += 1
    require(paired == 720, "matched paired-cell count mismatch")
    physical = validate_membership_readback({"native":native_w.path,"matched":matched_w.path,"historical":hist_w.path}, edges)
    require(physical["native"]["assigned"] == native_w.n and physical["matched"]["assigned"] == matched_w.n and physical["historical"]["assigned"] == hist_w.n, "physical membership row count mismatch")
    independent_historical_overall = verify_historical_overall_hashes(e2m, edges, hashes)
    crosswalk.sort(key=lambda x: x["canonical_row_key"])
    cross_path = OUT / "maideup_calibration_step_e3_validity_crosswalk_v1.csv"
    with cross_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, X_FIELDS, lineterminator="\n")
        writer.writeheader(); writer.writerows(crosswalk)
    outputs = {p.name: {"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p), "rows": n}
        for p,n in [(native_w.path,native_w.n),(matched_w.path,matched_w.n),(hist_w.path,hist_w.n),
                    (native_inventory.path,native_inventory.n),(matched_inventory.path,matched_inventory.n),
                    (hist_inventory.path,hist_inventory.n),(native_bins.path,native_bins.n),(matched_bins.path,matched_bins.n),
                    (cross_path,len(crosswalk))]}
    validation = {"schema_version":"maideup_calibration_step_e3_validation_v1", "status":"PASS",
        "validity_crosswalk_categories":{"A_BOTH_INVALID":7,"B_CLASSIFICATION_VALID_CALIBRATION_INVALID":0,"C_OTHER":0},
        "unique_terminal_invalid_zs_calls":6, "native_cells":native_inventory.n, "matched_cells":matched_inventory.n,
        "historical_cells":hist_inventory.n, "native_bin_rows":native_bins.n,"matched_bin_rows":matched_bins.n,
        "native_membership_rows":native_w.n,"matched_membership_rows":matched_w.n,"historical_membership_rows":hist_w.n,
        "matched_expected_counts":expected_counts, "matched_missing_keys":0,"matched_duplicate_keys":0,
        "valid_unbinned_rows":0,"valid_multiply_binned_rows":0,"invalid_binned_rows":0,
        "native_f1_hashes_reproduced":native_f1_cells,"matched_f1_hashes_reproduced":matched_f1_cells,
        "matched_equal_assigned_hash_pairs":paired,"bin_boundary_tests_pass":True,
        "population_hash_repeatability_pass":True,"count_invariants_pass":True,
        "membership_physical_readback_pass":True,"membership_physical_readback_counts":physical,
        "historical_overall_independent_hashes_reproduced":independent_historical_overall,
        "no_outcome_based_assigned_selection":True,"outputs":outputs,"metrics_computed":False}
    validation_path = OUT / "maideup_calibration_step_e3_validation_v1.json"
    validation_path.write_text(json.dumps(validation,indent=2,sort_keys=True)+"\n")
    audit_path = OUT / "maideup_calibration_step_e3_audit_v1.md"
    audit_path.write_text(render_audit(validation, crosswalk, e2m))
    inputs = [
        (E1B / "maideup_calibration_step_e1b_contract_v1.json"),
        (E2 / "maideup_calibration_step_e2_manifest_v1.json"),
        (E2 / "maideup_calibration_step_e2_schema_v1.json"),
        (E2 / "maideup_calibration_step_e2_validation_v1.json"),
        (E2 / "maideup_calibration_step_e2_audit_v1.md"),
        (S3B / "heatmap_step3b_matched_population_manifest_v1.json"),
        (S3B / "heatmap_step3b_metric_population_contract_v1.yaml"), native_f1, matched_f1,
        (ROOT / "reports/maideup_llm_judge_zero_shot_canonical_audit_v1/terminal_invalid_records.csv"),
    ] + [ROOT / x["path"] for x in s3b["files"].values()] + [ROOT / e2m["outputs"][c]["path"] for c in CONDITIONS]
    manifest = {"schema_version":"maideup_calibration_step_e3_manifest_v1","status":"PASS",
        "inputs":[{"path":p.relative_to(ROOT).as_posix(),"sha256":sha(p)} for p in inputs],
        "outputs":outputs,"validation_path":validation_path.relative_to(ROOT).as_posix(),"validation_sha256":sha(validation_path),
        "audit_path":audit_path.relative_to(ROOT).as_posix(),"audit_sha256":sha(audit_path),
        "builder_path":Path(__file__).relative_to(ROOT).as_posix(),"builder_sha256":sha(Path(__file__)),
        "tests_path":"tests/test_maideup_calibration_step_e3_v1.py","tests_sha256":sha(ROOT / "tests/test_maideup_calibration_step_e3_v1.py"),
        "e1_source_inventory_gap":{"mixed_condition_repair_files_omitted_from_e1":8,
            "authoritative_e2_source_manifest":"data/evaluation/maideup_calibration_step_e2_v1/maideup_calibration_step_e2_manifest_v1.json#outputs.FS_CONFIDENCE.input_source_files",
            "files":[{"path":x["path"],"sha256":x["sha256"]} for x in e2m["outputs"]["FS_CONFIDENCE"]["input_source_files"] if "self_demo_repair_v1/" in x["path"]]},
        "metrics_computed":False}
    manifest_path = OUT / "maideup_calibration_step_e3_manifest_v1.json"
    manifest_path.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    checksum_path = OUT / "maideup_calibration_step_e3_checksums.sha256"
    checksum_paths = [ROOT / x["path"] for x in outputs.values()] + [validation_path,audit_path,manifest_path,Path(__file__),ROOT / "tests/test_maideup_calibration_step_e3_v1.py"]
    checksum_path.write_text("".join(f"{sha(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in checksum_paths))
    print(json.dumps({"status":"PASS","native_cells":native_inventory.n,"matched_cells":matched_inventory.n,
        "historical_cells":hist_inventory.n,"native_membership_rows":native_w.n,"matched_membership_rows":matched_w.n,
        "historical_membership_rows":hist_w.n},sort_keys=True),flush=True)


def render_audit(validation: dict[str, Any], crosswalk: list[dict[str, Any]], e2m: dict[str, Any]) -> str:
    repairs = [x for x in e2m["outputs"]["FS_CONFIDENCE"]["input_source_files"] if "self_demo_repair_v1/" in x["path"]]
    repair_lines = "\n".join(f"- `{x['path']}` — `{x['sha256']}`" for x in repairs)
    return f"""# MAIDE-UP calibration Step E3 population and bin freeze

**STEP E3: PASS.** No ECE, bin mean, accuracy, calibration gap, Brier score, NLL, figure, or historical ECE value was computed. E3 freezes membership, support counts, and hashes only.

## Validity reconciliation

All seven calibration-invalid `ZS_CONFIDENCE` **analysis rows** are also invalid in the frozen F1 Step-2 confidence table. The F1 Step-3C ledger independently records six invalid Cross rows and one invalid LOGO row. Those seven rows reference six unique terminal `model_invalid` calls; one Cross source call is reused in the canonical LOGO view. The raw response contains the syntactically recognizable label `HUMAN` and confidence `0.0` or `0.00`, but the frozen strict parser rejects confidence outside [0.50,1.00] and produces no valid parsed output. F1 therefore had no accepted class prediction for these calls. Category A (both invalid) has 7 rows; category B (classification-valid/calibration-invalid) and category C have 0. The crosswalk records each exact row ID, source call, parser reason, and raw evidence. The premise that finalized F1 had fewer invalid **analysis rows** is contradicted by frozen Step-2/Step-3C evidence; six is the distinct-call count.

## Native populations and bins

Each condition has 80 Seen, 560 true off-diagonal Cross, and 80 LOGO primitive cells, for 1,440 native cells across both conditions. `cell_row_backend` follows frozen ZS evaluated-generator and FS demonstration-source roles; LOGO row backend is null. The row-level membership files retain every assigned E2 row, including invalids. Valid rows receive exactly one of the ten E1B bins over [0.50,1.00], using `Decimal(str(parser_float))`; invalid rows receive no bin. All 14,400 native cell-bin rows are materialized, including zeros. Bin counts are membership counts only.

Assigned and valid hashes use sorted compact JSON `[language,target_id,review_id,truth_label]` identities, one LF per row, matching the frozen F1 population-hash convention. Assigned hashes contain no confidence or correctness. Bin-membership hashes use sorted `[observation_identity,normalized_top_label_confidence,zero_based_bin_id]` tuples with LF; no gap or ECE enters a hash. Every cell satisfies assigned=valid+invalid, valid=correct+incorrect, and sum of ten bin counts=valid. All 1,440 native assigned/valid hashes reproduce the frozen F1 Step-3C ledger.

## Matched sensitivity populations

The 1,440 matched cells use only Step-3B DETECTOR_ANCHORED_SEEN, DETECTOR_ANCHORED_CROSS, and FS_ANCHORED_LOGO identity files. Matching is on assigned identities before condition-specific validity. FS-anchored LOGO uses the frozen ZS LOGO HUMAN row and existing ZS Cross AI row; `source_regime` preserves that provenance while the logical matched regime is LOGO. No complete-case filter, replacement, or new match rule was used. All {validation['matched_equal_assigned_hash_pairs']} ZS/FS corresponding cell pairs have equal assigned identity hashes; all 1,440 matched assigned/valid hashes reproduce F1 Step-3D. The matched bin inventory has 14,400 rows.

## Historical ZS advisor reconciliation

The historical namespace preserves the actual zero-shot group geometry: eight per-judge overall unique-call groups, 80 judge-language unique-call groups, 64 judge-generator HUMAN/AI pairs, and 640 judge-language-generator pairs (792 groups total). Overall/language groups select each scientific call exactly once; pair groups reuse a HUMAN call once per generated-backend group as the historical canonical audit did. LOGO rows are excluded because the advisor did not use the later Step-1D LOGO allocation. The historical row membership file and group inventory bind assigned, valid, and exact bin-membership hashes for future reconciliation. No historical ECE value was read or computed.

## E1 source-inventory provenance addendum

E1's path-filtered inventory omitted eight mixed-condition FS repair files. E2 discovered and hash-gated them using the authoritative merged FS source chain; its output manifest is the canonical extraction provenance. Their exact paths and hashes are:

{repair_lines}

E1 and E1B were not edited. Their metric definition and scientific decision are unchanged.

## Validation

Boundary tests cover every lower/upper endpoint, shared boundary, global 0.50/1.00, and representable values immediately to either side. Every valid row is binned once; every invalid row is unbinned. A separate physical readback of all three row-level membership files reassigns every valid bin and checks invalid nulls. A second route from E2 rows reproduces all eight historical overall group hashes. Frozen E2 and Step-3B hashes were checked before reading. Counts, matched identity coverage, population hashes, bin hashes, and file checksums are recorded in the validation and manifest. This package supplies populations for later metric computation but contains no ECE or calibration-performance metric.
"""


if __name__ == "__main__":
    require(len(sys.argv) == 2 and sys.argv[1] == "build", "usage: build")
    build()
