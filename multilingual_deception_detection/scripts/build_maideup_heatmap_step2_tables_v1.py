#!/usr/bin/env python3
"""Stream frozen prediction artifacts into auditable row-level analysis views.

No metric calculation is performed. Run `fixture` before `build`.
"""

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
from build_maideup_zero_shot_production_index_v1 import call_record, load_context
from maideup_llm_judge_protocol_v1 import BACKENDS, LANGUAGES, ZERO_SHOT_CONDITIONS, sha256_file

STEP1 = ROOT / "docs/experiments/maideup_heatmap_step1_v1"
OUT = ROOT / "data/evaluation/maideup_heatmap_step2_v1"
DET = ROOT / "data/evaluation/maideup_multigen_v2/detector_production_predictions_v1"
ZS = ROOT / "reports/maideup_llm_judge_zero_shot_production_v1"
ZS_INDEX = ROOT / "data/manifests/maideup_llm_judge_zero_shot_production_v1/canonical_review_index_v1.jsonl"
ZS_CONFIG = ROOT / "configs/judge/maideup_llm_judge_zero_shot_production_v1/production_protocol_v1.json"
FS = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_final_canonical_v1"
ALLOCATION = STEP1 / "zs_logo_analysis_allocation_freeze_v1.csv"
ALLOCATION_SHA = "801e7a08704a9f004493b8c75a1788a59dd8634de888a77a1a05194c7744bb42"
REGISTRY = ROOT / "configs/judge/maideup_llm_judge_final_v1/judge_registry_v1.json"
FIELDS = [
    "method", "condition", "analysis_regime", "language", "judge_backend", "source_backend", "target_backend",
    "review_id", "target_id", "true_label", "pred_label", "valid_prediction", "invalid_reason", "confidence",
    "probability_generated", "cell_row_backend", "cell_col_backend", "cell_regime", "source_artifact",
    "source_line_number", "source_record_id", "source_attempt_id", "source_group_id", "source_relationship_family",
]
METHODS = ("TRADITIONAL", "ZS_BINARY", "ZS_CONFIDENCE", "FS_BINARY", "FS_CONFIDENCE")
LABELS = {"HUMAN", "AI GENERATED"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def jsonl(path):
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            if raw.strip():
                yield line_number, json.loads(raw)


def fixture():
    # Tiny synthetic contract examples, including an invalid prediction.
    d = detector_row({"language": "English", "regime": "cross_generator", "source_generator": BACKENDS[0],
                      "target_generator": BACKENDS[1], "heldout_generator": None, "split": "test", "classifier": "logistic_regression",
                      "representation": "unmasked_primary"},
                     {"target_id": "t", "canonical_test_record_id": "human::t", "true_label": 0, "predicted_class": 1,
                      "probability_generated": 0.8}, "fixture.json", 1, "group")
    require(d["analysis_regime"] == "CROSS" and d["cell_row_backend"] == BACKENDS[0] and d["cell_col_backend"] == BACKENDS[1], "detector fixture")
    require(d["true_label"] == "HUMAN" and d["pred_label"] == "AI GENERATED", "detector labels")
    f = fs_row({"condition": "FS_CONFIDENCE", "relationship_family": "LOGO_NONSELF", "language": "English",
                "judge_backend": BACKENDS[0], "source_generator": None, "target_generator": BACKENDS[1], "review_record_id": f"generated::{BACKENDS[1]}::t",
                "target_id": "t", "true_target_class": "AI GENERATED", "runtime_status": "model_invalid", "parser_status": "invalid",
                "parsed_output": None, "parse_error": "fixture", "request_id": "r", "attempt_id": "a"}, "fixture.jsonl", 1)
    require(f["analysis_regime"] == "LOGO" and f["pred_label"] is None and f["valid_prediction"] is False, "invalid fixture")
    require(f["target_backend"] == BACKENDS[1] and f["cell_col_backend"] == BACKENDS[0], "few-shot roles")
    z = zs_rows({"target_id": "t", "review_record_id": "human::t", "language": "English", "source_label": "HUMAN",
                 "source_generator_backend": None}, BACKENDS[0], "ZS_BINARY", "completed_valid", {"label": "HUMAN"},
                "fixture.jsonl", 1, "c", "a", {("English", BACKENDS[0], "t"): BACKENDS[1]})
    require(len(z) == 9 and sum(r["analysis_regime"] == "CROSS" for r in z) == 7, "ZS human reuse fixture")
    require(sum(r["analysis_regime"] == "LOGO" for r in z) == 1, "ZS logo fixture")
    print("tiny role, label, invalid, and regime fixtures: PASS")


def base(method, condition, regime, language, judge, source, target, review, target_id, truth, pred, valid,
         invalid_reason, confidence, probability, row_backend, col_backend, source_path, line, source_id,
         attempt_id=None, group_id=None, relationship=None):
    require(language in LANGUAGES, "invalid language")
    require(judge is None or judge in BACKENDS, "invalid judge")
    require(source is None or source in BACKENDS, "invalid source backend")
    require(target is None or target in BACKENDS, "invalid target backend")
    require(truth in LABELS and (pred in LABELS if valid else pred is None), "invalid labels")
    require(regime in {"SEEN", "CROSS", "LOGO"}, "invalid regime")
    return dict(method=method, condition=condition, analysis_regime=regime, language=language,
                judge_backend=judge, source_backend=source, target_backend=target, review_id=review,
                target_id=target_id, true_label=truth, pred_label=pred, valid_prediction=valid,
                invalid_reason=invalid_reason, confidence=confidence, probability_generated=probability,
                cell_row_backend=row_backend, cell_col_backend=col_backend, cell_regime=regime,
                source_artifact=source_path, source_line_number=line, source_record_id=source_id,
                source_attempt_id=attempt_id, source_group_id=group_id, source_relationship_family=relationship)


def detector_row(group, row, source_path, line, group_id):
    require(group["classifier"] == "logistic_regression" and group["representation"] == "unmasked_primary" and group["split"] == "test", "wrong detector group")
    regime = {"seen": "SEEN", "cross_generator": "CROSS", "logo": "LOGO"}[group["regime"]]
    source, target, judge = group["source_generator"], group["target_generator"], None
    require(target in BACKENDS, "detector target backend")
    if regime == "SEEN": require(source == target and group["heldout_generator"] is None, "detector Seen rule")
    elif regime == "CROSS": require(source in BACKENDS and source != target and group["heldout_generator"] is None, "detector Cross rule")
    else: require(source is None and group["heldout_generator"] == target, "detector LOGO rule")
    require(row["true_label"] in (0, 1) and row["predicted_class"] in (0, 1), "detector label encoding")
    require(row["canonical_test_record_id"] == ("human::" if row["true_label"] == 0 else f"generated::{target}::") + row["target_id"], "detector review identity")
    return base("TRADITIONAL", "logistic_regression", regime, group["language"], judge, source, target,
                row["canonical_test_record_id"], row["target_id"], "HUMAN" if row["true_label"] == 0 else "AI GENERATED",
                "HUMAN" if row["predicted_class"] == 0 else "AI GENERATED", True, None, None,
                row["probability_generated"], source if regime != "LOGO" else None, target, source_path, line,
                row["canonical_test_record_id"], group_id=group_id)


def fs_row(row, source_path, line):
    condition = row["condition"]
    require(condition in {"FS_BINARY", "FS_CONFIDENCE"}, "FS condition")
    family = row["relationship_family"]
    regime = {"SEEN": "SEEN", "CROSS": "CROSS", "LOGO_NONSELF": "LOGO"}[family]
    judge, source, target = row["judge_backend"], row["source_generator"], row["target_generator"]
    truth = row["true_target_class"]
    require(truth in LABELS, "FS truth")
    require(target is None if truth == "HUMAN" else target in BACKENDS, "FS target role")
    if regime == "SEEN": require(source == judge and (target == judge if truth != "HUMAN" else True), "FS Seen rule")
    elif regime == "CROSS": require(source in BACKENDS and source != judge and (target == source if truth != "HUMAN" else True), "FS Cross rule")
    else: require(source is None and (target != judge if truth != "HUMAN" else True), "FS LOGO rule")
    require(row["review_record_id"] == ("human::" if truth == "HUMAN" else f"generated::{target}::") + row["target_id"], "FS review identity")
    valid = row["runtime_status"] == "completed_valid" and row["parser_status"] == "valid"
    require(valid or (row["runtime_status"] == "model_invalid" and row["parser_status"] == "invalid"), "FS terminal status")
    parsed = row["parsed_output"] if valid else None
    pred = parsed["label"] if valid else None
    confidence = parsed.get("confidence") if valid and condition == "FS_CONFIDENCE" else None
    return base(condition, condition, regime, row["language"], judge, source, target,
                row["review_record_id"], row["target_id"], truth, pred, valid,
                None if valid else (row.get("parse_error") or "model_invalid"), confidence, None,
                source if regime != "LOGO" else None, judge, source_path, line, row["request_id"],
                attempt_id=row.get("attempt_id"), relationship=family)


def zs_rows(review, judge, condition, status, parsed, source_path, line, call_id, attempt_id, allocation):
    tid, language, generator = review["target_id"], review["language"], review["source_generator_backend"]
    truth = review["source_label"]
    require(truth == ("HUMAN" if generator is None else "AI GENERATED"), "ZS truth/generator mismatch")
    valid = status == "completed_valid"
    require(valid or status == "model_invalid", "ZS terminal status")
    pred = parsed["label"] if valid else None
    confidence = parsed.get("confidence") if valid and condition == "ZS_CONFIDENCE" else None
    common = (condition, condition, language, judge)
    views = []
    if generator is None:
        for source in BACKENDS:
            regime = "SEEN" if source == judge else "CROSS"
            views.append((regime, source, None))
        views.append(("LOGO", None, None))
    else:
        views.append(("SEEN" if generator == judge else "CROSS", generator, generator))
        if allocation[(language, judge, tid)] == generator:
            views.append(("LOGO", None, generator))
    return [base(*common[:2], regime, language, judge, None, target, review["review_record_id"], tid,
                 truth, pred, valid, None if valid else "model_invalid", confidence, None,
                 source if regime != "LOGO" else None, judge, source_path, line, call_id,
                 attempt_id=attempt_id) for regime, source, target in views]


class Writer:
    def __init__(self, path):
        self.path = path
        self.raw = path.open("xb")
        self.gz = gzip.GzipFile(fileobj=self.raw, mode="wb", filename="", mtime=0, compresslevel=6)
        self.text = io.TextIOWrapper(self.gz, encoding="utf-8", newline="")
        self.csv = csv.DictWriter(self.text, FIELDS, lineterminator="\n")
        self.csv.writeheader()
        self.count = 0

    def write(self, row):
        self.csv.writerow(row)
        self.count += 1

    def close(self):
        self.text.close(); self.raw.close()


def key(row):
    # A HUMAN ZS call is deliberately reused across generated-backend views.
    if row["method"] == "TRADITIONAL":
        return (row["method"], row["analysis_regime"], row["source_group_id"], row["review_id"])
    if row["method"].startswith("ZS_"):
        return (row["method"], row["analysis_regime"], row["source_record_id"], row["cell_row_backend"])
    return (row["method"], row["analysis_regime"], row["source_record_id"])


def emit(writer, row, db, counts):
    k = json.dumps(key(row), separators=(",", ":"))
    db.execute("INSERT INTO keys VALUES (?)", (k,))
    writer.write(row)
    counts[(row["method"], row["analysis_regime"], row["language"], row["judge_backend"], row["valid_prediction"])] += 1


def build():
    require(not OUT.exists(), "Step-2 output already exists")
    require(sha256_file(ALLOCATION) == ALLOCATION_SHA, "ZS LOGO allocation hash mismatch")
    contract = STEP1 / "heatmap_contract_v1.yaml"
    require("STEP_1_PASS_WITH_DOCUMENTED_ZS_LOGO_ANALYSIS_AMENDMENT" in contract.read_text(), "Step-1 contract not passed")
    require(tuple(json.loads(REGISTRY.read_text())["backend_order"]) == BACKENDS, "backend registry mismatch")
    OUT.mkdir(parents=True)
    db = sqlite3.connect(OUT / ".keys.sqlite3")
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE keys (key TEXT PRIMARY KEY)")
    writers = {method: Writer(OUT / f"{method.lower()}.csv.gz") for method in METHODS}
    counts = Counter()
    source_files = []
    try:
        # Detector: only the 720 frozen primary LR evaluation groups.
        for directory in (DET / "source_target", DET / "logo"):
            for path in sorted(directory.glob("*.json")):
                document = json.loads(path.read_text())
                group = document["group_identity"]
                if group["classifier"] != "logistic_regression":
                    continue
                require(document["status"] == "completed_prediction_only" and group["split"] == "test", "detector source status/split")
                require(group["representation"] == "unmasked_primary", "detector representation")
                require(len(document["rows"]) == document["row_count"], "detector row count")
                group_id = document["group_identity_sha256"]
                for index, raw in enumerate(document["rows"]):
                    require(raw["group_identity_sha256"] == group_id, "detector group identity")
                    emit(writers["TRADITIONAL"], detector_row(group, raw, relative(path), index, group_id), db, counts)
                source_files.append({"path": relative(path), "sha256": sha256_file(path), "rows": len(document["rows"])})
        db.commit()
        # Zero-shot: condition/judge local call map bounds memory to 86,391 IDs.
        allocation = {}
        with ALLOCATION.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                k = (row["language"], row["judge_backend"], row["target_id"])
                require(k not in allocation, "duplicate ZS allocation")
                allocation[k] = row["generator_backend"]
        require(len(allocation) == 76792, "ZS allocation count")
        reviews = [row for _, row in jsonl(ZS_INDEX)]
        require(len(reviews) == 86391, "ZS review index count")
        config = json.loads(ZS_CONFIG.read_text())
        models, prompts, decoding_hash = load_context(config)
        for condition in ZERO_SHOT_CONDITIONS:
            for judge in BACKENDS:
                call_map = {call_record(review, judge, condition, models, prompts, decoding_hash)["call_id"]: review for review in reviews}
                require(len(call_map) == 86391, "ZS call map uniqueness")
                terminal = set()
                for shard in range(8):
                    path = ZS / condition / judge / f"shard_{shard:02d}" / "attempts.jsonl"
                    digest = hashlib.sha256(); n = 0
                    with path.open("rb") as stream:
                        for line, raw_line in enumerate(stream, 1):
                            digest.update(raw_line)
                            if not raw_line.strip(): continue
                            raw = json.loads(raw_line); n += 1
                            require(raw["condition"] == condition and raw["backend"] == judge, "ZS path identity")
                            call_id = raw["scientific_call_id"]
                            require(call_id in call_map, "ZS unexpected call")
                            if raw["status"] == "infrastructure_failure": continue
                            require(call_id not in terminal, "ZS duplicate terminal")
                            terminal.add(call_id)
                            for row in zs_rows(call_map[call_id], judge, condition, raw["status"], raw.get("parsed_response"), relative(path), line, call_id, raw.get("attempt_id"), allocation):
                                emit(writers[condition], row, db, counts)
                    source_files.append({"path": relative(path), "sha256": digest.hexdigest(), "rows": n})
                require(terminal == set(call_map), f"ZS missing terminal: {condition}/{judge}")
                db.commit()
        # Few-shot: exact canonical manifest, excluding superseded original request IDs.
        manifest_path = FS / "merged_canonical_universe_manifest.json"
        fs_manifest = json.loads(manifest_path.read_text())
        superseded_path = FS / "superseded_request_registry.jsonl"
        superseded = {r["original_request_id"] for _, r in jsonl(superseded_path)}
        repaired = {r["repaired_request_id"] for _, r in jsonl(superseded_path)}
        require(len(superseded) == len(repaired) == 1646, "FS supersession count")
        excluded = 0; seen_repaired = set()
        for entry in fs_manifest["source_files"]:
            path = ROOT / entry["path"]
            digest = hashlib.sha256(); byte_count = 0; n = 0
            with path.open("rb") as stream:
                for line, raw_line in enumerate(stream, 1):
                    digest.update(raw_line); byte_count += len(raw_line)
                    if not raw_line.strip(): continue
                    raw = json.loads(raw_line); n += 1
                    if entry["component"] == "clean_original_parent" and raw["request_id"] in superseded:
                        excluded += 1; continue
                    if entry["component"] == "repaired":
                        require(raw["request_id"] in repaired and raw["request_id"] not in seen_repaired, "FS repair identity")
                        seen_repaired.add(raw["request_id"])
                    out_row = fs_row(raw, relative(path), line)
                    emit(writers[out_row["method"]], out_row, db, counts)
            require(byte_count == entry["bytes"] and digest.hexdigest() == entry["sha256"], "FS source hash/size mismatch")
            source_files.append({"path": relative(path), "sha256": digest.hexdigest(), "rows": n})
            db.commit()
        require(excluded == 1646 and seen_repaired == repaired, "FS supersession membership")
        require(sum(writers[m].count for m in ("FS_BINARY", "FS_CONFIDENCE")) == 2754432, "FS canonical count")
        for writer in writers.values(): writer.close()
        db.close(); (OUT / ".keys.sqlite3").unlink()
        result = {
            "schema_version": "maideup_heatmap_step2_manifest_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS", "contract_path": relative(contract), "contract_sha256": sha256_file(contract),
            "source_inventory_path": relative(STEP1 / "heatmap_source_inventory_v1.csv"),
            "source_inventory_sha256": sha256_file(STEP1 / "heatmap_source_inventory_v1.csv"),
            "script_path": relative(Path(__file__)), "script_sha256": sha256_file(Path(__file__)),
            "zs_logo_allocation_path": relative(ALLOCATION), "zs_logo_allocation_sha256": ALLOCATION_SHA,
            "zs_review_index_path": relative(ZS_INDEX), "zs_review_index_sha256": sha256_file(ZS_INDEX),
            "fs_canonical_manifest_path": relative(manifest_path), "fs_canonical_manifest_sha256": sha256_file(manifest_path),
            "fs_supersession_path": relative(superseded_path), "fs_supersession_sha256": sha256_file(superseded_path),
            "outputs": {m: {"path": relative(writers[m].path), "rows": writers[m].count, "sha256": sha256_file(writers[m].path)} for m in METHODS},
            "source_files": source_files,
        }
        (OUT / "heatmap_step2_manifest_v1.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        validation = {"status": "PASS", "rows_by_method_regime": {f"{m}/{r}": sum(v for (mm, rr, *_), v in counts.items() if mm == m and rr == r) for m in METHODS for r in ("SEEN", "CROSS", "LOGO")},
                      "invalid_rows_by_method_regime": {f"{m}/{r}": sum(v for (mm, rr, _, _, valid), v in counts.items() if mm == m and rr == r and not valid) for m in METHODS for r in ("SEEN", "CROSS", "LOGO")},
                      "canonical_key_count": sum(w.count for w in writers.values()), "no_cross_diagonal_rows": True,
                      "source_files_verified": len(source_files), "fs_superseded_excluded": excluded,
                      "zs_logo_allocation_sha256_verified": True}
        (OUT / "heatmap_step2_validation_v1.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"outputs": {m: writers[m].count for m in METHODS}, "validation": validation}, sort_keys=True))
    finally:
        for writer in writers.values():
            if not writer.text.closed: writer.close()
        if db:
            try: db.close()
            except Exception: pass


if __name__ == "__main__":
    require(len(sys.argv) == 2 and sys.argv[1] in {"fixture", "build"}, "usage: fixture|build")
    (fixture if sys.argv[1] == "fixture" else build)()
