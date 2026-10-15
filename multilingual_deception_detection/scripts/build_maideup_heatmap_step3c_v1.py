#!/usr/bin/env python3
"""Build protocol-native primitive confusion counts and derived display values."""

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
STEP1 = ROOT / "docs/experiments/maideup_heatmap_step1_v1"
STEP2 = ROOT / "data/evaluation/maideup_heatmap_step2_v1"
STEP3A = ROOT / "data/evaluation/maideup_heatmap_step3a_v1"
STEP3B = ROOT / "data/evaluation/maideup_heatmap_step3b_v1"
OUT = ROOT / "data/evaluation/maideup_heatmap_step3c_v1"
METHODS = ("TRADITIONAL", "ZS_BINARY", "ZS_CONFIDENCE", "FS_BINARY", "FS_CONFIDENCE")
REGIMES = ("SEEN", "LOGO", "CROSS")
LANGUAGES = ("Chinese", "English", "French", "German", "Italian", "Korean", "Romanian", "Russian", "Spanish", "Turkish")
BACKENDS = ("qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b", "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b")
PRIMITIVE_FIELDS = ["analysis_namespace", "metric_row_id", "method", "condition", "analysis_regime", "language",
                    "cell_row_backend", "cell_col_backend", "n_assigned", "n_valid", "n_invalid", "n_human_assigned",
                    "n_ai_assigned", "n_human_valid", "n_ai_valid", "tp_ai", "fp_ai", "tn_ai", "fn_ai",
                    "precision_ai", "recall_ai", "f1_ai", "assigned_population_hash", "valid_population_hash",
                    "prediction_population_hash", "step1_contract_sha256", "step3b_policy_sha256"]
DISPLAY_FIELDS = ["analysis_namespace", "method", "condition", "figure_panel", "language", "language_index",
                  "cell_row_backend", "cell_col_backend", "row_backend_index", "col_backend_index", "cell_regime",
                  "source_metric_row_id", "f1_ai", "n_assigned", "n_valid", "n_invalid"]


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


def serialized_obs(language, target, review, truth):
    return json.dumps([language, target, review, truth], ensure_ascii=False, separators=(",", ":"))


def serialized_prediction(language, target, review, truth, pred):
    return json.dumps([language, target, review, truth, pred], ensure_ascii=False, separators=(",", ":"))


def cell_key(row):
    return (row["method"], row["analysis_regime"], row["language"], row["cell_row_backend"], row["cell_col_backend"])


def metric_id(key):
    encoded = json.dumps(list(key), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "metric_" + hashlib.sha256(b"maideup_heatmap_step3c_native_cell_v1\x00" + encoded).hexdigest()


def direct_f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    return 2 * tp / den if den else 0.0


def independent_metric(pair_codes):
    """Independent encoded-label cross-tab then frozen harmonic P/R formula."""
    codes = Counter(pair_codes)
    tn, fp, fn, tp = (codes[i] for i in range(4))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    harmonic = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return (tp, fp, tn, fn), harmonic


def fixture():
    truth = ["AI GENERATED", "AI GENERATED", "HUMAN", "HUMAN"]
    pred = ["AI GENERATED", "HUMAN", "AI GENERATED", "HUMAN"]
    codes = bytearray(((t == "AI GENERATED") << 1) | (p == "AI GENERATED") for t, p in zip(truth, pred))
    counts, f1 = independent_metric(codes)
    require(counts == (1, 1, 1, 1) and f1 == direct_f1(1, 1, 1) == 0.5, "balanced fixture")
    require(direct_f1(0, 0, 0) == 0.0 and independent_metric(bytearray())[1] == 0.0, "zero denominator fixture")
    require(serialized_obs("English", "t", "human::t", "HUMAN") == '["English","t","human::t","HUMAN"]', "hash serialization fixture")
    print("label, confusion, zero-denominator, and hash fixtures: PASS")


class GzipCSV:
    def __init__(self, path, fields):
        self.path = path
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


def load_inventory(path):
    inventory = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = cell_key(row)
            require(key not in inventory, "duplicate Step-3A cell")
            inventory[key] = row
    require(len(inventory) == 3600, "Step-3A inventory cell count")
    return inventory


def build():
    require(not OUT.exists(), "Step-3C namespace already exists")
    contract_path = STEP1 / "heatmap_contract_v1.yaml"
    policy_path = STEP3B / "heatmap_step3b_metric_population_contract_v1.yaml"
    contract_text = contract_path.read_text()
    policy_text = policy_path.read_text()
    require("positive_class: AI GENERATED" in contract_text and "zero denominator gives 0" in contract_text, "frozen label/zero-denominator contract")
    require("primary_policy: PROTOCOL_NATIVE" in policy_text and "total: 60" in policy_text, "native policy")
    step2_path = STEP2 / "heatmap_step2_manifest_v1.json"
    step2 = json.loads(step2_path.read_text())
    require(step2["status"] == "PASS", "Step 2 status")
    step3a_path = STEP3A / "heatmap_step3a_manifest_v1.json"
    step3a = json.loads(step3a_path.read_text())
    require(step3a["status"] == "PASS", "Step 3A status")
    require("language_order: [" + ", ".join(LANGUAGES) + "]" in contract_text, "language order changed")
    require("backend_protocol_order: [" + ", ".join(BACKENDS) + "]" in contract_text, "backend order changed")
    inv_path = ROOT / step3a["artifacts"]["inventory"]["path"]
    require(sha(inv_path) == step3a["artifacts"]["inventory"]["sha256"], "Step-3A inventory changed")
    inventory = load_inventory(inv_path)
    OUT.mkdir(parents=True)
    db_path = OUT / ".prediction_index.sqlite3"
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE observations (cell_id INTEGER NOT NULL, obs TEXT NOT NULL, pred TEXT, valid INTEGER NOT NULL, PRIMARY KEY(cell_id, obs)) WITHOUT ROWID")
    cells = {}; by_id = {}; counts = defaultdict(Counter); encoded_pairs = defaultdict(bytearray)
    try:
        # Primary confusion counts: stream canonical labels only.
        for method in METHODS:
            source = step2["outputs"][method]
            path = ROOT / source["path"]
            require(sha(path) == source["sha256"], f"Step-2 source changed: {method}")
            observed_rows = 0
            with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    observed_rows += 1
                    key = cell_key(row)
                    require(key in inventory and row["cell_regime"] == key[1], "unexpected primitive cell")
                    if key not in cells:
                        cid = len(cells) + 1; cells[key] = cid; by_id[cid] = key
                    cid = cells[key]
                    truth, pred, valid = row["true_label"], row["pred_label"], row["valid_prediction"] == "True"
                    require(truth in {"HUMAN", "AI GENERATED"} and row["valid_prediction"] in {"True", "False"}, "canonical truth/validity")
                    require(pred in {"HUMAN", "AI GENERATED"} if valid else pred == "", "canonical predicted label/invalidity")
                    counts[key]["n_assigned"] += 1
                    counts[key]["n_ai_assigned" if truth == "AI GENERATED" else "n_human_assigned"] += 1
                    if valid:
                        counts[key]["n_valid"] += 1
                        counts[key]["n_ai_valid" if truth == "AI GENERATED" else "n_human_valid"] += 1
                        if truth == "AI GENERATED": counts[key]["tp_ai" if pred == "AI GENERATED" else "fn_ai"] += 1
                        else: counts[key]["fp_ai" if pred == "AI GENERATED" else "tn_ai"] += 1
                        encoded_pairs[key].append(((truth == "AI GENERATED") << 1) | (pred == "AI GENERATED"))
                    else:
                        counts[key]["n_invalid"] += 1
                    identity = serialized_obs(row["language"], row["target_id"], row["review_id"], truth)
                    db.execute("INSERT INTO observations VALUES (?,?,?,?)", (cid, identity, pred if valid else None, int(valid)))
            require(observed_rows == source["rows"], f"physical Step-2 row count: {method}")
            db.commit()
        require(len(cells) == 3600 and set(cells) == set(inventory), "primitive cell universe")
        primitive = GzipCSV(OUT / "heatmap_step3c_primitive_metrics_v1.csv.gz", PRIMITIVE_FIELDS)
        primitive_rows = {}
        max_independent_delta = 0.0
        expected_cell_counts = {"SEEN":80,"LOGO":80,"CROSS":560}
        for method in METHODS:
            for regime in REGIMES:
                require(sum(k[0] == method and k[1] == regime for k in cells) == expected_cell_counts[regime], "method/regime cell cardinality")
        ordered_keys = sorted(cells, key=lambda k:(METHODS.index(k[0]),REGIMES.index(k[1]),LANGUAGES.index(k[2]),
                                                 BACKENDS.index(k[3]) if k[3] else -1,BACKENDS.index(k[4])))
        for key in ordered_keys:
            method, regime, language, row_backend, col_backend = key
            c = counts[key]; inv = inventory[key]
            cid = cells[key]
            hashes = {name:hashlib.sha256() for name in ("assigned","human","ai","valid","prediction")}
            targets=set(); reviews=set(); independent_codes=bytearray()
            for obs, pred, valid in db.execute("SELECT obs,pred,valid FROM observations WHERE cell_id=? ORDER BY obs", (cid,)):
                lang, target, review, truth = json.loads(obs)
                require(lang == language, "observation language")
                encoded=(obs+"\n").encode("utf-8")
                hashes["assigned"].update(encoded)
                hashes["human" if truth == "HUMAN" else "ai"].update(encoded)
                targets.add(target); reviews.add(review)
                if valid:
                    hashes["valid"].update(encoded)
                    hashes["prediction"].update((serialized_prediction(lang,target,review,truth,pred)+"\n").encode("utf-8"))
                    independent_codes.append(((truth == "AI GENERATED") << 1) | (pred == "AI GENERATED"))
            # Two label paths: streaming field comparisons and independently coded sorted records.
            require(Counter(independent_codes) == Counter(encoded_pairs[key]), "independent encoded observations differ")
            independent_counts, harmonic_f1 = independent_metric(independent_codes)
            tp, fp, tn, fn = (c[name] for name in ("tp_ai","fp_ai","tn_ai","fn_ai"))
            require(independent_counts == (tp,fp,tn,fn), f"independent confusion mismatch: {key}")
            f1 = direct_f1(tp,fp,fn)
            delta = abs(f1-harmonic_f1)
            max_independent_delta = max(max_independent_delta,delta)
            require(delta <= 1e-15, f"independent F1 mismatch: {key}: {delta}")
            require(c["n_assigned"] == c["n_valid"]+c["n_invalid"], f"assigned/valid arithmetic: {key}")
            require(c["n_valid"] == tp+fp+tn+fn and c["n_ai_valid"] == tp+fn and c["n_human_valid"] == tn+fp, f"confusion arithmetic: {key}")
            require(all(isinstance(x,int) and x>=0 for x in c.values()), f"negative/noninteger count: {key}")
            exact_fields = ["n_assigned","n_valid","n_invalid","n_human_assigned","n_ai_assigned","n_human_valid","n_ai_valid"]
            require(all(c[name] == int(inv[name]) for name in exact_fields), f"Step-3A count mismatch: {key}")
            require(len(targets) == int(inv["n_unique_targets"]) and len(reviews) == int(inv["n_unique_reviews"]), f"Step-3A unique-ID mismatch: {key}")
            for name, field in (("assigned","assigned_population_hash"),("human","human_population_hash"),("ai","ai_population_hash"),("valid","valid_population_hash")):
                require(hashes[name].hexdigest() == inv[field], f"Step-3A {name} hash mismatch: {key}")
            precision = tp/(tp+fp) if tp+fp else 0.0
            recall = tp/(tp+fn) if tp+fn else 0.0
            row = {"analysis_namespace":"PROTOCOL_NATIVE","metric_row_id":metric_id(key),"method":method,
                   "condition":"logistic_regression" if method == "TRADITIONAL" else method,
                   "analysis_regime":regime,"language":language,"cell_row_backend":row_backend,"cell_col_backend":col_backend,
                   **{field:c[field] for field in exact_fields},
                   "tp_ai":tp,"fp_ai":fp,"tn_ai":tn,"fn_ai":fn,"precision_ai":precision,"recall_ai":recall,"f1_ai":f1,
                   "assigned_population_hash":hashes["assigned"].hexdigest(),"valid_population_hash":hashes["valid"].hexdigest(),
                   "prediction_population_hash":hashes["prediction"].hexdigest(),"step1_contract_sha256":sha(contract_path),
                   "step3b_policy_sha256":sha(policy_path)}
            primitive.write(row); primitive_rows[key] = row
        primitive.close()
        require(primitive.count == 3600, "primitive ledger count")
        # Display values are references to finalized primitive metric rows, never recomputed.
        display = GzipCSV(OUT / "heatmap_step3c_display_metrics_v1.csv.gz", DISPLAY_FIELDS)
        display_counts = Counter()
        for method in METHODS:
            for language in LANGUAGES:
                for col in BACKENDS:
                    for panel, key in (("SEEN",(method,"SEEN",language,col,col)),
                                       ("LOGO",(method,"LOGO",language,"",col))):
                        source = primitive_rows[key]
                        display.write({"analysis_namespace":"PROTOCOL_NATIVE","method":method,"condition":source["condition"],
                                       "figure_panel":panel,"language":language,"language_index":LANGUAGES.index(language),
                                       "cell_row_backend":"","cell_col_backend":col,"row_backend_index":"",
                                       "col_backend_index":BACKENDS.index(col),"cell_regime":source["analysis_regime"],
                                       "source_metric_row_id":source["metric_row_id"],"f1_ai":source["f1_ai"],
                                       "n_assigned":source["n_assigned"],"n_valid":source["n_valid"],"n_invalid":source["n_invalid"]})
                        display_counts[(method,panel)] += 1
                for row_backend in BACKENDS:
                    for col_backend in BACKENDS:
                        regime = "SEEN" if row_backend == col_backend else "CROSS"
                        source = primitive_rows[(method,regime,language,row_backend,col_backend)]
                        display.write({"analysis_namespace":"PROTOCOL_NATIVE","method":method,"condition":source["condition"],
                                       "figure_panel":"CROSS_MATRIX","language":language,"language_index":LANGUAGES.index(language),
                                       "cell_row_backend":row_backend,"cell_col_backend":col_backend,
                                       "row_backend_index":BACKENDS.index(row_backend),"col_backend_index":BACKENDS.index(col_backend),
                                       "cell_regime":regime,"source_metric_row_id":source["metric_row_id"],"f1_ai":source["f1_ai"],
                                       "n_assigned":source["n_assigned"],"n_valid":source["n_valid"],"n_invalid":source["n_invalid"]})
                        display_counts[(method,"CROSS_MATRIX")] += 1
        display.close()
        require(display.count == 4000 and all(display_counts[(m,"SEEN")] == display_counts[(m,"LOGO")] == 80 and display_counts[(m,"CROSS_MATRIX")] == 640 for m in METHODS), "display ledger count")
        db.close(); db_path.unlink()
        validation = {"schema_version":"maideup_heatmap_step3c_validation_v1","status":"METRIC_CORE_PASS_PENDING_LEGACY_RECONCILIATION",
                      "primitive_cells":primitive.count,"display_values":display.count,"methods":list(METHODS),
                      "positive_class":"AI GENERATED","zero_denominator_policy":0.0,"independent_f1_tolerance":1e-15,
                      "max_independent_f1_absolute_difference":max_independent_delta,
                      "step3a_population_counts_and_hashes_match_all_cells":True,
                      "all_count_invariants_pass":True,"all_cross_matrix_diagonals_from_seen":True,
                      "all_cross_matrix_off_diagonals_from_cross":True,
                      "display_counts_by_method_panel":{f"{m}/{p}":display_counts[(m,p)] for m in METHODS for p in ("SEEN","LOGO","CROSS_MATRIX")},
                      "matched_sensitivity_computed":False,"heatmaps_generated":False}
        (OUT / "heatmap_step3c_validation_v1.json").write_text(json.dumps(validation,indent=2,sort_keys=True)+"\n")
        print(json.dumps({"status":validation["status"],"primitive_cells":primitive.count,"display_values":display.count,"max_independent_delta":max_independent_delta},sort_keys=True))
    finally:
        try: db.close()
        except Exception: pass


if __name__ == "__main__":
    require(len(sys.argv)==2 and sys.argv[1] in {"fixture","build"}, "usage: fixture|build")
    (fixture if sys.argv[1]=="fixture" else build)()
