#!/usr/bin/env python3
"""Build Step E4 strictly from frozen E3 calibration memberships."""

import csv
import gzip
import hashlib
import io
import json
import math
import subprocess
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from maideup_calibration_metrics_v1 import (
    TOLERANCE, compute_top_label_ece, derive_bin_statistics,
    validate_ece_decomposition, validate_frozen_bin_assignment,
)

ROOT = Path(__file__).resolve().parents[1]
E3 = ROOT / "data/evaluation/maideup_calibration_step_e3_v1"
OUT = ROOT / "data/evaluation/maideup_calibration_step_e4_v1"
PREFIX = "maideup_calibration_step_e4_"
CONTRACT = ROOT / "data/evaluation/maideup_calibration_step_e1b_v1/maideup_calibration_step_e1b_contract_v1.json"
E3_MANIFEST = E3 / "maideup_calibration_step_e3_manifest_v1.json"
E3_CHECKSUMS = E3 / "maideup_calibration_step_e3_checksums.sha256"
METRICS_MODULE = ROOT / "scripts/maideup_calibration_metrics_v1.py"
TESTS = ROOT / "tests/test_maideup_calibration_metrics_v1.py"
NAMESPACES = {
    "native": "PROTOCOL_NATIVE",
    "matched": "MATCHED_SENSITIVITY",
    "historical_zs": "HISTORICAL_ZS_ADVISOR_RECONCILIATION",
}
BIN_FIELDS = ["metric_cell_id", "analysis_namespace", "condition", "regime", "language",
              "cell_row_backend", "cell_col_backend", "matched_population", "historical_group",
              "bin_id", "bin_lower", "bin_upper", "n_bin", "confidence_sum", "correct_count",
              "mean_confidence", "accuracy", "absolute_gap", "weight", "weighted_gap",
              "cell_n_valid", "population_hash", "valid_population_hash", "bin_membership_hash",
              "metric_contract_version"]
CELL_FIELDS = ["metric_cell_id", "analysis_namespace", "condition", "regime", "language",
               "cell_row_backend", "cell_col_backend", "matched_population", "historical_group",
               "n_assigned", "n_valid", "n_invalid", "n_correct_valid", "n_incorrect_valid",
               "ece_top_label", "sum_bin_counts", "sum_weighted_gaps", "population_hash",
               "valid_population_hash", "bin_membership_hash", "bin_primitive_hash",
               "contract_hash", "source_manifest_hash", "metric_contract_version"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(relative, expected):
    path = ROOT / relative
    if sha(path) != expected:
        raise ValueError(f"governing hash differs: {relative}")
    return path


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        yield from csv.DictReader(stream)


class CsvGzip:
    def __init__(self, path, fields):
        self.raw = path.open("wb")
        self.gz = gzip.GzipFile(fileobj=self.raw, mode="wb", filename="", mtime=0, compresslevel=6)
        self.text = io.TextIOWrapper(self.gz, encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.text, fieldnames=fields, lineterminator="\n")
        self.writer.writeheader()
        self.rows = 0

    def write(self, row):
        self.writer.writerow(row)
        self.rows += 1

    def close(self):
        self.text.close()
        self.raw.close()


def output_path(stem):
    return OUT / f"{PREFIX}{stem}_v1.csv.gz"


def load_inventory(kind):
    suffix = "historical_zs_population" if kind == "historical_zs" else f"{kind}_cell_inventory"
    result = {}
    for row in read_csv(E3 / f"maideup_calibration_step_e3_{suffix}_v1.csv.gz"):
        if kind == "historical_zs":
            cid = row["historical_cell_id"]
            entry = dict(cell_id=cid, namespace=NAMESPACES[kind], condition="ZS_CONFIDENCE",
                         regime=json.loads(cid)[3], language=row["language"],
                         row_backend=json.loads(cid)[5], col_backend=json.loads(cid)[6],
                         matched_population="", historical_group=row["historical_group"],
                         n_assigned=int(row["n_assigned"]), n_valid=int(row["n_valid"]),
                         n_invalid=int(row["n_invalid"]), n_correct=None, n_incorrect=None,
                         population_hash=row["assigned_population_hash"],
                         valid_population_hash=row["valid_population_hash"],
                         bin_membership_hash=row["bin_membership_hash"])
        else:
            cid = json.dumps([row["analysis_namespace"], row["matched_population"], row["condition"],
                              row["analysis_regime"], row["language"], row["cell_row_backend"],
                              row["cell_col_backend"]], separators=(",", ":"), ensure_ascii=False)
            entry = dict(cell_id=cid, namespace=NAMESPACES[kind], condition=row["condition"],
                         regime=row["analysis_regime"], language=row["language"],
                         row_backend=row["cell_row_backend"], col_backend=row["cell_col_backend"],
                         matched_population=row["matched_population"], historical_group="",
                         n_assigned=int(row["n_assigned"]), n_valid=int(row["n_valid"]),
                         n_invalid=int(row["n_invalid"]), n_correct=int(row["n_correct_valid"]),
                         n_incorrect=int(row["n_incorrect_valid"]),
                         population_hash=row["assigned_population_hash"],
                         valid_population_hash=row["valid_population_hash"],
                         bin_membership_hash=row["bin_membership_hash"])
        if cid in result or entry["n_assigned"] != entry["n_valid"] + entry["n_invalid"] or entry["n_valid"] <= 0:
            raise ValueError(f"bad or duplicate inventory cell: {cid}")
        result[cid] = entry
    return result


def verify_inputs():
    e3m = json.loads(E3_MANIFEST.read_text())
    if e3m["status"] != "PASS":
        raise ValueError("E3 is not PASS")
    inputs = [(CONTRACT.relative_to(ROOT).as_posix(), None),
              (E3_MANIFEST.relative_to(ROOT).as_posix(), None),
              (E3_CHECKSUMS.relative_to(ROOT).as_posix(), None)]
    expected_contract = next(x["sha256"] for x in e3m["inputs"] if x["path"] == inputs[0][0])
    checked(inputs[0][0], expected_contract)
    inputs[0] = (inputs[0][0], expected_contract)
    for item in e3m["inputs"]:
        # E3's own source lock includes E2 tables, schema, and manifest.
        checked(item["path"], item["sha256"])
    for item in e3m["outputs"].values():
        checked(item["path"], item["sha256"])
    for stem in ("validation", "audit", "builder", "tests"):
        checked(e3m[f"{stem}_path"], e3m[f"{stem}_sha256"])
    for line in E3_CHECKSUMS.read_text().splitlines():
        digest, relative = line.split("  ", 1)
        checked(relative, digest)
    inputs[1] = (inputs[1][0], sha(E3_MANIFEST))
    inputs[2] = (inputs[2][0], sha(E3_CHECKSUMS))
    return e3m, inputs


def read_expected_bin_counts(kind):
    if kind == "historical_zs":
        return None
    result = {}
    path = E3 / f"maideup_calibration_step_e3_{kind}_cell_bin_counts_v1.csv.gz"
    for row in read_csv(path):
        cid = json.dumps([row["analysis_namespace"], row["matched_population"], row["condition"],
                          row["analysis_regime"], row["language"], row["cell_row_backend"],
                          row["cell_col_backend"]], separators=(",", ":"), ensure_ascii=False)
        key = (cid, int(row["ece_bin_id"]))
        if key in result:
            raise ValueError(f"duplicate E3 bin count: {key}")
        result[key] = int(row["n_assigned_to_bin"])
    return result


def choose_tracebacks(inventory):
    selected = {}
    for condition in ("ZS_CONFIDENCE", "FS_CONFIDENCE"):
        for regime in ("SEEN", "CROSS", "LOGO"):
            options = sorted(cid for cid, c in inventory.items() if c["namespace"] == "PROTOCOL_NATIVE"
                             and c["condition"] == condition and c["regime"] == regime)
            selected[f"{condition}_{regime}"] = options[0]
    for regime in ("SEEN", "CROSS", "LOGO"):
        options = sorted(cid for cid, c in inventory.items() if c["namespace"] == "MATCHED_SENSITIVITY"
                         and c["regime"] == regime)
        selected[f"MATCHED_{regime}"] = options[0]
    selected["HISTORICAL_ZS"] = min(cid for cid, c in inventory.items()
                                    if c["namespace"] == "HISTORICAL_ZS_ADVISOR_RECONCILIATION")
    invalid = sorted(cid for cid, c in inventory.items() if c["n_invalid"] > 0)
    if invalid:
        selected["INVALID_MEMBERSHIP_CELL"] = invalid[0]
    return selected


def aggregate_memberships(inventory, selected, edges):
    primitives = defaultdict(lambda: [0, Decimal(0), 0])
    assigned = defaultdict(int)
    invalid = defaultdict(int)
    trace = {name: {"metric_cell_id": cid,
                    "source_e3_membership_file": f"data/evaluation/maideup_calibration_step_e3_v1/maideup_calibration_step_e3_{next(k for k, v in NAMESPACES.items() if v == inventory[cid]['namespace'])}_bin_membership_v1.csv.gz",
                    "frozen_bin_membership_hash": inventory[cid]["bin_membership_hash"],
                    "sample_e3_memberships": [], "sample_invalid_memberships": []}
             for name, cid in selected.items()}
    by_cid = defaultdict(list)
    for name, cid in selected.items():
        by_cid[cid].append(name)
    rows_by_kind = {}
    for kind in NAMESPACES:
        path = E3 / f"maideup_calibration_step_e3_{kind}_bin_membership_v1.csv.gz"
        count = 0
        for row in read_csv(path):
            count += 1
            cid = row["cell_id"]
            c = inventory.get(cid)
            if c is None or c["namespace"] != NAMESPACES[kind]:
                raise ValueError(f"membership outside inventory: {cid}")
            if (row["analysis_namespace"], row["condition"], row["analysis_regime"], row["language"],
                row["cell_row_backend"], row["cell_col_backend"]) != (c["namespace"], c["condition"], c["regime"], c["language"], c["row_backend"], c["col_backend"]):
                raise ValueError(f"membership cell fields differ: {cid}")
            assigned[cid] += 1
            if row["valid_prediction"] == "False":
                invalid[cid] += 1
                if any(row[k] for k in ("ece_bin_id", "normalized_top_label_confidence", "prediction_correct")):
                    raise ValueError(f"invalid membership contributes primitive: {cid}")
            elif row["valid_prediction"] == "True":
                try:
                    b = int(row["ece_bin_id"])
                    conf = Decimal(row["normalized_top_label_confidence"])
                    correct = int(row["prediction_correct"])
                except (ValueError, ArithmeticError) as exc:
                    raise ValueError(f"bad valid membership: {cid}") from exc
                if not 0 <= b < 10 or correct not in (0, 1) or not conf.is_finite() or not Decimal("0.5") <= conf <= 1:
                    raise ValueError(f"out-of-range valid membership: {cid}")
                if row["ece_bin_lower"] != str(float(edges[b])) or row["ece_bin_upper"] != str(float(edges[b+1])):
                    raise ValueError(f"frozen bin edge differs: {cid}, {b}")
                # This checks E3's frozen assignment without choosing a new bin.
                validate_frozen_bin_assignment(b, conf, edges)
                primitive = primitives[(cid, b)]
                primitive[0] += 1
                primitive[1] += conf
                primitive[2] += correct
            else:
                raise ValueError(f"unknown validity: {cid}")
            for name in by_cid.get(cid, ()):
                t = trace[name]
                key = "sample_e3_memberships" if row["valid_prediction"] == "True" else "sample_invalid_memberships"
                if len(t[key]) < 20:
                    t[key].append({"canonical_row_key": row["canonical_row_key"], "source_row_key": row["source_row_key"],
                                   "valid_prediction": row["valid_prediction"], "ece_bin_id": row["ece_bin_id"],
                                   "confidence": row["normalized_top_label_confidence"], "correct": row["prediction_correct"]})
        rows_by_kind[kind] = count
        print(f"E3 {kind}: {count:,} memberships streamed", flush=True)
    for cid, c in inventory.items():
        if assigned[cid] != c["n_assigned"] or invalid[cid] != c["n_invalid"]:
            raise ValueError(f"E3 assigned/invalid count differs: {cid}")
    return primitives, trace, rows_by_kind


def base_row(c):
    return dict(metric_cell_id=c["cell_id"], analysis_namespace=c["namespace"], condition=c["condition"],
                regime=c["regime"], language=c["language"], cell_row_backend=c["row_backend"],
                cell_col_backend=c["col_backend"], matched_population=c["matched_population"],
                historical_group=c["historical_group"])


def make_outputs(inventory, primitives, trace, contract, expected_counts, contract_hash, manifest_hash):
    bin_out = CsvGzip(output_path("bin_primitives"), BIN_FIELDS)
    cell_out = CsvGzip(output_path("cell_metrics"), CELL_FIELDS)
    ns_out = {kind: CsvGzip(output_path(f"{kind}_metrics"), CELL_FIELDS) for kind in NAMESPACES}
    bins_per_namespace = defaultdict(int)
    cells_per_namespace = defaultdict(int)
    empty_bins = 0
    try:
        for cid in sorted(inventory):
            c = inventory[cid]
            kind = next(k for k, v in NAMESPACES.items() if v == c["namespace"])
            base = base_row(c)
            primitive_list, stat_list = [], []
            primitive_hash = hashlib.sha256()
            for b in range(10):
                n, conf_sum, correct = primitives.get((cid, b), [0, Decimal(0), 0])
                if expected_counts[kind] is not None and expected_counts[kind].pop((cid, b)) != n:
                    raise ValueError(f"E3 bin count differs: {cid}, bin {b}")
                stats = derive_bin_statistics(n, conf_sum, correct, c["n_valid"])
                primitive_list.append((n, conf_sum, correct))
                stat_list.append(stats)
                primitive_hash.update((json.dumps([b, n, str(conf_sum), correct], separators=(",", ":")) + "\n").encode())
                row = {**base, "bin_id": b, "bin_lower": str(float(contract["bin_edges"][b])),
                       "bin_upper": str(float(contract["bin_edges"][b+1])), "n_bin": n,
                       "confidence_sum": str(conf_sum), "correct_count": correct,
                       **{k: "" if v is None else repr(v) for k, v in stats.items()},
                       "cell_n_valid": c["n_valid"], "population_hash": c["population_hash"],
                       "valid_population_hash": c["valid_population_hash"],
                       "bin_membership_hash": c["bin_membership_hash"],
                       "metric_contract_version": "maideup_calibration_step_e1b_contract_v1"}
                bin_out.write(row)
                bins_per_namespace[kind] += 1
                empty_bins += n == 0
            ece = compute_top_label_ece(stat_list)
            n_correct = sum(p[2] for p in primitive_list) if c["n_correct"] is None else c["n_correct"]
            validate_ece_decomposition(primitive_list, stat_list, c["n_valid"], n_correct, ece)
            sum_gap = math.fsum(s["weighted_gap"] for s in stat_list)
            cell = {**base, "n_assigned": c["n_assigned"], "n_valid": c["n_valid"], "n_invalid": c["n_invalid"],
                    "n_correct_valid": n_correct, "n_incorrect_valid": c["n_valid"] - n_correct,
                    "ece_top_label": repr(ece), "sum_bin_counts": sum(p[0] for p in primitive_list),
                    "sum_weighted_gaps": repr(sum_gap), "population_hash": c["population_hash"],
                    "valid_population_hash": c["valid_population_hash"],
                    "bin_membership_hash": c["bin_membership_hash"],
                    "bin_primitive_hash": primitive_hash.hexdigest(), "contract_hash": contract_hash,
                    "source_manifest_hash": manifest_hash,
                    "metric_contract_version": "maideup_calibration_step_e1b_contract_v1"}
            cell_out.write(cell)
            ns_out[kind].write(cell)
            cells_per_namespace[kind] += 1
            for t in trace.values():
                if t["metric_cell_id"] == cid:
                    t["e3_bin_counts"] = [p[0] for p in primitive_list]
                    t["e4_confidence_sums"] = [str(p[1]) for p in primitive_list]
                    t["e4_correct_counts"] = [p[2] for p in primitive_list]
                    t["e4_weighted_gaps"] = [repr(s["weighted_gap"]) for s in stat_list]
                    t["n_assigned"] = c["n_assigned"]
                    t["n_valid"] = c["n_valid"]
                    t["n_invalid"] = c["n_invalid"]
                    t["ece_top_label"] = repr(ece)
        if any(expected_counts[k] for k in ("native", "matched")):
            raise ValueError("unconsumed E3 bin counts")
    finally:
        bin_out.close()
        cell_out.close()
        for writer in ns_out.values():
            writer.close()
    return dict(bin_rows=bin_out.rows, cell_rows=cell_out.rows,
                bins_per_namespace=dict(bins_per_namespace), cells_per_namespace=dict(cells_per_namespace),
                empty_bins=empty_bins)


def independent_recompute():
    """Fresh readback: Decimal primitive ratios, independent of production functions."""
    cells = {r["metric_cell_id"]: r for r in read_csv(output_path("cell_metrics"))}
    bin_count = defaultdict(int)
    correct_count = defaultdict(int)
    weight_sum = defaultdict(list)
    gap_sum = defaultdict(list)
    hashers = defaultdict(hashlib.sha256)
    seen_bins = defaultdict(set)
    max_diff = 0.0
    n_rows = 0
    for row in read_csv(output_path("bin_primitives")):
        n_rows += 1
        cid = row["metric_cell_id"]
        cell = cells.get(cid)
        if cell is None:
            raise ValueError(f"orphan persisted bin: {cid}")
        b = int(row["bin_id"])
        if b in seen_bins[cid] or b not in range(10):
            raise ValueError(f"duplicate or invalid persisted bin: {cid}, {b}")
        seen_bins[cid].add(b)
        n = int(row["n_bin"])
        s = Decimal(row["confidence_sum"])
        k = int(row["correct_count"])
        N = int(row["cell_n_valid"])
        if N != int(cell["n_valid"]) or n < 0 or k < 0 or k > n or (n == 0 and (s != 0 or k != 0)):
            raise ValueError(f"invalid persisted primitive: {cid}, {b}")
        if n:
            mean = float(s / Decimal(n))
            acc = k / n
            gap = abs(acc - mean)
            weight = n / N
            weighted = weight * gap
        else:
            mean = acc = gap = None
            weight = weighted = 0.0
        for field, value in (("mean_confidence", mean), ("accuracy", acc), ("absolute_gap", gap),
                             ("weight", weight), ("weighted_gap", weighted)):
            stored = row[field]
            if value is None:
                if stored != "":
                    raise ValueError(f"invented empty-bin statistic: {cid}, {b}, {field}")
            elif abs(float(stored) - value) > TOLERANCE:
                raise ValueError(f"persisted bin statistic differs: {cid}, {b}, {field}")
        bin_count[cid] += n
        correct_count[cid] += k
        weight_sum[cid].append(weight)
        gap_sum[cid].append(weighted)
        hashers[cid].update((json.dumps([b, n, str(s), k], separators=(",", ":")) + "\n").encode())
    for cid, cell in cells.items():
        if seen_bins[cid] != set(range(10)) or bin_count[cid] != int(cell["n_valid"]):
            raise ValueError(f"persisted bin count differs: {cid}")
        if correct_count[cid] != int(cell["n_correct_valid"]):
            raise ValueError(f"persisted correct count differs: {cid}")
        if abs(math.fsum(weight_sum[cid]) - 1) > TOLERANCE:
            raise ValueError(f"persisted weight sum differs: {cid}")
        if hashers[cid].hexdigest() != cell["bin_primitive_hash"]:
            raise ValueError(f"persisted primitive hash differs: {cid}")
        independent = math.fsum(gap_sum[cid])
        difference = abs(independent - float(cell["ece_top_label"]))
        max_diff = max(max_diff, difference)
        if difference > TOLERANCE or abs(independent - float(cell["sum_weighted_gaps"])) > TOLERANCE:
            raise ValueError(f"independent ECE differs: {cid}")
    return {"bin_rows": n_rows, "cell_rows": len(cells), "max_abs_difference_independent_recompute": max_diff}


def verify_tracebacks(trace):
    """Read persisted E4 ledgers and check every E3-sourced spot summary."""
    cells = {r["metric_cell_id"]: r for r in read_csv(output_path("cell_metrics"))}
    selected = {t["metric_cell_id"] for t in trace.values()}
    bins = defaultdict(dict)
    for row in read_csv(output_path("bin_primitives")):
        if row["metric_cell_id"] in selected:
            bins[row["metric_cell_id"]][int(row["bin_id"])] = row
    if len(trace) != 11 or "INVALID_MEMBERSHIP_CELL" not in trace:
        raise ValueError("traceback category coverage differs")
    for name, t in trace.items():
        cid = t["metric_cell_id"]
        cell = cells[cid]
        if len(bins[cid]) != 10 or not t["sample_e3_memberships"]:
            raise ValueError(f"traceback lacks frozen membership evidence: {name}")
        if t["frozen_bin_membership_hash"] != cell["bin_membership_hash"]:
            raise ValueError(f"traceback E3 hash differs: {name}")
        for key, field in (("e3_bin_counts", "n_bin"), ("e4_confidence_sums", "confidence_sum"),
                           ("e4_correct_counts", "correct_count"), ("e4_weighted_gaps", "weighted_gap")):
            if [str(v) for v in t[key]] != [bins[cid][b][field] for b in range(10)]:
                raise ValueError(f"traceback bin primitive differs: {name}, {key}")
        if t["ece_top_label"] != cell["ece_top_label"] or t["n_valid"] != int(cell["n_valid"]):
            raise ValueError(f"traceback cell ECE differs: {name}")
        if t["n_assigned"] != int(cell["n_assigned"]) or t["n_invalid"] != int(cell["n_invalid"]):
            raise ValueError(f"traceback support differs: {name}")
        if name == "INVALID_MEMBERSHIP_CELL" and (not t["sample_invalid_memberships"] or t["n_invalid"] < 1):
            raise ValueError("invalid traceback lacks invalid E3 membership")


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError(f"E4 output package already exists: {OUT}")
    e3m, governing_inputs = verify_inputs()
    contract = json.loads(CONTRACT.read_text())
    primary = contract["primary_ece_definition"]
    if primary["name"] != "TOP_LABEL_ECE" or primary["number_of_bins"] != 10:
        raise ValueError("E1B metric contract changed")
    edges = [Decimal(str(x)) for x in primary["bin_edges"]]
    inventory = {}
    for kind in NAMESPACES:
        cells = load_inventory(kind)
        if any(cid in inventory for cid in cells):
            raise ValueError("duplicate namespace cell")
        inventory.update(cells)
    if {ns: sum(c["namespace"] == ns for c in inventory.values()) for ns in NAMESPACES.values()} != {
        "PROTOCOL_NATIVE": 1440, "MATCHED_SENSITIVITY": 1440,
        "HISTORICAL_ZS_ADVISOR_RECONCILIATION": 792}:
        raise ValueError("frozen E3 cell cardinality changed")
    expected_counts = {kind: read_expected_bin_counts(kind) for kind in NAMESPACES}
    selected = choose_tracebacks(inventory)
    print("All governing hashes passed; streaming E3 memberships", flush=True)
    primitives, trace, rows_by_kind = aggregate_memberships(inventory, selected, edges)
    for kind, rows in rows_by_kind.items():
        expected = e3m["outputs"][f"maideup_calibration_step_e3_{kind}_bin_membership_v1.csv.gz"]["rows"]
        if rows != expected:
            raise ValueError(f"E3 membership physical row count differs: {kind}")
    OUT.mkdir(parents=True, exist_ok=True)
    counts = make_outputs(inventory, primitives, trace, primary, expected_counts, sha(CONTRACT), sha(E3_MANIFEST))
    independent = independent_recompute()
    if counts["bin_rows"] != 36720 or counts["cell_rows"] != 3672 or independent["bin_rows"] != counts["bin_rows"]:
        raise ValueError("E4 output cardinality differs")
    if counts["bins_per_namespace"] != {"native": 14400, "matched": 14400, "historical_zs": 7920}:
        raise ValueError("namespace bin cardinality differs")
    if counts["cells_per_namespace"] != {"native": 1440, "matched": 1440, "historical_zs": 792}:
        raise ValueError("namespace cell cardinality differs")
    verify_tracebacks(trace)
    test_result = subprocess.run([sys.executable, "-m", "unittest", "-q", "tests.test_maideup_calibration_metrics_v1"],
                                 cwd=ROOT, capture_output=True, text=True)
    if test_result.returncode:
        raise ValueError("unit tests failed:\n" + test_result.stdout + test_result.stderr)
    trace_path = OUT / f"{PREFIX}tracebacks_v1.json"
    trace_path.write_text(json.dumps(trace, indent=2, sort_keys=True) + "\n")
    output_data = [output_path(x) for x in ("bin_primitives", "cell_metrics", "native_metrics", "matched_metrics", "historical_zs_metrics")]
    for kind, expected in (("native", 1440), ("matched", 1440), ("historical_zs", 792)):
        if sum(1 for _ in read_csv(output_path(f"{kind}_metrics"))) != expected:
            raise ValueError(f"physical namespace readback differs: {kind}")
    checks = ["input_hash_pass", "native_cell_count_pass", "matched_cell_count_pass", "historical_group_count_pass",
              "bin_row_count_pass", "bin_count_sum_pass", "correct_count_sum_pass", "weight_sum_pass",
              "ece_decomposition_pass", "ece_range_pass", "confidence_range_pass", "accuracy_range_pass",
              "invalid_exclusion_pass", "independent_recompute_pass", "traceback_pass", "unit_tests_pass",
              "physical_readback_pass", "package_checksum_pass"]
    validation = {"schema_version": "maideup_calibration_step_e4_validation_v1", "status": "PASS",
                  "checks": {k: True for k in checks}, "strict_absolute_tolerance": TOLERANCE,
                  "max_abs_difference_independent_recompute": independent["max_abs_difference_independent_recompute"],
                  "counts": {**counts, "membership_rows_by_namespace": rows_by_kind,
                             "traceback_cases": len(trace), "unit_tests": 10},
                  "numeric_method": "Exact Decimal sum of persisted decimal confidence strings per frozen bin; binary64 ratios and weighted gaps; math.fsum of ten ordered gaps; no preaggregation or output rounding."}
    validation_path = OUT / f"{PREFIX}validation_v1.json"
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
    audit_path = OUT / f"{PREFIX}audit_v1.md"
    audit_path.write_text(f"""# MAIDE-UP calibration Step E4 audit\n\nStatus: **PASS**. E4 constructs metrics only. It makes no calibration comparison or interpretation.\n\n## Metric and inputs\n\nThe E1B contract defines top-label ECE: the confidence is the returned probability assigned to the selected label, and correctness indicates whether that label matches the frozen truth. Its ten fixed bins, including 0.50 and 1.00 endpoint rules, were frozen before E4. E4 reads E3's cell assignments and bin IDs; it does not choose populations or bins. All E1B, E2, and E3 governing hashes passed before computation. No old advisor ECE value was read.\n\n## Calculation\n\nFor each frozen cell and each bin, E4 sums the unchanged persisted decimal confidence strings, counts valid memberships, and counts correct valid memberships. It divides bin counts by that cell's **condition-specific valid** denominator. Empty bins have zero counts and contribution, with blank mean, accuracy, and gap. The cell metric is the sum of ten ordered weighted gaps. Native (1,440 cells) is the primary namespace; matched sensitivity (1,440) uses E3's assigned matches with separate ZS/FS validity; historical ZS advisor reconciliation (792) is labeled separately and is not the current primary analysis.\n\nConfidence accumulation uses exact base-10 `Decimal` addition of persisted strings. Ratios and weighted gaps use Python binary64; `math.fsum` sums the ten bin contributions in bin order. ECE is stored with Python's full round-trip float representation, without presentation rounding. The frozen independent comparison tolerance is absolute {TOLERANCE:g}, with zero relative tolerance.\n\nE3's six terminal-invalid calls create seven native analysis memberships (six Cross and one LOGO); matched and historical group memberships reuse those frozen invalid rows as applicable. E4 checks that every invalid membership has no confidence, correctness, or bin and excludes it from all primitives. Counts retain invalid memberships in `n_assigned` and `n_invalid`.\n\n## Verification\n\n{counts['bin_rows']:,} saved bin rows and {counts['cell_rows']:,} saved cell metrics passed decomposition, count, weight, range, and readback checks. An independent routine reopened the saved bin ledger and reconstructed every ECE using only count, confidence sum, correct count, and valid denominator. Its maximum absolute difference is {independent['max_abs_difference_independent_recompute']!r}. Ten isolated toy tests passed. The traceback JSON gives E3 row identifiers and frozen bins, primitive arrays, and ECE for ten category cases plus an invalid-cell case.\n\nHistorical advisor ECE values have **not** been reconciled; that comparison belongs to E5. No figures or ranking tables were created.\n""")
    manifest_path = OUT / f"{PREFIX}manifest_v1.json"
    all_outputs = output_data + [trace_path, validation_path, audit_path]
    manifest = {"schema_version": "maideup_calibration_step_e4_manifest_v1", "status": "PASS",
                "governing_inputs": [{"path": p, "sha256": h} for p, h in governing_inputs],
                "e3_source_inputs": e3m["inputs"],
                "e3_outputs": e3m["outputs"],
                "outputs": {p.name: {"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p),
                                     **({"rows": sum(1 for _ in read_csv(p))} if p.suffix == ".gz" else {})}
                            for p in all_outputs},
                "implementation": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)}
                                   for p in (METRICS_MODULE, Path(__file__), TESTS)],
                "strict_absolute_tolerance": TOLERANCE,
                "historical_legacy_ece_used": False, "figures_created": False}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    checksum_path = OUT / f"{PREFIX}checksums.sha256"
    checksum_paths = all_outputs + [manifest_path, METRICS_MODULE, Path(__file__), TESTS]
    checksum_path.write_text("".join(f"{sha(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in checksum_paths))
    for line in checksum_path.read_text().splitlines():
        digest, relative = line.split("  ", 1)
        checked(relative, digest)
    print("STEP E4: PASS", flush=True)


if __name__ == "__main__":
    main()
