#!/usr/bin/env python3
"""Macro-average frozen E4 primitive ECE cells; never compute a new cell ECE.

Run from any directory with Python 3 (standard library only). Existing v1
outputs must be byte-identical; conflicting outputs are never overwritten.
"""

import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "data/evaluation/maideup_calibration_step_e4_v1/maideup_calibration_step_e4_cell_metrics_v1.csv.gz"
FREEZE = "data/evaluation/maideup_calibration_final_freeze_v1/maideup_calibration_final_freeze_v1.json"
FREEZE_CHECKSUMS = "data/evaluation/maideup_calibration_final_freeze_v1/maideup_calibration_final_checksums.sha256"
SCRIPT = "scripts/summarize_maideup_calibration_native_v1.py"
OUT = ROOT / "data/evaluation/maideup_calibration_native_summary_v1"
PREFIX = "maideup_calibration_native_summary"
NAMESPACE = "PROTOCOL_NATIVE"
CONDITIONS = ("ZS_CONFIDENCE", "FS_CONFIDENCE")
COUNTS = {"SEEN": 80, "CROSS": 560, "LOGO": 80}
FIELDS = ("condition", "analysis_namespace", "summary_scope", "regime",
          "n_primitive_cells", "mean_ece_top_label")
TOLERANCE = 1e-15


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def load_verified_native():
    """Hash the compressed E4 bytes before decompressing those same bytes."""
    freeze_bytes = (ROOT / FREEZE).read_bytes()
    checksum_bytes = (ROOT / FREEZE_CHECKSUMS).read_bytes()
    entries = [line.split("  ", 1) for line in checksum_bytes.decode("utf-8").splitlines()]
    freeze_hashes = [h for h, p in entries if p == FREEZE]
    require(freeze_hashes == [digest(freeze_bytes)], "STOP: final E8 manifest hash mismatch")
    freeze = json.loads(freeze_bytes)
    require(freeze["status"] == "PASS", "STOP: final E8 freeze is not PASS")
    frozen_sources = [a for a in freeze["upstream_artifacts"] if a["path"] == SOURCE]
    require(len(frozen_sources) == 1, "STOP: E8 must freeze exactly one E4 ledger")
    source_bytes = (ROOT / SOURCE).read_bytes()
    source_hash = digest(source_bytes)
    require(source_hash == frozen_sources[0]["sha256"], "STOP: E4 source hash mismatch")
    # No CSV parsing, decompression, or metric inspection occurs before this gate.
    with gzip.GzipFile(fileobj=io.BytesIO(source_bytes), mode="rb") as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"metric_cell_id", "analysis_namespace", "condition", "regime",
                        "language", "cell_row_backend", "cell_col_backend",
                        "matched_population", "historical_group", "ece_top_label"}
            require(required <= set(reader.fieldnames or ()), "Missing E4 columns")
            rows = list(reader)
    native = [r for r in rows if r["analysis_namespace"] == NAMESPACE]
    inputs = [
        {"path": SOURCE, "sha256": source_hash, "e8_expected_sha256": frozen_sources[0]["sha256"]},
        {"path": FREEZE, "sha256": digest(freeze_bytes)},
        {"path": FREEZE_CHECKSUMS, "sha256": digest(checksum_bytes)},
    ]
    return sorted(native, key=lambda r: r["metric_cell_id"]), inputs, Counter(r["analysis_namespace"] for r in rows)


def validate_native(rows):
    ids = [r["metric_cell_id"] for r in rows]
    checks = {
        "n_native_primitive_cells": len(rows),
        "duplicate_metric_cell_ids": len(ids) - len(set(ids)),
        "missing_metric_cell_ids": sum(not cid.strip() for cid in ids),
        "missing_ece_values": sum(not r["ece_top_label"].strip() for r in rows),
        "cross_matrix_rows_included": sum("CROSS_MATRIX" in r.values() for r in rows),
        "non_native_rows_included": sum(r["analysis_namespace"] != NAMESPACE for r in rows),
        "matched_population_rows_included": sum(bool(r["matched_population"]) for r in rows),
        "historical_group_rows_included": sum(bool(r["historical_group"]) for r in rows),
    }
    require(len(rows) == 1440, "Require exactly 1,440 native primitive cells")
    for key, count in checks.items():
        if key != "n_native_primitive_cells":
            require(count == 0, f"{key}: {count}")
    values = {r["metric_cell_id"]: float(r["ece_top_label"]) for r in rows}
    checks["non_finite_ece_values"] = sum(not math.isfinite(v) for v in values.values())
    checks["ece_outside_0_1"] = sum(v < 0 or v > 1 for v in values.values())
    require(checks["non_finite_ece_values"] == 0, "Non-finite ECE value")
    require(checks["ece_outside_0_1"] == 0, "ECE outside [0,1]")
    require({r["condition"] for r in rows} == set(CONDITIONS), "Unexpected native condition")
    require({r["regime"] for r in rows} == set(COUNTS), "Unexpected/display-only regime")
    languages = sorted({r["language"] for r in rows})
    backends = sorted({r["cell_col_backend"] for r in rows})
    require(len(languages) == 10 and all(languages), "Require ten nonempty native languages")
    require(len(backends) == 8 and all(backends), "Require eight nonempty native backends")
    expected = set()
    for condition in CONDITIONS:
        for language in languages:
            for col in backends:
                expected.add((condition, "SEEN", language, col, col))
                expected.add((condition, "LOGO", language, "", col))
                expected.update((condition, "CROSS", language, row, col)
                                for row in backends if row != col)
    actual = set()
    for r in rows:
        identity = (r["condition"], r["regime"], r["language"],
                    r["cell_row_backend"], r["cell_col_backend"])
        require(json.loads(r["metric_cell_id"]) == [NAMESPACE, "", *identity],
                f"Primitive ID differs from cell fields: {r['metric_cell_id']}")
        actual.add(identity)
    checks["duplicate_scientific_cell_identities"] = len(rows) - len(actual)
    checks["missing_expected_primitive_cells"] = len(expected - actual)
    checks["unexpected_primitive_cells"] = len(actual - expected)
    require(actual == expected and len(actual) == len(rows), "Native primitive grid is incomplete or duplicated")
    checks["counts_by_condition"] = {}
    for condition in CONDITIONS:
        counts = Counter(r["regime"] for r in rows if r["condition"] == condition)
        require(dict(counts) == COUNTS, f"Wrong primitive regime counts: {condition}: {counts}")
        checks["counts_by_condition"][condition] = {**dict(counts), "TOTAL": sum(counts.values())}
    checks["primitive_axes"] = {"languages": languages, "backends": backends}
    return values, checks


def summarize(rows, values):
    summaries, agreement = [], {}
    for condition in CONDITIONS:
        selected = [r for r in rows if r["condition"] == condition]
        means = {}
        for regime, count in COUNTS.items():
            group = [values[r["metric_cell_id"]] for r in selected if r["regime"] == regime]
            means[regime] = math.fsum(group) / count
            summaries.append(dict(zip(FIELDS, (condition, NAMESPACE, "REGIME_NATIVE_MACRO",
                                               regime, count, repr(means[regime])))))
        direct = math.fsum(values[r["metric_cell_id"]] for r in selected) / 720
        reconstructed = math.fsum(COUNTS[r] * means[r] for r in COUNTS) / 720
        difference = abs(direct - reconstructed)
        require(math.isclose(direct, reconstructed, rel_tol=0, abs_tol=TOLERANCE),
                f"Overall mean reconstruction differs: {condition}")
        agreement[condition] = {"direct_mean": direct, "regime_reconstructed_mean": reconstructed,
                                "absolute_difference": difference, "absolute_tolerance": TOLERANCE,
                                "relative_tolerance": 0, "pass": True}
        summaries.append(dict(zip(FIELDS, (condition, NAMESPACE, "OVERALL_NATIVE_MACRO",
                                           "OVERALL", 720, repr(direct)))))
    return summaries, agreement


def build_package():
    rows, inputs, namespace_counts = load_verified_native()
    values, checks = validate_native(rows)
    summaries, agreement = summarize(rows, values)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(summaries)
    csv_data = stream.getvalue().encode("utf-8")
    saved = list(csv.DictReader(io.StringIO(csv_data.decode("utf-8"))))
    expected = [{k: str(v) for k, v in r.items()} for r in summaries]
    require(saved == expected and len(saved) == 8, "Summary CSV readback differs")
    checks.update({"e4_source_hash_matches_e8": True, "e8_manifest_hash_matches_checksums": True,
                   "summary_csv_readback_pass": True, "summary_csv_rows": len(saved)})
    methodology = {
        "source": "Frozen E4 primitive cell-level ece_top_label values",
        "analysis_namespace": NAMESPACE,
        "aggregation": "Unweighted arithmetic mean of primitive cell ECE values; math.fsum / cell count",
        "overall_cells_per_condition": 720,
        "overall_regime_weights": {r: f"{n}/720" for r, n in COUNTS.items()},
        "ece_recomputed": False, "prediction_level_data_used": False,
        "confidence_bins_averaged": False, "pooled_ece": False,
        "matched_population_used": False, "historical_reconciliation_population_used": False,
        "display_cells_averaged": False,
        "weighting_by_reviews_n_valid_language_judge_or_other_sizes": False,
        "summary_scope_definitions": {
            "REGIME_NATIVE_MACRO": "Equal weight per native primitive cell within the named regime",
            "OVERALL_NATIVE_MACRO": "Equal weight per native primitive cell across all 720 cells",
        },
    }
    validation = {"schema_version": f"{PREFIX}_validation_v1", "status": "PASS",
                  "inputs": inputs, "checks": checks, "source_namespace_row_counts": dict(namespace_counts),
                  "independent_overall_check": agreement, "methodology": methodology,
                  "output_checksums_required_before_pass": True}
    audit = [
        "# MAIDE-UP post-freeze native summary ECE v1", "", "Status: **PASS**.", "",
        f"Source: `{SOURCE}`. The frozen E4 compressed ledger SHA-256 is `{inputs[0]['sha256']}`,",
        "matching the final E8 freeze manifest before any ledger decompression or CSV reading.",
        "The E8 manifest hash also matches its final checksums file.", "",
        "Only PROTOCOL_NATIVE primitive metrics are averaged. No ECE was recomputed.",
        "No prediction-level data or confidence bins were used. No matched population was used.",
        "No historical reconciliation population was used. No display cells were averaged,",
        "including CROSS_MATRIX rows or the Seen diagonal copied into E6 Cross displays.", "",
        "Each condition contains 80 SEEN, 560 CROSS, and 80 LOGO primitive cells, totaling 720.",
        "Validation checks both counts and the complete ten-language/eight-backend primitive grid,",
        "cell IDs, duplicates, missing/non-finite values, and the ECE range [0,1].", "",
        "Every primitive scientific cell receives equal weight. The overall mean is the arithmetic",
        "mean of 720 frozen ECE values: math.fsum(values) / 720. Cross contributes 560/720,",
        "Seen 80/720, and LOGO 80/720. No review-count, n_valid, language-size, judge-size,",
        "or other additional weighting is applied. This is macro-average ECE, not pooled ECE.", "",
        "The independent overall check uses (80 * Seen + 560 * Cross + 80 * LOGO) / 720,",
        f"with absolute tolerance {TOLERANCE!r} and zero relative tolerance.", "",
        "| Condition | Regime | Primitive cells | Full-precision mean | 3 decimals |",
        "|---|---|---:|---:|---:|",
    ]
    for r in summaries:
        audit.append(f"| {r['condition']} | {r['regime']} | {r['n_primitive_cells']} | "
                     f"{r['mean_ece_top_label']} | {float(r['mean_ece_top_label']):.3f} |")
    audit.extend(["", "Independent check absolute differences:", ""])
    audit.extend(f"- {c}: {agreement[c]['absolute_difference']!r}" for c in CONDITIONS)
    audit.extend(["", "Reproduce: `python3 scripts/summarize_maideup_calibration_native_v1.py`.",
                  "Verify: `sha256sum -c data/evaluation/maideup_calibration_native_summary_v1/maideup_calibration_native_summary_checksums.sha256`",
                  "from the repository root. The checksum list covers the CSV, validation, audit,",
                  "manifest, and deterministic script; it excludes itself. PASS is returned only",
                  "after all saved output bytes, manifest hashes, and checksum entries are verified.",
                  "Existing v1 files must match exactly. No E1-E8 artifact is written.",
                  "No scientific interpretation is made.", ""])
    files = {f"{PREFIX}_v1.csv": csv_data,
             f"{PREFIX}_validation_v1.json": json_bytes(validation),
             f"{PREFIX}_audit_v1.md": "\n".join(audit).encode("utf-8")}
    manifest = {"schema_version": f"{PREFIX}_manifest_v1", "status": "PASS",
                "package_role": "POST_FREEZE_SUMMARY_ONLY", "inputs": inputs,
                "implementation": {"path": SCRIPT, "sha256": digest((ROOT / SCRIPT).read_bytes())},
                "methodology": methodology,
                "outputs": [{"path": (OUT / name).relative_to(ROOT).as_posix(), "sha256": digest(data)}
                            for name, data in sorted(files.items())],
                "checksum_path": (OUT / f"{PREFIX}_checksums.sha256").relative_to(ROOT).as_posix(),
                "checksum_rule": "Repository-root-relative paths; covers all package files except itself, plus script",
                "manifest_hash_rule": "Manifest excludes its own hash; the checksums file hashes the manifest"}
    files[f"{PREFIX}_manifest_v1.json"] = json_bytes(manifest)
    checksums = [(digest(data), (OUT / name).relative_to(ROOT).as_posix()) for name, data in files.items()]
    checksums.append((manifest["implementation"]["sha256"], SCRIPT))
    files[f"{PREFIX}_checksums.sha256"] = "".join(f"{h}  {p}\n" for h, p in sorted(checksums, key=lambda x: x[1])).encode("utf-8")
    # Check every existing file before writing anything; preserve immutable v1 outputs.
    if OUT.exists():
        require({p.name for p in OUT.iterdir()} <= set(files), "Unexpected existing v1 output")
    for name, data in files.items():
        path = OUT / name
        require(not path.exists() or path.read_bytes() == data, f"Refusing to overwrite differing v1 output: {path}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = OUT / name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        require(path.read_bytes() == data, f"Output readback differs: {path}")
    for h, relative in checksums:
        require(digest((ROOT / relative).read_bytes()) == h, f"Output checksum mismatch: {relative}")
    for item in inputs:
        require(digest((ROOT / item["path"]).read_bytes()) == item["sha256"],
                f"Frozen input changed during summary: {item['path']}")
    print("NATIVE SUMMARY ECE: PASS")
    for r in summaries:
        print(f"{r['condition']} {r['regime']}: {r['mean_ece_top_label']} "
              f"(3 decimals: {float(r['mean_ece_top_label']):.3f})")


if __name__ == "__main__":
    try:
        build_package()
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as exc:
        print(f"NATIVE SUMMARY ECE: FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
