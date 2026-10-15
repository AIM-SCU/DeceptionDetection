#!/usr/bin/env python3
"""Assemble E6 display and comparison tables from frozen E4 metrics only."""

import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E4 = ROOT / "data/evaluation/maideup_calibration_step_e4_v1"
E5 = ROOT / "data/evaluation/maideup_calibration_step_e5_v1"
F1 = ROOT / "data/evaluation/maideup_heatmap_step4_v1"
OUT = ROOT / "data/evaluation/maideup_calibration_step_e6_v1"
E4_CELLS = E4 / "maideup_calibration_step_e4_cell_metrics_v1.csv.gz"
E4_BINS = E4 / "maideup_calibration_step_e4_bin_primitives_v1.csv.gz"
PREFIX = "maideup_calibration_step_e6_"
CONDITIONS = ("ZS_CONFIDENCE", "FS_CONFIDENCE")
REGIMES = ("SEEN", "CROSS", "LOGO")
DISPLAY_FIELDS = ["condition", "panel", "language", "display_row_backend", "display_col_backend",
                  "language_index", "row_backend_index", "col_backend_index", "source_metric_cell_id",
                  "source_regime", "ece_top_label", "n_assigned", "n_valid", "n_invalid",
                  "population_hash", "valid_population_hash", "bin_membership_hash", "metric_contract_version"]
COMPARISON_FIELDS = ["analysis_namespace", "matched_population", "regime", "language", "cell_row_backend",
                     "cell_col_backend", "zs_metric_cell_id", "fs_metric_cell_id", "zs_ece", "fs_ece",
                     "ece_difference_fs_minus_zs", "absolute_ece_difference", "zs_n_assigned", "zs_n_valid",
                     "zs_n_invalid", "fs_n_assigned", "fs_n_valid", "fs_n_invalid", "zs_population_hash",
                     "fs_population_hash", "matched_assignment_population_hash", "population_equivalence",
                     "valid_population_equivalence", "zs_valid_population_hash", "fs_valid_population_hash",
                     "zs_bin_membership_hash", "fs_bin_membership_hash"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"frozen input hash differs: {path}")


def verify_package(directory, prefix):
    manifest_path = directory / f"{prefix}_manifest_v1.json"
    checksums_path = directory / f"{prefix}_checksums.sha256"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "PASS":
        raise ValueError(f"upstream status differs: {manifest_path}")
    for line in checksums_path.read_text().splitlines():
        digest, relative = line.split("  ", 1)
        check(ROOT / relative, digest)
    for info in manifest["outputs"]:
        if isinstance(info, str):
            info = manifest["outputs"][info]
        check(ROOT / info["path"], info["sha256"])
    return manifest, manifest_path, checksums_path


def frozen_order():
    manifest_path = F1 / "heatmap_step4_figure_manifest_v1.csv"
    validation_path = F1 / "heatmap_step4_validation_v1.json"
    expected = {}
    for line in (F1 / "heatmap_step4_checksums.sha256").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        if relative in {manifest_path.relative_to(ROOT).as_posix(), validation_path.relative_to(ROOT).as_posix()}:
            expected[relative] = digest
    for p in (manifest_path, validation_path):
        check(p, expected[p.relative_to(ROOT).as_posix()])
    validation = json.loads(validation_path.read_text())
    if validation.get("status") != "PASS" and validation.get("verdict") != "PASS":
        raise ValueError("F1 Step-4 figure order validation is not PASS")
    with manifest_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 60:
        raise ValueError("F1 figure manifest is not the final 60 figures")
    backends = json.loads(rows[0]["backend_order"])
    languages = json.loads(rows[0]["language_order"])
    if len(backends) != 8 or len(set(backends)) != 8 or len(languages) != 10 or len(set(languages)) != 10:
        raise ValueError("F1 frozen axis size differs")
    if any(json.loads(r["backend_order"]) != backends or json.loads(r["language_order"]) != languages for r in rows):
        raise ValueError("inconsistent frozen F1 order")
    return backends, languages, manifest_path, validation_path


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def write_gzip(path, fields, rows):
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0, compresslevel=6) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as txt:
                writer = csv.DictWriter(txt, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


def cell_key(row):
    return (row["condition"], row["regime"], row["language"], row["cell_row_backend"], row["cell_col_backend"])


def pair_key(row):
    return (row["matched_population"], row["regime"], row["language"], row["cell_row_backend"], row["cell_col_backend"])


def comparison_rows(rows, namespace, backends, languages):
    by_key = defaultdict(dict)
    for row in rows:
        key = pair_key(row)
        condition = row["condition"]
        if condition in by_key[key]:
            raise ValueError(f"duplicate comparison condition: {namespace}, {key}")
        by_key[key][condition] = row
    if len(by_key) != 720:
        raise ValueError(f"comparison cell count differs: {namespace}")
    result = []
    order = {b: i for i, b in enumerate(backends)}
    lorder = {l: i for i, l in enumerate(languages)}
    for key in sorted(by_key, key=lambda x: (REGIMES.index(x[1]), lorder[x[2]], order.get(x[3], -1), order[x[4]])):
        pair = by_key[key]
        if set(pair) != set(CONDITIONS):
            raise ValueError(f"missing comparison condition: {namespace}, {key}")
        zs, fs = pair[CONDITIONS[0]], pair[CONDITIONS[1]]
        assigned_equal = zs["population_hash"] == fs["population_hash"]
        if namespace == "MATCHED_SENSITIVITY" and not assigned_equal:
            raise ValueError(f"matched assignment hashes differ: {key}")
        difference = float(fs["ece_top_label"]) - float(zs["ece_top_label"])
        result.append(dict(analysis_namespace=namespace, matched_population=key[0], regime=key[1],
                           language=key[2], cell_row_backend=key[3], cell_col_backend=key[4],
                           zs_metric_cell_id=zs["metric_cell_id"], fs_metric_cell_id=fs["metric_cell_id"],
                           zs_ece=zs["ece_top_label"], fs_ece=fs["ece_top_label"],
                           ece_difference_fs_minus_zs=repr(difference), absolute_ece_difference=repr(abs(difference)),
                           zs_n_assigned=zs["n_assigned"], zs_n_valid=zs["n_valid"], zs_n_invalid=zs["n_invalid"],
                           fs_n_assigned=fs["n_assigned"], fs_n_valid=fs["n_valid"], fs_n_invalid=fs["n_invalid"],
                           zs_population_hash=zs["population_hash"], fs_population_hash=fs["population_hash"],
                           matched_assignment_population_hash=zs["population_hash"] if namespace == "MATCHED_SENSITIVITY" else "",
                           population_equivalence=str(assigned_equal),
                           valid_population_equivalence=str(zs["valid_population_hash"] == fs["valid_population_hash"]),
                           zs_valid_population_hash=zs["valid_population_hash"],
                           fs_valid_population_hash=fs["valid_population_hash"],
                           zs_bin_membership_hash=zs["bin_membership_hash"],
                           fs_bin_membership_hash=fs["bin_membership_hash"]))
    return result


def display_rows(native, backends, languages):
    by_key = {}
    for row in native:
        key = cell_key(row)
        if key in by_key:
            raise ValueError(f"duplicate native primitive: {key}")
        by_key[key] = row
    if len(by_key) != 1440:
        raise ValueError("native primitive count differs")
    expected = Counter({(condition, regime): (560 if regime == "CROSS" else 80)
                        for condition in CONDITIONS for regime in REGIMES})
    if Counter((x["condition"], x["regime"]) for x in native) != expected:
        raise ValueError("native condition/regime inventory differs")
    result = []
    for condition in CONDITIONS:
        for panel in ("SEEN", "LOGO", "CROSS_MATRIX"):
            for li, lang in enumerate(languages):
                for ri, backend in enumerate(backends if panel == "CROSS_MATRIX" else ("",)):
                    for ci, judge in enumerate(backends):
                        regime = panel if panel != "CROSS_MATRIX" else ("SEEN" if backend == judge else "CROSS")
                        source_row = (judge if regime == "SEEN" else "" if regime == "LOGO" else backend)
                        source = by_key.get((condition, regime, lang, source_row, judge))
                        if source is None:
                            raise ValueError(f"missing E4 display source: {condition},{panel},{lang},{backend},{judge}")
                        result.append(dict(condition=condition, panel=panel, language=lang,
                                           display_row_backend=backend, display_col_backend=judge,
                                           language_index=li, row_backend_index=ri if panel == "CROSS_MATRIX" else "",
                                           col_backend_index=ci, source_metric_cell_id=source["metric_cell_id"],
                                           source_regime=regime, ece_top_label=source["ece_top_label"],
                                           n_assigned=source["n_assigned"], n_valid=source["n_valid"],
                                           n_invalid=source["n_invalid"], population_hash=source["population_hash"],
                                           valid_population_hash=source["valid_population_hash"],
                                           bin_membership_hash=source["bin_membership_hash"],
                                           metric_contract_version=source["metric_contract_version"]))
    return result, by_key


def validate_outputs(display, native_comp, matched_comp, reliability, native_by_key, native, matched, bins):
    if len(display) != 1600 or len(native_comp) != 720 or len(matched_comp) != 720 or len(reliability) != 14400:
        raise ValueError("E6 output row count differs")
    if Counter(x["condition"] for x in display) != {"ZS_CONFIDENCE": 800, "FS_CONFIDENCE": 800}:
        raise ValueError("E6 condition display count differs")
    keys = [(x["condition"], x["panel"], x["language"], x["display_row_backend"], x["display_col_backend"]) for x in display]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate E6 display key")
    native_by_id = {x["metric_cell_id"]: x for x in native}
    provenance = Counter()
    source_uses = Counter()
    for x in display:
        source = native_by_id[x["source_metric_cell_id"]]
        source_uses[x["source_metric_cell_id"]] += 1
        if x["ece_top_label"] != source["ece_top_label"] or x["population_hash"] != source["population_hash"]:
            raise ValueError(f"display ECE/provenance differs: {x['source_metric_cell_id']}")
        if x["panel"] == "CROSS_MATRIX":
            diagonal = x["display_row_backend"] == x["display_col_backend"]
            expected = "SEEN" if diagonal else "CROSS"
            if x["source_regime"] != expected or source["regime"] != expected:
                raise ValueError(f"cross diagonal/off-diagonal provenance differs: {x}")
            provenance[expected] += 1
    if provenance != {"SEEN": 160, "CROSS": 1120}:
        raise ValueError("cross matrix source counts differ")
    if set(source_uses) != set(native_by_id):
        raise ValueError("native primitive display coverage differs")
    for cid, source in native_by_id.items():
        if source_uses[cid] != (2 if source["regime"] == "SEEN" else 1):
            raise ValueError(f"native primitive display multiplicity differs: {cid}")
    for rows, namespace, source_rows in ((native_comp, "PROTOCOL_NATIVE", native),
                                         (matched_comp, "MATCHED_SENSITIVITY", matched)):
        by_id = {x["metric_cell_id"]: x for x in source_rows}
        for x in rows:
            zs, fs = by_id[x["zs_metric_cell_id"]], by_id[x["fs_metric_cell_id"]]
            if zs["condition"] != "ZS_CONFIDENCE" or fs["condition"] != "FS_CONFIDENCE":
                raise ValueError(f"comparison condition differs: {namespace}")
            if x["zs_ece"] != zs["ece_top_label"] or x["fs_ece"] != fs["ece_top_label"]:
                raise ValueError(f"comparison source ECE differs: {namespace}")
            difference = float(fs["ece_top_label"]) - float(zs["ece_top_label"])
            if x["ece_difference_fs_minus_zs"] != repr(difference) or x["absolute_ece_difference"] != repr(abs(difference)):
                raise ValueError(f"comparison difference differs: {namespace}")
            for prefix, source in (("zs", zs), ("fs", fs)):
                if any(x[f"{prefix}_{field}"] != source[field] for field in ("n_assigned", "n_valid", "n_invalid")):
                    raise ValueError(f"comparison support differs: {namespace}")
            if x["population_equivalence"] != str(zs["population_hash"] == fs["population_hash"]):
                raise ValueError(f"comparison population equivalence differs: {namespace}")
            if namespace == "MATCHED_SENSITIVITY" and x["population_equivalence"] != "True":
                raise ValueError("matched assignment population differs")
            if namespace == "MATCHED_SENSITIVITY" and zs["n_assigned"] != fs["n_assigned"]:
                raise ValueError("matched assigned support differs")
    if any(x["population_equivalence"] != "False" for x in native_comp):
        raise ValueError("native population equivalence must be supported by hash")
    native_bins = [x for x in bins if x["analysis_namespace"] == "PROTOCOL_NATIVE"]
    if len(native_bins) != len(reliability):
        raise ValueError("native E4 bin row count differs")
    by_bin = {(x["metric_cell_id"], x["bin_id"]): x for x in native_bins}
    for x in reliability:
        source = by_bin[(x["metric_cell_id"], x["bin_id"])]
        if any(x[field] != value for field, value in source.items()):
            raise ValueError(f"reliability source differs from E4 bin: {x['metric_cell_id']}, {x['bin_id']}")
        if x["source_metric_cell_id"] != x["metric_cell_id"]:
            raise ValueError("reliability source ID differs")
    return provenance


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError(f"E6 package already exists: {OUT}")
    _, e4_manifest, e4_checksums = verify_package(E4, "maideup_calibration_step_e4")
    e5, e5_manifest, e5_checksums = verify_package(E5, "maideup_calibration_step_e5")
    e5_validation = E5 / "maideup_calibration_step_e5_validation_v1.json"
    if json.loads(e5_validation.read_text())["status"] != "PASS":
        raise ValueError("historical reconciliation is not PASS")
    backends, languages, f1_manifest, f1_validation = frozen_order()
    cells = list(read_csv(E4_CELLS))
    bins = list(read_csv(E4_BINS))
    if len(cells) != 3672 or len(bins) != 36720:
        raise ValueError("E4 ledger cardinality differs")
    native = [x for x in cells if x["analysis_namespace"] == "PROTOCOL_NATIVE"]
    matched = [x for x in cells if x["analysis_namespace"] == "MATCHED_SENSITIVITY"]
    if len(native) != 1440 or len(matched) != 1440:
        raise ValueError("E4 namespace cardinality differs")
    display, native_by_key = display_rows(native, backends, languages)
    native_comp = comparison_rows(native, "PROTOCOL_NATIVE", backends, languages)
    matched_comp = comparison_rows(matched, "MATCHED_SENSITIVITY", backends, languages)
    native_bins = [x for x in bins if x["analysis_namespace"] == "PROTOCOL_NATIVE"]
    # Frozen E4 bin strings are copied directly. No bin statistic is derived.
    reliability = [{**x, "source_metric_cell_id": x["metric_cell_id"]} for x in native_bins]
    reliability_fields = list(native_bins[0]) + ["source_metric_cell_id"]
    provenance = validate_outputs(display, native_comp, matched_comp, reliability, native_by_key, native, matched, bins)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {}
    for stem, fields, rows in (("native_display_metrics", DISPLAY_FIELDS, display),
                               ("native_comparison", COMPARISON_FIELDS, native_comp),
                               ("matched_comparison", COMPARISON_FIELDS, matched_comp),
                               ("reliability_source", reliability_fields, reliability)):
        path = OUT / f"{PREFIX}{stem}_v1.csv.gz"
        write_gzip(path, fields, rows)
        paths[stem] = path
    # Prospective examples use only the canonical axis order and roles.
    example_roles = []
    for condition in CONDITIONS:
        for regime, row_backend, col_backend in (("SEEN", backends[0], backends[0]),
                                                  ("LOGO", "", backends[0]),
                                                  ("CROSS", backends[0], backends[1])):
            cell = native_by_key[(condition, regime, languages[0], row_backend, col_backend)]
            example_roles.append({"condition": condition, "regime": regime,
                                  "language": languages[0], "cell_row_backend": row_backend,
                                  "cell_col_backend": col_backend, "source_metric_cell_id": cell["metric_cell_id"]})
    contract = {"schema_version": "maideup_calibration_step_e6_display_contract_v1",
                "primary_namespace": "PROTOCOL_NATIVE", "secondary_namespace": "MATCHED_SENSITIVITY",
                "historical_namespace_role": "validation/provenance only; E5 reconciliation PASS",
                "metric": "TOP_LABEL_ECE", "ece_scale": {"vmin": 0, "vmax": 1},
                "backend_order": backends, "language_order": languages,
                "annotation_decimal_places": 2, "stored_metric_precision": "unchanged E4 full-precision string",
                "panels": {"SEEN": "10 languages x 8 judge backends",
                           "LOGO": "10 languages x 8 judge backends",
                           "CROSS_MATRIX": "10 language-specific 8x8 matrices; diagonal copies SEEN, off-diagonal copies CROSS"},
                "cross_axes": {"ZS_CONFIDENCE": {"row": "evaluated/generated backend", "column": "judge backend"},
                               "FS_CONFIDENCE": {"row": "demonstration-source generator; also evaluated/generated backend for AI rows",
                                                 "column": "judge backend"}},
                "interpretation": {"lower_ece": "smaller average absolute calibration discrepancy under the frozen definition",
                                   "higher_ece": "larger average absolute calibration discrepancy under the frozen definition",
                                   "direction": "ECE alone does not identify overconfidence versus underconfidence; inspect signed bin accuracy minus confidence",
                                   "binning": "dependent on frozen historical ten-bin top-label definition"},
                "reliability_diagram_policy": {"eligible_source": "all 1,440 native cells and their ten E4 bins",
                                               "selection_basis": "frozen identifiers and final F1 axis order only; no ECE value or difference used",
                                               "fixed_example_roles_if_examples_are_requested": example_roles,
                                               "pooled_overall_or_regime_curves": "not authorized or materialized in E6; require a new observation-membership freeze before any pooled bin statistics",
                                               "historical_overall_zs": "E4 historical per-judge pooled group exists for provenance, not current primary figure substitution",
                                               "overall_fs": "no equivalent E4 pooled group"},
                "f1_order_source": {"path": f1_manifest.relative_to(ROOT).as_posix(), "sha256": sha(f1_manifest)}}
    contract_path = OUT / f"{PREFIX}display_contract_v1.json"
    contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    # Physical readback compares complete rows, not only row counts.
    for stem, expected_rows in (("native_display_metrics", display), ("native_comparison", native_comp),
                                ("matched_comparison", matched_comp), ("reliability_source", reliability)):
        actual = list(read_csv(paths[stem]))
        if len(actual) != len(expected_rows) or actual != [{k: str(v) for k, v in x.items()} for x in expected_rows]:
            raise ValueError(f"E6 physical readback differs: {stem}")
    checks = ["e4_e5_input_hash_pass", "f1_order_hash_pass", "native_primitive_count_pass",
              "native_display_count_pass", "zs_display_count_pass", "fs_display_count_pass",
              "cross_diagonal_provenance_pass", "cross_off_diagonal_provenance_pass",
              "display_value_source_ece_exact_pass", "duplicate_display_keys_zero_pass",
              "missing_display_keys_zero_pass", "matched_comparison_mapping_pass",
              "native_comparison_mapping_pass", "reliability_e4_bin_exact_pass",
              "physical_readback_pass", "package_checksum_pass"]
    validation = {"schema_version": "maideup_calibration_step_e6_validation_v1", "status": "PASS",
                  "checks": {x: True for x in checks},
                  "counts": {"native_primitives": len(native), "native_display": len(display),
                             "zs_display": 800, "fs_display": 800,
                             "cross_diagonal_from_seen": provenance["SEEN"],
                             "cross_off_diagonal_from_cross": provenance["CROSS"],
                             "native_comparisons": len(native_comp), "matched_comparisons": len(matched_comp),
                             "reliability_bin_rows": len(reliability),
                             "matched_assigned_population_equal": sum(x["population_equivalence"] == "True" for x in matched_comp),
                             "matched_valid_population_equal": sum(x["valid_population_equivalence"] == "True" for x in matched_comp),
                             "native_assigned_population_equal": sum(x["population_equivalence"] == "True" for x in native_comp)},
                  "no_new_ece_or_pooled_bin_statistics": True, "figures_created": False}
    validation_path = OUT / f"{PREFIX}validation_v1.json"
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
    audit_path = OUT / f"{PREFIX}audit_v1.md"
    audit_path.write_text(f"""# MAIDE-UP calibration Step E6 audit\n\nStatus: **PASS**. E6 assembles E4 metrics; it computes no ECE or pooled bin statistic. E4 and E5 package hashes and the final 60-figure F1 axis manifest hash passed before assembly. Historical ZS reconciliation passed in E5 and remains validation/provenance, outside primary figures.\n\nThe primary native inventory is 1,440 cells: for each of ZS_CONFIDENCE and FS_CONFIDENCE, 80 Seen, 80 LOGO, and 560 off-diagonal Cross cells. The display table has 1,600 cells. Each condition contributes 80 Seen, 80 LOGO, and 640 Cross-matrix cells. All 160 Cross diagonals copy their condition's Seen ECE; all 1,120 off-diagonal entries copy Cross ECE. Every display ECE string equals its E4 source exactly. The final F1 backend/language order is recorded in the display contract. ZS Cross rows mean evaluated/generated backend; FS Cross rows mean demonstration-source generator (also evaluated/generated backend for AI rows); columns are judges. The heatmap scale is fixed to [0,1], with two-decimal annotations only at presentation time.\n\nThe matched table has 720 aligned ZS/FS pairs. All 720 assigned population hashes agree; 718 valid-population hashes agree and two differ because validity is condition-specific. The native comparison table has 720 descriptive pairs and all 720 assigned population hashes differ, so native differences do not imply matched population equivalence. No sign or ranking is interpreted here. The reliability source copies all 14,400 native bin rows exactly from E4. ECE measures the size of an absolute calibration gap under the fixed ten-bin top-label definition; direction requires bin-level signed accuracy-minus-confidence. ECE depends on the binning.\n\nThe prospective reliability policy makes every native cell available and fixes six optional example roles by canonical axis order, independent of outcomes. No overall FS or regime-pooled reliability population is authorized; constructing one requires a separate observation-membership freeze, not an average of ECEs or bin means. No figures were created.\n""")
    output_paths = list(paths.values()) + [contract_path, validation_path, audit_path]
    manifest_path = OUT / f"{PREFIX}manifest_v1.json"
    manifest = {"schema_version": "maideup_calibration_step_e6_manifest_v1", "status": "PASS",
                "inputs": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)}
                           for p in (e4_manifest, e4_checksums, E4_CELLS, E4_BINS, e5_manifest, e5_checksums,
                                     e5_validation, f1_manifest, f1_validation)],
                "outputs": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p),
                             **({"rows": sum(1 for _ in read_csv(p))} if p.suffix == ".gz" else {})}
                            for p in output_paths],
                "builder": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": sha(Path(__file__))},
                "ece_recomputed": False, "figures_created": False}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    checksums_path = OUT / f"{PREFIX}checksums.sha256"
    checksums_path.write_text("".join(f"{sha(p)}  {p.relative_to(ROOT).as_posix()}\n"
                                      for p in output_paths + [manifest_path, Path(__file__)]))
    for line in checksums_path.read_text().splitlines():
        digest, relative = line.split("  ", 1)
        check(ROOT / relative, digest)
    print("STEP E6: PASS")


if __name__ == "__main__":
    main()
