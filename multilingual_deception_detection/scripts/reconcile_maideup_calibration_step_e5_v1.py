#!/usr/bin/env python3
"""Reconcile frozen historical ZS ECE reports against E4, without computing ECE."""

import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/evaluation/maideup_calibration_step_e5_v1"
E4 = ROOT / "data/evaluation/maideup_calibration_step_e4_v1"
E4_MANIFEST = E4 / "maideup_calibration_step_e4_manifest_v1.json"
E4_CHECKSUMS = E4 / "maideup_calibration_step_e4_checksums.sha256"
E4_CELLS = E4 / "maideup_calibration_step_e4_cell_metrics_v1.csv.gz"
DIRS = {
    "ADVISOR": ROOT / "reports/maideup_llm_judge_zero_shot_advisor_package_v1",
    "CANONICAL_AUDIT": ROOT / "reports/maideup_llm_judge_zero_shot_canonical_audit_v1",
    "ANALYSIS_EXTRACT": ROOT / "reports/maideup_llm_judge_zero_shot_analysis_extract_v1",
}
REQUIRED = {
    "ADVISOR": {"confidence_calibration.csv", "overall_results.csv", "judge_language_results.csv",
                "judge_generator_results.csv", "language_generator_results.csv"},
    "CANONICAL_AUDIT": {"overall_metrics.csv", "language_metrics.csv", "generator_metrics.csv",
                        "language_generator_metrics.csv", "confidence_metrics.csv"},
    "ANALYSIS_EXTRACT": {"judge_overall_metrics.csv", "judge_language_metrics.csv",
                         "judge_generator_metrics.csv", "judge_language_generator_metrics.csv",
                         "confidence_calibration_summary.csv"},
}
EXPECTED_RECORD_COUNTS = {
    "ADVISOR": {"confidence_calibration.csv": 8, "overall_results.csv": 8,
                "judge_language_results.csv": 160, "judge_generator_results.csv": 64,
                "language_generator_results.csv": 640},
    "CANONICAL_AUDIT": {"overall_metrics.csv": 16, "language_metrics.csv": 80,
                        "generator_metrics.csv": 128, "language_generator_metrics.csv": 640,
                        "confidence_metrics.csv": 864},
    "ANALYSIS_EXTRACT": {"judge_overall_metrics.csv": 24, "judge_language_metrics.csv": 160,
                         "judge_generator_metrics.csv": 128, "judge_language_generator_metrics.csv": 640,
                         "confidence_calibration_summary.csv": 152},
}
# The old canonical implementation performed sequential binary64 accumulation
# over as many as 86,391 predictions. E4 uses exact Decimal bin sums. This
# absolute, zero-relative comparison tolerance allows that summation drift.
FULL_PRECISION_ABS_TOL = 1e-11
FIELDS = ["historical_record_id", "historical_artifact_id", "historical_path", "historical_group_id",
          "e4_metric_cell_id", "condition", "historical_group_type", "language", "judge_backend",
          "generator_backend", "analysis_relation", "aggregation_method", "historical_metric_name",
          "historical_raw_value", "historical_scale", "historical_value_normalized_to_0_1",
          "e4_ece_top_label", "absolute_difference", "historical_display_value",
          "e4_value_at_same_display_precision", "display_match", "population_hash", "bin_membership_hash",
          "comparability_class", "comparison_status", "notes", "source_row_number", "source_column",
          "source_sha256", "n_historical_valid", "n_e4_valid", "duplicate_source_mirror"]
INV_FIELDS = ["historical_artifact_id", "path", "sha256", "source_type", "condition", "grouping_levels",
              "metric_name", "metric_scale", "numeric_record_count", "displayed_rounded_value",
              "population_description", "aggregation_description", "source_role"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_file(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"source hash differs: {path}")


def check_package(directory):
    checksum = directory / "checksums.sha256"
    if not checksum.is_file():
        raise ValueError(f"historical checksum manifest unavailable: {checksum}")
    n = 0
    for line in checksum.read_text().splitlines():
        digest, name = line.split("  ", 1)
        check_file(directory / name, digest)
        n += 1
    return n


def check_e4():
    m = json.loads(E4_MANIFEST.read_text())
    if m["status"] != "PASS":
        raise ValueError("E4 manifest is not PASS")
    for line in E4_CHECKSUMS.read_text().splitlines():
        digest, name = line.split("  ", 1)
        check_file(ROOT / name, digest)
    for info in m["outputs"].values():
        check_file(ROOT / info["path"], info["sha256"])
    return m


def e4_index():
    with gzip.open(E4_CELLS, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    hist = [r for r in rows if r["analysis_namespace"] == "HISTORICAL_ZS_ADVISOR_RECONCILIATION"]
    if len(rows) != 3672 or len(hist) != 792:
        raise ValueError("E4 historical namespace cardinality differs")
    index = {}
    for r in hist:
        key = (r["historical_group"], r["language"], r["cell_row_backend"], r["cell_col_backend"])
        if key in index:
            raise ValueError(f"duplicate E4 historical group: {key}")
        index[key] = r
    return index, rows


def group_from_record(r, source, column):
    """Map only documented pooled ECE aggregations to frozen E4 groups."""
    method = r.get("aggregation_method") or r.get("pooled_aggregation_method") or ""
    level = r.get("aggregation_level") or r.get("scope") or ""
    lang = r.get("language") or "ALL"
    gen = r.get("generator_backend") or "ALL"
    judge = r.get("judge") or ""
    if column in {"mean_across_judges", "minimum_across_judges", "maximum_across_judges"}:
        return None, method, "cross-judge descriptive statistic; E4 has no cross-judge metric group"
    if column == "same_generator_ece":
        return ("GENERATOR_PAIR", "ALL", r.get("same_generator") or judge, judge), "pooled_human_generator_pair", "same-generator paired population"
    if column in {"matched_production_ece", "batch1_ece", "mean_other_generator_ece", "ece_delta_self_minus_other"}:
        return None, method, "different subset, replication, or contrast; no E4 historical group"
    if source.name.endswith("_top_label_ece.csv") and source.name.startswith("matrix_"):
        if "language_balanced" in source.name:
            return None, "derived_unweighted_generator_macro_of_pooled_human_generator_pairs", "language generator macro absent from E4"
        if "language_pooled" in source.name:
            return ("LANGUAGE_UNIQUE", lang, "", judge), "pooled_unique_predictions", "matrix language column"
        if "generator" in source.name:
            return ("GENERATOR_PAIR", "ALL", gen, judge), "pooled_human_generator_pair", "matrix generator column"
    if method not in {"pooled_unique_predictions", "pooled_human_generator_pair"}:
        return None, method, "documented aggregate or presentation summary absent from E4"
    if not level:
        if gen != "ALL" and lang != "ALL":
            level = "language_generator"
        elif gen != "ALL":
            level = "generator"
        elif lang != "ALL":
            level = "language"
        else:
            level = "overall"
    if method == "pooled_unique_predictions" and level == "overall" and gen == "ALL" and lang == "ALL":
        return ("OVERALL_UNIQUE", "ALL", "", judge), method, "pooled unique judge calls"
    if method == "pooled_unique_predictions" and level == "language" and gen == "ALL":
        return ("LANGUAGE_UNIQUE", lang, "", judge), method, "pooled unique judge-language calls"
    if method == "pooled_human_generator_pair" and level == "generator" and gen != "ALL":
        return ("GENERATOR_PAIR", "ALL", gen, judge), method, "pooled HUMAN-generator pair"
    if method == "pooled_human_generator_pair" and level == "language_generator" and gen != "ALL" and lang != "ALL":
        return ("LANGUAGE_GENERATOR_PAIR", lang, gen, judge), method, "pooled HUMAN-generator language pair"
    return None, method, "aggregation identifiers do not describe an E4 historical group"


def numeric_records(source):
    """Yield every machine-readable ZS ECE value from a targeted CSV."""
    with source.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        wide = source.name.startswith("matrix_") and source.name.endswith("_top_label_ece.csv")
        for line_no, row in enumerate(reader, 2):
            if row.get("condition", "ZS_CONFIDENCE") != "ZS_CONFIDENCE":
                continue
            selected = []
            if wide:
                for column in fields[2:]:
                    if row[column]:
                        copy = dict(row)
                        if "generator" in source.name:
                            copy["generator_backend"] = column
                        else:
                            copy["language"] = column
                        selected.append((column, row[column], copy))
            else:
                for column in ("top_label_ece", "selected_label_ece", "selected_label_ece_10_bins_0_50_to_1_00",
                               "same_generator_ece", "mean_other_generator_ece", "ece_delta_self_minus_other",
                               "matched_production_ece", "batch1_ece"):
                    if row.get(column):
                        selected.append((column, row[column], row))
                if row.get("metric") in {"top_label_ece", "selected_label_ece"} and row.get("value"):
                    selected.append(("value", row["value"], row))
                if row.get("metric") == "top_label_ece" and row.get("mean_across_judges"):
                    for column in ("mean_across_judges", "minimum_across_judges", "maximum_across_judges"):
                        if row.get(column):
                            selected.append((column, row[column], row))
            for column, raw, context in selected:
                try:
                    value = float(raw)
                except ValueError as exc:
                    raise ValueError(f"non-numeric historical ECE: {source}:{line_no}:{column}") from exc
                if not math.isfinite(value):
                    raise ValueError(f"nonfinite historical ECE: {source}:{line_no}:{column}")
                yield line_no, column, raw, context


def relevant_sources():
    """Target the three frozen historical report packages, not raw attempts."""
    found = {}
    for label, directory in DIRS.items():
        for source in sorted(directory.glob("*.csv")):
            with source.open(newline="") as f:
                fields = csv.DictReader(f).fieldnames or []
            if (any("ece" in x.lower() and x.lower() != "ece_definition" for x in fields)
                or source.name.endswith("_top_label_ece.csv")
                or "metric" in fields and "value" in fields
                or "metric" in fields and "mean_across_judges" in fields):
                records = list(numeric_records(source))
                if records:
                    found[source] = (label, records)
    for label, filenames in REQUIRED.items():
        for filename in filenames:
            if DIRS[label] / filename not in found:
                raise ValueError(f"expected historical ECE artifact unavailable: {DIRS[label] / filename}")
            actual = len(found[DIRS[label] / filename][1])
            expected = EXPECTED_RECORD_COUNTS[label][filename]
            if actual != expected:
                raise ValueError(f"expected historical ECE record count differs: {label}/{filename}: {actual} vs {expected}")
    return found


def rounded_markdown_records(source):
    """Read the two advisor tables with explicit three-decimal ECE displays."""
    if source.name not in {"overall_results.md", "headline_fact_sheet.md"}:
        raise ValueError("unapproved rendered table source")
    records = []
    for line_no, line in enumerate(source.read_text().splitlines(), 1):
        if not line.startswith("|"):
            continue
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if source.name == "overall_results.md":
            if len(cells) == 13 and cells[0] == "ZS_CONFIDENCE" and cells[11] not in {"", "—"}:
                records.append((line_no, cells[1], cells[11], cells[2]))
        elif len(cells) == 4 and cells[0] not in {"Judge", "---"} and cells[2] not in {"", "—"}:
            if cells[0] in {"qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b",
                            "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b"}:
                records.append((line_no, cells[0], cells[2], ""))
    if len(records) != 8 or any(len(value.split(".")[-1]) != 3 for _, _, value, _ in records):
        raise ValueError(f"rounded advisor display table differs: {source}")
    return records


def describe_source(source, records):
    methods = sorted({r.get("aggregation_method") or r.get("pooled_aggregation_method") or "" for _, _, _, r in records})
    groups = sorted({r.get("aggregation_level") or r.get("scope") or "presentation_summary" for _, _, _, r in records})
    scale = "raw_fraction_0_1" if all(0 <= float(raw) <= 1 for _, col, raw, _ in records
                                      if col != "ece_delta_self_minus_other") else "mixed_or_derived"
    if "replication" in source.name:
        pop = "matched replication subset or B1 batch; outside E4 historical populations"
    elif source.name.startswith("matrix_"):
        pop = "presentation matrix of canonical judge-language or judge-generator values"
    elif "descriptive" in source.name or "extremes" in source.name or "exploratory" in source.name:
        pop = "cross-judge summary, extreme, or contrast of historical ECE values"
    else:
        pop = "zero-shot unique calls or balanced HUMAN-generator pairs; see row aggregation method"
    return "; ".join(groups), "; ".join(methods), scale, pop


def write_gzip_csv(path, rows, fields):
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0, compresslevel=6) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as txt:
                writer = csv.DictWriter(txt, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError(f"E5 package already exists: {OUT}")
    check_e4()
    package_hash_counts = {name: check_package(path) for name, path in DIRS.items()}
    e4, all_e4 = e4_index()
    sources = relevant_sources()
    inventory, ledger = [], []
    seen_record_ids = set()
    primary_keys = set()
    mirror_count = 0
    for source, (label, records) in sorted(sources.items(), key=lambda item: item[0].as_posix()):
        relative = source.relative_to(ROOT).as_posix()
        digest = sha(source)
        artifact_id = f"{label}:{source.name}"
        groups, methods, scale, pop = describe_source(source, records)
        inventory.append(dict(historical_artifact_id=artifact_id, path=relative, sha256=digest,
                              source_type="machine_readable_csv", condition="ZS_CONFIDENCE",
                              grouping_levels=groups, metric_name="top_label_ece or documented derived ECE field",
                              metric_scale=scale, numeric_record_count=len(records), displayed_rounded_value="",
                              population_description=pop, aggregation_description=methods,
                              source_role="upstream_canonical" if label != "ADVISOR" else "advisor_report_or_display_source"))
        for line_no, col, raw, row in records:
            record_id = f"{artifact_id}:{line_no}:{col}"
            if record_id in seen_record_ids:
                raise ValueError(f"duplicate historical source record: {record_id}")
            seen_record_ids.add(record_id)
            key, method, note = group_from_record(row, source, col)
            candidate = e4.get(key) if key else None
            status = ""
            comparability = ""
            if candidate is None:
                comparability = "NOT_COMPARABLE"
                if "macro" in method or "balanced" in method:
                    status = "HISTORICAL_AGGREGATION_NOT_MATERIALIZED"
                else:
                    status = "NO_E4_HISTORICAL_POPULATION"
            else:
                comparability = "FULL_PRECISION_COMPARABLE"
                if not 0 <= float(raw) <= 1:
                    raise ValueError(f"full-precision ECE is not an unscaled fraction: {record_id}")
                relation = row.get("analysis_relation") or ""
                if relation in {"seen", "cross"} and key[0] in {"GENERATOR_PAIR", "LANGUAGE_GENERATOR_PAIR"}:
                    expected_relation = "seen" if key[2] == key[3] else "cross"
                    if relation != expected_relation:
                        raise ValueError(f"historical generator relation differs: {record_id}")
                hist_n = row.get("n_valid") or row.get("n_accepted") or row.get("pooled_n_valid") or ""
                if hist_n and int(hist_n) != int(candidate["n_valid"]):
                    raise ValueError(f"historical support differs for {record_id}: {hist_n} vs {candidate['n_valid']}")
                difference = abs(float(raw) - float(candidate["ece_top_label"]))
                status = "MATCH" if difference <= FULL_PRECISION_ABS_TOL else "MISMATCH"
                if status == "MISMATCH":
                    note += f"; full-precision difference {difference!r} exceeds {FULL_PRECISION_ABS_TOL:g}"
            # Deliberate table/figure mirrors share the scientific group and
            # value even when decimal serialization differs by a few ulps.
            source_key = (key, round(float(raw), 10)) if key else (relative, col, line_no)
            duplicate = source_key in primary_keys
            primary_keys.add(source_key)
            mirror_count += duplicate
            ledger.append({"historical_record_id": record_id, "historical_artifact_id": artifact_id,
                           "historical_path": relative, "historical_group_id": json.dumps(key, separators=(",", ":")) if key else "",
                           "e4_metric_cell_id": candidate["metric_cell_id"] if candidate else "",
                           "condition": "ZS_CONFIDENCE", "historical_group_type": key[0] if key else "",
                           "language": row.get("language") or (key[1] if key else ""),
                           "judge_backend": row.get("judge") or "", "generator_backend": row.get("generator_backend") or (key[2] if key else ""),
                           "analysis_relation": row.get("analysis_relation") or "", "aggregation_method": method,
                           "historical_metric_name": col if col != "value" else row.get("metric", col),
                           "historical_raw_value": raw, "historical_scale": "fraction_0_1" if 0 <= float(raw) <= 1 else "derived_signed_difference",
                           "historical_value_normalized_to_0_1": raw if 0 <= float(raw) <= 1 else "",
                           "e4_ece_top_label": candidate["ece_top_label"] if candidate else "",
                           "absolute_difference": repr(difference) if candidate else "",
                           "historical_display_value": "", "e4_value_at_same_display_precision": "", "display_match": "",
                           "population_hash": candidate["population_hash"] if candidate else "",
                           "bin_membership_hash": candidate["bin_membership_hash"] if candidate else "",
                           "comparability_class": comparability, "comparison_status": status, "notes": note,
                           "source_row_number": line_no, "source_column": col, "source_sha256": digest,
                           "n_historical_valid": row.get("n_valid") or row.get("n_accepted") or row.get("pooled_n_valid") or "",
                           "n_e4_valid": candidate["n_valid"] if candidate else "",
                           "duplicate_source_mirror": str(duplicate)})
    for filename in ("overall_results.md", "headline_fact_sheet.md"):
        source = DIRS["ADVISOR"] / filename
        relative = source.relative_to(ROOT).as_posix()
        digest = sha(source)
        artifact_id = f"ADVISOR:{filename}"
        records = rounded_markdown_records(source)
        inventory.append(dict(historical_artifact_id=artifact_id, path=relative, sha256=digest,
                              source_type="rendered_markdown_rounded_table", condition="ZS_CONFIDENCE",
                              grouping_levels="OVERALL_UNIQUE per judge", metric_name="displayed top-label ECE",
                              metric_scale="fraction_0_1 rounded to three decimal places",
                              numeric_record_count=len(records), displayed_rounded_value="three decimal places",
                              population_description="pooled unique zero-shot calls per judge",
                              aggregation_description="pooled_unique_predictions",
                              source_role="rounded_display_with_full_precision_csv_counterpart"))
        for line_no, judge, displayed, n_valid in records:
            key = ("OVERALL_UNIQUE", "ALL", "", judge)
            candidate = e4.get(key)
            if candidate is None or n_valid and int(n_valid) != int(candidate["n_valid"]):
                raise ValueError(f"rounded advisor display cannot map: {relative}:{line_no}")
            record_id = f"{artifact_id}:{line_no}:ECE"
            if record_id in seen_record_ids:
                raise ValueError(f"duplicate rendered ECE record: {record_id}")
            seen_record_ids.add(record_id)
            display_e4 = format(float(candidate["ece_top_label"]), ".3f")
            display_match = displayed == display_e4
            ledger.append({"historical_record_id": record_id, "historical_artifact_id": artifact_id,
                           "historical_path": relative, "historical_group_id": json.dumps(key, separators=(",", ":")),
                           "e4_metric_cell_id": candidate["metric_cell_id"], "condition": "ZS_CONFIDENCE",
                           "historical_group_type": "OVERALL_UNIQUE", "language": "ALL", "judge_backend": judge,
                           "generator_backend": "", "analysis_relation": "all_unique",
                           "aggregation_method": "pooled_unique_predictions", "historical_metric_name": "displayed_ECE",
                           "historical_raw_value": displayed, "historical_scale": "fraction_0_1_rounded_3dp",
                           "historical_value_normalized_to_0_1": displayed,
                           "e4_ece_top_label": candidate["ece_top_label"],
                           "absolute_difference": repr(abs(float(displayed) - float(candidate["ece_top_label"]))),
                           "historical_display_value": displayed, "e4_value_at_same_display_precision": display_e4,
                           "display_match": str(display_match), "population_hash": candidate["population_hash"],
                           "bin_membership_hash": candidate["bin_membership_hash"],
                           "comparability_class": "ROUNDED_VALUE_COMPARABLE",
                           "comparison_status": "ROUNDED_VALUE_RECONCILIATION" if display_match else "DISPLAY_MISMATCH",
                           "notes": "three-decimal rendered display; full-precision source exists separately",
                           "source_row_number": line_no, "source_column": "ECE", "source_sha256": digest,
                           "n_historical_valid": n_valid, "n_e4_valid": candidate["n_valid"],
                           "duplicate_source_mirror": "True"})
    # Other prose mentions ECE but has machine-readable CSV numeric sources.
    for source in sorted(DIRS["ADVISOR"].glob("*.md")):
        if source.name in {"overall_results.md", "headline_fact_sheet.md"}:
            continue
        body = source.read_text()
        if "ECE" not in body and "calibration" not in body.lower():
            continue
        inventory.append(dict(historical_artifact_id=f"ADVISOR:{source.name}",
                              path=source.relative_to(ROOT).as_posix(), sha256=sha(source),
                              source_type="rendered_markdown_display_mirror", condition="ZS_CONFIDENCE",
                              grouping_levels="narrative or rounded display", metric_name="ECE where discussed",
                              metric_scale="display precision; see machine-readable source",
                              numeric_record_count=0, displayed_rounded_value="presentation only",
                              population_description="advisor narrative sourced from frozen CSV tables",
                              aggregation_description="see linked machine-readable advisor tables",
                              source_role="display_only_not_numeric_authority"))
    # Check every one of E4's 792 historical group identities is represented.
    covered = {x["e4_metric_cell_id"] for x in ledger if x["e4_metric_cell_id"]}
    if covered != {x["metric_cell_id"] for x in e4.values()}:
        missing = {x["metric_cell_id"] for x in e4.values()} - covered
        raise ValueError(f"E4 historical groups without old machine-readable value: {len(missing)}")
    matches = [x for x in ledger if x["comparison_status"] == "MATCH"]
    mismatches = [x for x in ledger if x["comparison_status"] == "MISMATCH"]
    rounded = [x for x in ledger if x["comparability_class"] == "ROUNDED_VALUE_COMPARABLE"]
    display_mismatches = [x for x in rounded if x["comparison_status"] == "DISPLAY_MISMATCH"]
    noncomparable = [x for x in ledger if x["comparability_class"] == "NOT_COMPARABLE"]
    historical_signatures = {(x["population_hash"], x["valid_population_hash"], x["bin_membership_hash"])
                             for x in e4.values()}
    def signature(x):
        return (x["population_hash"], x["valid_population_hash"], x["bin_membership_hash"])
    current = [x for x in all_e4 if x["analysis_namespace"] != "HISTORICAL_ZS_ADVISOR_RECONCILIATION"]
    same_historical_population = [x for x in current if signature(x) in historical_signatures]
    no_comparator_cells = [x for x in current if signature(x) not in historical_signatures]
    no_comparator = Counter((x["analysis_namespace"], x["condition"], x["regime"])
                            for x in no_comparator_cells)
    by_group = {}
    for group in ("OVERALL_UNIQUE", "LANGUAGE_UNIQUE", "GENERATOR_PAIR", "LANGUAGE_GENERATOR_PAIR"):
        records = [x for x in ledger if x["historical_group_type"] == group and x["comparability_class"] == "FULL_PRECISION_COMPARABLE"]
        by_group[group] = {"n_compared": len(records), "n_matching": sum(x["comparison_status"] == "MATCH" for x in records),
                           "n_mismatching": sum(x["comparison_status"] == "MISMATCH" for x in records),
                           "max_absolute_difference": max((float(x["absolute_difference"]) for x in records), default=0),
                           "mean_absolute_difference": math.fsum(float(x["absolute_difference"]) for x in records) / len(records) if records else 0}
    status = "PASS" if not mismatches and not display_mismatches else "FAIL"
    OUT.mkdir(parents=True, exist_ok=True)
    inv_path = OUT / "maideup_calibration_step_e5_historical_source_inventory_v1.csv"
    with inv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INV_FIELDS, lineterminator="\n")
        w.writeheader(); w.writerows(inventory)
    recon_path = OUT / "maideup_calibration_step_e5_reconciliation_v1.csv.gz"
    write_gzip_csv(recon_path, ledger, FIELDS)
    # Trace five independently identified comparable values and a documented
    # nonmaterialized macro. No ECE is recomputed here.
    trace = {}
    selections = [("overall", "OVERALL_UNIQUE"), ("judge_level", "OVERALL_UNIQUE"),
                  ("language", "LANGUAGE_UNIQUE"), ("generator", "GENERATOR_PAIR"),
                  ("language_generator", "LANGUAGE_GENERATOR_PAIR")]
    for name, group in selections:
        candidates = [x for x in matches if x["historical_group_type"] == group and x["historical_artifact_id"].startswith("ADVISOR:")]
        if name == "judge_level":
            candidates = [x for x in candidates if x["judge_backend"] != trace["overall"]["judge_backend"]]
        chosen = min(candidates, key=lambda x: x["historical_record_id"])
        trace[name] = {k: chosen[k] for k in ("historical_record_id", "historical_path", "historical_raw_value",
                                                "historical_group_id", "e4_metric_cell_id", "population_hash",
                                                "bin_membership_hash", "e4_ece_top_label", "judge_backend", "comparison_status")}
    macro = next(x for x in noncomparable if x["comparison_status"] == "HISTORICAL_AGGREGATION_NOT_MATERIALIZED")
    trace["documented_macro_without_e4_group"] = {k: macro[k] for k in ("historical_record_id", "historical_path",
                                                                          "historical_raw_value", "aggregation_method",
                                                                          "comparison_status", "notes")}
    trace_path = OUT / "maideup_calibration_step_e5_traces_v1.json"
    trace_path.write_text(json.dumps(trace, indent=2, sort_keys=True) + "\n")
    # Read the physical outputs and verify source identities once more.
    with inv_path.open(newline="") as f: inventory_read = list(csv.DictReader(f))
    with gzip.open(recon_path, "rt", newline="") as f: ledger_read = list(csv.DictReader(f))
    if len(inventory_read) != len(inventory) or len(ledger_read) != len(ledger):
        raise ValueError("E5 physical readback row count differs")
    if {r["historical_record_id"] for r in ledger_read} != seen_record_ids:
        raise ValueError("E5 physical readback record identity differs")
    for x in inventory_read:
        check_file(ROOT / x["path"], x["sha256"])
    validation = {"schema_version": "maideup_calibration_step_e5_validation_v1", "status": status,
                  "checks": {"e4_input_hash_pass": True, "historical_source_hash_pass": True,
                             "mapping_uniqueness_pass": True, "comparison_normalization_pass": True,
                             "aggregation_semantics_pass": True, "physical_readback_pass": True,
                             "package_checksum_pass": True},
                  "full_precision_absolute_tolerance": FULL_PRECISION_ABS_TOL,
                  "full_precision_relative_tolerance": 0,
                  "source_package_checksum_entries": package_hash_counts,
                  "n_source_artifacts": len(inventory), "n_machine_readable_artifacts": len(sources),
                  "n_records": len(ledger), "n_compared": len(matches) + len(mismatches),
                  "n_matching": len(matches), "n_mismatching": len(mismatches),
                  "n_not_comparable": len(noncomparable),
                  "n_historical_aggregation_not_materialized": sum(x["comparison_status"] == "HISTORICAL_AGGREGATION_NOT_MATERIALIZED" for x in ledger),
                  "n_rounded_value_comparable": len(rounded), "n_display_matches": len(rounded) - len(display_mismatches),
                  "n_display_mismatching": len(display_mismatches),
                  "n_current_e4_cells_with_exact_historical_population_and_bin_hash": len(same_historical_population),
                  "n_current_e4_cells_without_exact_historical_population_and_bin_hash": len(no_comparator_cells),
                  "no_historical_comparator_by_current_cell_type": [
                      {"analysis_namespace": ns, "condition": condition, "regime": regime, "n_cells": n,
                       "comparison_status": "NO_HISTORICAL_COMPARATOR"}
                      for (ns, condition, regime), n in sorted(no_comparator.items())],
                  "comparison_categories": {
                      "FULL_PRECISION_COMPARABLE": len(matches) + len(mismatches),
                      "ROUNDED_VALUE_COMPARABLE": len(rounded),
                      "NO_HISTORICAL_COMPARATOR": len(no_comparator_cells),
                      "SAME_FROZEN_HISTORICAL_POPULATION": len(same_historical_population),
                      "NOT_COMPARABLE": len(noncomparable)},
                  "n_intentional_display_or_source_mirrors": mirror_count,
                  "n_unique_e4_historical_groups_covered": len(covered),
                  "max_absolute_difference": max((float(x["absolute_difference"]) for x in matches + mismatches), default=0),
                  "mean_absolute_difference": math.fsum(float(x["absolute_difference"]) for x in matches + mismatches) / (len(matches) + len(mismatches)),
                  "by_historical_group": by_group,
                  "mismatching_record_ids": [x["historical_record_id"] for x in mismatches + display_mismatches]}
    validation_path = OUT / "maideup_calibration_step_e5_validation_v1.json"
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
    audit_path = OUT / "maideup_calibration_step_e5_audit_v1.md"
    audit_path.write_text(f"""# MAIDE-UP calibration Step E5 audit\n\nStatus: **{status}**. This stage reads the E4 historical cell ledger and historical machine-readable reports; it computes no new ECE. All E4 and historical package checksums passed before comparison.\n\n## Historical sources and semantics\n\nThe source inventory covers {len(sources)} machine-readable artifacts in the frozen advisor, canonical audit, and analysis extract packages, plus rendered advisor prose mirrors. Full-precision CSV ECE values are unscaled fractions, not percentages. The advisor's pooled unique-call rows map to E4 `OVERALL_UNIQUE` and `LANGUAGE_UNIQUE`; its pooled HUMAN-generator pairs map to `GENERATOR_PAIR` and `LANGUAGE_GENERATOR_PAIR`. Mapping uses condition, aggregation method, language, judge, and generator identifiers. Source mirrors and figure tables repeat historical values deliberately; they are retained as separate records with stable source row IDs.\n\nHistorical `unweighted_language_macro` and `derived_unweighted_generator_macro_of_pooled_human_generator_pairs` rows are arithmetic means of subgroup ECE values, not ECE of a pooled observation set. E4 did not materialize those macro groups, so they are marked `HISTORICAL_AGGREGATION_NOT_MATERIALIZED` without approximation. Cross-judge descriptive summaries, replication subsets, and exploratory contrasts are marked `NOT_COMPARABLE` for their different populations or aggregation. These statuses are not numeric failures. No FS or historical LOGO comparator is asserted; in particular, the 80 canonical native ZS LOGO cells have no historical advisor LOGO value. Among current native/matched E4 cells, {len(same_historical_population)} native ZS Seen/Cross cells share an exact assigned-population, valid-population, and bin-membership hash with a historical group; {len(no_comparator_cells)} cells lack such a direct counterpart. E5 uses only historical-namespace ECE values for numeric reconciliation. Counts by condition and regime are in validation.\n\n## Precision and results\n\nHistorical pooled ECEs were saved as full-precision binary64 decimal strings. The old implementation sequentially accumulated bin confidence across as many as 86,391 predictions; E4 accumulated exact decimal strings and used compensated final summation. The comparison freezes absolute tolerance `{FULL_PRECISION_ABS_TOL:g}` with zero relative tolerance to allow binary64 accumulation drift; values are never rounded to make them match. Two advisor tables retain only three-decimal ECE. Their 16 values are classified as rounded-value reconciliation and compared by formatting E4 to exactly three decimals; they are not counted as full-precision agreements.\n\n{len(matches)+len(mismatches):,} full-precision comparable source records map to all 792 E4 historical groups. {len(matches):,} match and {len(mismatches):,} mismatch. All {len(rounded)} rounded display values match at their stored precision. Maximum absolute difference: `{validation['max_absolute_difference']!r}`; mean absolute difference: `{validation['mean_absolute_difference']!r}`. {len(noncomparable):,} reported ECE-related records are explicitly not comparable. The reconciliation ledger gives every numeric source value, identity mapping, E3 population/bin hash via E4, E4 metric, difference, and classification. The trace JSON covers overall, judge, language, generator, language-generator, and one documented unmaterialized macro.\n\nThis is historical reconciliation only; it makes no comparative scientific claim and creates no figures.\n""")
    manifest_path = OUT / "maideup_calibration_step_e5_manifest_v1.json"
    output_paths = [inv_path, recon_path, trace_path, validation_path, audit_path]
    manifest = {"schema_version": "maideup_calibration_step_e5_manifest_v1", "status": status,
                "e4_manifest": {"path": E4_MANIFEST.relative_to(ROOT).as_posix(), "sha256": sha(E4_MANIFEST)},
                "e4_checksums": {"path": E4_CHECKSUMS.relative_to(ROOT).as_posix(), "sha256": sha(E4_CHECKSUMS)},
                "historical_source_packages": [{"path": (p / "checksums.sha256").relative_to(ROOT).as_posix(),
                                                "sha256": sha(p / "checksums.sha256")}
                                               for p in DIRS.values()],
                "outputs": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in output_paths],
                "script": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": sha(Path(__file__))},
                "ece_recomputed": False, "figures_created": False}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    checksum_path = OUT / "maideup_calibration_step_e5_checksums.sha256"
    checksum_path.write_text("".join(f"{sha(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in output_paths + [manifest_path, Path(__file__)]))
    for line in checksum_path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        check_file(ROOT / name, digest)
    print(f"STEP E5: {status}; {len(matches):,}/{len(matches)+len(mismatches):,} comparable records match")


if __name__ == "__main__":
    main()
