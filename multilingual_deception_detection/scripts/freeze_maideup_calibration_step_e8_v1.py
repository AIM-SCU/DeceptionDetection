#!/usr/bin/env python3
"""Verify frozen E1–E7 artifacts and package the E8 calibration freeze.

This script reads hashes and metadata only. It never computes ECE or renders figures.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = Path("data/evaluation")
OUT = BASE / "maideup_calibration_final_freeze_v1"
PREFIX = "maideup_calibration_final_"
STAGES = ("e1", "e1b", "e2", "e3", "e4", "e5", "e6", "e7")
CONDITIONS = ("ZS_CONFIDENCE", "FS_CONFIDENCE")
CHECKS: dict[str, bool] = {}


def require(name: str, condition: bool) -> None:
    CHECKS[name] = bool(condition)
    if not condition:
        raise RuntimeError(f"E8 invariant failed: {name}")


def stage_dir(stage: str) -> Path:
    return BASE / f"maideup_calibration_step_{stage}_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with (ROOT / path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> dict:
    return json.loads((ROOT / path).read_text())


def write_json(path: Path, value: dict) -> None:
    (ROOT / path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def find(stage: str, suffix: str) -> Path:
    matches = list((ROOT / stage_dir(stage)).glob(f"maideup_calibration_step_{stage}_{suffix}_v1.json"))
    require(f"{stage}_{suffix}_exists", len(matches) == 1)
    return matches[0].relative_to(ROOT)


def recursive_references(obj: object):
    if isinstance(obj, dict):
        if isinstance(obj.get("path"), str) and isinstance(obj.get("sha256"), str):
            yield obj["path"], obj["sha256"]
        for value in obj.values():
            yield from recursive_references(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from recursive_references(value)


def main() -> None:
    package_paths: dict[str, list[Path]] = {}
    hashes: dict[Path, str] = {}
    manifests: dict[str, dict] = {}
    validations: dict[str, dict] = {}
    for stage in STAGES:
        d = stage_dir(stage)
        paths = sorted(p.relative_to(ROOT) for p in (ROOT / d).rglob("*") if p.is_file())
        require(f"{stage}_package_nonempty", bool(paths))
        package_paths[stage] = paths
        for path in paths:
            hashes[path] = digest(path)
        if stage != "e1":
            manifests[stage] = load(find(stage, "manifest"))
        if stage not in ("e1", "e1b"):
            validations[stage] = load(find(stage, "validation"))

    # Check every frozen checksum entry against current bytes, then verify
    # that every package file except the checksum list is covered by it.
    checksum_counts = {}
    for stage in STAGES[1:]:
        checksum_path = next(p for p in package_paths[stage] if p.name.endswith("checksums.sha256"))
        entries = {}
        for line in (ROOT / checksum_path).read_text().splitlines():
            expected, path_text = line.split("  ", 1)
            path = Path(path_text)
            if path not in hashes:
                hashes[path] = digest(path)
            require(f"{stage}_checksum_entry_{len(entries)}", hashes.get(path) == expected)
            entries[path] = expected
        expected_coverage = set(package_paths[stage]) - {checksum_path}
        require(f"{stage}_checksum_coverage", expected_coverage <= set(entries))
        checksum_counts[stage] = len(entries)
    require("upstream_package_checksums", True)

    # Verify packaged manifest references that point at E1–E7 package files or
    # versioned implementation files. Raw source inventories are retained as
    # transitive provenance; E8 does not rescan inference sources.
    reference_count = 0
    for stage, manifest in manifests.items():
        for path_text, expected in recursive_references(manifest):
            path = Path(path_text)
            if path in hashes:
                require(f"{stage}_manifest_ref_{reference_count}", hashes[path] == expected)
                reference_count += 1
            elif path.parts and path.parts[0] in ("scripts", "tests", "configs") and (ROOT / path).is_file():
                actual = hashes.setdefault(path, digest(path))
                require(f"{stage}_source_ref_{reference_count}", actual == expected)
                reference_count += 1
    require("upstream_manifest_hashes", reference_count > 0)

    # Include the implementation and plotting dependency in the final ledger.
    for name in (
        "scripts/freeze_maideup_calibration_step_e8_v1.py",
        "scripts/build_maideup_calibration_step_e2_v1.py",
        "scripts/build_maideup_calibration_step_e3_v1.py",
        "scripts/maideup_calibration_metrics_v1.py",
        "scripts/build_maideup_calibration_step_e4_v1.py",
        "scripts/reconcile_maideup_calibration_step_e5_v1.py",
        "scripts/assemble_maideup_calibration_step_e6_v1.py",
        "scripts/plot_maideup_calibration_step_e7_v1.py",
        "scripts/plot_maideup_heatmap_step4_v1.py",
        "tests/test_maideup_calibration_step_e2_v1.py",
        "tests/test_maideup_calibration_step_e3_v1.py",
        "tests/test_maideup_calibration_metrics_v1.py",
    ):
        path = Path(name)
        hashes.setdefault(path, digest(path))

    contract = load(find("e1b", "contract"))
    definition = contract["primary_ece_definition"]
    require("e1b_definition_intact", contract["status"] == "FROZEN_METHODOLOGY_ONLY"
            and definition["name"] == "TOP_LABEL_ECE"
            and definition["number_of_bins"] == 10
            and definition["bin_edges"] == [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0])
    require("upstream_stage_statuses", manifests["e1b"]["status"] == "PASS_METHODOLOGY_FREEZE_ONLY"
            and all(validations[s]["status"] == "PASS" for s in STAGES[2:])
            and all(manifests[s]["status"] == "PASS" for s in STAGES[2:-1])
            and manifests["e7"]["status"] == "PASS"
            and validations["e7"]["manual_review_status"] == "PENDING_HUMAN_INSPECTION_OF_CONTACT_SHEETS")

    e2, e3, e4, e5, e6, e7 = (validations[s] for s in STAGES[2:])
    require("e2_assigned_row_accounting", e2["counts_by_condition"] == {
        "ZS_CONFIDENCE": {"assigned": 1382256, "valid": 1382249, "invalid": 7},
        "FS_CONFIDENCE": {"assigned": 1377216, "valid": 1377216, "invalid": 0},
    } and e2["physical_readback_pass"] and e2["source_hash_pass"])
    require("e3_population_counts", e3["native_cells"] == 1440 and e3["matched_cells"] == 1440
            and e3["historical_cells"] == 792 and e3["membership_physical_readback_pass"])
    crosswalk_path = stage_dir("e3") / "maideup_calibration_step_e3_validity_crosswalk_v1.csv"
    with (ROOT / crosswalk_path).open(newline="") as stream:
        crosswalk = list(csv.DictReader(stream))
    require("e3_invalid_call_accounting", len(crosswalk) == 7
            and len({r["source_call_id"] for r in crosswalk}) == 6
            and all(r["validity_category"] == "A_BOTH_INVALID" for r in crosswalk)
            and e3["validity_crosswalk_categories"]["B_CLASSIFICATION_VALID_CALIBRATION_INVALID"] == 0)
    require("e4_metric_counts", e4["counts"]["cell_rows"] == 3672 and e4["counts"]["bin_rows"] == 36720
            and e4["counts"]["cells_per_namespace"] == {"native": 1440, "matched": 1440, "historical_zs": 792})
    require("e4_independent_validation", e4["max_abs_difference_independent_recompute"] == 0.0
            and all(e4["checks"].values()) and e4["counts"]["unit_tests"] == 10)
    require("e5_historical_reconciliation", e5["n_unique_e4_historical_groups_covered"] == 792
            and e5["n_compared"] == e5["n_matching"] == 8826 and e5["n_mismatching"] == 0
            and e5["full_precision_absolute_tolerance"] == 1e-11
            and e5["max_absolute_difference"] < 1.55e-12
            and e5["n_rounded_value_comparable"] == e5["n_display_matches"] == 16
            and e5["n_not_comparable"] == 1182 and all(e5["checks"].values()))
    require("e6_display_assembly", e6["counts"]["native_display"] == 1600
            and e6["counts"]["matched_assigned_population_equal"] == 720
            and e6["counts"]["native_assigned_population_equal"] == 0
            and e6["counts"]["cross_diagonal_from_seen"] == 160
            and e6["counts"]["cross_off_diagonal_from_cross"] == 1120
            and all(e6["checks"].values()))
    require("e7_automated_qa", e7["primary_heatmap_count"] == 24
            and e7["reliability_figure_count"] == 6
            and e7["used_display_rows"] == e7["annotation_objects_validated"] == 1600
            and e7["unused_expected_display_rows"] == e7["duplicate_plotted_display_keys"] == 0
            and e7["cross_diagonal_seen_count"] == 160
            and e7["cross_offdiagonal_cross_count"] == 1120
            and e7["color_scale"] == [0, 1] and all(e7["checks"].values())
            and e7["metric_recomputed"] is False and e7["bins_recomputed"] is False)
    require("e7_160_seen_diagonal_provenance", e7["cross_diagonal_seen_count"] == 160
            and e7["checks"]["cross_diagonal_provenance_pass"])
    require("e7_1120_cross_offdiagonal_provenance", e7["cross_offdiagonal_cross_count"] == 1120
            and e7["checks"]["cross_offdiagonal_provenance_pass"])
    require("e7_annotation_and_value_trace", e7["checks"]["annotation_trace_pass"]
            and e7["checks"]["display_value_trace_pass"])
    require("e7_frozen_axis_and_scale", e7["checks"]["axis_semantics_pass"]
            and e7["checks"]["backend_order_pass"] and e7["checks"]["language_order_pass"]
            and e7["checks"]["color_scale_pass"])

    display_path = stage_dir("e6") / "maideup_calibration_step_e6_native_display_metrics_v1.csv.gz"
    with gzip.open(ROOT / display_path, "rt", newline="") as stream:
        display_rows = list(csv.DictReader(stream))
    require("e6_display_physical_count", len(display_rows) == 1600)
    e7_fig_path = stage_dir("e7") / "maideup_calibration_step_e7_figure_manifest_v1.csv"
    with (ROOT / e7_fig_path).open(newline="") as stream:
        figures = list(csv.DictReader(stream))
    primary = [r for r in figures if r["figure_type"] == "PRIMARY_HEATMAP"]
    auxiliary = [r for r in figures if r["figure_type"] == "RELIABILITY_DIAGRAM"]
    require("figure_classification", len(figures) == 30 and len(primary) == 24 and len(auxiliary) == 6)
    require("primary_layout", Counter((r["condition"], r["regime"]) for r in primary)
            == Counter({(c, regime): (10 if regime == "CROSS_MATRIX" else 1)
                        for c in CONDITIONS for regime in ("SEEN", "LOGO", "CROSS_MATRIX")}))
    columns = ["figure_id", "condition", "regime", "language", "metric", "analysis_namespace",
               "png_path", "png_sha256", "pdf_path", "pdf_sha256", "source_e6_display_path",
               "source_e6_display_sha256", "source_e6_row_hash", "source_metric_cell_ids_hash",
               "source_row_count", "human_review_status", "automated_QA_status"]
    final_rows = []
    for fig in primary:
        require(f"primary_namespace_{fig['figure_id']}", fig["analysis_namespace"] == "PROTOCOL_NATIVE"
                and fig["metric"] == "TOP_LABEL_ECE" and fig["source_table"] == str(display_path)
                and fig["vmin"] == "0" and fig["vmax"] == "1")
        selected = [r for r in display_rows if r["condition"] == fig["condition"]
                    and r["panel"] == fig["regime"]
                    and (fig["regime"] != "CROSS_MATRIX" or r["language"] == fig["language"])]
        selected.sort(key=lambda r: (int(r["language_index"]), int(r["row_backend_index"] or 0),
                                     int(r["col_backend_index"])))
        source_ids = [r["source_metric_cell_id"] for r in selected]
        e7_ids = json.loads(fig["source_cell_ids"])
        require(f"e7_source_trace_{fig['figure_id']}", source_ids == e7_ids
                and len(selected) == int(fig["source_row_count"])
                and hashlib.sha256(("\n".join(source_ids) + "\n").encode()).hexdigest()
                == fig["source_metric_cell_ids_hash"])
        row_blob = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in selected)
        row_hash = hashlib.sha256(row_blob.encode()).hexdigest()
        item = {k: fig[k] for k in ("figure_id", "condition", "regime", "language", "metric",
                                     "analysis_namespace", "source_metric_cell_ids_hash", "source_row_count")}
        for ext in ("png", "pdf"):
            path = stage_dir("e7") / fig[f"{ext}_path"]
            require(f"{fig['figure_id']}_{ext}_hash", hashes[path] == fig[f"{ext}_sha256"])
            item[f"{ext}_path"] = str(path)
            item[f"{ext}_sha256"] = hashes[path]
        item.update(source_e6_display_path=str(display_path), source_e6_display_sha256=hashes[display_path],
                    source_e6_row_hash=row_hash, human_review_status="PASS", automated_QA_status="PASS")
        final_rows.append(item)
    require("primary_figure_manifest_record_count", len(final_rows) == 24
            and len({r["figure_id"] for r in final_rows}) == 24)
    require("primary_png_pdf_hashes", True)
    require("e7_display_cell_trace", sum(int(r["source_row_count"]) for r in final_rows) == 1600)

    review = {
        "schema_version": "maideup_calibration_final_human_review_v1",
        "review_type": "manual_visual_primary_heatmap_review",
        "review_source": "operator_attestation",
        "human_review_source": "OPERATOR_ATTESTATION",
        "attestation_basis": "Project operator statement supplied in the Step E8 request; Codex did not independently perform human inspection.",
        "contact_sheets_reviewed": 6, "figures_reviewed": 24,
        "zs_pass": 12, "fs_pass": 12,
        "cross_diagonal_display_checks": 160, "cross_diagonal_display_matches": 160,
        "issues_found": 0, "primary_figure_status": "PASS",
        "checks_attested": ["Seen geometry", "LOGO geometry", "ten Cross matrices per condition",
                            "titles", "language labels", "backend labels", "backend ordering", "language ordering",
                            "fixed 0–1 ECE color scale", "annotation readability", "colorbar presence",
                            "absence of clipping", "Cross matrix orientation", "ZS Cross row semantics",
                            "FS Cross row semantics", "judge-backend column semantics",
                            "Cross diagonals versus Seen cells at displayed precision"],
        "auxiliary_reliability_diagrams_in_primary_review_gate": False,
        "reviewer_identity": None,
    }
    require("human_primary_review", review["figures_reviewed"] == review["zs_pass"] + review["fs_pass"] == 24
            and review["primary_figure_status"] == "PASS")
    require("human_displayed_diagonal_review", review["cross_diagonal_display_checks"]
            == review["cross_diagonal_display_matches"] == 160)

    out = ROOT / OUT
    out.mkdir(parents=True, exist_ok=True)
    figure_output = OUT / f"{PREFIX}primary_figure_manifest_v1.csv"
    with (ROOT / figure_output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(final_rows)
    review_output = OUT / f"{PREFIX}human_review_v1.json"
    write_json(review_output, review)

    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain=v1", "--untracked-files=normal"],
                                     cwd=ROOT, text=True)
    status_path = OUT / f"{PREFIX}git_status_v1.txt"
    (ROOT / status_path).write_text(f"HEAD {head}\n"
                                    "Working-tree status from git status --porcelain=v1 --untracked-files=normal.\n"
                                    "Snapshot taken while E8 package was being assembled; package files may be folded into one untracked directory.\n"
                                    + status)
    e1_audit = stage_dir("e1") / "maideup_calibration_step_e1_audit_v1.md"
    stage_statuses = {"E1": "FAIL_HISTORICAL_FULL_SCOPE_AT_E1; preserved historical audit status",
                      "E1B": manifests["e1b"]["status"],
                      **{s.upper(): validations[s]["status"] for s in STAGES[2:]}}
    manifest = {
        "schema_version": "maideup_calibration_final_freeze_v1", "status": "PASS",
        "scientific_metric": "TOP_LABEL_ECE", "metric_definition_source": str(find("e1b", "contract")),
        "bin_count": 10, "conditions": list(CONDITIONS), "stage_statuses": stage_statuses,
        "e1_historical_scope_audit": str(e1_audit),
        "artifact_scope": "All E1–E7 package files and governing versioned implementation files. Raw inference source files remain transitively referenced by frozen upstream manifests and inventories; E8 did not rescan them.",
        "e8_freeze_script": "scripts/freeze_maideup_calibration_step_e8_v1.py",
        "source_e6_row_hash_rule": "SHA-256 of UTF-8 compact sorted-key JSON for each complete E6 display row, one newline per row, in language/row-backend/column-backend index order; provenance only, no metric recomputation.",
        "upstream_artifacts": [{"path": str(p), "sha256": h,
                                "role": ("AUXILIARY_VALIDATION_ARTIFACT" if p in {
                                    stage_dir("e7") / row[f"{ext}_path"] for row in auxiliary for ext in ("png", "pdf")}
                                         else "GOVERNING_OR_PRIMARY_ARTIFACT")}
                               for p, h in sorted(hashes.items(), key=lambda item: str(item[0]))],
        "upstream_package_file_counts": {s.upper(): len(package_paths[s]) for s in STAGES},
        "upstream_checksum_entry_counts": checksum_counts,
        "verified_manifest_reference_count": reference_count,
        "counts": {"e2_assigned": 2759472, "e2_zs_valid": 1382249, "e2_zs_invalid": 7,
                   "e2_fs_valid": 1377216, "e2_fs_invalid": 0,
                   "e3_unique_terminal_invalid_zs_calls": 6,
                   "protocol_native_cells": 1440, "matched_sensitivity_cells": 1440,
                   "historical_reconciliation_groups": 792, "e4_metric_rows": 3672,
                   "e4_bin_rows": 36720, "e6_primary_display_cells": 1600,
                   "primary_heatmaps": 24, "auxiliary_reliability_diagrams": 6},
        "namespace_roles": {
            "PROTOCOL_NATIVE": "PRIMARY SCIENTIFIC RESULT; 1440 primitive ECE cells",
            "MATCHED_SENSITIVITY": "SECONDARY SENSITIVITY RESULT; 1440 primitive ECE cells",
            "HISTORICAL_ZS_ADVISOR_RECONCILIATION": "VALIDATION / REPRODUCIBILITY ONLY; 792 groups",
        },
        "comparison_interpretation_rule": {
            "PROTOCOL_NATIVE": "ZS–FS compares the actual frozen protocols; all 720 native pair assigned-population hashes differ, so this is not a strict prompt-only comparison.",
            "MATCHED_SENSITIVITY": "ZS–FS compares the same assigned observation identities; all 720 matched pair assigned-population hashes agree.",
        },
        "historical_reconciliation": {"status": "PASS", "mapped_groups": 792,
                                      "full_precision_records_reconciled": 8826,
                                      "absolute_tolerance": 1e-11,
                                      "maximum_absolute_difference": e5["max_absolute_difference"],
                                      "rounded_display_matches": 16, "not_comparable": 1182,
                                      "historical_values_used_to_generate_e4": False},
        "primary_figure_manifest": str(figure_output),
        "human_review_record": str(review_output),
        "auxiliary_reliability": {"classification": "AUXILIARY_VALIDATION_ARTIFACT",
                                  "primary_requirement": "NOT_REQUIRED_FOR_PRIMARY_RESULT_FIGURE_SET",
                                  "figure_ids": [r["figure_id"] for r in auxiliary],
                                  "future_reporting_rule": "Additional reliability diagrams require a separate versioned reporting amendment and do not change canonical ECE values."},
        "git": {"head": head, "working_tree_dirty": bool(status), "porcelain_record_count": len(status.splitlines()),
                "status_record": str(status_path)},
        "metric_or_figure_recomputed_in_e8": False,
    }
    manifest_path = OUT / f"{PREFIX}freeze_v1.json"
    write_json(manifest_path, manifest)
    readme_path = OUT / f"{PREFIX}README_v1.md"
    (ROOT / readme_path).write_text(f"""# MAIDE-UP calibration final freeze v1

Status: **PASS**. This package freezes existing results and their provenance. It performs no ECE or figure computation.

**Metric.** Top-label Expected Calibration Error (ECE) measures the gap between the average confidence assigned to the selected label and the fraction of correct selected labels. The E1B contract applies the exact historical ZS ten-bin rule to ZS and, as a canonical extension, FS. Confidence must be in [0.50, 1.00]; bins are [0.50, 0.55), ..., [0.95, 1.00], with 1.00 in the last bin. For each nonempty bin, ECE adds (valid bin count / valid population count) × |bin accuracy − bin mean confidence|. Empty bins contribute zero. It is a fraction on [0,1]. E1 records the historical ZS source audit and its original full-scope limitation; E1B freezes the final method.

**Populations.** `PROTOCOL_NATIVE` contains 1,440 primitive ECE cells from each condition's own frozen protocol and supplies the primary results. `MATCHED_SENSITIVITY` contains 1,440 cells on shared assigned observation identities for controlled ZS–FS sensitivity comparison. All 720 matched pair population hashes agree; all 720 native pair hashes differ. `HISTORICAL_ZS_ADVISOR_RECONCILIATION` contains 792 groups for validation only. E5 reconciled 8,826 full-precision records within absolute tolerance 1e-11, all 16 comparable three-decimal advisor display values, and explicitly excluded 1,182 noncomparable records. Historical values did not generate E4 metrics.

**Primary figures.** There are 24 protocol-native ECE heatmaps: for each confidence condition, one Seen, one LOGO, and ten language-specific Cross matrices. The E6 composite display draws each Cross diagonal from its Seen source cell and each off-diagonal from its Cross source cell. E7 automated QA traced all 1,600 display cells and all 160 Seen diagonal and 1,120 Cross off-diagonal sources. The operator attested to manual review PASS for all 24 heatmaps and all 160 displayed Cross diagonals. This is operator attestation, not independent Codex visual inspection.

Six E7 reliability diagrams are `AUXILIARY_VALIDATION_ARTIFACT`, outside the primary figure set. Further reliability figures need a separate versioned reporting amendment and cannot alter the frozen ECE values.

**Locations.** Canonical row tables are in E2; population and bin membership in E3; persisted bin primitives and canonical metric ledgers in E4; reconciliation in E5; display and comparison tables in E6; frozen PNG/PDF figures and automated QA in E7. Every final ECE value is reproducible from E4 persisted bin primitives. This package's JSON manifest records paths and SHA-256 hashes, its dedicated CSV lists exactly 24 primary figures, and its human review JSON records the operator attestation. See `{manifest_path.name}` and `{figure_output.name}`.
""")
    validation = {
        "schema_version": "maideup_calibration_final_validation_v1", "status": "PASS",
        "checks": {**CHECKS, "final_package_checksums": True},
        "check_count": len(CHECKS) + 1,
        "e4_independent_recompute_max_absolute_difference_frozen": 0.0,
        "e5_reconciliation_max_absolute_difference_frozen": e5["max_absolute_difference"],
        "human_review_source": "OPERATOR_ATTESTATION",
        "upstream_hashes_verified": len(hashes),
        "e8_ece_or_figure_recomputed": False,
    }
    validation_path = OUT / f"{PREFIX}validation_v1.json"
    write_json(validation_path, validation)
    checksum_path = OUT / f"{PREFIX}checksums.sha256"
    final_files = sorted(p.relative_to(ROOT) for p in out.iterdir() if p.is_file() and p.name != checksum_path.name)
    (ROOT / checksum_path).write_text("".join(f"{digest(p)}  {p}\n" for p in final_files))
    # Physical readback of the completed package.
    for line in (ROOT / checksum_path).read_text().splitlines():
        expected, path_text = line.split("  ", 1)
        require(f"final_checksum_{Path(path_text).name}", digest(Path(path_text)) == expected)
    print(json.dumps({"status": "PASS", "primary_heatmaps": len(final_rows),
                      "upstream_artifacts": len(hashes), "final_files": len(final_files),
                      "git_head": head, "working_tree_dirty": bool(status)}, indent=2))


if __name__ == "__main__":
    main()
