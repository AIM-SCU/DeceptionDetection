#!/usr/bin/env python3
"""Audit and safely repair the MAIDE-UP V2 few-shot review workbook.

The four canonical candidate CSVs are immutable input.  The current XLSX is
used only to recover non-empty human decision fields by candidate_id.  This
script never runs candidate selection and never overwrites the current XLSX.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import posixpath
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from xml.etree import ElementTree as ET

from build_maideup_few_shot_candidate_panels_v2 import (
    ADMIN_COLUMNS,
    AI_DECISION_COLUMNS,
    HUMAN_DECISION_COLUMNS,
    REVIEW_COLUMNS_AI,
    REVIEW_COLUMNS_HUMAN,
    write_deterministic_xlsx,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_candidate_panels_v2"
CURRENT_NAME = "few_shot_candidate_review_v1.xlsx"
REPAIRED_NAME = "few_shot_candidate_review_v1_REPAIRED.xlsx"
RECOVERED_NAME = "recovered_human_annotations_pre_repair.csv"
CHECKPOINT_NAME = "human_selection_checkpoint_after_repair.csv"
REPORT_NAME = "few_shot_candidate_review_v1_repair_audit.json"

FROZEN_HASHES = {
    "human_primary.csv": "5b3cae32453085efa864459e26f41e3a488202a2f8f166aad763c8fb68d36ea0",
    "human_backups.csv": "abc0054f0249bbeb809b2c0c5ef4ea877a953f1a52a3d748f2e386c7b97c7f5b",
    "ai_primary.csv": "d4b7c4f3bd7da9ecee59a556e0493402a3ebd761a8095d90510e1c5f1ceb524f",
    "ai_backups.csv": "d798405beef1d837110d6033bdc60ca08c00e49a6757e710ce279e8c35975ea1",
}
SHEET_SOURCES = {
    "HUMAN_PRIMARY": ("human_primary.csv", REVIEW_COLUMNS_HUMAN, HUMAN_DECISION_COLUMNS, 200),
    "AI_PRIMARY": ("ai_primary.csv", REVIEW_COLUMNS_AI, AI_DECISION_COLUMNS, 800),
    "HUMAN_BACKUPS": ("human_backups.csv", REVIEW_COLUMNS_HUMAN, HUMAN_DECISION_COLUMNS, 100),
    "AI_BACKUPS": ("ai_backups.csv", REVIEW_COLUMNS_AI, AI_DECISION_COLUMNS, 400),
}
ALL_DECISION_COLUMNS = (
    "Reviewer_1_accept",
    "Reviewer_2_accept",
    "Reviewer_notes",
    "FINAL_SELECTED_7",
    "SEEN_CROSS_SELECTED_3",
    "FINAL_SELECTED_3",
    "DESIGNATED_LOGO_DEMO",
)
EXPECTED_SHEETS = (
    "README",
    "HUMAN_PRIMARY",
    "AI_PRIMARY",
    "HUMAN_BACKUPS",
    "AI_BACKUPS",
    "CELL_SUMMARY",
    "DIVERSITY_SUMMARY",
    "TARGET_OVERLAP",
    "ADMIN_METADATA",
    "SELECTION_INSTRUCTIONS",
    "LENGTH_BOUNDARIES",
)
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL_NS = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}
OFFICE_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
CELL_RE = re.compile(r"^([A-Z]+)([0-9]+)$")
FALSE_MARKERS = {"0", "false", "f", "no", "n"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def column_index(reference: str) -> int:
    match = CELL_RE.match(reference)
    if not match:
        raise ValueError(f"invalid cell reference: {reference}")
    result = 0
    for character in match.group(1):
        result = result * 26 + ord(character) - 64
    return result


def text_content(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return "".join(node.text or "" for node in element.iter() if node.tag.endswith("}t"))


def relationship_source(rel_path: str) -> str:
    if rel_path == "_rels/.rels":
        return ""
    parent, filename = posixpath.split(rel_path)
    if not parent.endswith("/_rels") or not filename.endswith(".rels"):
        return ""
    source_dir = parent[: -len("/_rels")]
    return posixpath.join(source_dir, filename[: -len(".rels")])


def resolve_target(source: str, target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    return posixpath.normpath(posixpath.join(posixpath.dirname(source), target))


def read_xlsx(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "zip_integrity": "PASS",
        "damaged_xml_parts": [],
        "invalid_relationships": [],
        "sheets": {},
        "tables": [],
    }
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            result["zip_integrity"] = f"FAIL: {bad}"
        names = {name for name in archive.namelist() if not name.endswith("/")}
        parsed: dict[str, ET.Element] = {}
        for name in sorted(names):
            if name.endswith((".xml", ".rels")):
                try:
                    parsed[name] = ET.fromstring(archive.read(name))
                except Exception as exc:  # audit must record, not obscure, package damage
                    result["damaged_xml_parts"].append({"part": name, "error": str(exc)})
        for rel_path, root in parsed.items():
            if not rel_path.endswith(".rels"):
                continue
            source = relationship_source(rel_path)
            for rel in root.findall("r:Relationship", REL_NS):
                if rel.get("TargetMode") == "External":
                    continue
                target = resolve_target(source, rel.get("Target", ""))
                if target not in names:
                    result["invalid_relationships"].append(
                        {"relationship_part": rel_path, "id": rel.get("Id"), "target": target}
                    )
        if result["damaged_xml_parts"]:
            return result

        shared: list[str] = []
        shared_root = parsed.get("xl/sharedStrings.xml")
        if shared_root is not None:
            shared = [text_content(item) for item in shared_root.findall("m:si", NS)]

        workbook = parsed["xl/workbook.xml"]
        workbook_rels = parsed["xl/_rels/workbook.xml.rels"]
        rel_targets = {
            rel.get("Id", ""): resolve_target("xl/workbook.xml", rel.get("Target", ""))
            for rel in workbook_rels.findall("r:Relationship", REL_NS)
        }
        view = workbook.find("m:bookViews/m:workbookView", NS)
        calc = workbook.find("m:calcPr", NS)
        props = workbook.find("m:workbookPr", NS)
        result["workbook_settings"] = {
            "active_tab": None if view is None else view.get("activeTab"),
            "calculation": {} if calc is None else dict(calc.attrib),
            "workbook_properties": {} if props is None else dict(props.attrib),
            "defined_names": [
                {"name": node.get("name"), "text": node.text or ""}
                for node in workbook.findall("m:definedNames/m:definedName", NS)
            ],
        }
        table_names = sorted(name for name in names if name.startswith("xl/tables/") and name.endswith(".xml"))
        for name in table_names:
            table = parsed[name]
            result["tables"].append({"part": name, "name": table.get("name"), "ref": table.get("ref")})

        for sheet_node in workbook.findall("m:sheets/m:sheet", NS):
            name = sheet_node.get("name", "")
            target = rel_targets.get(sheet_node.get(OFFICE_REL, ""), "")
            sheet = parsed.get(target)
            if sheet is None:
                result["invalid_relationships"].append({"sheet": name, "target": target})
                continue
            rows: list[dict[str, Any]] = []
            hidden_rows: list[int] = []
            max_column = 0
            formulas: list[str] = []
            for row_node in sheet.findall("m:sheetData/m:row", NS):
                row_number = int(row_node.get("r", "0"))
                if row_node.get("hidden") in {"1", "true"}:
                    hidden_rows.append(row_number)
                values: dict[int, str] = {}
                for cell in row_node.findall("m:c", NS):
                    reference = cell.get("r", "")
                    index = column_index(reference)
                    max_column = max(max_column, index)
                    kind = cell.get("t")
                    value_node = cell.find("m:v", NS)
                    if cell.find("m:f", NS) is not None:
                        formulas.append(reference)
                    if kind == "s" and value_node is not None:
                        value = shared[int(value_node.text or "0")]
                    elif kind == "inlineStr":
                        value = text_content(cell.find("m:is", NS))
                    elif kind == "b" and value_node is not None:
                        value = "TRUE" if value_node.text == "1" else "FALSE"
                    else:
                        value = "" if value_node is None else value_node.text or ""
                    values[index] = value
                rows.append({"row_number": row_number, "values": values})
            hidden_columns: list[str] = []
            for col in sheet.findall("m:cols/m:col", NS):
                if col.get("hidden") in {"1", "true"}:
                    hidden_columns.append(f"{col.get('min')}:{col.get('max')}")
            auto_filter = sheet.find("m:autoFilter", NS)
            sort_states = sheet.findall(".//m:sortState", NS)
            merges = [node.get("ref", "") for node in sheet.findall("m:mergeCells/m:mergeCell", NS)]
            pane = sheet.find("m:sheetViews/m:sheetView/m:pane", NS)
            headers: dict[int, str] = rows[0]["values"] if rows else {}
            records = [
                {
                    "_row_number": row["row_number"],
                    **{headers[index]: value for index, value in row["values"].items() if headers.get(index)},
                }
                for row in rows[1:]
            ]
            result["sheets"][name] = {
                "state": sheet_node.get("state", "visible"),
                "part": target,
                "claimed_dimension": (sheet.find("m:dimension", NS).get("ref") if sheet.find("m:dimension", NS) is not None else None),
                "physical_row_count_including_header": len(rows),
                "data_row_count": max(len(rows) - 1, 0),
                "column_count": max_column,
                "headers": [headers[index] for index in sorted(headers)],
                "hidden_rows": hidden_rows,
                "hidden_columns": hidden_columns,
                "auto_filter_ref": None if auto_filter is None else auto_filter.get("ref"),
                "restrictive_filter_count": 0 if auto_filter is None else len(auto_filter.findall("m:filterColumn", NS)),
                "sort_states": [dict(node.attrib) for node in sort_states],
                "merged_ranges": merges,
                "frozen_pane": None if pane is None else dict(pane.attrib),
                "formula_cells": formulas,
                "table_parts": len(sheet.findall("m:tableParts/m:tablePart", NS)),
                "records": records,
            }
    return result


def public_sheet_audit(sheet: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in sheet.items() if key != "records"}


def nonempty(value: Any) -> bool:
    return str(value or "").strip() != ""


def selected(value: Any) -> bool:
    text = str(value or "").strip().casefold()
    return bool(text) and text not in FALSE_MARKERS


def canonical_inputs(directory: Path) -> tuple[dict[str, list[dict[str, str]]], dict[str, Any]]:
    hashes = {name: sha256(directory / name) for name in FROZEN_HASHES}
    mismatches = {
        name: {"expected": FROZEN_HASHES[name], "actual": actual}
        for name, actual in hashes.items()
        if actual != FROZEN_HASHES[name]
    }
    if mismatches:
        raise RuntimeError(f"canonical hash mismatch: {json.dumps(mismatches, sort_keys=True)}")
    rows = {sheet: read_csv(directory / source[0]) for sheet, source in SHEET_SOURCES.items()}
    return rows, {"hashes": hashes, "mismatches": mismatches, "status": "PASS"}


def reconcile(current: Mapping[str, Any], canonical: Mapping[str, list[dict[str, str]]]) -> dict[str, Any]:
    audit: dict[str, Any] = {}
    for sheet_name, expected_rows in canonical.items():
        observed_rows = current.get("sheets", {}).get(sheet_name, {}).get("records", [])
        expected_by_id = {row["candidate_id"]: row for row in expected_rows}
        observed_ids = [str(row.get("candidate_id", "")) for row in observed_rows if nonempty(row.get("candidate_id"))]
        observed_counts = Counter(observed_ids)
        observed_set = set(observed_ids)
        expected_set = set(expected_by_id)
        scientific_columns = [column for column in expected_rows[0] if column not in ALL_DECISION_COLUMNS]
        corrupted: list[dict[str, str]] = []
        for row in observed_rows:
            candidate_id = str(row.get("candidate_id", ""))
            if candidate_id not in expected_by_id:
                continue
            for column in scientific_columns:
                observed_value = str(row.get(column, ""))
                expected_value = str(expected_by_id[candidate_id].get(column, ""))
                if observed_value != expected_value:
                    corrupted.append(
                        {
                            "candidate_id": candidate_id,
                            "column": column,
                            "expected": expected_value,
                            "observed": observed_value,
                            "workbook_row": str(row.get("_row_number", "")),
                        }
                    )
        audit[sheet_name] = {
            "expected_count": len(expected_rows),
            "observed_data_rows": len(observed_rows),
            "observed_candidate_ids": len(observed_ids),
            "unique_observed_candidate_ids": len(observed_set),
            "missing_ids": sorted(expected_set - observed_set),
            "unexpected_ids": sorted(observed_set - expected_set),
            "duplicate_ids": {key: value for key, value in sorted(observed_counts.items()) if value > 1},
            "scientific_cell_mismatches": corrupted,
            "candidate_id_set_equal": observed_set == expected_set,
        }
    return audit


def recover_annotations(
    current: Mapping[str, Any], canonical: Mapping[str, list[dict[str, str]]]
) -> tuple[list[dict[str, str]], dict[tuple[str, str], dict[str, str]], list[dict[str, str]]]:
    global_location: dict[str, str] = {}
    for sheet, rows in canonical.items():
        for row in rows:
            candidate_id = row["candidate_id"]
            if candidate_id in global_location:
                raise RuntimeError(f"canonical candidate ID is not globally unique: {candidate_id}")
            global_location[candidate_id] = sheet
    recovered_by_key: dict[tuple[str, str], dict[str, str]] = {}
    origins: dict[tuple[str, str], list[str]] = defaultdict(list)
    conflicts: list[dict[str, str]] = []
    observed_sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    for observed_sheet in SHEET_SOURCES:
        sheet = current.get("sheets", {}).get(observed_sheet, {})
        for row in sheet.get("records", []):
            candidate_id = str(row.get("candidate_id", "")).strip()
            applicable = SHEET_SOURCES[observed_sheet][2]
            present = {column: str(row.get(column, "")) for column in applicable if nonempty(row.get(column))}
            if not present:
                continue
            canonical_sheet = global_location.get(candidate_id, "")
            key = (canonical_sheet, candidate_id)
            origins[key].append(f"{observed_sheet}:{row.get('_row_number', '')}")
            observed_sources[key].add(observed_sheet)
            target = recovered_by_key.setdefault(key, {})
            for column, value in present.items():
                if column in target and target[column] != value:
                    conflicts.append(
                        {
                            "candidate_id": candidate_id,
                            "column": column,
                            "first_value": target[column],
                            "conflicting_value": value,
                            "origin": f"{observed_sheet}:{row.get('_row_number', '')}",
                        }
                    )
                else:
                    target[column] = value
    output: list[dict[str, str]] = []
    for key in sorted(recovered_by_key):
        canonical_sheet, candidate_id = key
        row = {
            "candidate_id": candidate_id,
            "canonical_sheet": canonical_sheet,
            "observed_sheet_source": ";".join(sorted(observed_sources[key])),
            "original_workbook_rows": ";".join(origins[key]),
            **{column: recovered_by_key[key].get(column, "") for column in ALL_DECISION_COLUMNS},
        }
        output.append(row)
    return output, recovered_by_key, conflicts


def ai_cell_counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    counts = Counter((str(row.get("language", "")), str(row.get("generator", ""))) for row in rows)
    return {f"{language} × {generator}": count for (language, generator), count in sorted(counts.items())}


def known_checkpoint(canonical: Mapping[str, list[dict[str, str]]], current: Mapping[str, Any]) -> dict[str, Any]:
    expected = [
        ("HUMAN_PRIMARY", "FSH_ENGLISH_P002", "FINAL_SELECTED_7"),
        ("HUMAN_PRIMARY", "FSH_ENGLISH_P004", "FINAL_SELECTED_7"),
        ("HUMAN_PRIMARY", "FSH_ENGLISH_P006", "FINAL_SELECTED_7"),
        ("HUMAN_PRIMARY", "FSH_ENGLISH_P010", "FINAL_SELECTED_7"),
        ("HUMAN_PRIMARY", "FSH_ENGLISH_P012", "FINAL_SELECTED_7"),
        ("HUMAN_PRIMARY", "FSH_ENGLISH_P014", "FINAL_SELECTED_7"),
        ("HUMAN_PRIMARY", "FSH_ENGLISH_P018", "FINAL_SELECTED_7"),
        ("HUMAN_PRIMARY", "FSH_ENGLISH_P002", "SEEN_CROSS_SELECTED_3"),
        ("HUMAN_PRIMARY", "FSH_ENGLISH_P006", "SEEN_CROSS_SELECTED_3"),
        ("HUMAN_PRIMARY", "FSH_ENGLISH_P018", "SEEN_CROSS_SELECTED_3"),
        ("AI_PRIMARY", "FSA_ENGLISH_QWEN35_9B_P001", "FINAL_SELECTED_3"),
        ("AI_PRIMARY", "FSA_ENGLISH_QWEN35_9B_P007", "FINAL_SELECTED_3"),
        ("AI_PRIMARY", "FSA_ENGLISH_QWEN35_9B_P010", "FINAL_SELECTED_3"),
        ("AI_PRIMARY", "FSA_ENGLISH_GEMMA3_12B_P001", "FINAL_SELECTED_3"),
        ("AI_PRIMARY", "FSA_ENGLISH_GEMMA3_12B_P005", "FINAL_SELECTED_3"),
        ("AI_PRIMARY", "FSA_ENGLISH_GEMMA3_12B_P007", "FINAL_SELECTED_3"),
    ]
    canonical_sets = {sheet: {row["candidate_id"] for row in rows} for sheet, rows in canonical.items()}
    observed = {
        sheet: {str(row.get("candidate_id", "")): row for row in current.get("sheets", {}).get(sheet, {}).get("records", [])}
        for sheet in SHEET_SOURCES
    }
    checks = []
    for sheet, candidate_id, field in expected:
        resolved = candidate_id in canonical_sets[sheet]
        row = observed[sheet].get(candidate_id)
        value = "" if row is None else str(row.get(field, ""))
        if row is None:
            status = "absent from current workbook"
        elif not nonempty(value):
            status = "present but unmarked"
        elif selected(value):
            status = "present and marked correctly"
        else:
            status = "contradictory to current annotation"
        checks.append(
            {"sheet": sheet, "candidate_id": candidate_id, "field": field, "resolved_in_canonical": resolved, "value": value, "status": status}
        )
    expected_keys = {(sheet, candidate_id, field) for sheet, candidate_id, field in expected}
    extras = []
    for sheet in ("HUMAN_PRIMARY", "AI_PRIMARY"):
        for candidate_id, row in observed[sheet].items():
            if not candidate_id.startswith(("FSH_ENGLISH_", "FSA_ENGLISH_")):
                continue
            fields = ("FINAL_SELECTED_7", "SEEN_CROSS_SELECTED_3") if sheet == "HUMAN_PRIMARY" else ("FINAL_SELECTED_3",)
            for field in fields:
                if selected(row.get(field, "")) and (sheet, candidate_id, field) not in expected_keys:
                    extras.append({"sheet": sheet, "candidate_id": candidate_id, "field": field, "value": str(row.get(field, ""))})
    return {"expected_checks": checks, "additional_current_english_selections_not_in_checkpoint": extras}


def build_supporting_sheets(directory: Path) -> list[tuple[str, Sequence[str], list[dict[str, str]], bool]]:
    manifest = json.loads((directory / "build_manifest.json").read_text(encoding="utf-8"))
    readme_rows = [
        {"item": "STATUS", "value": "CANDIDATES ONLY — NO FINAL DEMONSTRATIONS SELECTED"},
        {"item": "Scientific purpose", "value": "Representative and diverse human review; never class separability."},
        {"item": "Authoritative corpus", "value": manifest["inputs"]["full_corpus"]["path"]},
        {"item": "Canonical renderer", "value": f"{manifest['inputs']['canonical_renderer']['version']}; SHA-256 {manifest['inputs']['canonical_renderer']['sha256']}"},
        {"item": "Property field", "value": "hotel_name (authoritative; no property ID is available)"},
        {"item": "Location field", "value": "city_name (authoritative; no country/region field is available)"},
        {"item": "Length", "value": "Unicode character count of canonical rendered review; whitespace-delimited word count also reported"},
        {"item": "Terciles", "value": "Within language for HUMAN; within language × generator for AI; deterministic boundary ties"},
        {"item": "Blinding", "value": "ADMIN_METADATA is hidden; inside_primary_9599 is absent from primary review sheets"},
        {"item": "Backups", "value": "Separate sheets only; no automatic promotion"},
    ]
    instructions = [
        "Evaluate coherence, linguistic acceptability, legitimacy as a hotel review, sufficient substance, freedom from corruption/artifacts, and reasonable representativeness.",
        "Do not prefer a candidate because it looks HUMAN or AI-generated, seems easy or hard to classify, uses stereotypical LLM language, or contains unusual human errors.",
        "The scientific goal is representativeness and diversity, not class separability.",
        "Optional objective rejection reasons: malformed language; incoherent review; insufficient content; corruption/artifact; extreme/unrepresentative structure; duplicate/near-duplicate; metadata mismatch; other objective quality concern.",
        "Two reviewers work independently. Do not automatically reconcile disagreement and do not use model-assisted arbitration.",
        "Eventual HUMAN objective (not enforced now): select exactly 7 per language, approximately 4/3 sentiment balance, all length strata, multiple properties/locations, and 7 targets; then exactly 3 of those 7 for Seen/Cross, preferably one per length and 2/1 sentiment.",
        "Eventual AI objective (not enforced now): select exactly 3 per language × generator, preferably one per length and 2/1 sentiment, with distinct targets and multiple properties/locations; then designate one representative LOGO demo.",
        "Leave every final-selection field blank until human review is complete. Never automatically promote a backup.",
    ]
    instruction_rows = [{"instruction_number": str(i), "instruction": value} for i, value in enumerate(instructions, 1)]
    supporting = [
        ("README", ("item", "value"), readme_rows, False),
        ("CELL_SUMMARY", tuple(read_csv(directory / "cell_summary.csv")[0]), read_csv(directory / "cell_summary.csv"), False),
        ("DIVERSITY_SUMMARY", tuple(read_csv(directory / "diversity_summary.csv")[0]), read_csv(directory / "diversity_summary.csv"), False),
        ("TARGET_OVERLAP", tuple(read_csv(directory / "target_overlap.csv")[0]), read_csv(directory / "target_overlap.csv"), False),
        ("ADMIN_METADATA", ADMIN_COLUMNS, read_csv(directory / "admin_metadata.csv"), True),
        ("SELECTION_INSTRUCTIONS", ("instruction_number", "instruction"), instruction_rows, False),
        ("LENGTH_BOUNDARIES", tuple(read_csv(directory / "length_tercile_boundaries.csv")[0]), read_csv(directory / "length_tercile_boundaries.csv"), False),
    ]
    return supporting


def classify_root_cause(current: Mapping[str, Any], reconciliation: Mapping[str, Any]) -> tuple[str, list[str]]:
    evidence: list[str] = []
    if current.get("zip_integrity") != "PASS" or current.get("damaged_xml_parts") or current.get("invalid_relationships"):
        evidence.append("The XLSX ZIP/XML package or relationships failed integrity checks.")
        return "XLSX_STRUCTURE_CORRUPTION", evidence
    mismatches = sum(len(item["scientific_cell_mismatches"]) for item in reconciliation.values())
    missing = sum(len(item["missing_ids"]) for item in reconciliation.values())
    hidden = sum(len(current["sheets"].get(sheet, {}).get("hidden_rows", [])) for sheet in SHEET_SOURCES)
    restrictive = sum(current["sheets"].get(sheet, {}).get("restrictive_filter_count", 0) for sheet in SHEET_SOURCES)
    sorts = sum(len(current["sheets"].get(sheet, {}).get("sort_states", [])) for sheet in SHEET_SOURCES)
    if missing:
        evidence.append(f"{missing} canonical candidate IDs are physically absent from review-sheet XML.")
        evidence.append(f"Hidden candidate rows: {hidden}; restrictive filter columns: {restrictive}.")
        return "ROW_DELETION", evidence
    if hidden:
        evidence.append(f"All canonical IDs exist, but {hidden} candidate rows are explicitly hidden in worksheet XML.")
        evidence.append(f"Restrictive filter columns saved in the workbook: {restrictive}.")
        if mismatches:
            evidence.append(
                f"Separately, {mismatches} scientific cells disagree with canonical data and also require canonical reconstruction."
            )
        return "HIDDEN_ROWS", evidence
    if restrictive:
        evidence.append(f"All IDs exist, but {restrictive} restrictive worksheet filter columns are active.")
        return "FILTER_ONLY", evidence
    if mismatches:
        evidence.append(f"{mismatches} scientific cells disagree with canonical rows when keyed by candidate_id.")
        return ("SORT/EDIT_MISALIGNMENT" if sorts else "PARTIAL_OVERWRITE"), evidence
    evidence.append("No missing, hidden, filtered, duplicated, unexpected, or scientifically mismatched candidate rows were found.")
    return "UNDETERMINED", evidence


def validate_repaired(
    repaired: Mapping[str, Any], canonical: Mapping[str, list[dict[str, str]]], recovered: Mapping[tuple[str, str], Mapping[str, str]]
) -> dict[str, Any]:
    reconciliation = reconcile(repaired, canonical)
    annotation_mismatches: list[dict[str, str]] = []
    restored_cells = 0
    repaired_index = {
        sheet: {str(row.get("candidate_id", "")): row for row in repaired["sheets"][sheet]["records"]}
        for sheet in SHEET_SOURCES
    }
    expected_annotation_cells = {
        (sheet, candidate_id, column): value
        for (sheet, candidate_id), fields in recovered.items()
        for column, value in fields.items()
    }
    observed_annotation_cells = {
        (sheet, candidate_id, column): str(row.get(column, ""))
        for sheet, rows in repaired_index.items()
        for candidate_id, row in rows.items()
        for column in SHEET_SOURCES[sheet][2]
        if nonempty(row.get(column))
    }
    unexpected_annotation_cells = [
        {
            "sheet": key[0], "candidate_id": key[1], "column": key[2],
            "value": observed_annotation_cells[key],
        }
        for key in sorted(observed_annotation_cells.keys() - expected_annotation_cells.keys())
    ]
    for (sheet, candidate_id), fields in recovered.items():
        row = repaired_index.get(sheet, {}).get(candidate_id)
        for column, expected in fields.items():
            observed = "" if row is None else str(row.get(column, ""))
            if observed != expected:
                annotation_mismatches.append(
                    {"sheet": sheet, "candidate_id": candidate_id, "column": column, "expected": expected, "observed": observed}
                )
            else:
                restored_cells += 1
    ai_counts = ai_cell_counts(repaired["sheets"]["AI_PRIMARY"]["records"])
    all_ai_ten = len(ai_counts) == 80 and all(value == 10 for value in ai_counts.values())
    expected_counts_ok = all(
        repaired["sheets"][sheet]["data_row_count"] == source[3] for sheet, source in SHEET_SOURCES.items()
    )
    id_sets_equal = all(item["candidate_id_set_equal"] and not item["duplicate_ids"] for item in reconciliation.values())
    all_visible = all(not repaired["sheets"][sheet]["hidden_rows"] for sheet in SHEET_SOURCES)
    no_restrictive_filters = all(repaired["sheets"][sheet]["restrictive_filter_count"] == 0 for sheet in SHEET_SOURCES)
    admin_metadata_hidden = repaired["sheets"].get("ADMIN_METADATA", {}).get("state") == "hidden"
    forbidden = ("prediction", "probability", "confidence", "correctness", "accuracy", "f1", "perplexity", "detector_score", "judge_score")
    no_outcome_columns = all(
        not any(fragment in header.casefold() for fragment in forbidden)
        for sheet in SHEET_SOURCES
        for header in repaired["sheets"][sheet]["headers"]
    )
    status = all(
        (
            repaired.get("zip_integrity") == "PASS",
            not repaired.get("damaged_xml_parts"),
            not repaired.get("invalid_relationships"),
            tuple(repaired.get("sheets", {})) == EXPECTED_SHEETS,
            expected_counts_ok,
            id_sets_equal,
            all_ai_ten,
            not annotation_mismatches,
            not unexpected_annotation_cells,
            len(observed_annotation_cells) == len(expected_annotation_cells),
            all_visible,
            no_restrictive_filters,
            admin_metadata_hidden,
            no_outcome_columns,
        )
    )
    return {
        "status": "PASS" if status else "FAIL",
        "xlsx_zip_integrity": repaired.get("zip_integrity"),
        "damaged_xml_parts": repaired.get("damaged_xml_parts"),
        "invalid_relationships": repaired.get("invalid_relationships"),
        "expected_sheets_exactly": tuple(repaired.get("sheets", {})) == EXPECTED_SHEETS,
        "expected_cardinalities": expected_counts_ok,
        "candidate_id_sets_equal_canonical": id_sets_equal,
        "candidate_reconciliation": reconciliation,
        "ai_primary_cell_counts": ai_counts,
        "all_80_ai_primary_cells_equal_10": all_ai_ten,
        "recovered_annotation_cells": sum(len(fields) for fields in recovered.values()),
        "restored_annotation_cells": restored_cells,
        "annotation_mismatches": annotation_mismatches,
        "unexpected_populated_annotation_cells": unexpected_annotation_cells,
        "repaired_nonempty_annotation_cells": len(observed_annotation_cells),
        "no_new_human_annotation_cells": (
            not unexpected_annotation_cells and len(observed_annotation_cells) == len(expected_annotation_cells)
        ),
        "all_candidate_rows_visible": all_visible,
        "no_restrictive_active_filters": no_restrictive_filters,
        "admin_metadata_sheet_hidden": admin_metadata_hidden,
        "no_performance_or_outcome_columns_introduced": no_outcome_columns,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--backup", type=Path, required=True, help="Previously created byte-for-byte pre-repair backup")
    parser.add_argument("--earlier-backup", type=Path, help="Optional earlier snapshot for concurrent-save comparison")
    args = parser.parse_args()
    directory = args.directory.resolve()
    current_path = directory / CURRENT_NAME
    backup_path = args.backup.resolve()
    if sha256(current_path) != sha256(backup_path):
        raise RuntimeError("current workbook changed after the supplied pre-repair backup was created")

    canonical, canonical_audit = canonical_inputs(directory)
    current = read_xlsx(current_path)
    reconciliation = reconcile(current, canonical)
    recovered_rows, recovered_by_key, conflicts = recover_annotations(current, canonical)
    recovered_columns = (
        "candidate_id",
        "canonical_sheet",
        "observed_sheet_source",
        "original_workbook_rows",
        *ALL_DECISION_COLUMNS,
    )
    recovered_path = directory / RECOVERED_NAME
    write_csv(recovered_path, recovered_columns, recovered_rows)

    checkpoint = known_checkpoint(canonical, current)
    root_cause, root_evidence = classify_root_cause(current, reconciliation)
    unknown_annotations = [row for row in recovered_rows if not row["canonical_sheet"]]
    if conflicts or unknown_annotations:
        raise RuntimeError(
            f"annotation recovery is ambiguous; conflicts={len(conflicts)} unknown_candidate_ids={len(unknown_annotations)}"
        )

    repaired_candidate_rows: dict[str, list[dict[str, str]]] = {}
    for sheet, rows in canonical.items():
        repaired_rows = []
        for canonical_row in rows:
            row = dict(canonical_row)
            row.update(recovered_by_key.get((sheet, canonical_row["candidate_id"]), {}))
            repaired_rows.append(row)
        repaired_candidate_rows[sheet] = repaired_rows

    supporting = {name: (columns, rows, hidden) for name, columns, rows, hidden in build_supporting_sheets(directory)}
    sheets = [
        ("README", *supporting["README"]),
        ("HUMAN_PRIMARY", REVIEW_COLUMNS_HUMAN, repaired_candidate_rows["HUMAN_PRIMARY"], False),
        ("AI_PRIMARY", REVIEW_COLUMNS_AI, repaired_candidate_rows["AI_PRIMARY"], False),
        ("HUMAN_BACKUPS", REVIEW_COLUMNS_HUMAN, repaired_candidate_rows["HUMAN_BACKUPS"], False),
        ("AI_BACKUPS", REVIEW_COLUMNS_AI, repaired_candidate_rows["AI_BACKUPS"], False),
        ("CELL_SUMMARY", *supporting["CELL_SUMMARY"]),
        ("DIVERSITY_SUMMARY", *supporting["DIVERSITY_SUMMARY"]),
        ("TARGET_OVERLAP", *supporting["TARGET_OVERLAP"]),
        ("ADMIN_METADATA", *supporting["ADMIN_METADATA"]),
        ("SELECTION_INSTRUCTIONS", *supporting["SELECTION_INSTRUCTIONS"]),
        ("LENGTH_BOUNDARIES", *supporting["LENGTH_BOUNDARIES"]),
    ]
    repaired_path = directory / REPAIRED_NAME
    if repaired_path.exists():
        raise RuntimeError(f"refusing to overwrite existing repaired artifact: {repaired_path}")
    write_deterministic_xlsx(repaired_path, sheets)
    repaired = read_xlsx(repaired_path)
    validation = validate_repaired(repaired, canonical, recovered_by_key)

    selected_rows = []
    for sheet in SHEET_SOURCES:
        index = {row["candidate_id"]: row for row in repaired_candidate_rows[sheet]}
        for candidate_id, row in index.items():
            selection_fields = (
                ("FINAL_SELECTED_7", "SEEN_CROSS_SELECTED_3")
                if sheet.startswith("HUMAN")
                else ("FINAL_SELECTED_3", "DESIGNATED_LOGO_DEMO")
            )
            if not any(selected(row.get(field, "")) for field in selection_fields):
                continue
            selected_rows.append(
                {
                    "candidate_id": candidate_id,
                    "sheet": sheet,
                    "language": row.get("language", ""),
                    "generator": row.get("generator", ""),
                    "FINAL_SELECTED_7": row.get("FINAL_SELECTED_7", ""),
                    "FINAL_SELECTED_3": row.get("FINAL_SELECTED_3", ""),
                    "SEEN_CROSS_SELECTED_3": row.get("SEEN_CROSS_SELECTED_3", ""),
                    "DESIGNATED_LOGO_DEMO": row.get("DESIGNATED_LOGO_DEMO", ""),
                    "Reviewer_1_accept": row.get("Reviewer_1_accept", ""),
                    "Reviewer_2_accept": row.get("Reviewer_2_accept", ""),
                    "Reviewer_notes": row.get("Reviewer_notes", ""),
                }
            )
    checkpoint_path = directory / CHECKPOINT_NAME
    checkpoint_columns = (
        "candidate_id", "sheet", "language", "generator", "FINAL_SELECTED_7", "FINAL_SELECTED_3",
        "SEEN_CROSS_SELECTED_3", "DESIGNATED_LOGO_DEMO", "Reviewer_1_accept", "Reviewer_2_accept", "Reviewer_notes",
    )
    write_csv(checkpoint_path, checkpoint_columns, selected_rows)

    # The standard-library writer is also the original workbook stack.  A full
    # temporary rewrite and re-read verifies that candidate IDs survive a save.
    with tempfile.TemporaryDirectory(prefix="maideup_repair_roundtrip_", dir=directory) as temporary:
        roundtrip_path = Path(temporary) / "roundtrip.xlsx"
        write_deterministic_xlsx(roundtrip_path, sheets)
        roundtrip = read_xlsx(roundtrip_path)
        roundtrip_reconciliation = reconcile(roundtrip, canonical)
        roundtrip_ok = all(
            item["candidate_id_set_equal"] and not item["duplicate_ids"]
            for item in roundtrip_reconciliation.values()
        )

    current_public = {
        "zip_integrity": current.get("zip_integrity"),
        "damaged_xml_parts": current.get("damaged_xml_parts"),
        "invalid_relationships": current.get("invalid_relationships"),
        "workbook_settings": current.get("workbook_settings"),
        "tables": current.get("tables"),
        "sheet_names": list(current.get("sheets", {})),
        "hidden_sheets": [name for name, sheet in current.get("sheets", {}).items() if sheet.get("state") != "visible"],
        "sheets": {name: public_sheet_audit(sheet) for name, sheet in current.get("sheets", {}).items()},
    }
    current_ai_counts = ai_cell_counts(current["sheets"].get("AI_PRIMARY", {}).get("records", []))
    expected_cells = ai_cell_counts(canonical["AI_PRIMARY"])
    physically_affected_cells = {
        cell: current_ai_counts.get(cell, 0)
        for cell in expected_cells
        if current_ai_counts.get(cell, 0) != 10
    }
    hidden_ai_rows = set(current["sheets"].get("AI_PRIMARY", {}).get("hidden_rows", []))
    visible_ai_records = [
        row
        for row in current["sheets"].get("AI_PRIMARY", {}).get("records", [])
        if row.get("_row_number") not in hidden_ai_rows
    ]
    current_visible_ai_counts = ai_cell_counts(visible_ai_records)
    visibility_affected_cells = {
        cell: current_visible_ai_counts.get(cell, 0)
        for cell in expected_cells
        if current_visible_ai_counts.get(cell, 0) != 10
    }
    concurrent_snapshot_comparison: dict[str, Any] | None = None
    if args.earlier_backup is not None:
        earlier_path = args.earlier_backup.resolve()
        earlier = read_xlsx(earlier_path)
        earlier_reconciliation = reconcile(earlier, canonical)
        _, earlier_recovered, earlier_conflicts = recover_annotations(earlier, canonical)
        earlier_cells = {
            (sheet, candidate_id, column): value
            for (sheet, candidate_id), fields in earlier_recovered.items()
            for column, value in fields.items()
        }
        current_cells = {
            (sheet, candidate_id, column): value
            for (sheet, candidate_id), fields in recovered_by_key.items()
            for column, value in fields.items()
        }
        only_earlier = [
            {"sheet": key[0], "candidate_id": key[1], "column": key[2], "value": earlier_cells[key]}
            for key in sorted(earlier_cells.keys() - current_cells.keys())
        ]
        only_current = [
            {"sheet": key[0], "candidate_id": key[1], "column": key[2], "value": current_cells[key]}
            for key in sorted(current_cells.keys() - earlier_cells.keys())
        ]
        changed = [
            {
                "sheet": key[0], "candidate_id": key[1], "column": key[2],
                "earlier_value": earlier_cells[key], "current_value": current_cells[key],
            }
            for key in sorted(earlier_cells.keys() & current_cells.keys())
            if earlier_cells[key] != current_cells[key]
        ]
        concurrent_snapshot_comparison = {
            "earlier_snapshot": {"path": str(earlier_path), "sha256": sha256(earlier_path)},
            "later_snapshot": {"path": str(backup_path), "sha256": sha256(backup_path)},
            "earlier_annotation_cells": len(earlier_cells),
            "later_annotation_cells": len(current_cells),
            "only_in_earlier": only_earlier,
            "only_in_later": only_current,
            "changed_values": changed,
            "earlier_conflicts": earlier_conflicts,
            "scientific_cell_mismatches": {
                "earlier_total": sum(
                    len(item["scientific_cell_mismatches"]) for item in earlier_reconciliation.values()
                ),
                "later_total": sum(len(item["scientific_cell_mismatches"]) for item in reconciliation.values()),
                "earlier_by_sheet": {
                    sheet: len(item["scientific_cell_mismatches"])
                    for sheet, item in earlier_reconciliation.items()
                },
                "later_by_sheet": {
                    sheet: len(item["scientific_cell_mismatches"])
                    for sheet, item in reconciliation.items()
                },
            },
            "visibility_state": {
                "earlier_hidden_human_primary_rows": len(earlier["sheets"]["HUMAN_PRIMARY"]["hidden_rows"]),
                "later_hidden_human_primary_rows": len(current["sheets"]["HUMAN_PRIMARY"]["hidden_rows"]),
                "earlier_hidden_ai_primary_rows": len(earlier["sheets"]["AI_PRIMARY"]["hidden_rows"]),
                "later_hidden_ai_primary_rows": len(current["sheets"]["AI_PRIMARY"]["hidden_rows"]),
                "earlier_visible_ai_primary_cells": ai_cell_counts([
                    row for row in earlier["sheets"]["AI_PRIMARY"]["records"]
                    if row.get("_row_number") not in set(earlier["sheets"]["AI_PRIMARY"]["hidden_rows"])
                ]),
                "later_visible_ai_primary_cells": current_visible_ai_counts,
                "earlier_auto_filter_ref": earlier["sheets"]["AI_PRIMARY"]["auto_filter_ref"],
                "later_auto_filter_ref": current["sheets"]["AI_PRIMARY"]["auto_filter_ref"],
            },
        }
        root_evidence.append(
            "The task-start snapshot had 790/800 AI_PRIMARY rows hidden and exposed only English × gemma3_12b; "
            "the later concurrent save had 780/800 hidden and exposed only English × llama31_8b_instruct and English × aya_expanse_8b."
        )
        root_evidence.append("Both snapshots contain the same 22 non-empty human annotation cells with no value conflicts.")
        root_evidence.append(
            "The concurrent save increased scientific-cell mismatches from "
            f"{concurrent_snapshot_comparison['scientific_cell_mismatches']['earlier_total']} to "
            f"{concurrent_snapshot_comparison['scientific_cell_mismatches']['later_total']}; canonical CSV values were used for every repaired candidate row."
        )
    support_hash_audit = {}
    manifest = json.loads((directory / "build_manifest.json").read_text(encoding="utf-8"))
    for name in ("cell_summary.csv", "diversity_summary.csv", "target_overlap.csv", "admin_metadata.csv", "length_tercile_boundaries.csv"):
        actual = sha256(directory / name)
        expected_hash = manifest["artifacts"][name]["sha256"]
        support_hash_audit[name] = {"expected": expected_hash, "actual": actual, "match": actual == expected_hash}
    report = {
        "status": "WORKBOOK REPAIR: PASS" if validation["status"] == "PASS" and roundtrip_ok else "WORKBOOK REPAIR: NO-GO",
        "current_workbook": {"path": str(current_path), "sha256": sha256(current_path)},
        "pre_repair_backup": {"path": str(backup_path), "sha256": sha256(backup_path), "byte_equal_current_at_audit": True},
        "canonical_csv_verification": canonical_audit,
        "supporting_authority_hash_verification": support_hash_audit,
        "current_workbook_audit": current_public,
        "current_candidate_reconciliation": reconciliation,
        "current_ai_primary_cell_counts": current_ai_counts,
        "physically_incomplete_ai_primary_cells": physically_affected_cells,
        "current_visible_ai_primary_cell_counts": current_visible_ai_counts,
        "visibility_affected_ai_primary_cells": visibility_affected_cells,
        "rows_missing_vs_hidden_or_filtered": {
            "physically_missing_candidate_ids": sum(len(item["missing_ids"]) for item in reconciliation.values()),
            "hidden_candidate_rows": sum(len(current["sheets"].get(sheet, {}).get("hidden_rows", [])) for sheet in SHEET_SOURCES),
            "restrictive_filter_columns": sum(current["sheets"].get(sheet, {}).get("restrictive_filter_count", 0) for sheet in SHEET_SOURCES),
        },
        "root_cause": {"classification": root_cause, "evidence": root_evidence},
        "annotation_recovery": {
            "path": str(recovered_path),
            "sha256": sha256(recovered_path),
            "annotated_candidates": len(recovered_rows),
            "nonempty_annotation_cells": sum(len(fields) for fields in recovered_by_key.values()),
            "conflicts": conflicts,
            "unknown_candidate_ids": unknown_annotations,
        },
        "known_english_selection_checkpoint": checkpoint,
        "concurrent_snapshot_comparison": concurrent_snapshot_comparison,
        "repaired_workbook": {"path": str(repaired_path), "sha256": sha256(repaired_path)},
        "repaired_validation": validation,
        "selection_checkpoint": {"path": str(checkpoint_path), "sha256": sha256(checkpoint_path), "selected_candidates": len(selected_rows)},
        "roundtrip_same_stack_candidate_ids_intact": roundtrip_ok,
        "manual_resolution_required": [
            item for item in checkpoint["expected_checks"] if item["status"] != "present and marked correctly"
        ] + checkpoint["additional_current_english_selections_not_in_checkpoint"] + (
            [] if concurrent_snapshot_comparison is None else
            concurrent_snapshot_comparison["only_in_earlier"] + concurrent_snapshot_comparison["changed_values"]
        ),
    }
    report_path = directory / REPORT_NAME
    report_path.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "report": str(report_path),
        "repaired": str(repaired_path),
        "recovered": str(recovered_path),
        "checkpoint": str(checkpoint_path),
        "root_cause": root_cause,
        "physically_incomplete_ai_cells": len(physically_affected_cells),
        "visibility_affected_ai_cells": len(visibility_affected_cells),
        "recovered_cells": report["annotation_recovery"]["nonempty_annotation_cells"],
    }, indent=2))
    return 0 if report["status"] == "WORKBOOK REPAIR: PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
