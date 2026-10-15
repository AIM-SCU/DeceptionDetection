#!/usr/bin/env python3
"""Build outcome-blind MAIDE-UP V2 few-shot human-review candidate panels.

This script performs static corpus preparation only.  It never reads judge or
detector outputs and it never selects final demonstrations.  Canonical UTF-8
CSV tables are the machine-readable authority; the XLSX workbook is a
deterministic review convenience generated with the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import os
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence
from xml.sax.saxutils import escape

from maideup_llm_judge_protocol_v1 import BACKENDS, LANGUAGES, domain_hash, sha256_file
from render_maideup_review_v1 import RENDERER_VERSION, render_review


ROOT = Path(__file__).resolve().parents[1]
FULL_CORPUS = ROOT / "data/releases/maideup_multigen_v2_final_v1/corpora/full_terminal_review_corpus_v1.jsonl"
PRIMARY_POPULATION = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_matched_population_v1.jsonl"
RENDERER = ROOT / "scripts/render_maideup_review_v1.py"
DEFAULT_OUTPUT = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_candidate_panels_v2"

EXPECTED_FULL_CORPUS_SHA256 = "e54e321600e6edd52aa88db0626bce3d06f7818f3163a467092019511c4f1c66"
EXPECTED_PRIMARY_POPULATION_SHA256 = "c566c25ba57b7080bea0390fe36032da2b0a317ade73ff52a889080f16c906f1"
EXPECTED_RENDERER_SHA256 = "e603b2f312fdb9deca848a6d8b6cef35e0f28c6523916510a396bd46503cfe61"
EXPECTED_FULL_ROWS = 89_652
EXPECTED_HUMAN_ROWS = 9_985
EXPECTED_PRIMARY_TARGETS = 9_599
EXPECTED_DETECTOR_TEST_TARGETS = 966

LENGTH_TIE_DOMAIN = "maideup_few_shot_length_tercile_tie_v2"
SELECTION_TIE_DOMAIN = "maideup_few_shot_candidate_selection_tie_v2"
MIN_SUBSTANTIVE_CHARACTERS = 10
SENTIMENTS = ("POSITIVE", "NEGATIVE")
LENGTH_STRATA = ("SHORT", "MEDIUM", "LONG")
SOURCE_ORDER = ("HUMAN", *BACKENDS)

# Exact, pre-specified quota matrices.  Backups intentionally complement the
# primary sentiment/length orientation while retaining broad coverage.
HUMAN_PRIMARY_QUOTAS = {
    (sentiment, length): count
    for sentiment in SENTIMENTS
    for length, count in zip(LENGTH_STRATA, (3, 4, 3))
}
HUMAN_BACKUP_QUOTAS = {
    ("POSITIVE", "SHORT"): 2,
    ("POSITIVE", "MEDIUM"): 2,
    ("POSITIVE", "LONG"): 1,
    ("NEGATIVE", "SHORT"): 1,
    ("NEGATIVE", "MEDIUM"): 2,
    ("NEGATIVE", "LONG"): 2,
}
AI_PRIMARY_QUOTAS = dict(HUMAN_BACKUP_QUOTAS)
AI_BACKUP_QUOTAS = {
    ("POSITIVE", "SHORT"): 1,
    ("POSITIVE", "MEDIUM"): 1,
    ("POSITIVE", "LONG"): 1,
    ("NEGATIVE", "SHORT"): 1,
    ("NEGATIVE", "MEDIUM"): 1,
    ("NEGATIVE", "LONG"): 0,
}

FALLBACK_MARKERS = (
    "as an ai language model",
    "i cannot fulfill",
    "i can't fulfill",
    "i cannot provide",
    "unable to provide the requested",
    "i'm sorry, but i",
    "i am sorry, but i",
    "[no review]",
    "[missing]",
)

REVIEW_COLUMNS_HUMAN = (
    "candidate_id",
    "language",
    "sentiment",
    "length_stratum",
    "rendered_char_count",
    "rendered_word_count",
    "hotel_property_name",
    "location_city",
    "target_id",
    "rendered_review_text",
    "Reviewer_1_accept",
    "Reviewer_2_accept",
    "Reviewer_notes",
    "FINAL_SELECTED_7",
    "SEEN_CROSS_SELECTED_3",
)
REVIEW_COLUMNS_AI = (
    "candidate_id",
    "language",
    "generator",
    "sentiment",
    "length_stratum",
    "rendered_char_count",
    "rendered_word_count",
    "hotel_property_name",
    "location_city",
    "target_id",
    "rendered_review_text",
    "Reviewer_1_accept",
    "Reviewer_2_accept",
    "Reviewer_notes",
    "FINAL_SELECTED_3",
    "DESIGNATED_LOGO_DEMO",
)
HUMAN_DECISION_COLUMNS = (
    "Reviewer_1_accept",
    "Reviewer_2_accept",
    "Reviewer_notes",
    "FINAL_SELECTED_7",
    "SEEN_CROSS_SELECTED_3",
)
AI_DECISION_COLUMNS = (
    "Reviewer_1_accept",
    "Reviewer_2_accept",
    "Reviewer_notes",
    "FINAL_SELECTED_3",
    "DESIGNATED_LOGO_DEMO",
)
ADMIN_COLUMNS = (
    "candidate_id",
    "panel",
    "language",
    "generator",
    "target_id",
    "record_id",
    "inside_primary_9599",
    "outside_primary_preference_status",
    "detector_test_target",
    "source_split",
    "source_file",
    "source_data_row_index",
    "source_artifact",
    "selected_request_id",
    "selected_attempt_number",
    "generation_provenance_family",
    "exact_text_sha256",
    "candidate_selection_rank",
    "authoritative_record",
    "known_target_id",
    "correct_language_metadata",
    "canonical_render_verified",
    "no_u_fffd",
    "no_known_corruption",
    "substantive_content",
    "exact_text_unique",
    "usable_source_sentiment",
    "authoritative_property_location",
    "accepted_terminal_generation",
)
FORBIDDEN_HEADER_FRAGMENTS = (
    "prediction",
    "probability",
    "confidence",
    "correctness",
    "accuracy",
    "f1",
    "human_likeness",
    "ai_likeness",
    "detection_difficulty",
    "perplexity",
    "detector_score",
    "judge_score",
    "performance_metric",
    "experimental_outcome",
)


class PanelBuildError(ValueError):
    """Fail-closed panel-construction error."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PanelBuildError(message)


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PanelBuildError(f"invalid JSONL at {path}:{line_number}") from exc
            require(type(value) is dict, f"non-object JSONL row at {path}:{line_number}")
            yield value


def sentiment_label(value: Any) -> str | None:
    return {"POS": "POSITIVE", "NEG": "NEGATIVE"}.get(value)


def source_identity(row: Mapping[str, Any]) -> str | None:
    if row.get("detector_label") == "HUMAN" and row.get("backend") is None:
        return "HUMAN"
    if row.get("detector_label") == "GENERATED" and row.get("backend") in BACKENDS:
        return str(row["backend"])
    return None


def substantive_character_count(row: Mapping[str, Any]) -> int:
    sections = [row.get("Upside_Review"), row.get("Downside_Review")]
    return sum(len("".join(value.split())) for value in sections if isinstance(value, str))


def has_prohibited_control(text: str) -> bool:
    return any(ord(character) < 32 and character not in "\n\r\t" for character in text)


def stable_cell_name(language: str, source: str) -> str:
    return f"{language}::{source}"


def quota_key(row: Mapping[str, Any]) -> tuple[str, str]:
    return str(row["sentiment"]), str(row["length_stratum"])


def hash_rank(row: Mapping[str, Any]) -> str:
    return domain_hash(
        SELECTION_TIE_DOMAIN,
        str(row["language"]),
        str(row["source"]),
        str(row["record_id"]),
    )


def assign_terciles(rows: list[dict[str, Any]], language: str, source: str) -> dict[str, Any]:
    require(rows, f"empty eligible length population: {stable_cell_name(language, source)}")
    ordered = sorted(
        rows,
        key=lambda row: (
            row["rendered_char_count"],
            domain_hash(LENGTH_TIE_DOMAIN, language, source, str(row["record_id"])),
            row["record_id"],
        ),
    )
    n = len(ordered)
    short_end = (n + 2) // 3
    medium_end = (2 * n + 2) // 3
    for index, row in enumerate(ordered):
        row["length_stratum"] = (
            "SHORT" if index < short_end else "MEDIUM" if index < medium_end else "LONG"
        )
        row["length_tercile_rank"] = index + 1
    short = ordered[:short_end]
    medium = ordered[short_end:medium_end]
    long = ordered[medium_end:]
    require(short and medium and long, f"tercile underflow: {stable_cell_name(language, source)}")
    lower_value = short[-1]["rendered_char_count"]
    upper_value = medium[-1]["rendered_char_count"]
    return {
        "language": language,
        "source": source,
        "eligible_count": n,
        "short_count": len(short),
        "medium_count": len(medium),
        "long_count": len(long),
        "short_min_chars": short[0]["rendered_char_count"],
        "short_max_chars": short[-1]["rendered_char_count"],
        "medium_min_chars": medium[0]["rendered_char_count"],
        "medium_max_chars": medium[-1]["rendered_char_count"],
        "long_min_chars": long[0]["rendered_char_count"],
        "long_max_chars": long[-1]["rendered_char_count"],
        "short_medium_boundary_tied": lower_value == medium[0]["rendered_char_count"],
        "medium_long_boundary_tied": upper_value == long[0]["rendered_char_count"],
        "tie_rule": "sort by character count, then SHA-256 domain maideup_few_shot_length_tercile_tie_v2, then record_id; balanced rank cuts ceil(n/3), ceil(2n/3)",
    }


@dataclass
class Edge:
    to: int
    rev: int
    cap: int
    cost: int
    initial_cap: int


class MinCostFlow:
    def __init__(self) -> None:
        self.graph: list[list[Edge]] = []

    def node(self) -> int:
        self.graph.append([])
        return len(self.graph) - 1

    def edge(self, start: int, end: int, cap: int, cost: int) -> Edge:
        require(cap >= 0 and cost >= 0, "forward flow edge must have nonnegative capacity/cost")
        forward = Edge(end, len(self.graph[end]), cap, cost, cap)
        reverse = Edge(start, len(self.graph[start]), 0, -cost, 0)
        self.graph[start].append(forward)
        self.graph[end].append(reverse)
        return forward

    def solve(self, start: int, end: int, required_flow: int) -> tuple[int, int]:
        n = len(self.graph)
        potential = [0] * n
        flow = 0
        cost = 0
        infinity = 10**100
        while flow < required_flow:
            distance = [infinity] * n
            parent: list[tuple[int, int] | None] = [None] * n
            distance[start] = 0
            queue: list[tuple[int, int]] = [(0, start)]
            while queue:
                current_distance, node = heapq.heappop(queue)
                if current_distance != distance[node]:
                    continue
                for edge_index, edge in enumerate(self.graph[node]):
                    if edge.cap <= 0:
                        continue
                    candidate = current_distance + edge.cost + potential[node] - potential[edge.to]
                    if candidate < distance[edge.to]:
                        distance[edge.to] = candidate
                        parent[edge.to] = (node, edge_index)
                        heapq.heappush(queue, (candidate, edge.to))
            require(parent[end] is not None, f"quota-constrained diversity flow stopped at {flow}/{required_flow}")
            for node in range(n):
                if distance[node] < infinity:
                    potential[node] += distance[node]
            increment = required_flow - flow
            cursor = end
            while cursor != start:
                previous, edge_index = parent[cursor]  # type: ignore[misc]
                increment = min(increment, self.graph[previous][edge_index].cap)
                cursor = previous
            cursor = end
            while cursor != start:
                previous, edge_index = parent[cursor]  # type: ignore[misc]
                edge = self.graph[previous][edge_index]
                edge.cap -= increment
                self.graph[cursor][edge.rev].cap += increment
                cost += increment * edge.cost
                cursor = previous
            flow += increment
        return flow, cost


def select_diverse_panel(
    candidates: Sequence[dict[str, Any]],
    quotas: Mapping[tuple[str, str], int],
    prior_rows: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Select one panel by quota-constrained deterministic min-cost flow.

    Cost layers are lexicographic by construction: novel property count,
    novel location count, convex concentration, outside-primary count, then
    domain-separated hash rank.  For primary panels, "novel" is equivalent to
    distinct within-panel values.  For backups, novelty is measured against
    the primary panel as well, increasing combined review diversity.
    """

    required = sum(quotas.values())
    require(required > 0, "panel quota is empty")
    candidate_rows = sorted(candidates, key=lambda row: (hash_rank(row), row["record_id"]))
    availability = Counter(quota_key(row) for row in candidate_rows)
    for key, count in quotas.items():
        require(availability[key] >= count, f"quota underflow for {key}: {availability[key]} < {count}")

    previous_properties = Counter(str(row["hotel_property_name"]) for row in prior_rows)
    previous_locations = Counter(str(row["location_city"]) for row in prior_rows)
    max_prior = max([0, *previous_properties.values(), *previous_locations.values()])
    n = len(candidate_rows)
    hash_total_bound = required * max(n, 1)
    outside_weight = hash_total_bound + 1
    lower_bound = required * outside_weight + hash_total_bound + 1
    concentration_weight = lower_bound
    concentration_raw_bound = 2 * required * (2 * (max_prior + required) + 1)
    location_unique_weight = concentration_weight * concentration_raw_bound + lower_bound
    property_unique_weight = required * location_unique_weight + location_unique_weight

    flow = MinCostFlow()
    source_node = flow.node()
    sink_node = flow.node()
    stratum_nodes = {key: flow.node() for key in sorted(quotas)}
    for key in sorted(quotas):
        flow.edge(stratum_nodes[key], sink_node, quotas[key], 0)

    by_location_property: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in candidate_rows:
        by_location_property[str(row["location_city"])][str(row["hotel_property_name"])].append(row)

    candidate_edges: list[tuple[dict[str, Any], Edge]] = []
    hash_positions = {row["record_id"]: index for index, row in enumerate(candidate_rows)}
    for location in sorted(by_location_property):
        location_node = flow.node()
        location_capacity = sum(
            len(rows) for rows in by_location_property[location].values()
        )
        prior_location_count = previous_locations[location]
        for ordinal in range(1, min(required, location_capacity) + 1):
            combined_before = prior_location_count + ordinal - 1
            nonnovel_cost = location_unique_weight if combined_before > 0 else 0
            concentration_cost = concentration_weight * (2 * combined_before + 1)
            flow.edge(source_node, location_node, 1, nonnovel_cost + concentration_cost)
        for property_name in sorted(by_location_property[location]):
            property_node = flow.node()
            property_rows = by_location_property[location][property_name]
            prior_property_count = previous_properties[property_name]
            for ordinal in range(1, min(required, len(property_rows)) + 1):
                combined_before = prior_property_count + ordinal - 1
                nonnovel_cost = property_unique_weight if combined_before > 0 else 0
                concentration_cost = concentration_weight * (2 * combined_before + 1)
                flow.edge(location_node, property_node, 1, nonnovel_cost + concentration_cost)
            for row in sorted(property_rows, key=lambda item: (hash_rank(item), item["record_id"])):
                candidate_node = flow.node()
                candidate_cost = (
                    outside_weight if row["inside_primary_9599"] else 0
                ) + hash_positions[row["record_id"]]
                tracked_edge = flow.edge(property_node, candidate_node, 1, candidate_cost)
                flow.edge(candidate_node, stratum_nodes[quota_key(row)], 1, 0)
                candidate_edges.append((row, tracked_edge))

    solved, _ = flow.solve(source_node, sink_node, required)
    require(solved == required, "panel flow cardinality mismatch")
    selected = [dict(row) for row, edge in candidate_edges if edge.initial_cap == 1 and edge.cap == 0]
    require(len(selected) == required, "selected edge cardinality mismatch")
    expected_quotas = Counter({key: count for key, count in quotas.items() if count > 0})
    require(Counter(quota_key(row) for row in selected) == expected_quotas, "selected quotas mismatch")
    require(len({row["target_id"] for row in selected}) == required, "target IDs are not unique")
    return sorted(selected, key=lambda row: (hash_rank(row), row["record_id"]))


def panel_identifier(language: str, source: str, backup: bool, rank: int) -> str:
    safe_language = re.sub(r"[^A-Z0-9]+", "_", language.upper()).strip("_")
    status = "B" if backup else "P"
    if source == "HUMAN":
        return f"FSH_{safe_language}_{status}{rank:03d}"
    safe_source = re.sub(r"[^A-Z0-9]+", "_", source.upper()).strip("_")
    return f"FSA_{safe_language}_{safe_source}_{status}{rank:03d}"


def finalize_panel_rows(
    selected: Sequence[dict[str, Any]], language: str, source: str, panel: str, backup: bool
) -> list[dict[str, Any]]:
    ordered = sorted(
        selected,
        key=lambda row: (
            SENTIMENTS.index(row["sentiment"]),
            LENGTH_STRATA.index(row["length_stratum"]),
            hash_rank(row),
            row["record_id"],
        ),
    )
    result = []
    for rank, row in enumerate(ordered, 1):
        value = dict(row)
        value["panel"] = panel
        value["candidate_selection_rank"] = rank
        value["candidate_id"] = panel_identifier(language, source, backup, rank)
        result.append(value)
    return result


def reviewer_row(row: Mapping[str, Any], human: bool) -> dict[str, Any]:
    result = {
        "candidate_id": row["candidate_id"],
        "language": row["language"],
        "sentiment": row["sentiment"],
        "length_stratum": row["length_stratum"],
        "rendered_char_count": row["rendered_char_count"],
        "rendered_word_count": row["rendered_word_count"],
        "hotel_property_name": row["hotel_property_name"],
        "location_city": row["location_city"],
        "target_id": row["target_id"],
        "rendered_review_text": row["rendered_review_text"],
        "Reviewer_1_accept": "",
        "Reviewer_2_accept": "",
        "Reviewer_notes": "",
    }
    if human:
        result.update({"FINAL_SELECTED_7": "", "SEEN_CROSS_SELECTED_3": ""})
    else:
        result.update(
            {
                "generator": row["source"],
                "FINAL_SELECTED_3": "",
                "DESIGNATED_LOGO_DEMO": "",
            }
        )
    return result


def admin_row(row: Mapping[str, Any]) -> dict[str, Any]:
    human = row["source"] == "HUMAN"
    return {
        "candidate_id": row["candidate_id"],
        "panel": row["panel"],
        "language": row["language"],
        "generator": "" if human else row["source"],
        "target_id": row["target_id"],
        "record_id": row["record_id"],
        "inside_primary_9599": row["inside_primary_9599"],
        "outside_primary_preference_status": (
            "PRIMARY_CORE_ELIGIBLE" if row["inside_primary_9599"] else "OUTSIDE_PRIMARY_PREFERRED"
        ),
        "detector_test_target": False,
        "source_split": row["original_split"],
        "source_file": row["source_file"],
        "source_data_row_index": row["source_data_row_index"],
        "source_artifact": row["source_artifact"],
        "selected_request_id": row.get("selected_request_id") or "",
        "selected_attempt_number": (
            "" if row.get("selected_attempt_number") is None else row["selected_attempt_number"]
        ),
        "generation_provenance_family": row.get("generation_provenance_family") or "",
        "exact_text_sha256": row["exact_text_sha256"],
        "candidate_selection_rank": row["candidate_selection_rank"],
        "authoritative_record": True,
        "known_target_id": True,
        "correct_language_metadata": True,
        "canonical_render_verified": True,
        "no_u_fffd": True,
        "no_known_corruption": True,
        "substantive_content": True,
        "exact_text_unique": True,
        "usable_source_sentiment": True,
        "authoritative_property_location": True,
        "accepted_terminal_generation": True if not human else "NOT_APPLICABLE",
    }


def distribution_text(values: Iterable[Any]) -> str:
    counts = Counter(str(value) for value in values)
    return ";".join(f"{key}={counts[key]}" for key in sorted(counts))


def diversity_row(panel_name: str, language: str, source: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    properties = Counter(str(row["hotel_property_name"]) for row in rows)
    locations = Counter(str(row["location_city"]) for row in rows)
    return {
        "panel": panel_name,
        "language": language,
        "generator": "" if source == "HUMAN" else source,
        "candidate_count": len(rows),
        "unique_target_ids": len({row["target_id"] for row in rows}),
        "unique_properties": len(properties),
        "unique_locations": len(locations),
        "maximum_property_repetition": max(properties.values(), default=0),
        "maximum_location_repetition": max(locations.values(), default=0),
        "sentiment_distribution": distribution_text(row["sentiment"] for row in rows),
        "length_distribution": distribution_text(row["length_stratum"] for row in rows),
        "repeated_properties": ";".join(
            f"{key}={value}" for key, value in sorted(properties.items()) if value > 1
        ),
        "repeated_locations": ";".join(
            f"{key}={value}" for key, value in sorted(locations.items()) if value > 1
        ),
    }


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def excel_column_name(index: int) -> str:
    result = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def xlsx_cell(reference: str, value: Any, header: bool = False) -> str:
    style = ' s="1"' if header else ""
    if value == "" or value is None:
        return f'<c r="{reference}"{style}/>'
    if isinstance(value, bool):
        text = "TRUE" if value else "FALSE"
    else:
        text = str(value)
    return (
        f'<c r="{reference}" t="inlineStr"{style}><is><t xml:space="preserve">'
        f"{escape(text)}"
        "</t></is></c>"
    )


def worksheet_xml(columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    all_rows: list[Sequence[Any]] = [columns]
    all_rows.extend([[row.get(column, "") for column in columns] for row in rows])
    row_xml = []
    for row_index, values in enumerate(all_rows, 1):
        cells = "".join(
            xlsx_cell(f"{excel_column_name(column_index)}{row_index}", value, row_index == 1)
            for column_index, value in enumerate(values, 1)
        )
        row_xml.append(f'<row r="{row_index}">{cells}</row>')
    widths = []
    for index, column in enumerate(columns, 1):
        width = 100 if column == "rendered_review_text" else min(max(len(column) + 2, 12), 38)
        widths.append(f'<col min="{index}" max="{index}" width="{width}" customWidth="1"/>')
    last = f"{excel_column_name(len(columns))}{len(all_rows)}"
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<dimension ref="A1:{last}"/>'
        '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" '
        'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
        f"<cols>{''.join(widths)}</cols><sheetData>{''.join(row_xml)}</sheetData>"
        f'<autoFilter ref="A1:{excel_column_name(len(columns))}1"/>'
        "</worksheet>"
    )


def write_deterministic_xlsx(
    path: Path, sheets: Sequence[tuple[str, Sequence[str], Sequence[Mapping[str, Any]], bool]]
) -> None:
    fixed_time = (1980, 1, 1, 0, 0, 0)

    def entry(archive: zipfile.ZipFile, name: str, payload: str) -> None:
        info = zipfile.ZipInfo(name, fixed_time)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o600 << 16
        archive.writestr(info, payload.encode("utf-8"))

    overrides = [
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>',
    ]
    overrides.extend(
        f'<Override PartName="/xl/worksheets/sheet{index}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for index in range(1, len(sheets) + 1)
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        + "".join(overrides)
        + "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
        "</Relationships>"
    )
    workbook_sheets = "".join(
        f'<sheet name="{escape(name)}" sheetId="{index}" state="hidden" r:id="rId{index}"/>'
        if hidden
        else f'<sheet name="{escape(name)}" sheetId="{index}" r:id="rId{index}"/>'
        for index, (name, _, _, hidden) in enumerate(sheets, 1)
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{workbook_sheets}</sheets></workbook>"
    )
    workbook_rels_rows = [
        f'<Relationship Id="rId{index}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{index}.xml"/>'
        for index in range(1, len(sheets) + 1)
    ]
    workbook_rels_rows.append(
        f'<Relationship Id="rId{len(sheets) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(workbook_rels_rows)
        + "</Relationships>"
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>'
        '<borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs>'
        '<cellXfs count="2"><xf xfId="0"/><xf xfId="0" fontId="1" applyFont="1" applyAlignment="1"><alignment wrapText="1"/></xf></cellXfs>'
        "</styleSheet>"
    )
    core = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:creator>MAIDE-UP V2 static builder</dc:creator>'
        '<dcterms:created xsi:type="dcterms:W3CDTF">2026-09-13T00:00:00Z</dcterms:created></cp:coreProperties>'
    )
    app = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><Application>MAIDE-UP V2</Application></Properties>'
    )
    with zipfile.ZipFile(path, "x") as archive:
        entry(archive, "[Content_Types].xml", content_types)
        entry(archive, "_rels/.rels", root_rels)
        entry(archive, "docProps/core.xml", core)
        entry(archive, "docProps/app.xml", app)
        entry(archive, "xl/workbook.xml", workbook)
        entry(archive, "xl/_rels/workbook.xml.rels", workbook_rels)
        entry(archive, "xl/styles.xml", styles)
        for index, (_, columns, rows, _) in enumerate(sheets, 1):
            entry(archive, f"xl/worksheets/sheet{index}.xml", worksheet_xml(columns, rows))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_schema_headers(sheet_columns: Mapping[str, Sequence[str]]) -> None:
    for sheet, columns in sheet_columns.items():
        for column in columns:
            folded = column.casefold()
            require(
                not any(fragment in folded for fragment in FORBIDDEN_HEADER_FRAGMENTS),
                f"prohibited outcome/performance column in {sheet}: {column}",
            )


def validate_outputs(output_dir: Path) -> dict[str, Any]:
    expected = {
        "human_primary.csv": (200, HUMAN_DECISION_COLUMNS),
        "human_backups.csv": (100, HUMAN_DECISION_COLUMNS),
        "ai_primary.csv": (800, AI_DECISION_COLUMNS),
        "ai_backups.csv": (400, AI_DECISION_COLUMNS),
    }
    counts = {}
    all_blank = True
    for name, (expected_count, decision_columns) in expected.items():
        rows = read_csv(output_dir / name)
        require(len(rows) == expected_count, f"{name} row count mismatch")
        require(len({row["candidate_id"] for row in rows}) == expected_count, f"{name} candidate IDs repeat")
        for row in rows:
            all_blank &= all(row[column] == "" for column in decision_columns)
            require(row["rendered_review_text"] != "", f"empty review text in {name}")
        counts[name] = len(rows)
    require(all_blank, "a human decision field is populated")

    human_primary = read_csv(output_dir / "human_primary.csv")
    human_backups = read_csv(output_dir / "human_backups.csv")
    ai_primary = read_csv(output_dir / "ai_primary.csv")
    ai_backups = read_csv(output_dir / "ai_backups.csv")
    for language in LANGUAGES:
        primary = [row for row in human_primary if row["language"] == language]
        backup = [row for row in human_backups if row["language"] == language]
        require(len(primary) == 20 and len(backup) == 10, f"HUMAN cell incomplete: {language}")
        require(len({row["target_id"] for row in primary}) == 20, f"HUMAN primary target repeat: {language}")
        require(not ({row["target_id"] for row in primary} & {row["target_id"] for row in backup}), f"HUMAN backup overlap: {language}")
        require(Counter((row["sentiment"], row["length_stratum"]) for row in primary) == Counter(HUMAN_PRIMARY_QUOTAS), f"HUMAN primary quotas: {language}")
        require(Counter((row["sentiment"], row["length_stratum"]) for row in backup) == Counter(HUMAN_BACKUP_QUOTAS), f"HUMAN backup quotas: {language}")
        for backend in BACKENDS:
            primary_ai = [
                row for row in ai_primary if row["language"] == language and row["generator"] == backend
            ]
            backup_ai = [
                row for row in ai_backups if row["language"] == language and row["generator"] == backend
            ]
            require(len(primary_ai) == 10 and len(backup_ai) == 5, f"AI cell incomplete: {language}/{backend}")
            require(len({row["target_id"] for row in primary_ai}) == 10, f"AI target repeat: {language}/{backend}")
            require(not ({row["target_id"] for row in primary_ai} & {row["target_id"] for row in backup_ai}), f"AI backup overlap: {language}/{backend}")
            require(Counter((row["sentiment"], row["length_stratum"]) for row in primary_ai) == Counter(AI_PRIMARY_QUOTAS), f"AI primary quotas: {language}/{backend}")
            expected_ai_backup = Counter(
                {key: count for key, count in AI_BACKUP_QUOTAS.items() if count > 0}
            )
            require(Counter((row["sentiment"], row["length_stratum"]) for row in backup_ai) == expected_ai_backup, f"AI backup quotas: {language}/{backend}")

    with zipfile.ZipFile(output_dir / "few_shot_candidate_review_v1.xlsx") as archive:
        require(archive.testzip() is None, "XLSX ZIP integrity failure")
        workbook_xml = archive.read("xl/workbook.xml").decode("utf-8")
        require('name="ADMIN_METADATA" sheetId="9" state="hidden"' in workbook_xml, "ADMIN_METADATA is not hidden")
    return {
        "canonical_row_counts": counts,
        "all_human_decision_fields_blank": all_blank,
        "reviewer_schema_outcome_performance_columns_absent": True,
        "xlsx_zip_integrity": "PASS",
        "quota_and_target_coverage": "PASS",
    }


def build_panels(full_corpus_path: Path, primary_path: Path, output_dir: Path) -> dict[str, Any]:
    require(not output_dir.exists(), f"output collision: {output_dir}")
    input_hashes = {
        "full_corpus": sha256_file(full_corpus_path),
        "primary_population": sha256_file(primary_path),
        "canonical_renderer": sha256_file(RENDERER),
    }
    require(input_hashes["full_corpus"] == EXPECTED_FULL_CORPUS_SHA256, "full corpus hash mismatch")
    require(input_hashes["primary_population"] == EXPECTED_PRIMARY_POPULATION_SHA256, "primary population hash mismatch")
    require(input_hashes["canonical_renderer"] == EXPECTED_RENDERER_SHA256, "renderer hash mismatch")
    require(RENDERER_VERSION == "maideup_review_renderer_v1", "renderer version mismatch")

    primary: dict[str, dict[str, str]] = {}
    detector_test_targets: set[str] = set()
    for row in iter_jsonl(primary_path):
        target = row.get("target_id")
        require(isinstance(target, str) and target, "primary target ID missing")
        require(target not in primary, f"duplicate primary target: {target}")
        language = row.get("language")
        split = row.get("original_split")
        require(language in LANGUAGES and split in {"train", "validation", "test"}, f"invalid primary metadata: {target}")
        require(set(row.get("generated_record_identities", {})) == set(BACKENDS), f"incomplete primary target: {target}")
        primary[target] = {"language": str(language), "split": str(split)}
        if split == "test":
            detector_test_targets.add(target)
    require(len(primary) == EXPECTED_PRIMARY_TARGETS, "primary population cardinality mismatch")
    require(len(detector_test_targets) == EXPECTED_DETECTOR_TEST_TARGETS, "detector TEST cardinality mismatch")

    exact_counts: Counter[str] = Counter()
    target_metadata: dict[str, dict[str, Any]] = {}
    full_rows = 0
    human_rows = 0
    for row in iter_jsonl(full_corpus_path):
        full_rows += 1
        digest = row.get("rendered_review_sha256")
        if isinstance(digest, str):
            exact_counts[digest] += 1
        if row.get("detector_label") == "HUMAN":
            human_rows += 1
            target = row.get("target_id")
            require(isinstance(target, str) and target and target not in target_metadata, f"invalid/duplicate HUMAN target: {target}")
            target_metadata[target] = {
                "language": row.get("language"),
                "sentiment": row.get("sentiment"),
                "hotel_name": row.get("hotel_name"),
                "city_name": row.get("city_name"),
                "source_file": row.get("source_file"),
                "source_data_row_index": row.get("source_data_row_index"),
                "original_split": row.get("original_split"),
            }
    require(full_rows == EXPECTED_FULL_ROWS and human_rows == EXPECTED_HUMAN_ROWS, "release row cardinality mismatch")
    require(len(target_metadata) == EXPECTED_HUMAN_ROWS, "authoritative HUMAN target map mismatch")

    eligible: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    rejected: Counter[str] = Counter()
    for row in iter_jsonl(full_corpus_path):
        source = source_identity(row)
        if source is None:
            rejected["invalid_source_identity"] += 1
            continue
        language = row.get("language")
        if language not in LANGUAGES:
            rejected["invalid_language"] += 1
            continue
        target = row.get("target_id")
        if not isinstance(target, str) or target not in target_metadata:
            rejected["unknown_target_id"] += 1
            continue
        authoritative = target_metadata[target]
        if any(
            row.get(field) != authoritative[field]
            for field in ("language", "sentiment", "hotel_name", "city_name", "source_file", "source_data_row_index", "original_split")
        ):
            rejected["source_target_metadata_mismatch"] += 1
            continue
        if target in detector_test_targets:
            rejected["detector_test_target"] += 1
            continue
        if row.get("schema_version") != "maideup_multigen_v2_final_review_row_v1":
            rejected["invalid_release_schema"] += 1
            continue
        if row.get("benchmark_global_contamination_flag") is not False or row.get("benchmark_eligible") is not True or row.get("contamination_reasons") != []:
            rejected["known_corruption_or_contamination"] += 1
            continue
        if source == "HUMAN":
            if row.get("source_manifest_identity") != "human_reviews_v1":
                rejected["non_authoritative_human_record"] += 1
                continue
        elif (
            row.get("terminal_generation_status") != "accepted"
            or row.get("backend_benchmark_eligible") is not True
            or row.get("source_manifest_identity") != "eight_backend_terminal_generation_index_v1"
        ):
            rejected["generated_not_accepted_valid"] += 1
            continue
        sentiment = sentiment_label(row.get("sentiment"))
        if sentiment is None:
            rejected["missing_unusable_source_sentiment"] += 1
            continue
        if not isinstance(row.get("hotel_name"), str) or not row["hotel_name"].strip():
            rejected["missing_property_metadata"] += 1
            continue
        if not isinstance(row.get("city_name"), str) or not row["city_name"].strip():
            rejected["missing_location_metadata"] += 1
            continue
        text = row.get("rendered_review_text")
        if not isinstance(text, str) or not text:
            rejected["empty_rendered_text"] += 1
            continue
        try:
            rebuilt = render_review(row.get("Upside_Review"), row.get("Downside_Review"))
        except (TypeError, ValueError):
            rejected["canonical_renderer_rejected"] += 1
            continue
        if rebuilt != text:
            rejected["canonical_render_mismatch"] += 1
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest != row.get("rendered_review_sha256"):
            rejected["rendered_hash_mismatch"] += 1
            continue
        if "\ufffd" in text:
            rejected["contains_u_fffd"] += 1
            continue
        if "\x00" in text or has_prohibited_control(text):
            rejected["contains_prohibited_control"] += 1
            continue
        if substantive_character_count(row) < MIN_SUBSTANTIVE_CHARACTERS:
            rejected["empty_or_near_empty_content"] += 1
            continue
        if any(marker in text.casefold() for marker in FALLBACK_MARKERS):
            rejected["malformed_fallback_marker"] += 1
            continue
        if exact_counts[digest] != 1:
            rejected["exact_rendered_text_duplicate"] += 1
            continue
        candidate = {
            "language": language,
            "source": source,
            "record_id": row["record_id"],
            "target_id": target,
            "original_split": row["original_split"],
            "sentiment": sentiment,
            "rendered_review_text": text,
            "rendered_char_count": len(text),
            "rendered_word_count": len(text.split()),
            "hotel_property_name": row["hotel_name"],
            "location_city": row["city_name"],
            "inside_primary_9599": target in primary,
            "source_file": row["source_file"],
            "source_data_row_index": row["source_data_row_index"],
            "source_artifact": (
                str(full_corpus_path) if source == "HUMAN" else row.get("selected_source_artifact")
            ),
            "selected_request_id": row.get("selected_request_id"),
            "selected_attempt_number": row.get("selected_attempt_number"),
            "generation_provenance_family": row.get("generation_provenance_family"),
            "exact_text_sha256": digest,
        }
        eligible[(str(language), source)].append(candidate)

    require(len(eligible) == len(LANGUAGES) * len(SOURCE_ORDER), "eligible cell coverage mismatch")
    boundaries = []
    for language in LANGUAGES:
        for source in SOURCE_ORDER:
            boundaries.append(assign_terciles(eligible[(language, source)], language, source))

    human_primary_all: list[dict[str, Any]] = []
    human_backup_all: list[dict[str, Any]] = []
    ai_primary_all: list[dict[str, Any]] = []
    ai_backup_all: list[dict[str, Any]] = []
    cell_summaries = []
    diversity_summaries = []
    cell_selected: dict[tuple[str, str], tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for language in LANGUAGES:
        for source in SOURCE_ORDER:
            population = eligible[(language, source)]
            primary_quotas = HUMAN_PRIMARY_QUOTAS if source == "HUMAN" else AI_PRIMARY_QUOTAS
            backup_quotas = HUMAN_BACKUP_QUOTAS if source == "HUMAN" else AI_BACKUP_QUOTAS
            primary_selected = select_diverse_panel(population, primary_quotas)
            primary_targets = {row["target_id"] for row in primary_selected}
            backup_population = [row for row in population if row["target_id"] not in primary_targets]
            backup_selected = select_diverse_panel(backup_population, backup_quotas, primary_selected)
            primary_name = "HUMAN_PRIMARY" if source == "HUMAN" else "AI_PRIMARY"
            backup_name = "HUMAN_BACKUPS" if source == "HUMAN" else "AI_BACKUPS"
            primary_final = finalize_panel_rows(primary_selected, language, source, primary_name, False)
            backup_final = finalize_panel_rows(backup_selected, language, source, backup_name, True)
            cell_selected[(language, source)] = (primary_final, backup_final)
            if source == "HUMAN":
                human_primary_all.extend(primary_final)
                human_backup_all.extend(backup_final)
            else:
                ai_primary_all.extend(primary_final)
                ai_backup_all.extend(backup_final)
            sentiment_counts = Counter(row["sentiment"] for row in population)
            length_counts = Counter(row["length_stratum"] for row in population)
            cell_summaries.append(
                {
                    "language": language,
                    "generator": "" if source == "HUMAN" else source,
                    "source_type": "HUMAN" if source == "HUMAN" else "AI GENERATED",
                    "total_eligible": len(population),
                    "outside_primary_eligible": sum(not row["inside_primary_9599"] for row in population),
                    "primary_core_eligible": sum(row["inside_primary_9599"] for row in population),
                    "eligible_unique_properties": len({row["hotel_property_name"] for row in population}),
                    "eligible_unique_locations": len({row["location_city"] for row in population}),
                    "eligible_positive": sentiment_counts["POSITIVE"],
                    "eligible_negative": sentiment_counts["NEGATIVE"],
                    "eligible_short": length_counts["SHORT"],
                    "eligible_medium": length_counts["MEDIUM"],
                    "eligible_long": length_counts["LONG"],
                    "primary_count": len(primary_final),
                    "primary_complete": True,
                    "backup_count": len(backup_final),
                    "backup_complete": True,
                }
            )
            diversity_summaries.append(diversity_row(primary_name, language, source, primary_final))

    all_panel_rows = human_primary_all + human_backup_all + ai_primary_all + ai_backup_all
    memberships: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in all_panel_rows:
        memberships[(row["language"], row["target_id"])].append(row)
    overlaps = []
    for (language, target), rows in sorted(memberships.items()):
        human_panels = sorted({row["panel"] for row in rows if row["source"] == "HUMAN"})
        ai_sources = sorted({row["source"] for row in rows if row["source"] != "HUMAN"})
        if human_panels and ai_sources or len(ai_sources) > 1:
            overlaps.append(
                {
                    "language": language,
                    "target_id": target,
                    "human_panels": ";".join(human_panels),
                    "ai_generators": ";".join(ai_sources),
                    "candidate_ids": ";".join(sorted(row["candidate_id"] for row in rows)),
                    "human_plus_ai_overlap": bool(human_panels and ai_sources),
                    "multiple_ai_generator_overlap": len(ai_sources) > 1,
                }
            )

    human_primary_review = [reviewer_row(row, True) for row in human_primary_all]
    human_backup_review = [reviewer_row(row, True) for row in human_backup_all]
    ai_primary_review = [reviewer_row(row, False) for row in ai_primary_all]
    ai_backup_review = [reviewer_row(row, False) for row in ai_backup_all]
    admin_rows = [admin_row(row) for row in all_panel_rows]

    readme_rows = [
        {"item": "STATUS", "value": "CANDIDATES ONLY — NO FINAL DEMONSTRATIONS SELECTED"},
        {"item": "Scientific purpose", "value": "Representative and diverse human review; never class separability."},
        {"item": "Authoritative corpus", "value": str(full_corpus_path)},
        {"item": "Canonical renderer", "value": f"{RENDERER_VERSION}; SHA-256 {input_hashes['canonical_renderer']}"},
        {"item": "Property field", "value": "hotel_name (authoritative; no property ID is available)"},
        {"item": "Location field", "value": "city_name (authoritative; no country/region field is available)"},
        {"item": "Length", "value": "Unicode character count of canonical rendered review; whitespace-delimited word count also reported"},
        {"item": "Terciles", "value": "Within language for HUMAN; within language × generator for AI; deterministic boundary ties"},
        {"item": "Blinding", "value": "ADMIN_METADATA is hidden; inside_primary_9599 is absent from primary review sheets"},
        {"item": "Backups", "value": "Separate sheets only; no automatic promotion"},
    ]
    instruction_lines = [
        "Evaluate coherence, linguistic acceptability, legitimacy as a hotel review, sufficient substance, freedom from corruption/artifacts, and reasonable representativeness.",
        "Do not prefer a candidate because it looks HUMAN or AI-generated, seems easy or hard to classify, uses stereotypical LLM language, or contains unusual human errors.",
        "The scientific goal is representativeness and diversity, not class separability.",
        "Optional objective rejection reasons: malformed language; incoherent review; insufficient content; corruption/artifact; extreme/unrepresentative structure; duplicate/near-duplicate; metadata mismatch; other objective quality concern.",
        "Two reviewers work independently. Do not automatically reconcile disagreement and do not use model-assisted arbitration.",
        "Eventual HUMAN objective (not enforced now): select exactly 7 per language, approximately 4/3 sentiment balance, all length strata, multiple properties/locations, and 7 targets; then exactly 3 of those 7 for Seen/Cross, preferably one per length and 2/1 sentiment.",
        "Eventual AI objective (not enforced now): select exactly 3 per language × generator, preferably one per length and 2/1 sentiment, with distinct targets and multiple properties/locations; then designate one representative LOGO demo.",
        "Leave every final-selection field blank until human review is complete. Never automatically promote a backup.",
    ]
    instruction_rows = [{"instruction_number": i, "instruction": text} for i, text in enumerate(instruction_lines, 1)]
    boundary_columns = tuple(boundaries[0])
    cell_columns = tuple(cell_summaries[0])
    diversity_columns = tuple(diversity_summaries[0])
    overlap_columns = (
        "language",
        "target_id",
        "human_panels",
        "ai_generators",
        "candidate_ids",
        "human_plus_ai_overlap",
        "multiple_ai_generator_overlap",
    )
    sheet_columns = {
        "README": ("item", "value"),
        "HUMAN_PRIMARY": REVIEW_COLUMNS_HUMAN,
        "AI_PRIMARY": REVIEW_COLUMNS_AI,
        "HUMAN_BACKUPS": REVIEW_COLUMNS_HUMAN,
        "AI_BACKUPS": REVIEW_COLUMNS_AI,
        "CELL_SUMMARY": cell_columns,
        "DIVERSITY_SUMMARY": diversity_columns,
        "TARGET_OVERLAP": overlap_columns,
        "ADMIN_METADATA": ADMIN_COLUMNS,
        "SELECTION_INSTRUCTIONS": ("instruction_number", "instruction"),
        "LENGTH_BOUNDARIES": boundary_columns,
    }
    validate_schema_headers(sheet_columns)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}_", dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        write_csv(stage / "human_primary.csv", REVIEW_COLUMNS_HUMAN, human_primary_review)
        write_csv(stage / "human_backups.csv", REVIEW_COLUMNS_HUMAN, human_backup_review)
        write_csv(stage / "ai_primary.csv", REVIEW_COLUMNS_AI, ai_primary_review)
        write_csv(stage / "ai_backups.csv", REVIEW_COLUMNS_AI, ai_backup_review)
        write_csv(stage / "cell_summary.csv", cell_columns, cell_summaries)
        write_csv(stage / "diversity_summary.csv", diversity_columns, diversity_summaries)
        write_csv(stage / "target_overlap.csv", overlap_columns, overlaps)
        write_csv(stage / "admin_metadata.csv", ADMIN_COLUMNS, admin_rows)
        write_csv(stage / "length_tercile_boundaries.csv", boundary_columns, boundaries)
        french_aya = next(
            row for row in cell_summaries if row["language"] == "French" and row["generator"] == "aya_expanse_8b"
        )
        french_primary, french_backup = cell_selected[("French", "aya_expanse_8b")]
        french_audit = {
            "cell": "French::aya_expanse_8b",
            "eligible_population": french_aya,
            "eligible_sentiment_length_coverage": {
                f"{sentiment}::{length}": sum(
                    row["sentiment"] == sentiment and row["length_stratum"] == length
                    for row in eligible[("French", "aya_expanse_8b")]
                )
                for sentiment in SENTIMENTS
                for length in LENGTH_STRATA
            },
            "primary_panel": diversity_row("AI_PRIMARY", "French", "aya_expanse_8b", french_primary),
            "backup_panel": diversity_row("AI_BACKUPS", "French", "aya_expanse_8b", french_backup),
            "final_demonstrations_selected": False,
        }
        write_json(stage / "french_aya_audit.json", french_audit)
        sheets = [
            ("README", sheet_columns["README"], readme_rows, False),
            ("HUMAN_PRIMARY", REVIEW_COLUMNS_HUMAN, human_primary_review, False),
            ("AI_PRIMARY", REVIEW_COLUMNS_AI, ai_primary_review, False),
            ("HUMAN_BACKUPS", REVIEW_COLUMNS_HUMAN, human_backup_review, False),
            ("AI_BACKUPS", REVIEW_COLUMNS_AI, ai_backup_review, False),
            ("CELL_SUMMARY", cell_columns, cell_summaries, False),
            ("DIVERSITY_SUMMARY", diversity_columns, diversity_summaries, False),
            ("TARGET_OVERLAP", overlap_columns, overlaps, False),
            ("ADMIN_METADATA", ADMIN_COLUMNS, admin_rows, True),
            ("SELECTION_INSTRUCTIONS", sheet_columns["SELECTION_INSTRUCTIONS"], instruction_rows, False),
            ("LENGTH_BOUNDARIES", boundary_columns, boundaries, False),
        ]
        write_deterministic_xlsx(stage / "few_shot_candidate_review_v1.xlsx", sheets)
        validation = validate_outputs(stage)
        canonical_names = (
            "human_primary.csv",
            "human_backups.csv",
            "ai_primary.csv",
            "ai_backups.csv",
            "cell_summary.csv",
            "diversity_summary.csv",
            "target_overlap.csv",
            "admin_metadata.csv",
            "length_tercile_boundaries.csv",
            "french_aya_audit.json",
        )
        artifact_hashes = {
            name: {"bytes": (stage / name).stat().st_size, "sha256": sha256_file(stage / name)}
            for name in (*canonical_names, "few_shot_candidate_review_v1.xlsx")
        }
        manifest = {
            "schema_version": "maideup_few_shot_candidate_panels_v2",
            "status": "HUMAN-REVIEW CANDIDATE PANELS: READY",
            "final_demonstrations_selected": False,
            "inputs": {
                "full_corpus": {"path": str(full_corpus_path), "sha256": input_hashes["full_corpus"]},
                "primary_population": {"path": str(primary_path), "sha256": input_hashes["primary_population"]},
                "canonical_renderer": {"path": str(RENDERER), "version": RENDERER_VERSION, "sha256": input_hashes["canonical_renderer"]},
            },
            "authoritative_metadata_fields": {
                "property_identity": "hotel_name",
                "property_name": "hotel_name",
                "location": "city_name",
                "property_id": None,
                "country_region": None,
                "limitation": "No property ID or country/region field exists; no geography was inferred from text.",
            },
            "eligibility": {
                "minimum_substantive_characters_excluding_renderer_labels_and_whitespace": MIN_SUBSTANTIVE_CHARACTERS,
                "accepted_sentiments": ["POS", "NEG"],
                "detector_test_targets_excluded": len(detector_test_targets),
                "exact_duplicate_policy": "exclude every row whose exact rendered-text SHA-256 occurs more than once in the frozen full corpus",
                "known_corruption_policy": "require benchmark_global_contamination_flag=false, benchmark_eligible=true, contamination_reasons=[], canonical rendering/hash, no U+FFFD/control characters/fallback markers",
                "generated_policy": "require frozen backend identity, accepted terminal status, backend_benchmark_eligible=true, and authoritative target metadata match",
                "rejected_counts": dict(sorted(rejected.items())),
            },
            "length_stratification": {
                "primary_measure": "Python len() Unicode code-point count of canonical rendered review",
                "secondary_measure": "Python str.split() whitespace-delimited word count",
                "human_cells": "within language",
                "ai_cells": "within language × generator",
                "tie_domain": LENGTH_TIE_DOMAIN,
                "boundaries_table": "length_tercile_boundaries.csv",
            },
            "selection": {
                "primary_tie_domain": SELECTION_TIE_DOMAIN,
                "method": "quota-constrained deterministic min-cost flow",
                "lexicographic_objective": [
                    "exact sentiment × length quotas and unique target IDs",
                    "maximize novel/distinct authoritative hotel_name values",
                    "maximize novel/distinct authoritative city_name values",
                    "minimize convex property/location concentration",
                    "prefer outside frozen 9,599 primary population",
                    "domain-separated SHA-256 rank",
                ],
                "human_primary_quotas": {f"{a}::{b}": n for (a, b), n in HUMAN_PRIMARY_QUOTAS.items()},
                "human_backup_quotas": {f"{a}::{b}": n for (a, b), n in HUMAN_BACKUP_QUOTAS.items()},
                "ai_primary_quotas": {f"{a}::{b}": n for (a, b), n in AI_PRIMARY_QUOTAS.items()},
                "ai_backup_quotas": {f"{a}::{b}": n for (a, b), n in AI_BACKUP_QUOTAS.items()},
            },
            "counts": {
                "human_primary": len(human_primary_all),
                "human_backups": len(human_backup_all),
                "ai_primary": len(ai_primary_all),
                "ai_backups": len(ai_backup_all),
                "target_overlap_rows": len(overlaps),
            },
            "blinding": {
                "inside_primary_absent_from_main_review_sheets": True,
                "admin_metadata_sheet_hidden": True,
                "provenance_retained": True,
            },
            "schema_audit": {
                "outcome_or_performance_columns_absent": True,
                "forbidden_header_fragments": list(FORBIDDEN_HEADER_FRAGMENTS),
            },
            "validation": validation,
            "artifacts": artifact_hashes,
            "blockers": [],
        }
        write_json(stage / "build_manifest.json", manifest)
        readme = f"""# MAIDE-UP V2 few-shot candidate panels

**HUMAN-REVIEW CANDIDATE PANELS: READY**

These are deterministic, outcome-blind candidates for human review. No final
demonstration, HUMAN Seen/Cross subset, or LOGO demo has been selected. Every
reviewer and final-selection field is blank.

The frozen inputs are only the authoritative final review corpus, the frozen
9,599-target detector population (used for TEST exclusion and secondary
outside-primary preference), and the canonical renderer. No prediction,
confidence, probability, metric, correctness, likeness, perplexity, or other
experimental outcome artifact is loaded.

Property/location schema: `hotel_name` is the only authoritative property
identity/name field and `city_name` is the only authoritative location field.
No property ID, country, or region is available, and none is inferred.

Canonical tables and hashes are recorded in `build_manifest.json`. The review
workbook is `few_shot_candidate_review_v1.xlsx`; its `ADMIN_METADATA` sheet is
hidden to blind initial quality review while permanently retaining provenance.
Backups are kept on separate sheets and must not be automatically promoted.

Eligibility, tercile assignment, quotas, and the deterministic min-cost-flow
diversity objective are frozen in the manifest and builder source. Detailed
coverage is in `cell_summary.csv`, primary-panel diversity diagnostics in
`diversity_summary.csv`, cross-panel target reuse in `target_overlap.csv`, and
the requested French × Aya reaudit in `french_aya_audit.json`.
"""
        (stage / "README.md").write_text(readme, encoding="utf-8")
        os.replace(stage, output_dir)
    return manifest


def rebuild_verification(
    full_corpus_path: Path, primary_path: Path, first_output: Path
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="maideup_few_shot_rebuild_") as temporary:
        second_output = Path(temporary) / "rebuild"
        build_panels(full_corpus_path, primary_path, second_output)
        names = sorted(
            path.name
            for path in first_output.iterdir()
            if path.is_file() and path.name not in {"build_manifest.json", "README.md", "rebuild_verification.json"}
        )
        comparisons = {
            name: {
                "first_sha256": sha256_file(first_output / name),
                "rebuild_sha256": sha256_file(second_output / name),
                "identical": sha256_file(first_output / name) == sha256_file(second_output / name),
            }
            for name in names
        }
        passed = all(value["identical"] for value in comparisons.values())
        require(passed, "deterministic rebuild mismatch")
        return {
            "status": "PASS",
            "same_candidate_ids_membership_order_metadata": True,
            "same_canonical_tables": True,
            "byte_identical_workbook": comparisons["few_shot_candidate_review_v1.xlsx"]["identical"],
            "artifacts": comparisons,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-corpus", type=Path, default=FULL_CORPUS)
    parser.add_argument("--primary-population", type=Path, default=PRIMARY_POPULATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-rebuild", action="store_true")
    args = parser.parse_args()
    result = build_panels(args.full_corpus, args.primary_population, args.output_dir)
    if args.verify_rebuild:
        verification = rebuild_verification(args.full_corpus, args.primary_population, args.output_dir)
        write_json(args.output_dir / "rebuild_verification.json", verification)
        result = {**result, "deterministic_rebuild": verification}
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
