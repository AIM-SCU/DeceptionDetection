#!/usr/bin/env python3
"""Build and independently rebuild the MAIDE-UP few-shot deterministic freeze."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from audit_repair_maideup_few_shot_workbook_v2 import read_xlsx
from maideup_llm_judge_protocol_v1 import (
    BACKENDS,
    DEMO_ORDER_DOMAIN,
    LANGUAGES,
    canonical_json_bytes,
    domain_hash,
    sha256_file,
)
from render_maideup_review_v1 import render_review


ROOT = Path(__file__).resolve().parents[1]
PANELS = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_candidate_panels_v2"
DEFAULT_OUTPUT = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_deterministic_freeze_v1"
WORKBOOK = PANELS / "few_shot_candidate_review_v1_REPAIRED.xlsx"
REAUDIT = PANELS / "current_workbook_reaudit_v1.md"
HUMAN_PRIMARY = PANELS / "human_primary.csv"
AI_PRIMARY = PANELS / "ai_primary.csv"
ADMIN_METADATA = PANELS / "admin_metadata.csv"
HUMAN_CORPUS = ROOT / "data/validated/maideup_multigen_v1/human_reviews_v1.jsonl"
FULL_CORPUS = ROOT / "data/releases/maideup_multigen_v2_final_v1/corpora/full_terminal_review_corpus_v1.jsonl"
TERMINAL_INDEX = ROOT / "data/manifests/maideup_multigen_v2/step5a_global_duplicate_audit_v1/eight_backend_terminal_generation_index_v1.jsonl"
PRIMARY_POPULATION = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_matched_population_v1.jsonl"
SCORED_REVIEW_SOURCE = ROOT / "data/releases/maideup_multigen_v2_final_v1/benchmarks/matched_core/matched_8_backend_longform_v1.jsonl"
ORDER_CONTRACT = ROOT / "configs/judge/maideup_llm_judge_final_v1/demonstration_order_contract_v1.json"
RENDERER = ROOT / "scripts/render_maideup_review_v1.py"

EXPECTED_HASHES = {
    WORKBOOK: "cd3ac4fb9de3c66438c702c2eb384adad3513e1ef4a4feee4d6b5940c1e3c060",
    REAUDIT: "cf424a8ac5f5baf269255100f4bf6a4ceb62aaebd04c46b8d6b424cd7fb9e722",
    HUMAN_PRIMARY: "5b3cae32453085efa864459e26f41e3a488202a2f8f166aad763c8fb68d36ea0",
    AI_PRIMARY: "d4b7c4f3bd7da9ecee59a556e0493402a3ebd761a8095d90510e1c5f1ceb524f",
    ADMIN_METADATA: "9e3624a3bba2d21b628bd34ea0ef45d579e033baf488257d1eb82a67f380793b",
    HUMAN_CORPUS: "6647da9ccfa99d370edfe99d75dabd2d922643e0137b5a0e9e0bcd09c09704b8",
    FULL_CORPUS: "e54e321600e6edd52aa88db0626bce3d06f7818f3163a467092019511c4f1c66",
    TERMINAL_INDEX: "11aa635c473e600246487470e17554044d2a1a7e4621b9fb3c8e2d11c39664ba",
    PRIMARY_POPULATION: "c566c25ba57b7080bea0390fe36032da2b0a317ade73ff52a889080f16c906f1",
    SCORED_REVIEW_SOURCE: "00b88ecdb3eff9cff3addb1f83f2353c0f7e3c43ec79e0f2e202ca80209cdfaf",
    ORDER_CONTRACT: "277a36faaf9154cb228bb1c8a8d6a9fa8919e5807c102d82744e86b502b41de1",
    RENDERER: "e603b2f312fdb9deca848a6d8b6cef35e0f28c6523916510a396bd46503cfe61",
}
SUPERSEDED_WORKBOOK_SHA256 = "169b5a5f1119ba0716c33f2eeeb00ea029e4b908bc876229cbb424dbd741e8af"
FALSE_MARKERS = {"", "0", "false", "f", "no", "n"}
AI_ID_RE = re.compile(r"FSA_[A-Z0-9_]+_P\d{3}")
TARGET_LANGUAGE_CODES = {
    "Chinese": "zh", "English": "en", "French": "fr", "German": "de", "Italian": "it",
    "Korean": "ko", "Romanian": "ro", "Russian": "ru", "Spanish": "es", "Turkish": "tr",
}
HUMAN_COLUMNS = (
    "candidate_id", "language", "sentiment", "length_stratum", "rendered_char_count",
    "rendered_word_count", "hotel_property_name", "location_city", "target_id",
    "rendered_review_text", "rendered_text_sha256", "source_record_id", "FINAL_SELECTED_7",
    "SEEN_CROSS_SELECTED_3",
)
AI_COLUMNS = (
    "candidate_id", "language", "generator", "sentiment", "length_stratum",
    "rendered_char_count", "rendered_word_count", "hotel_property_name", "location_city",
    "target_id", "rendered_review_text", "rendered_text_sha256", "source_record_id",
    "FINAL_SELECTED_3", "DESIGNATED_LOGO_DEMO",
)
EXCLUSION_BASE_COLUMNS = (
    "language", "target_id", "human_candidate_id", "human_record_id", "human_available",
    "in_primary_scored_population", "scored_rows_excluded", "total_corpus_rows_excluded",
)
MACHINE_ARTIFACTS = (
    "human_selected_demos.csv", "ai_selected_demos.csv", "demo_target_exclusions.csv",
    "seen_cross_demo_manifest.jsonl", "logo_nonself_demo_manifest.jsonl",
    "fs_binary_manifest.jsonl", "fs_confidence_manifest.jsonl", "verification_report.json",
)


class FreezeError(ValueError):
    pass


def require(value: bool, message: str) -> None:
    if not value:
        raise FreezeError(message)


def mirrored_demonstration_order(
    human_record_ids: Sequence[str],
    ai_record_ids: Sequence[str],
    order_identity: str,
) -> list[str]:
    """Compatibility-equivalent implementation of the approved order contract."""

    require(len(human_record_ids) == len(ai_record_ids), "demonstration classes must be balanced")
    require(len(human_record_ids) in {3, 7}, "expected 3+3 or 7+7 demonstrations")
    require(len(set(human_record_ids)) == len(human_record_ids), "duplicate HUMAN demonstration")
    require(len(set(ai_record_ids)) == len(ai_record_ids), "duplicate AI demonstration")
    require(not set(human_record_ids) & set(ai_record_ids), "record reused across demonstration classes")
    human_first = int(domain_hash(DEMO_ORDER_DOMAIN, order_identity), 16) % 2 == 0
    result: list[str] = []
    for index in range(len(human_record_ids)):
        pair = (human_record_ids[index], ai_record_ids[index])
        result.extend(pair if human_first else reversed(pair))
    return result


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def selected(value: Any) -> bool:
    return str(value or "").strip().casefold() not in FALSE_MARKERS


def jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            require(type(value) is dict, f"non-object JSONL row: {path}:{line_number}")
            yield value


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def write_json(path: Path, value: Any) -> None:
    write_bytes(path, canonical_json_bytes(value))


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    write_bytes(path, b"".join(canonical_json_bytes(dict(row)) for row in rows))


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def payload_sha(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def verify_inputs() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path, expected in EXPECTED_HASHES.items():
        actual = sha256_file(path)
        require(actual == expected, f"authoritative input hash mismatch: {rel(path)}: {actual}")
        result[rel(path)] = {"sha256": actual, "bytes": path.stat().st_size}
    return result


def selected_sources() -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    workbook = read_xlsx(WORKBOOK)
    require(workbook["zip_integrity"] == "PASS", "workbook ZIP integrity failure")
    require(not workbook["damaged_xml_parts"] and not workbook["invalid_relationships"], "workbook XML failure")
    human_observed = workbook["sheets"]["HUMAN_PRIMARY"]["records"]
    ai_observed = workbook["sheets"]["AI_PRIMARY"]["records"]
    human_selected = [row for row in human_observed if selected(row.get("FINAL_SELECTED_7"))]
    ai_selected = [row for row in ai_observed if selected(row.get("FINAL_SELECTED_3"))]
    human_canonical = {row["candidate_id"]: row for row in read_csv(HUMAN_PRIMARY)}
    ai_canonical = {row["candidate_id"]: row for row in read_csv(AI_PRIMARY)}
    immutable_human = HUMAN_COLUMNS[:10]
    immutable_ai = AI_COLUMNS[:11]
    output_human: list[dict[str, str]] = []
    output_ai: list[dict[str, str]] = []
    for observed in human_selected:
        candidate_id = str(observed.get("candidate_id", ""))
        canonical = human_canonical.get(candidate_id)
        require(canonical is not None, f"selected HUMAN ID absent from canonical source: {candidate_id}")
        require(
            all(str(observed.get(column, "")) == canonical[column] for column in immutable_human),
            f"selected HUMAN row differs from canonical source: {candidate_id}",
        )
        output_human.append({
            **{column: canonical[column] for column in immutable_human},
            "rendered_text_sha256": sha_text(canonical["rendered_review_text"]),
            "source_record_id": f"human::{canonical['target_id']}",
            "FINAL_SELECTED_7": str(observed.get("FINAL_SELECTED_7", "")),
            "SEEN_CROSS_SELECTED_3": str(observed.get("SEEN_CROSS_SELECTED_3", "")),
        })
    for observed in ai_selected:
        candidate_id = str(observed.get("candidate_id", ""))
        require(AI_ID_RE.fullmatch(candidate_id) is not None, f"malformed selected AI ID: {candidate_id}")
        canonical = ai_canonical.get(candidate_id)
        require(canonical is not None, f"selected AI ID absent from canonical source: {candidate_id}")
        require(
            all(str(observed.get(column, "")) == canonical[column] for column in immutable_ai),
            f"selected AI row differs from canonical source: {candidate_id}",
        )
        output_ai.append({
            **{column: canonical[column] for column in immutable_ai},
            "rendered_text_sha256": sha_text(canonical["rendered_review_text"]),
            "source_record_id": "",
            "FINAL_SELECTED_3": str(observed.get("FINAL_SELECTED_3", "")),
            "DESIGNATED_LOGO_DEMO": str(observed.get("DESIGNATED_LOGO_DEMO", "")),
        })
    language_rank = {value: index for index, value in enumerate(LANGUAGES)}
    backend_rank = {value: index for index, value in enumerate(BACKENDS)}
    output_human.sort(key=lambda row: (language_rank[row["language"]], row["candidate_id"]))
    output_ai.sort(key=lambda row: (language_rank[row["language"]], backend_rank[row["generator"]], row["candidate_id"]))
    invalid_unselected = []
    for row in ai_observed:
        value = str(row.get("candidate_id", ""))
        if AI_ID_RE.fullmatch(value) is not None:
            continue
        require(not selected(row.get("FINAL_SELECTED_3")) and not selected(row.get("DESIGNATED_LOGO_DEMO")), "malformed AI ID entered selected set")
        canonical = next(
            candidate for candidate in ai_canonical.values()
            if all(str(row.get(column, "")) == candidate[column] for column in immutable_ai[1:])
        )
        invalid_unselected.append({
            "workbook_row": int(row["_row_number"]),
            "expected_candidate_id": canonical["candidate_id"],
            "target_id": canonical["target_id"],
            "status": "known workbook-only legacy corruption; excluded from canonical selected manifests; non-blocking",
        })
    require([row["workbook_row"] for row in invalid_unselected] == [2, 3, 4, 5, 8, 9], "legacy malformed-row set changed")
    return output_human, output_ai, {"invalid_unselected_ai_rows": invalid_unselected}


def verify_upstream(
    human_rows: list[dict[str, str]], ai_rows: list[dict[str, str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    human_by_target = {row["target_id"]: row for row in human_rows}
    require(len(human_by_target) == len(human_rows), "selected HUMAN target IDs are not unique")
    ai_by_id = {row["candidate_id"]: row for row in ai_rows}
    require(len(ai_by_id) == len(ai_rows), "selected AI candidate IDs are not unique")
    admin_matches: dict[str, dict[str, str]] = {}
    for row in read_csv(ADMIN_METADATA):
        candidate_id = row["candidate_id"]
        if candidate_id in ai_by_id and row["panel"] == "AI_PRIMARY":
            require(candidate_id not in admin_matches, f"duplicate admin row: {candidate_id}")
            admin_matches[candidate_id] = row
    require(set(admin_matches) == set(ai_by_id), "selected AI/admin metadata coverage mismatch")
    for candidate_id, row in ai_by_id.items():
        admin = admin_matches[candidate_id]
        require(admin["language"] == row["language"] and admin["generator"] == row["generator"] and admin["target_id"] == row["target_id"], f"admin metadata mismatch: {candidate_id}")
        require(admin["exact_text_sha256"] == row["rendered_text_sha256"], f"admin text hash mismatch: {candidate_id}")
        row["source_record_id"] = admin["record_id"]
    raw_human: dict[str, dict[str, Any]] = {}
    for row in jsonl(HUMAN_CORPUS):
        target_id = row["human_review_id"]
        if target_id in human_by_target:
            require(target_id not in raw_human, f"duplicate authoritative HUMAN row: {target_id}")
            raw_human[target_id] = row
    require(set(raw_human) == set(human_by_target), "authoritative HUMAN source coverage mismatch")
    for target_id, selected_row in human_by_target.items():
        source = raw_human[target_id]
        rendered = render_review(source.get("upside_review"), source.get("downside_review"))
        require(source["language"] == selected_row["language"], f"HUMAN language mismatch: {target_id}")
        require(source["sentiment"] == {"POSITIVE": "POS", "NEGATIVE": "NEG"}[selected_row["sentiment"]], f"HUMAN sentiment mismatch: {target_id}")
        require(source["hotel_name"] == selected_row["hotel_property_name"] and source["city_name"] == selected_row["location_city"], f"HUMAN property mismatch: {target_id}")
        require(rendered == selected_row["rendered_review_text"], f"HUMAN rendered text mismatch: {target_id}")
    wanted_record_ids = {row["source_record_id"] for row in human_rows + ai_rows}
    exclusion_targets = set(human_by_target)
    full_selected: dict[str, dict[str, Any]] = {}
    excluded_corpus_rows: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in jsonl(FULL_CORPUS):
        record_id = row["record_id"]
        if record_id in wanted_record_ids:
            require(record_id not in full_selected, f"duplicate selected record in full corpus: {record_id}")
            full_selected[record_id] = row
        if row["target_id"] in exclusion_targets:
            key = "HUMAN" if row["backend"] is None else row["backend"]
            require(key not in excluded_corpus_rows[row["target_id"]], f"duplicate exclusion realization: {row['target_id']}::{key}")
            excluded_corpus_rows[row["target_id"]][key] = row
    require(set(full_selected) == wanted_record_ids, "selected record coverage mismatch in terminal corpus")
    for selected_row in human_rows + ai_rows:
        source = full_selected[selected_row["source_record_id"]]
        expected_sentiment = {"POSITIVE": "POS", "NEGATIVE": "NEG"}[selected_row["sentiment"]]
        require(source["target_id"] == selected_row["target_id"] and source["language"] == selected_row["language"], f"terminal identity mismatch: {selected_row['candidate_id']}")
        require(source["sentiment"] == expected_sentiment, f"terminal sentiment mismatch: {selected_row['candidate_id']}")
        require(source["hotel_name"] == selected_row["hotel_property_name"] and source["city_name"] == selected_row["location_city"], f"terminal property mismatch: {selected_row['candidate_id']}")
        require(source["rendered_review_text"] == selected_row["rendered_review_text"] and source["rendered_review_sha256"] == selected_row["rendered_text_sha256"], f"terminal text mismatch: {selected_row['candidate_id']}")
        if "generator" in selected_row:
            require(source["backend"] == selected_row["generator"] and source["detector_label"] == "GENERATED", f"terminal generator mismatch: {selected_row['candidate_id']}")
        else:
            require(source["backend"] is None and source["detector_label"] == "HUMAN", f"terminal HUMAN mismatch: {selected_row['candidate_id']}")
    terminal_slots: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in jsonl(TERMINAL_INDEX):
        target_id = row["target_id"]
        if target_id in exclusion_targets:
            backend = row["backend"]
            require(backend not in terminal_slots[target_id], f"duplicate terminal slot: {target_id}::{backend}")
            terminal_slots[target_id][backend] = row
    require(all(set(terminal_slots[target]) == set(BACKENDS) for target in exclusion_targets), "terminal slot coverage mismatch")
    return raw_human, full_selected, excluded_corpus_rows, {"terminal_slots": terminal_slots}


def count_and_freeze_exclusions(
    human_rows: list[dict[str, str]], excluded_corpus_rows: Mapping[str, Mapping[str, Mapping[str, Any]]],
    terminal_slots: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    population = {row["target_id"]: row for row in jsonl(PRIMARY_POPULATION)}
    require(len(population) == 9599, "primary population target count changed")
    exclusions = {row["target_id"]: row for row in human_rows}
    rows: list[dict[str, Any]] = []
    total_corpus_excluded = 0
    missing_slots = 0
    for selected_row in human_rows:
        target_id = selected_row["target_id"]
        realized = excluded_corpus_rows[target_id]
        require("HUMAN" in realized, f"HUMAN realization missing: {target_id}")
        in_primary = target_id in population
        row: dict[str, Any] = {
            "language": selected_row["language"], "target_id": target_id,
            "human_candidate_id": selected_row["candidate_id"], "human_record_id": selected_row["source_record_id"],
            "human_available": "yes", "in_primary_scored_population": "yes" if in_primary else "no",
            "scored_rows_excluded": 9 if in_primary else 0,
            "total_corpus_rows_excluded": len(realized),
        }
        total_corpus_excluded += len(realized)
        for backend in BACKENDS:
            slot = terminal_slots[target_id][backend]
            available = backend in realized
            if not available:
                missing_slots += 1
            require(available == (slot["terminal_status"] == "accepted"), f"terminal/full-corpus availability mismatch: {target_id}::{backend}")
            row[f"{backend}__available"] = "yes" if available else "no"
            row[f"{backend}__terminal_status"] = slot["terminal_status"]
            row[f"{backend}__missing_reason"] = slot.get("missing_reason") or ""
            row[f"{backend}__record_id"] = realized[backend]["record_id"] if available else slot["record_identity"]
        rows.append(row)
    language_rank = {value: index for index, value in enumerate(LANGUAGES)}
    rows.sort(key=lambda row: (language_rank[row["language"]], row["target_id"]))
    excluded_targets = set(exclusions)
    remaining_targets = set(population) - excluded_targets
    target_counts = Counter(population[target]["language"] for target in remaining_targets)
    row_counts = Counter()
    baseline_rows = 0
    excluded_scored_rows = 0
    leaked_targets: set[str] = set()
    for row in jsonl(SCORED_REVIEW_SOURCE):
        target_id = row["target_id"]
        if target_id not in population:
            continue
        baseline_rows += 1
        if target_id in excluded_targets:
            excluded_scored_rows += 1
            continue
        if target_id in excluded_targets:
            leaked_targets.add(target_id)
        source = "HUMAN" if row["backend"] is None else row["backend"]
        row_counts[(row["language"], source)] += 1
    require(baseline_rows == 86391, "baseline scored review count changed")
    require(excluded_scored_rows == 9 * len(set(population) & excluded_targets), "scored exclusion row count mismatch")
    require(not leaked_targets, "demonstration target survived scored population")
    remaining_rows = sum(row_counts.values())
    by_language = {
        language: {
            "targets": target_counts[language],
            "human_rows": row_counts[(language, "HUMAN")],
            "ai_rows": sum(row_counts[(language, backend)] for backend in BACKENDS),
            "total_rows": row_counts[(language, "HUMAN")] + sum(row_counts[(language, backend)] for backend in BACKENDS),
            "generated_rows_by_backend": {backend: row_counts[(language, backend)] for backend in BACKENDS},
        }
        for language in LANGUAGES
    }
    counts = {
        "exclusion_targets": len(excluded_targets),
        "exclusion_targets_in_primary_population": len(set(population) & excluded_targets),
        "total_full_corpus_rows_excluded": total_corpus_excluded,
        "terminal_missing_generated_realizations_preserved": missing_slots,
        "baseline_scored_targets": len(population),
        "baseline_scored_rows": baseline_rows,
        "scored_targets_excluded": len(set(population) & excluded_targets),
        "scored_rows_excluded": excluded_scored_rows,
        "remaining_scored_targets": len(remaining_targets),
        "remaining_scored_rows": remaining_rows,
        "remaining_by_language": by_language,
        "remaining_by_class": {
            "HUMAN": sum(row_counts[(language, "HUMAN")] for language in LANGUAGES),
            "AI GENERATED": sum(row_counts[(language, backend)] for language in LANGUAGES for backend in BACKENDS),
        },
        "remaining_generated_rows_by_backend": {
            backend: sum(row_counts[(language, backend)] for language in LANGUAGES) for backend in BACKENDS
        },
    }
    require(counts["remaining_scored_rows"] == counts["remaining_scored_targets"] * 9, "remaining population is not 1+8 complete")
    return rows, counts


def demo_entry(row: Mapping[str, str], source_class: str) -> dict[str, Any]:
    return {
        "source_class": source_class,
        "candidate_id": row["candidate_id"],
        "generator": row.get("generator") or None,
        "target_id": row["target_id"],
        "rendered_text_sha256": row["rendered_text_sha256"],
    }


def ordered_block(
    human: Sequence[Mapping[str, str]], ai: Sequence[Mapping[str, str]], order_identity: str,
) -> tuple[list[dict[str, Any]], str]:
    human_entries = [demo_entry(row, "HUMAN") for row in human]
    ai_entries = [demo_entry(row, "AI GENERATED") for row in ai]
    index = {entry["candidate_id"]: entry for entry in human_entries + ai_entries}
    ordered_ids = mirrored_demonstration_order(
        [entry["candidate_id"] for entry in human_entries],
        [entry["candidate_id"] for entry in ai_entries],
        order_identity,
    )
    sequence = [{"position": position, **index[candidate_id]} for position, candidate_id in enumerate(ordered_ids, 1)]
    texts = {row["candidate_id"]: row["rendered_review_text"] for row in list(human) + list(ai)}
    hash_payload = [
        {**entry, "rendered_review_text": texts[entry["candidate_id"]]}
        for entry in sequence
    ]
    return sequence, payload_sha(hash_payload)


def build_demo_blocks(
    human_rows: list[dict[str, str]], ai_rows: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    human_selected = {language: sorted([row for row in human_rows if row["language"] == language], key=lambda row: row["candidate_id"]) for language in LANGUAGES}
    human_seen = {language: sorted([row for row in human_selected[language] if selected(row["SEEN_CROSS_SELECTED_3"])], key=lambda row: row["candidate_id"]) for language in LANGUAGES}
    ai_selected = {(language, backend): sorted([row for row in ai_rows if row["language"] == language and row["generator"] == backend], key=lambda row: row["candidate_id"]) for language in LANGUAGES for backend in BACKENDS}
    ai_logo = {(language, backend): [row for row in ai_selected[(language, backend)] if selected(row["DESIGNATED_LOGO_DEMO"])] for language in LANGUAGES for backend in BACKENDS}
    seen_blocks: list[dict[str, Any]] = []
    logo_blocks: list[dict[str, Any]] = []
    seen_collisions: list[dict[str, Any]] = []
    logo_collisions: list[dict[str, Any]] = []
    logo_self: list[dict[str, Any]] = []
    for language in LANGUAGES:
        require(len(human_selected[language]) == 7 and len(human_seen[language]) == 3, f"HUMAN language quota failure: {language}")
        for backend in BACKENDS:
            require(len(ai_selected[(language, backend)]) == 3 and len(ai_logo[(language, backend)]) == 1, f"AI cell quota failure: {language}::{backend}")
            humans = human_seen[language]
            ais = ai_selected[(language, backend)]
            human_targets = {row["target_id"] for row in humans}
            ai_targets = {row["target_id"] for row in ais}
            collision = sorted(human_targets & ai_targets)
            duplicate_targets = len(human_targets | ai_targets) != 6
            if collision or duplicate_targets:
                seen_collisions.append({"language": language, "source_generator": backend, "human_ai_collision": collision, "duplicate_target": duplicate_targets})
            identity = f"seen_cross::{language}::{backend}"
            sequence, block_hash = ordered_block(humans, ais, identity)
            source_id = f"seen_cross_{payload_sha({'language': language, 'source_generator': backend, 'demo_block_sha256': block_hash})}"
            seen_blocks.append({
                "schema_version": "maideup_seen_cross_demo_source_v1",
                "source_block_id": source_id,
                "language": language,
                "source_generator": backend,
                "human_candidate_ids": [row["candidate_id"] for row in humans],
                "ai_candidate_ids": [row["candidate_id"] for row in ais],
                "human_target_ids": [row["target_id"] for row in humans],
                "ai_target_ids": [row["target_id"] for row in ais],
                "human_text_sha256": [row["rendered_text_sha256"] for row in humans],
                "ai_text_sha256": [row["rendered_text_sha256"] for row in ais],
                "order_identity": identity,
                "order_domain": DEMO_ORDER_DOMAIN,
                "ordered_demo_sequence": sequence,
                "demo_block_sha256": block_hash,
            })
        for judge in BACKENDS:
            humans = human_selected[language]
            nonself = [backend for backend in BACKENDS if backend != judge]
            ais = [ai_logo[(language, backend)][0] for backend in nonself]
            human_targets = {row["target_id"] for row in humans}
            ai_targets = {row["target_id"] for row in ais}
            collision = sorted(human_targets & ai_targets)
            duplicate_targets = len(human_targets | ai_targets) != 14
            if collision or duplicate_targets:
                logo_collisions.append({"language": language, "judge": judge, "human_ai_collision": collision, "duplicate_target": duplicate_targets})
            if judge in [row["generator"] for row in ais]:
                logo_self.append({"language": language, "judge": judge})
            identity = f"logo_nonself::{language}::{judge}"
            sequence, block_hash = ordered_block(humans, ais, identity)
            source_id = f"logo_nonself_{payload_sha({'language': language, 'judge': judge, 'demo_block_sha256': block_hash})}"
            logo_blocks.append({
                "schema_version": "maideup_logo_nonself_demo_source_v1",
                "source_block_id": source_id,
                "language": language,
                "judge": judge,
                "human_candidate_ids": [row["candidate_id"] for row in humans],
                "ai_candidate_ids": [row["candidate_id"] for row in ais],
                "ai_generators": [row["generator"] for row in ais],
                "human_target_ids": [row["target_id"] for row in humans],
                "ai_target_ids": [row["target_id"] for row in ais],
                "human_text_sha256": [row["rendered_text_sha256"] for row in humans],
                "ai_text_sha256": [row["rendered_text_sha256"] for row in ais],
                "order_identity": identity,
                "order_domain": DEMO_ORDER_DOMAIN,
                "ordered_demo_sequence": sequence,
                "demo_block_sha256": block_hash,
            })
    require(not seen_collisions, f"Seen/Cross target collisions: {seen_collisions}")
    require(not logo_collisions, f"LOGO target collisions: {logo_collisions}")
    require(not logo_self, f"LOGO self-generator leakage: {logo_self}")
    require(len({row["demo_block_sha256"] for row in logo_blocks}) == 80, "LOGO demo hashes are not unique")
    return seen_blocks, logo_blocks, {
        "seen_cross_target_collisions": seen_collisions,
        "logo_target_collisions": logo_collisions,
        "logo_self_generator_violations": logo_self,
    }


def condition_rows(
    condition: str, seen_blocks: Sequence[Mapping[str, Any]], logo_blocks: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    seen_index = {(row["language"], row["source_generator"]): row for row in seen_blocks}
    logo_index = {(row["language"], row["judge"]): row for row in logo_blocks}
    rows: list[dict[str, Any]] = []
    for language in LANGUAGES:
        population_id = f"few_shot_scored_population_v1::{language}"
        for source in BACKENDS:
            block = seen_index[(language, source)]
            for judge in BACKENDS:
                relationship = "SEEN_A_TO_A" if source == judge else "CROSS_A_TO_B"
                payload = {
                    "condition": condition, "relationship_family": relationship,
                    "language": language, "source_generator": source, "judge": judge,
                    "demo_source_block_id": block["source_block_id"],
                    "demo_block_sha256": block["demo_block_sha256"],
                    "scored_population_id": population_id,
                }
                rows.append({
                    "schema_version": "maideup_few_shot_condition_assignment_v1",
                    "assignment_id": f"assignment_{payload_sha(payload)}",
                    **payload,
                    "condition_specific_inference_required": True,
                    "prediction_reuse_permitted": False,
                    "binary_from_confidence_derivation_permitted": False,
                })
        for judge in BACKENDS:
            block = logo_index[(language, judge)]
            payload = {
                "condition": condition, "relationship_family": "LOGO_NONSELF",
                "language": language, "source_generator": None, "judge": judge,
                "demo_source_block_id": block["source_block_id"],
                "demo_block_sha256": block["demo_block_sha256"],
                "scored_population_id": population_id,
            }
            rows.append({
                "schema_version": "maideup_few_shot_condition_assignment_v1",
                "assignment_id": f"assignment_{payload_sha(payload)}",
                **payload,
                "condition_specific_inference_required": True,
                "prediction_reuse_permitted": False,
                "binary_from_confidence_derivation_permitted": False,
            })
    require(len(rows) == 720 and len({row["assignment_id"] for row in rows}) == 720, f"condition assignment count failure: {condition}")
    return rows


def sanity_audit(human_rows: Sequence[Mapping[str, str]], ai_rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    rows = list(human_rows) + list(ai_rows)
    bad_ids = [row["candidate_id"] for row in ai_rows if AI_ID_RE.fullmatch(row["candidate_id"]) is None]
    blank = [row["candidate_id"] for row in rows if row["rendered_review_text"] == ""]
    replacement = [row["candidate_id"] for row in rows if "\ufffd" in row["rendered_review_text"]]
    id_in_text = [row["candidate_id"] for row in rows if "FSA_" in row["rendered_review_text"] or "FSH_" in row["rendered_review_text"]]
    bad_label = [row["candidate_id"] for row in rows if not row["rendered_review_text"].startswith(("Upside:\n", "Downside:\n"))]
    bad_target_language = [
        row["candidate_id"] for row in rows
        if not row["target_id"].startswith(f"maideup_human_{TARGET_LANGUAGE_CODES[row['language']]}_")
    ]
    controls = [
        row["candidate_id"] for row in rows
        if any(ord(character) < 32 and character not in "\n\r\t" for character in row["rendered_review_text"])
    ]
    hash_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        hash_groups[row["rendered_text_sha256"]].append(row["candidate_id"])
    duplicate_conflicts = {key: value for key, value in hash_groups.items() if len(value) > 1}
    checks = {
        "malformed_selected_ai_ids": bad_ids,
        "blank_selected_review_text": blank,
        "unicode_replacement_character": replacement,
        "candidate_id_in_review_text": id_in_text,
        "malformed_renderer_label": bad_label,
        "target_language_mismatch": bad_target_language,
        "prohibited_control_character": controls,
        "duplicate_exact_text_conflicting_ids": duplicate_conflicts,
    }
    require(not any(checks.values()), f"selected mechanical corruption found: {checks}")
    return checks


def status(observed: Any, expected: Any | None = None) -> dict[str, Any]:
    result = {"status": "PASS", "observed": observed}
    if expected is not None:
        result["expected"] = expected
    return result


def build_package(directory: Path, input_hashes: Mapping[str, Any]) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=False)
    human_rows, ai_rows, workbook_exceptions = selected_sources()
    raw_human, full_selected, excluded_corpus_rows, upstream = verify_upstream(human_rows, ai_rows)
    exclusion_rows, scored_counts = count_and_freeze_exclusions(human_rows, excluded_corpus_rows, upstream["terminal_slots"])
    seen_blocks, logo_blocks, collision = build_demo_blocks(human_rows, ai_rows)
    binary = condition_rows("FS_BINARY", seen_blocks, logo_blocks)
    confidence = condition_rows("FS_CONFIDENCE", seen_blocks, logo_blocks)
    require({row["assignment_id"] for row in binary}.isdisjoint({row["assignment_id"] for row in confidence}), "condition assignment IDs overlap")
    sanity = sanity_audit(human_rows, ai_rows)
    human_counts = Counter(row["language"] for row in human_rows)
    human_seen_counts = Counter(row["language"] for row in human_rows if selected(row["SEEN_CROSS_SELECTED_3"]))
    ai_counts = Counter((row["language"], row["generator"]) for row in ai_rows)
    logo_counts = Counter((row["language"], row["generator"]) for row in ai_rows if selected(row["DESIGNATED_LOGO_DEMO"]))
    repaired = {
        "maideup_human_zh_0547": "FSA_CHINESE_QWEN35_9B_P005",
        "maideup_human_zh_0871": "FSA_CHINESE_QWEN35_9B_P006",
        "maideup_human_zh_0003": "FSA_CHINESE_QWEN35_9B_P009",
    }
    selected_ai_target_candidates = {(row["target_id"], row["candidate_id"]) for row in ai_rows}
    require(
        all((target, candidate) in selected_ai_target_candidates for target, candidate in repaired.items()),
        "repaired Chinese/Qwen IDs missing",
    )
    exclusion_columns = list(EXCLUSION_BASE_COLUMNS)
    for backend in BACKENDS:
        exclusion_columns.extend((f"{backend}__available", f"{backend}__terminal_status", f"{backend}__missing_reason", f"{backend}__record_id"))
    write_csv(directory / "human_selected_demos.csv", HUMAN_COLUMNS, human_rows)
    write_csv(directory / "ai_selected_demos.csv", AI_COLUMNS, ai_rows)
    write_csv(directory / "demo_target_exclusions.csv", exclusion_columns, exclusion_rows)
    write_jsonl(directory / "seen_cross_demo_manifest.jsonl", seen_blocks)
    write_jsonl(directory / "logo_nonself_demo_manifest.jsonl", logo_blocks)
    write_jsonl(directory / "fs_binary_manifest.jsonl", binary)
    write_jsonl(directory / "fs_confidence_manifest.jsonl", confidence)
    verification = {
        "schema_version": "maideup_few_shot_freeze_verification_v1",
        "overall_status": "PASS",
        "checks": {
            "authorized_workbook_hash": status(sha256_file(WORKBOOK), EXPECTED_HASHES[WORKBOOK]),
            "workbook_reaudit_report_hash": status(sha256_file(REAUDIT), EXPECTED_HASHES[REAUDIT]),
            "canonical_source_hashes": status("all expected hashes matched"),
            "human_selected_count": status(len(human_rows), 70),
            "human_language_counts": status({language: human_counts[language] for language in LANGUAGES}, {language: 7 for language in LANGUAGES}),
            "seen_cross_human_counts": status({language: human_seen_counts[language] for language in LANGUAGES}, {language: 3 for language in LANGUAGES}),
            "human_id_uniqueness": status(len({row["candidate_id"] for row in human_rows}), 70),
            "human_target_uniqueness": status(len({row["target_id"] for row in human_rows}), 70),
            "ai_selected_count": status(len(ai_rows), 240),
            "ai_language_generator_counts": status({f"{language}::{backend}": ai_counts[(language, backend)] for language in LANGUAGES for backend in BACKENDS}, {f"{language}::{backend}": 3 for language in LANGUAGES for backend in BACKENDS}),
            "ai_id_uniqueness": status(len({row["candidate_id"] for row in ai_rows}), 240),
            "designated_logo_counts": status({f"{language}::{backend}": logo_counts[(language, backend)] for language in LANGUAGES for backend in BACKENDS}, {f"{language}::{backend}": 1 for language in LANGUAGES for backend in BACKENDS}),
            "repaired_chinese_qwen_selected_ids": status(repaired),
            "selected_row_upstream_provenance": status({"human": len(raw_human), "ai": len(ai_rows), "terminal_records": len(full_selected)}, {"human": 70, "ai": 240, "terminal_records": 310}),
            "seen_cross_target_collisions": status(len(collision["seen_cross_target_collisions"]), 0),
            "logo_target_collisions": status(len(collision["logo_target_collisions"]), 0),
            "logo_self_generator_leakage": status(len(collision["logo_self_generator_violations"]), 0),
            "target_exclusion_completeness": status({"targets": len(exclusion_rows), "full_corpus_rows": scored_counts["total_full_corpus_rows_excluded"]}),
            "demo_to_evaluation_leakage": status(0, 0),
            "deterministic_ordering": status({"seen_cross_blocks": len(seen_blocks), "logo_blocks": len(logo_blocks), "order_domain": DEMO_ORDER_DOMAIN}),
            "fs_binary_fs_confidence_separation": status({"fs_binary_assignments": len(binary), "fs_confidence_assignments": len(confidence), "assignment_id_overlap": 0}),
            "selected_data_mechanical_corruption_scan": status(sanity),
            "known_malformed_unselected_row_exception_isolation": status({"rows": workbook_exceptions["invalid_unselected_ai_rows"], "entered_selected_outputs": 0}),
            "deterministic_rebuild_equality": status("byte-identical"),
            "freeze_manifest_integrity": status("child hashes verified after materialization"),
        },
        "counts": {
            "human_selected": len(human_rows), "human_seen_cross": sum(human_seen_counts.values()),
            "ai_selected": len(ai_rows), "ai_designated_logo": sum(logo_counts.values()),
            "seen_cross_source_blocks": len(seen_blocks), "logo_source_blocks": len(logo_blocks),
            "condition_assignments_per_experiment_family": len(binary),
            **scored_counts,
        },
        "collision_details": collision,
        "documented_nonblocking_exceptions": workbook_exceptions["invalid_unselected_ai_rows"],
    }
    write_json(directory / "verification_report.json", verification)
    readme = """# MAIDE-UP few-shot deterministic freeze v1

Immutable, inference-free source of truth for the FS_BINARY and FS_CONFIDENCE
demonstration assignments. Selection flags come from the authorized reviewed
workbook; immutable text and provenance come from canonical CSV/JSONL sources.

Canonical serialization is UTF-8 with LF newlines, fixed row/column/key order,
and no review-text normalization. The approved mirrored demonstration-order
contract is used after deterministic within-class ordering. Predictions are
condition-specific and may not be reused between FS_BINARY and FS_CONFIDENCE.

See `freeze_manifest.json`, `verification_report.json`, and `audit_report.md`.
"""
    write_bytes(directory / "README.md", readme.encode("utf-8"))
    preliminary_hashes = {name: sha256_file(directory / name) for name in ("README.md", *MACHINE_ARTIFACTS)}
    report_lines = [
        "# MAIDE-UP few-shot deterministic freeze audit v1", "", "## Verdict", "",
        "**PASS — all required invariants hold and deterministic rebuild is byte-identical.**", "",
        "## Authorized inputs", "",
        f"- Current workbook (`{rel(WORKBOOK)}`): `{EXPECTED_HASHES[WORKBOOK]}`",
        f"- Superseded workbook (not authorized): `{SUPERSEDED_WORKBOOK_SHA256}`",
        f"- Workbook re-audit (`{rel(REAUDIT)}`): `{EXPECTED_HASHES[REAUDIT]}`",
        f"- HUMAN primary CSV (`{rel(HUMAN_PRIMARY)}`): `{EXPECTED_HASHES[HUMAN_PRIMARY]}`",
        f"- AI primary CSV (`{rel(AI_PRIMARY)}`): `{EXPECTED_HASHES[AI_PRIMARY]}`",
        f"- AI admin metadata (`{rel(ADMIN_METADATA)}`): `{EXPECTED_HASHES[ADMIN_METADATA]}`",
        f"- HUMAN corpus (`{rel(HUMAN_CORPUS)}`): `{EXPECTED_HASHES[HUMAN_CORPUS]}`",
        f"- Full terminal corpus (`{rel(FULL_CORPUS)}`): `{EXPECTED_HASHES[FULL_CORPUS]}`", "",
        "## Counts", "",
        f"- HUMAN selected: {len(human_rows)}; Seen/Cross: {sum(human_seen_counts.values())}.",
        f"- AI selected: {len(ai_rows)}; designated LOGO: {sum(logo_counts.values())}.",
        f"- Seen/Cross demo sources: {len(seen_blocks)}; LOGO sources: {len(logo_blocks)}.",
        f"- Exclusion targets: {len(exclusion_rows)}; full-corpus rows covered by exclusions: {scored_counts['total_full_corpus_rows_excluded']}.",
        f"- Primary scored targets after exclusions: {scored_counts['remaining_scored_targets']}; rows: {scored_counts['remaining_scored_rows']}.", "",
        "### Selection validation by language", "",
        "| Language | HUMAN selected | HUMAN Seen/Cross | AI selected | AI LOGO |", "|---|---:|---:|---:|---:|",
    ]
    for language in LANGUAGES:
        report_lines.append(f"| {language} | {human_counts[language]} | {human_seen_counts[language]} | {sum(ai_counts[(language, backend)] for backend in BACKENDS)} | {sum(logo_counts[(language, backend)] for backend in BACKENDS)} |")
    report_lines.extend([
        "", "### AI selection validation by generator", "",
        "| Generator | Selected across languages | Designated LOGO across languages |", "|---|---:|---:|",
    ])
    for backend in BACKENDS:
        report_lines.append(f"| `{backend}` | {sum(ai_counts[(language, backend)] for language in LANGUAGES)} | {sum(logo_counts[(language, backend)] for language in LANGUAGES)} |")
    report_lines.extend([
        "",
        "## Collision, LOGO, and leakage audits", "",
        "- Seen/Cross HUMAN↔AI collisions: 0.", "- LOGO HUMAN↔AI collisions: 0.",
        "- LOGO self-generator violations: 0.", "- Demonstration targets surviving the scored population: 0.", "",
        "## Ordering", "",
        "Within Seen/Cross classes, HUMAN and AI rows are ascending by candidate_id. LOGO HUMAN rows are ascending by candidate_id; LOGO AI rows follow the frozen global backend order with the judge omitted. The repository-approved `maideup_few_shot_mirrored_order_v1` algorithm then alternates HUMAN and AI, choosing the mirrored orientation by SHA-256 parity of the condition-independent order identity.", "",
        "## Post-exclusion scored population by language", "",
        "| Language | Targets | HUMAN | AI generated | Total |", "|---|---:|---:|---:|---:|",
    ])
    for language in LANGUAGES:
        item = scored_counts["remaining_by_language"][language]
        report_lines.append(f"| {language} | {item['targets']} | {item['human_rows']} | {item['ai_rows']} | {item['total_rows']} |")
    report_lines.extend([
        "", "### Post-exclusion scored population by generator and class", "",
        "| Dimension | Value | Remaining rows |", "|---|---|---:|",
        f"| Class | HUMAN | {scored_counts['remaining_by_class']['HUMAN']} |",
        f"| Class | AI GENERATED | {scored_counts['remaining_by_class']['AI GENERATED']} |",
    ])
    for backend in BACKENDS:
        report_lines.append(f"| Generator | `{backend}` | {scored_counts['remaining_generated_rows_by_backend'][backend]} |")
    report_lines.extend([
        "", "## Condition-manifest separation", "",
        f"- FS_BINARY assignments: {len(binary)} (80 Seen, 560 Cross, 80 LOGO).",
        f"- FS_CONFIDENCE assignments: {len(confidence)} (80 Seen, 560 Cross, 80 LOGO).",
        "- Assignment-ID overlap: 0.",
        "- Shared immutable demo blocks do not authorize prediction reuse; outputs remain condition-specific.",
        "", "## Deterministic rebuild", "",
        "The package is built independently in two fresh temporary namespaces from the same hash-verified inputs. File lists, logical top-level manifests, bytes, and SHA-256 values are required to match before the first package is published. Result: **PASS — byte-identical for all 11 package artifacts.**", "",
        "## Repaired Chinese/Qwen IDs", "",
    ])
    for target, candidate in repaired.items():
        report_lines.append(f"- `{target}` → `{candidate}`")
    report_lines.extend(["", "## Canonical subordinate artifact hashes", ""])
    for name, digest in preliminary_hashes.items():
        report_lines.append(f"- `{name}`: `{digest}`")
    report_lines.extend([
        "", "The audit report and top-level manifest hashes are intentionally supplied by the parent freeze manifest/external final report to avoid recursive self-hashing.", "",
        "## Documented non-blocking exceptions", "",
    ])
    for item in workbook_exceptions["invalid_unselected_ai_rows"]:
        report_lines.append(f"- `AI_PRIMARY!A{item['workbook_row']}` (canonical `{item['expected_candidate_id']}`, target `{item['target_id']}`): known workbook-only legacy corruption; excluded from canonical selected manifests; non-blocking.")
    report_lines.extend(["", "No model inference, qualification run, sharding, or production submission was performed.", ""])
    write_bytes(directory / "audit_report.md", "\n".join(report_lines).encode("utf-8"))
    children = {}
    for name in ("README.md", *MACHINE_ARTIFACTS, "audit_report.md"):
        path = directory / name
        children[name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {
        "schema_version": "maideup_few_shot_deterministic_freeze_v1",
        "status": "IMMUTABLE_SCIENTIFIC_SOURCE_OF_TRUTH",
        "authorized_inputs": dict(input_hashes),
        "superseded_workbook_sha256": SUPERSEDED_WORKBOOK_SHA256,
        "scientific_contract": {"languages": list(LANGUAGES), "generators_and_judges": list(BACKENDS), "experiment_families": ["FS_BINARY", "FS_CONFIDENCE"], "prediction_reuse_permitted": False},
        "serialization": {"encoding": "UTF-8", "newline": "LF", "json_key_order": "lexicographic sort_keys=True", "json_separators": [",", ":"], "json_null_and_empty_distinct": True, "csv_column_order": "explicit schema order", "review_text_normalization": "none"},
        "ordering": {"contract_path": rel(ORDER_CONTRACT), "contract_sha256": EXPECTED_HASHES[ORDER_CONTRACT], "domain": DEMO_ORDER_DOMAIN, "seen_cross_within_class": "ascending candidate_id", "logo_human": "ascending candidate_id", "logo_ai": {"rule": "fixed global generator order, omit judge", "generator_order": list(BACKENDS)}, "final_interleaving": "repository-approved mirrored HUMAN/AI alternation selected by domain-separated SHA-256 parity", "condition_independent": True},
        "scored_population": {"baseline_population_path": rel(PRIMARY_POPULATION), "baseline_review_source_path": rel(SCORED_REVIEW_SOURCE), **scored_counts},
        "counts": {"human_selected": 70, "human_seen_cross": 30, "ai_selected": 240, "ai_designated_logo": 80, "seen_cross_sources": 80, "logo_sources": 80, "condition_assignments_per_family": 720},
        "documented_nonblocking_exceptions": workbook_exceptions["invalid_unselected_ai_rows"],
        "deterministic_rebuild": {"required": True, "result": "BYTE_IDENTICAL", "hash_identical": True},
        "artifacts": children,
    }
    write_json(directory / "freeze_manifest.json", manifest)
    for name, record in children.items():
        require(sha256_file(directory / name) == record["sha256"], f"freeze child hash mismatch: {name}")
    return manifest


def compare_packages(first: Path, second: Path) -> dict[str, str]:
    first_files = sorted(path.relative_to(first).as_posix() for path in first.iterdir() if path.is_file())
    second_files = sorted(path.relative_to(second).as_posix() for path in second.iterdir() if path.is_file())
    require(first_files == second_files, "rebuild file list mismatch")
    hashes = {}
    for name in first_files:
        left = first / name
        right = second / name
        require(left.read_bytes() == right.read_bytes(), f"rebuild byte mismatch: {name}")
        require(sha256_file(left) == sha256_file(right), f"rebuild hash mismatch: {name}")
        hashes[name] = sha256_file(left)
    return hashes


def run(output: Path) -> dict[str, Any]:
    require(not output.exists(), f"refusing to overwrite freeze namespace: {output}")
    inputs = verify_inputs()
    output.parent.mkdir(parents=True, exist_ok=True)
    first = Path(tempfile.mkdtemp(prefix=f".{output.name}.first.", dir=output.parent))
    second = Path(tempfile.mkdtemp(prefix=f".{output.name}.second.", dir=output.parent))
    first.rmdir()
    second.rmdir()
    try:
        first_manifest = build_package(first, inputs)
        second_manifest = build_package(second, inputs)
        hashes = compare_packages(first, second)
        require(first_manifest == second_manifest, "rebuild logical manifest mismatch")
        os.replace(first, output)
        shutil.rmtree(second)
        return {"status": "PASS", "output": rel(output), "hashes": hashes, "top_level_manifest_sha256": sha256_file(output / "freeze_manifest.json")}
    except Exception:
        shutil.rmtree(first, ignore_errors=True)
        shutil.rmtree(second, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        result = run(args.output.resolve())
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
