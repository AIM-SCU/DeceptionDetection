#!/usr/bin/env python3
"""Stream frozen confidence analysis views and raw attempts into E2 rows.

No calibration metric or bin assignment is performed.  The Step-2 views are
the frozen assigned-population universe; raw attempts supply response evidence.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sqlite3
import subprocess
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from maideup_llm_judge_protocol_v1 import BACKENDS, LANGUAGES, parse_judge_response
from maideup_llm_judge_serialization_v2 import SerializationV2Error, classify_serialization

E1 = ROOT / "data/evaluation/maideup_calibration_step_e1_v1"
E1B = ROOT / "data/evaluation/maideup_calibration_step_e1b_v1"
STEP2 = ROOT / "data/evaluation/maideup_heatmap_step2_v1"
OUT = ROOT / "data/evaluation/maideup_calibration_step_e2_v1"
CONDITIONS = ("ZS_CONFIDENCE", "FS_CONFIDENCE")
LABELS = {"HUMAN", "AI GENERATED"}
REGIMES = {"SEEN", "CROSS", "LOGO"}
FIELDS = [
    "canonical_key", "condition", "source_artifact", "source_sha256", "source_row_key",
    "source_line_number", "call_id", "request_id", "source_attempt_id", "assignment_id",
    "condition_pair_id", "target_id", "review_id", "regime", "language", "truth_label",
    "positive_class", "evaluated_or_target_backend", "judge_backend", "source_backend",
    "demonstration_source_backend", "cell_row_backend", "cell_col_backend",
    "relationship_family", "demo_source_block_id", "demo_source_block_sha256",
    "predicted_label_raw", "predicted_label_canonical", "raw_confidence",
    "raw_confidence_representation", "normalized_top_label_confidence",
    "prediction_correct", "terminal_status", "parser_status", "valid_prediction",
    "invalid_reason", "raw_response_sha256", "confidence_semantics_version",
    "calibration_contract_version", "population_allocation_provenance",
]


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checked_file(relative_path: str, expected_sha256: str) -> Path:
    path = ROOT / relative_path
    require(path.is_file(), f"missing frozen source: {relative_path}")
    require(sha256_file(path) == expected_sha256, f"frozen SHA-256 mismatch: {relative_path}")
    return path


def canonical_key(row: dict[str, str]) -> str:
    values = [row["condition"], row["analysis_regime"], row["source_record_id"]]
    if row["condition"] == "ZS_CONFIDENCE":
        values.append(row["cell_row_backend"] or None)
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))


class JsonNumber(str):
    """Keep the exact JSON number token separately from parsed float values."""


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate raw-response key: {key}")
        result[key] = value
    return result


def raw_fields(raw_response: Any, *, valid: bool) -> tuple[str | None, str | None, str | None]:
    """Return raw label, numeric value text, and exact JSON number token.

    For invalid responses the extraction is best effort evidence only. A parsed
    raw label or number is never promoted into a valid canonical prediction.
    """
    if not isinstance(raw_response, str):
        require(not valid, "valid response lacks raw text")
        return None, None, None
    try:
        _, selected, _ = classify_serialization(raw_response)
        value = json.loads(
            selected,
            parse_float=JsonNumber,
            parse_int=JsonNumber,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON number")),
            object_pairs_hook=_no_duplicate_keys,
        )
        require(type(value) is dict, "raw response is not an object")
        label = value.get("label") if type(value.get("label")) is str else None
        token = value.get("confidence")
        if isinstance(token, JsonNumber):
            return label, str(Decimal(token)), str(token)
        return label, None, None
    except (ValueError, InvalidOperation, SerializationV2Error):
        require(not valid, "valid response has unextractable raw JSON")
        return None, None, None


def normalize_top_label_confidence(parsed: dict[str, Any], condition: str) -> str:
    """Preserve the frozen parser's float value without ECE/bin conversion."""
    require(condition in CONDITIONS, "wrong confidence condition")
    require(parsed.get("label") in LABELS, "invalid parsed label")
    value = parsed.get("confidence")
    require(type(value) in (float, int) and math.isfinite(value), "invalid parsed confidence")
    require(0.5 <= value <= 1.0, "parsed confidence outside frozen [0.50,1.00]")
    return str(float(value))


def load_governing_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, str]]:
    e1b_manifest_path = E1B / "maideup_calibration_step_e1b_manifest_v1.json"
    e1b_manifest = json.loads(e1b_manifest_path.read_text())
    for entry in e1b_manifest["inputs"] + e1b_manifest["outputs"]:
        checked_file(entry["path"], entry["sha256"])
    contract_path = E1B / "maideup_calibration_step_e1b_contract_v1.json"
    contract = json.loads(contract_path.read_text())
    require(contract["status"] == "FROZEN_METHODOLOGY_ONLY", "wrong E1B contract status")
    require(contract["analysis_scope"] == list(CONDITIONS), "wrong E1B condition scope")
    step2 = json.loads((STEP2 / "heatmap_step2_manifest_v1.json").read_text())
    require(step2["status"] == "PASS", "Step-2 manifest not passing")
    inventory_path = E1 / "maideup_calibration_step_e1_source_inventory_v1.csv"
    inventory: dict[str, str] = {}
    with inventory_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["artifact_role"] in {"terminal_attempt_jsonl", "canonical_attempt_jsonl"}:
                inventory[row["path"]] = row["sha256"]
    source_sha = {entry["path"]: entry["sha256"] for entry in step2["source_files"]}
    require(len(source_sha) == len(step2["source_files"]), "duplicate Step-2 source paths")
    for path, sha in inventory.items():
        require(source_sha.get(path) == sha, f"E1/Step-2 source hash disagreement: {path}")
    return contract, e1b_manifest, step2, source_sha


def load_reference_metadata(step2: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], set[str], set[str], dict[tuple[str, str, str], str]]:
    index_path = checked_file(step2["zs_review_index_path"], step2["zs_review_index_sha256"])
    reviews = {}
    with index_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["review_record_id"]
            require(key not in reviews, "duplicate ZS review ID")
            reviews[key] = row
    require(len(reviews) == 86391, "wrong ZS review-index count")
    supersession_path = checked_file(step2["fs_supersession_path"], step2["fs_supersession_sha256"])
    originals: set[str] = set()
    repaired: set[str] = set()
    with supersession_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            originals.add(row["original_request_id"])
            repaired.add(row["repaired_request_id"])
    require(len(originals) == len(repaired) == 1646, "FS supersession count mismatch")
    logo_path = checked_file(step2["zs_logo_allocation_path"], step2["zs_logo_allocation_sha256"])
    allocation = {}
    with logo_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["language"], row["judge_backend"], row["target_id"])
            require(key not in allocation, "duplicate ZS LOGO allocation")
            allocation[key] = row["generator_backend"]
    require(len(allocation) == 76792, "wrong ZS LOGO allocation count")
    return reviews, originals, repaired, allocation


class SourceCursor:
    """A single verified, sequential JSONL source and its assigned-row coverage."""

    def __init__(self, path: str, sha256: str, condition: str, originals: set[str], repaired: set[str], component: str | None):
        self.path = path
        self.sha256 = sha256
        self.condition = condition
        self.originals = originals
        self.repaired = repaired
        self.component = component
        self.stream = checked_file(path, sha256).open("rb")
        self.line_number = 0
        self.current: dict[str, Any] | None = None
        self.current_eligible = False
        self.current_consumed = False
        self.raw_count = 0
        self.eligible_count = 0
        self.consumed_count = 0
        self.skipped_superseded = 0
        self.skipped_other_condition = 0

    def _eligible(self, row: dict[str, Any]) -> bool:
        if row["condition"] != self.condition:
            require(self.component == "repaired", f"wrong source condition in {self.path}")
            self.skipped_other_condition += 1
            return False
        if self.condition == "FS_CONFIDENCE":
            rid = row["request_id"]
            if self.component == "clean_original_parent" and rid in self.originals:
                self.skipped_superseded += 1
                return False
            if self.component == "repaired":
                require(rid in self.repaired, "unexpected FS repaired request")
            else:
                require(rid not in self.repaired, "FS repaired request in original source")
        else:
            require(row["status"] in {"completed_valid", "model_invalid"}, "unexpected ZS nonterminal source row")
        self.eligible_count += 1
        return True

    def advance(self) -> None:
        if self.current is not None and self.current_eligible:
            require(self.current_consumed, f"missing assigned source key {self.path}:{self.line_number}")
        raw_line = self.stream.readline()
        if not raw_line:
            self.current = None
            return
        self.line_number += 1
        self.raw_count += 1
        require(raw_line.strip(), f"blank source line: {self.path}:{self.line_number}")
        self.current = json.loads(raw_line)
        self.current_eligible = self._eligible(self.current)
        self.current_consumed = False

    def at_line(self, line_number: int) -> dict[str, Any]:
        require(line_number >= self.line_number, f"source line order regressed: {self.path}")
        while self.line_number < line_number:
            self.advance()
            require(self.current is not None, f"source line missing: {self.path}:{line_number}")
        require(self.current_eligible, f"unexpected source key {self.path}:{line_number}")
        if not self.current_consumed:
            self.current_consumed = True
            self.consumed_count += 1
        return self.current  # type: ignore[return-value]

    def finish(self, expected_rows: int) -> dict[str, int]:
        if self.current is not None and self.current_eligible:
            require(self.current_consumed, f"missing assigned source key {self.path}:{self.line_number}")
        while True:
            raw_line = self.stream.readline()
            if not raw_line:
                break
            self.line_number += 1
            self.raw_count += 1
            require(raw_line.strip(), f"blank source line: {self.path}:{self.line_number}")
            row = json.loads(raw_line)
            require(not self._eligible(row), f"missing assigned source key {self.path}:{self.line_number}")
        self.stream.close()
        require(self.raw_count == expected_rows, f"source row count changed: {self.path}")
        require(self.eligible_count == self.consumed_count, f"source coverage mismatch: {self.path}")
        return {"raw": self.raw_count, "eligible": self.eligible_count, "consumed": self.consumed_count,
                "superseded": self.skipped_superseded, "other_condition": self.skipped_other_condition}


class GzipCsvWriter:
    def __init__(self, path: Path):
        self.raw = path.open("xb")
        self.gz = gzip.GzipFile(fileobj=self.raw, mode="wb", filename="", mtime=0, compresslevel=6)
        self.text = io.TextIOWrapper(self.gz, encoding="utf-8", newline="")
        self.csv = csv.DictWriter(self.text, FIELDS, lineterminator="\n")
        self.csv.writeheader()

    def write(self, row: dict[str, Any]) -> None:
        self.csv.writerow(row)

    def close(self) -> None:
        self.text.close()
        self.raw.close()


def build_row(base: dict[str, str], raw: dict[str, Any], sha: str,
              review: dict[str, Any] | None, allocation: dict[tuple[str, str, str], str]) -> dict[str, Any]:
    condition = base["condition"]
    require(condition in CONDITIONS and base["method"] == condition, "wrong Step-2 condition")
    regime = base["analysis_regime"]
    require(regime in REGIMES and base["cell_regime"] == regime, "regime mismatch")
    require(base["language"] in LANGUAGES and base["judge_backend"] in BACKENDS, "role domain mismatch")
    require(base["true_label"] in LABELS, "truth-label domain mismatch")
    require(base["cell_col_backend"] == base["judge_backend"], "column/judge mismatch")
    require(base["probability_generated"] == "", "judge probability_generated must be null")
    require(base["source_attempt_id"] == raw["attempt_id"], "source attempt identity mismatch")
    require(raw["condition"] == condition, "raw condition mismatch")
    if condition == "ZS_CONFIDENCE":
        require(base["source_record_id"] == raw["scientific_call_id"], "ZS call mismatch")
        require(base["judge_backend"] == raw["backend"], "ZS judge mismatch")
        require(review is not None and base["review_id"] == review["review_record_id"], "ZS review mismatch")
        require(base["target_id"] == review["target_id"] and base["language"] == review["language"], "ZS review metadata mismatch")
        require(base["true_label"] == review["source_label"], "ZS truth mismatch")
        generated = review["source_generator_backend"]
        require(base["target_backend"] == (generated or ""), "ZS generated role mismatch")
        valid = raw["status"] == "completed_valid"
        require(raw["status"] in {"completed_valid", "model_invalid"}, "ZS terminal status mismatch")
        parser_status = "valid" if valid else "invalid"
        parsed = raw.get("parsed_response")
        invalid_reason = None if valid else "model_invalid"
        if regime == "SEEN":
            require(base["cell_row_backend"] == base["judge_backend"], "ZS Seen row role mismatch")
        elif regime == "CROSS":
            require(base["cell_row_backend"] != base["judge_backend"], "ZS Cross row role mismatch")
        else:
            key = (base["language"], base["judge_backend"], base["target_id"])
            require(key in allocation and base["cell_row_backend"] == "", "ZS LOGO allocation key/role mismatch")
            if generated:
                require(generated == allocation[key], "ZS LOGO generated allocation mismatch")
        if generated and regime != "LOGO":
            require(base["cell_row_backend"] == generated, "ZS generated backend/row mismatch")
        population_provenance = "STEP1D_POST_INFERENCE_CANONICAL_ZS_LOGO" if regime == "LOGO" else "FROZEN_ZS_UNIVERSAL_CALL_VIEW"
        relation = base["source_relationship_family"] or None
        demo_hash = None
    else:
        require(base["source_record_id"] == raw["request_id"], "FS request mismatch")
        require(base["judge_backend"] == raw["judge_backend"], "FS judge mismatch")
        for left, right in (("review_id", "review_record_id"), ("target_id", "target_id"),
                            ("language", "language"), ("true_label", "true_target_class")):
            require(base[left] == raw[right], f"FS {left} mismatch")
        require(base["target_backend"] == (raw["target_generator"] or ""), "FS target backend mismatch")
        require(base["source_backend"] == (raw["source_generator"] or ""), "FS demonstration source mismatch")
        relation = raw["relationship_family"]
        require(regime == {"SEEN": "SEEN", "CROSS": "CROSS", "LOGO_NONSELF": "LOGO"}[relation], "FS regime mismatch")
        require(base["source_relationship_family"] == relation, "FS relationship mismatch")
        require(base["cell_row_backend"] == (raw["source_generator"] or ""), "FS row role mismatch")
        if regime == "SEEN":
            require(base["cell_row_backend"] == base["judge_backend"], "FS Seen role mismatch")
        elif regime == "CROSS":
            require(base["cell_row_backend"] != base["judge_backend"], "FS Cross role mismatch")
        else:
            require(base["cell_row_backend"] == "", "FS LOGO row role mismatch")
        if base["true_label"] == "AI GENERATED" and regime != "LOGO":
            require(base["target_backend"] == base["source_backend"], "FS AI source/target mismatch")
        valid = raw["runtime_status"] == "completed_valid" and raw["parser_status"] == "valid"
        require(valid or (raw["runtime_status"] == "model_invalid" and raw["parser_status"] == "invalid"), "FS terminal status mismatch")
        parser_status = raw["parser_status"]
        parsed = raw.get("parsed_output")
        invalid_reason = None if valid else (raw.get("parse_error") or "model_invalid")
        population_provenance = "FROZEN_FS_PROTOCOL_NATIVE"
        demo_hash = raw.get("demo_block_sha256")
    require((base["valid_prediction"] == "True") == valid, "Step-2 validity mismatch")
    require(base["invalid_reason"] == (invalid_reason or ""), "Step-2 invalid reason mismatch")
    raw_response = raw.get("raw_response")
    if isinstance(raw_response, str):
        require(hashlib.sha256(raw_response.encode("utf-8")).hexdigest() == raw.get("raw_response_sha256"), "raw-response hash mismatch")
    raw_label, raw_confidence, raw_token = raw_fields(raw_response, valid=valid)
    if valid:
        require(type(parsed) is dict, "valid source lacks parsed object")
        _, selected, _ = classify_serialization(raw_response)
        independently_parsed = parse_judge_response(selected, "ZS_CONFIDENCE")
        require(independently_parsed == parsed, "stored parsed response differs from frozen parser")
        require(raw_label == parsed["label"] and raw_token is not None, "valid raw response missing exact label/number")
        require(float(Decimal(raw_token)) == float(parsed["confidence"]), "raw/parsed confidence mismatch")
        normalized = normalize_top_label_confidence(parsed, condition)
        require(base["pred_label"] == parsed["label"], "Step-2 label mismatch")
        require(float(base["confidence"]) == float(normalized), "Step-2 confidence mismatch")
        canonical_label = parsed["label"]
        correct = 1 if canonical_label == base["true_label"] else 0
    else:
        require(parsed is None and base["pred_label"] == "" and base["confidence"] == "", "invalid parsed fields must be null")
        normalized = canonical_label = correct = None
    if base["true_label"] == "HUMAN":
        require(base["review_id"] == "human::" + base["target_id"] and base["target_backend"] == "", "HUMAN review identity mismatch")
    else:
        require(base["review_id"] == f"generated::{base['target_backend']}::{base['target_id']}", "AI review identity mismatch")
    source_line = int(base["source_line_number"])
    return {
        "canonical_key": canonical_key(base), "condition": condition,
        "source_artifact": base["source_artifact"], "source_sha256": sha,
        "source_row_key": f"{base['source_artifact']}:{source_line}", "source_line_number": source_line,
        "call_id": base["source_record_id"] if condition == "ZS_CONFIDENCE" else None,
        "request_id": base["source_record_id"] if condition == "FS_CONFIDENCE" else None,
        "source_attempt_id": raw["attempt_id"], "assignment_id": raw.get("assignment_id"),
        "condition_pair_id": raw.get("condition_pair_id"), "target_id": base["target_id"],
        "review_id": base["review_id"], "regime": regime, "language": base["language"],
        "truth_label": base["true_label"], "positive_class": "AI GENERATED",
        "evaluated_or_target_backend": base["target_backend"] or None,
        "judge_backend": base["judge_backend"], "source_backend": base["source_backend"] or None,
        "demonstration_source_backend": base["source_backend"] or None if condition == "FS_CONFIDENCE" else None,
        "cell_row_backend": base["cell_row_backend"] or None, "cell_col_backend": base["cell_col_backend"],
        "relationship_family": relation, "demo_source_block_id": raw.get("demo_source_block_id"),
        "demo_source_block_sha256": demo_hash,
        "predicted_label_raw": raw_label, "predicted_label_canonical": canonical_label,
        "raw_confidence": raw_confidence, "raw_confidence_representation": raw_token,
        "normalized_top_label_confidence": normalized, "prediction_correct": correct,
        "terminal_status": raw["status"] if condition == "ZS_CONFIDENCE" else raw["runtime_status"],
        "parser_status": parser_status, "valid_prediction": valid, "invalid_reason": invalid_reason,
        "raw_response_sha256": raw.get("raw_response_sha256"),
        "confidence_semantics_version": "E1B_TOP_LABEL_SELECTED_CLASS_PROBABILITY_V1",
        "calibration_contract_version": "maideup_calibration_step_e1b_contract_v1",
        "population_allocation_provenance": population_provenance,
    }


def select_trace_samples(samples: dict[tuple[str, str, str], dict[str, Any]], row: dict[str, Any]) -> None:
    # One trace per condition/regime, plus two further languages and invalid ZS.
    slot = (row["condition"], row["regime"], "base")
    samples.setdefault(slot, row.copy())
    if row["language"] in {"English", "Turkish"}:
        samples.setdefault((row["condition"], row["regime"], row["language"]), row.copy())
    if row["condition"] == "ZS_CONFIDENCE" and not row["valid_prediction"]:
        samples.setdefault((row["condition"], row["regime"], "invalid"), row.copy())


def validate_trace_samples(samples: dict[tuple[str, str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    by_path: dict[str, dict[int, dict[str, Any]]] = {}
    for row in samples.values():
        by_path.setdefault(row["source_artifact"], {})[int(row["source_line_number"])] = row
    results: list[dict[str, Any]] = []
    for path, line_map in sorted(by_path.items()):
        remaining = set(line_map)
        with (ROOT / path).open("rb") as stream:
            for n, raw_line in enumerate(stream, 1):
                if n not in remaining:
                    continue
                row = line_map[n]
                source = json.loads(raw_line)
                rid = source.get("scientific_call_id") or source.get("request_id")
                require(rid == (row["call_id"] or row["request_id"]), "trace source identity mismatch")
                require(source["attempt_id"] == row["source_attempt_id"], "trace attempt mismatch")
                require(source.get("raw_response_sha256") == row["raw_response_sha256"], "trace raw hash mismatch")
                raw_label, raw_confidence, token = raw_fields(source.get("raw_response"), valid=bool(row["valid_prediction"]))
                require((raw_label, raw_confidence, token) == (row["predicted_label_raw"], row["raw_confidence"], row["raw_confidence_representation"]), "trace raw confidence/label mismatch")
                parsed = source.get("parsed_response") if row["condition"] == "ZS_CONFIDENCE" else source.get("parsed_output")
                if row["valid_prediction"]:
                    require(parsed["label"] == row["predicted_label_canonical"], "trace parsed label mismatch")
                    require(normalize_top_label_confidence(parsed, row["condition"]) == row["normalized_top_label_confidence"], "trace normalization mismatch")
                else:
                    require(parsed is None and row["predicted_label_canonical"] is None and row["normalized_top_label_confidence"] is None, "trace invalid-row mismatch")
                if row["condition"] == "FS_CONFIDENCE":
                    require(source["true_target_class"] == row["truth_label"] and source["review_record_id"] == row["review_id"], "trace FS truth/review mismatch")
                    require((source["source_generator"] or None) == row["demonstration_source_backend"], "trace FS demonstration role mismatch")
                    require((source["target_generator"] or None) == row["evaluated_or_target_backend"], "trace FS target role mismatch")
                    require(source["judge_backend"] == row["judge_backend"], "trace FS judge mismatch")
                require(row["prediction_correct"] == (int(row["predicted_label_canonical"] == row["truth_label"]) if row["valid_prediction"] else None), "trace correctness mismatch")
                results.append({"condition": row["condition"], "regime": row["regime"], "language": row["language"],
                                "judge_backend": row["judge_backend"], "source_artifact": path, "source_line_number": n,
                                "valid_prediction": row["valid_prediction"], "status": "PASS"})
                remaining.remove(n)
                if not remaining:
                    break
        require(not remaining, f"trace source lines missing: {path}")
    require({(x["condition"], x["regime"]) for x in results} == {(c, r) for c in CONDITIONS for r in REGIMES}, "trace regime coverage incomplete")
    require(any(x["condition"] == "ZS_CONFIDENCE" and not x["valid_prediction"] for x in results), "no invalid ZS trace")
    require(len({x["language"] for x in results}) >= 2 and len({x["judge_backend"] for x in results}) >= 2, "trace diversity missing")
    return sorted(results, key=lambda x: (x["condition"], x["regime"], x["language"], x["judge_backend"]))


def validate_physical_outputs(outputs: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Independently scan every emitted CSV row and its validity null invariants."""
    result: dict[str, dict[str, int]] = {}
    for condition, entry in outputs.items():
        counts = {"assigned": 0, "valid": 0, "invalid": 0}
        with gzip.open(ROOT / entry["path"], "rt", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            require(reader.fieldnames == FIELDS, f"E2 readback schema mismatch: {condition}")
            for row in reader:
                require(row["condition"] == condition, "E2 readback condition mismatch")
                counts["assigned"] += 1
                if row["valid_prediction"] == "True":
                    counts["valid"] += 1
                    require(row["predicted_label_canonical"] in LABELS and row["prediction_correct"] in {"0", "1"}, "E2 readback valid label/correctness mismatch")
                    value = float(row["normalized_top_label_confidence"])
                    require(math.isfinite(value) and 0.5 <= value <= 1.0, "E2 readback valid confidence mismatch")
                else:
                    require(row["valid_prediction"] == "False", "E2 readback validity encoding mismatch")
                    counts["invalid"] += 1
                    require(row["predicted_label_canonical"] == row["normalized_top_label_confidence"] == row["prediction_correct"] == "", "E2 readback invalid fields not null")
        require(counts == {"assigned": entry["n_assigned"], "valid": entry["n_valid"], "invalid": entry["n_invalid"]}, f"E2 physical counts mismatch: {condition}")
        result[condition] = counts
    return result


def build() -> None:
    schema_path = OUT / "maideup_calibration_step_e2_schema_v1.json"
    require(OUT.is_dir() and schema_path.is_file(), "versioned E2 schema must be installed before build")
    require({p.name for p in OUT.iterdir()} == {schema_path.name}, "E2 output directory has prior files; immutable build refuses overwrite")
    test_result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_maideup_calibration_step_e2_v1.py"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    require(test_result.returncode == 0, f"independent transformation test failed: {test_result.stdout} {test_result.stderr}")
    contract, e1b_manifest, step2, source_sha = load_governing_inputs()
    reviews, originals, repaired, allocation = load_reference_metadata(step2)
    fs_manifest = json.loads(checked_file(step2["fs_canonical_manifest_path"], step2["fs_canonical_manifest_sha256"]).read_text())
    fs_component = {row["path"]: row["component"] for row in fs_manifest["source_files"]}
    require(len(fs_component) == 114, "FS canonical source path count mismatch")
    expected_sources = {
        "ZS_CONFIDENCE": [x for x in step2["source_files"] if "/ZS_CONFIDENCE/" in x["path"]],
        "FS_CONFIDENCE": [x for x in step2["source_files"] if "/FS_CONFIDENCE/" in x["path"] or "self_demo_repair_v1/" in x["path"]],
    }
    require(len(expected_sources["ZS_CONFIDENCE"]) == 64 and len(expected_sources["FS_CONFIDENCE"]) == 71, "confidence source-file count mismatch")
    db = sqlite3.connect(OUT / ".e2_keys.sqlite3")
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE canonical_keys (key TEXT PRIMARY KEY) WITHOUT ROWID")
    db.execute("CREATE TABLE source_ids (condition TEXT, source_id TEXT, PRIMARY KEY(condition,source_id)) WITHOUT ROWID")
    validation: dict[str, Any] = {"schema_version": "maideup_calibration_step_e2_validation_v1", "status": "PASS",
        "source_hash_pass": True, "row_count_pass": True, "uniqueness_pass": True,
        "missing_key_count": 0, "unexpected_key_count": 0, "duplicate_key_count": 0,
        "confidence_range_pass": True, "label_domain_pass": True, "validity_invariant_pass": True,
        "traceback_pass": False, "transformation_test_pass": False,
        "source_file_counts": {}, "source_rows": {}, "counts_by_condition": {}, "counts_by_dimension": [],
        "confidence_min_max": {}, "tracebacks": [], "output_hashes": {}}
    outputs: dict[str, Any] = {}
    samples: dict[tuple[str, str, str], dict[str, Any]] = {}
    all_counts: Counter[tuple[str, ...]] = Counter()
    try:
        for condition, filename in (("ZS_CONFIDENCE", "zs_confidence"), ("FS_CONFIDENCE", "fs_confidence")):
            source_entries = expected_sources[condition]
            expected_by_path = {x["path"]: x for x in source_entries}
            input_info = step2["outputs"][condition]
            checked_file(input_info["path"], input_info["sha256"])
            output_path = OUT / f"{filename}_calibration_rows_v1.csv.gz"
            writer = GzipCsvWriter(output_path)
            cursor: SourceCursor | None = None
            source_index = -1
            source_totals: Counter[str] = Counter()
            counts: Counter[str] = Counter()
            minimum = 1.0
            maximum = 0.5
            try:
                with gzip.open(ROOT / input_info["path"], "rt", encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    require(set(reader.fieldnames or []) >= {"condition", "analysis_regime", "source_artifact", "source_line_number", "source_record_id", "valid_prediction", "confidence"}, "Step-2 schema missing E2 fields")
                    for base in reader:
                        path = base["source_artifact"]
                        require(path in expected_by_path, f"unexpected source path: {path}")
                        if cursor is None or cursor.path != path:
                            if cursor is not None:
                                source_totals.update(cursor.finish(expected_by_path[cursor.path]["rows"]))
                            source_index += 1
                            require(source_index < len(source_entries) and source_entries[source_index]["path"] == path, f"source path order/membership mismatch: {path}")
                            cursor = SourceCursor(path, source_sha[path], condition, originals, repaired, fs_component.get(path))
                        raw = cursor.at_line(int(base["source_line_number"]))
                        if cursor.current_consumed and cursor.current is raw:
                            # One source call may legitimately produce several analysis views.
                            pass
                        if condition == "ZS_CONFIDENCE":
                            review = reviews.get(base["review_id"])
                        else:
                            review = None
                        out_row = build_row(base, raw, source_sha[path], review, allocation)
                        try:
                            db.execute("INSERT INTO canonical_keys VALUES (?)", (out_row["canonical_key"],))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(f"duplicate canonical key: {out_row['canonical_key']}") from exc
                        # Source-ID uniqueness is checked on the first analysis view only.
                        if cursor.current is raw and cursor.current_consumed and not hasattr(cursor, "_id_recorded"):
                            cursor._id_recorded = set()  # type: ignore[attr-defined]
                        if cursor.current is raw and int(base["source_line_number"]) not in cursor._id_recorded:  # type: ignore[attr-defined]
                            try:
                                db.execute("INSERT INTO source_ids VALUES (?,?)", (condition, base["source_record_id"]))
                            except sqlite3.IntegrityError as exc:
                                raise ValueError(f"duplicate raw source call/request ID: {base['source_record_id']}") from exc
                            cursor._id_recorded.add(int(base["source_line_number"]))  # type: ignore[attr-defined]
                        writer.write(out_row)
                        select_trace_samples(samples, out_row)
                        counts["assigned"] += 1
                        if out_row["valid_prediction"]:
                            counts["valid"] += 1
                            value = float(out_row["normalized_top_label_confidence"])
                            minimum = min(minimum, value)
                            maximum = max(maximum, value)
                        else:
                            counts["invalid"] += 1
                        all_counts[(condition, out_row["regime"], out_row["language"], out_row["judge_backend"],
                                    out_row["cell_row_backend"] or "", out_row["evaluated_or_target_backend"] or "",
                                    out_row["truth_label"], "valid" if out_row["valid_prediction"] else "invalid")] += 1
                        if counts["assigned"] % 250000 == 0:
                            db.commit()
                            print(f"{condition}: {counts['assigned']:,} assigned rows", flush=True)
                require(cursor is not None, "no source rows")
                source_totals.update(cursor.finish(expected_by_path[cursor.path]["rows"]))
                require(source_index + 1 == len(source_entries), "missing expected source files")
            finally:
                writer.close()
            require(counts["assigned"] == input_info["rows"], f"assigned row count differs from frozen Step-2 view: {condition}")
            require(counts["assigned"] == counts["valid"] + counts["invalid"], "validity accounting mismatch")
            require(source_totals["eligible"] == source_totals["consumed"], "source key accounting mismatch")
            if condition == "FS_CONFIDENCE":
                require(source_totals["superseded"] == 823 and source_totals["other_condition"] == 823, "FS mixed repair/supersession accounting mismatch")
            else:
                require(source_totals["other_condition"] == source_totals["superseded"] == 0, "ZS source skips unexpected")
            if condition == "ZS_CONFIDENCE":
                require(counts["invalid"] == 7, "known ZS invalid analysis-row count mismatch")
            else:
                require(counts["invalid"] == 0, "unexpected FS confidence invalid")
            output_sha = sha256_file(output_path)
            outputs[condition] = {"path": output_path.relative_to(ROOT).as_posix(), "rows": counts["assigned"],
                "n_assigned": counts["assigned"], "n_valid": counts["valid"], "n_invalid": counts["invalid"],
                "sha256": output_sha, "canonical_key": "[condition,regime,source_record_id,cell_row_backend]" if condition == "ZS_CONFIDENCE" else "[condition,regime,source_record_id]",
                "input_step2_path": input_info["path"], "input_step2_sha256": input_info["sha256"],
                "input_source_files": [{"path": x["path"], "sha256": x["sha256"], "rows": x["rows"]} for x in source_entries]}
            validation["source_file_counts"][condition] = len(source_entries)
            validation["source_rows"][condition] = dict(sorted(source_totals.items()))
            validation["counts_by_condition"][condition] = {"assigned": counts["assigned"], "valid": counts["valid"], "invalid": counts["invalid"]}
            validation["confidence_min_max"][condition] = {"min": minimum, "max": maximum, "structural_check_only": True}
            validation["output_hashes"][condition] = output_sha
            db.commit()
        validation["physical_readback_counts"] = validate_physical_outputs(outputs)
        validation["physical_readback_pass"] = True
        validation["tracebacks"] = validate_trace_samples(samples)
        validation["traceback_pass"] = True
        validation["counts_by_dimension"] = [
            {"condition": c, "regime": r, "language": l, "judge_backend": j, "cell_row_backend": row,
             "evaluated_or_target_backend": target, "truth_label": truth, "validity": validity, "count": n}
            for (c, r, l, j, row, target, truth, validity), n in sorted(all_counts.items())
        ]
        db.close()
        (OUT / ".e2_keys.sqlite3").unlink()
        validation["transformation_test_pass"] = True
        schema = json.loads(schema_path.read_text())
        require(schema["column_order"] == FIELDS, "schema column order differs from builder")
        validation_path = OUT / "maideup_calibration_step_e2_validation_v1.json"
        validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
        audit_path = OUT / "maideup_calibration_step_e2_audit_v1.md"
        audit_path.write_text(render_audit(outputs, validation))
        manifest_path = OUT / "maideup_calibration_step_e2_manifest_v1.json"
        manifest = {"schema_version": "maideup_calibration_step_e2_manifest_v1", "status": "PASS",
            "contract_path": contract_path_relative(), "contract_sha256": sha256_file(E1B / "maideup_calibration_step_e1b_contract_v1.json"),
            "e1_source_inventory_path": (E1 / "maideup_calibration_step_e1_source_inventory_v1.csv").relative_to(ROOT).as_posix(),
            "e1_source_inventory_sha256": sha256_file(E1 / "maideup_calibration_step_e1_source_inventory_v1.csv"),
            "schema_path": schema_path.relative_to(ROOT).as_posix(), "schema_sha256": sha256_file(schema_path),
            "script_path": Path(__file__).relative_to(ROOT).as_posix(), "script_sha256": sha256_file(Path(__file__)),
            "validation_path": validation_path.relative_to(ROOT).as_posix(), "validation_sha256": sha256_file(validation_path),
            "audit_path": audit_path.relative_to(ROOT).as_posix(), "audit_sha256": sha256_file(audit_path),
            "outputs": outputs, "step2_manifest_path": (STEP2 / "heatmap_step2_manifest_v1.json").relative_to(ROOT).as_posix(),
            "step2_manifest_sha256": sha256_file(STEP2 / "heatmap_step2_manifest_v1.json"),
            "e1b_manifest_path": (E1B / "maideup_calibration_step_e1b_manifest_v1.json").relative_to(ROOT).as_posix(),
            "e1b_manifest_sha256": sha256_file(E1B / "maideup_calibration_step_e1b_manifest_v1.json"),
            "metrics_computed": False, "bins_assigned": False}
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        checksum_path = OUT / "maideup_calibration_step_e2_checksums.sha256"
        paths = [ROOT / outputs[c]["path"] for c in CONDITIONS] + [schema_path, Path(__file__), manifest_path, validation_path, audit_path]
        checksum_path.write_text("".join(f"{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in paths))
        print(json.dumps({"status": "PASS", "outputs": {c: {k: outputs[c][k] for k in ("rows", "n_valid", "n_invalid", "sha256")} for c in CONDITIONS}}, sort_keys=True), flush=True)
    finally:
        try:
            db.close()
        except Exception:
            pass


def contract_path_relative() -> str:
    return (E1B / "maideup_calibration_step_e1b_contract_v1.json").relative_to(ROOT).as_posix()


def render_audit(outputs: dict[str, Any], validation: dict[str, Any]) -> str:
    z, f = outputs["ZS_CONFIDENCE"], outputs["FS_CONFIDENCE"]
    return f"""# MAIDE-UP calibration Step E2 canonical row extraction

**STEP E2: PASS.** This package is row-level extraction only. No ECE, bin assignment/statistic, Brier score, NLL, accuracy, F1, figure, or historical-value reconciliation was computed.

## Source of truth and row grain

The E1B contract governs confidence semantics. Frozen Step-2 confidence tables define the assigned SEEN/CROSS/LOGO population, including intentional reuse of one ZS HUMAN call across analysis views. Every E2 row is one assigned review-level judge prediction **in one frozen analysis view**. The hashed raw JSONL source supplies the exact raw response, parsed response, terminal status, and extra FS provenance. The builder verifies every source file's Step-2 hash before reading it and reconciles hashes with E1 inventory entries where listed. It does not read advisor ECE tables.

The ZS canonical key is JSON `[condition,regime,source_record_id,cell_row_backend]`; the FS key is JSON `[condition,regime,source_record_id]`. `source_row_key=source_artifact:1-based-line` identifies the raw attempt, and source call/request IDs remain separate. On-disk SQLite primary keys prove both canonical and raw-source ID uniqueness. Sequential source coverage proves no frozen assigned source key is missing or unexpected relative to the hash-pinned Step-2 assignment universe; all output rows are transformed one-for-one from that universe. The E2 source universe includes eight mixed-condition FS repair files omitted from the E1 path-filtered source inventory; their hashes are frozen in the FS merged canonical manifest and Step-2 manifest. E1/E1B artifacts remain untouched.

## Confidence and invalids

`raw_confidence_representation` preserves the exact JSON numeric token, while `raw_confidence` is its parsed decimal text. `normalized_top_label_confidence` preserves the frozen parser's selected-label confidence as an unrounded float string. There is no P(AI) or ECE bin column. For valid rows, `prediction_correct` is exactly 1 when parsed returned label equals frozen truth, otherwise 0. Invalid rows retain raw evidence where extractable, but canonical predicted label, normalized confidence, and correctness are null. They remain assigned and are never imputed or replaced.

## Population provenance and backend roles

ZS LOGO membership follows the frozen Step-1D post-inference allocation, checked by language, judge, target, and selected generated backend; this is not a historical advisor LOGO reconstruction. FS excludes frozen demonstration targets and uses canonical repaired requests in place of superseded originals. FS Cross `source_backend`/`demonstration_source_backend` is the demonstration-source generator and, on AI rows, also the evaluated generated-review backend; `judge_backend` is kept separate. LOGO `cell_row_backend` is null in the frozen Step-2 schema. Identity and role columns preserve later Step-3B assigned-level joins without making matched subsets.

## Assigned and valid accounting

| Condition | Assigned | Valid | Invalid |
|---|---:|---:|---:|
| ZS_CONFIDENCE | {z['n_assigned']:,} | {z['n_valid']:,} | {z['n_invalid']:,} |
| FS_CONFIDENCE | {f['n_assigned']:,} | {f['n_valid']:,} | {f['n_invalid']:,} |

The seven ZS invalid analysis rows represent six terminal-invalid calls; one Cross call is also assigned to LOGO. The FS confidence view has no invalid rows. The validation JSON supplies population counts by regime, language, judge, row/target backend, truth, and validity, plus structural confidence extrema. These are accounting checks, not calibration-quality summaries.

## Validation

Source hashes, Step-2 hash/row counts, raw-response hashes, parser output, labels, roles, confidence range, source coverage, canonical uniqueness, an independent full physical output scan, and sampled raw-source tracebacks all passed. Tracebacks span both conditions, all regimes, multiple languages and judges, and an invalid ZS response. A separate independent small transformation test ran before production extraction. The manifest and checksum file bind the compressed tables, schema, script, validation, and audit.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build",))
    args = parser.parse_args()
    if args.command == "build":
        build()


if __name__ == "__main__":
    main()
