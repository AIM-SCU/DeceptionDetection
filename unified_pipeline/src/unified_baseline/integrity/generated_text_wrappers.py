from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..data.schema import GeneratedReviewRow

WRAPPER_EXAMPLE_LIMIT = 20


@dataclass(frozen=True, slots=True)
class GeneratedTextWrapperFinding:
    split: str
    row_index: int
    review_id: str
    reasons: tuple[str, ...]
    text_preview: str
    json_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "row_index": self.row_index,
            "review_id": self.review_id,
            "reasons": list(self.reasons),
            "text_preview": self.text_preview,
            "json_keys": list(self.json_keys),
        }


def detect_generated_text_wrapper(row: GeneratedReviewRow) -> GeneratedTextWrapperFinding | None:
    text = str(row.text or "").strip()
    if not text:
        return None

    lower_text = text.casefold()
    reasons: list[str] = []
    json_keys: tuple[str, ...] = ()

    if text.startswith("{") and "review" in lower_text:
        reasons.append("starts_with_json_object_and_contains_review")
    if "review_score" in lower_text or "review score" in lower_text:
        reasons.append("contains_review_score")

    parsed_payload = _parse_json_object(text)
    if parsed_payload is not None:
        json_keys = tuple(str(key) for key in parsed_payload)
        canonical_keys = {key.casefold() for key in json_keys}
        if "review" in canonical_keys:
            reasons.append("json_object_contains_review_field")
        if "review_score" in canonical_keys:
            reasons.append("json_object_contains_review_score_field")

    if not reasons:
        return None
    return GeneratedTextWrapperFinding(
        split=row.split,
        row_index=-1,
        review_id=row.review_id,
        reasons=tuple(dict.fromkeys(reasons)),
        text_preview=_preview(text),
        json_keys=json_keys,
    )


def build_generated_text_wrapper_report(
    *,
    train_rows: Sequence[GeneratedReviewRow],
    test_rows: Sequence[GeneratedReviewRow],
    policy: str,
    run_id: str,
    run_root: Path,
    language: str,
    generator_backend: str,
    generated_train_clean_path: Path,
    generated_test_clean_path: Path,
) -> dict[str, Any]:
    train_findings = _find_split_wrappers(train_rows, split="train")
    test_findings = _find_split_wrappers(test_rows, split="test")
    suspicious_count = len(train_findings) + len(test_findings)
    status = "pass"
    if suspicious_count and policy == "fail":
        status = "fail"
    elif suspicious_count:
        status = "warning"

    return {
        "run_id": run_id,
        "run_root": str(run_root),
        "language": language,
        "generator_backend": generator_backend,
        "policy": policy,
        "status": status,
        "suspicious_wrapper_count": suspicious_count,
        "train_row_count": len(train_rows),
        "test_row_count": len(test_rows),
        "train_suspicious_wrapper_count": len(train_findings),
        "test_suspicious_wrapper_count": len(test_findings),
        "generated_clean_paths": {
            "train": str(generated_train_clean_path),
            "test": str(generated_test_clean_path),
        },
        "detection_rules": (
            "text starts with '{' and contains Review",
            "text contains Review_Score",
            "text parses as a JSON object with Review or Review_Score fields",
        ),
        "examples": [finding.to_dict() for finding in (*train_findings, *test_findings)[:WRAPPER_EXAMPLE_LIMIT]],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def write_generated_text_wrapper_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _find_split_wrappers(
    rows: Sequence[GeneratedReviewRow],
    *,
    split: str,
) -> tuple[GeneratedTextWrapperFinding, ...]:
    findings: list[GeneratedTextWrapperFinding] = []
    for row_index, row in enumerate(rows):
        finding = detect_generated_text_wrapper(row)
        if finding is None:
            continue
        findings.append(
            GeneratedTextWrapperFinding(
                split=split,
                row_index=row_index,
                review_id=finding.review_id,
                reasons=finding.reasons,
                text_preview=finding.text_preview,
                json_keys=finding.json_keys,
            )
        )
    return tuple(findings)


def _parse_json_object(text: str) -> Mapping[str, Any] | None:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, Mapping):
        return None
    return payload


def _preview(text: str, max_chars: int = 240) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3] + "..."
