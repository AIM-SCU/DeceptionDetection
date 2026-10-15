#!/usr/bin/env python3
"""Fail-closed scientific primitives for the MAIDE-UP V2 single-review judge.

This module deliberately contains no model loading, inference, scheduler, or
production-manifest entry point.  It implements only protocol rendering,
strict response parsing, metrics, scientific call identity, demonstration
ordering, and condition-independent LOGO_NONSELF allocation.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


BACKENDS = (
    "qwen35_9b",
    "gemma3_12b",
    "llama31_8b_instruct",
    "ministral_8b",
    "aya_expanse_8b",
    "command_r7b",
    "phi_4",
    "pangea_7b",
)
LANGUAGES = (
    "Chinese",
    "English",
    "French",
    "German",
    "Italian",
    "Korean",
    "Romanian",
    "Russian",
    "Spanish",
    "Turkish",
)
ZERO_SHOT_CONDITIONS = ("ZS_BINARY", "ZS_CONFIDENCE")
LABELS = ("HUMAN", "AI GENERATED")
PROMPT_SYSTEM_PREFIX = "SYSTEM PROMPT\n\n"
PROMPT_USER_SEPARATOR = "\n\nUSER PROMPT\n\n"
REVIEW_PLACEHOLDER = "{REVIEW_TEXT}"
LOGO_TARGET_DOMAIN = "maideup_logo_nonself_target_order_v1"
LOGO_GENERATOR_DOMAIN = "maideup_logo_nonself_generator_quota_order_v1"
LOGO_SLOT_DOMAIN = "maideup_logo_nonself_slot_order_v1"
LOGO_ALLOCATION_DOMAIN = "maideup_logo_nonself_allocation_v1"
CALL_ID_DOMAIN = "maideup_single_review_judge_call_v1"
DEMO_ORDER_DOMAIN = "maideup_few_shot_mirrored_order_v1"


class JudgeProtocolError(ValueError):
    """Raised when a scientific protocol invariant is violated."""


class JudgeResponseError(JudgeProtocolError):
    """Raised when a model response is not exactly protocol compliant."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise JudgeProtocolError(message)


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def domain_hash(domain: str, *parts: str) -> str:
    require(domain != "" and "\x00" not in domain, "invalid hash domain")
    encoded = [domain.encode("utf-8"), *(str(part).encode("utf-8") for part in parts)]
    return hashlib.sha256(b"\x00".join(encoded)).hexdigest()


def scientific_hash(domain: str, payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        domain.encode("utf-8") + b"\x00" + canonical_json_bytes(payload)
    ).hexdigest()


def normalized_duplicate_text(text: str) -> str:
    """Apply the frozen release duplicate-normalization contract."""

    require(isinstance(text, str), "text must be a string")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def split_prompt_file(raw_text: str) -> tuple[str, str]:
    """Split the approved two-message prompt container without trimming bytes."""

    require(raw_text.startswith(PROMPT_SYSTEM_PREFIX), "missing exact SYSTEM PROMPT header")
    require(raw_text.count(PROMPT_USER_SEPARATOR) == 1, "prompt must contain one USER PROMPT separator")
    system, user = raw_text[len(PROMPT_SYSTEM_PREFIX) :].split(PROMPT_USER_SEPARATOR, 1)
    require(system != "" and user != "", "prompt contains an empty message")
    require(system.count(REVIEW_PLACEHOLDER) == 0, "review placeholder leaked into system message")
    require(user.count(REVIEW_PLACEHOLDER) == 1, "user message must contain one review placeholder")
    return system, user


def render_zero_shot_messages(
    prompt_path: Path, review_text: str, expected_sha256: str
) -> list[dict[str, str]]:
    require(isinstance(review_text, str) and review_text != "", "review text must be non-empty")
    require(sha256_file(prompt_path) == expected_sha256, "approved prompt hash mismatch")
    raw = prompt_path.read_bytes().decode("utf-8")
    system, user = split_prompt_file(raw)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user.replace(REVIEW_PLACEHOLDER, review_text)},
    ]


def _reject_json_constant(value: str) -> None:
    raise JudgeResponseError(f"non-finite JSON constant is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise JudgeResponseError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_judge_response(raw_response: str, condition: str) -> dict[str, Any]:
    """Parse one complete strict JSON response with no repair or salvage."""

    require(condition in ZERO_SHOT_CONDITIONS, f"unknown condition: {condition}")
    if not isinstance(raw_response, str):
        raise JudgeResponseError("raw response must be text")
    try:
        value = json.loads(
            raw_response,
            object_pairs_hook=_unique_object,
            parse_float=Decimal,
            parse_int=Decimal,
            parse_constant=_reject_json_constant,
        )
    except JudgeResponseError:
        raise
    except (json.JSONDecodeError, UnicodeError, InvalidOperation) as exc:
        raise JudgeResponseError("response is not one complete RFC-compatible JSON value") from exc
    if type(value) is not dict:
        raise JudgeResponseError("response must be a JSON object")

    expected = {"label"} if condition == "ZS_BINARY" else {"label", "confidence"}
    if set(value) != expected:
        raise JudgeResponseError(f"response keys must be exactly {sorted(expected)}")
    if value["label"] not in LABELS:
        raise JudgeResponseError("label must be exactly HUMAN or AI GENERATED")
    if condition == "ZS_BINARY":
        return {"label": value["label"]}

    confidence = value["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, Decimal):
        raise JudgeResponseError("confidence must be a JSON number, not a Boolean or string")
    if not confidence.is_finite() or confidence < Decimal("0.50") or confidence > Decimal("1.00"):
        raise JudgeResponseError("confidence must be finite and in [0.50, 1.00]")
    return {"label": value["label"], "confidence": float(confidence)}


def retry_permitted(failure_kind: str) -> bool:
    """Scientific retries are forbidden; identical-call infrastructure retries are allowed."""

    require(failure_kind in {"malformed_model_response", "infrastructure_failure"}, "unknown failure kind")
    return failure_kind == "infrastructure_failure"


def p_ai_from_top_label(label: str, confidence: float) -> float:
    require(label in LABELS, "invalid label")
    require(not isinstance(confidence, bool) and math.isfinite(confidence), "invalid confidence")
    require(0.5 <= confidence <= 1.0, "confidence outside [0.50, 1.00]")
    return confidence if label == "AI GENERATED" else 1.0 - confidence


def top_label_ece(predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute the frozen 10-bin selected-label ECE over valid predictions."""

    require(len(predictions) > 0, "ECE requires at least one valid prediction")
    bins: list[list[tuple[float, int]]] = [[] for _ in range(10)]
    for row in predictions:
        label = row.get("label")
        truth = row.get("truth_label")
        confidence = row.get("confidence")
        require(label in LABELS and truth in LABELS, "invalid ECE label")
        require(
            not isinstance(confidence, bool)
            and isinstance(confidence, (int, float))
            and math.isfinite(float(confidence)),
            "invalid ECE confidence",
        )
        value = Decimal(str(confidence))
        require(Decimal("0.50") <= value <= Decimal("1.00"), "ECE confidence out of range")
        index = 9 if value == Decimal("1.00") else int((value - Decimal("0.50")) / Decimal("0.05"))
        require(0 <= index <= 9, "ECE bin assignment failed")
        bins[index].append((float(value), int(label == truth)))

    total = len(predictions)
    ece = 0.0
    details: list[dict[str, Any]] = []
    for index, rows in enumerate(bins):
        lower = 0.50 + 0.05 * index
        upper = 0.55 + 0.05 * index
        if not rows:
            continue
        mean_confidence = sum(row[0] for row in rows) / len(rows)
        mean_correct = sum(row[1] for row in rows) / len(rows)
        gap = abs(mean_confidence - mean_correct)
        ece += (len(rows) / total) * gap
        details.append(
            {
                "bin_index": index,
                "lower_inclusive": lower,
                "upper": min(upper, 1.0),
                "upper_inclusive": index == 9,
                "n": len(rows),
                "mean_confidence": mean_confidence,
                "mean_correct": mean_correct,
                "gap": gap,
            }
        )
    return {"ece": ece, "n_valid": total, "nonempty_bins": details}


def hard_label_metrics(
    predictions: Sequence[Mapping[str, Any]], expected_count: int
) -> dict[str, float | int]:
    """Compute valid-only hard metrics plus coverage, with AI GENERATED positive."""

    require(expected_count >= len(predictions) >= 0, "invalid expected/valid counts")
    counts = Counter()
    for row in predictions:
        predicted = row.get("label")
        truth = row.get("truth_label")
        require(predicted in LABELS and truth in LABELS, "invalid metric label")
        counts[(truth, predicted)] += 1
    tp = counts[("AI GENERATED", "AI GENERATED")]
    fp = counts[("HUMAN", "AI GENERATED")]
    fn = counts[("AI GENERATED", "HUMAN")]
    tn = counts[("HUMAN", "HUMAN")]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n_expected": expected_count,
        "n_valid": len(predictions),
        "valid_output_coverage": len(predictions) / expected_count if expected_count else 0.0,
        "f1_ai_generated": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "accuracy": (tp + tn) / len(predictions) if predictions else 0.0,
        "precision_ai_generated": precision,
        "recall_ai_generated": recall,
    }


def roc_auc_tie_aware(rows: Sequence[Mapping[str, Any]]) -> float | None:
    """Compute empirical ROC-AUC with average ranks; return None for one-class cells."""

    values: list[tuple[float, int]] = []
    for row in rows:
        truth = row.get("truth_label")
        require(truth in LABELS, "invalid ROC-AUC truth label")
        score = p_ai_from_top_label(str(row.get("label")), float(row.get("confidence")))
        values.append((score, int(truth == "AI GENERATED")))
    positives = sum(label for _, label in values)
    negatives = len(values) - positives
    if positives == 0 or negatives == 0:
        return None
    values.sort(key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[end][0] == values[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2.0
        rank_sum += average_rank * sum(label for _, label in values[index:end])
        index = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def build_logo_nonself_allocation(
    target_ids: Iterable[str],
    language: str,
    judge_backend: str,
    excluded_target_ids: Iterable[str] = (),
) -> list[dict[str, str]]:
    """Assign every retained target to one balanced non-self generator."""

    require(language in LANGUAGES, f"unknown language: {language}")
    require(judge_backend in BACKENDS, f"unknown judge backend: {judge_backend}")
    original = list(target_ids)
    require(len(original) == len(set(original)), "duplicate target ID")
    excluded = set(excluded_target_ids)
    retained = [target for target in original if target not in excluded]
    require(all(isinstance(target, str) and target for target in retained), "invalid target ID")
    generators = [backend for backend in BACKENDS if backend != judge_backend]
    generators.sort(
        key=lambda backend: (domain_hash(LOGO_GENERATOR_DOMAIN, language, judge_backend, backend), backend)
    )
    quotient, remainder = divmod(len(retained), len(generators))
    quotas = {
        backend: quotient + int(index < remainder)
        for index, backend in enumerate(generators)
    }
    targets = sorted(
        retained,
        key=lambda target: (domain_hash(LOGO_TARGET_DOMAIN, language, judge_backend, target), target),
    )
    slots = [
        (backend, ordinal)
        for backend in generators
        for ordinal in range(quotas[backend])
    ]
    slots.sort(
        key=lambda slot: (
            domain_hash(LOGO_SLOT_DOMAIN, language, judge_backend, slot[0], str(slot[1])),
            slot,
        )
    )
    require(len(targets) == len(slots), "LOGO quota construction mismatch")
    rows = [
        {"target_id": target, "generator_backend": slot[0]}
        for target, slot in zip(targets, slots, strict=True)
    ]
    return sorted(rows, key=lambda row: row["target_id"])


def logo_allocation_id(language: str, judge_backend: str, rows: Sequence[Mapping[str, str]]) -> str:
    payload = {
        "language": language,
        "judge_backend": judge_backend,
        "assignments": [dict(row) for row in sorted(rows, key=lambda row: row["target_id"])],
    }
    return scientific_hash(LOGO_ALLOCATION_DOMAIN, payload)


def mirrored_demonstration_order(
    human_record_ids: Sequence[str],
    ai_record_ids: Sequence[str],
    order_identity: str,
) -> list[str]:
    """Alternate classes using one of two deterministic mirrored orientations."""

    require(len(human_record_ids) == len(ai_record_ids), "demonstration classes must be balanced")
    require(len(human_record_ids) in {3, 7}, "expected 3+3 or 7+7 demonstrations")
    require(len(set(human_record_ids)) == len(human_record_ids), "duplicate HUMAN demonstration")
    require(len(set(ai_record_ids)) == len(ai_record_ids), "duplicate AI demonstration")
    require(not set(human_record_ids) & set(ai_record_ids), "record reused across demonstration classes")
    human_first = int(domain_hash(DEMO_ORDER_DOMAIN, order_identity), 16) % 2 == 0
    result: list[str] = []
    for human, ai in zip(human_record_ids, ai_record_ids, strict=True):
        result.extend((human, ai) if human_first else (ai, human))
    return result


@dataclass(frozen=True)
class CallIdentity:
    condition: str
    review_record_id: str
    review_text_sha256: str
    judge_backend: str
    judge_registry_entry_sha256: str
    model_fingerprint_sha256: str
    repository_revision: str | None
    prompt_sha256: str
    demonstration_set_sha256: str | None
    demonstration_order_sha256: str | None
    tokenizer_config_sha256: str
    chat_template_sha256: str
    chat_template_interface: str
    decoding_sha256: str
    output_schema_sha256: str

    def validated_payload(self) -> dict[str, Any]:
        require(self.condition in ZERO_SHOT_CONDITIONS, "unsupported zero-shot condition")
        require(self.judge_backend in BACKENDS, "unknown judge backend")
        require(self.review_record_id != "", "empty review record ID")
        require(self.chat_template_interface != "", "empty chat-template interface")
        for name in (
            "review_text_sha256",
            "judge_registry_entry_sha256",
            "model_fingerprint_sha256",
            "prompt_sha256",
            "tokenizer_config_sha256",
            "chat_template_sha256",
            "decoding_sha256",
            "output_schema_sha256",
        ):
            value = getattr(self, name)
            require(
                isinstance(value, str)
                and len(value) == 64
                and all(character in "0123456789abcdef" for character in value),
                f"invalid SHA-256: {name}",
            )
        require(
            self.demonstration_set_sha256 is None and self.demonstration_order_sha256 is None,
            "zero-shot identity must not contain demonstrations",
        )
        return {
            "condition": self.condition,
            "review_record_id": self.review_record_id,
            "review_text_sha256": self.review_text_sha256,
            "judge_backend": self.judge_backend,
            "judge_registry_entry_sha256": self.judge_registry_entry_sha256,
            "model_fingerprint_sha256": self.model_fingerprint_sha256,
            "repository_revision": self.repository_revision,
            "prompt_sha256": self.prompt_sha256,
            "demonstration_set_sha256": self.demonstration_set_sha256,
            "demonstration_order_sha256": self.demonstration_order_sha256,
            "tokenizer_config_sha256": self.tokenizer_config_sha256,
            "chat_template_sha256": self.chat_template_sha256,
            "chat_template_interface": self.chat_template_interface,
            "decoding_sha256": self.decoding_sha256,
            "output_schema_sha256": self.output_schema_sha256,
        }

    @property
    def call_id(self) -> str:
        return f"call_{scientific_hash(CALL_ID_DOMAIN, self.validated_payload())}"

