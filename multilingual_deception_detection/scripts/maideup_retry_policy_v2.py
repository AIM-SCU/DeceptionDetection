#!/usr/bin/env python3
"""Shared prospective retry policy for the MAIDE-UP two-backend addendum.

Historical v1 retry builders remain untouched. Fixed vectors below are copied
from their immutable attempt manifests and guard byte-for-byte compatibility.
"""

from __future__ import annotations

import hashlib
import copy
from typing import Any, Mapping, Sequence


SEED_DOMAIN = "maideup-generation-retry-v1"
MAX_RETRY_NUMBER = 3
STRUCTURALLY_VALID_STATUS = "success"
KNOWN_VECTORS = (
    (3216004080, "maideup_human_de_0031", "aya_expanse_8b", 1, 1387317373),
    (3216004080, "maideup_human_de_0031", "aya_expanse_8b", 2, 231726395),
    (3216004080, "maideup_human_de_0031", "aya_expanse_8b", 3, 969118431),
)


class RetryPolicyError(ValueError):
    """Retry seed or terminal-attempt selection violates the frozen policy."""


def retry_seed(
    original_seed: int,
    target_id: str,
    backend_id: str,
    retry_number: int,
) -> int:
    if retry_number not in {1, 2, 3}:
        raise RetryPolicyError("retry_number must be exactly 1, 2, or 3")
    if not isinstance(original_seed, int) or isinstance(original_seed, bool) or original_seed < 0:
        raise RetryPolicyError("original_seed must be a nonnegative integer")
    if not isinstance(target_id, str) or not target_id:
        raise RetryPolicyError("target_id must be a nonempty string")
    if not isinstance(backend_id, str) or not backend_id:
        raise RetryPolicyError("backend_id must be a nonempty string")
    material = (
        f"{SEED_DOMAIN}|{original_seed}|{target_id}|{backend_id}|{retry_number}"
    )
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") % ((2**31) - 1)
    return value or 1


def verify_known_vectors() -> None:
    for original, target, backend, retry_number, expected in KNOWN_VECTORS:
        observed = retry_seed(original, target, backend, retry_number)
        if observed != expected:
            raise RetryPolicyError(
                f"retry vector changed for {target}/{backend}/{retry_number}: "
                f"{observed} != {expected}"
            )


def make_retry_request(
    attempt_zero_request: Mapping[str, Any], retry_number: int
) -> dict[str, Any]:
    """Copy attempt 0 exactly, changing only request identity and generation seed."""
    request_id = attempt_zero_request.get("request_id")
    target_id = attempt_zero_request.get("source_human_review_id")
    backend_id = attempt_zero_request.get("backend_key")
    original_seed = attempt_zero_request.get("generation_seed")
    if not isinstance(request_id, str) or "__retry_" in request_id:
        raise RetryPolicyError("retry construction requires an attempt-0 request")
    row = copy.deepcopy(dict(attempt_zero_request))
    row["request_id"] = f"{request_id}__retry_{retry_number}"
    row["generation_seed"] = retry_seed(
        original_seed, target_id, backend_id, retry_number
    )
    return row


def resolve_terminal_attempt(
    attempts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Choose the earliest structurally valid attempt or the policy terminal state."""
    if not attempts:
        raise RetryPolicyError("at least attempt 0 is required")
    numbers = [attempt.get("attempt_number") for attempt in attempts]
    if numbers != list(range(len(attempts))) or numbers[-1] > MAX_RETRY_NUMBER:
        raise RetryPolicyError("attempts must be ordered, consecutive, and limited to 0..3")
    for attempt in attempts:
        if attempt.get("generation_status") == STRUCTURALLY_VALID_STATUS:
            return {
                "terminal_status": "accepted",
                "accepted_attempt_number": attempt["attempt_number"],
                "accepted_request_id": attempt.get("request_id"),
            }
    if numbers[-1] == MAX_RETRY_NUMBER:
        return {
            "terminal_status": "missing",
            "accepted_attempt_number": None,
            "accepted_request_id": None,
        }
    return {
        "terminal_status": "retry_required",
        "next_attempt_number": numbers[-1] + 1,
        "next_retry_seed_required": True,
    }


verify_known_vectors()
