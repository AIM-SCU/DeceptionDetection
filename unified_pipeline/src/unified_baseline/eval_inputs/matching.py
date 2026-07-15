from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ..data.preprocess import normalize_token
from ..data.schema import PairwiseEvalInputRow


class PairwiseSourceRow(Protocol):
    review_id: str
    text: str
    label: str
    language: str
    domain: str
    sentiment: str | None


@dataclass(frozen=True, slots=True)
class MatchSelection:
    anchor_review_id: str
    matched_review_ids: tuple[str, ...]


def stable_anchor_seed(global_seed: int, anchor_review_id: str) -> int:
    payload = f"{global_seed}:{anchor_review_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def select_matched_rows(
    anchor_row: PairwiseSourceRow,
    candidate_rows: Sequence[PairwiseSourceRow],
    *,
    global_seed: int,
    k_match: int,
    exclude_self: bool = False,
) -> tuple[PairwiseSourceRow, ...]:
    if k_match <= 0:
        return tuple()

    eligible_rows = tuple(
        sorted(
            (
                row
                for row in candidate_rows
                if not exclude_self or row.review_id != anchor_row.review_id
            ),
            key=lambda row: row.review_id,
        )
    )
    if not eligible_rows:
        return tuple()

    rng = random.Random(stable_anchor_seed(global_seed, anchor_row.review_id))
    selected_rows: list[PairwiseSourceRow] = []
    selected_ids: set[str] = set()
    remaining = k_match

    for tier in range(4):
        tier_rows = tuple(
            row
            for row in eligible_rows
            if row.review_id not in selected_ids and _match_tier(anchor_row, row) == tier
        )
        if not tier_rows:
            continue

        if len(tier_rows) <= remaining:
            chosen_rows = tier_rows
        else:
            chosen_rows = tuple(sorted(rng.sample(list(tier_rows), remaining), key=lambda row: row.review_id))

        selected_rows.extend(chosen_rows)
        selected_ids.update(row.review_id for row in chosen_rows)
        remaining = k_match - len(selected_rows)
        if remaining <= 0:
            break

    return tuple(selected_rows)


def build_comparison_group_id(
    pair_family: str,
    anchor_review_id: str,
    counterpart_review_id: str,
    k_index: int,
) -> str:
    return f"{pair_family}::{anchor_review_id}::{counterpart_review_id}::k{k_index}"


def build_swap_balanced_pair_rows(
    *,
    pair_family: str,
    anchor_row: PairwiseSourceRow,
    counterpart_row: PairwiseSourceRow,
    comparison_group_id: str,
    k_index: int,
    generated_review_id: str,
    human_review_id: str,
) -> tuple[PairwiseEvalInputRow, PairwiseEvalInputRow]:
    # The generated/human provenance columns stay fixed across the swapped and unswapped rows.
    # For homogeneous controls these fields carry the first/second row ids in the unswapped order.
    base_kwargs = {
        "comparison_group_id": comparison_group_id,
        "pair_family": pair_family,
        "k_index": k_index,
        "anchor_review_id": anchor_row.review_id,
        "anchor_label": anchor_row.label,
        "generated_review_id": generated_review_id,
        "human_review_id": human_review_id,
        "language": anchor_row.language,
        "domain": anchor_row.domain,
        "sentiment": anchor_row.sentiment,
    }

    unswapped = PairwiseEvalInputRow(
        pair_id=f"{comparison_group_id}::swap0",
        swap_flag=False,
        left_review_id=anchor_row.review_id,
        right_review_id=counterpart_row.review_id,
        left_text=anchor_row.text,
        right_text=counterpart_row.text,
        left_label=anchor_row.label,
        right_label=counterpart_row.label,
        **base_kwargs,
    )
    swapped = PairwiseEvalInputRow(
        pair_id=f"{comparison_group_id}::swap1",
        swap_flag=True,
        left_review_id=counterpart_row.review_id,
        right_review_id=anchor_row.review_id,
        left_text=counterpart_row.text,
        right_text=anchor_row.text,
        left_label=counterpart_row.label,
        right_label=anchor_row.label,
        **base_kwargs,
    )
    return unswapped, swapped


def _match_tier(anchor_row: PairwiseSourceRow, candidate_row: PairwiseSourceRow) -> int:
    anchor_language = normalize_token(anchor_row.language)
    candidate_language = normalize_token(candidate_row.language)
    anchor_domain = normalize_token(anchor_row.domain)
    candidate_domain = normalize_token(candidate_row.domain)

    if anchor_language == candidate_language and anchor_domain == candidate_domain:
        anchor_sentiment = normalize_token(anchor_row.sentiment)
        candidate_sentiment = normalize_token(candidate_row.sentiment)
        if anchor_sentiment is not None and anchor_sentiment == candidate_sentiment:
            return 0
        return 1

    if anchor_language == candidate_language:
        return 2

    return 3
