from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Sequence

from ..data.preprocess import normalize_token
from ..data.schema import CanonicalReviewRow
from .prompt_loader import LoadedGenerationPrompt


@dataclass(frozen=True, slots=True)
class SelectedExemplarBatch:
    target_review_id: str
    exemplar_rows: tuple[CanonicalReviewRow, ...]
    selection_strategy: str = "random_same_sentiment"
    fallback_notes: tuple[str, ...] = ()

    @property
    def exemplar_review_ids(self) -> tuple[str, ...]:
        return tuple(row.review_id for row in self.exemplar_rows)


def _stable_seed(global_seed: int, prompt: LoadedGenerationPrompt, target_review_id: str, tier_name: str) -> int:
    base_seed = prompt.fewshot.exemplar_seed if prompt.fewshot.exemplar_seed is not None else global_seed
    payload = f"{base_seed}:{prompt.fewshot.seed_offset}:{target_review_id}:{tier_name}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return int(digest, 16)


def _same_language(row: CanonicalReviewRow, target: CanonicalReviewRow) -> bool:
    return normalize_token(row.language) == normalize_token(target.language)


def _same_sentiment(row: CanonicalReviewRow, target: CanonicalReviewRow) -> bool:
    target_sentiment = normalize_token(target.sentiment)
    row_sentiment = normalize_token(row.sentiment)
    return target_sentiment is not None and row_sentiment is not None and row_sentiment == target_sentiment


def _length_bin(row: CanonicalReviewRow) -> str:
    count = len((row.text or "").split())
    if count < 20:
        return "short"
    if count < 60:
        return "medium"
    return "long"


def _same_length_bin(row: CanonicalReviewRow, target: CanonicalReviewRow) -> bool:
    return _length_bin(row) == _length_bin(target)


def _metadata_value(row: CanonicalReviewRow, key: str) -> str | None:
    try:
        value = row.metadata_dict().get(key)
    except ValueError:
        return None
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _same_topic_cluster(row: CanonicalReviewRow, target: CanonicalReviewRow) -> bool:
    target_topic = _metadata_value(target, "topic_cluster")
    row_topic = _metadata_value(row, "topic_cluster")
    return target_topic is not None and row_topic is not None and row_topic == target_topic


def select_exemplars(
    exemplar_rows: Sequence[CanonicalReviewRow],
    target_row: CanonicalReviewRow,
    prompt: LoadedGenerationPrompt,
    *,
    global_seed: int,
) -> SelectedExemplarBatch:
    k = prompt.num_exemplars
    if k <= 0:
        return SelectedExemplarBatch(
            target_review_id=target_row.review_id,
            exemplar_rows=(),
            selection_strategy=prompt.fewshot.selection_strategy,
        )

    candidates = sorted(exemplar_rows, key=lambda row: row.review_id)
    if prompt.fewshot.prevent_eval_exemplar_overlap:
        candidates = [
            row
            for row in candidates
            if normalize_token(row.split) == normalize_token(prompt.fewshot.exemplar_pool_split)
        ]
    selected: list[CanonicalReviewRow] = []
    selected_ids: set[str] = set()
    fallback_notes: list[str] = []

    tiers = _build_selection_tiers(candidates, target_row, prompt)

    for tier_index, tier_candidates in enumerate(tiers):
        remaining = k - len(selected)
        if remaining <= 0:
            break

        eligible = [row for row in tier_candidates if row.review_id not in selected_ids]
        if not eligible:
            continue

        tier_selection = _select_from_tier(
            eligible,
            target_row,
            prompt,
            global_seed=global_seed,
            k=remaining,
            tier_name=f"tier_{tier_index}",
        )
        for row in tier_selection:
            if row.review_id in selected_ids:
                continue
            selected.append(row)
            selected_ids.add(row.review_id)
            if len(selected) >= k:
                break
        if len(selected) < k and tier_index == 0:
            fallback_notes.append(
                f"insufficient primary-tier exemplars for target={target_row.review_id}; "
                f"selected={len(selected)} requested={k}"
            )

    selected.sort(key=lambda row: row.review_id)
    if len(selected) < k:
        fallback_notes.append(
            f"insufficient exemplar pool for target={target_row.review_id}; selected={len(selected)} requested={k}"
        )
    return SelectedExemplarBatch(
        target_review_id=target_row.review_id,
        exemplar_rows=tuple(selected),
        selection_strategy=prompt.fewshot.selection_strategy,
        fallback_notes=tuple(fallback_notes),
    )


def _build_selection_tiers(
    candidates: Sequence[CanonicalReviewRow],
    target_row: CanonicalReviewRow,
    prompt: LoadedGenerationPrompt,
) -> tuple[list[CanonicalReviewRow], ...]:
    language = [row for row in candidates if _same_language(row, target_row)]
    base = language or list(candidates)

    filters = []
    if prompt.fewshot.match_sentiment:
        filters.append(_same_sentiment)
    if prompt.fewshot.selection_strategy in {"length_matched", "length_and_topic_matched"} or prompt.fewshot.match_length_bin:
        filters.append(_same_length_bin)
    if prompt.fewshot.selection_strategy in {"topic_matched", "length_and_topic_matched"} or prompt.fewshot.match_topic_cluster:
        filters.append(_same_topic_cluster)

    tiers: list[list[CanonicalReviewRow]] = []
    for keep_count in range(len(filters), -1, -1):
        active = filters[:keep_count]
        tier = [row for row in base if all(predicate(row, target_row) for predicate in active)]
        if tier:
            tiers.append(tier)
    if base not in tiers:
        tiers.append(base)
    if candidates and list(candidates) not in tiers:
        tiers.append(list(candidates))
    return tuple(tiers)


def _select_from_tier(
    candidates: Sequence[CanonicalReviewRow],
    target_row: CanonicalReviewRow,
    prompt: LoadedGenerationPrompt,
    *,
    global_seed: int,
    k: int,
    tier_name: str,
) -> list[CanonicalReviewRow]:
    if not candidates:
        return []
    if len(candidates) <= k:
        return list(sorted(candidates, key=lambda row: row.review_id))

    rng = random.Random(_stable_seed(global_seed, prompt, target_row.review_id, tier_name))
    sampled = rng.sample(list(candidates), k)
    return list(sorted(sampled, key=lambda row: row.review_id))
