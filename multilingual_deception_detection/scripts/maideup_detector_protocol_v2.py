#!/usr/bin/env python3
"""MAIDE-UP V2 final classical-detector contracts and population builders.

This module contains no production training or evaluation entry point.  It
projects frozen release rows into detector-only representations, constructs
matched Seen/LOGO populations, and defines fail-closed scientific identities.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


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
SPLITS = ("train", "validation", "test")
REPRESENTATIONS = ("unmasked_primary", "hotel_city_masked")
CLASSIFIERS = ("logistic_regression", "linear_svc")
REGIMES = ("seen", "cross_generator", "logo")
LABELS = {"HUMAN": 0, "GENERATED": 1}
REPLACEMENT_CHARACTER = "\ufffd"
DESCRIPTIVE_LOW_COVERAGE_MAX_NNZ = 5

VECTORIZER_CONFIG = {
    "implementation": "NFCCharTfidfVectorizer_v1",
    "input_field": "rendered_review_text",
    "unicode_normalization": "NFC",
    "lowercase": True,
    "strip_accents": None,
    "analyzer": "char",
    "ngram_range": [3, 5],
    "min_df": 2,
    "max_df": 1.0,
    "max_features": 200000,
    "max_features_status": "FROZEN_VALIDATED_NON_BINDING_GLOBAL_CEILING",
    "binary": False,
    "dtype": "float64",
    "norm": "l2",
    "use_idf": True,
    "smooth_idf": True,
    "sublinear_tf": False,
}
LOGISTIC_REGRESSION_CONFIG = {
    "penalty": "l2",
    "dual": False,
    "tol": 1e-4,
    "C": 1.0,
    "fit_intercept": True,
    "class_weight": "balanced",
    "random_state": 12345,
    "solver": "lbfgs",
    "max_iter": 2000,
    "verbose": 0,
    "warm_start": False,
    "decision_rule": "predict GENERATED iff P(GENERATED) >= 0.5",
    "threshold": 0.5,
    "C_status": "PROVISIONAL_PENDING_VALIDATION_ONLY_SENSITIVITY",
}
LINEAR_SVC_CONFIG = {
    "C": 1.0,
    "C_status": "PROVISIONAL_PENDING_VALIDATION_ONLY_SENSITIVITY",
    "penalty": "l2",
    "loss": "squared_hinge",
    "dual": True,
    "tol": 1e-4,
    "fit_intercept": True,
    "intercept_scaling": 1,
    "class_weight": "balanced",
    "max_iter": 20000,
    "random_state": 12345,
    "decision_rule": "predict GENERATED iff decision_function >= 0",
    "threshold": 0.0,
    "probability_calibration": False,
}


class DetectorProtocolError(RuntimeError):
    """Raised when a detector scientific or population contract is violated."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise DetectorProtocolError(message)


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def scientific_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DetectorProtocolError(f"invalid JSONL at {path}:{line_number}") from exc
            require(isinstance(row, dict), f"non-object JSONL row at {path}:{line_number}")
            yield row


def nfc_text(text: str) -> str:
    require(isinstance(text, str), "detector text must be a string")
    return unicodedata.normalize("NFC", text)


def _casefold_with_source_map(text: str) -> tuple[str, list[int]]:
    folded: list[str] = []
    source_positions: list[int] = []
    for source_position, character in enumerate(text):
        expansion = character.casefold()
        folded.append(expansion)
        source_positions.extend([source_position] * len(expansion))
    return "".join(folded), source_positions


def mask_hotel_city(text: str, hotel_name: str | None, city_name: str | None) -> str:
    """Remove exact metadata-derived spans using NFC + Unicode casefold matching.

    Hotel and city spans are found without fuzzy matching, combined, removed,
    and followed by one global whitespace rule: every Unicode whitespace run is
    collapsed to one ASCII space and leading/trailing whitespace is stripped.
    No sentinel token is inserted.
    """

    normalized = nfc_text(text)
    folded_text, source_map = _casefold_with_source_map(normalized)
    spans: list[tuple[int, int]] = []
    for raw_entity in (hotel_name, city_name):
        if raw_entity is None:
            continue
        entity = nfc_text(str(raw_entity)).strip()
        if not entity:
            continue
        folded_entity = entity.casefold()
        start = 0
        while True:
            match = folded_text.find(folded_entity, start)
            if match < 0:
                break
            end = match + len(folded_entity)
            spans.append((source_map[match], source_map[end - 1] + 1))
            start = end
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    pieces: list[str] = []
    cursor = 0
    for start, end in merged:
        pieces.append(normalized[cursor:start])
        cursor = end
    pieces.append(normalized[cursor:])
    return re.sub(r"\s+", " ", "".join(pieces), flags=re.UNICODE).strip()


def detector_text(row: Mapping[str, Any], representation: str) -> str:
    require(representation in REPRESENTATIONS, f"unknown representation: {representation}")
    source = row.get("rendered_review_text")
    require(isinstance(source, str), "release row lacks rendered_review_text")
    if representation == "unmasked_primary":
        return nfc_text(source)
    return mask_hotel_city(source, row.get("hotel_name"), row.get("city_name"))


def project_detector_row(row: Mapping[str, Any], representation: str) -> dict[str, Any]:
    """Project a frozen row without concatenating any metadata into detector text."""

    label = row.get("detector_label")
    require(label in LABELS, f"invalid detector label: {label}")
    text = detector_text(row, representation)
    return {
        "record_id": row["record_id"],
        "target_id": row["target_id"],
        "language": row["language"],
        "split": row["original_split"],
        "backend": row.get("backend"),
        "label": LABELS[label],
        "representation": representation,
        "text": text,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def population_hash(target_ids: Iterable[str]) -> str:
    values = sorted(target_ids)
    require(len(values) == len(set(values)), "duplicate target in population hash input")
    return scientific_hash({"target_ids": values})


def validate_matched_core_rows(
    rows: Sequence[Mapping[str, Any]], eligible_target_ids: Iterable[str]
) -> dict[str, dict[str, Mapping[str, Any]]]:
    eligible = set(eligible_target_ids)
    by_target: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    split_by_target: dict[str, str] = {}
    for row in rows:
        target = str(row["target_id"])
        if target not in eligible:
            continue
        source = "human" if row["detector_label"] == "HUMAN" else str(row["backend"])
        require(source not in by_target[target], f"duplicate source for target: {target}/{source}")
        by_target[target][source] = row
        split = str(row["original_split"])
        require(split in SPLITS, f"invalid split: {split}")
        prior = split_by_target.setdefault(target, split)
        require(prior == split, f"split disagreement within target: {target}")
    require(set(by_target) == eligible, "eligible target rows are incomplete")
    required_sources = {"human", *BACKENDS}
    for target, sources in by_target.items():
        require(set(sources) == required_sources, f"target lacks identical eight-backend coverage: {target}")
    split_sets = {
        split: {target for target, observed in split_by_target.items() if observed == split}
        for split in SPLITS
    }
    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            require(not split_sets[left] & split_sets[right], f"target leakage: {left}/{right}")
    return by_target


def _select_population(
    by_target: Mapping[str, Mapping[str, Mapping[str, Any]]],
    language: str,
    split: str,
    sources: Sequence[str],
    representation: str,
) -> list[dict[str, Any]]:
    require(language in LANGUAGES, f"unknown language: {language}")
    require(split in SPLITS, f"unknown split: {split}")
    result: list[dict[str, Any]] = []
    for target in sorted(by_target):
        target_rows = by_target[target]
        human = target_rows["human"]
        if human["language"] != language or human["original_split"] != split:
            continue
        for source in sources:
            result.append(project_detector_row(target_rows[source], representation))
    return result


def build_seen_population(
    by_target: Mapping[str, Mapping[str, Mapping[str, Any]]],
    language: str,
    generator: str,
    split: str,
    representation: str = "unmasked_primary",
) -> list[dict[str, Any]]:
    require(generator in BACKENDS, f"unknown generator: {generator}")
    return _select_population(by_target, language, split, ("human", generator), representation)


def build_logo_population(
    by_target: Mapping[str, Mapping[str, Mapping[str, Any]]],
    language: str,
    heldout_generator: str,
    split: str,
    representation: str = "unmasked_primary",
) -> list[dict[str, Any]]:
    require(heldout_generator in BACKENDS, f"unknown held-out generator: {heldout_generator}")
    sources = (
        ("human", heldout_generator)
        if split == "test"
        else ("human", *(backend for backend in BACKENDS if backend != heldout_generator))
    )
    return _select_population(by_target, language, split, sources, representation)


@dataclass(frozen=True)
class ScientificIdentity:
    release_manifest_sha256: str
    detector_eligibility_overlay_sha256: str
    detector_matched_population_sha256: str
    language: str
    regime: str
    source_generator: str | None
    target_generator: str | None
    heldout_generator: str | None
    representation: str
    vectorizer_configuration_sha256: str
    classifier: str
    classifier_configuration_sha256: str
    seed: int
    split: str
    run_id: str
    attempt_id: str
    model_identity: str

    def validated(self) -> dict[str, Any]:
        value = asdict(self)
        for field in (
            "release_manifest_sha256",
            "detector_eligibility_overlay_sha256",
            "detector_matched_population_sha256",
            "vectorizer_configuration_sha256",
            "classifier_configuration_sha256",
        ):
            require(
                isinstance(value[field], str)
                and len(value[field]) == 64
                and all(character in "0123456789abcdef" for character in value[field]),
                f"invalid SHA-256 identity: {field}",
            )
        require(self.language in LANGUAGES, "invalid identity language")
        require(self.regime in REGIMES, "invalid identity regime")
        require(self.representation in REPRESENTATIONS, "invalid identity representation")
        require(self.classifier in CLASSIFIERS, "invalid identity classifier")
        require(self.split in SPLITS, "invalid identity split")
        require(self.seed == 12345, "identity seed differs from frozen seed")
        require(bool(self.run_id) and bool(self.attempt_id) and bool(self.model_identity), "incomplete run identity")
        if self.regime == "seen":
            require(self.source_generator in BACKENDS, "seen source generator missing")
            require(self.target_generator == self.source_generator, "seen source/target mismatch")
            require(self.heldout_generator is None, "seen identity has held-out generator")
        elif self.regime == "cross_generator":
            require(self.source_generator in BACKENDS, "cross-generator source missing")
            require(self.target_generator in BACKENDS, "cross-generator target missing")
            require(self.target_generator != self.source_generator, "cross-generator diagonal is a seen cell")
            require(self.heldout_generator is None, "cross-generator identity has held-out generator")
        else:
            require(self.source_generator is None, "LOGO source_generator must be null")
            require(self.heldout_generator in BACKENDS, "LOGO held-out generator missing")
            require(self.target_generator == self.heldout_generator, "LOGO target must be held-out generator")
        return value

    @property
    def identity_sha256(self) -> str:
        return scientific_hash(self.validated())


class IdentityRegistry:
    """Reject duplicate complete identities; no legacy language/generator lookup."""

    def __init__(self) -> None:
        self._identities: dict[str, dict[str, Any]] = {}

    def add(self, identity: ScientificIdentity) -> str:
        payload = identity.validated()
        key = scientific_hash(payload)
        require(key not in self._identities, f"duplicate scientific identity: {key}")
        self._identities[key] = payload
        return key

    def lookup(self, identity: ScientificIdentity) -> Mapping[str, Any]:
        key = scientific_hash(identity.validated())
        require(key in self._identities, f"scientific identity not found: {key}")
        return self._identities[key]


def classifier_config(classifier: str) -> dict[str, Any]:
    require(classifier in CLASSIFIERS, f"unknown classifier: {classifier}")
    return dict(
        LOGISTIC_REGRESSION_CONFIG
        if classifier == "logistic_regression"
        else LINEAR_SVC_CONFIG
    )


def model_identity(
    language: str,
    regime: str,
    classifier: str,
    source_generator: str | None = None,
    heldout_generator: str | None = None,
    representation: str = "unmasked_primary",
) -> str:
    if regime in {"seen", "cross_generator"}:
        require(source_generator in BACKENDS, "source generator required")
        training_source = str(source_generator)
    else:
        require(regime == "logo" and heldout_generator in BACKENDS, "held-out generator required")
        training_source = f"all_except_{heldout_generator}"
    return "::".join((language, regime if regime == "logo" else "source", training_source, representation, classifier))


def build_evaluation_identities(
    classifier: str,
    release_sha256: str,
    overlay_sha256: str,
    population_sha256: str,
    representation: str = "unmasked_primary",
    run_id: str = "planned",
    attempt_id: str = "attempt_0",
) -> list[ScientificIdentity]:
    require(classifier in CLASSIFIERS, "invalid classifier")
    vectorizer_sha = scientific_hash(VECTORIZER_CONFIG | {"lowercase": VECTORIZER_CONFIG["lowercase"]})
    classifier_sha = scientific_hash(classifier_config(classifier))
    result: list[ScientificIdentity] = []
    for language in LANGUAGES:
        for source in BACKENDS:
            trained_model = model_identity(language, "seen", classifier, source_generator=source, representation=representation)
            for target in BACKENDS:
                result.append(
                    ScientificIdentity(
                        release_sha256,
                        overlay_sha256,
                        population_sha256,
                        language,
                        "seen" if source == target else "cross_generator",
                        source,
                        target,
                        None,
                        representation,
                        vectorizer_sha,
                        classifier,
                        classifier_sha,
                        12345,
                        "test",
                        run_id,
                        attempt_id,
                        trained_model,
                    )
                )
    return result


def build_logo_identities(
    classifier: str,
    release_sha256: str,
    overlay_sha256: str,
    population_sha256: str,
    representation: str = "unmasked_primary",
    run_id: str = "planned",
    attempt_id: str = "attempt_0",
) -> list[ScientificIdentity]:
    vectorizer_sha = scientific_hash(VECTORIZER_CONFIG)
    classifier_sha = scientific_hash(classifier_config(classifier))
    result = []
    for language in LANGUAGES:
        for heldout in BACKENDS:
            result.append(
                ScientificIdentity(
                    release_sha256,
                    overlay_sha256,
                    population_sha256,
                    language,
                    "logo",
                    None,
                    heldout,
                    heldout,
                    representation,
                    vectorizer_sha,
                    classifier,
                    classifier_sha,
                    12345,
                    "test",
                    run_id,
                    attempt_id,
                    model_identity(language, "logo", classifier, heldout_generator=heldout, representation=representation),
                )
            )
    return result


def validate_input_hashes(
    release_manifest: Path,
    overlay: Path,
    matched_population: Path,
    expected_release_sha256: str,
    expected_overlay_sha256: str,
    expected_population_sha256: str,
) -> None:
    expected = {
        release_manifest: expected_release_sha256,
        overlay: expected_overlay_sha256,
        matched_population: expected_population_sha256,
    }
    for path, digest in expected.items():
        require(sha256_file(path) == digest, f"scientific input hash mismatch: {path}")


def validate_train_only_vectorizer_contract(
    fit_split: str, transformed_splits: Iterable[str]
) -> None:
    require(fit_split == "train", "vectorizer may only be fitted on train")
    transformed = tuple(transformed_splits)
    require(all(split in SPLITS for split in transformed), "unknown transform split")
    require(transformed.count("train") <= 1, "train transform listed more than once")


def validate_fit_convergence(
    n_iter: int | Sequence[int], max_iter: int, warning_records: Iterable[Mapping[str, Any]]
) -> None:
    iterations = [n_iter] if isinstance(n_iter, int) else list(n_iter)
    require(iterations, "missing n_iter_ provenance")
    warnings_seen = list(warning_records)
    for warning in warnings_seen:
        warning_class = str(warning.get("warning_class", ""))
        require("ConvergenceWarning" not in warning_class, "fit invalid: ConvergenceWarning")
    require(max(iterations) < max_iter, "fit invalid: n_iter_ reached max_iter")


def population_shape(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    targets = {str(row["target_id"]) for row in rows}
    labels = Counter(int(row["label"]) for row in rows)
    return {"rows": len(rows), "targets": len(targets), "labels": dict(sorted(labels.items()))}
