#!/usr/bin/env python3
"""Validate the frozen detector analysis addendum and exercise synthetic rules.

This module contains bounded, data-agnostic helpers only. It has no canonical
metric/prediction loader and no Stage-M2 execution command.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_CONTRACT = ROOT / "data/evaluation/maideup_multigen_v2/detector_analysis_v1/detector_analysis_contract_v1.json"
ANALYSIS_CONTRACT_SHA256 = "8441efde6294cfef58a2593d949001ba9075963a064d03c4066987ef00521d5e"
ANALYSIS_CONTRACT_PAYLOAD_SHA256 = "39b0cad2c6ed49931a258bb03514adceae23941f468084f1f5b7ded061bed273"
METRIC_SPECIFICATION_SHA256 = "13bca81a00e784bb7d857eb71c189f844e687204761f94f3bc44f720bc1980bf"
PREDICTION_RECONCILIATION_SHA256 = "282a2bd77740d1267cdecff275a5c5598f4a9603f7ab9aa4177a0dc9233b3841"
VALIDATION_PROTOCOL_V2_SHA256 = "2df92e34df611bcc2327096053ac3854f8dcdfe70c9666794866f515d3078210"
OLDER_PROTOCOL_SHA256 = "9285e557c50501b5b61a627b65fb760eb92f81d4fcb98f3ce2603527d17d3b86"

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 12345
PRIMARY_METRICS = ("generated_f1", "balanced_accuracy")
CELL_FIELDS = {
    "classifier", "language", "regime", "source_generator",
    "target_generator", "heldout_generator", "test_population_sha256",
    "metric", "value",
}


class AnalysisContractError(RuntimeError):
    """An analysis-contract, aggregation, resampling, or pairing rule failed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AnalysisContractError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scientific_hash(value: Any) -> str:
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_analysis_contract(path: Path = ANALYSIS_CONTRACT) -> dict[str, Any]:
    require(not path.stat().st_mode & 0o222, "analysis contract is mutable")
    require(sha256_file(path) == ANALYSIS_CONTRACT_SHA256, "analysis contract file hash mismatch")
    value = json.loads(path.read_text(encoding="utf-8"))
    payload = dict(value); claimed = payload.pop("analysis_contract_payload_sha256", None)
    require(claimed == ANALYSIS_CONTRACT_PAYLOAD_SHA256 == scientific_hash(payload), "analysis contract payload hash mismatch")
    require(value.get("schema_version") == "maideup_detector_analysis_contract_v1", "wrong analysis contract schema")
    require(value.get("status") == "FROZEN_BEFORE_CANONICAL_METRIC_EXECUTION", "analysis contract is not frozen")
    authorities = value.get("authorities", {})
    expected_files = {
        "final_methodology_freeze_file_sha256": ROOT / authorities["final_methodology_freeze_path"],
        "prediction_reconciliation_file_sha256": ROOT / authorities["prediction_reconciliation_path"],
        "stage_m1_metric_specification_file_sha256": ROOT / authorities["stage_m1_metric_specification_path"],
        "validation_protocol_v2_file_sha256": ROOT / authorities["validation_protocol_v2_path"],
        "non_superseded_statistical_protocol_file_sha256": ROOT / authorities["non_superseded_statistical_protocol_path"],
    }
    for field, artifact in expected_files.items():
        require(sha256_file(artifact) == authorities[field], f"analysis authority hash mismatch: {artifact}")
    require(authorities["prediction_reconciliation_file_sha256"] == PREDICTION_RECONCILIATION_SHA256, "wrong prediction reconciliation authority")
    require(authorities["stage_m1_metric_specification_file_sha256"] == METRIC_SPECIFICATION_SHA256, "wrong metric specification authority")
    require(authorities["validation_protocol_v2_file_sha256"] == VALIDATION_PROTOCOL_V2_SHA256, "wrong v2 protocol authority")
    require(authorities["non_superseded_statistical_protocol_file_sha256"] == OLDER_PROTOCOL_SHA256, "wrong older statistical authority")
    require(value.get("point_metric_contract_unchanged") is True, "Stage-M1 metric contract changed")
    require(value["canonical_estimand"] == {
        **value["canonical_estimand"], "name": "language_balanced_macro_average_of_scientific_cells",
        "row_level_pooling": False, "test_example_count_weighting": False,
        "languages_fixed_equal_weight": True, "language_weight": 0.1,
    }, "canonical estimand mismatch")
    require(value["regime_aggregation"]["cross_regime_composite"] is False, "cross-regime composite is forbidden")
    require(value["regime_aggregation"]["missing_cell_policy"] == "FAIL_CLOSED_NO_RENORMALIZATION_NO_OMISSION_NO_IMPUTATION_NO_SUBSTITUTION", "missingness rule mismatch")
    bootstrap = value["bootstrap"]
    require(bootstrap["cluster_unit"] == "target_id" and bootstrap["stratification"] == "language", "bootstrap cluster/stratification mismatch")
    require(bootstrap["replicates"] == BOOTSTRAP_REPLICATES and bootstrap["seed"] == BOOTSTRAP_SEED, "bootstrap replicate/seed mismatch")
    require(bootstrap["interval_method"] == "percentile" and bootstrap["lower_percentile"] == 2.5 and bootstrap["upper_percentile"] == 97.5, "bootstrap interval mismatch")
    require(bootstrap["rng_api"] == "numpy.random.Generator(numpy.random.PCG64(seed))", "bootstrap RNG API mismatch")
    require(value["metric_roles"]["primary_inferential"] == list(PRIMARY_METRICS), "primary inference metric mismatch")
    require(value["inference_reporting"]["p_values"] is False and value["inference_reporting"]["multiplicity_correction"] is False, "NHST/multiplicity policy mismatch")
    require(value["unresolved_pre_performance_scientific_choices"] == [], "analysis contract retains unresolved choices")
    return value


def _validate_cell(cell: Mapping[str, Any]) -> dict[str, Any]:
    require(isinstance(cell, Mapping) and set(cell) == CELL_FIELDS, "wrong synthetic scientific-cell schema; row weights are forbidden")
    value = dict(cell)
    require(value["classifier"] in {"logistic_regression", "linear_svc"}, "invalid classifier")
    require(isinstance(value["language"], str) and value["language"], "invalid language")
    require(isinstance(value["metric"], str) and value["metric"], "invalid metric")
    require(isinstance(value["value"], (int, float)) and not isinstance(value["value"], bool) and math.isfinite(value["value"]), "invalid metric value")
    source, target, heldout, regime = value["source_generator"], value["target_generator"], value["heldout_generator"], value["regime"]
    if regime == "seen":
        require(isinstance(source, str) and source == target and heldout is None, "invalid Seen cell")
    elif regime == "cross_generator":
        require(isinstance(source, str) and isinstance(target, str) and source != target and heldout is None, "invalid cross cell")
    elif regime == "logo":
        require(source is None and isinstance(heldout, str) and target == heldout, "invalid LOGO cell")
    else:
        raise AnalysisContractError("invalid regime")
    require(isinstance(value["test_population_sha256"], str) and len(value["test_population_sha256"]) == 64, "invalid test population hash")
    return value


def _expected_keys(languages: Sequence[str], generators: Sequence[str], regime: str) -> set[tuple[str, str | None, str, str | None]]:
    if regime == "seen":
        return {(language, generator, generator, None) for language in languages for generator in generators}
    if regime == "cross_generator":
        return {(language, source, target, None) for language in languages for source in generators for target in generators if source != target}
    if regime == "logo":
        return {(language, None, generator, generator) for language in languages for generator in generators}
    raise AnalysisContractError("invalid regime")


def complete_regime_grid(cells: Sequence[Mapping[str, Any]], languages: Sequence[str], generators: Sequence[str], classifier: str, metric: str, regime: str) -> dict[tuple[str, str | None, str, str | None], dict[str, Any]]:
    require(len(set(languages)) == len(languages) and len(set(generators)) == len(generators), "duplicate language or generator authority")
    selected = [_validate_cell(cell) for cell in cells if cell.get("classifier") == classifier and cell.get("metric") == metric and cell.get("regime") == regime]
    indexed: dict[tuple[str, str | None, str, str | None], dict[str, Any]] = {}
    for cell in selected:
        key = (cell["language"], cell["source_generator"], cell["target_generator"], cell["heldout_generator"])
        require(key not in indexed, "duplicate scientific cell")
        indexed[key] = cell
    expected = _expected_keys(languages, generators, regime)
    require(set(indexed) == expected, "missing or unexpected scientific cell; weight renormalization forbidden")
    return indexed


def language_balanced_regime_mean(cells: Sequence[Mapping[str, Any]], languages: Sequence[str], generators: Sequence[str], classifier: str, metric: str, regime: str, *, weighting: str = "equal_cells_within_fixed_equal_languages") -> float:
    require(weighting == "equal_cells_within_fixed_equal_languages", "row-count or alternative weighting is forbidden")
    indexed = complete_regime_grid(cells, languages, generators, classifier, metric, regime)
    language_means = []
    for language in languages:
        values = [cell["value"] for key, cell in indexed.items() if key[0] == language]
        language_means.append(sum(values) / len(values))
    return sum(language_means) / len(language_means)


def language_summaries(cells: Sequence[Mapping[str, Any]], languages: Sequence[str], generators: Sequence[str], classifier: str, metric: str, regime: str) -> dict[str, float]:
    indexed = complete_regime_grid(cells, languages, generators, classifier, metric, regime)
    return {language: sum(cell["value"] for key, cell in indexed.items() if key[0] == language) / sum(key[0] == language for key in indexed) for language in languages}


def generator_summaries(cells: Sequence[Mapping[str, Any]], languages: Sequence[str], generators: Sequence[str], classifier: str, metric: str) -> dict[str, dict[Any, float]]:
    seen = complete_regime_grid(cells, languages, generators, classifier, metric, "seen")
    cross = complete_regime_grid(cells, languages, generators, classifier, metric, "cross_generator")
    logo = complete_regime_grid(cells, languages, generators, classifier, metric, "logo")
    def mean(values: Sequence[float]) -> float: return sum(values) / len(values)
    return {
        "seen_generator": {g: mean([seen[(language, g, g, None)]["value"] for language in languages]) for g in generators},
        "logo_heldout_generator": {g: mean([logo[(language, None, g, g)]["value"] for language in languages]) for g in generators},
        "cross_source_generator": {source: mean([mean([cross[(language, source, target, None)]["value"] for target in generators if target != source]) for language in languages]) for source in generators},
        "cross_target_generator": {target: mean([mean([cross[(language, source, target, None)]["value"] for source in generators if source != target]) for language in languages]) for target in generators},
        "cross_ordered_pair": {(source, target): mean([cross[(language, source, target, None)]["value"] for language in languages]) for source in generators for target in generators if source != target},
    }


def bootstrap_rng(seed: int = BOOTSTRAP_SEED) -> np.random.Generator:
    require(seed == BOOTSTRAP_SEED, "canonical bootstrap seed is frozen")
    return np.random.Generator(np.random.PCG64(seed))


def stratified_target_resample(target_ids_by_language: Mapping[str, Sequence[str]], rng: np.random.Generator) -> dict[str, tuple[str, ...]]:
    require(isinstance(rng, np.random.Generator), "bootstrap requires numpy.random.Generator")
    result = {}
    for language in sorted(target_ids_by_language):
        targets = tuple(target_ids_by_language[language])
        require(targets and len(set(targets)) == len(targets), "invalid target-ID stratum")
        indices = rng.integers(low=0, high=len(targets), size=len(targets))
        result[language] = tuple(targets[int(index)] for index in indices)
    return result


def resample_clustered_rows(rows: Sequence[Mapping[str, Any]], sampled_targets: Sequence[str], language: str) -> list[dict[str, Any]]:
    by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        require(set(row) == {"language", "target_id", "label", "value"}, "wrong synthetic bootstrap-row schema")
        require(row["language"] == language and row["label"] in (0, 1), "invalid clustered row")
        by_target[str(row["target_id"])].append(dict(row))
    require(all(len(pair) == 2 and {item["label"] for item in pair} == {0, 1} for pair in by_target.values()), "HUMAN/GENERATED target cluster is incomplete")
    output = []
    for target in sampled_targets:
        require(target in by_target, "resample contains unknown target")
        output.extend(dict(row) for row in sorted(by_target[target], key=lambda item: item["label"]))
    return output


def require_common_resample(plans: Sequence[Mapping[str, Sequence[str]]]) -> None:
    require(plans, "missing paired resample plans")
    canonical = {language: tuple(targets) for language, targets in plans[0].items()}
    require(all({language: tuple(targets) for language, targets in plan.items()} == canonical for plan in plans[1:]), "paired comparisons require one common resample")


def percentile_interval(values: Sequence[float]) -> tuple[float, float]:
    require(values and all(isinstance(value, (int, float)) and math.isfinite(value) for value in values), "invalid bootstrap replicate values")
    lower, upper = np.percentile(np.asarray(values, dtype=float), [2.5, 97.5], method="linear")
    return float(lower), float(upper)


def paired_classifier_deltas(cells: Sequence[Mapping[str, Any]], regime: str, metric: str) -> list[dict[str, Any]]:
    selected = [_validate_cell(cell) for cell in cells if cell.get("regime") == regime and cell.get("metric") == metric]
    indexed = {(cell["classifier"], cell["language"], cell["source_generator"], cell["target_generator"], cell["heldout_generator"]): cell for cell in selected}
    require(len(indexed) == len(selected), "duplicate classifier comparison cell")
    identities = {(cell["language"], cell["source_generator"], cell["target_generator"], cell["heldout_generator"]) for cell in selected}
    output = []
    for language, source, target, heldout in sorted(identities, key=str):
        lr = indexed.get(("logistic_regression", language, source, target, heldout)); svc = indexed.get(("linear_svc", language, source, target, heldout))
        require(lr is not None and svc is not None, "classifier pairing is incomplete")
        require(lr["test_population_sha256"] == svc["test_population_sha256"], "classifier pairing uses different TEST populations")
        output.append({"language": language, "source_generator": source, "target_generator": target, "heldout_generator": heldout, "delta": svc["value"] - lr["value"]})
    return output


def logo_seen_deltas(cells: Sequence[Mapping[str, Any]], classifier: str, metric: str) -> list[dict[str, Any]]:
    selected = [_validate_cell(cell) for cell in cells if cell.get("classifier") == classifier and cell.get("metric") == metric]
    seen = {(cell["language"], cell["target_generator"]): cell for cell in selected if cell["regime"] == "seen"}
    logo = {(cell["language"], cell["heldout_generator"]): cell for cell in selected if cell["regime"] == "logo"}
    require(len(seen) + len(logo) == sum(cell["regime"] in {"seen", "logo"} for cell in selected), "duplicate LOGO/Seen comparison cell")
    require(set(seen) == set(logo), "LOGO/Seen pairing is incomplete or target mismatched")
    output = []
    for key in sorted(seen):
        require(seen[key]["test_population_sha256"] == logo[key]["test_population_sha256"], "LOGO/Seen pairing uses different TEST populations")
        output.append({"language": key[0], "generator": key[1], "delta": logo[key]["value"] - seen[key]["value"]})
    return output


def cross_target_seen_deltas(cells: Sequence[Mapping[str, Any]], classifier: str, metric: str) -> list[dict[str, Any]]:
    selected = [_validate_cell(cell) for cell in cells if cell.get("classifier") == classifier and cell.get("metric") == metric]
    seen = {(cell["language"], cell["target_generator"]): cell for cell in selected if cell["regime"] == "seen"}
    cross = [cell for cell in selected if cell["regime"] == "cross_generator"]
    require(len(seen) == sum(cell["regime"] == "seen" for cell in selected), "duplicate target-matched Seen cell")
    output = []
    for cell in cross:
        baseline = seen.get((cell["language"], cell["target_generator"]))
        require(baseline is not None, "cross cell lacks target-matched Seen baseline")
        require(cell["test_population_sha256"] == baseline["test_population_sha256"], "cross/Seen pairing uses different target TEST populations")
        output.append({"language": cell["language"], "source_generator": cell["source_generator"], "target_generator": cell["target_generator"], "delta": cell["value"] - baseline["value"]})
    return output
