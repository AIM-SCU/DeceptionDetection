#!/usr/bin/env python3
"""Canonical MAIDE-UP Stage-M2 aggregation and target-cluster bootstrap.

Consumes only frozen Stage-M1 metric records and frozen prediction artifacts.
No raw review loader, model fitting, inference, threshold selection, p-value,
or cross-regime composite exists in this implementation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from compute_maideup_detector_metrics_v1 import validate_prediction_for_metrics
from maideup_detector_analysis_contract_v1 import (
    ANALYSIS_CONTRACT,
    ANALYSIS_CONTRACT_SHA256,
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    generator_summaries,
    language_balanced_regime_mean,
    language_summaries,
    validate_analysis_contract,
)
from maideup_detector_metrics_contract_v1 import (
    PREDICTION_ROOT,
    enumerate_canonical_prediction_descriptors,
    scientific_hash,
    sha256_file,
    validate_metric_record,
)
from maideup_detector_prediction_only_contract_v1 import BACKENDS, CLASSIFIERS, LANGUAGES
from reconcile_maideup_detector_analysis_v1 import reconcile_stage_m2_directory


ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = Path(__file__).resolve()
METRIC_ROOT = ROOT / "data/evaluation/maideup_multigen_v2/detector_production_metrics_v1"
OUTPUT_ROOT = ROOT / "data/evaluation/maideup_multigen_v2/detector_production_analysis_v1"
METRIC_RECONCILIATION = METRIC_ROOT / "metric_reconciliation_v1.json"
METRIC_EXPOSURE = METRIC_ROOT / "performance_exposure_provenance_v1.json"
PREDICTION_RECONCILIATION = PREDICTION_ROOT / "prediction_reconciliation_v1.json"
METRIC_SPECIFICATION = ROOT / "data/evaluation/maideup_multigen_v2/detector_metrics_v1/metric_specification_v1.json"

EXECUTION_ID = "maideup-detector-prod-v1-20260908T195121Z-fccfd8e24292466b8d9417dc6439cc06"
FINAL_METHODOLOGY_SHA256 = "587f75a22c02b12999cf0ff3be8468846a0ae18798d56ffa82334619749c6612"
PREDICTION_RECONCILIATION_SHA256 = "282a2bd77740d1267cdecff275a5c5598f4a9603f7ab9aa4177a0dc9233b3841"
METRIC_RECONCILIATION_SHA256 = "4c7096f5ddbbf9f3478c265d48dc185edb6411796f9a9dd00090973d7e3f1789"
METRIC_EXPOSURE_SHA256 = "bbc2e70fa495cbe5c855566b21fe048cade5864cce27d90e2608c306bb1cd9c2"
METRIC_SPECIFICATION_SHA256 = "13bca81a00e784bb7d857eb71c189f844e687204761f94f3bc44f720bc1980bf"
ANALYSIS_AUTHORIZATION_ENV = "MAIDEUP_DETECTOR_ANALYSIS_AUTHORIZED"
ANALYSIS_AUTHORIZATION_VALUE = "YES"
SCALAR_METRICS = (
    "generated_f1", "balanced_accuracy", "accuracy", "macro_f1", "roc_auc",
    "average_precision", "generated_precision", "generated_recall",
    "predicted_generated_rate",
)
PRIMARY_METRICS = ("generated_f1", "balanced_accuracy")
REGIMES = ("seen", "cross_generator", "logo")


class StageM2Error(RuntimeError):
    """A canonical Stage-M2 input, computation, or publication invariant failed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise StageM2Error(message)


def require_authorization(environment: Mapping[str, str] | None = None) -> None:
    env = os.environ if environment is None else environment
    require(env.get(ANALYSIS_AUTHORIZATION_ENV) == ANALYSIS_AUTHORIZATION_VALUE, f"canonical Stage-M2 denied: set {ANALYSIS_AUTHORIZATION_ENV}={ANALYSIS_AUTHORIZATION_VALUE} only after explicit authorization")


def verify_authorities() -> None:
    expected = {
        PREDICTION_RECONCILIATION: PREDICTION_RECONCILIATION_SHA256,
        METRIC_RECONCILIATION: METRIC_RECONCILIATION_SHA256,
        METRIC_EXPOSURE: METRIC_EXPOSURE_SHA256,
        METRIC_SPECIFICATION: METRIC_SPECIFICATION_SHA256,
        ANALYSIS_CONTRACT: ANALYSIS_CONTRACT_SHA256,
    }
    for path, digest in expected.items():
        require(sha256_file(path) == digest, f"frozen Stage-M2 authority hash mismatch: {path}")
    prediction_reconciliation = json.loads(PREDICTION_RECONCILIATION.read_text(encoding="utf-8"))
    metric_reconciliation = json.loads(METRIC_RECONCILIATION.read_text(encoding="utf-8"))
    require(prediction_reconciliation.get("status") == "PASS" and prediction_reconciliation.get("completed_valid_groups") == 1440, "prediction reconciliation is not PASS 1,440/1,440")
    require(metric_reconciliation.get("status") == "PASS" and metric_reconciliation.get("completed_valid_metric_records") == 1440, "metric reconciliation is not PASS 1,440/1,440")
    validate_analysis_contract()


def _metric_value(record: Mapping[str, Any], metric: str) -> float:
    source = record["primary"] if metric in PRIMARY_METRICS else record["secondary"]
    value = source[metric]
    require(isinstance(value, (int, float)) and math.isfinite(value), f"invalid frozen Stage-M1 scalar: {metric}")
    return float(value)


def load_stage_m1_records(metric_root: Path = METRIC_ROOT) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    paths = sorted(metric_root.glob("*/*/*.json"))
    require(len(paths) == 1440, f"Stage-M1 record inventory is not 1,440: {len(paths)}")
    records = []; by_group = {}
    for path in paths:
        require((path.stat().st_mode & 0o777) == 0o444, f"mutable Stage-M1 metric record: {path}")
        record = validate_metric_record(json.loads(path.read_text(encoding="utf-8")))
        group_sha = record["identity"]["prediction_group_identity_sha256"]
        require(group_sha not in by_group, "duplicate Stage-M1 prediction group identity")
        by_group[group_sha] = record; records.append(record)
    counts = Counter((record["identity"]["classifier"], record["identity"]["regime"]) for record in records)
    require(counts == Counter({
        ("logistic_regression", "seen"): 80, ("logistic_regression", "cross_generator"): 560,
        ("logistic_regression", "logo"): 80, ("linear_svc", "seen"): 80,
        ("linear_svc", "cross_generator"): 560, ("linear_svc", "logo"): 80,
    }), "Stage-M1 scientific grid mismatch")
    return records, by_group


def _group_key(identity: Mapping[str, Any]) -> tuple[str, str, str, str | None, str, str | None]:
    return (
        identity["classifier"], identity["language"], identity["regime"],
        identity["source_generator"], identity["target_generator"], identity["heldout_generator"],
    )


def confusion_contributions_by_target(rows: Sequence[Mapping[str, Any]], target_order: Sequence[str]) -> np.ndarray:
    by_target: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_target[str(row["target_id"])].append(row)
    require(set(by_target) == set(target_order) and len(by_target) == len(target_order), "prediction target population mismatch")
    contributions = np.zeros((len(target_order), 4), dtype=np.int64)
    for index, target in enumerate(target_order):
        pair = by_target[target]
        require(len(pair) == 2 and {row["true_label"] for row in pair} == {0, 1}, "target cluster must contain one HUMAN and one GENERATED row")
        for row in pair:
            label, predicted = row["true_label"], row["predicted_class"]
            if label == 0 and predicted == 0: contributions[index, 0] += 1
            elif label == 0 and predicted == 1: contributions[index, 1] += 1
            elif label == 1 and predicted == 0: contributions[index, 2] += 1
            else: contributions[index, 3] += 1
    require(np.all(contributions.sum(axis=1) == 2), "target confusion contribution does not contain two rows")
    return contributions


def primary_metrics_from_confusion(counts: np.ndarray) -> dict[str, np.ndarray]:
    require(counts.ndim == 2 and counts.shape[1] == 4, "confusion array must have shape (replicates,4)")
    tn, fp, fn, tp = (counts[:, index].astype(np.float64) for index in range(4))
    f1_denominator = 2 * tp + fp + fn
    generated_f1 = np.divide(2 * tp, f1_denominator, out=np.zeros_like(tp), where=f1_denominator != 0)
    human_denominator = tn + fp; generated_denominator = tp + fn
    require(np.all(human_denominator > 0) and np.all(generated_denominator > 0), "bootstrap replicate lost a true class")
    balanced_accuracy = 0.5 * (tn / human_denominator + tp / generated_denominator)
    return {"generated_f1": generated_f1, "balanced_accuracy": balanced_accuracy}


def optimized_bootstrap_primary(contributions: np.ndarray, target_weights: np.ndarray) -> dict[str, np.ndarray]:
    require(target_weights.ndim == 2 and target_weights.shape[1] == contributions.shape[0], "bootstrap target-weight shape mismatch")
    return primary_metrics_from_confusion(target_weights @ contributions)


def naive_bootstrap_primary(rows: Sequence[Mapping[str, Any]], sampled_target_sequences: Sequence[Sequence[str]]) -> dict[str, np.ndarray]:
    by_target: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows: by_target[str(row["target_id"])].append(row)
    counts = np.zeros((len(sampled_target_sequences), 4), dtype=np.int64)
    for replicate, targets in enumerate(sampled_target_sequences):
        for target in targets:
            require(target in by_target, "naive bootstrap sampled unknown target")
            for row in by_target[target]:
                label, predicted = row["true_label"], row["predicted_class"]
                counts[replicate, 0 if (label, predicted) == (0, 0) else 1 if (label, predicted) == (0, 1) else 2 if (label, predicted) == (1, 0) else 3] += 1
    return primary_metrics_from_confusion(counts)


def bootstrap_target_weights(target_counts: Mapping[str, int]) -> dict[str, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)); result = {}
    for language in LANGUAGES:
        n_targets = target_counts[language]
        draws = rng.integers(low=0, high=n_targets, size=(BOOTSTRAP_REPLICATES, n_targets))
        weights = np.zeros((BOOTSTRAP_REPLICATES, n_targets), dtype=np.int16)
        np.add.at(weights, (np.repeat(np.arange(BOOTSTRAP_REPLICATES), n_targets), draws.ravel()), 1)
        require(np.all(weights.sum(axis=1) == n_targets), "bootstrap stratum size mismatch")
        result[language] = weights
    return result


def _stage_m1_cells(records: Sequence[Mapping[str, Any]], metric: str) -> list[dict[str, Any]]:
    result = []
    for record in records:
        identity = record["identity"]
        result.append({
            "classifier": identity["classifier"], "language": identity["language"],
            "regime": identity["regime"], "source_generator": identity["source_generator"],
            "target_generator": identity["target_generator"], "heldout_generator": identity["heldout_generator"],
            "test_population_sha256": identity["test_population_sha256"],
            "metric": metric, "value": _metric_value(record, metric),
        })
    return result


def _identity_record(identity: Mapping[str, Any], **values: Any) -> dict[str, Any]:
    return {**identity, **values, "identity_sha256": scientific_hash(identity)}


def observed_summaries(records: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[tuple[str, str, str], float], dict[tuple[str, str, str, str | None, str, str | None], dict[str, float]]]:
    regime_records = []; language_records = []; generator_records = []; regime_values = {}; cell_values: dict[tuple[str, str, str, str | None, str, str | None], dict[str, float]] = defaultdict(dict)
    for metric in SCALAR_METRICS:
        cells = _stage_m1_cells(records, metric)
        for cell in cells:
            cell_values[_group_key(cell)][metric] = cell["value"]
        for classifier in CLASSIFIERS:
            for regime in REGIMES:
                value = language_balanced_regime_mean(cells, LANGUAGES, BACKENDS, classifier, metric, regime)
                regime_values[(classifier, regime, metric)] = value
                count = 560 if regime == "cross_generator" else 80
                identity = {"family": "observed_regime_summary", "classifier": classifier, "regime": regime, "metric": metric}
                regime_records.append(_identity_record(identity, value=value, cell_count=count, language_count=10))
                for language, language_value in language_summaries(cells, LANGUAGES, BACKENDS, classifier, metric, regime).items():
                    identity = {"family": "language_summary", "classifier": classifier, "regime": regime, "language": language, "metric": metric}
                    language_records.append(_identity_record(identity, value=language_value, cell_count=56 if regime == "cross_generator" else 8))
            summaries = generator_summaries(cells, LANGUAGES, BACKENDS, classifier, metric)
            for generator, value in summaries["seen_generator"].items():
                identity = {"family": "seen_generator_summary", "classifier": classifier, "generator": generator, "metric": metric}
                generator_records.append(_identity_record(identity, value=value, cell_count=10, language_count=10))
            for generator, value in summaries["logo_heldout_generator"].items():
                identity = {"family": "logo_heldout_generator_summary", "classifier": classifier, "heldout_generator": generator, "metric": metric}
                generator_records.append(_identity_record(identity, value=value, cell_count=10, language_count=10))
            for source, value in summaries["cross_source_generator"].items():
                identity = {"family": "cross_source_generator_summary", "classifier": classifier, "source_generator": source, "metric": metric}
                generator_records.append(_identity_record(identity, value=value, cell_count=70, language_count=10))
            for target, value in summaries["cross_target_generator"].items():
                identity = {"family": "cross_target_generator_summary", "classifier": classifier, "target_generator": target, "metric": metric}
                generator_records.append(_identity_record(identity, value=value, cell_count=70, language_count=10))
            for (source, target), value in summaries["cross_ordered_pair"].items():
                identity = {"family": "cross_ordered_pair_summary", "classifier": classifier, "source_generator": source, "target_generator": target, "metric": metric}
                generator_records.append(_identity_record(identity, value=value, cell_count=10, language_count=10))
    require((len(regime_records), len(language_records), len(generator_records)) == (54, 540, 1584), "observed summary identity counts mismatch")
    return regime_records, language_records, generator_records, regime_values, cell_values


def _regime_bootstrap(group_bootstrap: Mapping[tuple[str, str, str, str | None, str, str | None], Mapping[str, np.ndarray]], classifier: str, regime: str, metric: str) -> np.ndarray:
    language_values = []
    for language in LANGUAGES:
        values = [metrics[metric] for key, metrics in group_bootstrap.items() if key[0] == classifier and key[1] == language and key[2] == regime]
        expected = 56 if regime == "cross_generator" else 8
        require(len(values) == expected, "incomplete bootstrap regime grid")
        language_values.append(np.mean(np.stack(values), axis=0))
    return np.mean(np.stack(language_values), axis=0)


def _logo_seen_bootstrap(group_bootstrap: Mapping[tuple[str, str, str, str | None, str, str | None], Mapping[str, np.ndarray]], classifier: str, metric: str) -> np.ndarray:
    language_values = []
    for language in LANGUAGES:
        deltas = []
        for generator in BACKENDS:
            logo = group_bootstrap[(classifier, language, "logo", None, generator, generator)][metric]
            seen = group_bootstrap[(classifier, language, "seen", generator, generator, None)][metric]
            deltas.append(logo - seen)
        language_values.append(np.mean(np.stack(deltas), axis=0))
    return np.mean(np.stack(language_values), axis=0)


def _cross_seen_bootstrap(group_bootstrap: Mapping[tuple[str, str, str, str | None, str, str | None], Mapping[str, np.ndarray]], classifier: str, metric: str) -> np.ndarray:
    language_values = []
    for language in LANGUAGES:
        deltas = []
        for source in BACKENDS:
            for target in BACKENDS:
                if source == target: continue
                cross = group_bootstrap[(classifier, language, "cross_generator", source, target, None)][metric]
                seen = group_bootstrap[(classifier, language, "seen", target, target, None)][metric]
                deltas.append(cross - seen)
        require(len(deltas) == 56, "incomplete cross/Seen bootstrap comparison grid")
        language_values.append(np.mean(np.stack(deltas), axis=0))
    return np.mean(np.stack(language_values), axis=0)


def _observed_logo_seen(cell_values: Mapping[tuple[str, str, str, str | None, str, str | None], Mapping[str, float]], classifier: str, metric: str) -> float:
    return float(np.mean([np.mean([
        cell_values[(classifier, language, "logo", None, generator, generator)][metric]
        - cell_values[(classifier, language, "seen", generator, generator, None)][metric]
        for generator in BACKENDS]) for language in LANGUAGES]))


def _observed_cross_seen(cell_values: Mapping[tuple[str, str, str, str | None, str, str | None], Mapping[str, float]], classifier: str, metric: str) -> float:
    return float(np.mean([np.mean([
        cell_values[(classifier, language, "cross_generator", source, target, None)][metric]
        - cell_values[(classifier, language, "seen", target, target, None)][metric]
        for source in BACKENDS for target in BACKENDS if source != target]) for language in LANGUAGES]))


def _ci_record(identity: Mapping[str, Any], observed: float, replicates: np.ndarray) -> dict[str, Any]:
    require(replicates.shape == (BOOTSTRAP_REPLICATES,) and np.isfinite(replicates).all(), "invalid aggregate bootstrap replicates")
    lower, upper = np.percentile(replicates, [2.5, 97.5], method="linear")
    return _identity_record(identity, observed=float(observed), ci_lower=float(lower), ci_upper=float(upper), confidence_level=0.95, interval_method="percentile", replicate_count=BOOTSTRAP_REPLICATES)


def _provenance(implementation_sha: str) -> dict[str, Any]:
    return {
        "production_execution_id": EXECUTION_ID,
        "final_methodology_freeze_sha256": FINAL_METHODOLOGY_SHA256,
        "prediction_reconciliation_sha256": PREDICTION_RECONCILIATION_SHA256,
        "metric_reconciliation_sha256": METRIC_RECONCILIATION_SHA256,
        "metric_specification_sha256": METRIC_SPECIFICATION_SHA256,
        "analysis_contract_sha256": ANALYSIS_CONTRACT_SHA256,
        "analysis_implementation_sha256": implementation_sha,
        "numpy_version": np.__version__,
    }


def _json_artifact(schema: str, provenance: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {"schema_version": schema, "status": "COMPLETED", "provenance": dict(provenance), "records": list(records), "payload_sha256": ""}
    value["payload_sha256"] = scientific_hash({key: child for key, child in value.items() if key != "payload_sha256"})
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("xb") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"); stream.flush(); os.fsync(stream.fileno())
    path.chmod(0o444)


def _write_npz(path: Path, replicates: np.ndarray, statistic_ids: Sequence[str]) -> None:
    require(replicates.shape == (26, BOOTSTRAP_REPLICATES), "wrong final bootstrap matrix shape")
    np.savez_compressed(path, replicates=replicates, statistic_identity_sha256=np.asarray(statistic_ids), replicate_index=np.arange(BOOTSTRAP_REPLICATES))
    with path.open("rb") as stream: os.fsync(stream.fileno())
    path.chmod(0o444)


def publish_staged_directory(staging: Path, output_root: Path) -> None:
    require(staging.is_dir(), "missing staged Stage-M2 directory")
    require(not output_root.exists(), "Stage-M2 output collision; overwrite forbidden")
    staging.chmod(0o555)
    os.rename(staging, output_root)


def run_canonical_analysis(metric_root: Path, prediction_root: Path, output_root: Path) -> dict[str, Any]:
    require_authorization(); verify_authorities()
    require(metric_root.resolve() == METRIC_ROOT.resolve(), "canonical Stage-M2 requires authoritative metric root")
    require(prediction_root.resolve() == PREDICTION_ROOT.resolve(), "canonical Stage-M2 requires authoritative prediction root")
    require(output_root.resolve() == OUTPUT_ROOT.resolve(), "canonical Stage-M2 requires authoritative output root")
    require(not output_root.exists(), f"canonical Stage-M2 output already exists: {output_root}")
    records, metric_by_group = load_stage_m1_records(metric_root)
    descriptors = enumerate_canonical_prediction_descriptors(prediction_root)
    require(len(descriptors) == len(metric_by_group) == 1440, "Stage-M2 input families are incomplete")
    regime_records, language_records, generator_records, regime_values, cell_values = observed_summaries(records)
    target_order: dict[str, tuple[str, ...]] = {}; contributions = {}; target_order_hashes = {}
    for descriptor in descriptors:
        path = descriptor["path"]; payload = json.loads(path.read_text(encoding="utf-8"))
        validate_prediction_for_metrics(payload, descriptor, artifact_path=path)
        group_sha = descriptor["prediction_group_identity_sha256"]
        require(group_sha in metric_by_group, "prediction lacks Stage-M1 metric record")
        metric_identity = metric_by_group[group_sha]["identity"]
        require(metric_identity["prediction_artifact_sha256"] == descriptor["prediction_artifact_sha256"] and metric_identity["prediction_payload_sha256"] == descriptor["prediction_payload_sha256"], "Stage-M1/prediction hash binding mismatch")
        language = descriptor["group_identity"]["language"]
        ordered_targets = tuple(dict.fromkeys(str(row["target_id"]) for row in payload["rows"]))
        if language in target_order:
            require(target_order[language] == ordered_targets, "target order differs across scientific groups within language")
        else:
            target_order[language] = ordered_targets
            target_order_hashes[language] = scientific_hash({"ordered_target_ids": list(ordered_targets)})
        contributions[_group_key(descriptor["group_identity"])] = confusion_contributions_by_target(payload["rows"], ordered_targets)
    require(set(target_order) == set(LANGUAGES) and len(contributions) == 1440, "canonical target/group bootstrap inputs incomplete")
    weights = bootstrap_target_weights({language: len(target_order[language]) for language in LANGUAGES})
    group_bootstrap = {key: optimized_bootstrap_primary(value, weights[key[1]]) for key, value in contributions.items()}
    primary_ci_records = []; classifier_records = []; logo_records = []; cross_records = []; replicate_arrays = []
    for classifier in CLASSIFIERS:
        for regime in REGIMES:
            for metric in PRIMARY_METRICS:
                replicate = _regime_bootstrap(group_bootstrap, classifier, regime, metric)
                identity = {"family": "primary_regime_bootstrap_ci", "classifier": classifier, "regime": regime, "metric": metric}
                primary_ci_records.append(_ci_record(identity, regime_values[(classifier, regime, metric)], replicate)); replicate_arrays.append(replicate)
    for regime in REGIMES:
        for metric in PRIMARY_METRICS:
            replicate = _regime_bootstrap(group_bootstrap, "linear_svc", regime, metric) - _regime_bootstrap(group_bootstrap, "logistic_regression", regime, metric)
            observed = regime_values[("linear_svc", regime, metric)] - regime_values[("logistic_regression", regime, metric)]
            identity = {"family": "classifier_paired_comparison", "regime": regime, "metric": metric, "delta": "linear_svc-minus-logistic_regression"}
            classifier_records.append(_ci_record(identity, observed, replicate)); replicate_arrays.append(replicate)
    for classifier in CLASSIFIERS:
        for metric in PRIMARY_METRICS:
            replicate = _logo_seen_bootstrap(group_bootstrap, classifier, metric)
            identity = {"family": "logo_seen_paired_comparison", "classifier": classifier, "metric": metric, "delta": "logo-minus-seen"}
            logo_records.append(_ci_record(identity, _observed_logo_seen(cell_values, classifier, metric), replicate)); replicate_arrays.append(replicate)
    for classifier in CLASSIFIERS:
        for metric in PRIMARY_METRICS:
            replicate = _cross_seen_bootstrap(group_bootstrap, classifier, metric)
            identity = {"family": "cross_seen_paired_comparison", "classifier": classifier, "metric": metric, "delta": "cross-A-to-B-minus-seen-B-to-B"}
            cross_records.append(_ci_record(identity, _observed_cross_seen(cell_values, classifier, metric), replicate)); replicate_arrays.append(replicate)
    require((len(primary_ci_records), len(classifier_records), len(logo_records), len(cross_records), len(replicate_arrays)) == (12, 6, 4, 4, 26), "inferential identity counts mismatch")
    all_ci_records = [*primary_ci_records, *classifier_records, *logo_records, *cross_records]
    statistic_ids = [record["identity_sha256"] for record in all_ci_records]
    require(len(set(statistic_ids)) == 26, "duplicate bootstrap statistic identity")
    replicate_matrix = np.stack(replicate_arrays)
    implementation_sha = sha256_file(IMPLEMENTATION); provenance = _provenance(implementation_sha)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".detector-stage-m2-", dir=output_root.parent))
    try:
        artifacts = {
            "observed_regime_summaries_v1.json": _json_artifact("maideup_detector_observed_regime_summaries_v1", provenance, regime_records),
            "language_summaries_v1.json": _json_artifact("maideup_detector_language_summaries_v1", provenance, language_records),
            "generator_summaries_v1.json": _json_artifact("maideup_detector_generator_summaries_v1", provenance, generator_records),
            "primary_regime_bootstrap_cis_v1.json": _json_artifact("maideup_detector_primary_regime_bootstrap_cis_v1", provenance, primary_ci_records),
            "classifier_paired_comparisons_v1.json": _json_artifact("maideup_detector_classifier_paired_comparisons_v1", provenance, classifier_records),
            "logo_seen_paired_comparisons_v1.json": _json_artifact("maideup_detector_logo_seen_paired_comparisons_v1", provenance, logo_records),
            "cross_seen_paired_comparisons_v1.json": _json_artifact("maideup_detector_cross_seen_paired_comparisons_v1", provenance, cross_records),
        }
        for filename, value in artifacts.items(): _write_json(staging / filename, value)
        replicate_path = staging / "bootstrap_replicates_v1.npz"; _write_npz(replicate_path, replicate_matrix, statistic_ids)
        bootstrap_manifest: dict[str, Any] = {
            "schema_version": "maideup_detector_bootstrap_provenance_v1", "status": "COMPLETED", "provenance": provenance,
            "configuration": {"cluster": "target_id", "stratification": "language", "replicates": 10000, "seed": 12345, "rng": "numpy.random.Generator(numpy.random.PCG64(seed))", "confidence_level": 0.95, "interval_method": "percentile", "percentiles": [2.5, 97.5], "numpy_percentile_method": "linear", "common_resample": True},
            "target_id_population_hashes": target_order_hashes,
            "replicate_artifact": {"path": replicate_path.name, "sha256": sha256_file(replicate_path), "shape": [26, 10000], "dtype": str(replicate_matrix.dtype), "statistic_count": 26},
            "statistic_identity_order": statistic_ids, "payload_sha256": "",
        }
        bootstrap_manifest["payload_sha256"] = scientific_hash({key: value for key, value in bootstrap_manifest.items() if key != "payload_sha256"})
        _write_json(staging / "bootstrap_provenance_v1.json", bootstrap_manifest)
        reconciliation = reconcile_stage_m2_directory(staging, implementation_sha)
        _write_json(staging / "analysis_reconciliation_v1.json", reconciliation)
        publish_staged_directory(staging, output_root)
    finally:
        if staging.exists():
            staging.chmod(0o755); shutil.rmtree(staging)
    return reconciliation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("canonical",))
    parser.add_argument("--execution-id", required=True)
    parser.add_argument("--metric-root", type=Path, default=METRIC_ROOT)
    parser.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    return parser.parse_args()


def main() -> int:
    args = parse_args(); require(args.execution_id == EXECUTION_ID, "Stage-M2 execution ID mismatch")
    result = run_canonical_analysis(args.metric_root, args.prediction_root, args.output_root)
    print(json.dumps({key: result[key] for key in (
        "status", "observed_regime_summary_records", "language_summary_records", "generator_summary_records",
        "primary_regime_ci_records", "classifier_paired_records", "logo_seen_paired_records",
        "cross_seen_paired_records", "bootstrap_statistics", "bootstrap_replicates",
    )}, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
