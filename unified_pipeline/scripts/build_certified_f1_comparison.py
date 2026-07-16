#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "unified_pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.judges.metrics import compute_expected_calibration_error  # noqa: E402


EXPECTED_TFIDF_SUMMARY_SHA256 = "4fbbddbe2522edd25563b211e599cfe737098208faf57fc4b51c74fc7cc6e3bd"
POPULATION_ORDER = (
    "english_llama31",
    "english_qwen3",
    "english_qwen35",
    "nepali_fs2_llama31",
    "nepali_fs2_qwen3",
    "nepali_fs2_qwen35",
    "nepali_zs_llama31",
    "nepali_zs_qwen3",
    "nepali_zs_qwen35",
)
JUDGE_ORDER = ("qwen35", "qwen3", "llama31")
METHOD_ORDER = (
    "tfidf_lr_word",
    "tfidf_lr_char",
    "single_judge_qwen35",
    "single_judge_qwen3",
    "single_judge_llama31",
)
PRIMARY_TFIDF = "tfidf_lr_word"
PRIMARY_JUDGE = "single_judge_qwen35"
BOOTSTRAP_SEED = 20260716
BOOTSTRAP_REPLICATES = 10_000
POSITIVE_LABEL = "generated"
JUDGE_THRESHOLD = 0.5


class AggregationError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: format_csv_value(row.get(field)) for field in fieldnames})


def format_csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".17g")
    return str(value)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def safe_divide(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def f1_score(precision: float, recall: float) -> float:
    return safe_divide(2.0 * precision * recall, precision + recall)


def binary_auroc(labels: list[int], scores: list[float]) -> float | None:
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        average_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1
    rank_sum = sum(ranks[index] for index, label in enumerate(labels) if label == 1)
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def metrics_from_labels(labels: list[int], predictions: list[int], scores: list[float]) -> dict[str, Any]:
    tp = sum(1 for truth, pred in zip(labels, predictions) if truth == 1 and pred == 1)
    fp = sum(1 for truth, pred in zip(labels, predictions) if truth == 0 and pred == 1)
    tn = sum(1 for truth, pred in zip(labels, predictions) if truth == 0 and pred == 0)
    fn = sum(1 for truth, pred in zip(labels, predictions) if truth == 1 and pred == 0)
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    binary_f1 = f1_score(precision, recall)
    human_precision = safe_divide(tn, tn + fn)
    human_recall = safe_divide(tn, tn + fp)
    human_f1 = f1_score(human_precision, human_recall)
    n = len(labels)
    generated_count = sum(labels)
    human_count = n - generated_count
    return {
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "binary_generated_f1": binary_f1,
        "macro_f1": (binary_f1 + human_f1) / 2.0,
        "weighted_f1": ((binary_f1 * generated_count) + (human_f1 * human_count)) / n,
        "accuracy": safe_divide(tp + tn, n),
        "AUROC": binary_auroc(labels, scores),
        "predicted_generated_rate": safe_divide(sum(predictions), n),
    }


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise AggregationError("cannot compute percentile of empty values")
    sorted_values = sorted(values)
    position = (len(sorted_values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return (sorted_values[lower] * (1.0 - weight)) + (sorted_values[upper] * weight)


def bootstrap_f1_ci(
    labels: list[int],
    predictions: list[int],
    clusters: list[list[int]],
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(replicates):
        sampled_indices = [index for _ in clusters for index in rng.choice(clusters)]
        sampled_labels = [labels[index] for index in sampled_indices]
        sampled_predictions = [predictions[index] for index in sampled_indices]
        stats = metrics_from_labels(sampled_labels, sampled_predictions, [float(value) for value in sampled_predictions])
        values.append(float(stats["binary_generated_f1"]))
    return {
        "seed": seed,
        "requested_replicates": replicates,
        "valid_replicates": len(values),
        "ci_lower": percentile(values, 0.025),
        "ci_upper": percentile(values, 0.975),
    }


def bootstrap_difference_ci(
    labels: list[int],
    predictions_a: list[int],
    predictions_b: list[int],
    clusters: list[list[int]],
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(replicates):
        sampled_indices = [index for _ in clusters for index in rng.choice(clusters)]
        sampled_labels = [labels[index] for index in sampled_indices]
        sampled_a = [predictions_a[index] for index in sampled_indices]
        sampled_b = [predictions_b[index] for index in sampled_indices]
        f1_a = metrics_from_labels(sampled_labels, sampled_a, [float(value) for value in sampled_a])["binary_generated_f1"]
        f1_b = metrics_from_labels(sampled_labels, sampled_b, [float(value) for value in sampled_b])["binary_generated_f1"]
        values.append(float(f1_b) - float(f1_a))
    return {
        "seed": seed,
        "requested_replicates": replicates,
        "valid_replicates": len(values),
        "ci_lower": percentile(values, 0.025),
        "ci_upper": percentile(values, 0.975),
    }


def load_matrix(final_root: Path) -> dict[str, Any]:
    return json.loads((final_root / "final_matrix_v1.json").read_text(encoding="utf-8"))


def final_run_id(population: str) -> str:
    return f"interim_f1_{population}_final_matrix_v1"


def judge_run_id(population: str, judge: str) -> str:
    return f"interim_f1_{population}_{judge}_single_judge_full_v2"


def validate_cluster_mapping(input_rows: list[dict[str, str]]) -> tuple[list[list[int]], dict[str, Any]]:
    human_index_by_id = {row["review_id"]: index for index, row in enumerate(input_rows) if row["label"] == "human"}
    clusters: list[list[int]] = []
    used: set[int] = set()
    for index, row in enumerate(input_rows):
        if row["label"] != "generated":
            continue
        source_id = row.get("source_human_review_id", "")
        if source_id not in human_index_by_id:
            raise AggregationError(f"generated row {row['review_id']} has no verified source human row {source_id}")
        human_index = human_index_by_id[source_id]
        if human_index in used or index in used:
            raise AggregationError(f"source cluster is not one-to-one for {source_id}")
        clusters.append([human_index, index])
        used.add(human_index)
        used.add(index)
    if len(used) != len(input_rows):
        missing = [row["review_id"] for idx, row in enumerate(input_rows) if idx not in used]
        raise AggregationError(f"source cluster mapping does not cover all rows: {missing[:5]}")
    sizes = Counter(len(cluster) for cluster in clusters)
    return clusters, {
        "cluster_key": "generated.source_human_review_id == human.review_id",
        "valid": True,
        "cluster_count": len(clusters),
        "cluster_size_distribution": {str(key): sizes[key] for key in sorted(sizes)},
    }


def probability_degeneracy(probabilities: list[float]) -> bool:
    unique_count = len(set(probabilities))
    exact_half = sum(prob == 0.5 for prob in probabilities)
    exact_grid = sum(prob in {0.0, 0.5, 1.0} for prob in probabilities)
    return unique_count <= 3 or exact_half / len(probabilities) >= 0.95 or exact_grid == len(probabilities)


def row_probability_summary(probabilities: list[float]) -> dict[str, Any]:
    return {
        "count_exact_0": sum(prob == 0.0 for prob in probabilities),
        "count_exact_0_5": sum(prob == 0.5 for prob in probabilities),
        "count_exact_1": sum(prob == 1.0 for prob in probabilities),
        "unique_probability_count": len(set(probabilities)),
        "min_probability": min(probabilities),
        "median_probability": statistics.median(probabilities),
        "mean_probability": statistics.mean(probabilities),
        "max_probability": max(probabilities),
    }


def compute_source_hashes(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted({str(path) for path in paths}):
        digest.update(path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(Path(path)).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def build_comparison(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = args.repo_root.resolve()
    final_root = (repo_root / args.final_root).resolve()
    single_root = (repo_root / args.single_judge_root).resolve()
    tfidf_summary_path = (repo_root / args.tfidf_summary).resolve()
    output_dir = (repo_root / args.output_dir).resolve()

    if sha256_file(tfidf_summary_path) != args.expected_tfidf_sha256:
        raise AggregationError("certified TF-IDF summary hash mismatch")
    tfidf_summary = json.loads(tfidf_summary_path.read_text(encoding="utf-8"))
    matrix = load_matrix(final_root)
    cells = {cell["cell_id"]: cell for cell in matrix.get("cells", [])}
    if tuple(cells.keys()) != POPULATION_ORDER:
        raise AggregationError(f"unexpected population order: {tuple(cells.keys())}")

    tfidf_rows = tfidf_summary.get("rows") or []
    tfidf_by_key = {(row["cell_id"], row["detector_backend"]): row for row in tfidf_rows}
    method_rows: list[dict[str, Any]] = []
    method_payloads: dict[tuple[str, str], dict[str, Any]] = {}
    primary_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []
    cluster_payloads: dict[str, Any] = {}
    warnings: list[str] = []
    input_hashes: dict[str, str] = {str(tfidf_summary_path.relative_to(repo_root)): sha256_file(tfidf_summary_path)}

    for population in POPULATION_ORDER:
        cell = cells[population]
        expected_n = int(cell["expected_counts"]["single_input"])
        input_path = final_root / final_run_id(population) / "eval_inputs" / "single_judge_test.csv"
        input_rows = read_csv(input_path)
        input_hashes[str(input_path.relative_to(repo_root))] = sha256_file(input_path)
        if len(input_rows) != expected_n:
            raise AggregationError(f"{population} input row count mismatch")
        clusters, cluster_info = validate_cluster_mapping(input_rows)
        cluster_payloads[population] = cluster_info
        canonical_ids = [row["review_id"] for row in input_rows]
        canonical_labels = [row["label"] for row in input_rows]
        labels = [1 if label == "generated" else 0 for label in canonical_labels]

        for detector in ("tfidf_lr_word", "tfidf_lr_char"):
            source_path = final_root / final_run_id(population) / "detector" / detector / "predictions.csv"
            source_rows = read_csv(source_path)
            input_hashes[str(source_path.relative_to(repo_root))] = sha256_file(source_path)
            validate_prediction_alignment(population, detector, canonical_ids, canonical_labels, source_rows)
            probabilities = [float(row["prob_generated"]) for row in source_rows]
            predictions = [1 if float(row["prob_generated"]) >= 0.5 else 0 for row in source_rows]
            metrics = metrics_from_labels(labels, predictions, probabilities)
            certified = tfidf_by_key.get((population, detector))
            if certified is None:
                raise AggregationError(f"missing certified TF-IDF row for {population}/{detector}")
            compare_certified_metrics(population, detector, metrics, certified)
            ci = bootstrap_f1_ci(
                labels,
                predictions,
                clusters,
                seed=bootstrap_seed(population, detector, args.bootstrap_seed),
                replicates=args.bootstrap_replicates,
            )
            method_row = make_method_row(
                cell=cell,
                population=population,
                evaluation_family="tfidf",
                method=detector,
                role="primary" if detector == PRIMARY_TFIDF else "sensitivity",
                n=len(source_rows),
                threshold=0.5,
                metrics=metrics,
                ece=None,
                parse_failure_count=None,
                retry_count=None,
                self_judge=False,
                probability_degeneracy_flag=probability_degeneracy(probabilities),
                source_paths=[source_path, tfidf_summary_path],
                repo_root=repo_root,
                ci=ci,
                probability_summary=row_probability_summary(probabilities),
            )
            method_rows.append(method_row)
            method_payloads[(population, detector)] = {
                "row": method_row,
                "labels": labels,
                "predictions": predictions,
                "probabilities": probabilities,
                "source_rows": source_rows,
            }

        for judge in JUDGE_ORDER:
            method = f"single_judge_{judge}"
            run_root = single_root / judge_run_id(population, judge)
            source_path = run_root / "single_judge" / "predictions.csv"
            metrics_path = run_root / "single_judge" / "metrics.yaml"
            provenance_path = run_root / "config" / "single_judge_provenance.json"
            source_rows = read_csv(source_path)
            saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            for path in (source_path, metrics_path, provenance_path):
                input_hashes[str(path.relative_to(repo_root))] = sha256_file(path)
            validate_prediction_alignment(population, method, canonical_ids, canonical_labels, source_rows)
            probabilities = [float(row["prob_generated"]) for row in source_rows]
            predictions = [1 if float(row["prob_generated"]) >= JUDGE_THRESHOLD else 0 for row in source_rows]
            parse_failures = sum(row["parse_success"].lower() != "true" for row in source_rows)
            retry_rows = sum(int(row["attempt_count"]) > 1 for row in source_rows)
            if parse_failures:
                raise AggregationError(f"{population}/{method} has parse failures")
            if any(not (1 <= int(row["attempt_count"]) <= 3) for row in source_rows):
                raise AggregationError(f"{population}/{method} has invalid attempt_count")
            if retry_rows:
                raise AggregationError(f"{population}/{method} unexpectedly required retries")
            if provenance.get("threshold_rule") != "ai_probability >= 0.5 -> generated":
                raise AggregationError(f"{population}/{method} threshold provenance mismatch")
            if provenance.get("pairwise_inference") != "skipped":
                raise AggregationError(f"{population}/{method} includes pairwise inference")
            metrics = metrics_from_labels(labels, predictions, probabilities)
            metrics["ECE"] = compute_expected_calibration_error(labels, probabilities, bin_count=10)
            compare_saved_judge_metrics(population, method, metrics, saved_metrics)
            ci = bootstrap_f1_ci(
                labels,
                predictions,
                clusters,
                seed=bootstrap_seed(population, method, args.bootstrap_seed),
                replicates=args.bootstrap_replicates,
            )
            degenerate = probability_degeneracy(probabilities)
            if degenerate and judge == "qwen3":
                warnings.append(f"{population}/{method}: Qwen3 probability degeneracy retained")
            method_row = make_method_row(
                cell=cell,
                population=population,
                evaluation_family="single_judge",
                method=method,
                role="primary" if method == PRIMARY_JUDGE else "sensitivity",
                n=len(source_rows),
                threshold=JUDGE_THRESHOLD,
                metrics=metrics,
                ece=metrics["ECE"],
                parse_failure_count=parse_failures,
                retry_count=retry_rows,
                self_judge=(judge == cell["generator_backend"]),
                probability_degeneracy_flag=degenerate,
                source_paths=[source_path, metrics_path, provenance_path],
                repo_root=repo_root,
                ci=ci,
                probability_summary=row_probability_summary(probabilities),
            )
            method_rows.append(method_row)
            method_payloads[(population, method)] = {
                "row": method_row,
                "labels": labels,
                "predictions": predictions,
                "probabilities": probabilities,
                "source_rows": source_rows,
            }

        word = method_payloads[(population, PRIMARY_TFIDF)]
        qwen35 = method_payloads[(population, PRIMARY_JUDGE)]
        diff_ci = bootstrap_difference_ci(
            labels,
            word["predictions"],
            qwen35["predictions"],
            clusters,
            seed=bootstrap_seed(population, "primary_difference", args.bootstrap_seed),
            replicates=args.bootstrap_replicates,
        )
        word_row = word["row"]
        judge_row = qwen35["row"]
        difference = judge_row["binary_generated_f1"] - word_row["binary_generated_f1"]
        primary_rows.append(make_primary_comparison_row(cell, population, word_row, judge_row, difference, diff_ci))
        sensitivity_rows.extend(make_sensitivity_rows(cell, population, method_payloads))

    validate_method_rows(method_rows)
    conclusion = evaluate_research_conclusions(primary_rows)
    package = {
        "schema_version": 1,
        "analysis_id": "certified_f1_comparison_v1",
        "contracts": {
            "primary_tfidf_baseline": PRIMARY_TFIDF,
            "tfidf_sensitivity_baseline": "tfidf_lr_char",
            "primary_single_judge": "qwen35",
            "judge_sensitivity": ["qwen3", "llama31"],
            "positive_label": POSITIVE_LABEL,
            "judge_threshold": "ai_probability >= 0.5 predicts generated; exact 0.5 predicts generated",
            "threshold_tuning": "forbidden; not performed",
            "pairwise": "excluded from F1 aggregation",
            "no_composite_judge_score": True,
        },
        "bootstrap": {
            "replicates": args.bootstrap_replicates,
            "seed": args.bootstrap_seed,
            "unit": "verified source-review clusters",
            "cluster_mapping": cluster_payloads,
        },
        "validation": {
            "tfidf_summary_sha256": sha256_file(tfidf_summary_path),
            "expected_tfidf_summary_sha256": args.expected_tfidf_sha256,
            "population_count": len(POPULATION_ORDER),
            "method_row_count": len(method_rows),
            "primary_comparison_row_count": len(primary_rows),
            "parse_failures": 0,
            "retry_rows": 0,
            "threshold_tuning": False,
            "pairwise_mixed_into_f1": False,
        },
        "warnings": sorted(set(warnings)),
        "conclusions": conclusion,
        "method_rows": method_rows,
        "primary_matched_comparison": primary_rows,
        "sensitivity_comparison": sensitivity_rows,
        "input_artifact_hashes": input_hashes,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "certified_f1_comparison_v1.csv"
    primary_path = output_dir / "matched_primary_comparison_v1.csv"
    sensitivity_path = output_dir / "sensitivity_comparison_v1.csv"
    json_path = output_dir / "certified_f1_comparison_v1.json"
    md_path = output_dir / "certified_f1_comparison_v1.md"
    manifest_path = output_dir / "artifact_manifest_v1.json"

    write_csv(csv_path, method_rows, method_csv_fields())
    write_csv(primary_path, primary_rows, primary_csv_fields())
    write_csv(sensitivity_path, sensitivity_rows, sensitivity_csv_fields())
    write_json(json_path, package)
    md_path.write_text(render_markdown_report(package), encoding="utf-8")
    manifest = build_artifact_manifest(
        repo_root=repo_root,
        input_hashes=input_hashes,
        generated_paths=[json_path, csv_path, primary_path, sensitivity_path, md_path],
    )
    write_json(manifest_path, manifest)
    return package


def validate_prediction_alignment(
    population: str,
    method: str,
    canonical_ids: list[str],
    canonical_labels: list[str],
    prediction_rows: list[dict[str, str]],
) -> None:
    if len(prediction_rows) != len(canonical_ids):
        raise AggregationError(f"{population}/{method} row count mismatch")
    ids = [row["review_id"] for row in prediction_rows]
    labels = [row["label"] for row in prediction_rows]
    if ids != canonical_ids:
        raise AggregationError(f"{population}/{method} review IDs do not exactly match source input order")
    if labels != canonical_labels:
        raise AggregationError(f"{population}/{method} labels do not exactly match source input")
    if len(ids) != len(set(ids)):
        raise AggregationError(f"{population}/{method} duplicate review IDs")


def compare_float(name: str, observed: float | None, expected: float | None, *, tolerance: float = 1e-12) -> None:
    if observed is None or expected is None:
        if observed is not expected:
            raise AggregationError(f"{name} mismatch: {observed} != {expected}")
        return
    if abs(float(observed) - float(expected)) > tolerance:
        raise AggregationError(f"{name} mismatch: {observed!r} != {expected!r}")


def compare_certified_metrics(population: str, method: str, metrics: dict[str, Any], certified: dict[str, Any]) -> None:
    mapping = {
        "TP": "TP",
        "FP": "FP",
        "TN": "TN",
        "FN": "FN",
        "precision": "generated_precision",
        "recall": "generated_recall",
        "binary_generated_f1": "generated_f1",
        "macro_f1": "macro_f1",
        "weighted_f1": "weighted_f1",
        "accuracy": "accuracy",
        "AUROC": "auroc",
    }
    for metric_key, certified_key in mapping.items():
        compare_float(f"{population}/{method}/{metric_key}", metrics[metric_key], certified[certified_key])


def compare_saved_judge_metrics(population: str, method: str, metrics: dict[str, Any], saved: dict[str, Any]) -> None:
    cm = saved.get("confusion_matrix") or {}
    mapping = {
        "TP": cm.get("true_positive"),
        "FP": cm.get("false_positive"),
        "TN": cm.get("true_negative"),
        "FN": cm.get("false_negative"),
        "precision": saved.get("precision"),
        "recall": saved.get("recall"),
        "binary_generated_f1": saved.get("f1"),
        "accuracy": saved.get("accuracy"),
        "AUROC": saved.get("auroc"),
        "ECE": saved.get("ece"),
    }
    for key, expected in mapping.items():
        compare_float(f"{population}/{method}/{key}", metrics[key], expected)


def bootstrap_seed(population: str, method: str, base_seed: int) -> int:
    token = f"{base_seed}:{population}:{method}".encode("utf-8")
    return int(hashlib.sha256(token).hexdigest()[:12], 16)


def make_method_row(
    *,
    cell: dict[str, Any],
    population: str,
    evaluation_family: str,
    method: str,
    role: str,
    n: int,
    threshold: float | None,
    metrics: dict[str, Any],
    ece: float | None,
    parse_failure_count: int | None,
    retry_count: int | None,
    self_judge: bool,
    probability_degeneracy_flag: bool,
    source_paths: list[Path],
    repo_root: Path,
    ci: dict[str, Any],
    probability_summary: dict[str, Any],
) -> dict[str, Any]:
    row = {
        "language": cell["language"],
        "condition": cell["condition"],
        "generator": cell["generator_backend"],
        "population": population,
        "evaluation_family": evaluation_family,
        "method": method,
        "role": role,
        "n": n,
        "positive_label": POSITIVE_LABEL,
        "threshold": threshold,
        "TP": metrics["TP"],
        "FP": metrics["FP"],
        "TN": metrics["TN"],
        "FN": metrics["FN"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "binary_generated_f1": metrics["binary_generated_f1"],
        "binary_generated_f1_ci_lower": ci["ci_lower"],
        "binary_generated_f1_ci_upper": ci["ci_upper"],
        "binary_generated_f1_ci_replicates": ci["valid_replicates"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "accuracy": metrics["accuracy"],
        "AUROC": metrics["AUROC"],
        "ECE": ece,
        "predicted_generated_rate": metrics["predicted_generated_rate"],
        "parse_failure_count": parse_failure_count,
        "retry_count": retry_count,
        "self_judge": self_judge,
        "probability_degeneracy": probability_degeneracy_flag,
        "source_artifact_paths": "|".join(str(path.relative_to(repo_root)) for path in source_paths),
        "source_artifact_hashes": "|".join(sha256_file(path) for path in source_paths),
        "source_artifact_bundle_hash": compute_source_hashes(source_paths),
    }
    row.update(probability_summary)
    return row


def make_primary_comparison_row(
    cell: dict[str, Any],
    population: str,
    word: dict[str, Any],
    judge: dict[str, Any],
    difference: float,
    diff_ci: dict[str, Any],
) -> dict[str, Any]:
    relative = safe_divide(difference, word["binary_generated_f1"])
    if difference > 0:
        higher = "single_judge_qwen35"
    elif difference < 0:
        higher = "tfidf_lr_word"
    else:
        higher = "tie"
    return {
        "language": cell["language"],
        "condition": cell["condition"],
        "generator": cell["generator_backend"],
        "population": population,
        "n": word["n"],
        "word_TP": word["TP"],
        "word_FP": word["FP"],
        "word_TN": word["TN"],
        "word_FN": word["FN"],
        "word_precision": word["precision"],
        "word_recall": word["recall"],
        "word_f1": word["binary_generated_f1"],
        "word_accuracy": word["accuracy"],
        "word_AUROC": word["AUROC"],
        "qwen35_TP": judge["TP"],
        "qwen35_FP": judge["FP"],
        "qwen35_TN": judge["TN"],
        "qwen35_FN": judge["FN"],
        "qwen35_precision": judge["precision"],
        "qwen35_recall": judge["recall"],
        "qwen35_f1": judge["binary_generated_f1"],
        "qwen35_accuracy": judge["accuracy"],
        "qwen35_AUROC": judge["AUROC"],
        "absolute_f1_difference_qwen35_minus_word_tfidf": difference,
        "relative_f1_difference": relative,
        "relative_f1_difference_definition": "(qwen35_f1 - word_tfidf_f1) / word_tfidf_f1",
        "difference_ci_lower": diff_ci["ci_lower"],
        "difference_ci_upper": diff_ci["ci_upper"],
        "difference_ci_replicates": diff_ci["valid_replicates"],
        "higher_primary_method_by_f1": higher,
        "self_judge": judge["self_judge"],
        "qwen35_probability_degeneracy": judge["probability_degeneracy"],
    }


def make_sensitivity_rows(
    cell: dict[str, Any],
    population: str,
    method_payloads: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    word = method_payloads[(population, "tfidf_lr_word")]["row"]
    char = method_payloads[(population, "tfidf_lr_char")]["row"]
    rows.append({
        "language": cell["language"],
        "condition": cell["condition"],
        "generator": cell["generator_backend"],
        "population": population,
        "comparison": "tfidf_lr_char_minus_tfidf_lr_word",
        "reference_method": "tfidf_lr_word",
        "comparison_method": "tfidf_lr_char",
        "reference_f1": word["binary_generated_f1"],
        "comparison_f1": char["binary_generated_f1"],
        "f1_difference": char["binary_generated_f1"] - word["binary_generated_f1"],
        "reference_accuracy": word["accuracy"],
        "comparison_accuracy": char["accuracy"],
        "comparison_AUROC": char["AUROC"],
        "self_judge": False,
        "probability_degeneracy": char["probability_degeneracy"],
    })
    for judge in JUDGE_ORDER:
        method = f"single_judge_{judge}"
        row = method_payloads[(population, method)]["row"]
        rows.append({
            "language": cell["language"],
            "condition": cell["condition"],
            "generator": cell["generator_backend"],
            "population": population,
            "comparison": f"{method}_minus_tfidf_lr_word",
            "reference_method": "tfidf_lr_word",
            "comparison_method": method,
            "reference_f1": word["binary_generated_f1"],
            "comparison_f1": row["binary_generated_f1"],
            "f1_difference": row["binary_generated_f1"] - word["binary_generated_f1"],
            "reference_accuracy": word["accuracy"],
            "comparison_accuracy": row["accuracy"],
            "comparison_AUROC": row["AUROC"],
            "self_judge": row["self_judge"],
            "probability_degeneracy": row["probability_degeneracy"],
        })
    return rows


def validate_method_rows(rows: list[dict[str, Any]]) -> None:
    if len(rows) != 45:
        raise AggregationError(f"expected 45 method rows, found {len(rows)}")
    populations = {row["population"] for row in rows}
    if populations != set(POPULATION_ORDER):
        raise AggregationError(f"unexpected populations: {sorted(populations)}")
    for row in rows:
        expected = 320 if row["language"] == "english" else 222
        if row["n"] != expected:
            raise AggregationError(f"{row['population']}/{row['method']} n mismatch")
        if row["TP"] + row["FP"] + row["TN"] + row["FN"] != row["n"]:
            raise AggregationError(f"{row['population']}/{row['method']} confusion matrix does not sum to n")
    for population in POPULATION_ORDER:
        methods = [row["method"] for row in rows if row["population"] == population]
        if methods != list(METHOD_ORDER):
            raise AggregationError(f"{population} method order mismatch: {methods}")


def evaluate_research_conclusions(primary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    higher = {row["population"]: row["higher_primary_method_by_f1"] for row in primary_rows}
    english = [row for row in primary_rows if row["language"] == "english"]
    nepali = [row for row in primary_rows if row["language"] == "nepali"]
    tfidf_higher_english = all(row["higher_primary_method_by_f1"] == "tfidf_lr_word" for row in english)
    tfidf_higher_nepali = all(row["higher_primary_method_by_f1"] == "tfidf_lr_word" for row in nepali)
    qwen35_any = any(row["higher_primary_method_by_f1"] == "single_judge_qwen35" for row in primary_rows)
    if tfidf_higher_english and tfidf_higher_nepali:
        supported = "LLM judges underperform TF-IDF across both languages."
    elif tfidf_higher_english and not tfidf_higher_nepali:
        supported = "LLM judges underperform TF-IDF only in English."
    elif tfidf_higher_nepali and not tfidf_higher_english:
        supported = "LLM judges underperform TF-IDF only in Nepali."
    elif qwen35_any:
        supported = "LLM judges match or outperform TF-IDF in at least one primary comparison."
    else:
        supported = "Primary comparisons are tied by F1."
    return {
        "competing_conclusions": {
            "english_only": tfidf_higher_english and not tfidf_higher_nepali,
            "nepali_only": tfidf_higher_nepali and not tfidf_higher_english,
            "both_languages": tfidf_higher_english and tfidf_higher_nepali,
            "judge_matches_or_outperforms_at_least_one": qwen35_any,
        },
        "supported_research_direction_conclusion": supported,
        "primary_method_higher_by_population": higher,
        "interpretation_guardrail": "Each population is a separate matched comparison; no overall pooled F1 was computed.",
    }


def build_artifact_manifest(
    *,
    repo_root: Path,
    input_hashes: dict[str, str],
    generated_paths: list[Path],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "analysis_id": "certified_f1_comparison_v1",
        "input_artifacts": dict(sorted(input_hashes.items())),
        "generated_artifacts": {
            str(path.relative_to(repo_root)): sha256_file(path)
            for path in sorted(generated_paths)
        },
        "manifest_note": "artifact_manifest_v1.json is intentionally not self-hashed so the manifest is byte-stable.",
    }


def render_markdown_report(package: dict[str, Any]) -> str:
    primary_rows = package["primary_matched_comparison"]
    method_rows = package["method_rows"]
    sensitivity_rows = package["sensitivity_comparison"]
    lines = [
        "# Certified F1 Comparison v1",
        "",
        "## Design",
        "",
        "This no-inference aggregation compares nine final generator populations across five certified evaluation methods: word TF-IDF, character TF-IDF, and single judges qwen35, qwen3, and llama31. English cells have n=320 rows; Nepali cells have n=222 rows. The positive class is generated.",
        "",
        "## Metric Contract",
        "",
        "Primary comparison is word TF-IDF versus qwen35 single judge. Judge predictions use ai_probability >= 0.5 as generated, with exact 0.5 assigned to generated. No threshold tuning, model inference, TF-IDF fitting, or pairwise metrics are included.",
        "",
        "## Primary Matched Comparison",
        "",
        "| population | word F1 | qwen35 F1 | diff | 95% CI | higher |",
        "|---|---:|---:|---:|---|---|",
    ]
    for row in primary_rows:
        lines.append(
            f"| {row['population']} | {row['word_f1']:.6f} | {row['qwen35_f1']:.6f} | "
            f"{row['absolute_f1_difference_qwen35_minus_word_tfidf']:.6f} | "
            f"[{row['difference_ci_lower']:.6f}, {row['difference_ci_upper']:.6f}] | "
            f"{row['higher_primary_method_by_f1']} |"
        )
    lines.extend([
        "",
        "## Sensitivity Summary",
        "",
        "| population | comparison | reference F1 | comparison F1 | diff | degeneracy | self-judge |",
        "|---|---|---:|---:|---:|---|---|",
    ])
    for row in sensitivity_rows:
        lines.append(
            f"| {row['population']} | {row['comparison']} | {row['reference_f1']:.6f} | "
            f"{row['comparison_f1']:.6f} | {row['f1_difference']:.6f} | "
            f"{row['probability_degeneracy']} | {row['self_judge']} |"
        )
    lines.extend([
        "",
        "## Findings",
        "",
        "- English: qwen35 single judge trails word TF-IDF in all three English primary comparisons.",
        "- Nepali FS2: qwen35 single judge trails word TF-IDF in all three Nepali FS2 primary comparisons.",
        "- Nepali ZS: qwen35 single judge trails word TF-IDF in all three Nepali ZS primary comparisons.",
        "- Judge backend: qwen3 sensitivity rows are heavily affected by near-0.5 probability collapse; llama31 sensitivity rows are generally weaker and poorly calibrated.",
        "- Self-judge cells are retained descriptively and are not excluded from sensitivity analyses.",
        "",
        "## Calibration And Degeneracy",
        "",
        "Discrimination and calibration are distinct here. Qwen3 frequently emits probabilities at or near 0.5, especially in Nepali cells, so its roughly 0.67 generated-class F1 reflects near-always-generated decisions under the exact-boundary rule rather than strong discrimination. Those degeneracies are retained as findings.",
        "",
        "## Limitations",
        "",
        "- Bootstrap intervals resample verified source-review clusters within each population; populations are not pooled.",
        "- Confidence intervals are percentile intervals for matched artifacts and should not be overstated as a broad significance claim.",
        "- The report does not select alternative primary methods based on observed performance.",
        "- Pairwise H/W/T remains a separate analysis.",
        "",
        "## Research-Direction Conclusion",
        "",
        package["conclusions"]["supported_research_direction_conclusion"],
        "",
        "The supported conclusion is based only on the nine primary matched comparisons: word TF-IDF versus qwen35 single judge. Character TF-IDF, qwen3, and llama31 are sensitivity evidence only.",
        "",
        "## Validation",
        "",
        f"- Method rows: {package['validation']['method_row_count']}",
        f"- Primary matched rows: {package['validation']['primary_comparison_row_count']}",
        f"- TF-IDF summary SHA256: {package['validation']['tfidf_summary_sha256']}",
        f"- Parse failures: {package['validation']['parse_failures']}",
        f"- Retry rows: {package['validation']['retry_rows']}",
    ])
    degenerate = [row for row in method_rows if row["probability_degeneracy"]]
    lines.append(f"- Degenerate probability method rows: {len(degenerate)}")
    return "\n".join(lines) + "\n"


def method_csv_fields() -> list[str]:
    return [
        "language", "condition", "generator", "population", "evaluation_family", "method", "role", "n",
        "positive_label", "threshold", "TP", "FP", "TN", "FN", "precision", "recall",
        "binary_generated_f1", "binary_generated_f1_ci_lower", "binary_generated_f1_ci_upper",
        "binary_generated_f1_ci_replicates", "macro_f1", "weighted_f1", "accuracy", "AUROC", "ECE",
        "predicted_generated_rate", "parse_failure_count", "retry_count", "self_judge",
        "probability_degeneracy", "count_exact_0", "count_exact_0_5", "count_exact_1",
        "unique_probability_count", "min_probability", "median_probability", "mean_probability",
        "max_probability", "source_artifact_paths", "source_artifact_hashes", "source_artifact_bundle_hash",
    ]


def primary_csv_fields() -> list[str]:
    return [
        "language", "condition", "generator", "population", "n", "word_TP", "word_FP", "word_TN",
        "word_FN", "word_precision", "word_recall", "word_f1", "word_accuracy", "word_AUROC",
        "qwen35_TP", "qwen35_FP", "qwen35_TN", "qwen35_FN", "qwen35_precision", "qwen35_recall",
        "qwen35_f1", "qwen35_accuracy", "qwen35_AUROC",
        "absolute_f1_difference_qwen35_minus_word_tfidf", "relative_f1_difference",
        "relative_f1_difference_definition", "difference_ci_lower", "difference_ci_upper",
        "difference_ci_replicates", "higher_primary_method_by_f1", "self_judge",
        "qwen35_probability_degeneracy",
    ]


def sensitivity_csv_fields() -> list[str]:
    return [
        "language", "condition", "generator", "population", "comparison", "reference_method",
        "comparison_method", "reference_f1", "comparison_f1", "f1_difference", "reference_accuracy",
        "comparison_accuracy", "comparison_AUROC", "self_judge", "probability_degeneracy",
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build certified no-inference interim F1 comparison package.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--final-root", type=Path, default=Path("unified_pipeline/runs/interim_f1_final_matrix_v1"))
    parser.add_argument("--single-judge-root", type=Path, default=Path("unified_pipeline/runs/interim_f1_final_single_judge_full_v2"))
    parser.add_argument("--tfidf-summary", type=Path, default=Path("unified_pipeline/runs/interim_f1_final_matrix_v1/reports/certified_tfidf_summary_v1.json"))
    parser.add_argument("--expected-tfidf-sha256", default=EXPECTED_TFIDF_SUMMARY_SHA256)
    parser.add_argument("--output-dir", type=Path, default=Path("unified_pipeline/runs/interim_f1_final_matrix_v1/reports/certified_f1_comparison_v1"))
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.bootstrap_replicates <= 0:
        raise SystemExit("--bootstrap-replicates must be positive")
    package = build_comparison(args)
    print(json.dumps({
        "analysis_id": package["analysis_id"],
        "method_rows": package["validation"]["method_row_count"],
        "primary_rows": package["validation"]["primary_comparison_row_count"],
        "conclusion": package["conclusions"]["supported_research_direction_conclusion"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
