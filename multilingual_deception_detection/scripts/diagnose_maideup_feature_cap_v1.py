#!/usr/bin/env python3
"""CPU-only train-fitted TF-IDF feature-cap diagnostic for one of 80 cells.

This executable never imports or fits a classifier and never computes a
performance metric.  Validation and test text are transform-only coverage data.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import time
import traceback
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

from maideup_feature_cap_contract_v1 import (
    FAILURE_SCHEMA_VERSION,
    SCHEMA_VERSION,
    DESCRIPTIVE_LOW_COVERAGE_NOTE,
    ExpectedHashes,
    expected_identity,
    feature_space_summary,
    result_payload_sha256,
    write_json_exclusive,
)

from maideup_detector_protocol_v2 import (
    BACKENDS,
    LANGUAGES,
    SPLITS,
    DESCRIPTIVE_LOW_COVERAGE_MAX_NNZ,
    VECTORIZER_CONFIG,
    detector_text,
    iter_jsonl,
    nfc_text,
    population_hash,
    require,
    scientific_hash,
    sha256_file,
    validate_train_only_vectorizer_contract,
)


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "data/releases/maideup_multigen_v2_final_v1"
RELEASE_MANIFEST = RELEASE / "maideup_multigen_v2_final_release_manifest_v1.json"
POPULATION_DIR = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1"
PROTOCOL_CONFIG = ROOT / "configs/maideup_detector_final_protocol_v1.json"
ELIGIBILITY_OVERLAY = POPULATION_DIR / "detector_eligibility_overlay_v1.jsonl"
MATCHED_POPULATION = POPULATION_DIR / "detector_matched_population_v1.jsonl"
PAIR_TEMPLATE = RELEASE / "benchmarks/matched_core/pairs/{backend}_matched_core_pair_v1.jsonl"
DIAGNOSTIC_VERSION = "maideup_feature_cap_diagnostic_v1"
DIAGNOSTIC_SCRIPT = Path(__file__).resolve()
PROTOCOL_MODULE = ROOT / "scripts/maideup_detector_protocol_v2.py"
RESULT_VALIDATOR = ROOT / "scripts/maideup_feature_cap_contract_v1.py"
SLURM_WRAPPER = ROOT / "slurm/run_maideup_feature_cap_diagnostic_v1.sbatch"


class NFCCharTfidfVectorizer(TfidfVectorizer):
    """Normalize decoded input to NFC before sklearn's shared preprocessing."""

    def decode(self, doc: Any) -> str:
        return nfc_text(super().decode(doc))


def make_vectorizer(max_features: int | None, lowercase: bool = True) -> NFCCharTfidfVectorizer:
    return NFCCharTfidfVectorizer(
        lowercase=lowercase,
        strip_accents=None,
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_df=1.0,
        max_features=max_features,
        binary=False,
        dtype=np.float64,
        norm="l2",
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=False,
    )


def task_cell(task_index: int) -> tuple[str, str]:
    require(0 <= task_index < len(LANGUAGES) * len(BACKENDS), "task index must be in [0, 79]")
    return LANGUAGES[task_index // len(BACKENDS)], BACKENDS[task_index % len(BACKENDS)]


def load_target_population(path: Path, language: str) -> dict[str, set[str]]:
    by_split = {split: set() for split in SPLITS}
    for row in iter_jsonl(path):
        if row["language"] != language:
            continue
        split = str(row["original_split"])
        require(split in SPLITS, f"invalid population split: {split}")
        target = str(row["target_id"])
        require(target not in by_split[split], f"duplicate population target: {target}")
        by_split[split].add(target)
    require(all(by_split[split] for split in SPLITS), f"empty detector population split: {language}")
    require(not any(by_split[left] & by_split[right] for left in SPLITS for right in SPLITS if left < right), "split leakage")
    return by_split


def load_pair_texts(
    pair_path: Path,
    language: str,
    backend: str,
    targets_by_split: Mapping[str, set[str]],
    representation: str,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    texts = {split: [] for split in SPLITS}
    record_ids = {split: [] for split in SPLITS}
    sources: dict[str, set[str]] = defaultdict(set)
    for row in iter_jsonl(pair_path):
        if row["language"] != language:
            continue
        split = str(row["original_split"])
        target = str(row["target_id"])
        if target not in targets_by_split[split]:
            continue
        observed_backend = row.get("backend")
        source = "human" if observed_backend is None else str(observed_backend)
        require(source in {"human", backend}, f"pair file contains wrong backend: {source}")
        require(source not in sources[target], f"duplicate pair source: {target}/{source}")
        sources[target].add(source)
        texts[split].append(detector_text(row, representation))
        record_ids[split].append(str(row["record_id"]))
    for split in SPLITS:
        for target in targets_by_split[split]:
            require(sources[target] == {"human", backend}, f"incomplete pair population: {target}")
        require(len(texts[split]) == 2 * len(targets_by_split[split]), f"pair row count mismatch: {split}")
    return texts, record_ids


def csr_summary(matrix: Any) -> dict[str, Any]:
    csr = matrix.tocsr()
    row_nnz = np.diff(csr.indptr)
    quantile_levels = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
    quantiles = np.quantile(row_nnz, quantile_levels, method="linear") if len(row_nnz) else np.zeros(len(quantile_levels))
    rows, columns = csr.shape
    denominator = rows * columns
    return {
        "shape": [int(rows), int(columns)],
        "nnz": int(csr.nnz),
        "density": float(csr.nnz / denominator) if denominator else 0.0,
        "csr_data_bytes": int(csr.data.nbytes),
        "csr_indices_bytes": int(csr.indices.nbytes),
        "csr_indptr_bytes": int(csr.indptr.nbytes),
        "csr_total_bytes": int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes),
        "row_nnz_min": int(row_nnz.min()) if len(row_nnz) else 0,
        "row_nnz_quantiles": {
            f"p{int(level * 100):02d}": float(value)
            for level, value in zip(quantile_levels, quantiles)
        },
        "row_nnz_median": float(np.median(row_nnz)) if len(row_nnz) else 0.0,
        "row_nnz_max": int(row_nnz.max()) if len(row_nnz) else 0,
        "zero_feature_rows": int(np.count_nonzero(row_nnz == 0)),
        "descriptive_rows_nnz_le_5": int(np.count_nonzero(row_nnz <= DESCRIPTIVE_LOW_COVERAGE_MAX_NNZ)),
        "descriptive_threshold_note": DESCRIPTIVE_LOW_COVERAGE_NOTE,
    }


def vocabulary_hash(vectorizer: TfidfVectorizer) -> str:
    ordered = sorted((feature, int(index)) for feature, index in vectorizer.vocabulary_.items())
    return scientific_hash({"canonical_form": "sorted_feature_index_pairs_v1", "vocabulary": ordered})


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def numerical_threads() -> dict[str, str | None]:
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    return {name: os.environ.get(name) for name in names}


def package_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }


def run_diagnostic(
    task_index: int,
    protocol_config: Path,
    release_manifest: Path,
    eligibility_overlay: Path,
    matched_population: Path,
    pair_path: Path,
    expected_protocol_sha256: str,
    expected_release_sha256: str,
    expected_overlay_sha256: str,
    expected_population_sha256: str,
    expected_pair_sha256: str,
    expected_scientific_population_sha256: str,
    expected_vectorizer_config_sha256: str,
    expected_diagnostic_script_sha256: str,
    expected_protocol_module_sha256: str,
    expected_result_validator_sha256: str,
    expected_slurm_wrapper_sha256: str,
    output_root: Path,
    slurm_job_id: str,
    slurm_array_job_id: str,
    slurm_array_task_id: str,
    representation: str = "unmasked_primary",
) -> dict[str, Any]:
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    language, backend = task_cell(task_index)
    require(sha256_file(protocol_config) == expected_protocol_sha256, "protocol config hash mismatch")
    require(sha256_file(release_manifest) == expected_release_sha256, "release manifest hash mismatch")
    require(sha256_file(eligibility_overlay) == expected_overlay_sha256, "eligibility overlay hash mismatch")
    require(sha256_file(matched_population) == expected_population_sha256, "matched population hash mismatch")
    require(sha256_file(pair_path) == expected_pair_sha256, "release pair hash mismatch")
    require(sha256_file(DIAGNOSTIC_SCRIPT) == expected_diagnostic_script_sha256, "diagnostic script hash mismatch")
    require(sha256_file(PROTOCOL_MODULE) == expected_protocol_module_sha256, "protocol module hash mismatch")
    require(sha256_file(RESULT_VALIDATOR) == expected_result_validator_sha256, "result validator hash mismatch")
    require(sha256_file(SLURM_WRAPPER) == expected_slurm_wrapper_sha256, "SLURM wrapper hash mismatch")
    require(scientific_hash(VECTORIZER_CONFIG) == expected_vectorizer_config_sha256, "vectorizer config hash mismatch")
    protocol_value = json.loads(protocol_config.read_text(encoding="utf-8"))
    require(protocol_value["population"]["target_population_sha256"] == expected_scientific_population_sha256,
            "scientific population hash mismatch")
    validate_train_only_vectorizer_contract("train", SPLITS)
    targets = load_target_population(matched_population, language)
    texts, record_ids = load_pair_texts(pair_path, language, backend, targets, representation)
    population_summary = {
        "scientific_population_sha256": expected_scientific_population_sha256,
        "cell_target_population_sha256": population_hash(target for split in SPLITS for target in targets[split]),
        "by_split_target_sha256": {split: population_hash(targets[split]) for split in SPLITS},
        "target_counts": {split: len(targets[split]) for split in SPLITS},
        "row_counts": {split: len(texts[split]) for split in SPLITS},
        "record_identity_sha256": {
            split: scientific_hash({"record_ids": sorted(record_ids[split])}) for split in SPLITS
        },
    }
    del record_ids
    gc.collect()

    uncapped_started = time.monotonic()
    uncapped = make_vectorizer(None, lowercase=bool(VECTORIZER_CONFIG["lowercase"]))
    uncapped_matrix = uncapped.fit_transform(texts["train"])
    candidate_count = len(uncapped.vocabulary_)
    uncapped_seconds = time.monotonic() - uncapped_started
    del uncapped_matrix, uncapped
    gc.collect()

    capped_started = time.monotonic()
    capped = make_vectorizer(int(VECTORIZER_CONFIG["max_features"]), lowercase=bool(VECTORIZER_CONFIG["lowercase"]))
    train_matrix = capped.fit_transform(texts["train"])
    capped_seconds = time.monotonic() - capped_started
    train_summary = csr_summary(train_matrix)
    del train_matrix, texts["train"]
    gc.collect()

    validation_matrix = capped.transform(texts["validation"])
    validation_summary = csr_summary(validation_matrix)
    del validation_matrix, texts["validation"]
    gc.collect()

    test_matrix = capped.transform(texts["test"])
    test_summary = csr_summary(test_matrix)
    del test_matrix, texts["test"], texts
    gc.collect()

    retained = len(capped.vocabulary_)
    vocabulary_sha256 = vocabulary_hash(capped)
    del capped
    gc.collect()
    hashes = ExpectedHashes(
        release_manifest_sha256=expected_release_sha256,
        protocol_config_sha256=expected_protocol_sha256,
        eligibility_overlay_sha256=expected_overlay_sha256,
        matched_population_sha256=expected_population_sha256,
        scientific_population_sha256=expected_scientific_population_sha256,
        vectorizer_config_sha256=expected_vectorizer_config_sha256,
        diagnostic_script_sha256=expected_diagnostic_script_sha256,
        protocol_module_sha256=expected_protocol_module_sha256,
        result_validator_sha256=expected_result_validator_sha256,
        slurm_wrapper_sha256=expected_slurm_wrapper_sha256,
    )
    result = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "identity": expected_identity(task_index, hashes),
        "fit_contract": {
            "fit_split": "train",
            "validation_role": "transform_only_representation_coverage",
            "test_role": "transform_only_representation_coverage_no_labels_used",
            "classifier_fitted": False,
            "detector_metrics_computed": False,
        },
        "vectorizer_configuration": VECTORIZER_CONFIG,
        "population": population_summary,
        "feature_space": feature_space_summary(candidate_count, retained, int(VECTORIZER_CONFIG["max_features"])),
        "vocabulary_sha256": vocabulary_sha256,
        "matrices": {
            "train": train_summary,
            "validation": validation_summary,
            "test": test_summary,
        },
        "warnings": [],
        "execution": {
            "output_root": str(output_root),
            "started_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_seconds": time.monotonic() - started,
            "phase_seconds": {
                "uncapped_train_fit_transform": uncapped_seconds,
                "capped_train_fit_transform": capped_seconds,
            },
            "process_peak_rss_bytes": peak_rss_bytes(),
            "slurm_job_id": slurm_job_id,
            "slurm_array_job_id": slurm_array_job_id,
            "slurm_array_task_id": slurm_array_task_id,
            "package_versions": package_versions(),
            "numerical_thread_configuration": numerical_threads(),
        },
        "result_payload_sha256": "",
    }
    return result


def release_pair_hash(backend: str, release_manifest: Path) -> str:
    manifest = json.loads(release_manifest.read_text(encoding="utf-8"))
    wanted = f"benchmarks/matched_core/pairs/{backend}_matched_core_pair_v1.jsonl"
    matches = [row for row in manifest["release_artifacts"] if row["path"] == wanted]
    require(len(matches) == 1, f"release manifest pair identity is not unique: {backend}")
    return str(matches[0]["sha256"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--protocol-config", type=Path, default=PROTOCOL_CONFIG)
    parser.add_argument("--release-manifest", type=Path, default=RELEASE_MANIFEST)
    parser.add_argument("--eligibility-overlay", type=Path, default=ELIGIBILITY_OVERLAY)
    parser.add_argument("--matched-population", type=Path, default=MATCHED_POPULATION)
    parser.add_argument("--expected-protocol-sha256", required=True)
    parser.add_argument("--expected-release-sha256", required=True)
    parser.add_argument("--expected-overlay-sha256", required=True)
    parser.add_argument("--expected-population-sha256", required=True)
    parser.add_argument("--expected-pair-sha256")
    parser.add_argument("--expected-scientific-population-sha256", required=True)
    parser.add_argument("--expected-vectorizer-config-sha256", required=True)
    parser.add_argument("--expected-diagnostic-script-sha256", required=True)
    parser.add_argument("--expected-protocol-module-sha256", required=True)
    parser.add_argument("--expected-result-validator-sha256", required=True)
    parser.add_argument("--expected-slurm-wrapper-sha256", required=True)
    parser.add_argument("--representation", choices=("unmasked_primary", "hotel_city_masked"), default="unmasked_primary")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--failure-output", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--slurm-job-id", default="")
    parser.add_argument("--slurm-array-job-id", default="")
    parser.add_argument("--slurm-array-task-id", default="")
    parser.add_argument("--describe-task", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    language, backend = task_cell(args.task_index)
    pair_path = Path(str(PAIR_TEMPLATE).format(backend=backend))
    pair_sha = args.expected_pair_sha256 or release_pair_hash(backend, args.release_manifest)
    if args.describe_task:
        print(json.dumps({"task_index": args.task_index, "language": language, "source_generator": backend, "pair_path": str(pair_path), "pair_sha256": pair_sha}, sort_keys=True))
        return 0
    require(args.output is not None, "--output is required unless --describe-task is used")
    require(args.failure_output is not None, "--failure-output is required unless --describe-task is used")
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            try:
                result = run_diagnostic(
                    args.task_index,
                    args.protocol_config,
                    args.release_manifest,
                    args.eligibility_overlay,
                    args.matched_population,
                    pair_path,
                    args.expected_protocol_sha256,
                    args.expected_release_sha256,
                    args.expected_overlay_sha256,
                    args.expected_population_sha256,
                    pair_sha,
                    args.expected_scientific_population_sha256,
                    args.expected_vectorizer_config_sha256,
                    args.expected_diagnostic_script_sha256,
                    args.expected_protocol_module_sha256,
                    args.expected_result_validator_sha256,
                    args.expected_slurm_wrapper_sha256,
                    args.output_root,
                    args.slurm_job_id,
                    args.slurm_array_job_id,
                    args.slurm_array_task_id,
                    args.representation,
                )
            finally:
                caught = list(observed)
        result["warnings"] = [
            {"category": item.category.__name__, "message": str(item.message)} for item in caught
        ]
        result["result_payload_sha256"] = result_payload_sha256(result)
        write_json_exclusive(args.output, result)
    except Exception as exc:
        failure = {
            "schema_version": FAILURE_SCHEMA_VERSION,
            "status": "failed",
            "array_index": args.task_index,
            "language": language,
            "source_generator": backend,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "traceback_text": traceback.format_exc()[-32768:],
            "warnings": [
                {"category": item.category.__name__, "message": str(item.message)} for item in caught
            ],
            "input_scientific_hashes": {
                "release_manifest_sha256": args.expected_release_sha256,
                "protocol_config_sha256": args.expected_protocol_sha256,
                "eligibility_overlay_sha256": args.expected_overlay_sha256,
                "matched_population_sha256": args.expected_population_sha256,
                "scientific_population_sha256": args.expected_scientific_population_sha256,
                "backend_pair_sha256": pair_sha,
                "vectorizer_config_sha256": args.expected_vectorizer_config_sha256,
            },
            "implementation_hashes": {
                "diagnostic_script_sha256": args.expected_diagnostic_script_sha256,
                "protocol_module_sha256": args.expected_protocol_module_sha256,
                "result_validator_sha256": args.expected_result_validator_sha256,
                "slurm_wrapper_sha256": args.expected_slurm_wrapper_sha256,
            },
            "execution": {
                "output_root": str(args.output_root),
                "slurm_job_id": args.slurm_job_id,
                "slurm_array_job_id": args.slurm_array_job_id,
                "slurm_array_task_id": args.slurm_array_task_id,
            },
        }
        try:
            write_json_exclusive(args.failure_output, failure)
        except Exception:
            traceback.print_exc()
        print(json.dumps({"status": "failed", "task_index": args.task_index,
                          "failure_output": str(args.failure_output), "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps({"status": result["status"], "task_index": args.task_index,
                      "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
