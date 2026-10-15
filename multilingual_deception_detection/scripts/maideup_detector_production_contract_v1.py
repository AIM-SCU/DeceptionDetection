#!/usr/bin/env python3
"""Phase-A model, canonical-input, and production-readiness contracts.

This module deliberately has no performance implementation. It supports only
TRAIN fitting, gated TEST input adaptation, immutable model bundles, and
identity/completeness validation.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
import warnings
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
import scipy
import sklearn
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from diagnose_maideup_feature_cap_v1 import make_vectorizer
from maideup_detector_final_freeze_v1 import (
    FINAL_FREEZE_PATH,
    LR_CONFIGURATION,
    SVC_CONFIGURATION,
    VECTORIZER_CONFIGURATION,
    validate_final_methodology_freeze,
)
from maideup_detector_prediction_only_contract_v1 import (
    BACKENDS,
    CLASSIFIERS,
    LANGUAGES,
    scientific_hash,
    sha256_file,
)
from maideup_detector_protocol_v2 import detector_text, iter_jsonl, population_hash


ROOT = Path(__file__).resolve().parents[1]
RELEASE_MANIFEST = ROOT / "data/releases/maideup_multigen_v2_final_v1/maideup_multigen_v2_final_release_manifest_v1.json"
ELIGIBILITY_OVERLAY = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_eligibility_overlay_v1.jsonl"
MATCHED_POPULATION = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_matched_population_v1.jsonl"
POPULATION_MANIFEST = ROOT / "data/manifests/maideup_multigen_v2/detector_final_protocol_v1/detector_population_manifest_v1.json"
MODEL_ROOT = ROOT / "data/evaluation/maideup_multigen_v2/detector_production_models_v1"
PREDICTION_ROOT = ROOT / "data/evaluation/maideup_multigen_v2/detector_production_predictions_v1"

RELEASE_MANIFEST_SHA256 = "996fbe72068e03ce7e4d1f925d5f8e035bbae99a99bf5d4bd60e1ee4bb381a9b"
ELIGIBILITY_OVERLAY_SHA256 = "bc45a39745f3430a1b6b9add3cca1faaf3048e8d603b7f75e055a210ddbfdf13"
MATCHED_POPULATION_SHA256 = "c566c25ba57b7080bea0390fe36032da2b0a317ade73ff52a889080f16c906f1"
TARGET_POPULATION_SHA256 = "752feee118d842f5068ae078a03302bd1ec9337514fe2c581d9e9b76b863cbfe"
TEST_AUTHORIZATION_ENV = "MAIDEUP_DETECTOR_PRODUCTION_TEST_AUTHORIZED"
TEST_AUTHORIZATION_VALUE = "YES"

MODEL_BUNDLE_SCHEMA = "maideup_detector_model_bundle_v1"
MODEL_RECONCILIATION_SCHEMA = "maideup_detector_model_reconciliation_v1"
INPUT_SCHEMA = "maideup_detector_ordered_input_v1"
TRAIN_ROW_FIELDS = {
    "target_id", "canonical_record_id", "true_label", "source_generator", "text"
}
ARTIFACT_FIELDS = {"path", "sha256", "bytes"}


class ProductionContractError(RuntimeError):
    """A Phase-A, adapter, serialization, or firewall invariant failed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ProductionContractError(message)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    }


def classifier_configuration(classifier: str) -> dict[str, Any]:
    require(classifier in CLASSIFIERS, f"unknown classifier: {classifier}")
    return dict(LR_CONFIGURATION if classifier == "logistic_regression" else SVC_CONFIGURATION)


def vectorizer_configuration_sha256() -> str:
    return scientific_hash(VECTORIZER_CONFIGURATION)


def classifier_configuration_sha256(classifier: str) -> str:
    return scientific_hash(classifier_configuration(classifier))


def require_test_authorization(environment: Mapping[str, str] | None = None) -> None:
    env = os.environ if environment is None else environment
    require(
        env.get(TEST_AUTHORIZATION_ENV) == TEST_AUTHORIZATION_VALUE,
        f"canonical TEST access denied: set {TEST_AUTHORIZATION_ENV}={TEST_AUTHORIZATION_VALUE} only after authorization",
    )


def validate_canonical_metadata() -> dict[str, Any]:
    """Validate allowed hashes/counts without opening any split review file."""
    for path, expected in (
        (RELEASE_MANIFEST, RELEASE_MANIFEST_SHA256),
        (ELIGIBILITY_OVERLAY, ELIGIBILITY_OVERLAY_SHA256),
        (MATCHED_POPULATION, MATCHED_POPULATION_SHA256),
    ):
        require(sha256_file(path) == expected, f"canonical metadata hash mismatch: {path}")
    manifest = json.loads(POPULATION_MANIFEST.read_text(encoding="utf-8"))
    require(manifest.get("verdict") == "PASS", "population manifest did not pass")
    require(manifest.get("population_hash") == TARGET_POPULATION_SHA256, "target population hash mismatch")
    counts = manifest.get("counts", {})
    require(counts.get("detector_eligible_targets") == 9599, "wrong eligible-target count")
    require(counts.get("by_split", {}).get("train", {}).get("eligible") == 7679, "wrong TRAIN target count")
    require(counts.get("by_split", {}).get("validation", {}).get("eligible") == 954, "wrong VALIDATION target count")
    require(counts.get("by_split", {}).get("test", {}).get("eligible") == 966, "wrong TEST target count")
    target_counts = Counter()
    seen: set[str] = set()
    for row in iter_jsonl(MATCHED_POPULATION):
        require(set(row) == {
            "schema_version", "target_id", "language", "original_split",
            "human_record_identity", "generated_record_identities",
        }, "wrong matched-population metadata schema")
        target = str(row["target_id"])
        require(target not in seen, "duplicate matched target metadata")
        seen.add(target)
        require(row["language"] in LANGUAGES, "unknown matched-population language")
        require(row["original_split"] in {"train", "validation", "test"}, "unknown matched-population split")
        require(set(row["generated_record_identities"]) == set(BACKENDS), "incomplete backend record identity map")
        target_counts[str(row["original_split"])] += 1
    require(target_counts == Counter({"train": 7679, "validation": 954, "test": 966}), "matched metadata split counts mismatch")
    return {
        "status": "PASS",
        "canonical_test_review_content_opened": False,
        "release_manifest_sha256": RELEASE_MANIFEST_SHA256,
        "eligibility_overlay_sha256": ELIGIBILITY_OVERLAY_SHA256,
        "matched_population_sha256": MATCHED_POPULATION_SHA256,
        "target_population_sha256": TARGET_POPULATION_SHA256,
        "target_counts": dict(target_counts),
    }


@lru_cache(maxsize=20)
def _target_metadata(language: str, split: str) -> tuple[dict[str, Any], ...]:
    require(language in LANGUAGES and split in {"train", "test"}, "invalid metadata request")
    rows = [
        dict(row) for row in iter_jsonl(MATCHED_POPULATION)
        if row["language"] == language and row["original_split"] == split
    ]
    rows.sort(key=lambda item: str(item["target_id"]))
    require(rows, f"empty target population: {language}/{split}")
    return tuple(rows)


def expected_test_examples(language: str, target_generator: str) -> list[dict[str, Any]]:
    """Build expected TEST identity rows from metadata, never from review bodies."""
    require(target_generator in BACKENDS, "unknown TEST target generator")
    examples: list[dict[str, Any]] = []
    for target in _target_metadata(language, "test"):
        examples.extend((
            {
                "target_id": str(target["target_id"]),
                "canonical_test_record_id": str(target["human_record_identity"]),
                "true_label": 0,
            },
            {
                "target_id": str(target["target_id"]),
                "canonical_test_record_id": str(target["generated_record_identities"][target_generator]),
                "true_label": 1,
            },
        ))
    return examples


def test_metadata_binding(language: str, target_generator: str) -> dict[str, str]:
    examples = expected_test_examples(language, target_generator)
    targets = [item["target_id"] for item in examples[::2]]
    return {
        "test_split_identity_sha256": release_split_declared_sha256(target_generator, "test"),
        "test_population_sha256": scientific_hash({"ordered_examples": examples}),
        "test_record_order_sha256": scientific_hash({"record_ids": [item["canonical_test_record_id"] for item in examples]}),
        "test_target_order_sha256": scientific_hash({"target_ids": targets}),
    }


@lru_cache(maxsize=16)
def release_split_declared_sha256(backend: str, split: str) -> str:
    require(backend in BACKENDS and split in {"train", "test"}, "invalid release split identity request")
    manifest = json.loads(RELEASE_MANIFEST.read_text(encoding="utf-8"))
    relative = f"benchmarks/per_backend_splits/{backend}_{split}_benchmark_clean_v1.jsonl"
    matches = [item for item in manifest["release_artifacts"] if item.get("path") == relative]
    require(len(matches) == 1 and _is_sha256(matches[0].get("sha256")), "release split identity is missing or ambiguous")
    return str(matches[0]["sha256"])


def release_split_path(backend: str, split: str, *, authorize_test: bool = False) -> Path:
    if split == "test":
        require(authorize_test, "TEST adapter call lacks explicit authorization intent")
        require_test_authorization()
    expected = release_split_declared_sha256(backend, split)
    path = RELEASE_MANIFEST.parent / f"benchmarks/per_backend_splits/{backend}_{split}_benchmark_clean_v1.jsonl"
    require(sha256_file(path) == expected, f"release split file hash mismatch: {backend}/{split}")
    return path


def _ordered_input(rows: Iterable[Mapping[str, Any]], language: str, split: str, regime: str) -> dict[str, Any]:
    materialized = [dict(row) for row in rows]
    require(materialized and all(set(row) == TRAIN_ROW_FIELDS for row in materialized), "wrong ordered-input row schema")
    order = {None: -1, **{backend: index for index, backend in enumerate(BACKENDS)}}
    materialized.sort(key=lambda row: (str(row["target_id"]), int(row["true_label"]), order[row["source_generator"]], str(row["canonical_record_id"])))
    record_ids = [str(row["canonical_record_id"]) for row in materialized]
    require(len(record_ids) == len(set(record_ids)), "duplicate canonical record in ordered input")
    target_ids = sorted({str(row["target_id"]) for row in materialized})
    return {
        "schema_version": INPUT_SCHEMA,
        "language": language,
        "split": split,
        "regime": regime,
        "rows": materialized,
        "target_count": len(target_ids),
        "row_count": len(materialized),
        "target_population_sha256": population_hash(target_ids),
        "target_order_sha256": scientific_hash({"target_ids": target_ids}),
        "record_order_sha256": scientific_hash({"record_ids": record_ids}),
        "ordered_input_sha256": scientific_hash({
            "language": language,
            "split": split,
            "regime": regime,
            "target_ids": target_ids,
            "record_ids": record_ids,
            "labels": [row["true_label"] for row in materialized],
        }),
    }


def _load_backend_rows(language: str, backend: str, split: str, *, authorize_test: bool = False) -> dict[str, dict[str, Any]]:
    targets = {str(row["target_id"]): row for row in _target_metadata(language, split)}
    result: dict[str, dict[str, Any]] = {}
    source_seen: dict[str, set[str]] = defaultdict(set)
    for row in iter_jsonl(release_split_path(backend, split, authorize_test=authorize_test)):
        if row.get("language") != language:
            continue
        target = str(row["target_id"])
        if target not in targets:
            continue
        source = None if row.get("backend") is None else str(row["backend"])
        require(source in {None, backend}, "unexpected backend split source")
        source_name = "human" if source is None else source
        require(source_name not in source_seen[target], "duplicate target/source row")
        source_seen[target].add(source_name)
        expected_id = targets[target]["human_record_identity"] if source is None else targets[target]["generated_record_identities"][backend]
        require(row.get("record_id") == expected_id, "canonical record identity mismatch")
        label = 0 if source is None else 1
        key = f"{target}:{source_name}"
        result[key] = {
            "target_id": target,
            "canonical_record_id": str(expected_id),
            "true_label": label,
            "source_generator": source,
            "text": detector_text(row, "unmasked_primary"),
        }
    for target in targets:
        require(source_seen[target] == {"human", backend}, f"incomplete canonical pair: {language}/{split}/{target}/{backend}")
    return result


def load_source_training_input(language: str, source_generator: str) -> dict[str, Any]:
    rows = _load_backend_rows(language, source_generator, "train")
    value = _ordered_input(rows.values(), language, "train", "source")
    require(value["row_count"] == 2 * value["target_count"], "source TRAIN must contain one HUMAN and one GENERATED per target")
    return value


def load_logo_training_input(language: str, heldout_generator: str) -> dict[str, Any]:
    require(heldout_generator in BACKENDS, "unknown held-out generator")
    included = [backend for backend in BACKENDS if backend != heldout_generator]
    humans: dict[str, dict[str, Any]] = {}
    generated: list[dict[str, Any]] = []
    for backend in included:
        rows = _load_backend_rows(language, backend, "train")
        for row in rows.values():
            target = str(row["target_id"])
            if row["true_label"] == 0:
                prior = humans.setdefault(target, row)
                require(prior["canonical_record_id"] == row["canonical_record_id"] and prior["text"] == row["text"], "human row differs across backend pairs")
            else:
                generated.append(row)
    value = _ordered_input([*humans.values(), *generated], language, "train", "logo")
    counts = Counter(str(row["target_id"]) for row in value["rows"])
    require(all(count == 8 for count in counts.values()), "LOGO TRAIN must contain eight rows per target")
    for target in counts:
        selected = [row for row in value["rows"] if row["target_id"] == target]
        require(sum(row["true_label"] == 0 for row in selected) == 1, "LOGO TRAIN human multiplicity violation")
        sources = {row["source_generator"] for row in selected if row["true_label"] == 1}
        require(sources == set(included) and heldout_generator not in sources, "LOGO TRAIN generator exclusion violation")
    return value


def load_test_input(language: str, target_generator: str) -> dict[str, Any]:
    require_test_authorization()
    rows = _load_backend_rows(language, target_generator, "test", authorize_test=True)
    value = _ordered_input(rows.values(), language, "test", "prediction")
    expected = expected_test_examples(language, target_generator)
    observed = [
        {"target_id": row["target_id"], "canonical_test_record_id": row["canonical_record_id"], "true_label": row["true_label"]}
        for row in value["rows"]
    ]
    require(observed == expected, "canonical TEST input order differs from frozen metadata order")
    return value


def phase_a_topology() -> list[dict[str, Any]]:
    final = validate_final_methodology_freeze(FINAL_FREEZE_PATH)
    common = {
        "final_methodology_freeze_file_sha256": sha256_file(FINAL_FREEZE_PATH),
        "final_methodology_freeze_payload_sha256": final["freeze_payload_sha256"],
        "release_manifest_sha256": RELEASE_MANIFEST_SHA256,
        "eligibility_overlay_sha256": ELIGIBILITY_OVERLAY_SHA256,
        "matched_population_sha256": MATCHED_POPULATION_SHA256,
        "target_population_sha256": TARGET_POPULATION_SHA256,
        "vectorizer_configuration_sha256": vectorizer_configuration_sha256(),
        "lr_configuration_sha256": classifier_configuration_sha256("logistic_regression"),
        "svc_configuration_sha256": classifier_configuration_sha256("linear_svc"),
        "production_contract_sha256": sha256_file(Path(__file__).resolve()),
        "production_runner_sha256": sha256_file(ROOT / "scripts/run_maideup_detector_production_v1.py"),
    }
    result: list[dict[str, Any]] = []
    for language in LANGUAGES:
        for source in BACKENDS:
            result.append({**common, "training_regime": "source", "language": language, "source_generator": source, "heldout_generator": None})
        for heldout in BACKENDS:
            result.append({**common, "training_regime": "logo", "language": language, "source_generator": None, "heldout_generator": heldout})
    require(len(result) == 160 and len({scientific_hash(item) for item in result}) == 160, "Phase-A topology is not 160 unique shared-representation bundles")
    return result


def phase_b_topology() -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    phase_a = phase_a_topology()
    source_models = {
        (item["language"], item["source_generator"]): scientific_hash(item)
        for item in phase_a if item["training_regime"] == "source"
    }
    logo_models = {
        (item["language"], item["heldout_generator"]): scientific_hash(item)
        for item in phase_a if item["training_regime"] == "logo"
    }
    for classifier in CLASSIFIERS:
        for language in LANGUAGES:
            for source in BACKENDS:
                for target in BACKENDS:
                    result.append({
                        "classifier": classifier, "language": language,
                        "regime": "seen" if source == target else "cross_generator",
                        "source_generator": source, "target_generator": target,
                        "heldout_generator": None,
                        "phase_a_topology_sha256": source_models[(language, source)],
                    })
            for heldout in BACKENDS:
                result.append({
                    "classifier": classifier, "language": language, "regime": "logo",
                    "source_generator": None, "target_generator": heldout,
                    "heldout_generator": heldout,
                    "phase_a_topology_sha256": logo_models[(language, heldout)],
                })
    require(len(result) == 1440 and len({scientific_hash(item) for item in result}) == 1440, "Phase-B topology is not 1,440 unique groups")
    return result


def _matrix_sha256(matrix: sparse.csr_matrix) -> str:
    digest = hashlib.sha256()
    for array in (np.asarray(matrix.shape, dtype=np.int64), matrix.indptr, matrix.indices, matrix.data):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _artifact(path: Path) -> dict[str, Any]:
    return {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}


def _estimator_kwargs(configuration: Mapping[str, Any]) -> dict[str, Any]:
    non_estimator = {"classifier", "role", "sample_weight", "decision_rule", "threshold", "decision_boundary", "probability_calibration"}
    return {key: value for key, value in configuration.items() if key not in non_estimator}


def build_bundle_identity(topology: Mapping[str, Any], ordered_input: Mapping[str, Any], execution_identity: str) -> dict[str, Any]:
    expected_topologies = {scientific_hash(item): item for item in phase_a_topology()}
    topology_sha = scientific_hash(topology)
    require(topology_sha in expected_topologies and dict(topology) == expected_topologies[topology_sha], "unexpected Phase-A topology identity")
    require(ordered_input.get("split") == "train" and ordered_input.get("language") == topology["language"], "bundle input is not matching TRAIN")
    validate_training_population(topology, ordered_input)
    require(bool(execution_identity), "missing Phase-A execution identity")
    return {
        **dict(topology),
        "phase_a_topology_sha256": topology_sha,
        "training_target_population_sha256": ordered_input["target_population_sha256"],
        "training_target_order_sha256": ordered_input["target_order_sha256"],
        "training_record_order_sha256": ordered_input["record_order_sha256"],
        "training_ordered_input_sha256": ordered_input["ordered_input_sha256"],
        "execution_identity": execution_identity,
        "fit_split": "train",
    }


def validate_training_population(topology: Mapping[str, Any], ordered_input: Mapping[str, Any]) -> None:
    rows = ordered_input.get("rows")
    require(isinstance(rows, list) and rows, "empty TRAIN population")
    require(all(isinstance(row, Mapping) and set(row) == TRAIN_ROW_FIELDS for row in rows), "wrong TRAIN row schema")
    reconstructed = _ordered_input(
        rows,
        str(ordered_input.get("language")),
        "train",
        str(topology["training_regime"]),
    )
    require(reconstructed == dict(ordered_input), "TRAIN ordered-input hashes or deterministic order mismatch")
    by_target: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        require(row["true_label"] in (0, 1) and not isinstance(row["true_label"], bool), "invalid TRAIN class")
        require(isinstance(row["text"], str) and row["text"], "empty TRAIN text")
        by_target[str(row["target_id"])].append(row)
    require(len(by_target) == ordered_input.get("target_count"), "TRAIN target count mismatch")
    if topology["training_regime"] == "source":
        source = topology["source_generator"]
        for selected in by_target.values():
            require(len(selected) == 2, "source TRAIN must contain two rows per target")
            require(Counter(row["true_label"] for row in selected) == Counter({0: 1, 1: 1}), "source TRAIN class multiplicity violation")
            require({row["source_generator"] for row in selected} == {None, source}, "source TRAIN generator mismatch")
    else:
        heldout = topology["heldout_generator"]
        included = set(BACKENDS) - {heldout}
        for selected in by_target.values():
            require(len(selected) == 8, "LOGO TRAIN must contain eight rows per target")
            require(sum(row["true_label"] == 0 for row in selected) == 1, "LOGO TRAIN human multiplicity violation")
            generated = {row["source_generator"] for row in selected if row["true_label"] == 1}
            require(generated == included and heldout not in generated, "LOGO TRAIN held-out-generator violation")


def fit_model_bundle(
    topology: Mapping[str, Any],
    ordered_input: Mapping[str, Any],
    execution_identity: str,
    output_root: Path,
) -> Path:
    """Fit one shared TF-IDF representation and both frozen classifiers."""
    identity = build_bundle_identity(topology, ordered_input, execution_identity)
    identity_sha = scientific_hash(identity)
    final_dir = output_root / identity_sha
    require(not final_dir.exists(), f"model bundle already exists: {final_dir}")
    rows = ordered_input["rows"]
    texts = [str(row["text"]) for row in rows]
    labels = np.asarray([int(row["true_label"]) for row in rows], dtype=np.int8)
    require(set(np.unique(labels)) == {0, 1}, "TRAIN bundle requires both classes")
    vectorizer = make_vectorizer(200000, lowercase=True)
    matrix = vectorizer.fit_transform(texts).tocsr()
    models: dict[str, Any] = {
        "logistic_regression": LogisticRegression(**_estimator_kwargs(LR_CONFIGURATION)),
        "linear_svc": LinearSVC(**_estimator_kwargs(SVC_CONFIGURATION)),
    }
    provenance: dict[str, Any] = {}
    for classifier, model in models.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(matrix, labels)
        warning_records = [
            {"warning_class": f"{item.category.__module__}.{item.category.__name__}", "warning_text": str(item.message)}
            for item in caught
        ]
        require(not any(issubclass(item.category, ConvergenceWarning) for item in caught), f"{classifier} convergence warning")
        n_iter = [int(value) for value in np.atleast_1d(model.n_iter_)]
        max_iter = int(classifier_configuration(classifier)["max_iter"])
        require(n_iter and max(n_iter) < max_iter, f"{classifier} convergence-invalid n_iter_")
        provenance[classifier] = {"convergence_state": "valid", "n_iter_": n_iter, "warnings": warning_records}
    output_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{identity_sha}-", dir=output_root))
    try:
        vectorizer_path = staging / "vectorizer.joblib"
        lr_path = staging / "logistic_regression.joblib"
        svc_path = staging / "linear_svc.joblib"
        vocabulary_path = staging / "vocabulary.json"
        idf_path = staging / "idf.npy"
        joblib.dump(vectorizer, vectorizer_path, compress=3, protocol=5)
        joblib.dump(models["logistic_regression"], lr_path, compress=3, protocol=5)
        joblib.dump(models["linear_svc"], svc_path, compress=3, protocol=5)
        vocabulary = {"canonical_form": "sorted_feature_index_pairs_v1", "vocabulary": sorted((term, int(index)) for term, index in vectorizer.vocabulary_.items())}
        vocabulary_path.write_text(json.dumps(vocabulary, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        np.save(idf_path, np.asarray(vectorizer.idf_, dtype=np.float64), allow_pickle=False)
        artifacts = {
            "vectorizer": _artifact(vectorizer_path),
            "logistic_regression": _artifact(lr_path),
            "linear_svc": _artifact(svc_path),
            "vocabulary": _artifact(vocabulary_path),
            "idf_state": _artifact(idf_path),
        }
        manifest: dict[str, Any] = {
            "schema_version": MODEL_BUNDLE_SCHEMA,
            "status": "completed_train_only_immutable_bundle",
            "identity": identity,
            "identity_sha256": identity_sha,
            "population": {"targets": ordered_input["target_count"], "rows": ordered_input["row_count"]},
            "vectorizer_configuration": VECTORIZER_CONFIGURATION,
            "classifier_configurations": {classifier: classifier_configuration(classifier) for classifier in CLASSIFIERS},
            "training_matrix_sha256": _matrix_sha256(matrix),
            "feature_count": int(matrix.shape[1]),
            "vocabulary_sha256": scientific_hash(vocabulary),
            "idf_state_sha256": sha256_file(idf_path),
            "shared_representation_between_classifiers": True,
            "vectorizer_fit_count": 1,
            "classifier_fit_counts": {"logistic_regression": 1, "linear_svc": 1},
            "fit_provenance": provenance,
            "software_versions": software_versions(),
            "serialization": {
                "format": "joblib",
                "pickle_protocol": 5,
                "compression_level": 3,
                "compatibility_policy": "exact recorded Python/sklearn/NumPy/SciPy/joblib versions required",
            },
            "artifacts": artifacts,
            "bundle_payload_sha256": "",
        }
        manifest["bundle_payload_sha256"] = model_bundle_payload_sha256(manifest)
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        validate_model_bundle(
            staging, expected_identity=identity, load_objects=True,
            require_content_addressed=False,
        )
        for path in staging.iterdir():
            path.chmod(0o444)
        staging.chmod(0o555)
        os.rename(staging, final_dir)
        validate_model_bundle(final_dir, expected_identity=identity, require_read_only=True)
    finally:
        if staging.exists():
            staging.chmod(0o755)
            shutil.rmtree(staging)
    return final_dir


def model_bundle_payload_sha256(manifest: Mapping[str, Any]) -> str:
    payload = dict(manifest)
    payload.pop("bundle_payload_sha256", None)
    return scientific_hash(payload)


def validate_model_bundle(
    bundle_dir: Path,
    *,
    expected_identity: Mapping[str, Any] | None = None,
    load_objects: bool = False,
    require_read_only: bool = False,
    require_content_addressed: bool = True,
) -> dict[str, Any]:
    try:
        manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProductionContractError(f"missing or malformed model manifest: {bundle_dir}") from exc
    required = {
        "schema_version", "status", "identity", "identity_sha256", "population",
        "vectorizer_configuration", "classifier_configurations", "training_matrix_sha256",
        "feature_count", "vocabulary_sha256", "idf_state_sha256",
        "shared_representation_between_classifiers", "vectorizer_fit_count",
        "classifier_fit_counts", "fit_provenance", "software_versions", "serialization", "artifacts",
        "bundle_payload_sha256",
    }
    require(set(manifest) == required, "wrong model bundle manifest schema")
    require(manifest["schema_version"] == MODEL_BUNDLE_SCHEMA and manifest["status"] == "completed_train_only_immutable_bundle", "wrong model bundle status")
    require(manifest["identity_sha256"] == scientific_hash(manifest["identity"]), "model bundle identity hash mismatch")
    if require_content_addressed:
        require(bundle_dir.name == manifest["identity_sha256"], "model bundle directory is not content-addressed")
    if expected_identity is not None:
        require(manifest["identity"] == dict(expected_identity), "model bundle scientific identity mismatch")
    identity = manifest["identity"]
    topology_fields = set(phase_a_topology()[0])
    identity_tail = {
        "phase_a_topology_sha256", "training_target_population_sha256",
        "training_target_order_sha256", "training_record_order_sha256",
        "training_ordered_input_sha256", "execution_identity", "fit_split",
    }
    require(set(identity) == topology_fields | identity_tail, "wrong model bundle identity schema")
    topology = {key: identity[key] for key in topology_fields}
    require(topology in phase_a_topology(), "model bundle topology or implementation hash mismatch")
    require(identity["phase_a_topology_sha256"] == scientific_hash(topology), "Phase-A topology hash mismatch")
    for field in (
        "training_target_population_sha256", "training_target_order_sha256",
        "training_record_order_sha256", "training_ordered_input_sha256",
    ):
        require(_is_sha256(identity[field]), f"invalid model bundle identity hash: {field}")
    final = validate_final_methodology_freeze(FINAL_FREEZE_PATH)
    require(identity["final_methodology_freeze_file_sha256"] == sha256_file(FINAL_FREEZE_PATH), "model bundle final freeze file mismatch")
    require(identity["final_methodology_freeze_payload_sha256"] == final["freeze_payload_sha256"], "model bundle final freeze payload mismatch")
    require(identity["fit_split"] == "train", "model bundle is not TRAIN-only")
    require(manifest["vectorizer_configuration"] == VECTORIZER_CONFIGURATION, "model bundle vectorizer configuration mismatch")
    require(manifest["classifier_configurations"] == {classifier: classifier_configuration(classifier) for classifier in CLASSIFIERS}, "model bundle classifier configuration mismatch")
    require(manifest["shared_representation_between_classifiers"] is True and manifest["vectorizer_fit_count"] == 1, "LR/SVC do not share one representation")
    require(manifest["classifier_fit_counts"] == {"logistic_regression": 1, "linear_svc": 1}, "wrong model fit counts")
    require(manifest["bundle_payload_sha256"] == model_bundle_payload_sha256(manifest), "model bundle payload hash mismatch")
    artifacts = manifest["artifacts"]
    require(set(artifacts) == {"vectorizer", "logistic_regression", "linear_svc", "vocabulary", "idf_state"}, "wrong model artifact inventory")
    for name, record in artifacts.items():
        require(set(record) == ARTIFACT_FIELDS, f"wrong artifact record: {name}")
        path = bundle_dir / record["path"]
        require(path.is_file() and sha256_file(path) == record["sha256"] and path.stat().st_size == record["bytes"], f"model artifact hash mismatch: {name}")
    vocabulary = json.loads((bundle_dir / artifacts["vocabulary"]["path"]).read_text(encoding="utf-8"))
    require(scientific_hash(vocabulary) == manifest["vocabulary_sha256"], "vocabulary hash mismatch")
    require(artifacts["idf_state"]["sha256"] == manifest["idf_state_sha256"], "IDF state hash mismatch")
    for classifier in CLASSIFIERS:
        record = manifest["fit_provenance"][classifier]
        require(record["convergence_state"] == "valid" and record["n_iter_"], "convergence-invalid model")
        require(not any("ConvergenceWarning" in item["warning_class"] for item in record["warnings"]), "convergence-invalid model warning")
        require(max(record["n_iter_"]) < classifier_configuration(classifier)["max_iter"], "convergence-invalid model iterations")
    require(manifest["software_versions"] == software_versions(), "software version mismatch")
    require(manifest["serialization"] == {
        "format": "joblib", "pickle_protocol": 5, "compression_level": 3,
        "compatibility_policy": "exact recorded Python/sklearn/NumPy/SciPy/joblib versions required",
    }, "serialization contract mismatch")
    if require_read_only:
        require(bundle_dir.stat().st_mode & 0o222 == 0, "model bundle directory is writable")
        require(all(path.stat().st_mode & 0o222 == 0 for path in bundle_dir.iterdir()), "model bundle artifact is writable")
    if load_objects:
        vectorizer = joblib.load(bundle_dir / artifacts["vectorizer"]["path"])
        models = {classifier: joblib.load(bundle_dir / artifacts[classifier]["path"]) for classifier in CLASSIFIERS}
        require(scientific_hash({"canonical_form": "sorted_feature_index_pairs_v1", "vocabulary": sorted((term, int(index)) for term, index in vectorizer.vocabulary_.items())}) == manifest["vocabulary_sha256"], "loaded vectorizer vocabulary differs")
        require(np.array_equal(np.asarray(vectorizer.idf_), np.load(bundle_dir / artifacts["idf_state"]["path"], allow_pickle=False)), "loaded vectorizer IDF differs")
        for classifier, model in models.items():
            expected = _estimator_kwargs(classifier_configuration(classifier))
            actual = model.get_params(deep=False)
            require(all(actual.get(key) == value for key, value in expected.items()), f"loaded {classifier} configuration differs")
        return {**manifest, "loaded_vectorizer": vectorizer, "loaded_models": models}
    return manifest


def reconcile_model_bundles(bundle_dirs: Sequence[Path]) -> dict[str, Any]:
    expected = {
        (item["training_regime"], item["language"], item["source_generator"], item["heldout_generator"])
        for item in phase_a_topology()
    }
    valid: dict[tuple[Any, ...], str] = {}
    invalid: list[str] = []
    duplicates: list[str] = []
    for bundle in bundle_dirs:
        try:
            manifest = validate_model_bundle(bundle, require_read_only=True)
            identity = manifest["identity"]
            key = (identity["training_regime"], identity["language"], identity["source_generator"], identity["heldout_generator"])
            require(key in expected, "extra Phase-A model topology")
            if key in valid:
                duplicates.append(str(key))
            else:
                valid[key] = manifest["identity_sha256"]
        except Exception as exc:
            invalid.append(f"{bundle}: {exc}")
    missing = sorted(str(key) for key in expected - set(valid))
    passed = len(valid) == 160 and not missing and not duplicates and not invalid
    return {
        "schema_version": MODEL_RECONCILIATION_SCHEMA,
        "status": "PASS" if passed else "FAIL",
        "expected_shared_representation_bundles": 160,
        "completed_valid_bundles": len(valid),
        "expected_vectorizer_fits": 160,
        "expected_lr_fits": 160,
        "expected_svc_fits": 160,
        "expected_classifier_fits": 320,
        "missing_bundles": missing,
        "duplicate_bundles": sorted(duplicates),
        "invalid_bundles": sorted(invalid),
        "performance_calculated": False,
    }
