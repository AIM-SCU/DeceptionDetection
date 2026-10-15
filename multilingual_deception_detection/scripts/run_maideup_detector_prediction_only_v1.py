#!/usr/bin/env python3
"""Pure inference adapter for MAIDE-UP row-level prediction artifacts.

Canonical data loading, frozen model loading, and Slurm orchestration remain a
separate integration step. This executable surface performs inference only and
delegates serialization to the prediction-only contract.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from maideup_detector_prediction_only_contract_v1 import build_prediction_payload


def infer_prediction_group(
    fitted_model: Any,
    transformed_test_matrix: Any,
    identity: Mapping[str, Any],
    examples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    classifier = identity["classifier"]
    if classifier == "logistic_regression":
        classes = [int(value) for value in fitted_model.classes_]
        if classes != [0, 1]:
            raise RuntimeError("frozen LR class ordering must be [0, 1]")
        values = np.asarray(fitted_model.predict_proba(transformed_test_matrix), dtype=float)
        if values.ndim != 2 or values.shape != (len(examples), 2):
            raise RuntimeError("wrong LR probability output shape")
        scores = values[:, 1].tolist()
        return build_prediction_payload(identity, examples, scores, classes)
    if classifier == "linear_svc":
        scores = np.asarray(fitted_model.decision_function(transformed_test_matrix), dtype=float)
        if scores.ndim != 1 or scores.shape[0] != len(examples):
            raise RuntimeError("wrong LinearSVC decision output shape")
        return build_prediction_payload(identity, examples, scores.tolist())
    raise RuntimeError(f"unsupported frozen classifier: {classifier}")
