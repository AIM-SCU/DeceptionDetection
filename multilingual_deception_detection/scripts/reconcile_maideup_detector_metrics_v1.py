#!/usr/bin/env python3
"""Reconcile immutable MAIDE-UP per-group point-metric records without interpretation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from compute_maideup_detector_metrics_v1 import (
    IMPLEMENTATION,
    require_canonical_authorization,
    verify_canonical_authorities,
)
from maideup_detector_metrics_contract_v1 import (
    METRIC_OUTPUT_ROOT,
    PREDICTION_ROOT,
    enumerate_canonical_prediction_descriptors,
    metric_identity_from_prediction,
    reconcile_metric_artifacts,
    sha256_file,
    write_json_exclusive_read_only,
)


def reconcile_canonical_metrics(prediction_root: Path, metric_root: Path) -> dict[str, Any]:
    require_canonical_authorization()
    verify_canonical_authorities()
    implementation_sha = sha256_file(IMPLEMENTATION)
    descriptors = enumerate_canonical_prediction_descriptors(prediction_root)
    expected = [metric_identity_from_prediction(item, implementation_sha, _canonical_n_rows(item)) for item in descriptors]
    inventory: dict[str, Path] = {}; duplicates: list[str] = []; malformed: list[str] = []
    for path in sorted(metric_root.glob("*/*/*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8")); digest = str(payload["metric_identity_sha256"])
            if digest in inventory:
                duplicates.append(digest)
            else:
                inventory[digest] = path
        except Exception as exc:
            malformed.append(f"{path}: {exc}")
    return reconcile_metric_artifacts(expected, inventory, duplicates, malformed)


def _canonical_n_rows(descriptor: dict[str, Any]) -> int:
    """Read only row_count, stopping before the prediction row array."""
    path = descriptor["path"]
    with path.open("r", encoding="utf-8") as stream:
        prefix = ""
        marker = '"rows"'
        while marker not in prefix:
            char = stream.read(1)
            if char == "":
                raise RuntimeError(f"missing rows field: {path}")
            prefix += char
    head = prefix.rsplit(marker, 1)[0]
    import re
    matches = re.findall(r'"row_count"\s*:\s*([0-9]+)', head)
    if len(matches) != 1:
        raise RuntimeError(f"missing or ambiguous row_count: {path}")
    return int(matches[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    parser.add_argument("--metric-root", type=Path, default=METRIC_OUTPUT_ROOT)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = reconcile_canonical_metrics(args.prediction_root, args.metric_root)
    if args.output is not None:
        write_json_exclusive_read_only(args.output, result)
    print(json.dumps({
        "status": result["status"],
        "expected_metric_records": result["expected_metric_records"],
        "completed_valid_metric_records": result["completed_valid_metric_records"],
    }, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
