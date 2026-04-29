#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "unified_baseline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.artifacts import ArtifactPaths
from unified_baseline.data.schema import load_canonical_rows, load_generated_integrity_rows
from unified_baseline.integrity.detector_gate import (
    evaluate_detector_gate,
    gate_input_rows_from_integrity_rows,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only audit of detector input leakage/collapse validity for one or more run roots.",
    )
    parser.add_argument(
        "--run-root",
        action="append",
        required=True,
        type=Path,
        help="Run root or matrix root. Matrix roots are searched recursively for config/resolved_config.yaml.",
    )
    parser.add_argument(
        "--fail-on-invalid",
        action="store_true",
        help="Exit with status 1 if any discovered run is detector-invalid.",
    )
    args = parser.parse_args(argv)

    run_roots = _discover_run_roots(args.run_root)
    if not run_roots:
        print("No run roots found.", file=sys.stderr)
        return 1

    invalid_count = 0
    print(
        "\t".join(
            (
                "status",
                "run_root",
                "language",
                "generator",
                "unique_test",
                "total_test",
                "unique_test_ratio",
                "train_test_overlap",
                "human_leakage",
                "exemplar_leakage",
                "excluded_train",
                "excluded_test",
                "reasons",
            )
        )
    )
    for run_root in run_roots:
        try:
            report = _evaluate_run_root(run_root)
        except Exception as exc:  # pragma: no cover - CLI reporting path
            print(f"ERROR\t{run_root}\t{exc}", file=sys.stderr)
            continue

        status = str(report.get("detector_validity_status", "invalid"))
        if status == "invalid":
            invalid_count += 1
        print(
            "\t".join(
                (
                    "FAIL" if status == "invalid" else status.upper(),
                    str(run_root),
                    str(report.get("language") or ""),
                    str(report.get("generator_backend") or ""),
                    str(report.get("unique_generated_test_count")),
                    str(report.get("total_generated_test_rows")),
                    f"{float(report.get('unique_generated_test_ratio') or 0.0):.4f}",
                    str(report.get("generated_train_test_overlap_count")),
                    str(report.get("generated_vs_human_exact_leakage_count")),
                    str(report.get("generated_vs_exemplar_exact_leakage_count")),
                    str(report.get("excluded_from_detector_train_count")),
                    str(report.get("excluded_from_detector_test_count")),
                    ",".join(str(reason) for reason in report.get("detector_validity_reasons", ())),
                )
            )
        )

    if args.fail_on_invalid and invalid_count:
        return 1
    return 0


def _discover_run_roots(paths: list[Path]) -> tuple[Path, ...]:
    run_roots: set[Path] = set()
    for path in paths:
        candidate = path.resolve()
        if (candidate / "config" / "resolved_config.yaml").exists():
            run_roots.add(candidate)
            continue
        for config_path in candidate.rglob("config/resolved_config.yaml"):
            run_roots.add(config_path.parents[1])
    return tuple(sorted(run_roots, key=str))


def _evaluate_run_root(run_root: Path) -> dict[str, Any]:
    artifacts = ArtifactPaths(run_root)
    config = _load_config(artifacts.resolved_config)
    exemplar_rows = load_canonical_rows(artifacts.exemplar_split, expected_split="exemplar", expected_label="human")
    human_train_rows = load_canonical_rows(artifacts.train_split, expected_split="train", expected_label="human")
    human_test_rows = load_canonical_rows(artifacts.test_split, expected_split="test", expected_label="human")
    generated_train_rows = load_generated_integrity_rows(artifacts.generated_train_flags)
    generated_test_rows = load_generated_integrity_rows(artifacts.generated_test_flags)
    result = evaluate_detector_gate(
        train_rows=gate_input_rows_from_integrity_rows(generated_train_rows),
        test_rows=gate_input_rows_from_integrity_rows(generated_test_rows),
        exemplar_rows=exemplar_rows,
        human_train_rows=human_train_rows,
        human_test_rows=human_test_rows,
        run_id=str(config.get("run_id") or run_root.name),
        run_root=run_root,
        language=str(config.get("language") or ""),
        generator_backend=str(config.get("generator_backend") or ""),
    )
    return result.report


def _load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        return {}
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
