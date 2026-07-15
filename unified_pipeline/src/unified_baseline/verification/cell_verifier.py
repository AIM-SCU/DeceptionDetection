from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..artifacts import ArtifactPaths


REQUIRED_STAGE_STATUSES: tuple[tuple[str, str], ...] = (
    ("load_and_split", "complete"),
    ("generate", "complete"),
    ("integrity", "complete"),
    ("sanity", "complete"),
    ("build_eval_inputs", "complete"),
    ("detector", "complete"),
    ("single_judge", "skipped"),
    ("pairwise", "skipped"),
    ("aggregate", "complete"),
)

PROVENANCE_KEYS: tuple[str, ...] = (
    "git",
    "cli",
    "environment",
    "packages",
    "cuda",
    "model",
    "decoding",
    "random_seeds",
    "retry_policy",
    "input_split_contract",
)


@dataclass(slots=True)
class VerificationReport:
    run_root: str
    cell_id: str
    ok: bool = True
    checks: list[dict[str, Any]] = field(default_factory=list)

    def add(self, name: str, ok: bool, **details: Any) -> None:
        self.checks.append({"name": name, "ok": ok, **details})
        if not ok:
            self.ok = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "run_root": self.run_root,
            "cell_id": self.cell_id,
            "ok": self.ok,
            "checks": self.checks,
        }


def verify_cell(
    *,
    run_root: Path,
    matrix_spec_path: Path,
    cell_id: str | None = None,
    json_report_path: Path | None = None,
    text_report_path: Path | None = None,
) -> VerificationReport:
    matrix = _load_json(matrix_spec_path)
    cell = _find_cell(matrix, run_root=run_root, cell_id=cell_id)
    expected = cell["expected_counts"]
    artifacts = ArtifactPaths(run_root)
    report = VerificationReport(run_root=str(run_root), cell_id=str(cell["cell_id"]))

    _check_stage_statuses(report, artifacts)
    split_rows = _check_splits(report, artifacts, expected)
    _check_generated(report, artifacts, expected)
    detector_rows = _check_eval_inputs(report, artifacts, expected)
    _check_detector_single_alignment(report, artifacts, detector_rows)
    _check_pairwise(report, artifacts, expected)
    _check_detector_outputs(report, artifacts, detector_rows, expected)
    _check_provenance(report, artifacts, cell)
    _check_split_overlap(report, split_rows)

    if json_report_path is not None:
        json_report_path.parent.mkdir(parents=True, exist_ok=True)
        json_report_path.write_text(
            json.dumps(report.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if text_report_path is not None:
        text_report_path.parent.mkdir(parents=True, exist_ok=True)
        text_report_path.write_text(_format_text_report(report), encoding="utf-8")
    return report


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def _find_cell(matrix: dict[str, Any], *, run_root: Path, cell_id: str | None) -> dict[str, Any]:
    cells = matrix.get("cells")
    if not isinstance(cells, list):
        raise ValueError("matrix spec must contain a cells list")
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        if cell_id is not None and cell.get("cell_id") == cell_id:
            return cell
        if cell_id is None and cell.get("run_id") == run_root.name:
            return cell
    lookup = cell_id or run_root.name
    raise ValueError(f"cell not found in matrix spec: {lookup}")


def _check_stage_statuses(report: VerificationReport, artifacts: ArtifactPaths) -> None:
    for stage_name, expected_status in REQUIRED_STAGE_STATUSES:
        path = artifacts.stage_status_path(stage_name)
        actual = path.read_text(encoding="utf-8").strip() if path.exists() else None
        report.add(
            f"stage_status:{stage_name}",
            actual == expected_status,
            expected=expected_status,
            actual=actual,
            path=str(path),
        )


def _check_splits(
    report: VerificationReport,
    artifacts: ArtifactPaths,
    expected: dict[str, Any],
) -> dict[str, list[dict[str, str]]]:
    split_rows = {
        "train": _read_csv(artifacts.train_split),
        "test": _read_csv(artifacts.test_split),
        "exemplar": _read_csv(artifacts.exemplar_split),
    }
    for split_name, rows in split_rows.items():
        expected_count = int(expected[f"human_{split_name}"])
        ids = _ids(rows)
        report.add(
            f"split_count:{split_name}",
            len(rows) == expected_count,
            expected=expected_count,
            actual=len(rows),
        )
        report.add(
            f"split_unique:{split_name}",
            len(ids) == len(set(ids)),
            duplicate_count=len(ids) - len(set(ids)),
        )
    return split_rows


def _check_split_overlap(report: VerificationReport, split_rows: dict[str, list[dict[str, str]]]) -> None:
    id_sets = {split: set(_ids(rows)) for split, rows in split_rows.items()}
    for left, right in (("train", "test"), ("train", "exemplar"), ("test", "exemplar")):
        overlap = sorted(id_sets[left] & id_sets[right])
        report.add(f"split_overlap:{left}:{right}", not overlap, overlap_count=len(overlap))


def _check_generated(report: VerificationReport, artifacts: ArtifactPaths, expected: dict[str, Any]) -> None:
    generated_train = _read_csv(artifacts.generated_train_clean)
    generated_test = _read_csv(artifacts.generated_test_clean)
    report.add(
        "generated_train_count",
        len(generated_train) == int(expected["generated_train"]),
        expected=expected["generated_train"],
        actual=len(generated_train),
    )
    report.add(
        "generated_test_count",
        len(generated_test) == int(expected["generated_test"]),
        expected=expected["generated_test"],
        actual=len(generated_test),
    )
    for name, rows in (("train", generated_train), ("test", generated_test)):
        ids = _ids(rows)
        blanks = [row.get("review_id", "") for row in rows if not row.get("text", "").strip()]
        report.add(f"generated_unique:{name}", len(ids) == len(set(ids)), duplicate_count=len(ids) - len(set(ids)))
        report.add(f"generated_no_blank:{name}", not blanks, blank_count=len(blanks))

    for split_name, path in (
        ("train", artifacts.generated_train_flags),
        ("test", artifacts.generated_test_flags),
    ):
        rows = _read_csv(path)
        unusable = [row for row in rows if not _as_bool(row.get("usable"))]
        detector_excluded = [row for row in rows if row.get("detector_exclusion_reason", "").strip()]
        report.add(f"integrity_usable:{split_name}", not unusable, unusable_count=len(unusable))
        report.add(
            f"detector_exclusions:{split_name}",
            not detector_excluded,
            excluded_count=len(detector_excluded),
        )


def _check_eval_inputs(
    report: VerificationReport,
    artifacts: ArtifactPaths,
    expected: dict[str, Any],
) -> list[dict[str, str]]:
    detector_train = _read_csv(artifacts.detector_train)
    detector_test = _read_csv(artifacts.detector_test)
    single = _read_csv(artifacts.single_judge_test)
    report.add(
        "detector_train_count",
        len(detector_train) == int(expected["detector_train"]),
        expected=expected["detector_train"],
        actual=len(detector_train),
    )
    report.add(
        "detector_test_count",
        len(detector_test) == int(expected["detector_test"]),
        expected=expected["detector_test"],
        actual=len(detector_test),
    )
    report.add(
        "single_input_count",
        len(single) == int(expected["single_input"]),
        expected=expected["single_input"],
        actual=len(single),
    )
    return detector_test


def _check_detector_single_alignment(
    report: VerificationReport,
    artifacts: ArtifactPaths,
    detector_rows: list[dict[str, str]],
) -> None:
    single_rows = _read_csv(artifacts.single_judge_test)
    detector_by_id = {row["review_id"]: row for row in detector_rows}
    single_by_id = {row["review_id"]: row for row in single_rows}
    detector_ids = set(detector_by_id)
    single_ids = set(single_by_id)
    report.add(
        "detector_single_id_equality",
        detector_ids == single_ids,
        detector_only_count=len(detector_ids - single_ids),
        single_only_count=len(single_ids - detector_ids),
    )
    disagreements = [
        review_id
        for review_id in detector_ids & single_ids
        if detector_by_id[review_id].get("label") != single_by_id[review_id].get("label")
    ]
    report.add("detector_single_label_agreement", not disagreements, disagreement_count=len(disagreements))


def _check_pairwise(report: VerificationReport, artifacts: ArtifactPaths, expected: dict[str, Any]) -> None:
    rows = _read_csv(artifacts.pairwise_test_pairs)
    primary = [row for row in rows if row.get("pair_family") == "primary"]
    generated_ids = {row.get("generated_review_id", "") for row in primary}
    groups: dict[str, list[dict[str, str]]] = {}
    for row in primary:
        groups.setdefault(row.get("comparison_group_id", ""), []).append(row)
    malformed_groups = [
        group_id for group_id, group_rows in groups.items()
        if len(group_rows) != 2 or {row.get("swap_flag") for row in group_rows} != {"false", "true"}
    ]
    report.add(
        "pairwise_generated_clusters",
        len(generated_ids) == int(expected["pairwise_primary_generated_clusters"]),
        expected=expected["pairwise_primary_generated_clusters"],
        actual=len(generated_ids),
    )
    report.add(
        "pairwise_logical_comparisons",
        len(groups) == int(expected["pairwise_primary_logical_comparisons"]),
        expected=expected["pairwise_primary_logical_comparisons"],
        actual=len(groups),
    )
    report.add(
        "pairwise_swapped_rows",
        len(primary) == int(expected["pairwise_swapped_physical_rows"]),
        expected=expected["pairwise_swapped_physical_rows"],
        actual=len(primary),
    )
    report.add("pairwise_swap_completeness", not malformed_groups, malformed_group_count=len(malformed_groups))


def _check_detector_outputs(
    report: VerificationReport,
    artifacts: ArtifactPaths,
    detector_rows: list[dict[str, str]],
    expected: dict[str, Any],
) -> None:
    detector_ids = {row["review_id"] for row in detector_rows}
    detector_labels = {row["review_id"]: row.get("label") for row in detector_rows}
    for backend in ("tfidf_lr_word", "tfidf_lr_char"):
        pred_path = artifacts.detector_dir / backend / "predictions.csv"
        metrics_path = artifacts.detector_dir / backend / "metrics.yaml"
        rows = _read_csv(pred_path)
        pred_ids = {row.get("review_id", "") for row in rows}
        missing_columns = [
            column for column in ("label", "pred_label", "prob_generated", "prob_human")
            if rows and column not in rows[0]
        ]
        label_disagreements = [
            row.get("review_id", "")
            for row in rows
            if detector_labels.get(row.get("review_id", "")) != row.get("label")
        ]
        report.add(
            f"detector_predictions:{backend}",
            len(rows) == int(expected["detector_test"]) and pred_ids == detector_ids and not missing_columns,
            expected=expected["detector_test"],
            actual=len(rows),
            id_mismatch_count=len(detector_ids ^ pred_ids),
            missing_columns=missing_columns,
        )
        report.add(f"detector_label_lineage:{backend}", not label_disagreements, disagreement_count=len(label_disagreements))
        report.add(f"detector_metrics:{backend}", metrics_path.exists(), path=str(metrics_path))


def _check_provenance(report: VerificationReport, artifacts: ArtifactPaths, cell: dict[str, Any]) -> None:
    if not artifacts.provenance.exists():
        report.add("provenance_exists", False, path=str(artifacts.provenance))
        return
    provenance = _load_json(artifacts.provenance)
    missing = [key for key in PROVENANCE_KEYS if key not in provenance]
    run = provenance.get("run") if isinstance(provenance.get("run"), dict) else {}
    report.add("provenance_required_fields", not missing, missing=missing)
    report.add(
        "provenance_cell_identity",
        run.get("run_id") == cell.get("run_id") and run.get("generator_backend") == cell.get("generator_backend"),
        expected_run_id=cell.get("run_id"),
        actual_run_id=run.get("run_id"),
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _ids(rows: list[dict[str, str]]) -> list[str]:
    return [row.get("review_id", "") for row in rows]


def _as_bool(value: str | None) -> bool:
    return str(value).strip().casefold() in {"1", "true", "yes"}


def _format_text_report(report: VerificationReport) -> str:
    lines = [
        f"cell_id: {report.cell_id}",
        f"run_root: {report.run_root}",
        f"ok: {str(report.ok).lower()}",
        "checks:",
    ]
    for check in report.checks:
        status = "PASS" if check["ok"] else "FAIL"
        lines.append(f"- {status} {check['name']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify one interim F1 matrix cell without loading models.")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--matrix-spec", type=Path, required=True)
    parser.add_argument("--cell-id")
    parser.add_argument("--json-report", type=Path)
    parser.add_argument("--text-report", type=Path)
    args = parser.parse_args(argv)
    report = verify_cell(
        run_root=args.run_root,
        matrix_spec_path=args.matrix_spec,
        cell_id=args.cell_id,
        json_report_path=args.json_report,
        text_report_path=args.text_report,
    )
    print(_format_text_report(report), end="")
    return 0 if report.ok else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
