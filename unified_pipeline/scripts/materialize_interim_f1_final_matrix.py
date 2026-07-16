#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.final_selection import (  # noqa: E402
    DEFAULT_EXPECTED_MAPPING_HASH,
    FINAL_CELL_ORDER,
    FinalSelectionError,
    materialize_final_matrix,
    selection_summary_payload,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strict no-inference materialization for the interim F1 final matrix.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--parent-output-root", type=Path, default=Path("unified_pipeline/runs/interim_f1_full_matrix_v2"))
    parser.add_argument("--repair-root", type=Path, default=Path("unified_pipeline/runs/interim_f1_full_matrix_v2_repair_v1"))
    parser.add_argument("--final-root", type=Path, default=Path("unified_pipeline/runs/interim_f1_final_matrix_v1"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("unified_pipeline/configs/interim_f1/repair_v1"))
    parser.add_argument("--augmentation-spec-dir", type=Path, default=Path("unified_pipeline/configs/interim_f1/repair_v1_final_augmentation1"))
    parser.add_argument("--matrix", type=Path, default=Path("unified_pipeline/configs/interim_f1/full_matrix_v2.json"))
    parser.add_argument("--expected-mapping-hash", default=DEFAULT_EXPECTED_MAPPING_HASH)
    parser.add_argument("--dry-run", action="store_true", help="Recompute selection and hash without writing the final root.")
    parser.add_argument("--execute", action="store_true", help="Write the final root after validating the mapping hash.")
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        parser.error("--dry-run and --execute are mutually exclusive")
    if not args.dry_run and not args.execute:
        args.dry_run = True

    repo_root = args.repo_root.resolve()
    try:
        result = materialize_final_matrix(
            repo_root=repo_root,
            parent_output_root=(repo_root / args.parent_output_root).resolve(),
            repair_root=(repo_root / args.repair_root).resolve(),
            final_root=(repo_root / args.final_root).resolve(),
            manifest_dir=(repo_root / args.manifest_dir).resolve(),
            augmentation_spec_dir=(repo_root / args.augmentation_spec_dir).resolve(),
            expected_mapping_hash=args.expected_mapping_hash,
            dry_run=args.dry_run,
        )
    except FinalSelectionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    payload = selection_summary_payload(result)
    payload["mode"] = "dry_run" if args.dry_run else "materialized"
    payload["cell_order"] = list(FINAL_CELL_ORDER)
    if args.execute:
        write_final_matrix_spec(
            source_matrix=(repo_root / args.matrix).resolve(),
            final_root=(repo_root / args.final_root).resolve(),
        )
    print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


def write_final_matrix_spec(*, source_matrix: Path, final_root: Path) -> None:
    matrix = json.loads(source_matrix.read_text(encoding="utf-8"))
    matrix["matrix_id"] = "interim_f1_final_matrix_v1"
    matrix["output_root"] = str(final_root.relative_to(source_matrix.parents[3]))
    matrix["skip_single_judge"] = True
    matrix["skip_pairwise"] = True
    matrix["stop_after"] = "aggregate"
    matrix["detector_backend"] = "tfidf_lr_word_char"
    matrix.setdefault("common_cli", {})["backend_device"] = "cpu"
    for cell in matrix.get("cells") or []:
        cell["run_id"] = f"interim_f1_{cell['cell_id']}_final_matrix_v1"
    (final_root / "final_matrix_v1.json").write_text(
        json.dumps(matrix, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
