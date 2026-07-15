from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.config import ResolvedConfig
from unified_baseline.data.dataset_loader import load_human_dataset
from unified_baseline.data.schema import CANONICAL_COLUMNS, write_canonical_csv
from unified_baseline.data.split_loader import assign_splits, load_split_manifest
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext
from unified_baseline.stage_runner import load_and_split


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _write_human_csv(path: Path) -> None:
    _write_text(
        path,
        "\n".join(
            [
                "review_id,text,language,domain,sentiment,source",
                "r1,Great film,nepali,movie_reviews,POS,human",
                "r2,Good pacing,nepali,movie_reviews,POS,human",
                "r3,Too long,nepali,movie_reviews,NEG,human",
                "r4,Acting was good,nepali,movie_reviews,POS,human",
                "r5,Not convincing,nepali,movie_reviews,NEG,human",
            ]
        )
        + "\n",
    )


def _write_manifest(path: Path, *, exemplar: list[str], train: list[str], test: list[str]) -> None:
    _write_text(
        path,
        json.dumps({"exemplar": exemplar, "train": train, "test": test}, indent=2, ensure_ascii=False) + "\n",
    )


def _read_summary(path: Path) -> dict[str, object]:
    raw = path.read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise AssertionError("summary file could not be parsed as JSON and PyYAML is unavailable") from exc

        loaded = yaml.safe_load(raw)
        assert isinstance(loaded, dict)
        return loaded


def test_split_overlap_is_rejected(tmp_path: Path) -> None:
    human_csv = tmp_path / "human.csv"
    manifest_json = tmp_path / "splits.json"
    _write_human_csv(human_csv)
    _write_manifest(manifest_json, exemplar=["r1", "r2"], train=["r2", "r3"], test=["r4", "r5"])

    dataset = load_human_dataset(human_csv, language="nepali", domain="movie_reviews")
    with pytest.raises(ValueError, match="overlapping review IDs"):
        load_split_manifest(manifest_json, valid_review_ids=dataset.review_ids)


def test_missing_review_ids_are_rejected(tmp_path: Path) -> None:
    human_csv = tmp_path / "human.csv"
    manifest_json = tmp_path / "splits.json"
    _write_human_csv(human_csv)
    _write_manifest(manifest_json, exemplar=["r1"], train=["r2"], test=["r999"])

    dataset = load_human_dataset(human_csv, language="nepali", domain="movie_reviews")
    with pytest.raises(ValueError, match="missing from the human dataset"):
        load_split_manifest(manifest_json, valid_review_ids=dataset.review_ids)


def test_normalized_split_csvs_use_canonical_columns(tmp_path: Path) -> None:
    human_csv = tmp_path / "human.csv"
    manifest_json = tmp_path / "splits.json"
    out_csv = tmp_path / "train.csv"
    _write_human_csv(human_csv)
    _write_manifest(manifest_json, exemplar=["r1"], train=["r2", "r3"], test=["r4", "r5"])

    dataset = load_human_dataset(human_csv, language="nepali", domain="movie_reviews")
    manifest = load_split_manifest(manifest_json, valid_review_ids=dataset.review_ids)
    assignment = assign_splits(dataset.rows, manifest)

    write_canonical_csv(out_csv, assignment.train)

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == CANONICAL_COLUMNS
        rows = list(reader)
    assert [row["split"] for row in rows] == ["train", "train"]
    assert [row["label"] for row in rows] == ["human", "human"]


def test_load_and_split_stage_writes_split_exports_and_summary(tmp_path: Path) -> None:
    human_csv = tmp_path / "human.csv"
    manifest_json = tmp_path / "splits.json"
    _write_human_csv(human_csv)
    _write_manifest(manifest_json, exemplar=["r1"], train=["r2", "r3"], test=["r4", "r5"])

    run_root = tmp_path / "runs" / "smoke"
    config = ResolvedConfig(
        run_id="smoke",
        language="nepali",
        domain="movie_reviews",
        human_dataset=human_csv,
        split_manifest=manifest_json,
        gen_prompt_config=tmp_path / "gen.json",
        single_judge_prompt_config=tmp_path / "single.json",
        pairwise_judge_prompt_config=tmp_path / "pairwise.json",
        generator_backend="backend-a",
        judge_backend="backend-b",
        single_judge_backend="backend-b",
        pairwise_judge_backend="backend-b",
        generator_temperature=0.7,
        generator_top_p=0.95,
        generator_max_new_tokens=128,
        judge_temperature=0.0,
        judge_top_p=1.0,
        judge_max_new_tokens=128,
        k_match=3,
        resume=False,
        overwrite=False,
        start_from=None,
        stop_after=None,
        skip_detector=False,
        skip_single_judge=False,
        skip_pairwise=False,
        seed=12345,
        num_workers=1,
        test_retest_fraction=0.2,
        out_root=tmp_path / "runs",
        run_root=run_root,
    )
    logger = configure_logging()
    context = RunContext(config=config, logger=logger)
    context.write_bootstrap_files("python smoke")
    load_and_split(context)

    assert context.artifacts.exemplar_split.exists()
    assert context.artifacts.train_split.exists()
    assert context.artifacts.test_split.exists()
    assert context.artifacts.split_summary.exists()
    assert context.artifacts.stage_status_path("load_and_split").read_text(encoding="utf-8").strip() == "complete"

    summary = _read_summary(context.artifacts.split_summary)
    assert summary["exemplar_count"] == 1
    assert summary["train_count"] == 2
    assert summary["test_count"] == 2
