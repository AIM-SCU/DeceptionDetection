from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
for path in (SRC_DIR, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_tfidf_detector_sanity_checks as sanity
from unified_baseline.data.schema import EvalInputReviewRow, write_eval_input_review_csv
from unified_baseline.detector.metrics import compute_detector_metrics
from unified_baseline.detector.trainer import load_detector_examples


def test_cli_input_validation(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"

    with pytest.raises(sanity.SanityCheckError, match="run-root does not exist"):
        sanity.run_sanity_checks(args(tmp_path / "missing", output_dir))

    missing_inputs = tmp_path / "missing_inputs"
    missing_inputs.mkdir()
    with pytest.raises(sanity.SanityCheckError, match="missing detector train CSV"):
        sanity.run_sanity_checks(args(missing_inputs, output_dir))

    run_root = write_run_fixture(tmp_path / "run")
    with pytest.raises(sanity.SanityCheckError, match="invalid condition"):
        sanity.run_sanity_checks(args(run_root, tmp_path / "invalid", conditions="random,nope"))

    with pytest.raises(sanity.SanityCheckError, match="unique integers"):
        sanity.run_sanity_checks(args(run_root, tmp_path / "dupes", seeds="1,1"))

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "existing.txt").write_text("already here\n", encoding="utf-8")
    with pytest.raises(sanity.SanityCheckError, match="exists and is nonempty"):
        sanity.run_sanity_checks(args(run_root, nonempty))

    with pytest.raises(sanity.SanityCheckError, match="inside the source run root"):
        sanity.run_sanity_checks(args(run_root, run_root / "analysis"))


def test_path_safety_rejects_equal_descendant_ancestor_and_symlinks(tmp_path: Path) -> None:
    source = tmp_path / "source"
    run_root = source / "run"
    run_root.mkdir(parents=True)
    safe_output = tmp_path / "analysis" / "run_sanity"

    with pytest.raises(sanity.SanityCheckError, match="source run root"):
        sanity.validate_output_dir(run_root=run_root.resolve(), output_dir=run_root.resolve(), overwrite=False)
    with pytest.raises(sanity.SanityCheckError, match="inside the source run root"):
        sanity.validate_output_dir(
            run_root=run_root.resolve(),
            output_dir=(run_root / "analysis").resolve(),
            overwrite=False,
        )
    with pytest.raises(sanity.SanityCheckError, match="ancestor of the source run root"):
        sanity.validate_output_dir(run_root=run_root.resolve(), output_dir=source.resolve(), overwrite=False)

    sanity.validate_output_dir(run_root=run_root.resolve(), output_dir=safe_output.resolve(), overwrite=False)

    try:
        symlink_to_source = tmp_path / "symlink_to_source"
        symlink_inside_run = tmp_path / "symlink_inside_run"
        (run_root / "inside").mkdir()
        symlink_to_source.symlink_to(source, target_is_directory=True)
        symlink_inside_run.symlink_to(run_root / "inside", target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks are not supported in this environment: {exc}")

    with pytest.raises(sanity.SanityCheckError, match="ancestor of the source run root"):
        sanity.validate_output_dir(
            run_root=run_root.resolve(),
            output_dir=symlink_to_source.resolve(),
            overwrite=False,
        )
    with pytest.raises(sanity.SanityCheckError, match="inside the source run root"):
        sanity.validate_output_dir(
            run_root=run_root.resolve(),
            output_dir=symlink_inside_run.resolve(),
            overwrite=False,
        )


def test_overwrite_replaces_only_safe_output_directory(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run")
    source_sentinel = run_root / "source_sentinel.txt"
    source_sentinel.write_text("source must stay\n", encoding="utf-8")
    output_parent = tmp_path / "analysis"
    output_parent.mkdir()
    parent_sentinel = output_parent / "parent_sentinel.txt"
    parent_sentinel.write_text("parent must stay\n", encoding="utf-8")
    output_dir = output_parent / "out"
    output_dir.mkdir()
    output_sentinel = output_dir / "old_partial.txt"
    output_sentinel.write_text("remove me\n", encoding="utf-8")

    with pytest.raises(sanity.SanityCheckError, match="exists and is nonempty"):
        sanity.run_sanity_checks(args(run_root, output_dir, conditions="random"))

    sanity.run_sanity_checks(args(run_root, output_dir, conditions="random", overwrite=True))

    assert not output_sentinel.exists()
    assert (output_dir / "run_metadata.json").exists()
    assert source_sentinel.read_text(encoding="utf-8") == "source must stay\n"
    assert parent_sentinel.read_text(encoding="utf-8") == "parent must stay\n"


def test_frozen_test_guarantees_and_prediction_order(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run")
    output_dir = tmp_path / "out"
    sanity.run_sanity_checks(args(run_root, output_dir, seeds="1", small_per_class=2))

    test_rows = read_csv(run_root / "eval_inputs" / "detector_test.csv")
    expected_ids = [row["review_id"] for row in test_rows]
    expected_labels = [row["label"] for row in test_rows]
    for prediction_path in sorted((output_dir / "predictions").glob("*.csv")):
        rows = read_csv(prediction_path)
        assert [row["review_id"] for row in rows] == expected_ids
        assert [row["label"] for row in rows] == expected_labels

    metrics = read_csv(output_dir / "per_seed_metrics.csv")
    assert {row["test_review_id_hash"] for row in metrics} == {
        sanity.hash_ordered_values(expected_ids)
    }
    assert {row["test_label_hash"] for row in metrics} == {
        sanity.hash_ordered_values([0, 0, 0, 1, 1, 1])
    }
    assert {row["test_human_count"] for row in metrics} == {"3"}
    assert {row["test_generated_count"] for row in metrics} == {"3"}
    assert {row["test_human_proportion"] for row in metrics} == {"0.5"}
    assert {row["test_generated_proportion"] for row in metrics} == {"0.5"}
    assert {row["test_is_exactly_balanced"] for row in metrics} == {"true"}
    assert {row["allow_unbalanced_test"] for row in metrics} == {"false"}


def test_unbalanced_test_fails_without_flag_before_output_creation(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run", test_human_count=4, test_generated_count=3)
    output_dir = tmp_path / "out"

    with pytest.raises(
        sanity.SanityCheckError,
        match=r"exactly balanced.*--allow-unbalanced-test.*human=4, generated=3",
    ):
        sanity.run_sanity_checks(args(run_root, output_dir, conditions="random"))

    assert not output_dir.exists()


def test_unbalanced_test_fails_without_flag_before_overwrite_clears_output(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run", test_human_count=4, test_generated_count=3)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    sentinel = output_dir / "keep.txt"
    sentinel.write_text("do not clear\n", encoding="utf-8")

    with pytest.raises(sanity.SanityCheckError, match="human=4, generated=3"):
        sanity.run_sanity_checks(args(run_root, output_dir, conditions="random", overwrite=True))

    assert sentinel.read_text(encoding="utf-8") == "do not clear\n"
    assert not (output_dir / "run_metadata.json").exists()


def test_unbalanced_test_succeeds_with_flag_and_preserves_frozen_rows(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run", test_human_count=4, test_generated_count=3)
    output_dir = tmp_path / "out"
    sanity.run_sanity_checks(
        args(run_root, output_dir, seeds="1", conditions="random,shuffled,small20,full", allow_unbalanced_test=True)
    )

    test_rows = read_csv(run_root / "eval_inputs" / "detector_test.csv")
    expected_ids = [row["review_id"] for row in test_rows]
    expected_labels = [row["label"] for row in test_rows]
    prediction_paths = sorted((output_dir / "predictions").glob("*.csv"))
    assert {path.name for path in prediction_paths} == {
        "random_seed_1.csv",
        "shuffled_seed_1.csv",
        "small20_seed_1.csv",
        "full_seed_1.csv",
    }
    for prediction_path in prediction_paths:
        rows = read_csv(prediction_path)
        assert [row["review_id"] for row in rows] == expected_ids
        assert [row["label"] for row in rows] == expected_labels
        assert len(rows) == 7

    per_seed = read_csv(output_dir / "per_seed_metrics.csv")
    assert len(per_seed) == 4
    assert {row["status"] for row in per_seed} == {"success"}
    assert {row["test_row_count"] for row in per_seed} == {"7"}
    assert {row["test_human_count"] for row in per_seed} == {"4"}
    assert {row["test_generated_count"] for row in per_seed} == {"3"}
    assert {row["test_human_proportion"] for row in per_seed} == {str(4 / 7)}
    assert {row["test_generated_proportion"] for row in per_seed} == {str(3 / 7)}
    assert {row["test_is_exactly_balanced"] for row in per_seed} == {"false"}
    assert {row["allow_unbalanced_test"] for row in per_seed} == {"true"}


def test_one_class_test_fails_even_with_allow_unbalanced(tmp_path: Path) -> None:
    all_human = write_run_fixture(tmp_path / "all_human", test_human_count=4, test_generated_count=0)
    with pytest.raises(sanity.SanityCheckError, match="detector_test.csv must contain both human and generated"):
        sanity.run_sanity_checks(args(all_human, tmp_path / "out_human", allow_unbalanced_test=True))
    assert not (tmp_path / "out_human").exists()

    all_generated = write_run_fixture(tmp_path / "all_generated", test_human_count=0, test_generated_count=4)
    with pytest.raises(sanity.SanityCheckError, match="detector_test.csv must contain both human and generated"):
        sanity.run_sanity_checks(args(all_generated, tmp_path / "out_generated", allow_unbalanced_test=True))
    assert not (tmp_path / "out_generated").exists()


def test_random_condition_is_unfitted_deterministic_and_probability_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root = write_run_fixture(tmp_path / "run")

    def fail_fit(*_args, **_kwargs):
        raise AssertionError("random condition should not fit")

    monkeypatch.setattr(sanity, "evaluate_trained", fail_fit)
    sanity.run_sanity_checks(args(run_root, tmp_path / "out1", conditions="random", seeds="7"))
    sanity.run_sanity_checks(args(run_root, tmp_path / "out2", conditions="random", seeds="7"))
    sanity.run_sanity_checks(args(run_root, tmp_path / "out3", conditions="random", seeds="8"))

    rows1 = read_csv(tmp_path / "out1" / "predictions" / "random_seed_7.csv")
    rows2 = read_csv(tmp_path / "out2" / "predictions" / "random_seed_7.csv")
    rows3 = read_csv(tmp_path / "out3" / "predictions" / "random_seed_8.csv")
    assert [row["prob_generated"] for row in rows1] == [row["prob_generated"] for row in rows2]
    assert [row["prob_generated"] for row in rows1] != [row["prob_generated"] for row in rows3]
    for row in rows1:
        prob_generated = float(row["prob_generated"])
        prob_human = float(row["prob_human"])
        assert 0.0 <= prob_generated <= 1.0
        assert 0.0 <= prob_human <= 1.0
        assert prob_generated + prob_human == pytest.approx(1.0)
    assert read_csv(tmp_path / "out1" / "per_seed_metrics.csv")[0]["train_label_hash"] == ""


def test_shuffled_condition_preserves_rows_counts_and_test_labels(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run")
    output_dir = tmp_path / "out"
    sanity.run_sanity_checks(args(run_root, output_dir, conditions="shuffled", seeds="2"))

    per_seed = read_csv(output_dir / "per_seed_metrics.csv")[0]
    assert per_seed["status"] == "success"
    assert per_seed["shuffled_label_assignment_changed"] == "true"
    assert json.loads(per_seed["label_counts_before"]) == {"generated": 8, "human": 8}
    assert json.loads(per_seed["label_counts_after"]) == {"generated": 8, "human": 8}

    train_examples = load_detector_examples(run_root / "eval_inputs" / "detector_train.csv", expected_split="train")
    assert per_seed["train_review_id_hash"] == sanity.hash_ordered_values(
        example.review_id for example in train_examples
    )
    assert per_seed["train_text_hash"] == sanity.hash_ordered_values(example.text for example in train_examples)
    predictions = read_csv(output_dir / "predictions" / "shuffled_seed_2.csv")
    assert [row["label"] for row in predictions] == ["human", "human", "human", "generated", "generated", "generated"]

    second_output = tmp_path / "out2"
    sanity.run_sanity_checks(args(run_root, second_output, conditions="shuffled", seeds="2"))
    assert read_csv(output_dir / "per_seed_metrics.csv")[0]["shuffled_train_label_hash"] == read_csv(
        second_output / "per_seed_metrics.csv"
    )[0]["shuffled_train_label_hash"]


def test_small20_condition_sampling_is_balanced_disjoint_and_deterministic(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run")
    sanity.run_sanity_checks(args(run_root, tmp_path / "out1", conditions="small20", seeds="4,5", small_per_class=2))
    sanity.run_sanity_checks(args(run_root, tmp_path / "out2", conditions="small20", seeds="4", small_per_class=2))

    seed4 = read_csv(tmp_path / "out1" / "selected_training_rows" / "small20_seed_4.csv")
    seed5 = read_csv(tmp_path / "out1" / "selected_training_rows" / "small20_seed_5.csv")
    seed4_again = read_csv(tmp_path / "out2" / "selected_training_rows" / "small20_seed_4.csv")
    test_ids = {row["review_id"] for row in read_csv(run_root / "eval_inputs" / "detector_test.csv")}
    assert seed4 == seed4_again
    assert [row["label"] for row in seed4].count("human") == 2
    assert [row["label"] for row in seed4].count("generated") == 2
    assert len({row["review_id"] for row in seed4}) == 4
    assert not ({row["review_id"] for row in seed4} & test_ids)
    assert {row["review_id"] for row in seed4} != {row["review_id"] for row in seed5}


def test_full_condition_uses_every_training_row_and_true_labels(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run")
    output_dir = tmp_path / "out"
    sanity.run_sanity_checks(args(run_root, output_dir, conditions="full", seeds="9"))

    per_seed = read_csv(output_dir / "per_seed_metrics.csv")[0]
    assert per_seed["status"] == "success"
    assert per_seed["train_row_count"] == "16"
    assert per_seed["train_human_count"] == "8"
    assert per_seed["train_generated_count"] == "8"
    assert (output_dir / "predictions" / "full_seed_9.csv").exists()


def test_metrics_output_summary_metadata_and_failed_seed_rows(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run")
    output_dir = tmp_path / "out"
    sanity.run_sanity_checks(args(run_root, output_dir, conditions="full,small20", seeds="1,2", small_per_class=1))

    per_seed = read_csv(output_dir / "per_seed_metrics.csv")
    full_rows = [row for row in per_seed if row["condition"] == "full"]
    failed_rows = [row for row in per_seed if row["status"] == "failed"]
    assert len(full_rows) == 2
    assert len(failed_rows) == 2
    assert {row["condition"] for row in failed_rows} == {"small20"}
    assert all(row["error_type"] for row in failed_rows)
    assert all(row["selected_training_file"] for row in failed_rows)

    prediction_rows = read_csv(output_dir / full_rows[0]["prediction_file"])
    recomputed = recompute_prediction_metrics(prediction_rows)
    assert float(full_rows[0]["accuracy"]) == pytest.approx(recomputed["accuracy"])
    assert float(full_rows[0]["generated_f1"]) == pytest.approx(recomputed["f1"])
    assert float(full_rows[0]["balanced_accuracy"]) == pytest.approx(recomputed["balanced_accuracy"])
    assert float(full_rows[0]["macro_f1"]) == pytest.approx(recomputed["macro_f1"])
    assert float(full_rows[0]["auroc"]) == pytest.approx(recomputed["auroc"])
    assert float(full_rows[0]["predicted_generated_rate"]) == pytest.approx(recomputed["predicted_generated_rate"])
    assert int(full_rows[0]["true_positive"]) == recomputed["true_positive"]
    assert int(full_rows[0]["false_positive"]) == recomputed["false_positive"]
    assert int(full_rows[0]["true_negative"]) == recomputed["true_negative"]
    assert int(full_rows[0]["false_negative"]) == recomputed["false_negative"]

    summary = {row["condition"]: row for row in read_csv(output_dir / "summary.csv")}
    assert summary["full"]["requested"] == "2"
    assert summary["full"]["successful"] == "2"
    assert summary["small20"]["failed"] == "2"
    full_accuracy_mean = sum(float(row["accuracy"]) for row in full_rows) / 2.0
    assert float(summary["full"]["accuracy_mean"]) == pytest.approx(full_accuracy_mean)

    metadata = json.loads((output_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["train_csv_sha256"]
    assert metadata["test_csv_sha256"]
    assert metadata["ordered_test_review_id_sha256"]
    assert metadata["ordered_test_label_sha256"]
    assert metadata["allow_unbalanced_test"] is False
    assert metadata["test_is_exactly_balanced"] is True
    assert metadata["test_human_count"] == 3
    assert metadata["test_generated_count"] == 3
    assert metadata["test_human_proportion"] == 0.5
    assert metadata["test_generated_proportion"] == 0.5
    assert metadata["test_balance_difference"] == 0
    assert metadata["configuration_provenance"]["tfidf_min_df"] == "run_configuration"
    assert metadata["detector_configuration"]["positive_label"] == "generated"
    created_at = datetime.fromisoformat(metadata["created_at_utc"])
    assert created_at.tzinfo is not None
    assert created_at.utcoffset() == timezone.utc.utcoffset(created_at)
    assert metadata["created_at_utc"].endswith("+00:00")


def test_train_test_review_id_overlap_fails_before_outputs(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run", overlap_review_id=True)
    output_dir = tmp_path / "out"

    with pytest.raises(sanity.SanityCheckError, match="overlap detected: count=1; preview=test_human_0"):
        sanity.run_sanity_checks(args(run_root, output_dir, conditions="random"))

    assert not output_dir.exists()


def test_production_python_310_help_imports_script() -> None:
    production_python = Path(
        os.environ.get("DECEPTIONDETECT_PRODUCTION_PYTHON", sys.executable)
    )
    if not production_python.exists():
        pytest.skip(f"production Python is unavailable: {production_python}")

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            str(production_python),
            str(SCRIPTS_DIR / "run_tfidf_detector_sanity_checks.py"),
            "--help",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert "Run standalone TF-IDF detector sanity checks" in result.stdout
    assert "--allow-unbalanced-test" in result.stdout


def test_unbalanced_metadata_summary_and_metric_reconstruction(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run", test_human_count=4, test_generated_count=3)
    output_dir = tmp_path / "out"
    sanity.run_sanity_checks(args(run_root, output_dir, conditions="full", seeds="3", allow_unbalanced_test=True))

    metadata = json.loads((output_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["allow_unbalanced_test"] is True
    assert metadata["test_is_exactly_balanced"] is False
    assert metadata["test_human_count"] == 4
    assert metadata["test_generated_count"] == 3
    assert metadata["test_human_proportion"] == pytest.approx(4 / 7)
    assert metadata["test_generated_proportion"] == pytest.approx(3 / 7)
    assert metadata["test_balance_difference"] == 1

    per_seed = read_csv(output_dir / "per_seed_metrics.csv")[0]
    assert per_seed["test_human_count"] == "4"
    assert per_seed["test_generated_count"] == "3"
    assert per_seed["test_is_exactly_balanced"] == "false"
    assert per_seed["allow_unbalanced_test"] == "true"

    summary = read_csv(output_dir / "summary.csv")[0]
    assert summary["test_row_count"] == "7"
    assert summary["test_human_count"] == "4"
    assert summary["test_generated_count"] == "3"
    assert summary["test_human_proportion"] == str(4 / 7)
    assert summary["test_generated_proportion"] == str(3 / 7)
    assert summary["test_is_exactly_balanced"] == "false"
    assert summary["allow_unbalanced_test"] == "true"

    prediction_rows = read_csv(output_dir / "predictions" / "full_seed_3.csv")
    recomputed = recompute_prediction_metrics(prediction_rows)
    assert float(per_seed["accuracy"]) == pytest.approx(recomputed["accuracy"])
    assert float(per_seed["balanced_accuracy"]) == pytest.approx(recomputed["balanced_accuracy"])
    assert float(per_seed["generated_precision"]) == pytest.approx(recomputed["precision"])
    assert float(per_seed["generated_recall"]) == pytest.approx(recomputed["recall"])
    assert float(per_seed["generated_f1"]) == pytest.approx(recomputed["f1"])
    assert float(per_seed["macro_f1"]) == pytest.approx(recomputed["macro_f1"])
    assert float(per_seed["auroc"]) == pytest.approx(recomputed["auroc"])
    assert float(per_seed["predicted_generated_rate"]) == pytest.approx(recomputed["predicted_generated_rate"])
    assert int(per_seed["true_positive"]) == recomputed["true_positive"]
    assert int(per_seed["false_positive"]) == recomputed["false_positive"]
    assert int(per_seed["true_negative"]) == recomputed["true_negative"]
    assert int(per_seed["false_negative"]) == recomputed["false_negative"]
    assert all(row["label"] == "generated" for row in prediction_rows if row["label_id"] == "1")
    assert all(row["label"] == "human" for row in prediction_rows if row["label_id"] == "0")
    assert len({row["prob_generated"] for row in prediction_rows}) > 1


def test_vocabulary_isolation_for_trained_conditions(tmp_path: Path) -> None:
    run_root = write_run_fixture(tmp_path / "run")
    train_examples = load_detector_examples(run_root / "eval_inputs" / "detector_train.csv", expected_split="train")
    test_examples = load_detector_examples(run_root / "eval_inputs" / "detector_test.csv", expected_split="test")
    settings = sanity.load_detector_settings(None, run_root)

    result = sanity.evaluate_trained(
        train_examples,
        [example.label_id for example in train_examples],
        test_examples,
        settings,
        seed=3,
    )

    assert result.vocabulary is not None
    assert "testonlytoken" not in result.vocabulary


def args(
    run_root: Path,
    output_dir: Path,
    *,
    seeds: str = "1",
    small_per_class: int = 2,
    conditions: str = "random,shuffled,small20,full",
    overwrite: bool = False,
    allow_unbalanced_test: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        run_root=run_root,
        output_dir=output_dir,
        seeds=seeds,
        small_per_class=small_per_class,
        overwrite=overwrite,
        config=None,
        conditions=conditions,
        allow_unbalanced_test=allow_unbalanced_test,
    )


def write_run_fixture(
    run_root: Path,
    *,
    overlap_review_id: bool = False,
    test_human_count: int = 3,
    test_generated_count: int = 3,
) -> Path:
    eval_inputs = run_root / "eval_inputs"
    eval_inputs.mkdir(parents=True)
    human_train_rows = [
        row(f"train_human_{index}", f"human calm staff warm lobby htoken{index}", "human", "train")
        for index in range(8)
    ]
    if overlap_review_id:
        human_train_rows = [
            row(f"train_human_{index}", f"human calm staff warm lobby htoken{index}", "human", "train")
            for index in range(7)
        ] + [row("test_human_0", "human overlap source row", "human", "train")]

    write_eval_input_review_csv(
        eval_inputs / "detector_train.csv",
        human_train_rows
        + [
            row(
                f"train_generated_{index}",
                f"generated synthetic template phrase gtoken{index}",
                "generated",
                "train",
            )
            for index in range(8)
        ],
    )
    write_eval_input_review_csv(
        eval_inputs / "detector_test.csv",
        [
            row(
                f"test_human_{index}",
                f"human quiet stay testonlytoken htest{index}",
                "human",
                "test",
            )
            for index in range(test_human_count)
        ]
        + [
            row(
                f"test_generated_{index}",
                f"generated patterned review testonlytoken gtest{index}",
                "generated",
                "test",
            )
            for index in range(test_generated_count)
        ],
    )
    config_dir = run_root / "config"
    config_dir.mkdir()
    (config_dir / "resolved_config.yaml").write_text(
        "\n".join(
            [
                "tfidf_analyzer: word",
                "tfidf_ngram_min: 1",
                "tfidf_ngram_max: 2",
                "tfidf_min_df: 2",
                "tfidf_max_df: 1.0",
                "tfidf_max_features: 50000",
                "tfidf_lowercase: true",
                "tfidf_sublinear_tf: true",
                "tfidf_lr_c: 1.0",
                "tfidf_lr_max_iter: 1000",
                "tfidf_lr_class_weight: none",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return run_root


def row(review_id: str, text: str, label: str, split: str) -> EvalInputReviewRow:
    return EvalInputReviewRow(
        review_id=review_id,
        text=text,
        label=label,
        split=split,
        language="english",
        domain="hotel_reviews",
        sentiment="POS",
        source="human" if label == "human" else "qwen3",
        metadata_json=None,
        source_human_review_id=None if label == "human" else "anchor_1",
        generator_backend=None if label == "human" else "qwen3",
        prompt_name=None if label == "human" else "prompt",
        prompt_version=None if label == "human" else "v1",
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def recompute_prediction_metrics(rows: list[dict[str, str]]) -> dict[str, float | int]:
    true_label_ids = [int(row["label_id"]) for row in rows]
    pred_label_ids = [int(row["pred_label_id"]) for row in rows]
    prob_generated = [float(row["prob_generated"]) for row in rows]
    metrics = compute_detector_metrics(true_label_ids, pred_label_ids, prob_generated)
    tp = int(metrics["true_positive"])
    fp = int(metrics["false_positive"])
    tn = int(metrics["true_negative"])
    fn = int(metrics["false_negative"])
    generated_recall = float(metrics["recall"])
    human_precision = tn / (tn + fn) if tn + fn else 0.0
    human_recall = tn / (tn + fp) if tn + fp else 0.0
    human_f1 = 2.0 * human_precision * human_recall / (human_precision + human_recall) if human_precision + human_recall else 0.0
    metrics["balanced_accuracy"] = (generated_recall + human_recall) / 2.0
    metrics["macro_f1"] = (float(metrics["f1"]) + human_f1) / 2.0
    metrics["predicted_generated_rate"] = sum(1 for value in pred_label_ids if value == 1) / len(pred_label_ids)
    return metrics
