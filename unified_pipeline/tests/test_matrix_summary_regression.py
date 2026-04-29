from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.matrix_summary_invoker import maybe_emit_matrix_summary


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
RULES_CONFIG = REPO_ROOT / "configs" / "matrix_summary_rules.json"

MATRIX_ROOTS = {
    "english": REPO_ROOT / "runs" / "english_baseline_matrix",
    "nepali": REPO_ROOT / "runs" / "nepali_baseline_matrix",
    "nepali_zs": REPO_ROOT / "runs" / "nepali_zs_baseline_matrix",
}

EXPECTED_OUTPUTS = (
    "full_run_inventory.csv",
    "judged_scoreboard.csv",
    "condition_summary.csv",
    "executive_summary.md",
)


@dataclass(frozen=True, slots=True)
class MatrixSummaryBundle:
    output_dir: Path
    full_rows: list[dict[str, str]]
    judged_rows: list[dict[str, str]]
    condition_rows: dict[str, dict[str, str]]
    executive_summary: str


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_condition_rows(path: Path) -> dict[str, dict[str, str]]:
    return {row["condition_group"]: row for row in _read_csv_rows(path)}


def _warning_flags(row: dict[str, str]) -> set[str]:
    return {flag for flag in row.get("warning_flags", "").split(";") if flag}


def _run_python_script(script_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script_path), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _run_build_matrix_summary(output_dir: Path) -> subprocess.CompletedProcess[str]:
    args = []
    for root in MATRIX_ROOTS.values():
        args.extend(["--matrix-root", str(root)])
    args.extend(
        [
            "--output-dir",
            str(output_dir),
            "--rules-config",
            str(RULES_CONFIG),
        ]
    )
    return _run_python_script(SCRIPTS_DIR / "build_matrix_summary.py", *args)


class MatrixSummaryRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tempdir = tempfile.TemporaryDirectory()
        output_dir = Path(cls._tempdir.name)
        result = _run_build_matrix_summary(output_dir)
        if result.returncode != 0:
            raise AssertionError(
                "build_matrix_summary.py failed\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )

        cls.bundle = MatrixSummaryBundle(
            output_dir=output_dir,
            full_rows=_read_csv_rows(output_dir / "full_run_inventory.csv"),
            judged_rows=_read_csv_rows(output_dir / "judged_scoreboard.csv"),
            condition_rows=_read_condition_rows(output_dir / "condition_summary.csv"),
            executive_summary=(output_dir / "executive_summary.md").read_text(encoding="utf-8"),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tempdir.cleanup()

    def test_reducer_writes_expected_outputs_and_counts(self) -> None:
        for filename in EXPECTED_OUTPUTS:
            self.assertTrue((self.bundle.output_dir / filename).is_file())

        self.assertEqual(len(self.bundle.full_rows), 36)
        self.assertEqual(len(self.bundle.judged_rows), 27)

        full_prep_rows = [row for row in self.bundle.full_rows if row["result_type"] == "prep_only"]
        full_judged_rows = [row for row in self.bundle.full_rows if row["result_type"] == "judged"]
        scoreboard_run_ids = {row["run_id"] for row in self.bundle.judged_rows}
        full_judged_run_ids = {row["run_id"] for row in full_judged_rows}

        self.assertEqual(len(full_prep_rows), 9)
        self.assertEqual(len(full_judged_rows), 27)
        self.assertSetEqual(scoreboard_run_ids, full_judged_run_ids)
        self.assertTrue({row["run_id"] for row in full_prep_rows}.isdisjoint(scoreboard_run_ids))
        self.assertIn("detector_tfidf_word_f1", self.bundle.full_rows[0])
        self.assertIn("detector_tfidf_char_f1", self.bundle.full_rows[0])
        self.assertIn("detector_length_only_f1", self.bundle.full_rows[0])
        self.assertIn("detector_xlmr_f1", self.bundle.full_rows[0])
        self.assertIn("sanity_status", self.bundle.full_rows[0])
        self.assertIn("# Matrix Summary V1", self.bundle.executive_summary)
        self.assertIn("36 concrete run roots", self.bundle.executive_summary)

    def test_condition_usability_and_warning_flags_regression(self) -> None:
        expected_conditions = {
            "english": {
                "overall_condition_usability": "usable",
                "main_warning": "",
                "usable_run_count": "9",
                "caution_run_count": "0",
                "unusable_run_count": "0",
            },
            "nepali": {
                "overall_condition_usability": "caution",
                "main_warning": "high_duplication",
                "usable_run_count": "0",
                "caution_run_count": "9",
                "unusable_run_count": "0",
            },
            "nepali_zs": {
                "overall_condition_usability": "unusable",
                "main_warning": "catastrophic_duplication",
                "usable_run_count": "0",
                "caution_run_count": "0",
                "unusable_run_count": "9",
            },
        }

        self.assertSetEqual(set(self.bundle.condition_rows), set(expected_conditions))

        for condition_group, expected in expected_conditions.items():
            row = self.bundle.condition_rows[condition_group]
            self.assertEqual(row["discovered_run_count"], "12")
            self.assertEqual(row["judged_run_count"], "9")
            for field, value in expected.items():
                self.assertEqual(row[field], value)

        english_rows = [row for row in self.bundle.judged_rows if row["condition_group"] == "english"]
        nepali_rows = [row for row in self.bundle.judged_rows if row["condition_group"] == "nepali"]
        nepali_zs_rows = [row for row in self.bundle.judged_rows if row["condition_group"] == "nepali_zs"]

        self.assertTrue(english_rows)
        self.assertTrue(all(row["scientific_usability"] == "usable" for row in english_rows))
        self.assertTrue(nepali_rows)
        self.assertTrue(all(row["scientific_usability"] == "caution" for row in nepali_rows))
        self.assertTrue(nepali_zs_rows)
        self.assertTrue(all(row["scientific_usability"] == "unusable" for row in nepali_zs_rows))
        self.assertTrue(any("high_duplication" in _warning_flags(row) for row in nepali_rows))
        self.assertTrue(any("catastrophic_duplication" in _warning_flags(row) for row in nepali_zs_rows))
        self.assertTrue(any("single_judge_midpoint_collapse" in _warning_flags(row) for row in self.bundle.judged_rows))

    def test_maybe_emit_matrix_summary_respects_skip_and_strict(self) -> None:
        matrix_root = MATRIX_ROOTS["english"]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            success_dir = tmp_path / "success"
            success_rc = maybe_emit_matrix_summary(
                matrix_root=matrix_root,
                output_dir=success_dir,
                rules_config=RULES_CONFIG,
                skip_matrix_summary=False,
                strict_matrix_summary=False,
                dry_run=False,
            )
            self.assertEqual(success_rc, 0)
            for filename in EXPECTED_OUTPUTS:
                self.assertTrue((success_dir / filename).is_file())

            skip_dir = tmp_path / "skip"
            skip_rc = maybe_emit_matrix_summary(
                matrix_root=matrix_root,
                output_dir=skip_dir,
                rules_config=RULES_CONFIG,
                skip_matrix_summary=True,
                strict_matrix_summary=False,
                dry_run=False,
            )
            self.assertEqual(skip_rc, 0)
            self.assertFalse(skip_dir.exists())

            strict_dir = tmp_path / "strict"
            strict_rc = maybe_emit_matrix_summary(
                matrix_root=matrix_root,
                output_dir=strict_dir,
                rules_config=RULES_CONFIG,
                skip_matrix_summary=False,
                strict_matrix_summary=True,
                dry_run=False,
            )
            self.assertEqual(strict_rc, 0)
            for filename in EXPECTED_OUTPUTS:
                self.assertTrue((strict_dir / filename).is_file())

    def test_runner_cli_accepts_matrix_summary_flags_in_dry_run(self) -> None:
        runner_scripts = (
            "run_english_baseline_matrix.py",
            "run_nepali_baseline_matrix.py",
            "run_nepali_zs_baseline_matrix.py",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for script_name in runner_scripts:
                with self.subTest(script_name=script_name):
                    script_path = SCRIPTS_DIR / script_name
                    out_root = tmp_path / f"{script_path.stem}_out"
                    summary_output = tmp_path / f"{script_path.stem}_summary"

                    result = _run_python_script(
                        script_path,
                        "--dry_run",
                        "--skip-matrix-summary",
                        "--matrix-summary-output-dir",
                        str(summary_output),
                        "--matrix-summary-rules-config",
                        str(RULES_CONFIG),
                        "--strict-matrix-summary",
                        "--generators",
                        "qwen3",
                        "--judges",
                        "qwen3",
                        "--out_root",
                        str(out_root),
                    )

                    self.assertEqual(
                        result.returncode,
                        0,
                        msg=(
                            f"{script_name} failed\n"
                            f"stdout:\n{result.stdout}\n"
                            f"stderr:\n{result.stderr}"
                        ),
                    )
                    self.assertIn("Matrix summary emission disabled (--skip-matrix-summary).", result.stdout)
                    self.assertIn("Matrix run completed successfully for 2 commands.", result.stdout)


if __name__ == "__main__":
    unittest.main()
