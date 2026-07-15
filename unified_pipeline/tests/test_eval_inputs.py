from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.config import ResolvedConfig
from unified_baseline.data.schema import (
    EVAL_INPUT_REVIEW_COLUMNS,
    PAIRWISE_EVAL_INPUT_COLUMNS,
    CanonicalReviewRow,
    GeneratedReviewRow,
    write_canonical_csv,
    write_integrity_flags_csv,
)
from unified_baseline.eval_inputs.control_inputs import build_pairwise_control_inputs
from unified_baseline.eval_inputs.detector_inputs import build_detector_inputs
from unified_baseline.eval_inputs.control_sampling import (
    ControlLogicalComparison,
    select_capped_control_logical_comparisons,
)
from unified_baseline.eval_inputs.matching import select_matched_rows
from unified_baseline.eval_inputs.single_judge_inputs import build_single_judge_inputs
from unified_baseline.logging_utils import configure_logging
from unified_baseline.run_context import RunContext
from unified_baseline.stage_runner import build_eval_inputs


class EvalInputMilestoneTests(unittest.TestCase):
    def test_detector_input_builder_includes_human_train_and_usable_generated_train_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="detector_smoke")
            self._write_split_fixtures(context)
            self._write_integrity_fixtures(context)

            build_detector_inputs(context)

            detector_train_rows = self._read_csv_rows(context.artifacts.detector_train)
            detector_train_ids = [row["review_id"] for row in detector_train_rows]
            self.assertEqual(detector_train_ids, ["t1", "t2", "g_train_ok"])
            self.assertTrue(all(row["label"] == "human" for row in detector_train_rows[:2]))
            self.assertTrue(all(row["label"] == "generated" for row in detector_train_rows[2:]))
            self.assertTrue(all(not row["source_human_review_id"] for row in detector_train_rows[:2]))
            self.assertTrue(all(row["source_human_review_id"] for row in detector_train_rows[2:]))
            self.assertNotIn("g_train_bad", detector_train_ids)
            self.assertEqual(tuple(detector_train_rows[0].keys()), EVAL_INPUT_REVIEW_COLUMNS)

    def test_single_judge_input_builder_includes_held_out_test_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="single_judge_smoke")
            self._write_split_fixtures(context)
            self._write_integrity_fixtures(context)

            build_single_judge_inputs(context)

            single_judge_rows = self._read_csv_rows(context.artifacts.single_judge_test)
            review_ids = [row["review_id"] for row in single_judge_rows]
            self.assertEqual(review_ids, ["u1", "u2", "u3", "g_test_ok1", "g_test_ok2"])
            self.assertTrue(all(review_id not in {"t1", "t2"} for review_id in review_ids))
            self.assertEqual(tuple(single_judge_rows[0].keys()), EVAL_INPUT_REVIEW_COLUMNS)

    def test_deterministic_matching_gives_stable_results_for_same_seed_and_anchor(self) -> None:
        anchor = self._human_row("anchor", "Anchor text", "test", sentiment="POS")
        candidates = (
            self._human_row("c3", "Same language/different domain", "test", domain="books", sentiment="POS"),
            self._human_row("c1", "Best match one", "test", sentiment="POS"),
            self._human_row("c4", "Fallback candidate", "test", language="english", sentiment="NEG"),
            self._human_row("c2", "Best match two", "test", sentiment="POS"),
        )

        first = select_matched_rows(anchor, candidates, global_seed=777, k_match=3)
        second = select_matched_rows(anchor, tuple(reversed(candidates)), global_seed=777, k_match=3)
        third = select_matched_rows(anchor, candidates, global_seed=777, k_match=3)

        self.assertEqual([row.review_id for row in first], [row.review_id for row in second])
        self.assertEqual([row.review_id for row in first], [row.review_id for row in third])
        self.assertEqual(len(first), 3)

    def test_control_builders_exclude_self_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="control_smoke")
            self._write_split_fixtures(context)
            self._write_integrity_fixtures(context)

            build_pairwise_control_inputs(context)

            real_rows = self._read_csv_rows(context.artifacts.pairwise_control_real_vs_real)
            generated_rows = self._read_csv_rows(context.artifacts.pairwise_control_generated_vs_generated)
            self.assertTrue(real_rows)
            self.assertTrue(generated_rows)
            self.assertTrue(all(row["left_review_id"] != row["right_review_id"] for row in real_rows))
            self.assertTrue(all(row["left_review_id"] != row["right_review_id"] for row in generated_rows))

    def test_control_cap_selection_is_deterministic_and_operates_on_logical_comparisons(self) -> None:
        comparisons = (
            ControlLogicalComparison(
                anchor_row=self._human_row("a1", "Anchor 1", "test", sentiment="POS"),
                counterpart_row=self._human_row("b1", "Counterpart 1", "test", sentiment="NEG"),
                k_index=0,
            ),
            ControlLogicalComparison(
                anchor_row=self._human_row("a2", "Anchor 2", "test", sentiment="NEG"),
                counterpart_row=self._human_row("b2", "Counterpart 2", "test", sentiment="POS"),
                k_index=0,
            ),
            ControlLogicalComparison(
                anchor_row=self._human_row("a3", "Anchor 3", "test", sentiment="POS"),
                counterpart_row=self._human_row("b3", "Counterpart 3", "test", sentiment="POS"),
                k_index=1,
            ),
            ControlLogicalComparison(
                anchor_row=self._human_row("a4", "Anchor 4", "test", sentiment="NEG"),
                counterpart_row=self._human_row("b4", "Counterpart 4", "test", sentiment="NEG"),
                k_index=1,
            ),
        )

        first = select_capped_control_logical_comparisons(comparisons, max_logical=2)
        second = select_capped_control_logical_comparisons(tuple(reversed(comparisons)), max_logical=2)

        first_ids = [(row.anchor_row.review_id, row.counterpart_row.review_id, row.k_index) for row in first]
        second_ids = [(row.anchor_row.review_id, row.counterpart_row.review_id, row.k_index) for row in second]

        self.assertEqual(first_ids, second_ids)
        self.assertEqual(len(first_ids), 2)

    def test_pairwise_control_cap_limits_controls_without_affecting_primary_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="eval_inputs_capped", pairwise_control_max_logical=2)
            self._write_split_fixtures(context)
            self._write_integrity_fixtures(context)

            build_eval_inputs(context)

            primary_rows = self._read_csv_rows(context.artifacts.pairwise_test_pairs)
            real_control_rows = self._read_csv_rows(context.artifacts.pairwise_control_real_vs_real)
            generated_control_rows = self._read_csv_rows(context.artifacts.pairwise_control_generated_vs_generated)

            self.assertEqual(len(primary_rows), 8)
            self.assertEqual(len({row["comparison_group_id"] for row in primary_rows}), 4)
            self.assertEqual(len(real_control_rows), 4)
            self.assertEqual(len(generated_control_rows), 4)
            self.assertEqual(len({row["comparison_group_id"] for row in real_control_rows}), 2)
            self.assertEqual(len({row["comparison_group_id"] for row in generated_control_rows}), 2)
            self.assertTrue(all(row["pair_family"] == "primary" for row in primary_rows))
            self.assertTrue(all(row["pair_family"] == "control_real_vs_real" for row in real_control_rows))
            self.assertTrue(all(row["pair_family"] == "control_generated_vs_generated" for row in generated_control_rows))

    def test_build_eval_inputs_stage_writes_all_eval_input_csvs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = self._make_context(Path(tmpdir), run_id="eval_inputs_smoke")
            self._write_split_fixtures(context)
            self._write_integrity_fixtures(context)

            build_eval_inputs(context)

            expected_paths = (
                context.artifacts.detector_train,
                context.artifacts.detector_test,
                context.artifacts.single_judge_test,
                context.artifacts.pairwise_test_pairs,
                context.artifacts.pairwise_control_real_vs_real,
                context.artifacts.pairwise_control_generated_vs_generated,
            )
            self.assertTrue(all(path.exists() for path in expected_paths))
            self.assertEqual(context.artifacts.stage_status_path("build_eval_inputs").read_text(encoding="utf-8").strip(), "complete")

            detector_train_rows = self._read_csv_rows(context.artifacts.detector_train)
            detector_test_rows = self._read_csv_rows(context.artifacts.detector_test)
            self.assertIn("g_train_ok", [row["review_id"] for row in detector_train_rows])
            self.assertNotIn("g_train_bad", [row["review_id"] for row in detector_train_rows])
            self.assertIn("g_test_ok1", [row["review_id"] for row in detector_test_rows])
            self.assertNotIn("g_test_bad", [row["review_id"] for row in detector_test_rows])

            primary_rows = self._read_csv_rows(context.artifacts.pairwise_test_pairs)
            primary_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in primary_rows:
                primary_groups[row["comparison_group_id"]].append(row)
            self.assertTrue(primary_groups)
            self.assertEqual(tuple(primary_rows[0].keys()), PAIRWISE_EVAL_INPUT_COLUMNS)
            for rows in primary_groups.values():
                self.assertEqual(len(rows), 2)
                self.assertEqual({row["swap_flag"] for row in rows}, {"true", "false"})
                self.assertEqual({row["pair_family"] for row in rows}, {"primary"})

            real_control_rows = self._read_csv_rows(context.artifacts.pairwise_control_real_vs_real)
            generated_control_rows = self._read_csv_rows(context.artifacts.pairwise_control_generated_vs_generated)
            self.assertTrue(real_control_rows)
            self.assertTrue(generated_control_rows)
            self.assertEqual(tuple(real_control_rows[0].keys()), PAIRWISE_EVAL_INPUT_COLUMNS)
            self.assertTrue(all(row["pair_family"] == "control_real_vs_real" for row in real_control_rows))
            self.assertTrue(all(row["pair_family"] == "control_generated_vs_generated" for row in generated_control_rows))

    def _make_context(
        self,
        tmp: Path,
        *,
        run_id: str,
        pairwise_control_max_logical: int | None = None,
    ) -> RunContext:
        prompt_files = {
            "gen_prompt": tmp / "gen_prompt.json",
            "single_prompt": tmp / "single_prompt.json",
            "pairwise_prompt": tmp / "pairwise_prompt.json",
        }
        for path in prompt_files.values():
            path.write_text("{}", encoding="utf-8")

        human_dataset = tmp / "human_dataset.csv"
        split_manifest = tmp / "split_manifest.json"
        human_dataset.write_text("review_id,text,language,domain,sentiment,source\n", encoding="utf-8")
        split_manifest.write_text(json.dumps({"exemplar": [], "train": [], "test": []}) + "\n", encoding="utf-8")

        config = ResolvedConfig(
            run_id=run_id,
            language="nepali",
            domain="movie_reviews",
            human_dataset=human_dataset,
            split_manifest=split_manifest,
            gen_prompt_config=prompt_files["gen_prompt"],
            single_judge_prompt_config=prompt_files["single_prompt"],
            pairwise_judge_prompt_config=prompt_files["pairwise_prompt"],
            generator_backend="mock_generator",
            judge_backend="mock_judge",
            single_judge_backend="mock_judge",
            pairwise_judge_backend="mock_judge",
            generator_temperature=0.7,
            generator_top_p=0.95,
            generator_max_new_tokens=128,
            judge_temperature=0.0,
            judge_top_p=1.0,
            judge_max_new_tokens=128,
            k_match=2,
            resume=False,
            overwrite=False,
            start_from=None,
            stop_after=None,
            skip_detector=False,
            skip_single_judge=False,
            skip_pairwise=False,
            seed=777,
            num_workers=1,
            test_retest_fraction=0.2,
            out_root=tmp / "runs",
            run_root=tmp / "runs" / run_id,
            pairwise_control_max_logical=pairwise_control_max_logical,
        )
        context = RunContext(config=config, logger=configure_logging())
        context.write_bootstrap_files("python smoke")
        return context

    def _write_split_fixtures(self, context: RunContext) -> None:
        write_canonical_csv(
            context.artifacts.exemplar_split,
            (
                self._human_row("e1", "Exemplar one", "exemplar", sentiment="POS"),
                self._human_row("e2", "Exemplar two", "exemplar", sentiment="NEG"),
            ),
        )
        write_canonical_csv(
            context.artifacts.train_split,
            (
                self._human_row("t1", "Train one", "train", sentiment="POS"),
                self._human_row("t2", "Train two", "train", sentiment="NEG"),
            ),
        )
        write_canonical_csv(
            context.artifacts.test_split,
            (
                self._human_row("u1", "Test one", "test", sentiment="POS"),
                self._human_row("u2", "Test two", "test", sentiment="NEG"),
                self._human_row("u3", "Test three", "test", sentiment="POS"),
            ),
        )
        context.write_yaml_file(
            context.artifacts.split_summary,
            {
                "status": "ok",
                "train_count": 2,
                "test_count": 3,
            },
        )

    def _write_integrity_fixtures(self, context: RunContext) -> None:
        write_integrity_flags_csv(
            context.artifacts.generated_train_flags,
            (
                self._generated_integrity_row("g_train_ok", "Generated train ok", "train", usable=True, split_label="train"),
                self._generated_integrity_row(
                    "g_train_bad",
                    "   ",
                    "train",
                    usable=False,
                    split_label="train",
                    is_blank_text=True,
                ),
            ),
        )
        write_integrity_flags_csv(
            context.artifacts.generated_test_flags,
            (
                self._generated_integrity_row("g_test_ok1", "Generated test ok one", "test", sentiment="POS", usable=True),
                self._generated_integrity_row("g_test_ok2", "Generated test ok two", "test", sentiment="NEG", usable=True),
                self._generated_integrity_row(
                    "g_test_bad",
                    "   ",
                    "test",
                    sentiment="POS",
                    usable=False,
                    is_blank_text=True,
                ),
            ),
        )
        context.write_yaml_file(
            context.artifacts.integrity_summary,
            {
                "status": "ok",
                "train_row_count": 2,
                "test_row_count": 3,
            },
        )

    def _generated_integrity_row(
        self,
        review_id: str,
        text: str,
        split: str,
        *,
        sentiment: str | None = "POS",
        usable: bool,
        split_label: str | None = None,
        is_blank_text: bool = False,
    ) -> dict[str, str]:
        generated_row = GeneratedReviewRow(
            review_id=review_id,
            source_human_review_id=f"human_{review_id}",
            text=text,
            label="generated",
            split=split,
            language="nepali",
            domain="movie_reviews",
            sentiment=sentiment,
            source="mock_generator",
            generator_backend="mock_generator",
            prompt_name="fs5_nepali_v2",
            prompt_version="nepali_movie_fs5_v2",
            generation_attempt=1,
            raw_output='{"Review": "generated", "Review_Score": 8}',
            parsed_ok=True,
            metadata_json=None,
        )
        row = generated_row.to_dict()
        row.update(
            {
                "has_required_fields": "true",
                "is_blank_text": "true" if is_blank_text else "false",
                "usable": "true" if usable else "false",
                "dup_exact_within_split": "false",
                "dup_exact_global": "false",
                "matches_exemplar_exact": "false",
                "matches_human_train_exact": "false",
                "matches_human_test_exact": "false",
                "matches_any_human_exact": "false",
                "language_check_applied": "true",
                "expected_script_present": "true",
                "unexpected_script_present": "false",
                "language_check_pass": "true",
            }
        )
        if split_label is not None:
            row["split"] = split_label
        return row

    def _human_row(
        self,
        review_id: str,
        text: str,
        split: str,
        *,
        language: str = "nepali",
        domain: str = "movie_reviews",
        sentiment: str | None = "POS",
    ) -> CanonicalReviewRow:
        return CanonicalReviewRow(
            review_id=review_id,
            text=text,
            label="human",
            split=split,
            language=language,
            domain=domain,
            sentiment=sentiment,
            source="human",
            metadata_json=None,
        )

    def _read_csv_rows(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))


if __name__ == "__main__":
    unittest.main()
