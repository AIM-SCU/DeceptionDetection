from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import sys

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.artifacts import ArtifactPaths
from unified_baseline.data.schema import CanonicalReviewRow, GeneratedReviewRow, write_canonical_csv, write_generated_csv
from unified_baseline.final_selection import (
    Candidate,
    CellInventory,
    FinalSelectionError,
    candidate_sort_key,
    dedupe_candidates,
    improve_length_until_pass,
    mandatory_valid_attempt,
    materialize_final_matrix,
    parent_candidate,
    resolve_integrity_conflicts,
    verify_selected_cell,
)


class FinalSelectionTests(unittest.TestCase):
    def test_candidate_eligibility_excludes_mandatory_invalid_only(self) -> None:
        base = {
            "parsed_ok": True,
            "parsed_text": "valid text",
            "language_check_pass": True,
            "rejection_reasons": ["outside_original_allowed_word_interval"],
        }
        self.assertTrue(mandatory_valid_attempt(base))
        for update in (
            {"parsed_ok": False},
            {"parsed_text": "  "},
            {"language_check_pass": False},
            {"rejection_reasons": ["wrapper_invalid"]},
        ):
            attempt = dict(base)
            attempt.update(update)
            self.assertFalse(mandatory_valid_attempt(attempt))

    def test_objective_order_prefers_current_then_interval_then_earlier_attempt(self) -> None:
        row = self._generated("g1", "one two three")
        current = self._candidate(row, "accepted", current=True, in_interval=True, attempt=5)
        earlier = self._candidate(row, "repair_attempt", current=False, in_interval=True, attempt=1)
        closest = self._candidate(row, "repair_attempt", current=True, in_interval=False, interval_distance=1, attempt=1)
        self.assertEqual(sorted([earlier, current], key=candidate_sort_key)[0], current)
        self.assertEqual(sorted([closest, earlier], key=candidate_sort_key)[0], closest)

    def test_dedup_and_integrity_resolution_avoid_normalized_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            inventory = self._inventory(Path(tmpdir), train_words=(3, 3), test_words=(3,))
            key1 = ("train", "g0")
            key2 = ("train", "g1")
            dup = self._candidate(inventory.parent_by_key[key1], "accepted", text="same text", current=True)
            inventory.candidates[key1] = [dup]
            inventory.candidates[key2] = dedupe_candidates(
                [
                    self._candidate(inventory.parent_by_key[key2], "accepted", text="same text", current=True),
                    self._candidate(inventory.parent_by_key[key2], "repair_attempt", text="different text", current=False),
                ]
            )
            selected = {
                inventory.cell_id: {
                    key1: dup,
                    key2: inventory.candidates[key2][0],
                    ("test", "g0"): parent_candidate(inventory.cell_id, ("test", "g0"), inventory.parent_by_key[("test", "g0")]),
                }
            }
            resolve_integrity_conflicts(selected, {inventory.cell_id: inventory})
            self.assertEqual(selected[inventory.cell_id][key2].row.text, "different text")

    def test_length_improvement_reaches_literal_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            inventory = self._inventory(Path(tmpdir), train_words=(8, 8, 8, 8), test_words=(12, 12))
            selected = {}
            for key, row in inventory.parent_by_key.items():
                selected[key] = parent_candidate(inventory.cell_id, key, row)
            for key in [("train", "g0"), ("train", "g1")]:
                inventory.target_ids.add(key)
                selected[key] = self._candidate(
                    inventory.parent_by_key[key],
                    "accepted",
                    text=self._words(f"short_{key[1]}", 8),
                    current=True,
                )
                inventory.candidates[key] = [
                    selected[key],
                    self._candidate(
                        inventory.parent_by_key[key],
                        "repair_attempt",
                        text=self._words(f"long_{key[1]}", 12),
                        current=False,
                    ),
                ]
            self.assertEqual(verify_selected_cell(inventory, selected)["length_gate"], "caution")
            improved = improve_length_until_pass(inventory, selected)
            self.assertEqual(verify_selected_cell(inventory, improved)["length_gate"], "pass")

    def test_materializer_rejects_preexisting_output_root_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            final_root = root / "final"
            final_root.mkdir()
            with self.assertRaises(FinalSelectionError):
                materialize_final_matrix(
                    repo_root=root,
                    parent_output_root=root / "parents",
                    repair_root=root / "repair",
                    final_root=final_root,
                    manifest_dir=root / "manifests",
                    augmentation_spec_dir=root / "aug",
                    expected_mapping_hash="x",
                    dry_run=False,
                )

    def _inventory(self, tmp: Path, *, train_words: tuple[int, ...], test_words: tuple[int, ...]) -> CellInventory:
        parent = tmp / "parent"
        final = tmp / "final" / "run_final"
        artifacts = ArtifactPaths(parent)
        artifacts.generation_dir.mkdir(parents=True)
        rows = {
            "train": [self._generated(f"g{i}", self._words(f"train_g{i}", words), split="train") for i, words in enumerate(train_words)],
            "test": [self._generated(f"g{i}", self._words(f"test_g{i}", words), split="test") for i, words in enumerate(test_words)],
        }
        write_generated_csv(artifacts.generated_train_clean, rows["train"])
        write_generated_csv(artifacts.generated_test_clean, rows["test"])
        write_canonical_csv(artifacts.train_split, [self._human(f"h{i}", self._words("human", 10), "train") for i in range(len(train_words))])
        write_canonical_csv(artifacts.test_split, [self._human(f"t{i}", self._words("human", 12), "test") for i in range(len(test_words))])
        write_canonical_csv(artifacts.exemplar_split, [])
        return CellInventory(
            cell_id="cell",
            parent_run_id="parent",
            final_run_id="final",
            parent_run_root=parent,
            repair_run_root=tmp / "repair",
            final_run_root=final,
            parent_rows=rows,
            parent_by_key={(split, row.review_id): row for split, split_rows in rows.items() for row in split_rows},
            target_ids=set(),
            candidates={},
        )

    def _candidate(
        self,
        row: GeneratedReviewRow,
        kind: str,
        *,
        text: str | None = None,
        current: bool,
        in_interval: bool = True,
        interval_distance: int = 0,
        attempt: int = 1,
    ) -> Candidate:
        selected_text = text or row.text
        selected_row = GeneratedReviewRow(
            review_id=row.review_id,
            source_human_review_id=row.source_human_review_id,
            text=selected_text,
            label=row.label,
            split=row.split,
            language=row.language,
            domain=row.domain,
            sentiment=row.sentiment,
            source=row.source,
            generator_backend=row.generator_backend,
            prompt_name=row.prompt_name,
            prompt_version=row.prompt_version,
            generation_attempt=attempt,
            raw_output=selected_text,
            parsed_ok=True,
            metadata_json=row.metadata_json,
        )
        return Candidate(
            cell_id="cell",
            split=row.split,
            review_id=row.review_id,
            kind=kind,
            row=selected_row,
            current=current,
            in_interval=in_interval,
            interval_distance=interval_distance,
            target_distance=0,
            repair_round=1,
            attempt_number=attempt,
            seed=attempt,
            lineage=f"{kind}:{row.review_id}:{attempt}",
        )

    def _generated(self, review_id: str, text: str, *, split: str = "train") -> GeneratedReviewRow:
        return GeneratedReviewRow(
            review_id=review_id,
            source_human_review_id=f"h_{review_id}",
            text=text,
            label="generated",
            split=split,
            language="english",
            domain="hotel",
            sentiment="positive",
            source="fixture",
            generator_backend="fake",
            prompt_name="prompt",
            prompt_version="v1",
            generation_attempt=1,
            raw_output=text,
            parsed_ok=True,
            metadata_json='{"length_match_final_status":"repair_in_range"}',
        )

    def _human(self, review_id: str, text: str, split: str) -> CanonicalReviewRow:
        return CanonicalReviewRow(review_id, text, "human", split, "english", "hotel", "positive", "fixture", "{}")

    def _words(self, prefix: str, count: int) -> str:
        return " ".join(f"{prefix}{index}" for index in range(count))


if __name__ == "__main__":
    unittest.main()
