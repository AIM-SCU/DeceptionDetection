from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_maideup_few_shot_production_v1 as legacy  # noqa: E402
import run_maideup_few_shot_production_v1_2 as repaired  # noqa: E402


CASES = (
    ("fsprod_0001", "FS_BINARY", "SEEN_CROSS", 1),
    ("fsprod_0047", "FS_CONFIDENCE", "LOGO_NONSELF", 2),
    ("fsprod_0035", "FS_CONFIDENCE", "SEEN_CROSS", 4),
    ("fsprod_0000", "FS_BINARY", "LOGO_NONSELF", 8),
)


class FakeAdapter:
    def unload(self) -> None:
        return None


class FakeCuda:
    @staticmethod
    def get_device_name(_index: int) -> str:
        return "TEST_GPU"


class FakeTorch:
    cuda = FakeCuda()


def shard_and_calls(shard_id: str) -> tuple[dict, list[dict]]:
    shard = repaired.load_shard_manifest(shard_id)
    calls = legacy.hydrate_calls(shard, legacy.load_ledger_segment(shard))
    return shard, calls[: shard["recommended_batch_size"]]


def amended_executor(adapter, torch, model, group, batch_size, job_id, state, batch_index):
    rows = repaired.fixture_executor(adapter, torch, model, group, batch_size, job_id, state, batch_index)
    for row in rows:
        row["schema_version"] = repaired.FINAL_SCHEMA
    return rows


def old_schema_executor(adapter, torch, model, group, batch_size, job_id, state, batch_index):
    rows = amended_executor(adapter, torch, model, group, batch_size, job_id, state, batch_index)
    for row in rows:
        row["schema_version"] = "maideup_few_shot_production_attempt_v1"
    return rows


class ProductionFinalWriteRegressionTest(unittest.TestCase):
    def test_missing_condition_pair_id_is_accepted_but_never_emitted(self):
        shard, calls = shard_and_calls("fsprod_0001")
        self.assertNotIn("condition_pair_id", calls[0])
        normalized = repaired.normalize_call(calls[0])
        self.assertNotIn("condition_pair_id", normalized)
        state = {calls[0]["request_id"]: ("run", 1)}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "attempts.jsonl"
            rows = repaired.execute_finalize_persist(
                adapter=None, torch=None, model={"backend_id": shard["judge_backend"]},
                group=calls, batch_size=1, job_id="NO_PAIR_FIELD", state=state,
                batch_index=0, attempts_path=path, shard_id=shard["shard_id"],
                namespace="test/no-pair", executor=old_schema_executor,
            )
            self.assertNotIn("condition_pair_id", rows[0])

    def test_old_schema_executor_is_repaired_at_serialized_boundary(self):
        shard, calls = shard_and_calls("fsprod_0001")
        state = {calls[0]["request_id"]: ("run", 1)}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "attempts.jsonl"
            repaired.execute_finalize_persist(
                adapter=None, torch=None, model={"backend_id": shard["judge_backend"]},
                group=calls, batch_size=1, job_id="OLD_SCHEMA", state=state,
                batch_index=0, attempts_path=path, shard_id=shard["shard_id"],
                namespace="test/old-schema", executor=old_schema_executor,
            )
            reopened = json.loads(path.read_text())
            self.assertEqual(reopened["schema_version"], repaired.FINAL_SCHEMA)

    def test_legacy_delegated_shard_path_overwrites_amended_schema_on_disk(self):
        shard, calls = shard_and_calls("fsprod_0001")
        test_shard = dict(shard)
        test_shard["request_count"] = len(calls)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            env = {
                "SLURM_JOB_ID": "LEGACY_REGRESSION",
                "CUDA_VISIBLE_DEVICES": "0",
                "RESOURCE_PROFILE": shard["resource_profile"],
            }
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(legacy, "load_shard_manifest", return_value=test_shard),
                patch.object(legacy, "verify_core", return_value=None),
                patch.object(legacy, "validate_fingerprint", return_value=None),
                patch.object(legacy, "load_ledger_segment", return_value=[]),
                patch.object(legacy, "hydrate_calls", return_value=calls),
                patch.object(legacy, "load_adapter", return_value=(FakeAdapter(), FakeTorch(), 0.0)),
                patch.object(legacy, "execute_group", side_effect=amended_executor),
            ):
                summary = legacy.run_shard("fsprod_0001", output / "unused.json", output)
            self.assertEqual(summary["status"], "COMPLETE")
            records = [json.loads(line) for line in (output / shard["output_namespace"] / "attempts.jsonl").read_text().splitlines()]
            self.assertEqual({row["schema_version"] for row in records}, {"maideup_few_shot_production_attempt_v1"})
            self.assertEqual(records[0]["production_shard_id"], "fsprod_0001")

    def test_repaired_exact_final_serialized_path_covers_four_families_and_batches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observed = set()
            for index, (shard_id, condition, family, batch_size) in enumerate(CASES):
                with self.subTest(shard_id=shard_id):
                    shard, calls = shard_and_calls(shard_id)
                    self.assertEqual((shard["condition"], shard["prompt_family"], shard["recommended_batch_size"]),
                                     (condition, family, batch_size))
                    state = {call["request_id"]: ("run", 1) for call in calls}
                    namespace = f"{repaired.FUTURE_ATTEMPT}/{shard['output_namespace']}"
                    path = root / shard_id / "attempts.jsonl"
                    path.parent.mkdir(parents=True)
                    written = repaired.execute_finalize_persist(
                        adapter=None, torch=None, model={"backend_id": shard["judge_backend"]},
                        group=calls, batch_size=batch_size, job_id="REPAIRED_REGRESSION",
                        state=state, batch_index=index, attempts_path=path,
                        shard_id=shard_id, namespace=namespace, executor=amended_executor,
                    )
                    readback = [json.loads(line) for line in path.read_text().splitlines()]
                    self.assertEqual(written, readback)
                    self.assertEqual(len(readback), batch_size)
                    self.assertEqual({row["schema_version"] for row in readback}, {repaired.FINAL_SCHEMA})
                    self.assertTrue(all(row["production_shard_id"] == shard_id for row in readback))
                    self.assertTrue(all(row["production_output_namespace"] == namespace for row in readback))
                    self.assertTrue(all("condition_pair_id" not in row for row in readback))
                    observed.add((condition, family, batch_size))
            self.assertEqual({size for _condition, _family, size in observed}, {1, 2, 4, 8})
            self.assertEqual({(condition, family) for condition, family, _size in observed}, {
                ("FS_BINARY", "SEEN_CROSS"), ("FS_BINARY", "LOGO_NONSELF"),
                ("FS_CONFIDENCE", "SEEN_CROSS"), ("FS_CONFIDENCE", "LOGO_NONSELF"),
            })

    def test_prewrite_rejects_schema_drift_and_readback_is_closed(self):
        shard, calls = shard_and_calls("fsprod_0001")
        state = {calls[0]["request_id"]: ("run", 1)}
        raw = amended_executor(None, None, {"backend_id": shard["judge_backend"]}, calls, 1, "TEST", state, 0)
        raw[0]["unexpected_legacy_field"] = True
        with self.assertRaisesRegex(repaired.FinalWriteError, "uncontracted fields"):
            repaired.finalize_rows(raw, calls, shard_id=shard["shard_id"], namespace="test")


if __name__ == "__main__":
    unittest.main()
