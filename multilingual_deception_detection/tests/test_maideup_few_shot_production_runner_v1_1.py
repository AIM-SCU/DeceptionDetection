from __future__ import annotations

import json
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_maideup_few_shot_production_v1 as legacy  # noqa: E402
import run_maideup_few_shot_production_v1_1 as repaired  # noqa: E402
import run_maideup_few_shot_qualification_canary_v1 as canary  # noqa: E402


class _Context:
    def __enter__(self):
        return None

    def __exit__(self, *_args):
        return False


class _Generated:
    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return [[1, 2]]


class _Model:
    def generate(self, **_kwargs):
        return _Generated()


class _Tokenizer:
    def batch_decode(self, *_args, **_kwargs):
        return ['{"label":"HUMAN"}']


class _Adapter:
    _model = _Model()
    _tokenizer = _Tokenizer()


class _Torch:
    @staticmethod
    def inference_mode():
        return _Context()


def actual_call(condition: str, prompt_family: str) -> tuple[dict, dict]:
    shards = [json.loads(line) for line in (legacy.READINESS / "production_shard_manifest.jsonl").read_text().splitlines()]
    shard = next(row for row in shards if row["condition"] == condition and row["prompt_family"] == prompt_family)
    with (legacy.READINESS / "production_work_ledger.jsonl").open("rb") as stream:
        stream.seek(shard["ledger_byte_start"])
        ledger = json.loads(stream.readline())
    return shard, legacy.hydrate_calls(shard, [ledger])[0]


def executor_patches() -> ExitStack:
    stack = ExitStack()
    stack.enter_context(patch.object(canary, "prepare_batch", lambda *_args: ({"input_ids": [[1]]}, [1], [{}], 0)))
    stack.enter_context(patch.object(canary, "validate_runtime_template", lambda *_args: None))
    stack.enter_context(patch.object(canary, "extract", lambda *_args: [{"effective_generated_token_ids": [2], "native_eos_token_positions": [0]}]))
    stack.enter_context(patch.object(canary, "parse", lambda *_args: ({"label": "HUMAN"}, "bare_json", "test_parse", None)))
    return stack


class ProductionRunnerSchemaRegressionTest(unittest.TestCase):
    def test_original_condition_pair_keyerror_and_repaired_executor(self):
        _shard, call = actual_call("FS_BINARY", "SEEN_CROSS")
        self.assertNotIn("condition_pair_id", call)
        model = {"backend_id": call["judge_backend"], "native_eos_token_ids": [2], "chat_template_interface": {}}
        state = {call["request_id"]: ("run", 1)}
        with executor_patches():
            with self.assertRaisesRegex(KeyError, "condition_pair_id"):
                canary.execute_group(_Adapter(), _Torch(), model, [call], call["assigned_batch_size"], "test_job", state, 0)
            rows = repaired.execute_production_group(
                _Adapter(), _Torch(), model, [call], call["assigned_batch_size"], "test_job", state, 0
            )
        self.assertEqual(len(rows), 1)
        self.assertNotIn("condition_pair_id", rows[0])
        self.assertEqual(rows[0]["schema_version"], "maideup_few_shot_production_attempt_v1_1")

    def test_all_condition_prompt_families_have_complete_schema(self):
        for condition in ("FS_BINARY", "FS_CONFIDENCE"):
            for family in ("SEEN_CROSS", "LOGO_NONSELF"):
                with self.subTest(condition=condition, family=family):
                    shard, call = actual_call(condition, family)
                    normalized = repaired.normalize_production_call(call)
                    self.assertIsNone(normalized["condition_pair_id"])
                    skeleton = repaired.attempt_schema_skeleton(call, shard["recommended_batch_size"], shard["output_namespace"])
                    self.assertFalse(repaired.ATTEMPT_REQUIRED_FIELDS - set(skeleton))
                    self.assertNotIn("condition_pair_id", skeleton)


if __name__ == "__main__":
    unittest.main()
