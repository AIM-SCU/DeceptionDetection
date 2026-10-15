from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import reconcile_maideup_zero_shot_production_batched_v2 as reconciler  # noqa: E402
import run_maideup_judge_batching_qualification_v1 as qualification  # noqa: E402
import run_maideup_zero_shot_production_batched_v2 as runtime  # noqa: E402
import run_maideup_zero_shot_production_shard_v1 as runtime_v1  # noqa: E402
import validate_maideup_zero_shot_production_batched_readiness_v2 as readiness  # noqa: E402


EXPECTED_BATCHES = {
    "qwen35_9b": 1,
    "gemma3_12b": 1,
    "llama31_8b_instruct": 8,
    "ministral_8b": 8,
    "aya_expanse_8b": 2,
    "command_r7b": 1,
    "phi_4": 1,
    "pangea_7b": 8,
}


def test_frozen_batch_registry_exact_values_and_evidence():
    registry = runtime.load_batch_registry()
    assert {
        backend: runtime.qualified_batch_size(registry, backend)
        for backend in runtime.BACKENDS
    } == EXPECTED_BATCHES


@pytest.mark.parametrize(
    ("backend", "unqualified"),
    [("qwen35_9b", 2), ("gemma3_12b", 2), ("aya_expanse_8b", 4), ("pangea_7b", 16)],
)
def test_unqualified_configured_batch_size_rejected(backend, unqualified):
    with pytest.raises(runtime.ProductionRuntimeError, match="unqualified"):
        runtime.validate_configured_batch_size(
            runtime.load_batch_registry(), backend, unqualified
        )


def _v1_row(call_id: str, number: int, status: str) -> dict:
    job_id = "111"
    return {
        "schema_version": "maideup_zero_shot_production_attempt_v1",
        "scientific_call_id": call_id,
        "attempt_id": runtime_v1.attempt_id(call_id, number, job_id),
        "attempt_number": number,
        "slurm_job_id": job_id,
        "backend": "phi_4",
        "condition": "ZS_BINARY",
        "shard_id": 0,
        "status": status,
        "raw_response": None,
        "raw_response_sha256": None,
    }


def test_existing_completed_and_model_invalid_are_terminal_but_infrastructure_retries():
    rows = [
        _v1_row("call_a", 1, "completed_valid"),
        _v1_row("call_b", 1, "model_invalid"),
        _v1_row("call_c", 1, "infrastructure_failure"),
    ]
    state = runtime.resume_state(
        rows, {"call_a", "call_b", "call_c"}, "phi_4", "ZS_BINARY", 0
    )
    assert state == {
        "call_a": ("skip", 1),
        "call_b": ("skip", 1),
        "call_c": ("run", 2),
    }


def test_partial_final_batch_has_no_duplicate_padding_calls():
    groups = list(qualification.chunks(list(range(10)), 8))
    assert [len(group) for group in groups] == [8, 2]
    assert [item for group in groups for item in group] == list(range(10))


def test_per_sequence_continuation_extraction_and_mapping():
    generated = [[0, 10, 11, 50, 99, 0], [20, 21, 22, 60, 61, 99]]
    result = qualification.extract_continuations(generated, 3, 0, [99])
    mapped = dict(
        zip(
            ["call_a", "call_b"],
            [row["effective_generated_token_ids"] for row in result],
            strict=True,
        )
    )
    assert mapped == {"call_a": [50, 99], "call_b": [60, 61, 99]}


def test_gemma_token_type_ids_contract_is_narrow_and_text_only():
    qualification.validate_prepared_input_keys(
        "gemma3_12b",
        {
            "input_ids": object(),
            "attention_mask": object(),
            "token_type_ids": object(),
        },
    )
    with pytest.raises(qualification.BatchQualificationError, match="unsupported"):
        qualification.validate_prepared_input_keys(
            "gemma3_12b",
            {
                "input_ids": object(),
                "attention_mask": object(),
                "token_type_ids": object(),
                "unexpected": object(),
            },
        )


def test_batch_size_one_path_preserves_original_generation_behavior():
    class Tensor:
        def __init__(self, values):
            self.values = values

        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return self.values

    class InferenceMode:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    class Torch:
        @staticmethod
        def inference_mode():
            return InferenceMode()

    class Model:
        @staticmethod
        def generate(**kwargs):
            assert kwargs["input_ids"].tolist() == [[10, 11]]
            assert kwargs["do_sample"] is False
            assert kwargs["max_new_tokens"] == 64
            return Tensor([[10, 11, 50, 99]])

    class Tokenizer:
        @staticmethod
        def decode(tokens, **kwargs):
            assert tokens == [50, 99]
            assert kwargs == {
                "skip_special_tokens": True,
                "clean_up_tokenization_spaces": False,
            }
            return '{"label":"HUMAN"}'

    class Adapter:
        _model = Model()
        _tokenizer = Tokenizer()
        last_native_chat_metadata = {
            "template_interface": "tokenizer.apply_chat_template"
        }

        def prepare_text_only_inputs(self, messages):
            return {"input_ids": Tensor([[10, 11]]), "attention_mask": Tensor([[1, 1]])}

    model = {
        "backend_id": "phi_4",
        "chat_template_interface": "tokenizer.apply_chat_template",
        "native_context_limit_tokens": 16384,
        "native_eos_token_ids": [99],
        "native_pad_token_id": 0,
    }
    calls = [{"call_id": "call_a", "messages": [{"role": "user", "content": "x"}]}]
    result = runtime.generate_call_batch(Adapter(), Torch(), model, calls, 1)
    assert result[0]["raw_response"] == '{"label":"HUMAN"}'
    assert result[0]["generated_token_ids"] == [50, 99]


def test_gemma_batch_one_passes_native_token_type_ids_to_generate():
    class Tensor:
        def __init__(self, values):
            self.values = values

        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return self.values

    class Scope:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    class Torch:
        @staticmethod
        def inference_mode():
            return Scope()

    class Model:
        @staticmethod
        def generate(**kwargs):
            assert kwargs["token_type_ids"].tolist() == [[0, 0]]
            return Tensor([[10, 11, 50, 1]])

    class Tokenizer:
        @staticmethod
        def decode(tokens, **kwargs):
            return '{"label":"HUMAN"}'

    class Adapter:
        _model = Model()
        _tokenizer = Tokenizer()
        last_native_chat_metadata = {
            "template_interface": "processor.apply_chat_template"
        }

        def prepare_text_only_inputs(self, messages):
            return {
                "input_ids": Tensor([[10, 11]]),
                "attention_mask": Tensor([[1, 1]]),
                "token_type_ids": Tensor([[0, 0]]),
            }

    model = {
        "backend_id": "gemma3_12b",
        "chat_template_interface": "processor.apply_chat_template",
        "native_context_limit_tokens": None,
        "native_eos_token_ids": [1, 106],
        "native_pad_token_id": 0,
    }
    calls = [{"call_id": "call_a", "messages": []}]
    result = runtime.generate_call_batch(Adapter(), Torch(), model, calls, 1)
    assert result[0]["generated_token_ids"] == [50, 1]


def _v2_row(
    call_ids: list[str],
    member: int,
    *,
    configured: int = 8,
    backend: str = "pangea_7b",
) -> dict:
    job_id = "222"
    condition = "ZS_BINARY"
    shard_id = 0
    current_execution = runtime.execution_id(
        backend, condition, shard_id, job_id
    )
    row = {
        "schema_version": "maideup_zero_shot_production_attempt_v2",
        "execution_layer_version": runtime.EXECUTION_LAYER_VERSION,
        "execution_id": current_execution,
        "scientific_call_id": call_ids[member],
        "attempt_number": 1,
        "slurm_job_id": job_id,
        "backend": backend,
        "condition": condition,
        "shard_id": shard_id,
        "configured_batch_size": configured,
        "actual_batch_size": len(call_ids),
        "batch_ordinal": 1,
        "batch_member_index": member,
        "batch_scientific_call_ids": call_ids,
        "batch_registry_sha256": runtime.sha256_file(runtime.BATCH_REGISTRY),
        "batching_implementation_sha256": json.loads(
            runtime.PROTOCOL.read_text()
        )["qualified_batching_implementation"]["sha256"],
        "production_runner_sha256": json.loads(runtime.PROTOCOL.read_text())[
            "production_runner"
        ]["sha256"],
    }
    row["attempt_id"] = runtime.attempt_id(
        row["scientific_call_id"], 1, current_execution
    )
    row["batch_execution_id"] = runtime.batch_execution_id(
        current_execution, 1, call_ids
    )
    return row


def test_mixed_original_and_batched_provenance_is_accepted():
    registry = runtime.load_batch_registry()
    assert (
        reconciler.validate_attempt_execution_provenance(
            _v1_row("call_old", 1, "completed_valid"), "phi_4", registry
        )
        == "original_batch_1_v1"
    )
    assert (
        reconciler.validate_attempt_execution_provenance(
            _v2_row(["call_new_a", "call_new_b"], 1), "pangea_7b", registry
        )
        == "qualified_execution_v2"
    )


def test_reconciler_rejects_unqualified_batch_size():
    row = _v2_row(["call_a", "call_b"], 0, configured=2, backend="qwen35_9b")
    with pytest.raises(runtime.ProductionRuntimeError, match="unqualified"):
        reconciler.validate_attempt_execution_provenance(
            row, "qwen35_9b", runtime.load_batch_registry()
        )


def test_interruption_after_partial_batch_persistence_resumes_only_missing_call():
    persisted = _v1_row("call_a", 1, "completed_valid")
    state = runtime.resume_state(
        [persisted], {"call_a", "call_b"}, "phi_4", "ZS_BINARY", 0
    )
    assert state == {"call_a": ("skip", 1), "call_b": ("run", 1)}


def test_duplicate_terminal_output_fails_closed():
    with pytest.raises(runtime.ProductionRuntimeError, match="terminal"):
        runtime.resume_state(
            [
                _v1_row("call_a", 1, "completed_valid"),
                _v1_row("call_a", 2, "completed_valid"),
            ],
            {"call_a"},
            "phi_4",
            "ZS_BINARY",
            0,
        )


def test_existing_14007_calls_and_shard_counts_are_preserved():
    checkpoint = json.loads(
        (
            ROOT
            / "reports/maideup_llm_judge_zero_shot_production_v1/pre_batching_checkpoint_v1.json"
        ).read_text()
    )
    counts = {
        int(name[-2:]): record["completed_valid"]
        for name, record in checkpoint[
            "pangea_binary_shards_00_through_03"
        ].items()
    }
    assert counts == {0: 3499, 1: 3512, 2: 3499, 3: 3497}
    assert sum(counts.values()) == checkpoint["completed_valid"] == 14_007
    for shard_id, expected in counts.items():
        path = (
            runtime.OUTPUT_ROOT
            / "ZS_BINARY"
            / "pangea_7b"
            / f"shard_{shard_id:02d}"
            / "attempts.jsonl"
        )
        assert sum(1 for line in path.open() if line.strip()) == expected


def test_static_readiness_contract_without_full_reconciliation():
    current = {
        "expected": 1_382_256,
        "completed_valid": 14_007,
        "model_invalid": 0,
        "infrastructure_failed": 0,
        "pending": 1_368_249,
        "duplicate_call_ids": 0,
        "conflicting_attempts": 0,
        "execution_layer_attempt_counts": {"original_batch_1_v1": 14_007},
    }
    report = readiness.check(current)
    assert report["verdict"] == "PASS"
    assert report["completed_valid_preserved"] == 14_007
    assert report["pending"] == 1_368_249
