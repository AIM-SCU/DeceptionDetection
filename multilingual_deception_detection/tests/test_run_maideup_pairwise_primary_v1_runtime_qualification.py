import ast
import os
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_maideup_pairwise_primary_v1_runtime_qualification as r
import maideup_pairwise_primary_v1_protocol as p


class FakeTensor:
    def __init__(self, values):
        self.values = values
        self.shape = (len(values), len(values[0]))
        self.device = "cuda_fixture"

    def __getitem__(self, key):
        return FakeTensor(self.values[key])

    def item(self):
        return self.values[0][0]


class FakeGenerator:
    def __init__(self, device):
        self.rng = random.Random()

    def manual_seed(self, seed):
        self.seed = seed
        self.rng.seed(seed)
        return self

    def initial_seed(self):
        return self.seed


class FakeTorch:
    Generator = FakeGenerator
    long = "long"

    @staticmethod
    def multinomial(probs, num_samples, replacement=False, generator=None):
        value = generator.rng.random()
        cumulative = 0
        for index, chance in enumerate(probs.values[0]):
            cumulative += chance
            if value < cumulative:
                return FakeTensor([[index]])
        return FakeTensor([[len(probs.values[0])-1]])

    @staticmethod
    def full(shape, value, dtype, device):
        return FakeTensor([[value]])

    @staticmethod
    def cat(values, dim):
        return FakeTensor([row for value in values for row in value.values])


class RuntimeTests(unittest.TestCase):
    def test_allocation_guard_precedes_heavy_imports(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(p.ProtocolError):
            r.allocation_guard()
        tree = ast.parse(Path(r.__file__).read_text())
        top_imports = [alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names]
        self.assertNotIn("torch", top_imports)
        self.assertNotIn("transformers", top_imports)

    def test_per_example_rng_reproducible_and_independent(self):
        probs = FakeTensor([[.3,.4,.3],[.3,.4,.3]])
        with r.independent_sampling(FakeTorch, [12,89], "cuda_fixture", [99], 0) as state:
            a = [FakeTorch.multinomial(probs,1).values for _ in range(8)]
            self.assertEqual(state["draw_counts"], [8,8])
            self.assertEqual([g.initial_seed() for g in state["streams"]], [12,89])
        with r.independent_sampling(FakeTorch, [12,89], "cuda_fixture", [99], 0):
            b = [FakeTorch.multinomial(probs,1).values for _ in range(8)]
        self.assertEqual(a, b)
        with r.independent_sampling(FakeTorch, [12], "cuda_fixture", [99], 0):
            single = [FakeTorch.multinomial(FakeTensor([probs.values[0]]),1).values[0] for _ in range(8)]
        self.assertEqual([v[0] for v in a], single)

    def test_finished_sequence_rng_isolation(self):
        probs = FakeTensor([[1.0,0.0],[0.0,1.0]])
        with r.independent_sampling(FakeTorch, [5,6], "cuda_fixture", [0], 9) as state:
            a = FakeTorch.multinomial(probs,1)
            b = FakeTorch.multinomial(probs,1)
            self.assertEqual(a.values, [[0],[1]])
            self.assertEqual(b.values, [[9],[1]])
            self.assertEqual(state["draw_counts"], [1,2])

    def test_sampling_hook_restored_on_exception(self):
        before = FakeTorch.multinomial
        with self.assertRaises(RuntimeError):
            with r.independent_sampling(FakeTorch, [1], "cuda_fixture", [0], 0):
                raise RuntimeError("synthetic")
        self.assertIs(FakeTorch.multinomial, before)

    def test_left_padding_and_attention_masks(self):
        ids, masks = r.pad_rows([[1,2],[3,4,5]], 0)
        self.assertEqual(ids, [[0,1,2],[3,4,5]])
        self.assertEqual(masks, [[0,1,1],[1,1,1]])
        for original, row, mask in zip([[1,2],[3,4,5]],ids,masks):
            self.assertEqual(original, [token for token, active in zip(row,mask) if active])

    def test_continuation_slicing_and_first_eos(self):
        self.assertEqual(r.continuation_ids([11,12,13,8,9,2,0,0],3,[2]), [8,9,2])
        self.assertEqual(r.continuation_ids([11,12,8,9],2,[2]), [8,9])

    def test_1600_main_tail_and_packed_plan(self):
        pair_ids = [f"p{i:03d}" for i in range(400)]
        rows = [{"pair_id": pid, "pass_order": order, "trial_id": f"{pid}::P{order}"}
                for order in range(1,5) for pid in pair_ids]
        inputs = {row["trial_id"]: dict(row,input_token_count=int(row["pair_id"][1:])+10) for row in rows}
        for size in (2,4,8,16):
            groups = list(r.generation_groups(pair_ids, rows, inputs, size))
            self.assertEqual(sum(len(group) for run,_,group in groups if run.endswith("MAIN")),1600)
            self.assertEqual(sum(len(group) for run,_,group in groups if run.endswith("TAIL")),4*(9599%size))
            self.assertEqual(sum(len(group) for run,_,group in groups if run.endswith("PACKED")),4*size)
            membership = [[row["pair_id"] for row in group] for run,_,group in groups if run.endswith("MAIN")]
            span = 400//size
            self.assertTrue(all(membership[start:start+span] == membership[:span] for start in range(0,4*span,span)))

    def test_native_b1_reference_has_no_custom_sampling(self):
        source = Path(r.__file__).read_text()
        self.assertIn("if size == 1 or len(group) == 1:", source)
        self.assertIn("torch.cuda.initial_seed()", source)
        self.assertIn("torch.cuda.manual_seed(seed)", source)
        self.assertIn("adapter._model.generate(**batch, **kwargs)", source)

    def test_logical_processor_conversion_preserves_one_user(self):
        self.assertEqual(r.logical_messages([{"role":"user","content":[{"type":"text","text":"raw{}\n"}]}]),
                         [{"role":"user","content":"raw{}\n"}])

    def test_percentile_convention(self):
        self.assertEqual(r.percentile([1,2,3,4],.5),2.5)
        self.assertEqual(r.percentile(list(range(100)),.95),94)

    def test_realized_native_context_default_and_sentinel_ignored(self):
        class NativeTextConfig:
            max_position_embeddings=131072
        fake_transformers=SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=lambda *args,**kwargs:
            SimpleNamespace(text_config=NativeTextConfig())))
        def fake_read(path):
            if str(path).endswith("tokenizer_config.json"):
                return {"model_max_length":10**30}
            if str(path).endswith("judge_registry_v1.json"):
                return {"operational_context_limit_tokens":8192}
            return {"text_config":{"model_type":"gemma3_text"}}
        with patch.dict(sys.modules,{"transformers":fake_transformers}), patch.object(r,"allocation_guard"), \
             patch.object(r.c4,"read_json",side_effect=fake_read):
            limit,basis=r.supported_context({"local_path":"/synthetic"})
        self.assertEqual(limit,8192)
        self.assertEqual(basis[0]["tokens"],131072)


if __name__ == "__main__":
    unittest.main()
