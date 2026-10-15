"""Synthetic trial construction, failure gates, and static registry bindings."""

from collections import Counter
import copy
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_maideup_pairwise_primary_v1_trials as b
import maideup_pairwise_primary_v1_protocol as p


def fixture(n=3):
    pairs, texts = [], {}
    for index in range(n):
        target = f"synthetic_{index:05d}"
        human, ai = "human::" + target, "generated::phi_4::" + target
        # Identical texts deliberately test instance-preserving blinding and swaps.
        texts[human] = texts[ai] = "  酒店\n{REVIEW_A} {LANGUAGE}\nHUMAN AI GENERATED\r\n "
        pair = dict(experiment_id=p.EXPERIMENT_ID, root_seed=p.ROOT_SEED,
                    schema_version="maideup_pairwise_primary_pair_row_v1",
                    contract_version="maideup_pairwise_primary_experiment_contract_v1",
                    hash_contract_version="maideup_pairwise_primary_hash_v1",
                    pair_id="pairwise_primary_v1::" + target, target_id=target,
                    assigned_generator="phi_4", language="Chinese",
                    human_record_id=human, ai_record_id=ai,
                    human_rendered_review_sha256=p.text_sha(texts[human]),
                    ai_rendered_review_sha256=p.text_sha(texts[ai]),
                    seed_R1=3*index, seed_R2=3*index+1, seed_R3=3*index+2)
        o1 = (human, ai) if index % 2 == 0 else (ai, human)
        for orient, records in (("o1", o1), ("o2", o1[::-1])):
            for side, rid in zip(("A", "B"), records):
                pair[f"{orient}_review_{side}_record_id"] = rid
                pair[f"{orient}_review_{side}_source"] = "HUMAN" if rid == human else "AI"
                pair[f"{orient}_review_{side}_rendered_review_sha256"] = p.text_sha(texts[rid])
        pairs.append(pair)
    return pairs, texts


class TrialBuilderTests(unittest.TestCase):
    def setUp(self):
        self.pairs, self.texts = fixture()
        b.validate_pairs(self.pairs, 3)

    def build(self, directory):
        b.build_trial_files(self.pairs, self.texts, directory)
        return b.validate_trial_files(self.pairs, self.texts, directory)

    def test_small_streamed_end_to_end(self):
        with tempfile.TemporaryDirectory(prefix="maideup_c4_synthetic_") as temp:
            path = Path(temp)
            source = path / "source.jsonl"
            with source.open("wb") as handle:
                for rid, text in self.texts.items():
                    b.write_row(handle, {"record_id": rid, "rendered_review_text": text,
                                         "rendered_review_sha256": p.text_sha(text)})
                b.write_row(handle, {"record_id": "unselected", "rendered_review_text": "unused"})
            selected = b.selected_texts(self.pairs, source)
            self.assertEqual(selected, self.texts)
            b.build_trial_files(self.pairs, selected, path / "out")
            report = b.validate_trial_files(self.pairs, selected, path / "out")
            self.assertEqual(report["scientific_rows"], 12)
            self.assertEqual(report["execution_rows"], 12)
            self.assertEqual(report["blind_store_rows"], 6)
            self.assertEqual(report["four_pass_invariants"], {
                "swap_seed_matches": 3, "review_key_hash_swaps": 3,
                "o1_repeat_content_hash_matches": 3, "distinct_repeat_seeds": 3})

    def test_full_design_count_and_global_pass_order(self):
        pairs, texts = fixture(9599)
        b.validate_pairs(pairs, 9599)
        ids, counts, pair_counts = set(), Counter(), Counter()
        seen = 0
        for seen, (_, row) in enumerate(b.expected_trials(pairs, texts), 1):
            pass_index, pair_index = divmod(seen - 1, 9599)
            self.assertEqual(row["pass_order"], pass_index + 1)
            self.assertEqual(row["pair_id"], pairs[pair_index]["pair_id"])
            ids.add(row["trial_id"])
            counts[row["pass_id"]] += 1
            pair_counts[row["pair_id"]] += 1
        self.assertEqual(seen, 38396)
        self.assertEqual(len(ids), 38396)
        self.assertEqual(dict(counts), {v[0]: 9599 for v in p.PASSES})
        self.assertEqual(set(pair_counts.values()), {4})

    def test_exact_swap_seed_keys_hashes(self):
        rows = [e for _, e in b.expected_trials(self.pairs, self.texts)]
        for first, swapped in zip(rows[:3], rows[3:6]):
            self.assertEqual(first["decoding_seed"], swapped["decoding_seed"])
            for suffix in ("blind_key", "rendered_review_sha256"):
                self.assertEqual(first["review_A_" + suffix], swapped["review_B_" + suffix])
                self.assertEqual(first["review_B_" + suffix], swapped["review_A_" + suffix])

    def test_identical_text_swap_does_not_require_different_hash(self):
        rows = [e for _, e in b.expected_trials(self.pairs, self.texts)]
        self.assertEqual(rows[0]["user_content_sha256"], rows[3]["user_content_sha256"])
        self.assertNotEqual(rows[0]["review_A_blind_key"], rows[3]["review_A_blind_key"])

    def test_o1_repeats_identical_input_distinct_seeds(self):
        rows = [e for _, e in b.expected_trials(self.pairs, self.texts)]
        for index in range(3):
            repeats = [rows[index], rows[6+index], rows[9+index]]
            self.assertEqual(len({r["decoding_seed"] for r in repeats}), 3)
            for field in ("user_content_sha256", "messages_sha256", "review_A_blind_key", "review_B_blind_key"):
                self.assertEqual(len({r[field] for r in repeats}), 1)

    def test_blind_store_preserves_identical_instances(self):
        with tempfile.TemporaryDirectory() as temp:
            report = self.build(Path(temp))
            reviews = list(b.jsonl(Path(temp) / b.OUTPUT_NAMES[0]))
            self.assertEqual(len(reviews), 6)
            self.assertEqual(len({r["rendered_review_text"] for r in reviews}), 1)
            self.assertEqual(report["unique_blind_keys"], 6)
            for r in reviews:
                self.assertEqual(set(r), p.BLIND_FIELDS)
                self.assertRegex(r["blind_review_key"], r"^blind_review_[0-9a-f]{64}$")

    def test_execution_strict_allowlist_every_forbidden_field(self):
        _, row = next(b.expected_trials(self.pairs, self.texts))
        self.assertEqual(set(row), p.EXECUTION_FIELDS)
        for field in ("review_A_source", "review_B_source", "correct_answer", "assigned_generator",
                      "generator_backend", "human_record_id", "ai_record_id", "target_id", "sentiment",
                      "city", "hotel", "correctness", "review_A_record_id", "unexpected"):
            with self.subTest(field=field), self.assertRaises(p.ProtocolError):
                p.validate_execution_record(dict(row, **{field: "secret"}))

    def test_missing_execution_field_rejected(self):
        _, row = next(b.expected_trials(self.pairs, self.texts))
        for key in p.EXECUTION_FIELDS:
            bad = dict(row)
            del bad[key]
            with self.subTest(key=key), self.assertRaises(p.ProtocolError):
                p.validate_execution_record(bad)

    def test_runner_requires_execution_and_blind_only(self):
        with tempfile.TemporaryDirectory() as temp:
            self.build(Path(temp))
            reviews = {r["blind_review_key"]: r for r in b.jsonl(Path(temp) / b.OUTPUT_NAMES[0])}
            scientific, execution = next(b.expected_trials(self.pairs, self.texts))
            messages = p.messages_for_execution(execution, reviews)
            self.assertEqual(messages[0]["role"], "user")
            with self.assertRaises(p.ProtocolError):
                p.messages_for_execution(scientific, reviews)

    def test_bad_seed_types_and_pass_identity_rejected(self):
        _, row = next(b.expected_trials(self.pairs, self.texts))
        for field, value in (("decoding_seed", True), ("decoding_seed", -1), ("decoding_seed", 2**63),
                             ("pass_order", True), ("pass_order", 5), ("orientation", "O2")):
            with self.subTest(field=field, value=value), self.assertRaises(p.ProtocolError):
                p.validate_execution_record(dict(row, **{field: value}))

    def test_forced_blind_key_collision_rejected(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(p, "blind_review_key", return_value="blind_review_" + "0"*64):
            with self.assertRaisesRegex(p.ProtocolError, "collision"):
                b.build_trial_files(self.pairs, self.texts, Path(temp))

    def test_mutated_store_hash_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self.build(path)
            reviews = list(b.jsonl(path / b.OUTPUT_NAMES[0]))
            reviews[0]["rendered_review_text"] += "changed"
            (path / b.OUTPUT_NAMES[0]).write_text("\n".join(json.dumps(r) for r in reviews) + "\n")
            with self.assertRaises(p.ProtocolError):
                b.validate_trial_files(self.pairs, self.texts, path)

    def test_unresolved_or_orphan_store_key_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self.build(path)
            reviews = list(b.jsonl(path / b.OUTPUT_NAMES[0]))
            reviews[0]["blind_review_key"] = "blind_review_" + "0"*64
            (path / b.OUTPUT_NAMES[0]).write_text("\n".join(json.dumps(r) for r in reviews) + "\n")
            with self.assertRaises(p.ProtocolError):
                b.validate_trial_files(self.pairs, self.texts, path)

    def test_changed_trial_order_missing_duplicate_and_swap(self):
        for mutation in ("order", "missing", "duplicate", "swap", "prompt_hash", "seed"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                path = Path(temp)
                self.build(path)
                rows = list(b.jsonl(path / b.OUTPUT_NAMES[2]))
                if mutation == "order":
                    rows[0], rows[1] = rows[1], rows[0]
                elif mutation == "missing":
                    rows.pop()
                elif mutation == "duplicate":
                    rows.append(rows[0])
                elif mutation == "swap":
                    rows[3]["review_A_blind_key"] = rows[0]["review_A_blind_key"]
                elif mutation == "prompt_hash":
                    rows[6]["messages_sha256"] = "0"*64
                else:
                    rows[6]["decoding_seed"] = rows[0]["decoding_seed"]
                (path / b.OUTPUT_NAMES[2]).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
                with self.assertRaises(p.ProtocolError):
                    b.validate_trial_files(self.pairs, self.texts, path)

    def test_source_missing_duplicate_or_hash_mismatch_rejected(self):
        for mutation in ("missing", "duplicate", "text_hash"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                rows = [{"record_id": rid, "rendered_review_text": text, "rendered_review_sha256": p.text_sha(text)}
                        for rid, text in self.texts.items()]
                if mutation == "missing":
                    rows.pop()
                elif mutation == "duplicate":
                    rows.append(rows[0])
                else:
                    rows[0]["rendered_review_text"] += "changed"
                source = Path(temp) / "source.jsonl"
                source.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
                with self.assertRaises(p.ProtocolError):
                    b.selected_texts(self.pairs, source)

    def test_pair_duplicate_unsorted_bad_swaps_or_seeds_rejected(self):
        for mutation in ("duplicate", "order", "swap", "seed"):
            pairs = copy.deepcopy(self.pairs)
            if mutation == "duplicate":
                pairs[1] = pairs[0]
            elif mutation == "order":
                pairs.reverse()
            elif mutation == "swap":
                pairs[0]["o2_review_A_record_id"] = pairs[0]["human_record_id"]
            else:
                pairs[0]["seed_R2"] = pairs[0]["seed_R1"]
            with self.subTest(mutation=mutation), self.assertRaises(p.ProtocolError):
                b.validate_pairs(pairs, 3)

    def test_deterministic_serialized_trial_files(self):
        with tempfile.TemporaryDirectory() as temp:
            a, c = Path(temp) / "a", Path(temp) / "b"
            self.build(a)
            self.build(c)
            for name in b.OUTPUT_NAMES:
                self.assertEqual((a / name).read_bytes(), (c / name).read_bytes())

    def test_existing_outputs_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self.build(path)
            digest = b.file_sha(path / b.OUTPUT_NAMES[0])
            with self.assertRaises(FileExistsError):
                b.build_trial_files(self.pairs, self.texts, path)
            self.assertEqual(b.file_sha(path / b.OUTPUT_NAMES[0]), digest)


class StaticRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contracts = b.make_contracts()
        cls.registry = cls.contracts["judge_runtime_registry_v1.json"]

    def test_exact_eight_judges_bound_to_existing_registry(self):
        source = b.read_json(b.ROOT / b.JUDGE_REL)
        self.assertEqual(len(self.registry["judges"]), 8)
        self.assertEqual(self.registry["source_registry"]["sha256"], b.file_sha(b.ROOT / b.JUDGE_REL))
        for judge, model in zip(self.registry["judges"], source["models"]):
            self.assertEqual(judge["model_binding"], model)
            self.assertEqual(judge["pairwise_judge_id"], "pairwise_primary_v1::" + model["backend_id"])

    def test_reference_one_production_batch_unqualified(self):
        for judge in self.registry["judges"]:
            self.assertEqual(judge["reference_batch_size"], 1)
            self.assertEqual(judge["production_batch_status"], "UNQUALIFIED")
            self.assertNotIn("production_batch_size", judge)
            self.assertNotIn("qualified_batch_size", judge)

    def test_qwen_native_thinking_disabled_only(self):
        for judge in self.registry["judges"]:
            if judge["canonical_backend_id"] == "qwen35_9b":
                self.assertEqual(judge["thinking_configuration"], "enable_thinking=False")
                self.assertIs(judge["model_binding"]["chat_template_kwargs"]["enable_thinking"], False)
            else:
                self.assertEqual(judge["thinking_configuration"], "not_applicable")

    def test_native_routes_and_qualification_pending(self):
        for judge in self.registry["judges"]:
            self.assertTrue(judge["native_template_route"].startswith("run_maideup_generation_v"))
            self.assertEqual(judge["native_template_interface"], judge["model_binding"]["chat_template_interface"])
            self.assertEqual(judge["rendered_chat_qualification_status"], "PENDING_CHECKPOINT_5")
            self.assertFalse(judge["historical_generate_wrappers_authorized"])

    def test_exact_decoding_and_contract_bindings(self):
        decode = self.contracts["decoding_contract_v1.json"]
        self.assertEqual(decode["generation_kwargs"], dict(do_sample=True, temperature=1.0,
            top_p=1.0, top_k=0, num_beams=1, max_new_tokens=64, num_return_sequences=1))
        self.assertEqual(decode["top_k_semantics"], "top-k filtering disabled")
        self.assertTrue(decode["fresh_conversation_per_trial"])
        self.assertFalse(decode["constrained_decoding"])
        self.assertFalse(decode["semantic_reprompt"])
        for judge in self.registry["judges"]:
            self.assertEqual(judge["parser_contract_id"], p.PARSER_ID)
            self.assertEqual(judge["prompt_contract_id"], p.PROMPT_ID)
            self.assertEqual(judge["decoding_contract_id"], p.DECODING_ID)

    def test_static_generation_compatibility_all_eight(self):
        evidence = self.registry["static_compatibility"]
        self.assertEqual(evidence["status"], "STATICALLY_COMPATIBLE_NOT_GENERATION_QUALIFIED")
        self.assertEqual(len(evidence["models"]), 8)
        for model in evidence["models"]:
            self.assertTrue(model["native_generation_mixin"])
            self.assertEqual(model["pairwise_generation_kwargs"]["top_k"], 0)
            self.assertEqual(model["pairwise_generation_kwargs"]["max_new_tokens"], 64)

    def test_execution_contract_schema_is_closed(self):
        schema = self.contracts["prompt_contract_v1.json"]["execution_record_schema"]
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), p.EXECUTION_FIELDS)
        self.assertEqual(set(schema["properties"]), p.EXECUTION_FIELDS)

    def test_upstream_gate_checks_frozen_artifacts(self):
        hashes, freeze = b.verify_upstream()
        self.assertEqual(hashes[str(b.PAIR_REL)], b.PAIR_SHA)
        self.assertEqual(hashes[str(b.FREEZE_REL)], b.FREEZE_SHA)
        self.assertEqual(freeze["audit_status"], "PASS")
        with patch.object(b, "file_sha", return_value="0"*64), self.assertRaises(p.ProtocolError):
            b.verify_upstream()


if __name__ == "__main__":
    unittest.main()
