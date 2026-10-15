import ast
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_maideup_pairwise_primary_v1_runtime_qualification as a
import build_maideup_pairwise_primary_v1_trials as c4
import maideup_pairwise_primary_v1_protocol as p


def result():
    return {"generated_continuation_token_ids":[12,13,2], "continuation_length":3,
            "raw_decoded_response":"malformed output\n", "parser_status":"model_invalid", "parsed_assignment":None}


class AuditTests(unittest.TestCase):
    def test_exact_invalid_output_equivalence(self):
        self.assertTrue(all(a.exact_comparison(result(),result()).values()))

    def test_one_token_mismatch_detection(self):
        changed = result()
        changed["generated_continuation_token_ids"][1] = 14
        self.assertFalse(a.exact_comparison(result(),changed)["token_ids"])

    def test_raw_byte_mismatch_detection(self):
        changed = result()
        changed["raw_decoded_response"] += " "
        self.assertFalse(a.exact_comparison(result(),changed)["raw_response_bytes"])

    def test_semantically_equal_is_insufficient(self):
        changed = result()
        changed["generated_continuation_token_ids"] = [999,13,2]
        self.assertEqual(result()["parsed_assignment"],changed["parsed_assignment"])
        self.assertFalse(all(a.exact_comparison(result(),changed).values()))

    def test_90_percent_threshold_exact(self):
        self.assertTrue(a.resource_pass(90,100))
        self.assertFalse(a.resource_pass(91,100))
        with self.assertRaises(p.ProtocolError):
            a.resource_pass(1,0)

    def test_ascending_stop_selects_previous(self):
        for failure in (2,4,8,16):
            candidates = {"1":{"result":"PASS"}}
            for size in (2,4,8,16):
                candidates[str(size)] = {"tested":size<=failure,"result":"FAIL" if size==failure else "PASS"}
            self.assertEqual(a.selected_batch(candidates),failure//2)

    def test_all_pass_selects_16(self):
        self.assertEqual(a.selected_batch({str(size):{"tested":True,"result":"PASS"} for size in (1,2,4,8,16)}),16)

    def test_skipped_intermediate_or_larger_after_failure_rejected(self):
        for candidates in ({"1":{"result":"PASS"},"4":{"tested":True,"result":"PASS"}},
                           {"1":{"result":"PASS"},"2":{"tested":True,"result":"FAIL"},"4":{"tested":True,"result":"PASS"}}):
            with self.assertRaises(p.ProtocolError):
                a.selected_batch(candidates)

    def test_duplicates_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"records.jsonl"
            with path.open("wb") as handle:
                c4.write_row(handle,{"trial_id":"t"})
                c4.write_row(handle,{"trial_id":"t"})
            with self.assertRaises(p.ProtocolError):
                a.load_unique(path,("trial_id",))

    def test_missing_and_extra_identity_detection(self):
        a.require_complete_identities({"a","b"},{"a","b"})
        for observed in ({"a"},{"a","b","extra"}):
            with self.assertRaises(p.ProtocolError):
                a.require_complete_identities(observed,{"a","b"})

    def test_expected_plan_contains_tail_and_packed(self):
        pair_ids=[f"p{i:03d}" for i in range(400)]
        trials={f"{pid}::P{order}":{"pair_id":pid,"trial_id":f"{pid}::P{order}","pass_order":order}
                for order in range(1,5) for pid in pair_ids}
        native={tid:dict(row,input_token_count=int(row["pair_id"][1:])) for tid,row in trials.items()}
        for size in (2,4,8,16):
            plan=a.expected_candidate_plan(pair_ids,trials,native,size)
            self.assertEqual(len(plan),1600+4*(9599%size)+4*size)
            self.assertEqual(sum(k[0].endswith("TAIL") for k in plan),4*(9599%size))

    def test_auditor_has_no_runner_import_or_scientific_metrics(self):
        tree=ast.parse(Path(a.__file__).read_text())
        imports=[alias.name for node in ast.walk(tree) if isinstance(node,ast.Import) for alias in node.names]
        self.assertNotIn("run_maideup_pairwise_primary_v1_runtime_qualification",imports)
        function_names={n.name for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
        self.assertTrue(function_names.isdisjoint({"accuracy","f1","precision","recall","swap_consistency","position_bias","test_retest"}))


if __name__ == "__main__":
    unittest.main()
