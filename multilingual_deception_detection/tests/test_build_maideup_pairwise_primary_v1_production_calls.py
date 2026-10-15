import unittest
from collections import Counter
from unittest.mock import patch
from pairwise_primary_production_fixtures import r,builder,TRIAL,CALL,MODELS

class BuilderTests(unittest.TestCase):
    def test_exact_real_expansion_counts_uniqueness_and_order(self):
        passes=Counter();judges=Counter();cells=Counter();pairs=Counter();seen=set();total=0
        for call in builder.expand(r.c4.jsonl(r.ROOT/r.c4.DATA_REL/'execution_trial_manifest_v1.jsonl'),MODELS):
            self.assertNotIn(call['call_id'],seen);seen.add(call['call_id'])
            self.assertEqual(set(call),r.CALL_FIELDS);self.assertEqual(call['batch_size'],1)
            self.assertEqual(call['judge_id'],'pairwise_primary_v1::'+r.c4.BACKENDS[total%8])
            passes[call['pass_id']]+=1;judges[call['judge_id']]+=1;cells[(call['judge_id'],call['pass_id'])]+=1;pairs[call['pair_id']]+=1;total+=1
        self.assertEqual(total,307168);self.assertEqual(len(seen),307168)
        self.assertEqual(set(passes.values()),{76792});self.assertEqual(set(judges.values()),{38396});self.assertEqual(set(cells.values()),{9599});self.assertEqual(len(cells),32);self.assertEqual(set(pairs.values()),{32})
    def test_identity_and_frozen_seed(self):
        calls=list(builder.expand([TRIAL],MODELS));self.assertEqual(len(calls),8)
        for c in calls:self.assertEqual(c['decoding_seed'],TRIAL['decoding_seed']);self.assertEqual(c['call_id'],c['judge_id']+'::'+TRIAL['trial_id']);self.assertEqual(r.execution_for_call(c),TRIAL)
    def test_b_greater_than_one_rejected(self):
        with self.assertRaises(r.p.ProtocolError):r.execution_for_call(dict(CALL,batch_size=2))
    def test_forbidden_fields_rejected(self):
        for field in r.FORBIDDEN:
            with self.subTest(field=field),self.assertRaises(r.p.ProtocolError):r.execution_for_call(dict(CALL,**{field:'forbidden'}))
    def test_wrong_fingerprint_rejected(self):
        with self.assertRaises(r.p.ProtocolError):r.execution_for_call(dict(CALL,model_fingerprint_sha256='0'*64))
    def test_wrong_trial_call_identity_rejected(self):
        with self.assertRaises(r.p.ProtocolError):r.execution_for_call(dict(CALL,call_id='wrong'))
    def test_canary_deterministic_coverage_and_no_outcomes(self):
        suite=list(r.c4.jsonl(r.ROOT/r.c5.SUITE_REL));execution=list(r.c4.jsonl(r.ROOT/r.c4.DATA_REL/'execution_trial_manifest_v1.jsonl'))
        a=builder.select_canary(suite,execution);b=builder.select_canary(list(reversed(suite)),execution)
        self.assertEqual(a,b);self.assertEqual(len({x['trial_id'] for x in a}),8)
        self.assertEqual({x['pass_id'] for x in a},{p[0] for p in r.p.PASSES});self.assertEqual({x['selection_reason'] for x in a},{'balanced_core','context_stress','length_imbalance_stress'})
        self.assertTrue(all(x['scientific_use'] is False and x['canary_only'] for x in a))
    def test_builder_does_not_read_scientific_manifest(self):
        source=(r.ROOT/'scripts/build_maideup_pairwise_primary_v1_production_calls.py').read_text()
        self.assertNotIn('scientific_trial_manifest',source);self.assertNotIn('raw_decoded_response',source)
    def test_32_real_job_units_and_boundaries(self):
        rows=list(r.c4.jsonl(r.ROOT/r.UNIT_REL));self.assertEqual(len(rows),32)
        for i,row in enumerate(rows):
            self.assertEqual(set(row),r.UNIT_FIELDS);self.assertEqual(row['expected_calls'],9599);self.assertEqual(row['pass_order'],i//8+1);self.assertEqual(row['backend_id'],r.c4.BACKENDS[i%8])

if __name__=='__main__':unittest.main()
