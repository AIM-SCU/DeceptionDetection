"""Hand-specified recovery and adversarial fixtures; strict-valid bypass checks."""
import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import maideup_relaxed_parser_a_v1 as a
import maideup_relaxed_parser_b_v1 as b
import maideup_pairwise_primary_v1_protocol as strict
import qualify_maideup_relaxed_parser_sensitivity_v1 as q

FIXTURES=json.loads((ROOT/'tests/fixtures/maideup_relaxed_parser_sensitivity_v1/fixtures_v1.json').read_bytes())

class SensitivityTests(unittest.TestCase):
    def test_every_fixture_original_status_and_relaxed_result(self):
        for fixture in FIXTURES:
            with self.subTest(fixture=fixture['id']):
                raw=fixture['raw_response'];original=fixture['original_parser_status']
                self.assertEqual(strict.response_record(raw)['status'],original)
                result=q.evaluate(original,fixture['strict_assignment'],raw)
                self.assertEqual(result['relaxed_status'],fixture['expected_relaxed_status'])
                self.assertEqual(result['relaxed_assignment'],fixture['expected_assignment'])
                self.assertFalse(result['disagreement'])
                if original=='model_invalid':
                    for name in ('parser_a','parser_b'):
                        parsed=result[name]
                        self.assertEqual(parsed['recoverable'],fixture['expected_relaxed_status']=='RECOVERED_VALID')
                        if parsed['recoverable']:
                            self.assertEqual(parsed['assignment'],fixture['expected_assignment'])
                            self.assertEqual(hashlib.sha256(parsed['normalized_representation'].encode()).hexdigest(),parsed['normalized_representation_sha256'])
                            if 'expected_rules' in fixture:self.assertEqual(parsed['rules_applied'],fixture['expected_rules'])
    def test_strict_valid_never_calls_recovery(self):
        original={'review_B':'HUMAN','review_A':'AI GENERATED'}
        with patch.object(a,'recover',side_effect=AssertionError('strict valid must bypass A')),patch.object(b,'recover',side_effect=AssertionError('strict valid must bypass B')):
            result=q.evaluate('model_valid',original,'this raw sentinel must never be reparsed')
        self.assertIs(result['relaxed_assignment'],original)
        self.assertEqual(list(result['relaxed_assignment']),['review_B','review_A'])
        self.assertFalse(result['recovery_invoked'])
    def test_disagreement_fails_closed(self):
        yes={'recoverable':True,'assignment':{'review_A':'HUMAN','review_B':'AI GENERATED'}}
        no={'recoverable':False,'assignment':None}
        opposite={'recoverable':True,'assignment':{'review_A':'AI GENERATED','review_B':'HUMAN'}}
        for first,second in [(yes,no),(no,yes),(yes,opposite)]:
            with patch.object(a,'recover',return_value=first),patch.object(b,'recover',return_value=second):
                result=q.evaluate('model_invalid',None,'sentinel')
            self.assertTrue(result['disagreement']);self.assertEqual(result['relaxed_status'],'UNRECOVERABLE_INVALID');self.assertIsNone(result['relaxed_assignment'])
    def test_raw_only_signature_and_no_mutated_contract(self):
        import inspect
        self.assertEqual(list(inspect.signature(a.recover).parameters),['raw'])
        self.assertEqual(list(inspect.signature(b.recover).parameters),['raw'])
        before=json.dumps(a.RULES,sort_keys=True);before_b=json.dumps(b.CONFIG,sort_keys=True)
        for fixture in FIXTURES:
            a.recover(fixture['raw_response']);b.recover(fixture['raw_response'])
        self.assertEqual(json.dumps(a.RULES,sort_keys=True),before);self.assertEqual(json.dumps(b.CONFIG,sort_keys=True),before_b)

if __name__=='__main__':unittest.main()
