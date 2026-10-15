import sys
from pathlib import Path
import unittest
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import analyze_maideup_pairwise_primary_v1 as a
import maideup_pairwise_primary_v1_analysis_contract as c
import audit_maideup_pairwise_primary_v1_analysis as independent

class MetricsTests(unittest.TestCase):
    def fixture(self,kind):return a.load_chain(c.ROOT/c.FIXTURES/kind/'composition.json',True)[0]
    def check(self,kind):
        pairs=self.fixture(kind);data,keys=a.prepare(pairs);counts=a.aggregate(data,keys)
        expected=c.r.c4.read_json(c.ROOT/c.FIXTURES/kind/'expected_counts.json')['judges']
        rows=a.observed(pairs)
        for judge in c.JUDGES:
            t=counts[('primary','ALL',judge)]
            self.assertEqual(dict(zip(a.COUNT_FIELDS,t)),expected[judge])
            row=rows[('primary','ALL',judge)]
            self.assertEqual(row['F1_AI'],row['accuracy']);self.assertEqual(row['F1_AI'],row['pairwise_accuracy'])
        return rows[('primary','ALL',c.JUDGES[0])]
    def test_perfect_correct(self):
        r=self.check('perfect_correct')
        for key in ('swap_consistency','test_retest','F1_AI','accuracy','swap_robust_accuracy'):self.assertEqual(r[key],1)
        self.assertEqual(r['D'],0);self.assertIsNone(r['directional_exact_p'])
    def test_consistent_wrong_reliability_is_not_correctness(self):
        r=self.check('consistent_wrong');self.assertEqual(r['swap_consistency'],1);self.assertEqual(r['test_retest'],1);self.assertEqual(r['F1_AI'],0);self.assertEqual(r['swap_robust_accuracy'],0)
    def test_always_A(self):
        r=self.check('always_A');self.assertEqual((r['swap_consistency'],r['D'],r['F1_AI']),(0,1,.5));self.assertEqual(r['directional_exact_p'],.125)
    def test_always_B(self):
        r=self.check('always_B');self.assertEqual((r['swap_consistency'],r['D'],r['F1_AI']),(0,-1,.5))
    def test_retest_instability(self):
        r=self.check('retest_instability');self.assertEqual(r['test_retest'],.25);self.assertEqual([r[k] for k in ('retest_R1_R2','retest_R1_R3','retest_R2_R3')],[.5,.75,.25])
    def test_invalid_patterns_and_sensitivity(self):
        r=self.check('model_invalid');self.assertEqual(r['model_invalid_calls'],8);self.assertEqual(r['model_invalid_rate'],1/3);self.assertEqual(r['F1_AI_denominator'],8);self.assertEqual(r['swap_consistency_denominator'],3);self.assertEqual(r['test_retest_denominator'],2);self.assertEqual(r['end_to_end_correctness'],2/3);self.assertEqual(r['D'],-.25)
    def test_mixed_hand_expectations(self):
        r=self.check('mixed');self.assertEqual(r['F1_AI'],5/7);self.assertEqual(r['swap_consistency'],2/3);self.assertEqual(r['test_retest'],2/3);self.assertEqual(r['D'],-1/7);self.assertEqual(r['model_invalid_rate'],3/32);self.assertEqual(r['end_to_end_correctness'],5/8)
    def test_all_invalid_undefined_not_zero(self):
        r=self.check('all_invalid');self.assertIsNone(r['F1_AI']);self.assertIsNone(r['D']);self.assertEqual(r['end_to_end_correctness'],0);self.assertEqual(r['model_invalid_rate'],1)
    def test_forced_choice_equality_all_correctness_counts(self):
        for n in range(1,21):
            for correct in range(n+1):
                t=[n,n,n,n,n,correct,correct,n-correct,0,0,n,n,n,n,n,n,n,n,n]
                r=a.summary(t,c.JUDGES[0]);expected=float(Fraction(correct,n))
                for metric in ('F1_AI','accuracy','precision_AI','recall_AI','pairwise_accuracy'):self.assertEqual(r[metric],expected)
                self.assertEqual(r['TP'],r['TN']);self.assertEqual(r['FP'],r['FN'])
    def test_exact_binomial_known_cases_and_independent_probability_ordering(self):
        for n in range(1,21):
            for k in range(n+1):self.assertEqual(a.exact_binomial(k,n-k),independent.binomial_reference(k,n-k))
        self.assertIsNone(a.exact_binomial(0,0));self.assertEqual(a.exact_binomial(0,5),.0625);self.assertEqual(a.exact_binomial(1,4),.375)
    def test_holm_eight_family_with_undefined(self):
        values=[.001,.01,.04,.2,.5,None,1,None]
        self.assertEqual(a.holm(values),[.008,.07,.24,1,1,None,1,None]);self.assertEqual(a.holm(values),independent.holm_reference(values))
    def test_swap_partition_and_complete_pair_position_identity(self):
        for kind in ('perfect_correct','consistent_wrong','always_A','always_B','mixed'):
            r=self.check(kind);n=r['swap_consistency_denominator'];self.assertEqual(sum(r[s+'_count'] for s in a.STATES),n);self.assertEqual(r['position_evaluable_pair_D'],(r['A_pref_count']-r['B_pref_count'])/n)
    def test_position_primary_includes_single_valid_orientation(self):
        r=self.check('mixed');self.assertNotEqual(r['D'],r['position_evaluable_pair_D']);self.assertEqual(r['position_evaluable_pair_D'],0)
    def test_subgroups_and_SELF_match(self):
        rows=a.observed(self.fixture('mixed'))
        self.assertEqual({k[0] for k in rows},{'primary',*a.FACETS});self.assertEqual({k[1] for k in rows if k[0]=='judge_generator_match'},{'SELF','NONSELF'})
        for key,row in rows.items():
            if key[0]!='primary':self.assertIsNone(row['directional_exact_p']);self.assertIsNone(row['directional_holm_p'])
    def test_independent_corruption_detection(self):
        ref=independent.reference_row([4,4,4,4,4,4,4,0,0,0,4,4,4,4,4,4,4,4,4],c.JUDGES[0],True)
        corrupted=dict(ref,F1_AI=.5)
        with self.assertRaises(c.r.p.ProtocolError):independent.compare(corrupted,ref)
    def test_no_main_metrics_imported_by_auditor(self):
        source=(c.ROOT/'scripts/audit_maideup_pairwise_primary_v1_analysis.py').read_text();self.assertNotIn('import analyze_maideup',source)

if __name__=='__main__':unittest.main()
