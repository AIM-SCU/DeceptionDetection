import copy
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import analyze_maideup_pairwise_primary_v1 as a
import maideup_pairwise_primary_v1_analysis_contract as c

class AccountingTests(unittest.TestCase):
    def setUp(self):
        self.path=c.ROOT/c.FIXTURES/'mixed/composition.json';self.original=c.r.c4.read_json
    def mutate(self,transform,target=None):
        target=self.path if target is None else target
        def read(path):
            data=self.original(path)
            if Path(path)==target:data=copy.deepcopy(data);transform(data)
            return data
        return patch.object(c.r.c4,'read_json',side_effect=read)
    def refuse(self,transform):
        with self.mutate(transform),self.assertRaises(c.r.p.ProtocolError):a.load_chain(self.path,True)
    def test_complete_synthetic_chain_accounts_all_judges_passes(self):
        pairs,report=a.load_chain(self.path,True);self.assertEqual(len(pairs),8);self.assertEqual(report['terminal_calls'],256);self.assertEqual(set(report['calls_per_judge'].values()),{32})
    def test_only_P1_refused_before_terminal_parsing(self):
        with self.mutate(lambda d:d.update(passes=d['passes'][:1])),patch.object(a,'semantic',side_effect=AssertionError('parsed partial outcomes')),self.assertRaises(c.r.p.ProtocolError):a.load_chain(self.path,True)
    def test_P1_P2_refused(self):self.refuse(lambda d:d.update(passes=d['passes'][:2]))
    def test_missing_fourth_receipt(self):self.refuse(lambda d:d['passes'][3].update(receipt_path=str(c.FIXTURES/'absent.json')))
    def test_wrong_pass_order(self):self.refuse(lambda d:d.update(passes=list(reversed(d['passes']))))
    def test_missing_composition(self):
        with self.assertRaises(FileNotFoundError):a.load_chain(c.ROOT/c.FIXTURES/'absent.json',True)
    def test_wrong_upstream(self):self.refuse(lambda d:d.update(upstream={}))
    def test_wrong_judges(self):self.refuse(lambda d:d.update(judge_ids=d['judge_ids'][:-1]))
    def test_composition_call_count(self):self.refuse(lambda d:d.update(terminal_calls=255))
    def test_receipt_not_PASS(self):
        receipt=c.safe_path(self.original(self.path)['passes'][0]['receipt_path'])
        with self.mutate(lambda d:d.update(status='FAIL'),receipt),self.assertRaises(c.r.p.ProtocolError):a.load_chain(self.path,True)
    def test_receipt_infrastructure_or_missing(self):
        receipt=c.safe_path(self.original(self.path)['passes'][0]['receipt_path'])
        for field in ('missing','terminal_infrastructure_failure','duplicate_terminal','conflicting_completed'):
            with self.mutate(lambda d:d['counts'].update({field:1}),receipt),self.assertRaises(c.r.p.ProtocolError):a.load_chain(self.path,True)
    def test_missing_duplicate_wrong_pass_indexes(self):
        original=c.r.c4.jsonl
        for kind in ('missing','duplicate','wrong_pass','conflicting'):
            def read(path):
                rows=list(original(path))
                if Path(path).name=='canonical_terminal_index_v1.jsonl':
                    if kind=='missing':rows=rows[:-1]
                    elif kind=='duplicate':rows.append(copy.deepcopy(rows[0]))
                    elif kind=='wrong_pass':rows[0]['pass_id']=c.PASSES[3]
                    else:rows[0]['terminal_record_sha256']='0'*64
                return iter(rows)
            with patch.object(c.r.c4,'jsonl',side_effect=read),self.assertRaises(c.r.p.ProtocolError):a.load_chain(self.path,True)
    def test_canary_qualification_non_scientific_rejected(self):
        trial={'review_A_source':'AI','review_B_source':'HUMAN','review_A_record_id':'AI','review_B_record_id':'HUMAN'}
        base={'parser_status':'model_valid','parsed_assignment':{'review_A':'AI GENERATED','review_B':'HUMAN'},'canary_only':False,'qualification_only':False,'scientific_use':True}
        for bad in ({'canary_only':True},{'qualification_only':True},{'scientific_use':False}):
            with self.assertRaises(c.r.p.ProtocolError):a.semantic(dict(base,**bad),trial)
    def test_invalid_has_no_semantic_prediction(self):
        row={'parser_status':'model_invalid','parsed_assignment':None,'canary_only':False,'scientific_use':True}
        self.assertEqual(set(a.semantic(row,{}).values()),{None})
        row['parsed_assignment']={'review_A':'AI GENERATED','review_B':'HUMAN'}
        with self.assertRaises(c.r.p.ProtocolError):a.semantic(row,{})
    def test_production_rejects_synthetic_composition_namespace(self):
        with self.assertRaises(c.r.p.ProtocolError):a.load_chain(self.path,False)
    def test_no_production_composition_exists(self):self.assertFalse((c.ROOT/c.COMPOSITION).exists())
    def test_parser_infrastructure_is_not_invalid(self):
        with self.assertRaises(c.r.p.ProtocolError):a.semantic({'parser_status':'infrastructure_failure','parsed_assignment':None,'canary_only':False,'scientific_use':True},{})
    def test_receipt_hash_mismatch(self):self.refuse(lambda d:d['passes'][0].update(receipt_sha256='0'*64))

if __name__=='__main__':unittest.main()
