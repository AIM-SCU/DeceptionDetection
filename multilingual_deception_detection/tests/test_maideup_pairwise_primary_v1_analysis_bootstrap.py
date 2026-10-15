from collections import Counter
import inspect
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import analyze_maideup_pairwise_primary_v1 as a
import maideup_pairwise_primary_v1_analysis_contract as c

class BootstrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.pairs=a.load_chain(c.ROOT/c.FIXTURES/'mixed/composition.json',True)[0]
    def test_default_10000(self):self.assertEqual(inspect.signature(a.bootstrap).parameters['replicates'].default,10000)
    def test_frozen_seed_hash_contract(self):
        import hashlib
        digest=hashlib.sha256(c.SEED_PAYLOAD.encode()).digest();self.assertEqual(c.SEED,int.from_bytes(digest[:8],'big')&0x7fffffffffffffff)
    def test_deterministic_bootstrap(self):
        first=a.bootstrap(self.pairs,20,test_only=True);second=a.bootstrap(self.pairs,20,test_only=True)
        self.assertEqual(c.r.canonical(first),c.r.canonical(second))
    def test_stratum_sizes_and_whole_pairs(self):
        wanted=Counter((p['language'],p['sentiment'],p['assigned_generator']) for p in self.pairs)
        for sample in a.resamples(self.pairs,20):
            self.assertEqual(Counter((self.pairs[i]['language'],self.pairs[i]['sentiment'],self.pairs[i]['assigned_generator']) for i in sample),wanted)
            for i in sample:
                self.assertEqual(set(self.pairs[i]['judges']),set(c.JUDGES))
                for x in self.pairs[i]['judges'].values():self.assertEqual(set(x),set(c.PASSES))
    def test_same_weight_all_judges_four_trials(self):
        data,keys=a.prepare(self.pairs);sample=[0,0,1,1,2,2,3,3];totals=a.aggregate(data,keys,Counter(sample))
        for j in c.JUDGES:self.assertEqual(totals[('primary','ALL',j)][0],8)
        for j in c.JUDGES:self.assertEqual(totals[('primary','ALL',j)][1:5],[8]*4)
    def test_paired_delta_same_replicates(self):
        boot=a.bootstrap(self.pairs,30,test_only=True,comparisons=[(c.JUDGES[0],c.JUDGES[2],'F1_AI')])
        row=boot['paired_differences'][0];self.assertEqual((row['lower'],row['upper']),(0,0));self.assertEqual(row['defined_replicates'],30)
        self.assertEqual(a.paired_delta([.2,None,.8],[.1,.2,.3]),[.1,None,.5])
    def test_undefined_all_invalid_no_zero_imputation(self):
        pairs=a.load_chain(c.ROOT/c.FIXTURES/'all_invalid/composition.json',True)[0];boot=a.bootstrap(pairs,12,test_only=True)
        row=next(r for r in boot['intervals'] if r['facet']=='primary' and r['metric']=='F1_AI')
        self.assertEqual((row['defined_replicates'],row['undefined_replicates']),(0,12));self.assertIsNone(row['lower']);self.assertIsNone(row['upper']);self.assertEqual(row['reason'],'NO_DEFINED_REPLICATES')
    def test_subgroup_undefined_resamples_are_counted(self):
        boot=a.bootstrap(self.pairs,80,test_only=True)
        self.assertTrue(any(r['undefined_replicates']>0 for r in boot['intervals'] if r['facet']=='city_name'))
        for r in boot['intervals']:self.assertEqual(r['defined_replicates']+r['undefined_replicates'],80)
    def test_production_override_refused(self):
        with self.assertRaises(c.r.p.ProtocolError):a.bootstrap(self.pairs,2)
        with self.assertRaises(c.r.p.ProtocolError):a.bootstrap(self.pairs,10000,seed=1)
    def test_percentile_interpolation(self):self.assertEqual(a.percentile([0,10],.025),.25);self.assertIsNone(a.percentile([],.5))
    def test_subgroups_use_same_global_samples(self):
        data,keys=a.prepare(self.pairs)
        for sample in a.resamples(self.pairs,5):
            totals=a.aggregate(data,keys,Counter(sample))
            for j in c.JUDGES:
                self.assertEqual(sum(v[0] for key,v in totals.items() if key[0]=='language' and key[2]==j),totals[('primary','ALL',j)][0])

if __name__=='__main__':unittest.main()
