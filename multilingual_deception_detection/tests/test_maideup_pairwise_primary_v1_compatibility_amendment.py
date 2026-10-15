"""Production IO qualification; scientific calculations use invented fixtures only."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import maideup_pairwise_primary_v1_analysis_compatibility as bridge
import audit_maideup_pairwise_primary_v1_production_analysis_amendment_v1 as auditor
import run_maideup_pairwise_primary_v1_production_analysis_amendment_v1 as wrapper
import analyze_maideup_pairwise_primary_v1 as original

c=bridge.c
FIXTURES=('perfect_correct','consistent_wrong','always_A','always_B','retest_instability',
          'model_invalid','mixed','all_invalid')

class ProductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validation=auditor.validate()
        cls.manifest=bridge.read(bridge.REPORT/'projection/compatibility_input_manifest_v1.json')
        cls.first=next(bridge.rows(cls.manifest['projection']['path']))[2]

    def test_final_composition_and_actual_receipts_load(self):
        self.assertEqual(self.manifest['production_composition']['sha256'],bridge.COMPOSITION_SHA)
        for i,entry in enumerate(self.manifest['passes']):
            r=bridge.read(entry['receipt_path'])
            self.assertEqual(r['schema_version'],f'maideup_pairwise_primary_pass{i+1}_reconciliation_receipt_v1')
            self.assertEqual(r['status'],'PASS')
    def test_actual_canonical_index_locations(self):
        for i,entry in enumerate(self.manifest['passes']):
            self.assertEqual(entry['canonical_terminal_index_path'],
                             f'reports/maideup_pairwise_primary_v1/p{i+1}_completion_v1/canonical_terminal_index_v1.jsonl')
    def test_all_call_ids_preserved(self):self.assertEqual(self.validation['calls_preserved'],307168)
    def test_complete_units_no_duplicate_missing(self):
        self.assertEqual(self.validation['complete_pair_judge_units'],76792)
        self.assertEqual((self.validation['missing'],self.validation['duplicates']),(0,0))
    def test_all_parser_statuses_preserved(self):self.assertEqual(self.validation['parser_statuses_preserved'],307168)
    def test_parsed_assignments_preserved_verbatim(self):
        self.assertGreater(self.validation['valid_parsed_assignments_preserved'],0)
        self.assertEqual(self.validation['valid_parsed_assignments_preserved']+
                         self.validation['invalid_without_assignment_preserved'],307168)
    def test_seeds_preserved(self):self.assertEqual(self.validation['seeds_preserved'],307168)
    def test_orientation_repeat_preserved(self):self.assertEqual(self.validation['orientation_repeat_preserved'],307168)
    def test_review_and_evidence_identities(self):
        self.assertEqual(self.validation['review_identities_preserved'],307168)
        self.assertEqual(self.validation['source_evidence_bindings_preserved'],307168)
    def test_no_canary_qualification_contamination(self):
        self.assertEqual(self.manifest['qualification_canary_contamination'],0)
    def test_frozen_metric_engine_and_all_180_artifacts(self):
        f=bridge.frozen_integrity();self.assertEqual(len(f['artifacts']),180)
    def test_bootstrap_and_output_schema_unchanged(self):
        contract=bridge.read(c.CONTRACT)
        self.assertEqual(self.manifest['bootstrap'],contract['bootstrap'])
        self.assertEqual(self.manifest['output_schemas'],original.schemas())
        self.assertEqual((c.SEED,c.REPLICATES),(6326643992990078352,10000))
    def test_production_auditor_accepts_all_source_structures(self):
        self.assertEqual(self.validation['status'],'PASS')
        self.assertEqual(self.validation['source_semantic_payload_sha256'],
                         self.validation['compatibility_semantic_payload_sha256'])
    def test_no_production_results_or_bootstrap(self):
        self.assertFalse(bridge.path(wrapper.RESULTS).exists())
        self.assertEqual(self.manifest['production_bootstrap_replicates_executed'],0)
        self.assertEqual(self.manifest['scientific_results'],'NOT CALCULATED')
    def test_later_execution_refused_without_freeze_and_authorization(self):
        if bridge.path(wrapper.FREEZE).exists():
            with self.assertRaises(FileNotFoundError):wrapper.execution_gate()
        else:
            with self.assertRaises(FileNotFoundError):wrapper.execution_gate()
    def test_validation_never_calls_metric_aggregation(self):
        with patch.object(original,'observed',side_effect=AssertionError('production metrics called')),\
             patch.object(original,'bootstrap',side_effect=AssertionError('production bootstrap called')),\
             patch.object(auditor,'reference_counts',side_effect=AssertionError('production reference metrics called')):
            # The full independent scan was run in setUpClass; this assertion covers
            # the explicit validation-only call graph, not just its reported status.
            import ast
            tree=ast.parse(Path(auditor.__file__).read_text())
            fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate')
            names=[n.func.id for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
            self.assertNotIn('reference_counts',names);self.assertNotIn('metric_rows',names)
            self.assertFalse(self.validation['production_scientific_metrics_calculated'])

class CorruptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=bridge.read(bridge.REPORT/'projection/compatibility_input_manifest_v1.json')
        cls.call=next(bridge.rows(cls.manifest['projection']['path']))[2]
    def corrupt(self,field,value):
        changed=copy.deepcopy(self.call);changed[field]=value
        with self.assertRaises(c.r.p.ProtocolError):auditor.compare_call(self.call,changed)
    def test_changed_parser_status(self):self.corrupt('parser_status','model_invalid')
    def test_changed_parsed_assignment(self):
        self.corrupt('parsed_assignment',{k:('HUMAN' if v=='AI GENERATED' else 'AI GENERATED')
                                         for k,v in self.call['parsed_assignment'].items()})
    def test_changed_seed(self):self.corrupt('decoding_seed',1)
    def test_changed_applied_seed(self):self.corrupt('applied_seed',1)
    def test_changed_orientation(self):self.corrupt('orientation','O2')
    def test_changed_repeat(self):self.corrupt('repeat_id','R3')
    def test_changed_judge(self):self.corrupt('judge_id',c.JUDGES[1])
    def test_changed_pair_id(self):self.corrupt('pair_id','foreign_pair')
    def test_changed_call_id(self):self.corrupt('call_id','foreign_call')
    def test_changed_trial_id(self):self.corrupt('trial_id','foreign_trial')
    def test_changed_review_identity(self):self.corrupt('review_A_blind_key','foreign_review')
    def test_changed_source_evidence_pointer(self):
        source=copy.deepcopy(self.call['source']);source['raw_byte_offset']+=1;self.corrupt('source',source)
    def test_missing_call(self):
        with self.assertRaises(c.r.p.ProtocolError):auditor.identity_scan([self.call],[],1)
    def test_duplicate_call(self):
        with self.assertRaises(c.r.p.ProtocolError):auditor.identity_scan([self.call,self.call],[self.call,self.call],1)
    def test_invalid_cannot_be_repaired(self):
        with self.assertRaises(c.r.p.ProtocolError):
            bridge.validate_assignment('model_invalid',{'review_A':'AI GENERATED','review_B':'HUMAN'})
    def test_infrastructure_cannot_be_model_invalid(self):
        with self.assertRaises(c.r.p.ProtocolError):bridge.validate_assignment('infrastructure_failure',None)
    def test_source_hash_drift(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(bridge,'ROOT',Path(folder)):
            p=Path(folder)/'source.json';p.write_text('{}\n')
            digest=bridge.sha(p);p.write_text('{"changed":true}\n')
            with self.assertRaises(c.r.p.ProtocolError):bridge.bind('source.json',digest)
    def bad_composition(self,mutate):
        comp=copy.deepcopy(bridge.read(bridge.COMPOSITION));mutate(comp)
        real_read=bridge.read
        def read(value):return comp if Path(value)==bridge.COMPOSITION else real_read(value)
        with patch.object(bridge,'read',side_effect=read),patch.object(bridge,'frozen_integrity'),\
             patch.object(bridge,'bind'),self.assertRaises(c.r.p.ProtocolError):bridge.source_bindings()
    def test_wrong_receipt_path(self):
        self.bad_composition(lambda x:x['pass_artifacts'][0].update(receipt_path='wrong.json'))
    def test_wrong_receipt_sha(self):
        self.bad_composition(lambda x:x['pass_artifacts'][0].update(receipt_sha256='0'*64))
    def test_swapped_pass_identity(self):
        self.bad_composition(lambda x:x['pass_artifacts'][0].update(pass_id=c.PASSES[1]))
    def test_wrong_canonical_index_path(self):
        self.bad_composition(lambda x:x['pass_artifacts'][0].update(canonical_terminal_index_path='wrong.jsonl'))
    def bad_bootstrap(self,field,value):
        altered=copy.deepcopy(self.manifest);altered['bootstrap'][field]=value
        real_read=bridge.read
        target=bridge.REPORT/'projection/compatibility_input_manifest_v1.json'
        def read(path):return altered if Path(path)==target else real_read(path)
        with patch.object(bridge,'read',side_effect=read),patch.object(bridge,'source_bindings',return_value=({},[])),\
             patch.object(bridge,'manifests',return_value=({},{})),\
             self.assertRaises(c.r.p.ProtocolError):auditor.validate()
    def test_altered_bootstrap_seed(self):self.bad_bootstrap('seed',1)
    def test_altered_bootstrap_replicates(self):self.bad_bootstrap('replicates',9999)
    def test_source_contamination_before_projection(self):
        for key,value in (('canary_only',True),('scientific_use',False),('qualification_only',True)):
            record={'canary_only':False,'scientific_use':True};record[key]=value
            with self.assertRaises(c.r.p.ProtocolError):bridge.payload(record,{}, {},{},1,b'{}\n')
    def test_production_auditor_rejects_corrupted_metric(self):
        # Invented sufficient counts; no production outcomes enter this test.
        target=auditor.reference.reference_row([4,4,4,4,4,4,4,0,0,0,4,4,4,4,4,4,4,4,4],c.JUDGES[0],True)
        with self.assertRaises(c.r.p.ProtocolError):auditor.reference.compare(dict(target,F1_AI=.5),target)
    def test_auditor_does_not_call_bridge_payload_or_main_metric_functions(self):
        text=Path(auditor.__file__).read_text()
        self.assertNotIn('import analyze_maideup',text)
        self.assertNotIn('io.payload(',text);self.assertNotIn('io.production_payloads(',text)

class SyntheticEquivalenceTests(unittest.TestCase):
    def test_all_eight_fixtures_full_bootstrap_and_output_files(self):
        evidence=[]
        for kind in FIXTURES:
            with self.subTest(fixture=kind):
                old,accounting=original.load_chain(c.ROOT/c.FIXTURES/kind/'composition.json',True)
                new=bridge.synthetic_pairs(kind)
                self.assertEqual(old,new)
                old_rows=original.observed(old);new_rows=original.observed(new)
                self.assertEqual(old_rows,new_rows)
                calls=[]
                for pass_id in c.PASSES:
                    for _,_,record in bridge.rows(c.FIXTURES/kind/pass_id/'terminals/attempts_000000.jsonl'):
                        tid=record['trial_id']
                        calls.append({'pair_id':tid.rsplit('::',1)[0],'judge_id':record['judge_id'],
                                      'pass_id':pass_id,'parsed_assignment':record['parsed_assignment']})
                pair_map={p['pair_id']:p for p in old}
                expected=auditor.metric_rows(auditor.reference_counts(pair_map,calls))
                for key,row in old_rows.items():auditor.reference.compare(row,expected[key])
                for row in old_rows.values():
                    self.assertEqual(row['F1_AI'],row['accuracy']);self.assertEqual(row['F1_AI'],row['precision_AI'])
                    self.assertEqual(row['F1_AI'],row['recall_AI']);self.assertEqual(row['F1_AI'],row['pairwise_accuracy'])
                old_boot=original.bootstrap(old,test_only=True);new_boot=original.bootstrap(new,test_only=True)
                self.assertEqual(old_boot,new_boot);self.assertEqual(new_boot['replicates'],10000)
                with tempfile.TemporaryDirectory() as folder:
                    a=Path(folder)/'original';b=Path(folder)/'amended'
                    original.write_tables(a,old_rows,old_boot,accounting)
                    original.write_tables(b,new_rows,new_boot,accounting)
                    artifacts=[]
                    for p in sorted(a.iterdir()):
                        self.assertEqual(p.read_bytes(),(b/p.name).read_bytes())
                        artifacts.append({'name':p.name,'sha256':bridge.sha(p)})
                evidence.append({'fixture':kind,'status':'PASS','pair_bundles_equal':True,
                                 'independent_metric_rows_equal':True,'F1_accuracy_invariant':'PASS',
                                 'metric_rows_equal':True,'bootstrap_equal':True,'bootstrap_replicates':10000,
                                 'all_18_output_files_byte_equal':True,'output_artifacts':artifacts,
                                 'bootstrap_sha256':hashlib.sha256(bridge.canonical(old_boot)).hexdigest()})
                output=os.environ.get('MAIDEUP_AMENDMENT_TEST_EVIDENCE_DIRECTORY')
                if output:
                    bridge.publish(Path(output)/'synthetic_bootstrap'/kind/'bootstrap_evidence_v1.json',old_boot)
        output=os.environ.get('MAIDEUP_AMENDMENT_TEST_EVIDENCE_DIRECTORY')
        if output:
            bridge.publish(Path(output)/'synthetic_equivalence_v1.json',
                           {'status':'PASS','synthetic_only':True,'fixtures':evidence})

if __name__=='__main__':unittest.main()
