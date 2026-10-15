import ast
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from pairwise_primary_production_fixtures import r,CALL,final
import audit_maideup_pairwise_primary_v1_production_preflight as audit
import submit_maideup_pairwise_primary_v1_production_pass as submit

class PreflightTests(unittest.TestCase):
    def test_p1_no_prior_receipt(self):self.assertIsNone(submit.require_barrier('P1_O1R1'))
    def test_all_later_passes_refused_without_prior_receipt(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,'ROOT',Path(tmp)):
            for pass_id in ('P2_O2R1','P3_O1R2','P4_O1R3'):
                with self.subTest(pass_id=pass_id),self.assertRaises(r.p.ProtocolError):submit.require_barrier(pass_id)
    def test_immediate_predecessor_required(self):
        seen=[]
        for pass_id in ('P2_O2R1','P3_O1R2','P4_O1R3'):submit.require_barrier(pass_id,lambda prior:seen.append(prior))
        self.assertEqual(seen,['P1_O1R1','P2_O2R1','P3_O1R2'])
    def test_full_production_authorization_absent(self):
        with self.assertRaises(r.p.ProtocolError):submit.authorization_gate()
    def test_exact_canary_comparison_includes_invalid_outputs(self):
        row=final(valid=False);self.assertTrue(all(audit.canary_comparison(row,row).values()))
    def test_one_token_mismatch_rejected(self):
        row=final();other=dict(row,generated_continuation_token_ids=[11,248046]);self.assertFalse(all(audit.canary_comparison(row,other).values()))
    def test_raw_byte_and_input_mismatch_rejected(self):
        row=final()
        self.assertFalse(all(audit.canary_comparison(row,dict(row,raw_decoded_response=row['raw_decoded_response']+' ')).values()))
        self.assertFalse(all(audit.canary_comparison(row,dict(row,input_ids_sha256='0'*64)).values()))
    def test_production_namespace_unexpected_data_stops(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,'ROOT',Path(tmp)):
            d=r.ROOT/r.PRODUCTION_REL;d.mkdir(parents=True);(d/'attempts.jsonl').write_text('{}\n')
            with self.assertRaises(r.p.ProtocolError):audit.production_namespace_empty()
    def test_empty_production_namespace_zero(self):self.assertEqual(audit.production_namespace_empty()['production_completed_calls'],0)
    def test_slurm_mapping_concurrency_and_resources(self):
        for name in ('production','production_canary'):
            text=(r.ROOT/('slurm/run_maideup_pairwise_primary_v1_'+name+'.sbatch')).read_text()
            self.assertIn('--array=0-7%4',text);self.assertIn('--gres=gpu:ada:1',text);self.assertIn('BACKENDS=('+' '.join(r.c4.BACKENDS)+')',text)
        text=(r.ROOT/'slurm/run_maideup_pairwise_primary_v1_production.sbatch').read_text();self.assertIn('--time=08:00:00',text);self.assertNotIn('--dependency',text)
    def test_independent_auditor_does_not_import_builder_or_runner(self):
        tree=ast.parse((r.ROOT/'scripts/audit_maideup_pairwise_primary_v1_production_preflight.py').read_text())
        imports=[a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names]
        self.assertNotIn('build_maideup_pairwise_primary_v1_production_calls',imports);self.assertNotIn('run_maideup_pairwise_primary_v1_production',imports)
    def test_no_scientific_metrics_in_production_machinery(self):
        for name in ('run','reconcile','audit','submit'):
            suffix={'run':'production','reconcile':'production_pass','audit':'production_preflight','submit':'production_pass'}[name]
            text=(r.ROOT/('scripts/'+name+'_maideup_pairwise_primary_v1_'+suffix+'.py')).read_text()
            for token in ('accuracy_score','f1_score','precision_score','recall_score','swap_consistency','position_bias'):self.assertNotIn(token,text)
    def test_job_startup_inspects_only_own_ledger(self):
        chosen=[backend for backend in r.c4.BACKENDS if submit.inspect_namespace_unit(backend,'gemma3_12b')]
        self.assertEqual(chosen,['gemma3_12b']);self.assertTrue(all(submit.inspect_namespace_unit(b) for b in r.c4.BACKENDS))
        with self.assertRaises(r.p.ProtocolError):submit.inspect_namespace_unit('qwen35_9b','unknown')

if __name__=='__main__':unittest.main()
