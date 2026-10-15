from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from pairwise_primary_production_fixtures import r,CALL,start,tokens,final,failure
import reconcile_maideup_pairwise_primary_v1_production_pass as rec

class ReconciliationTests(unittest.TestCase):
    def reconcile(self,rows,canary=True):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);directory=root/'synthetic';directory.mkdir()
            rows=[dict(row,output_namespace='synthetic') for row in rows]
            ledger=r.Ledger(directory)
            for row in rows:ledger.append(row)
            ledger.close();before=ledger.path.read_bytes()
            with patch.object(r,'ROOT',root):result=rec.reconcile_unit({CALL['call_id']:CALL},directory,canary=canary,check_header=False)
            self.assertEqual(ledger.path.read_bytes(),before);return result
    def test_valid_completion(self):
        report,terminal,raw=self.reconcile([start(),tokens(),final()]);self.assertEqual(report['terminal_completed'],1);self.assertEqual(report['missing'],0);self.assertEqual(report['parser_valid'],1)
    def test_invalid_completion_is_terminal(self):
        report,_,_=self.reconcile([start(),tokens(),final(valid=False)]);self.assertEqual(report['terminal_completed'],1);self.assertEqual(report['parser_invalid'],1)
    def test_historical_infra_then_one_terminal(self):
        report,_,_=self.reconcile([start(),failure(),start(2),tokens(2),final(2)]);self.assertEqual(report['terminal_completed'],1);self.assertEqual(report['terminal_infrastructure_failure'],0)
    def test_three_infra_terminal_failure_accounting(self):
        rows=[]
        for n in (1,2,3):rows.extend([start(n),failure(n)])
        report,_,_=self.reconcile(rows);self.assertEqual(report['terminal_infrastructure_failure'],1);self.assertEqual(report['expected'],report['terminal_completed']+report['terminal_infrastructure_failure'])
    def test_missing_call_is_not_pass(self):
        report,_,_=self.reconcile([]);self.assertEqual(report['missing'],1)
    def test_duplicate_terminal_is_rejected(self):
        with self.assertRaises(r.p.ProtocolError):self.reconcile([start(),tokens(),final(),final()])
    def test_conflicting_completed_is_rejected(self):
        with self.assertRaises(r.p.ProtocolError):self.reconcile([start(),tokens(),final(),final(valid=False)])
    def test_canary_never_counts_as_production(self):
        with self.assertRaises(r.p.ProtocolError):self.reconcile([start(),tokens(),final()],canary=False)
    def test_wrong_pass_is_rejected(self):
        with self.assertRaises(r.p.ProtocolError):self.reconcile([dict(start(),pass_id='P2_O2R1')])
    def test_terminal_index_is_deterministic_and_source_bound(self):
        row=final();a=rec.index_row(CALL['call_id'],row);self.assertEqual(a,rec.index_row(CALL['call_id'],row));self.assertEqual(a['raw_response_sha256'],row['raw_response_sha256'])
    def test_synthetic_receipt_cannot_unlock_production(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,'ROOT',Path(tmp)):
            path=r.ROOT/r.PRODUCTION_REL/'P1_O1R1/reconciliation/pass_reconciliation_receipt_v1.json'
            r.exclusive_json(path,{'scope':'CANARY_ONLY','status':'PASS','counts':{'terminal_completed':76792}})
            with self.assertRaises(r.p.ProtocolError):rec.validate_prior_receipt('P1_O1R1')
    def test_synthetic_receipt_creation_and_index_hash(self):
        counts,terminal,inventory=self.reconcile([start(),tokens(),final()])
        with tempfile.TemporaryDirectory() as tmp:
            receipt=rec.nonproduction_receipt(terminal,counts,inventory,Path(tmp),'SYNTHETIC')
            self.assertEqual(receipt['scope'],'SYNTHETIC');self.assertEqual(receipt['accounted'],1)
            self.assertEqual(receipt['canonical_terminal_index_sha256'],r.c4.file_sha(Path(tmp)/'canonical_terminal_index_v1.jsonl'))
            with self.assertRaises(r.p.ProtocolError):rec.nonproduction_receipt(terminal,counts,inventory,Path(tmp),'PRODUCTION')

if __name__=='__main__':unittest.main()
