import ast
import contextlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pairwise_primary_production_fixtures import r,runner,CALL,TRIAL,start,tokens,final,failure,state

class RuntimeTests(unittest.TestCase):
    def test_completed_valid_skip(self):
        a,b=state([start(),tokens(),final()]);self.assertEqual(r.resume_plan(a,b,{CALL['call_id']:CALL}),[])
    def test_completed_invalid_skip_and_preserve_bytes(self):
        row=final(valid=False);a,b=state([start(),tokens(),row]);self.assertEqual(r.resume_plan(a,b,{CALL['call_id']:CALL}),[]);self.assertEqual(row['raw_decoded_response'],'malformed response retained');self.assertEqual(row['parser_status'],'model_invalid')
    def test_infrastructure_retry_preserves_identity(self):
        a,b=state([start(),failure()]);self.assertEqual(r.resume_plan(a,b,{CALL['call_id']:CALL}),[(CALL['call_id'],'generate',2)])
        a,b=state([start(),failure(),start(2),tokens(2),final(2)]);self.assertEqual(b[CALL['call_id']]['decoding_seed'],CALL['decoding_seed'])
    def test_three_failures_exhausted(self):
        rows=[]
        for n in (1,2,3):rows.extend([start(n),failure(n)])
        a,b=state(rows);self.assertEqual(r.resume_plan(a,b,{CALL['call_id']:CALL}),[(CALL['call_id'],'exhausted',3)])
    def test_fourth_attempt_rejected(self):
        rows=[]
        for n in (1,2,3):rows.extend([start(n),failure(n)])
        with self.assertRaises(r.p.ProtocolError):state(rows+[start(4)])
    def test_durable_tokens_finalize_without_regeneration(self):
        a,b=state([start(),tokens()]);self.assertEqual(r.resume_plan(a,b,{CALL['call_id']:CALL}),[(CALL['call_id'],'finalize',1)])
        with self.assertRaises(r.p.ProtocolError):state([start(),tokens(),failure()])
    def test_interrupted_intent_exact_resume(self):
        a,b=state([start()]);self.assertEqual(r.resume_plan(a,b,{CALL['call_id']:CALL}),[(CALL['call_id'],'interrupted',1)])
    def test_non_infrastructure_retry_rejected(self):
        with self.assertRaises(r.p.ProtocolError):state([start(),start(2)])
    def test_duplicate_terminal_rejected(self):
        with self.assertRaises(r.p.ProtocolError):state([start(),tokens(),final(),final()])
    def test_call_order_resume(self):
        second=dict(CALL,trial_id=CALL['trial_id']+'x',call_id=CALL['call_id']+'x')
        self.assertEqual([x[0] for x in r.resume_plan({}, {},{CALL['call_id']:CALL,second['call_id']:second})],[CALL['call_id'],second['call_id']])
    def test_append_only_and_partial_line_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            ledger=r.Ledger(directory);ledger.append(start());ledger.close();path=ledger.path
            valid=path.read_bytes();path.write_bytes(valid+b'{"partial":')
            before=path.read_bytes()
            with self.assertRaises(r.p.ProtocolError):list(r.ledger_rows(directory))
            self.assertEqual(list(r.ledger_rows(directory,recover=True)),[start()]);self.assertEqual(path.read_bytes(),before)
            new=r.Ledger(directory);new.append(failure());new.close();self.assertNotEqual(new.path,path)
            self.assertEqual(path.read_bytes(),before);self.assertEqual(len(list(r.ledger_rows(directory))),2)
    def test_malformed_complete_line_is_not_recovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);(d/'attempts_000000.jsonl').write_bytes(b'{broken}\n')
            with self.assertRaises(r.p.ProtocolError):list(r.ledger_rows(d,recover=True))
    def test_exclusive_files_never_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'receipt.json';r.exclusive_json(path,{'a':1})
            with self.assertRaises(FileExistsError):r.exclusive_json(path,{'a':2})
            self.assertEqual(json.loads(path.read_text()),{'a':1})
    def test_writer_lock_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            with r.writer_lock(Path(tmp)):
                with self.assertRaises(BlockingIOError):
                    with r.writer_lock(Path(tmp)):pass
    def test_frozen_native_b1_ast_and_no_batch_sampler(self):
        tree=ast.parse((r.ROOT/r.C5_SOURCE_REL).read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='run_generation')
        branch=next(x for x in ast.walk(fn) if isinstance(x,ast.If) and ast.unparse(x.test)=='size == 1 or len(group) == 1')
        self.assertEqual(ast.dump(ast.Module(body=branch.body,type_ignores=[]),include_attributes=False),ast.dump(ast.Module(body=r.qualified_native_b1_ast(),type_ignores=[]),include_attributes=False))
        r.compiled_native_b1()
        source=(r.ROOT/'scripts/run_maideup_pairwise_primary_v1_production.py').read_text();self.assertIn('r.native_b1_generate(',source);self.assertNotIn('independent_sampling',source);self.assertNotIn('.generate(',source)
    def test_actual_native_branch_seed_reset_before_generate(self):
        class Shape:shape=(1,2)
        calls=[]
        class Cuda:
            def manual_seed(self,s):calls.append(('cuda_seed',s));self.seed=s
            def initial_seed(self):return self.seed
        class Torch:
            cuda=Cuda()
            def inference_mode(self):return contextlib.nullcontext()
            def manual_seed(self,s):calls.append(('cpu_seed',s))
        class Model:
            def generate(self,**kwargs):calls.append(('generate',kwargs));return 'native_result'
        class Adapter:_model=Model()
        kw=start()['effective_generation_kwargs'];out=r.native_b1_generate(Adapter(),Torch(),{'input_ids':Shape()},kw,CALL)
        self.assertEqual(out[0],'native_result');self.assertEqual([x[0] for x in calls],['cpu_seed','cuda_seed','generate']);self.assertEqual(out[1],[CALL['decoding_seed']])
    def test_cli_rejects_decoding_and_batch_overrides(self):
        for option in ('--temperature','--batch-size','--max-new-tokens'):
            result=subprocess.run([sys.executable,'-B',str(r.ROOT/'scripts/run_maideup_pairwise_primary_v1_production.py'),'--mode','CANARY_ONLY','--backend','qwen35_9b',option,'2'],capture_output=True)
            self.assertEqual(result.returncode,2)
    def test_canary_namespace_is_distinct(self):
        c=runner.output_directory('qwen35_9b',None,'CANARY_ONLY');p=runner.output_directory('qwen35_9b','P1_O1R1','PRODUCTION');self.assertNotEqual(c,p)
        with self.assertRaises(r.p.ProtocolError):runner.output_directory('qwen35_9b',None,'CANARY_ONLY',override=p)
    def test_wrong_seed_input_fingerprint_rejected(self):
        for field,value in [('applied_seed',0),('model_fingerprint_sha256','0'*64),('batch_size',2)]:
            with self.subTest(field=field),self.assertRaises(r.p.ProtocolError):state([start(),dict(tokens(),**{field:value})])
        with self.assertRaises(r.p.ProtocolError):r.validate_attempt(tokens(),CALL,{'input_ids_sha256':'0'*64,'input_token_count':100,'attention_mask_sha256':'2'*64})
    def test_allocation_guard_precedes_loading(self):
        with patch.dict('os.environ',{},clear=True),patch.object(runner.q5,'load_adapter') as load:
            with self.assertRaises(r.p.ProtocolError):runner.run('qwen35_9b',None,'CANARY_ONLY')
            load.assert_not_called()
    def test_blind_review_resolution_and_exact_prompt_hash(self):
        keys={TRIAL['review_A_blind_key'],TRIAL['review_B_blind_key']}
        reviews={x['blind_review_key']:x for x in r.c4.jsonl(r.ROOT/r.c4.DATA_REL/'blind_review_store_v1.jsonl') if x['blind_review_key'] in keys}
        messages=r.p.messages_for_execution(TRIAL,reviews)
        self.assertEqual(len(messages),1);self.assertEqual(messages[0]['role'],'user');self.assertEqual(r.p.prompt_hashes(messages),(TRIAL['user_content_sha256'],TRIAL['messages_sha256']))
        with self.assertRaises(r.p.ProtocolError):r.p.messages_for_execution(TRIAL,{})
    def test_startup_fingerprint_mismatch_aborts_before_load(self):
        calls=[dict(CALL,call_id=CALL['call_id']+str(n),trial_id=CALL['trial_id']+str(n)) for n in range(8)]
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner.q5,'allocation_guard'),patch.object(r,'verify_upstream'),patch.object(r,'verify_contract'),patch.object(runner,'output_directory',return_value=Path(tmp)),patch.object(r,'calls_for',return_value=iter(calls)),patch.object(r,'native_reference_inputs',return_value={x['trial_id']:{} for x in calls}),patch.object(runner.q5,'verify_fingerprint',return_value={'backend_fingerprint_sha256':'0'*64}),patch.object(runner.q5,'load_adapter') as load:
            with self.assertRaises(r.p.ProtocolError):runner.run('qwen35_9b',None,'CANARY_ONLY')
            load.assert_not_called()
    def test_checkpoint5_flat_input_hash_and_nested_mask_hash(self):
        class Tensor:
            def __init__(self,data):self.data=data
            def __getitem__(self,index):return Tensor(self.data[index])
            def detach(self):return self
            def cpu(self):return self
            def tolist(self):return self.data
        inputs={'input_ids':Tensor([[10,20,30]]),'attention_mask':Tensor([[1,1,1]])}
        length,ids_sha,mask_sha=runner.native_input_identity(inputs)
        self.assertEqual(length,3);self.assertEqual(ids_sha,runner.q5.values_hash([10,20,30]));self.assertNotEqual(ids_sha,runner.q5.tensor_hash(inputs['input_ids']));self.assertEqual(mask_sha,runner.q5.tensor_hash(inputs['attention_mask']))
    def test_unsupported_mode_is_rejected_before_allocation(self):
        with patch.object(runner.q5,'allocation_guard') as guard:
            with self.assertRaises(r.p.ProtocolError):runner.run('qwen35_9b','P1_O1R1','UNKNOWN')
            guard.assert_not_called()
    def test_canary_attempt_identity_distinct_from_production(self):
        self.assertNotEqual(r.attempt_identity(CALL['call_id'],1,True),r.attempt_identity(CALL['call_id'],1,False))

if __name__=='__main__':unittest.main()
