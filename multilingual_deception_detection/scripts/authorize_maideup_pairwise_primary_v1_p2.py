#!/usr/bin/env python3
"""Authorize only P2 after outcome-free checks; never submit or run generation."""
import ast
from collections import Counter
import hashlib
import os
from pathlib import Path

import maideup_pairwise_primary_v1_analysis_contract as c

r = c.r
PASS = 'P2_O2R1'
REPORT = Path('reports/maideup_pairwise_primary_v1/p2_production_authorization_v1')
AUTH = c.CONFIG / 'production_authorization_p2_v1.json'
GATE = c.CONFIG / 'production_submission_authorization_v1.json'
PROPOSED_GATE = REPORT / 'production_submission_authorization_p2_v1.json'
P1_GATE = REPORT / 'production_submission_authorization_p1_snapshot_v1.json'
P1_AUTH = c.CONFIG / 'production_authorization_v1.json'
P1_RECEIPT = r.PRODUCTION_REL / 'P1_O1R1/reconciliation/pass1_reconciliation_receipt_v1.json'
P1_RECEIPT_SHA = '9ce377e4d71db15e473336fcc1a181c381bf6910cac7e8b1ed93558703a7458f'
P1_EVIDENCE = {
    'raw_output_inventory': '6ba90074cacaa66a371f55e67cb1a54952fe6bf1c4aeb82604e6688a5f37d1bf',
    'canonical_terminal_index': 'b8668b8870a1d04f4f7ea0c772c87e41ec529b8b34b1206a9a2cfbb51faa962a',
    'independent_audit': '9c2aa0a35d317d19350d411b50222551876991aa8efd2b4a9573c1f2bca12b28',
}
EXPECTED = dict(c.UPSTREAM, **{
    str(c.FREEZE): 'dafcd3533d93945cf15477af1f7794567476b98b93f54804ee9e1f75a71e5237',
    str(P1_AUTH): 'c66b86633050685321ee3157ac5a10026abd68b477291a716816601d18f95d97',
    str(r.CONTRACT_REL): 'db297573955cac6859c4309f3560b3ba4f7fe4a29c6272f1d6d1d259fd118c5c',
})
SCOPE = {'P1_O1R1': False, PASS: True, 'P3_O1R2': False, 'P4_O1R3': False}
RUNTIME_PATHS = (r.CONTRACT_REL, Path('scripts/run_maideup_pairwise_primary_v1_production.py'),
                 Path('slurm/run_maideup_pairwise_primary_v1_production.sbatch'),
                 Path('scripts/submit_maideup_pairwise_primary_v1_production_pass.py'))


def sha(path):
    return r.c4.file_sha(r.ROOT / path)


def verify_p1_chain():
    for path, expected in EXPECTED.items():
        r.require(sha(path) == expected, 'STOP: frozen identity drift: ' + path)
    r.require(sha(P1_RECEIPT) == P1_RECEIPT_SHA, 'STOP: P1 receipt drift')
    receipt = r.c4.read_json(r.ROOT / P1_RECEIPT)
    r.require(receipt['status'] == 'PASS' and receipt['scope'] == 'PRODUCTION' and receipt['pass_id'] == 'P1_O1R1', 'P1 receipt identity')
    r.require(receipt['experiment_id'] == r.p.EXPERIMENT_ID and receipt['production_version'] == r.VERSION, 'P1 experiment/version')
    r.require(receipt['expected_calls'] == receipt['terminal_completed_calls'] == 76792 and receipt['terminal_infrastructure_failures'] == 0, 'P1 receipt totals')
    for key in ('terminal_infrastructure_failure', 'missing', 'duplicate_terminal', 'conflicting_completed', 'wrong_pass', 'wrong_judge', 'wrong_seed', 'wrong_fingerprint', 'wrong_prompt_input'):
        r.require(receipt['counts'][key] == 0, 'P1 unresolved accounting: ' + key)
    r.require(receipt['counts']['expected'] == receipt['counts']['terminal_completed'] == 76792, 'P1 ledger counts')
    for name, expected in P1_EVIDENCE.items():
        r.require(receipt[name + '_sha256'] == expected and sha(receipt[name + '_path']) == expected, 'P1 reconciliation evidence drift: ' + name)
    audit = r.c4.read_json(r.ROOT / receipt['independent_audit_path'])
    r.require(audit['status'] == 'PASS' and audit['pass_id'] == 'P1_O1R1' and audit['counts'] == receipt['counts'], 'P1 independent audit')
    r.require(audit['terminal_index_rows'] == 76792 and audit['retry_policy_violations'] == audit['corrupt_unreadable_records'] == audit['provenance_mismatches'] == audit['qualification_canary_contamination'] == 0, 'P1 independent findings')
    r.require(sha('scripts/audit_maideup_pairwise_primary_v1_p1_completion.py') == receipt['independent_audit_script_sha256'], 'P1 auditor drift')
    for item in r.c4.read_json(r.ROOT / receipt['raw_output_inventory_path'])['files']:
        r.require(sha(item['path']) == item['sha256'] and (r.ROOT / item['path']).stat().st_size == item['byte_size'], 'P1 raw evidence drift: ' + item['path'])
    original = r.c4.read_json(r.ROOT / P1_AUTH)
    r.require(original['status'] == 'AUTHORIZED_P1_ONLY' and original['authorized_passes'] == ['P1_O1R1'], 'original P1 authorization')
    r.require((r.ROOT / P1_AUTH.with_suffix('.sha256')).read_text().split()[0] == sha(P1_AUTH), 'original detached authorization')
    for item in original['bindings']:
        r.require(sha(item['path']) == item['sha256'], 'original authorization binding drift: ' + item['path'])
    r.require(receipt['authorization_sha256'] == sha(P1_AUTH) and sha(receipt['submission_receipt_path']) == receipt['submission_receipt_sha256'], 'P1 authorization/submission binding')
    r.require(sha('reports/maideup_pairwise_primary_v1/final_production_authorization_v1/independent_authorization_audit_v1.json') == receipt['authorization_audit_sha256'], 'original P1 authorization audit drift')
    r.require(sha(receipt['qualified_reconciliation_receipt_path']) == receipt['qualified_reconciliation_receipt_sha256'], 'qualified P1 receipt drift')
    c.verify_upstream()
    c.verify_freeze()  # Only opaque hashes; no scientific analysis.
    return receipt, dict(EXPECTED)


def empty_p2():
    directory = r.ROOT / r.PRODUCTION_REL / PASS
    files = [x for x in directory.rglob('*') if x.is_file()] if directory.exists() else []
    r.require(not files, 'STOP: unexpected P2 production files; no content inspected')
    for suffix in ('submission_intent_v1.json', 'submission_response_v1.json'):
        r.require(not (r.ROOT / r.PRODUCTION_REL / 'submissions' / (PASS + '_' + suffix)).exists(), 'STOP: P2 submission already attempted')
    return {'completed_calls': 0, 'attempt_records': 0, 'production_files': 0,
            'output_namespace': str(r.PRODUCTION_REL / PASS), 'outcome_content_inspected': False}


def validate_swap_call(first, second):
    r.require(first['pass_id'] == 'P1_O1R1' and second['pass_id'] == PASS, 'swap pass identity')
    r.execution_for_call(first)
    r.execution_for_call(second)
    allowed_changes = {'call_id', 'trial_id', 'pass_id', 'pass_order', 'orientation',
                       'review_A_blind_key', 'review_B_blind_key',
                       'review_A_rendered_review_sha256', 'review_B_rendered_review_sha256',
                       'messages_sha256', 'user_content_sha256'}
    for key in r.CALL_FIELDS - allowed_changes:
        r.require(first[key] == second[key], 'non-swap scientific drift: ' + key)
    for suffix in ('blind_key', 'rendered_review_sha256'):
        r.require(second['review_A_' + suffix] == first['review_B_' + suffix] and
                  second['review_B_' + suffix] == first['review_A_' + suffix], 'exact swap mismatch: ' + suffix)
    r.require(first['repeat_id'] == second['repeat_id'] == 'R1' and first['decoding_seed'] == second['decoding_seed'], 'common R1 seed')


def controls():
    trials = {x['trial_id']: x for x in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'execution_trial_manifest_v1.jsonl') if x['pass_id'] in ('P1_O1R1', PASS)}
    r.require(len(trials) == 19198, 'P1/P2 frozen trial universe')
    seeds = {x['pair_id']: x['seed_R1'] for x in r.c4.jsonl(r.ROOT / r.c4.PAIR_REL)}
    reviews = {x['blind_review_key']: x for x in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'blind_review_store_v1.jsonl')}
    for trial in trials.values():
        r.p.messages_for_execution(trial, reviews)
    del reviews
    first_calls, seen, judges = {}, set(), Counter()
    proof = hashlib.sha256()
    for row in r.c4.jsonl(r.ROOT / r.CALL_REL):
        if row['pass_id'] not in ('P1_O1R1', PASS):
            continue
        r.require(r.execution_for_call(row) == trials.get(row['trial_id']), 'frozen execution/call mismatch')
        r.require(not set(row) & r.FORBIDDEN, 'execution blinding')
        r.require(row['decoding_seed'] == seeds[row['pair_id']], 'frozen seed_R1 mismatch')
        key = row['pair_id'], row['judge_id']
        if row['pass_id'] == 'P1_O1R1':
            r.require(key not in first_calls, 'duplicate P1 call')
            first_calls[key] = row
            continue
        r.require(row['call_id'] not in seen and key in first_calls, 'duplicate/unmatched P2 call')
        first = first_calls[key]
        validate_swap_call(first, row)
        r.require(row['orientation'] == 'O2' and row['pass_order'] == 2, 'P2 trial contamination')
        seen.add(row['call_id'])
        judges[row['judge_id']] += 1
        proof.update(r.canonical({'p1_call_id': first['call_id'], 'p2_call_id': row['call_id'],
                                 'seed_R1': row['decoding_seed'], 'review_A_blind_key': row['review_A_blind_key'],
                                 'review_B_blind_key': row['review_B_blind_key']}))
    r.require(len(first_calls) == len(seen) == 76792 and set(judges) == set(c.JUDGES) and set(judges.values()) == {9599}, 'P2 judge/call universe')
    units = [x for x in r.c4.jsonl(r.ROOT / r.UNIT_REL) if x['pass_id'] == PASS]
    r.require(len(units) == 8 and [x['backend_id'] for x in units] == list(r.c4.BACKENDS), 'qualified task order')
    for unit in units:
        r.require(set(unit) == r.UNIT_FIELDS and unit['expected_calls'] == 9599 and unit['output_namespace'] == str(r.PRODUCTION_REL / PASS / unit['backend_id']), 'P2 job unit')
        r.require(unit['call_manifest_sha256'] == sha(r.CALL_REL) and unit['model_fingerprint_sha256'] == r.model_bindings()[unit['judge_id']]['model_fingerprint_sha256'], 'P2 unit provenance')
    return {'pairs': len(seeds), 'calls': len(seen), 'unique_call_ids': len(seen), 'judges': 8,
            'calls_per_judge': dict(judges), 'duplicates': 0, 'missing': 0,
            'exact_review_key_swaps': len(seen), 'shared_R1_seed_bindings': len(seen),
            'exact_review_hash_swaps': len(seen), 'non_swap_setting_mismatches': 0,
            'forbidden_model_visible_fields': 0, 'swap_seed_binding_sha256': proof.hexdigest(),
            'task_to_judge': dict(enumerate(r.c4.BACKENDS))}


def runtime():
    contract = r.verify_contract()
    r.require(contract['batch_size'] == 1 and contract['maximum_infrastructure_attempts'] == 3 and contract['model_invalid_terminal'] and contract['fresh_context'], 'qualified terminal/runtime policy')
    r.require(contract['generation_kwargs'] == r.p.GENERATION_KWARGS, 'frozen decoding')
    qwen = r.model_bindings()[c.JUDGES[0]]
    r.require(qwen['thinking_disabled'] is True and qwen['chat_template_kwargs']['enable_thinking'] is False, 'Qwen thinking configuration')
    r.require(r.p.text_sha(ast.dump(ast.Module(body=r.qualified_native_b1_ast(), type_ignores=[]), include_attributes=False)) == contract['native_b1_ast_sha256'], 'qualified native B1 branch')
    wrapper = (r.ROOT / RUNTIME_PATHS[2]).read_text()
    for directive in ('--array=0-7%4', '--cpus-per-task=8', '--mem=64G', '--gres=gpu:ada:1', '--time=08:00:00', '--nodelist=oignat01', '--no-requeue'):
        r.require('#SBATCH ' + directive in wrapper, 'SLURM topology: ' + directive)
    r.require('--mode PRODUCTION' in wrapper and '--resume' in wrapper and '--dependency' not in wrapper, 'qualified launch/no dependency')
    return {'batch_size': 1, 'decoding': contract['generation_kwargs'], 'decoding_status': 'PASS',
            'fingerprint_enforcement': 'PASS', 'fresh_context': True, 'model_invalid_terminal': True,
            'maximum_infrastructure_attempts': 3, 'slurm': contract['slurm']}


def main():
    r.require(not (r.ROOT / AUTH).exists(), 'STOP: P2 authorization already exists')
    p1, upstream = verify_p1_chain()
    namespace = empty_p2()
    control = controls()
    rt = runtime()
    original_audit = r.c4.read_json(r.ROOT / 'reports/maideup_pairwise_primary_v1/final_production_authorization_v1/independent_authorization_audit_v1.json')
    r.require(sha(GATE) == original_audit['compatibility_gate_sha256'], 'original P1 compatibility gate drift')
    old_gate = r.c4.read_json(r.ROOT / GATE)
    r.require(old_gate['authorization_scope'] == 'P1_O1R1_ONLY', 'unexpected active authorization scope')
    # Retain the exact old bytes; only the mutable compatibility pointer advances.
    snapshot = r.ROOT / P1_GATE
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with snapshot.open('xb') as handle:
        handle.write((r.ROOT / GATE).read_bytes())
        handle.flush()
        os.fsync(handle.fileno())
    r.require(sha(P1_GATE) == sha(GATE), 'P1 compatibility snapshot mismatch')
    snapshot.chmod(0o444)
    checks = {'status': 'PASS', 'pass_id': PASS, 'frozen_chain_expected': EXPECTED,
              'frozen_chain_observed': {path: sha(path) for path in EXPECTED},
              'P1_receipt_sha256': P1_RECEIPT_SHA, 'namespace_pre_submission': namespace,
              'controls': control, 'runtime': rt, 'scientific_outcomes_inspected': False,
              'timestamp_utc': r.utc()}
    empty_p2()
    r.exclusive_json(r.ROOT / REPORT / 'final_p2_checks_v1.json', checks)
    paths = list(EXPECTED) + [str(x) for x in RUNTIME_PATHS]
    paths += [str(P1_RECEIPT), str(P1_GATE), str(REPORT / 'final_p2_checks_v1.json'),
              'scripts/authorize_maideup_pairwise_primary_v1_p2.py',
              'scripts/audit_maideup_pairwise_primary_v1_p2_authorization.py']
    paths += [p1[name + '_path'] for name in P1_EVIDENCE]
    auth = {'schema_version': 'maideup_pairwise_primary_production_authorization_p2_v1',
            'status': 'AUTHORIZED_P2_ONLY', 'experiment_id': r.p.EXPERIMENT_ID, 'production_version': r.VERSION,
            'authorization_scope': 'P2_O2R1_ONLY', 'authorized_passes': [PASS], 'pass_authorizations': SCOPE,
            'P3_authorized': False, 'P4_authorized': False, 'automatic_later_pass_submission': False,
            'previous_pass_receipt_required': True, 'P1_pass_receipt_path': str(P1_RECEIPT),
            'P1_pass_receipt_sha256': P1_RECEIPT_SHA, 'P1_independent_reconciliation_path': p1['independent_audit_path'],
            'P1_independent_reconciliation_sha256': P1_EVIDENCE['independent_audit'],
            'production_contract_path': str(r.CONTRACT_REL), 'production_contract_sha256': sha(r.CONTRACT_REL),
            'expected_p2_calls': 76792, 'expected_judge_tasks': 8, 'calls_per_judge': 9599,
            'max_concurrent_gpu_tasks': 4, 'batch_size': 1, 'maximum_infrastructure_attempts': 3,
            'completed_valid_and_invalid_terminal': True, 'p2_universe': control, 'runtime': rt,
            'namespace_pre_submission': namespace, 'frozen_chain': upstream,
            'model_fingerprints': {j: m['model_fingerprint_sha256'] for j, m in r.model_bindings().items()},
            'bindings': [{'path': path, 'sha256': sha(path)} for path in sorted(set(paths))],
            'timestamp_utc': r.utc(), 'scientific_analysis': 'NOT PERFORMED', 'scientific_outcomes_inspected': False}
    r.exclusive_json(r.ROOT / AUTH, auth)
    with (r.ROOT / AUTH.with_suffix('.sha256')).open('x') as handle:
        handle.write(sha(AUTH) + '  ' + AUTH.name + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    gate = dict(old_gate, authorization_scope='P2_O2R1_ONLY', authorized_passes=[PASS],
                pass_authorizations=SCOPE, authorization_path=str(AUTH), authorization_sha256=sha(AUTH),
                expected_p2_calls=76792, previous_pass_receipt_path=str(P1_RECEIPT),
                previous_pass_receipt_sha256=P1_RECEIPT_SHA,
                previous_compatibility_gate_path=str(P1_GATE), previous_compatibility_gate_sha256=sha(P1_GATE),
                purpose='P2-only compatibility adapter for unchanged qualified C6 tool; no P3/P4 authorization.')
    gate.pop('expected_p1_calls', None)
    r.exclusive_json(r.ROOT / PROPOSED_GATE, gate)
    r.fsync_directory((r.ROOT / AUTH).parent)
    for path in (AUTH, AUTH.with_suffix('.sha256'), PROPOSED_GATE, REPORT / 'final_p2_checks_v1.json'):
        (r.ROOT / path).chmod(0o444)
    print({'status': 'AUTHORIZED_P2_ONLY', 'authorization_sha256': sha(AUTH), 'controls': control}, flush=True)


if __name__ == '__main__':
    main()
