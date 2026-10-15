#!/usr/bin/env python3
"""Authorize only P4 using frozen input provenance, without reading outcomes."""
from collections import Counter
import hashlib
import os
from pathlib import Path

import authorize_maideup_pairwise_primary_v1_p3 as prior

r, c = prior.r, prior.c
PASS = 'P4_O1R3'
REPEATS = ('P1_O1R1', 'P3_O1R2', PASS)
REPORT = Path('reports/maideup_pairwise_primary_v1/p4_production_authorization_v1')
AUTH = c.CONFIG / 'production_authorization_p4_v1.json'
GATE = prior.GATE
PROPOSED_GATE = REPORT / 'production_submission_authorization_p4_v1.json'
P3_GATE = REPORT / 'production_submission_authorization_p3_snapshot_v1.json'
P1_RECEIPT, P1_RECEIPT_SHA, P1_EVIDENCE = prior.P1_RECEIPT, prior.P1_RECEIPT_SHA, prior.P1_EVIDENCE
P2_RECEIPT, P2_RECEIPT_SHA, P2_EVIDENCE = prior.P2_RECEIPT, prior.P2_RECEIPT_SHA, prior.P2_EVIDENCE
P3_RECEIPT = r.PRODUCTION_REL / 'P3_O1R2/reconciliation/pass3_reconciliation_receipt_v1.json'
P3_RECEIPT_SHA = 'a078b0531ab4e7d556ddc8a68bc57f52b34f8dd23e6e57c2e3c9ffd27f29ecb1'
P3_EVIDENCE = {
    'raw_output_inventory': '0401004a7954ccf7707ee34b076c64a12fafa8109aae3f0e3978dc457946f3ad',
    'canonical_terminal_index': 'b6cd644fff99e27385f2f7f9822491fa3010483d1040cfbc2369e1ffb51b5b0b',
    'independent_audit': 'ddb118489cf841525aaf84ffb5fbb52caaab5196de042220ec20fabf878a931e',
}
EXPECTED = dict(prior.EXPECTED)
SCOPE = {pass_id: pass_id == PASS for pass_id, *_ in r.p.PASSES}
RUNTIME_PATHS = prior.RUNTIME_PATHS
ACTIVE_P3_GATE_SHA = '4b60cac63aa41299e88aab98717199a6c57ae90856d86fbdc41630baa297e5a3'
sha = prior.sha


def verify_prior_chain():
    p1, p2, upstream = prior.verify_prior_chain()
    r.require(sha(P3_RECEIPT) == P3_RECEIPT_SHA, 'STOP: P3 receipt drift')
    receipt = r.c4.read_json(r.ROOT / P3_RECEIPT)
    r.require(receipt['status'] == 'PASS' and receipt['scope'] == 'PRODUCTION'
              and receipt['pass_id'] == 'P3_O1R2', 'P3 PASS identity')
    r.require(receipt['schema_version'] == 'maideup_pairwise_primary_pass3_reconciliation_receipt_v1'
              and receipt['experiment_id'] == r.p.EXPERIMENT_ID
              and receipt['production_version'] == r.VERSION, 'P3 schema/experiment/version')
    r.require(receipt['expected_calls'] == receipt['terminal_completed_calls'] == 76792
              and receipt['terminal_infrastructure_failures'] == 0, 'P3 completed universe')
    for key in ('terminal_infrastructure_failure', 'missing', 'duplicate_terminal',
                'conflicting_completed', 'wrong_pass', 'wrong_judge', 'wrong_seed',
                'wrong_fingerprint', 'wrong_prompt_input'):
        r.require(receipt['counts'][key] == 0, 'P3 unresolved accounting: ' + key)
    r.require(receipt['counts']['expected'] == receipt['counts']['terminal_completed'] == 76792,
              'P3 terminal accounting')
    r.require(receipt['P1_pass_receipt_sha256'] == P1_RECEIPT_SHA
              and receipt['P2_pass_receipt_sha256'] == P2_RECEIPT_SHA, 'P3/prior receipt bindings')
    for name, checksum in P3_EVIDENCE.items():
        r.require(receipt[name + '_sha256'] == sha(receipt[name + '_path']) == checksum,
                  'P3 reconciliation evidence drift: ' + name)
    audit = r.c4.read_json(r.ROOT / receipt['independent_audit_path'])
    r.require(audit['status'] == 'PASS' and audit['pass_id'] == 'P3_O1R2'
              and audit['counts'] == receipt['counts'] and audit['terminal_index_rows'] == 76792,
              'P3 independent reconciliation PASS')
    for key in ('retry_policy_violations', 'corrupt_unreadable_records', 'provenance_mismatches',
                'fingerprint_mismatches', 'seed_mismatches', 'input_hash_mismatches',
                'wrong_pass_judge_records', 'qualification_canary_contamination'):
        r.require(audit[key] == 0, 'P3 independent finding: ' + key)
    r.require(sha('scripts/audit_maideup_pairwise_primary_v1_p3_completion.py') ==
              receipt['independent_audit_script_sha256'] == audit['audit_script_sha256'], 'P3 auditor drift')
    r.require(sha(receipt['receipt_publisher_script_path']) == receipt['receipt_publisher_script_sha256'],
              'P3 receipt publisher drift')
    for item in r.c4.read_json(r.ROOT / receipt['raw_output_inventory_path'])['files']:
        r.require(sha(item['path']) == item['sha256']
                  and (r.ROOT / item['path']).stat().st_size == item['byte_size'], 'P3 raw evidence drift')
    for pk, hk in (('authorization_path', 'authorization_sha256'),
                   ('submission_receipt_path', 'submission_receipt_sha256'),
                   ('qualified_reconciliation_receipt_path', 'qualified_reconciliation_receipt_sha256')):
        r.require(sha(receipt[pk]) == receipt[hk], 'P3 provenance drift: ' + pk)
    old_auth = r.c4.read_json(r.ROOT / receipt['authorization_path'])
    for item in old_auth['bindings']:
        r.require(sha(item['path']) == item['sha256'], 'P3 authorization binding drift')
    r.require(sha(prior.REPORT / 'independent_authorization_audit_v1.json') ==
              receipt['authorization_audit_sha256'], 'P3 authorization audit drift')
    r.require((r.ROOT / P3_RECEIPT.with_suffix('.sha256')).read_text().split()[0] == P3_RECEIPT_SHA,
              'P3 detached receipt checksum')
    return p1, p2, receipt, upstream


def empty_p4():
    directory = r.ROOT / r.PRODUCTION_REL / PASS
    r.require(not directory.exists() or not any(x.is_file() for x in directory.rglob('*')),
              'STOP: existing P4 production records; contents not inspected')
    for suffix in ('submission_intent_v1.json', 'submission_response_v1.json'):
        r.require(not (r.ROOT / r.PRODUCTION_REL / 'submissions' / (PASS + '_' + suffix)).exists(),
                  'STOP: existing P4 submission')
    return {'completed_calls': 0, 'attempt_records': 0, 'production_files': 0,
            'output_namespace': str(r.PRODUCTION_REL / PASS), 'outcome_content_inspected': False}


def validate_three_calls(first, third, fourth):
    for call, pass_id, repeat in zip((first, third, fourth), REPEATS, ('R1', 'R2', 'R3')):
        r.execution_for_call(call)
        r.require(call['pass_id'] == pass_id and call['repeat_id'] == repeat
                  and call['orientation'] == 'O1', 'three-repeat identity')
    changing = {'call_id', 'trial_id', 'pass_id', 'pass_order', 'repeat_id', 'decoding_seed'}
    for key in r.CALL_FIELDS - changing:
        r.require(first[key] == third[key] == fourth[key], 'non-seed scientific drift: ' + key)
    r.require(len({first['decoding_seed'], third['decoding_seed'], fourth['decoding_seed']}) == 3,
              'R1/R2/R3 seeds must be distinct')


def proof_row(first, third, fourth):
    return {'p1_call_id': first['call_id'], 'p3_call_id': third['call_id'],
            'p4_call_id': fourth['call_id'], 'seed_R1': first['decoding_seed'],
            'seed_R2': third['decoding_seed'], 'seed_R3': fourth['decoding_seed'],
            'review_A_blind_key': fourth['review_A_blind_key'],
            'review_B_blind_key': fourth['review_B_blind_key'], 'language': fourth['language'],
            'messages_sha256': fourth['messages_sha256'],
            'user_content_sha256': fourth['user_content_sha256']}


def controls():
    trials = {}
    for trial in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'execution_trial_manifest_v1.jsonl'):
        if trial['pass_id'] in REPEATS:
            r.require(trial['trial_id'] not in trials, 'duplicate execution trial')
            trials[trial['trial_id']] = trial
    r.require(len(trials) == 28797, 'P1/P3/P4 trial universe')
    pairs = {x['pair_id']: (x['seed_R1'], x['seed_R2'], x['seed_R3'])
             for x in r.c4.jsonl(r.ROOT / r.c4.PAIR_REL)}
    r.require(len(pairs) == 9599 and all(len(set(seeds)) == 3 for seeds in pairs.values()),
              'frozen pair/seed universe')
    blind = {x['blind_review_key']: x for x in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'blind_review_store_v1.jsonl')}
    messages = {tid: r.p.messages_for_execution(trial, blind) for tid, trial in trials.items()}
    del blind
    calls = {pass_id: {} for pass_id in REPEATS}
    judges, seen, proof = Counter(), set(), hashlib.sha256()
    native_triples = {backend: [] for backend in r.c4.BACKENDS}
    for row in r.c4.jsonl(r.ROOT / r.CALL_REL):
        pass_id = row['pass_id']
        if pass_id not in REPEATS:
            continue
        r.require(r.execution_for_call(row) == trials.get(row['trial_id']), 'execution/call binding')
        r.require(not set(row) & r.FORBIDDEN, 'execution blinding')
        r.require(row['decoding_seed'] == pairs[row['pair_id']][REPEATS.index(pass_id)],
                  'frozen R1/R2/R3 seed binding')
        key = row['pair_id'], row['judge_id']
        r.require(key not in calls[pass_id], 'duplicate pair/judge/pass call')
        calls[pass_id][key] = row
        if pass_id != PASS:
            continue
        r.require(key in calls['P1_O1R1'] and key in calls['P3_O1R2']
                  and row['call_id'] not in seen, 'missing/duplicate three-repeat call')
        first, third = calls['P1_O1R1'][key], calls['P3_O1R2'][key]
        validate_three_calls(first, third, row)
        tids = first['trial_id'], third['trial_id'], row['trial_id']
        r.require(messages[tids[0]] == messages[tids[1]] == messages[tids[2]], 'prompt text drift')
        seen.add(row['call_id'])
        judges[row['judge_id']] += 1
        native_triples[row['judge_id'].split('::')[1]].append(tids)
        proof.update(r.canonical(proof_row(first, third, row)))
    r.require(all(len(group) == 76792 for group in calls.values()) and len(seen) == 76792,
              'three-repeat call universe')
    r.require(set(judges) == set(c.JUDGES) and set(judges.values()) == {9599}, 'eight-judge universe')
    for backend, triples in native_triples.items():
        native = r.native_reference_inputs(backend, {tid for triple in triples for tid in triple})
        r.require(len(native) == 28797, 'missing qualified native inputs')
        for first, third, fourth in triples:
            r.require(native[first] == native[third] == native[fourth]
                      and all(value is not None for value in native[fourth].values()), 'tokenized input drift')
    units = [u for u in r.c4.jsonl(r.ROOT / r.UNIT_REL) if u['pass_id'] == PASS]
    r.require(len(units) == 8 and [u['backend_id'] for u in units] == list(r.c4.BACKENDS), 'task mapping')
    for unit in units:
        r.require(set(unit) == r.UNIT_FIELDS and unit['expected_calls'] == 9599
                  and unit['pass_order'] == 4, 'P4 unit identity')
        r.require(unit['output_namespace'] == str(r.PRODUCTION_REL / PASS / unit['backend_id'])
                  and unit['call_manifest_sha256'] == sha(r.CALL_REL)
                  and unit['model_fingerprint_sha256'] == r.model_bindings()[unit['judge_id']]['model_fingerprint_sha256'],
                  'P4 unit provenance')
    return {'pairs': 9599, 'calls': len(seen), 'unique_call_ids': len(seen), 'judges': 8,
            'calls_per_judge': dict(judges), 'duplicates': 0, 'missing': 0,
            'exact_O1_review_placement_matches': len(seen), 'exact_language_identity_matches': len(seen),
            'exact_prompt_input_identity_matches': len(seen), 'exact_native_input_identity_matches': len(seen),
            'frozen_R3_seed_bindings': len(seen), 'R1_R3_seed_distinctions': len(seen),
            'R2_R3_seed_distinctions': len(seen), 'non_seed_setting_mismatches': 0,
            'forbidden_model_visible_fields': 0, 'three_repeat_binding_sha256': proof.hexdigest(),
            'task_to_judge': {str(i): backend for i, backend in enumerate(r.c4.BACKENDS)}}


def main():
    r.require(not (r.ROOT / AUTH).exists(), 'STOP: existing P4 authorization')
    p1, p2, p3, upstream = verify_prior_chain()
    namespace, control, runtime = empty_p4(), controls(), prior.prior.runtime()
    r.require(sha(GATE) == ACTIVE_P3_GATE_SHA, 'STOP: active P3 compatibility gate drift')
    old_gate = r.c4.read_json(r.ROOT / GATE)
    r.require(old_gate['authorization_scope'] == 'P3_O1R2_ONLY'
              and old_gate['authorized_passes'] == ['P3_O1R2'], 'active P3 gate scope')
    snapshot = r.ROOT / P3_GATE
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with snapshot.open('xb') as handle:
        handle.write((r.ROOT / GATE).read_bytes())
        handle.flush()
        os.fsync(handle.fileno())
    snapshot.chmod(0o444)
    checks_path = REPORT / 'final_p4_checks_v1.json'
    checks = {'status': 'PASS', 'pass_id': PASS, 'frozen_chain_expected': EXPECTED,
              'frozen_chain_observed': {path: sha(path) for path in EXPECTED},
              'P1_receipt_sha256': P1_RECEIPT_SHA, 'P2_receipt_sha256': P2_RECEIPT_SHA,
              'P3_receipt_sha256': P3_RECEIPT_SHA, 'namespace_pre_submission': namespace,
              'controls': control, 'runtime': runtime, 'scientific_outcomes_inspected': False,
              'timestamp_utc': r.utc()}
    empty_p4()
    r.exclusive_json(r.ROOT / checks_path, checks)
    paths = list(EXPECTED) + [str(x) for x in RUNTIME_PATHS]
    paths += [str(P1_RECEIPT), str(P2_RECEIPT), str(P3_RECEIPT), str(P3_GATE), str(checks_path),
              'scripts/authorize_maideup_pairwise_primary_v1_p4.py',
              'scripts/audit_maideup_pairwise_primary_v1_p4_authorization.py',
              'scripts/publish_maideup_pairwise_primary_v1_p3_receipt.py',
              'scripts/audit_maideup_pairwise_primary_v1_p3_completion.py']
    for receipt, evidence in ((p1, P1_EVIDENCE), (p2, P2_EVIDENCE), (p3, P3_EVIDENCE)):
        paths += [receipt[name + '_path'] for name in evidence]
    auth = {'schema_version': 'maideup_pairwise_primary_production_authorization_p4_v1',
            'status': 'AUTHORIZED_P4_ONLY', 'experiment_id': r.p.EXPERIMENT_ID, 'production_version': r.VERSION,
            'authorization_scope': 'P4_O1R3_ONLY', 'authorized_passes': [PASS], 'pass_authorizations': SCOPE,
            'P4_authorized': True, 'final_production_generation_pass': True,
            'automatic_later_pass_submission': False, 'automatic_analysis': False,
            'analysis_unlocked': False, 'previous_pass_receipt_required': True,
            'production_contract_path': str(r.CONTRACT_REL), 'production_contract_sha256': sha(r.CONTRACT_REL),
            'expected_p4_calls': 76792, 'expected_judge_tasks': 8, 'calls_per_judge': 9599,
            'max_concurrent_gpu_tasks': 4, 'batch_size': 1, 'maximum_infrastructure_attempts': 3,
            'completed_valid_and_invalid_terminal': True, 'p4_universe': control, 'runtime': runtime,
            'namespace_pre_submission': namespace, 'frozen_chain': upstream,
            'model_fingerprints': {judge: model['model_fingerprint_sha256'] for judge, model in r.model_bindings().items()},
            'bindings': [{'path': path, 'sha256': sha(path)} for path in sorted(set(paths))],
            'timestamp_utc': r.utc(), 'scientific_analysis': 'NOT PERFORMED', 'scientific_outcomes_inspected': False}
    for number, path, checksum, evidence in ((1, P1_RECEIPT, P1_RECEIPT_SHA, P1_EVIDENCE),
                                            (2, P2_RECEIPT, P2_RECEIPT_SHA, P2_EVIDENCE),
                                            (3, P3_RECEIPT, P3_RECEIPT_SHA, P3_EVIDENCE)):
        auth[f'P{number}_pass_receipt_path'] = str(path)
        auth[f'P{number}_pass_receipt_sha256'] = checksum
        auth[f'P{number}_independent_reconciliation_sha256'] = evidence['independent_audit']
    r.exclusive_json(r.ROOT / AUTH, auth)
    with (r.ROOT / AUTH.with_suffix('.sha256')).open('x') as handle:
        handle.write(sha(AUTH) + '  ' + AUTH.name + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    gate = dict(old_gate, authorization_scope='P4_O1R3_ONLY', authorized_passes=[PASS],
                pass_authorizations=SCOPE, authorization_path=str(AUTH), authorization_sha256=sha(AUTH),
                expected_p4_calls=76792, previous_pass_receipt_path=str(P3_RECEIPT),
                previous_pass_receipt_sha256=P3_RECEIPT_SHA, previous_compatibility_gate_path=str(P3_GATE),
                previous_compatibility_gate_sha256=sha(P3_GATE), automatic_analysis=False,
                analysis_unlocked=False, purpose='P4-only compatibility adapter for unchanged qualified C6 tool; analysis locked.')
    gate.pop('expected_p3_calls', None)
    r.exclusive_json(r.ROOT / PROPOSED_GATE, gate)
    for path in (AUTH, AUTH.with_suffix('.sha256'), PROPOSED_GATE, checks_path):
        (r.ROOT / path).chmod(0o444)
    print({'status': 'AUTHORIZED_P4_ONLY', 'authorization_sha256': sha(AUTH), 'controls': control}, flush=True)


if __name__ == '__main__':
    main()
