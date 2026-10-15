#!/usr/bin/env python3
"""Authorize P3 only using input/provenance controls; never run generation."""
from collections import Counter
import hashlib
import os
from pathlib import Path

import authorize_maideup_pairwise_primary_v1_p2 as prior

r, c = prior.r, prior.c
PASS = 'P3_O1R2'
REPORT = Path('reports/maideup_pairwise_primary_v1/p3_production_authorization_v1')
AUTH = c.CONFIG / 'production_authorization_p3_v1.json'
GATE = prior.GATE
PROPOSED_GATE = REPORT / 'production_submission_authorization_p3_v1.json'
P2_GATE = REPORT / 'production_submission_authorization_p2_snapshot_v1.json'
P1_RECEIPT, P1_RECEIPT_SHA, P1_EVIDENCE = prior.P1_RECEIPT, prior.P1_RECEIPT_SHA, prior.P1_EVIDENCE
P2_RECEIPT = r.PRODUCTION_REL / 'P2_O2R1/reconciliation/pass2_reconciliation_receipt_v1.json'
P2_RECEIPT_SHA = '41a56bd0b18784aeb83c6c7a45ecb8718e9ac4850d6d33c70fea86054e645ddf'
P2_EVIDENCE = {
    'raw_output_inventory': '95dee648b0cb81274c61bd4cbef6141d65a225292bc3ddb282266863aeccc923',
    'canonical_terminal_index': '7c7e86f0ea45db5c212a2f4a740eabc050e1b77a9ed2c680653f864068fd8da1',
    'independent_audit': '15b9a08fd8ad390365064c07e796dc48a418426b669642d43733aca027adab93',
}
EXPECTED = dict(prior.EXPECTED)
SCOPE = {'P1_O1R1': False, 'P2_O2R1': False, PASS: True, 'P4_O1R3': False}
RUNTIME_PATHS = prior.RUNTIME_PATHS
ACTIVE_P2_GATE_SHA = '732c3ca35380f41315273eff75c7a948f8d494752aa5edabe681e09639b86261'
sha = prior.sha


def verify_prior_chain():
    p1, upstream = prior.verify_p1_chain()
    r.require(sha(P2_RECEIPT) == P2_RECEIPT_SHA, 'STOP: P2 receipt drift')
    p2 = r.c4.read_json(r.ROOT / P2_RECEIPT)
    r.require(p2['status'] == 'PASS' and p2['scope'] == 'PRODUCTION' and p2['pass_id'] == 'P2_O2R1', 'P2 PASS identity')
    r.require(p2['experiment_id'] == r.p.EXPERIMENT_ID and p2['production_version'] == r.VERSION, 'P2 experiment/version')
    r.require(p2['expected_calls'] == p2['terminal_completed_calls'] == 76792 and p2['terminal_infrastructure_failures'] == 0, 'P2 completed universe')
    for key in ('terminal_infrastructure_failure', 'missing', 'duplicate_terminal', 'conflicting_completed', 'wrong_pass', 'wrong_judge', 'wrong_seed', 'wrong_fingerprint', 'wrong_prompt_input'):
        r.require(p2['counts'][key] == 0, 'P2 unresolved accounting: ' + key)
    r.require(p2['P1_pass_receipt_sha256'] == P1_RECEIPT_SHA, 'P2/P1 provenance binding')
    for name, expected in P2_EVIDENCE.items():
        r.require(p2[name + '_sha256'] == expected and sha(p2[name + '_path']) == expected, 'P2 evidence drift: ' + name)
    audit = r.c4.read_json(r.ROOT / p2['independent_audit_path'])
    r.require(audit['status'] == 'PASS' and audit['pass_id'] == 'P2_O2R1' and audit['counts'] == p2['counts'], 'P2 independent audit PASS')
    r.require(audit['terminal_index_rows'] == 76792, 'P2 terminal index count')
    for key in ('retry_policy_violations', 'corrupt_unreadable_records', 'provenance_mismatches', 'qualification_canary_contamination'):
        r.require(audit[key] == 0, 'P2 independent finding: ' + key)
    r.require(sha('scripts/audit_maideup_pairwise_primary_v1_p2_completion.py') == p2['independent_audit_script_sha256'] == audit['audit_script_sha256'], 'P2 auditor drift')
    for item in r.c4.read_json(r.ROOT / p2['raw_output_inventory_path'])['files']:
        r.require(sha(item['path']) == item['sha256'] and (r.ROOT / item['path']).stat().st_size == item['byte_size'], 'P2 raw evidence drift: ' + item['path'])
    for pk, hk in (('authorization_path', 'authorization_sha256'), ('submission_receipt_path', 'submission_receipt_sha256'), ('qualified_reconciliation_receipt_path', 'qualified_reconciliation_receipt_sha256')):
        r.require(sha(p2[pk]) == p2[hk], 'P2 provenance artifact drift: ' + pk)
    old_auth = r.c4.read_json(r.ROOT / p2['authorization_path'])
    for item in old_auth['bindings']:
        r.require(sha(item['path']) == item['sha256'], 'P2 authorization binding drift: ' + item['path'])
    r.require(sha(prior.REPORT / 'independent_authorization_audit_v1.json') == p2['authorization_audit_sha256'], 'P2 authorization audit drift')
    r.require((r.ROOT / P2_RECEIPT.with_suffix('.sha256')).read_text().split()[0] == P2_RECEIPT_SHA, 'P2 detached checksum')
    return p1, p2, upstream


def empty_p3():
    directory = r.ROOT / r.PRODUCTION_REL / PASS
    r.require(not directory.exists() or not any(x.is_file() for x in directory.rglob('*')), 'STOP: existing P3 production files; content not inspected')
    for later in (PASS, 'P4_O1R3'):
        for suffix in ('submission_intent_v1.json', 'submission_response_v1.json'):
            r.require(not (r.ROOT / r.PRODUCTION_REL / 'submissions' / (later + '_' + suffix)).exists(), 'STOP: existing submission intent: ' + later)
    p4 = r.ROOT / r.PRODUCTION_REL / 'P4_O1R3'
    r.require(not p4.exists() or not any(x.is_file() for x in p4.rglob('*')), 'STOP: existing P4 output')
    return {'completed_calls': 0, 'attempt_records': 0, 'production_files': 0,
            'output_namespace': str(r.PRODUCTION_REL / PASS), 'outcome_content_inspected': False}


def validate_retest_call(first, third):
    r.execution_for_call(first)
    r.execution_for_call(third)
    r.require(first['pass_id'] == 'P1_O1R1' and third['pass_id'] == PASS, 'retest pass identity')
    changing = {'call_id', 'trial_id', 'pass_id', 'pass_order', 'repeat_id', 'decoding_seed'}
    for key in r.CALL_FIELDS - changing:
        r.require(first[key] == third[key], 'non-seed scientific drift: ' + key)
    r.require(first['orientation'] == third['orientation'] == 'O1', 'retest orientation')
    r.require(first['repeat_id'] == 'R1' and third['repeat_id'] == 'R2' and first['decoding_seed'] != third['decoding_seed'], 'retest seed distinction')


def controls():
    trials = {x['trial_id']: x for x in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'execution_trial_manifest_v1.jsonl') if x['pass_id'] in ('P1_O1R1', PASS)}
    r.require(len(trials) == 19198, 'P1/P3 trial universe')
    pairs = {x['pair_id']: (x['seed_R1'], x['seed_R2']) for x in r.c4.jsonl(r.ROOT / r.c4.PAIR_REL)}
    r.require(len(pairs) == 9599, 'frozen pair universe')
    reviews = {x['blind_review_key']: x for x in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'blind_review_store_v1.jsonl')}
    messages = {tid: r.p.messages_for_execution(trial, reviews) for tid, trial in trials.items()}
    del reviews
    first_calls, seen, judges = {}, set(), Counter()
    proof = hashlib.sha256()
    native_pairs = {backend: [] for backend in r.c4.BACKENDS}
    for row in r.c4.jsonl(r.ROOT / r.CALL_REL):
        if row['pass_id'] not in ('P1_O1R1', PASS):
            continue
        r.require(r.execution_for_call(row) == trials.get(row['trial_id']), 'execution/call binding')
        r.require(not set(row) & r.FORBIDDEN, 'execution blinding')
        r.require(row['decoding_seed'] == pairs[row['pair_id']][0 if row['pass_id'] == 'P1_O1R1' else 1], 'frozen R1/R2 seed binding')
        key = row['pair_id'], row['judge_id']
        if row['pass_id'] == 'P1_O1R1':
            r.require(key not in first_calls, 'duplicate P1 call')
            first_calls[key] = row
            continue
        r.require(row['call_id'] not in seen and key in first_calls, 'duplicate/unmatched P3 call')
        first = first_calls[key]
        validate_retest_call(first, row)
        r.require(messages[first['trial_id']] == messages[row['trial_id']], 'model-visible content drift')
        r.require(row['pass_order'] == 3, 'P3 trial contamination')
        seen.add(row['call_id'])
        judges[row['judge_id']] += 1
        native_pairs[row['judge_id'].split('::')[1]].append((first['trial_id'], row['trial_id']))
        proof.update(r.canonical({'p1_call_id': first['call_id'], 'p3_call_id': row['call_id'],
                                 'seed_R1': first['decoding_seed'], 'seed_R2': row['decoding_seed'],
                                 'review_A_blind_key': row['review_A_blind_key'], 'review_B_blind_key': row['review_B_blind_key'],
                                 'messages_sha256': row['messages_sha256'], 'user_content_sha256': row['user_content_sha256']}))
    r.require(len(first_calls) == len(seen) == 76792 and set(judges) == set(c.JUDGES) and set(judges.values()) == {9599}, 'P3 call/judge universe')
    for backend, tids in native_pairs.items():
        native = r.native_reference_inputs(backend, {tid for pair in tids for tid in pair})
        r.require(len(native) == 19198, 'missing native P1/P3 inputs')
        for p1id, p3id in tids:
            r.require(native[p1id] == native[p3id] and all(v is not None for v in native[p3id].values()), 'native tokenized input drift')
    units = [x for x in r.c4.jsonl(r.ROOT / r.UNIT_REL) if x['pass_id'] == PASS]
    r.require(len(units) == 8 and [x['backend_id'] for x in units] == list(r.c4.BACKENDS), 'qualified task mapping')
    for unit in units:
        r.require(set(unit) == r.UNIT_FIELDS and unit['expected_calls'] == 9599 and unit['pass_order'] == 3, 'P3 unit identity/count')
        r.require(unit['output_namespace'] == str(r.PRODUCTION_REL / PASS / unit['backend_id']), 'P3 unit namespace')
        r.require(unit['call_manifest_sha256'] == sha(r.CALL_REL) and unit['model_fingerprint_sha256'] == r.model_bindings()[unit['judge_id']]['model_fingerprint_sha256'], 'unit provenance')
    return {'pairs': len(pairs), 'calls': len(seen), 'unique_call_ids': len(seen), 'judges': 8,
            'calls_per_judge': dict(judges), 'duplicates': 0, 'missing': 0,
            'exact_O1_review_placement_matches': len(seen), 'exact_prompt_input_identity_matches': len(seen),
            'exact_native_input_identity_matches': len(seen), 'frozen_R2_seed_bindings': len(seen),
            'R1_R2_seed_distinctions': len(seen), 'non_seed_setting_mismatches': 0,
            'forbidden_model_visible_fields': 0, 'retest_seed_binding_sha256': proof.hexdigest(),
            'task_to_judge': {str(i): backend for i, backend in enumerate(r.c4.BACKENDS)}}


def main():
    r.require(not (r.ROOT / AUTH).exists(), 'STOP: P3 authorization already exists')
    p1, p2, upstream = verify_prior_chain()
    namespace, control, rt = empty_p3(), controls(), prior.runtime()
    r.require(sha(GATE) == ACTIVE_P2_GATE_SHA, 'STOP: active P2 compatibility gate drift')
    old_gate = r.c4.read_json(r.ROOT / GATE)
    r.require(old_gate['authorization_scope'] == 'P2_O2R1_ONLY' and old_gate['authorized_passes'] == ['P2_O2R1'], 'active P2 gate scope')
    snapshot = r.ROOT / P2_GATE
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with snapshot.open('xb') as handle:
        handle.write((r.ROOT / GATE).read_bytes())
        handle.flush()
        os.fsync(handle.fileno())
    snapshot.chmod(0o444)
    checks = {'status': 'PASS', 'pass_id': PASS, 'frozen_chain_expected': EXPECTED,
              'frozen_chain_observed': {path: sha(path) for path in EXPECTED},
              'P1_receipt_sha256': P1_RECEIPT_SHA, 'P2_receipt_sha256': P2_RECEIPT_SHA,
              'namespace_pre_submission': namespace, 'controls': control, 'runtime': rt,
              'scientific_outcomes_inspected': False, 'timestamp_utc': r.utc()}
    empty_p3()
    checks_path = REPORT / 'final_p3_checks_v1.json'
    r.exclusive_json(r.ROOT / checks_path, checks)
    paths = list(EXPECTED) + [str(x) for x in RUNTIME_PATHS]
    paths += [str(P1_RECEIPT), str(P2_RECEIPT), str(P2_GATE), str(checks_path),
              'scripts/authorize_maideup_pairwise_primary_v1_p3.py', 'scripts/audit_maideup_pairwise_primary_v1_p3_authorization.py',
              'scripts/authorize_maideup_pairwise_primary_v1_p2.py']
    for receipt, evidence in ((p1, P1_EVIDENCE), (p2, P2_EVIDENCE)):
        paths += [receipt[name + '_path'] for name in evidence]
    auth = {'schema_version': 'maideup_pairwise_primary_production_authorization_p3_v1',
            'status': 'AUTHORIZED_P3_ONLY', 'experiment_id': r.p.EXPERIMENT_ID, 'production_version': r.VERSION,
            'authorization_scope': 'P3_O1R2_ONLY', 'authorized_passes': [PASS], 'pass_authorizations': SCOPE,
            'P4_authorized': False, 'automatic_later_pass_submission': False, 'previous_pass_receipt_required': True,
            'P1_pass_receipt_path': str(P1_RECEIPT), 'P1_pass_receipt_sha256': P1_RECEIPT_SHA,
            'P2_pass_receipt_path': str(P2_RECEIPT), 'P2_pass_receipt_sha256': P2_RECEIPT_SHA,
            'P1_independent_reconciliation_sha256': P1_EVIDENCE['independent_audit'],
            'P2_independent_reconciliation_sha256': P2_EVIDENCE['independent_audit'],
            'production_contract_path': str(r.CONTRACT_REL), 'production_contract_sha256': sha(r.CONTRACT_REL),
            'expected_p3_calls': 76792, 'expected_judge_tasks': 8, 'calls_per_judge': 9599,
            'max_concurrent_gpu_tasks': 4, 'batch_size': 1, 'maximum_infrastructure_attempts': 3,
            'completed_valid_and_invalid_terminal': True, 'p3_universe': control, 'runtime': rt,
            'namespace_pre_submission': namespace, 'frozen_chain': upstream,
            'model_fingerprints': {j: m['model_fingerprint_sha256'] for j, m in r.model_bindings().items()},
            'bindings': [{'path': path, 'sha256': sha(path)} for path in sorted(set(paths))],
            'timestamp_utc': r.utc(), 'scientific_analysis': 'NOT PERFORMED', 'scientific_outcomes_inspected': False}
    r.exclusive_json(r.ROOT / AUTH, auth)
    with (r.ROOT / AUTH.with_suffix('.sha256')).open('x') as handle:
        handle.write(sha(AUTH) + '  ' + AUTH.name + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    gate = dict(old_gate, authorization_scope='P3_O1R2_ONLY', authorized_passes=[PASS],
                pass_authorizations=SCOPE, authorization_path=str(AUTH), authorization_sha256=sha(AUTH),
                expected_p3_calls=76792, previous_pass_receipt_path=str(P2_RECEIPT), previous_pass_receipt_sha256=P2_RECEIPT_SHA,
                previous_compatibility_gate_path=str(P2_GATE), previous_compatibility_gate_sha256=sha(P2_GATE),
                purpose='P3-only compatibility adapter for unchanged qualified C6 tool; P4 unauthorized.')
    gate.pop('expected_p2_calls', None)
    r.exclusive_json(r.ROOT / PROPOSED_GATE, gate)
    r.fsync_directory((r.ROOT / AUTH).parent)
    for path in (AUTH, AUTH.with_suffix('.sha256'), PROPOSED_GATE, checks_path):
        (r.ROOT / path).chmod(0o444)
    print({'status': 'AUTHORIZED_P3_ONLY', 'authorization_sha256': sha(AUTH), 'controls': control}, flush=True)


if __name__ == '__main__':
    main()
