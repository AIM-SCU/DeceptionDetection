#!/usr/bin/env python3
"""Independently reconstruct P3 authorization controls without reading outcomes."""
from collections import Counter
import hashlib
from pathlib import Path

import authorize_maideup_pairwise_primary_v1_p3 as gate

r = gate.r


def independent_prior_chain():
    for path, expected in gate.EXPECTED.items():
        r.require(gate.sha(path) == expected, 'independent frozen chain drift: ' + path)
    for pass_id, path, expected, evidence in (
            ('P1_O1R1', gate.P1_RECEIPT, gate.P1_RECEIPT_SHA, gate.P1_EVIDENCE),
            ('P2_O2R1', gate.P2_RECEIPT, gate.P2_RECEIPT_SHA, gate.P2_EVIDENCE)):
        r.require(gate.sha(path) == expected, 'independent prior receipt hash')
        receipt = r.c4.read_json(r.ROOT / path)
        r.require(receipt['status'] == 'PASS' and receipt['scope'] == 'PRODUCTION' and receipt['pass_id'] == pass_id, 'independent prior PASS identity')
        r.require(receipt['experiment_id'] == r.p.EXPERIMENT_ID and receipt['production_version'] == r.VERSION, 'independent prior experiment/version')
        r.require(receipt['expected_calls'] == receipt['terminal_completed_calls'] == receipt['counts']['expected'] == receipt['counts']['terminal_completed'] == 76792, 'independent prior universe')
        r.require(receipt['terminal_infrastructure_failures'] == 0, 'independent prior infrastructure terminal')
        for key in ('terminal_infrastructure_failure', 'missing', 'duplicate_terminal', 'conflicting_completed', 'wrong_pass', 'wrong_judge', 'wrong_seed', 'wrong_fingerprint', 'wrong_prompt_input'):
            r.require(receipt['counts'][key] == 0, 'independent prior unresolved call')
        for name, checksum in evidence.items():
            r.require(receipt[name + '_sha256'] == checksum == gate.sha(receipt[name + '_path']), 'independent reconciliation artifact drift')
        audit = r.c4.read_json(r.ROOT / receipt['independent_audit_path'])
        r.require(audit['status'] == 'PASS' and audit['pass_id'] == pass_id and audit['counts'] == receipt['counts'], 'independent prior audit PASS')
        r.require(audit['terminal_index_rows'] == 76792 and all(audit[k] == 0 for k in ('retry_policy_violations', 'corrupt_unreadable_records', 'provenance_mismatches', 'qualification_canary_contamination')), 'independent prior audit findings')
        for item in r.c4.read_json(r.ROOT / receipt['raw_output_inventory_path'])['files']:
            r.require(gate.sha(item['path']) == item['sha256'] and (r.ROOT / item['path']).stat().st_size == item['byte_size'], 'independent raw evidence drift')
        auth = r.c4.read_json(r.ROOT / receipt['authorization_path'])
        r.require(gate.sha(receipt['authorization_path']) == receipt['authorization_sha256'], 'independent prior authorization hash')
        for item in auth['bindings']:
            r.require(gate.sha(item['path']) == item['sha256'], 'independent prior authorization binding')
        for pk, hk in (('submission_receipt_path', 'submission_receipt_sha256'), ('qualified_reconciliation_receipt_path', 'qualified_reconciliation_receipt_sha256')):
            r.require(gate.sha(receipt[pk]) == receipt[hk], 'independent prior provenance drift')
        r.require(gate.sha('scripts/audit_maideup_pairwise_primary_v1_' + ('p1' if pass_id == 'P1_O1R1' else 'p2') + '_completion.py') == receipt['independent_audit_script_sha256'], 'independent prior auditor drift')
    gate.c.verify_upstream()
    gate.c.verify_freeze()  # Hash frozen artifacts as opaque bytes only.
    return dict(gate.EXPECTED)


def independent_universe():
    by_pair = {}
    for trial in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'execution_trial_manifest_v1.jsonl'):
        if trial['pass_id'] not in ('P1_O1R1', gate.PASS):
            continue
        r.p.validate_execution_record(trial)
        cells = by_pair.setdefault(trial['pair_id'], {})
        r.require(trial['pass_id'] not in cells, 'duplicate independent pair/pass')
        cells[trial['pass_id']] = trial
    r.require(len(by_pair) == 9599 and all(set(cells) == {'P1_O1R1', gate.PASS} for cells in by_pair.values()), 'independent frozen trial universe')
    pairs = {x['pair_id']: (x['seed_R1'], x['seed_R2']) for x in r.c4.jsonl(r.ROOT / r.c4.PAIR_REL)}
    r.require(set(pairs) == set(by_pair), 'independent frozen pair seed universe')
    blind = {x['blind_review_key']: x for x in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'blind_review_store_v1.jsonl')}
    changing = {'trial_id', 'pass_id', 'pass_order', 'repeat_id', 'decoding_seed'}
    for pid, cells in by_pair.items():
        first, third = cells['P1_O1R1'], cells[gate.PASS]
        r.require(first['orientation'] == third['orientation'] == 'O1' and first['repeat_id'] == 'R1' and third['repeat_id'] == 'R2', 'independent O1/R2 identity')
        for key in r.p.EXECUTION_FIELDS - changing:
            r.require(first[key] == third[key], 'independent non-seed execution drift: ' + key)
        r.require(first['decoding_seed'] == pairs[pid][0] and third['decoding_seed'] == pairs[pid][1] and pairs[pid][0] != pairs[pid][1], 'independent frozen R2/R1 distinction')
        r.require(r.p.messages_for_execution(first, blind) == r.p.messages_for_execution(third, blind), 'independent model-visible input mismatch')
    del blind
    expected = {pass_id: {judge + '::' + cells[pass_id]['trial_id'] for cells in by_pair.values() for judge in gate.c.JUDGES} for pass_id in ('P1_O1R1', gate.PASS)}
    seen = {pass_id: set() for pass_id in expected}
    judges, proof = Counter(), hashlib.sha256()
    for row in r.c4.jsonl(r.ROOT / r.CALL_REL):
        pass_id = row['pass_id']
        if pass_id not in expected:
            continue
        r.require(set(row) == r.CALL_FIELDS and not set(row) & r.FORBIDDEN, 'independent execution allowlist/blinding')
        cid, judge = row['call_id'], row['judge_id']
        r.require(cid in expected[pass_id] and cid not in seen[pass_id], 'independent call membership/duplicate')
        trial = by_pair[row['pair_id']][pass_id]
        for key in r.p.EXECUTION_FIELDS - {'schema_version'}:
            r.require(row[key] == trial[key], 'independent call/trial identity: ' + key)
        r.require(row['schema_version'] == 'maideup_pairwise_primary_production_call_v1' and row['experiment_id'] == r.p.EXPERIMENT_ID and row['production_version'] == r.VERSION and type(row['batch_size']) is int and row['batch_size'] == 1, 'independent production version/B1')
        r.require(row['model_fingerprint_sha256'] == r.model_bindings()[judge]['model_fingerprint_sha256'], 'independent model/tokenizer/template binding')
        seen[pass_id].add(cid)
        if pass_id == gate.PASS:
            first = by_pair[row['pair_id']]['P1_O1R1']
            judges[judge] += 1
            proof.update(r.canonical({'p1_call_id': judge + '::' + first['trial_id'], 'p3_call_id': cid,
                                     'seed_R1': first['decoding_seed'], 'seed_R2': row['decoding_seed'],
                                     'review_A_blind_key': row['review_A_blind_key'], 'review_B_blind_key': row['review_B_blind_key'],
                                     'messages_sha256': row['messages_sha256'], 'user_content_sha256': row['user_content_sha256']}))
    r.require(all(seen[k] == expected[k] and len(seen[k]) == 76792 for k in expected), 'independent expected/observed universe')
    r.require(set(judges) == set(gate.c.JUDGES) and set(judges.values()) == {9599}, 'independent per-judge counts')
    tids = {trial['trial_id'] for cells in by_pair.values() for trial in cells.values()}
    for backend in r.c4.BACKENDS:
        native = {}
        for entry in r.c4.jsonl(r.ROOT / r.c5.REPORT_REL / backend / 'sweep/native_inputs.jsonl'):
            if entry['trial_id'] not in tids:
                continue
            r.require(entry['trial_id'] not in native, 'duplicate native input evidence')
            native[entry['trial_id']] = tuple(entry[k] for k in ('input_ids_sha256', 'input_token_count', 'attention_mask_sha256'))
        r.require(set(native) == tids, 'independent missing qualified inputs')
        for cells in by_pair.values():
            r.require(native[cells['P1_O1R1']['trial_id']] == native[cells[gate.PASS]['trial_id']] and all(v is not None for v in native[cells[gate.PASS]['trial_id']]), 'independent tokenized input drift')
    units = [x for x in r.c4.jsonl(r.ROOT / r.UNIT_REL) if x['pass_id'] == gate.PASS]
    r.require(len(units) == 8, 'independent task count')
    for i, unit in enumerate(units):
        backend = r.c4.BACKENDS[i]
        r.require(set(unit) == r.UNIT_FIELDS and unit['backend_id'] == backend and unit['judge_id'] == 'pairwise_primary_v1::' + backend and unit['pass_order'] == 3, 'independent task order/identity')
        r.require(unit['expected_calls'] == 9599 and unit['output_namespace'] == str(r.PRODUCTION_REL / gate.PASS / backend), 'independent task count/namespace')
        r.require(unit['call_manifest_sha256'] == gate.sha(r.CALL_REL) and unit['model_fingerprint_sha256'] == r.model_bindings()[unit['judge_id']]['model_fingerprint_sha256'], 'independent task provenance')
    return {'pairs': 9599, 'calls': 76792, 'unique_call_ids': 76792, 'judges': 8,
            'calls_per_judge': dict(judges), 'duplicates': 0, 'missing': 0,
            'exact_O1_review_placement_matches': 76792, 'exact_prompt_input_identity_matches': 76792,
            'exact_native_input_identity_matches': 76792, 'frozen_R2_seed_bindings': 76792,
            'R1_R2_seed_distinctions': 76792, 'non_seed_setting_mismatches': 0,
            'forbidden_model_visible_fields': 0, 'retest_seed_binding_sha256': proof.hexdigest(),
            'task_to_judge': {str(i): x for i, x in enumerate(r.c4.BACKENDS)}}


def main():
    upstream = independent_prior_chain()
    namespace = gate.empty_p3()
    auth = r.c4.read_json(r.ROOT / gate.AUTH)
    auth_sha = gate.sha(gate.AUTH)
    r.require((r.ROOT / gate.AUTH.with_suffix('.sha256')).read_text().split()[0] == auth_sha, 'independent detached authorization')
    r.require(auth['status'] == 'AUTHORIZED_P3_ONLY' and auth['authorization_scope'] == 'P3_O1R2_ONLY' and auth['authorized_passes'] == [gate.PASS] and auth['pass_authorizations'] == gate.SCOPE, 'independent P3-only scope')
    r.require(auth['P4_authorized'] is False and auth['automatic_later_pass_submission'] is False, 'independent P4 unauthorized')
    r.require(auth['expected_p3_calls'] == 76792 and auth['expected_judge_tasks'] == 8 and auth['calls_per_judge'] == 9599 and auth['batch_size'] == 1 and auth['max_concurrent_gpu_tasks'] == 4, 'independent authorization topology')
    r.require(auth['frozen_chain'] == upstream and auth['P1_pass_receipt_sha256'] == gate.P1_RECEIPT_SHA and auth['P2_pass_receipt_sha256'] == gate.P2_RECEIPT_SHA, 'independent receipt/chain binding')
    for item in auth['bindings']:
        r.require(gate.sha(item['path']) == item['sha256'], 'independent authorization artifact drift: ' + item['path'])
    observed = independent_universe()
    r.require(observed == auth['p3_universe'], 'primary/independent retest controls disagreement')
    contract = r.verify_contract()
    r.require(contract['generation_kwargs'] == {'do_sample': True, 'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'num_beams': 1, 'max_new_tokens': 64, 'num_return_sequences': 1}, 'independent frozen decoding')
    r.require(contract['batch_size'] == 1 and contract['maximum_infrastructure_attempts'] == 3 and contract['fresh_context'] is True and contract['model_invalid_terminal'] is True, 'independent terminal/retry policy')
    models = r.model_bindings()
    r.require(auth['model_fingerprints'] == {j: m['model_fingerprint_sha256'] for j, m in models.items()}, 'independent fingerprint enforcement')
    qwen = models['pairwise_primary_v1::qwen35_9b']
    r.require(qwen['thinking_disabled'] is True and qwen['chat_template_kwargs']['enable_thinking'] is False, 'independent Qwen thinking disabled')
    wrapper = (r.ROOT / 'slurm/run_maideup_pairwise_primary_v1_production.sbatch').read_text()
    for line in ('#SBATCH --array=0-7%4', '#SBATCH --cpus-per-task=8', '#SBATCH --mem=64G', '#SBATCH --gres=gpu:ada:1', '#SBATCH --time=08:00:00', '#SBATCH --nodelist=oignat01', '#SBATCH --no-requeue'):
        r.require(line in wrapper, 'independent SLURM topology')
    r.require('--dependency' not in wrapper and '--mode PRODUCTION' in wrapper and '--resume' in wrapper, 'independent qualified launch')
    proposed = r.c4.read_json(r.ROOT / gate.PROPOSED_GATE)
    r.require(proposed['status'] == 'EXPLICIT_PRODUCTION_AUTHORIZED' and proposed['authorization_scope'] == 'P3_O1R2_ONLY' and proposed['authorized_passes'] == [gate.PASS] and proposed['pass_authorizations'] == gate.SCOPE, 'independent compatibility scope')
    r.require(proposed['authorization_path'] == str(gate.AUTH) and proposed['authorization_sha256'] == auth_sha and proposed['previous_pass_receipt_sha256'] == gate.P2_RECEIPT_SHA and not proposed['automatic_later_pass_submission'], 'independent compatibility binding')
    r.require(proposed['previous_compatibility_gate_sha256'] == gate.sha(gate.P2_GATE) == gate.sha(gate.GATE) == gate.ACTIVE_P2_GATE_SHA, 'independent P2 gate snapshot')
    r.require(contract['slurm'] == auth['runtime']['slurm'], 'independent resource agreement')
    r.require(gate.empty_p3() == namespace and independent_prior_chain() == upstream, 'independent pre-submission drift')
    result = {'schema_version': 'maideup_pairwise_primary_p3_authorization_audit_v1',
              'status': 'PASS', 'authorization_scope': 'P3_O1R2_ONLY', 'authorization_path': str(gate.AUTH), 'authorization_sha256': auth_sha,
              'P1_receipt_status': 'PASS', 'P1_receipt_sha256': gate.P1_RECEIPT_SHA,
              'P2_receipt_status': 'PASS', 'P2_receipt_sha256': gate.P2_RECEIPT_SHA,
              'P1_independent_reconciliation_sha256': gate.P1_EVIDENCE['independent_audit'],
              'P2_independent_reconciliation_sha256': gate.P2_EVIDENCE['independent_audit'],
              'frozen_chain_expected': gate.EXPECTED, 'frozen_chain_observed': {path: gate.sha(path) for path in gate.EXPECTED},
              'namespace_pre_submission': namespace, 'controls': observed, 'decoding_status': 'PASS',
              'batch_size': 1, 'fingerprint_enforcement': 'PASS', 'qualified_runtime_contract_sha256': gate.sha(r.CONTRACT_REL),
              'proposed_compatibility_gate_path': str(gate.PROPOSED_GATE), 'proposed_compatibility_gate_sha256': gate.sha(gate.PROPOSED_GATE),
              'auditor_sha256': r.c4.file_sha(Path(__file__)), 'P4_authorized': False,
              'P3_submitted': False, 'P4_submitted': False, 'scientific_analysis': 'NOT PERFORMED',
              'scientific_outcomes_inspected': False, 'timestamp_utc': r.utc()}
    path = r.ROOT / gate.REPORT / 'independent_authorization_audit_v1.json'
    r.exclusive_json(path, result)
    path.chmod(0o444)
    print({'status': 'PASS', 'authorization_sha256': auth_sha, 'audit_sha256': r.c4.file_sha(path), 'controls': observed}, flush=True)


if __name__ == '__main__':
    main()
