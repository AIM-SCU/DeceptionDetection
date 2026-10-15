#!/usr/bin/env python3
"""Independently reconstruct P2 authorization controls before any sbatch."""
from collections import Counter
import hashlib
from pathlib import Path

import authorize_maideup_pairwise_primary_v1_p2 as gate

r = gate.r


def independent_trial_swap(first, second):
    r.p.validate_execution_record(first)
    r.p.validate_execution_record(second)
    r.require(first['pass_id'] == 'P1_O1R1' and second['pass_id'] == 'P2_O2R1', 'independent pass identity')
    changing = {'trial_id', 'pass_id', 'pass_order', 'orientation', 'review_A_blind_key',
                'review_B_blind_key', 'review_A_rendered_review_sha256',
                'review_B_rendered_review_sha256', 'messages_sha256', 'user_content_sha256'}
    for key in r.p.EXECUTION_FIELDS - changing:
        r.require(first[key] == second[key], 'independent non-swap drift: ' + key)
    r.require(second['review_A_blind_key'] == first['review_B_blind_key'] and
              second['review_B_blind_key'] == first['review_A_blind_key'], 'independent blind-key swap')
    r.require(second['review_A_rendered_review_sha256'] == first['review_B_rendered_review_sha256'] and
              second['review_B_rendered_review_sha256'] == first['review_A_rendered_review_sha256'], 'independent review hash swap')


def independent_universe():
    by_pair = {}
    for trial in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'execution_trial_manifest_v1.jsonl'):
        if trial['pass_id'] not in ('P1_O1R1', gate.PASS):
            continue
        r.p.validate_execution_record(trial)
        cells = by_pair.setdefault(trial['pair_id'], {})
        r.require(trial['pass_id'] not in cells, 'duplicate frozen pair/pass')
        cells[trial['pass_id']] = trial
    r.require(len(by_pair) == 9599 and all(set(x) == {'P1_O1R1', gate.PASS} for x in by_pair.values()), 'independent pair universe')
    seeds = {x['pair_id']: x['seed_R1'] for x in r.c4.jsonl(r.ROOT / r.c4.PAIR_REL)}
    r.require(set(seeds) == set(by_pair), 'independent pair seed universe')
    blind = {x['blind_review_key']: x for x in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'blind_review_store_v1.jsonl')}
    for pid, cells in by_pair.items():
        a, b = cells['P1_O1R1'], cells[gate.PASS]
        independent_trial_swap(a, b)
        r.require(a['decoding_seed'] == b['decoding_seed'] == seeds[pid], 'independent seed_R1 binding')
        for trial in (a, b):
            r.p.messages_for_execution(trial, blind)
    del blind
    expected = {pass_id: {judge + '::' + rows[pass_id]['trial_id'] for rows in by_pair.values() for judge in gate.c.JUDGES}
                for pass_id in ('P1_O1R1', gate.PASS)}
    seen = {pass_id: set() for pass_id in expected}
    judges = Counter()
    proof = hashlib.sha256()
    for row in r.c4.jsonl(r.ROOT / r.CALL_REL):
        pass_id = row['pass_id']
        if pass_id not in expected:
            continue
        r.require(set(row) == r.CALL_FIELDS and not set(row) & r.FORBIDDEN, 'independent call allowlist/blinding')
        cid, judge = row['call_id'], row['judge_id']
        r.require(cid in expected[pass_id] and cid not in seen[pass_id], 'independent call membership/duplicate')
        trial = by_pair[row['pair_id']][pass_id]
        for key in r.p.EXECUTION_FIELDS - {'schema_version'}:
            r.require(row[key] == trial[key], 'independent execution binding: ' + key)
        r.require(row['schema_version'] == 'maideup_pairwise_primary_production_call_v1' and
                  row['production_version'] == r.VERSION and row['batch_size'] == 1 and
                  type(row['batch_size']) is int, 'independent version/B1 contract')
        r.require(row['model_fingerprint_sha256'] == r.model_bindings()[judge]['model_fingerprint_sha256'], 'independent checkpoint binding')
        seen[pass_id].add(cid)
        if pass_id == gate.PASS:
            first = by_pair[row['pair_id']]['P1_O1R1']
            judges[judge] += 1
            proof.update(r.canonical({'p1_call_id': judge + '::' + first['trial_id'], 'p2_call_id': cid,
                                     'seed_R1': row['decoding_seed'], 'review_A_blind_key': row['review_A_blind_key'],
                                     'review_B_blind_key': row['review_B_blind_key']}))
    r.require(all(seen[k] == expected[k] and len(seen[k]) == 76792 for k in expected), 'independent expected/observed call sets')
    r.require(set(judges) == set(gate.c.JUDGES) and set(judges.values()) == {9599}, 'independent all-eight-judge accounting')
    units = [x for x in r.c4.jsonl(r.ROOT / r.UNIT_REL) if x['pass_id'] == gate.PASS]
    r.require(len(units) == 8, 'independent array task count')
    for i, unit in enumerate(units):
        backend = r.c4.BACKENDS[i]
        r.require(unit['backend_id'] == backend and unit['judge_id'] == 'pairwise_primary_v1::' + backend and unit['pass_order'] == 2, 'independent task order')
        r.require(unit['expected_calls'] == 9599 and unit['output_namespace'] == str(r.PRODUCTION_REL / gate.PASS / backend), 'independent unit count/namespace')
        r.require(unit['call_manifest_sha256'] == gate.sha(r.CALL_REL), 'independent unit manifest hash')
    return {'pairs': 9599, 'calls': 76792, 'unique_call_ids': 76792, 'judges': 8,
            'calls_per_judge': dict(judges), 'duplicates': 0, 'missing': 0,
            'exact_review_key_swaps': 76792, 'shared_R1_seed_bindings': 76792,
            'exact_review_hash_swaps': 76792, 'non_swap_setting_mismatches': 0,
            'forbidden_model_visible_fields': 0, 'swap_seed_binding_sha256': proof.hexdigest(),
            'task_to_judge': {str(i): x for i, x in enumerate(r.c4.BACKENDS)}}


def main():
    _, upstream = gate.verify_p1_chain()
    namespace = gate.empty_p2()
    auth = r.c4.read_json(r.ROOT / gate.AUTH)
    auth_sha = gate.sha(gate.AUTH)
    r.require((r.ROOT / gate.AUTH.with_suffix('.sha256')).read_text().split()[0] == auth_sha, 'P2 detached authorization checksum')
    r.require(auth['status'] == 'AUTHORIZED_P2_ONLY' and auth['authorization_scope'] == 'P2_O2R1_ONLY' and auth['authorized_passes'] == [gate.PASS] and auth['pass_authorizations'] == gate.SCOPE, 'independent P2-only scope')
    r.require(auth['P3_authorized'] is False and auth['P4_authorized'] is False and auth['automatic_later_pass_submission'] is False, 'independent later-pass refusal')
    r.require(auth['expected_p2_calls'] == 76792 and auth['expected_judge_tasks'] == 8 and auth['calls_per_judge'] == 9599 and auth['batch_size'] == 1 and auth['max_concurrent_gpu_tasks'] == 4, 'independent authorization topology')
    r.require(auth['frozen_chain'] == upstream and auth['P1_pass_receipt_sha256'] == gate.P1_RECEIPT_SHA and auth['P1_independent_reconciliation_sha256'] == gate.P1_EVIDENCE['independent_audit'], 'independent prior-pass/chain binding')
    for item in auth['bindings']:
        r.require(gate.sha(item['path']) == item['sha256'], 'independent authorization artifact drift: ' + item['path'])
    observed = independent_universe()
    r.require(observed == auth['p2_universe'], 'primary/independent P2 controls disagreement')
    contract = r.verify_contract()
    r.require(contract['generation_kwargs'] == {'do_sample': True, 'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'num_beams': 1, 'max_new_tokens': 64, 'num_return_sequences': 1}, 'independent decoding')
    r.require(contract['batch_size'] == 1 and contract['maximum_infrastructure_attempts'] == 3 and contract['fresh_context'] is True and contract['model_invalid_terminal'] is True, 'independent retry/terminal policy')
    models = r.model_bindings()
    r.require(auth['model_fingerprints'] == {j: m['model_fingerprint_sha256'] for j, m in models.items()}, 'independent fingerprint registry')
    qwen = models['pairwise_primary_v1::qwen35_9b']
    r.require(qwen['thinking_disabled'] is True and qwen['chat_template_kwargs']['enable_thinking'] is False, 'independent Qwen thinking setting')
    wrapper = (r.ROOT / 'slurm/run_maideup_pairwise_primary_v1_production.sbatch').read_text()
    for line in ('#SBATCH --array=0-7%4', '#SBATCH --cpus-per-task=8', '#SBATCH --mem=64G', '#SBATCH --gres=gpu:ada:1', '#SBATCH --time=08:00:00', '#SBATCH --nodelist=oignat01'):
        r.require(line in wrapper, 'independent SLURM resource topology')
    r.require('--dependency' not in wrapper and '--mode PRODUCTION' in wrapper and '--resume' in wrapper, 'independent launch policy')
    proposed = r.c4.read_json(r.ROOT / gate.PROPOSED_GATE)
    r.require(proposed['status'] == 'EXPLICIT_PRODUCTION_AUTHORIZED' and proposed['authorization_scope'] == 'P2_O2R1_ONLY' and proposed['authorized_passes'] == [gate.PASS] and proposed['pass_authorizations'] == gate.SCOPE, 'independent compatibility scope')
    r.require(proposed['authorization_path'] == str(gate.AUTH) and proposed['authorization_sha256'] == auth_sha and proposed['previous_pass_receipt_sha256'] == gate.P1_RECEIPT_SHA and not proposed['automatic_later_pass_submission'], 'independent compatibility binding')
    r.require(proposed['previous_compatibility_gate_sha256'] == gate.sha(gate.P1_GATE) == gate.sha(gate.GATE), 'P1 compatibility snapshot')
    r.require(contract['slurm'] == auth['runtime']['slurm'], 'independent runtime resource agreement')
    r.require(gate.empty_p2() == namespace and gate.verify_p1_chain()[1] == upstream, 'independent pre-submission drift')
    result = {'schema_version': 'maideup_pairwise_primary_p2_authorization_audit_v1',
              'status': 'PASS', 'authorization_scope': 'P2_O2R1_ONLY', 'authorization_path': str(gate.AUTH),
              'authorization_sha256': auth_sha, 'P1_receipt_status': 'PASS', 'P1_receipt_sha256': gate.P1_RECEIPT_SHA,
              'P1_independent_reconciliation_sha256': gate.P1_EVIDENCE['independent_audit'],
              'frozen_chain_expected': gate.EXPECTED, 'frozen_chain_observed': {path: gate.sha(path) for path in gate.EXPECTED},
              'namespace_pre_submission': namespace, 'controls': observed, 'decoding_status': 'PASS',
              'batch_size': 1, 'fingerprint_enforcement': 'PASS', 'qualified_runtime_contract_sha256': gate.sha(r.CONTRACT_REL),
              'proposed_compatibility_gate_path': str(gate.PROPOSED_GATE),
              'proposed_compatibility_gate_sha256': gate.sha(gate.PROPOSED_GATE),
              'auditor_sha256': r.c4.file_sha(Path(__file__)), 'P3_authorized': False, 'P4_authorized': False,
              'P3_submitted': False, 'P4_submitted': False, 'scientific_analysis': 'NOT PERFORMED',
              'scientific_outcomes_inspected': False, 'timestamp_utc': r.utc()}
    path = r.ROOT / gate.REPORT / 'independent_authorization_audit_v1.json'
    r.exclusive_json(path, result)
    path.chmod(0o444)
    print({'status': 'PASS', 'authorization_sha256': auth_sha, 'audit_sha256': r.c4.file_sha(path), 'controls': observed}, flush=True)


if __name__ == '__main__':
    main()
