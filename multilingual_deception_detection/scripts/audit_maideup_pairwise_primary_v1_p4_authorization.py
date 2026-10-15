#!/usr/bin/env python3
"""Independently reconstruct the three O1 input universes before P4 submission."""
import ast
from collections import Counter
import hashlib
from pathlib import Path

import authorize_maideup_pairwise_primary_v1_p4 as gate
import audit_maideup_pairwise_primary_v1_p3_authorization as previous_audit

r = gate.r


def independent_prior_chain():
    previous_audit.independent_prior_chain()
    for path, expected in gate.EXPECTED.items():
        r.require(gate.sha(path) == expected, 'independent frozen chain drift: ' + path)
    r.require(gate.sha(gate.P3_RECEIPT) == gate.P3_RECEIPT_SHA, 'independent P3 receipt hash')
    receipt = r.c4.read_json(r.ROOT / gate.P3_RECEIPT)
    r.require(receipt['status'] == 'PASS' and receipt['scope'] == 'PRODUCTION'
              and receipt['pass_id'] == 'P3_O1R2' and receipt['slurm_array_job_id'] == '2168573',
              'independent P3 PASS identity')
    r.require(receipt['experiment_id'] == r.p.EXPERIMENT_ID and receipt['production_version'] == r.VERSION,
              'independent P3 experiment/version')
    r.require(receipt['expected_calls'] == receipt['terminal_completed_calls'] ==
              receipt['counts']['expected'] == receipt['counts']['terminal_completed'] == 76792
              and receipt['terminal_infrastructure_failures'] == 0, 'independent P3 universe')
    for key in ('terminal_infrastructure_failure', 'missing', 'duplicate_terminal', 'conflicting_completed',
                'wrong_pass', 'wrong_judge', 'wrong_seed', 'wrong_fingerprint', 'wrong_prompt_input'):
        r.require(receipt['counts'][key] == 0, 'independent P3 unresolved accounting')
    for name, checksum in gate.P3_EVIDENCE.items():
        r.require(receipt[name + '_sha256'] == checksum == gate.sha(receipt[name + '_path']),
                  'independent P3 reconciliation evidence drift')
    audit = r.c4.read_json(r.ROOT / receipt['independent_audit_path'])
    r.require(audit['status'] == 'PASS' and audit['pass_id'] == 'P3_O1R2'
              and audit['counts'] == receipt['counts'] and audit['terminal_index_rows'] == 76792,
              'independent P3 reconciliation PASS')
    r.require(all(audit[key] == 0 for key in (
        'retry_policy_violations', 'corrupt_unreadable_records', 'provenance_mismatches',
        'fingerprint_mismatches', 'seed_mismatches', 'input_hash_mismatches',
        'wrong_pass_judge_records', 'qualification_canary_contamination')), 'independent P3 findings')
    for item in r.c4.read_json(r.ROOT / receipt['raw_output_inventory_path'])['files']:
        r.require(gate.sha(item['path']) == item['sha256']
                  and (r.ROOT / item['path']).stat().st_size == item['byte_size'], 'independent P3 raw drift')
    for path_key, hash_key in (
            ('authorization_path', 'authorization_sha256'), ('submission_receipt_path', 'submission_receipt_sha256'),
            ('qualified_reconciliation_receipt_path', 'qualified_reconciliation_receipt_sha256'),
            ('receipt_publisher_script_path', 'receipt_publisher_script_sha256')):
        r.require(gate.sha(receipt[path_key]) == receipt[hash_key], 'independent P3 provenance drift')
    auth = r.c4.read_json(r.ROOT / receipt['authorization_path'])
    for item in auth['bindings']:
        r.require(gate.sha(item['path']) == item['sha256'], 'independent P3 authorization drift')
    r.require(gate.sha(gate.prior.REPORT / 'independent_authorization_audit_v1.json') ==
              receipt['authorization_audit_sha256'], 'independent P3 authorization audit drift')
    r.require(gate.sha('scripts/audit_maideup_pairwise_primary_v1_p3_completion.py') ==
              receipt['independent_audit_script_sha256'] == audit['audit_script_sha256'], 'independent P3 auditor drift')
    r.require(receipt['P1_pass_receipt_sha256'] == gate.P1_RECEIPT_SHA
              and receipt['P2_pass_receipt_sha256'] == gate.P2_RECEIPT_SHA, 'independent prior receipt binding')
    r.require((r.ROOT / gate.P3_RECEIPT.with_suffix('.sha256')).read_text().split()[0] == gate.P3_RECEIPT_SHA,
              'independent P3 detached checksum')
    gate.c.verify_upstream()
    gate.c.verify_freeze()
    return dict(gate.EXPECTED)


def independent_namespace():
    directory = r.ROOT / r.PRODUCTION_REL / 'P4_O1R3'
    r.require(not directory.exists() or not any(path.is_file() for path in directory.rglob('*')),
              'independent P4 namespace not empty')
    for suffix in ('submission_intent_v1.json', 'submission_response_v1.json'):
        r.require(not (r.ROOT / r.PRODUCTION_REL / 'submissions' / ('P4_O1R3_' + suffix)).exists(),
                  'independent P4 submission already exists')
    return {'completed_calls': 0, 'attempt_records': 0, 'production_files': 0,
            'output_namespace': str(r.PRODUCTION_REL / 'P4_O1R3'), 'outcome_content_inspected': False}


def independent_universe():
    pass_ids = ('P1_O1R1', 'P3_O1R2', 'P4_O1R3')
    by_pair = {}
    for trial in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'execution_trial_manifest_v1.jsonl'):
        if trial['pass_id'] not in pass_ids:
            continue
        r.p.validate_execution_record(trial)
        cells = by_pair.setdefault(trial['pair_id'], {})
        r.require(trial['pass_id'] not in cells, 'duplicate independent pair/pass')
        cells[trial['pass_id']] = trial
    r.require(len(by_pair) == 9599 and all(set(cells) == set(pass_ids) for cells in by_pair.values()),
              'independent three-repeat trial universe')
    seeds = {}
    for pair in r.c4.jsonl(r.ROOT / r.c4.PAIR_REL):
        r.require(pair['pair_id'] not in seeds, 'duplicate frozen pair')
        seeds[pair['pair_id']] = tuple(pair['seed_' + repeat] for repeat in ('R1', 'R2', 'R3'))
    r.require(set(seeds) == set(by_pair), 'independent frozen pair universe')
    blind = {row['blind_review_key']: row for row in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'blind_review_store_v1.jsonl')}
    changing = {'trial_id', 'pass_id', 'pass_order', 'repeat_id', 'decoding_seed'}
    for pid, cells in by_pair.items():
        first, third, fourth = (cells[pass_id] for pass_id in pass_ids)
        r.require(first['orientation'] == third['orientation'] == fourth['orientation'] == 'O1'
                  and [first['repeat_id'], third['repeat_id'], fourth['repeat_id']] == ['R1', 'R2', 'R3'],
                  'independent O1/repeat identities')
        for key in r.p.EXECUTION_FIELDS - changing:
            r.require(first[key] == third[key] == fourth[key], 'independent scientific drift: ' + key)
        observed_seeds = tuple(cells[pass_id]['decoding_seed'] for pass_id in pass_ids)
        r.require(observed_seeds == seeds[pid] and len(set(observed_seeds)) == 3,
                  'independent frozen R1/R2/R3 manipulation')
        r.require(r.p.messages_for_execution(first, blind) == r.p.messages_for_execution(third, blind) ==
                  r.p.messages_for_execution(fourth, blind), 'independent model-visible input mismatch')
    del blind
    models = r.model_bindings()
    expected = {pass_id: {judge + '::' + cells[pass_id]['trial_id']
                         for cells in by_pair.values() for judge in gate.c.JUDGES} for pass_id in pass_ids}
    seen = {pass_id: set() for pass_id in pass_ids}
    judges, proof = Counter(), hashlib.sha256()
    for row in r.c4.jsonl(r.ROOT / r.CALL_REL):
        pass_id = row['pass_id']
        if pass_id not in pass_ids:
            continue
        r.require(set(row) == r.CALL_FIELDS and not set(row) & r.FORBIDDEN, 'independent call allowlist/blinding')
        cid, judge = row['call_id'], row['judge_id']
        r.require(cid in expected[pass_id] and cid not in seen[pass_id], 'independent call membership/duplicate')
        r.require(cid == judge + '::' + row['trial_id'], 'independent call identity')
        trial = by_pair[row['pair_id']][pass_id]
        for key in r.p.EXECUTION_FIELDS - {'schema_version'}:
            r.require(row[key] == trial[key], 'independent call/trial drift: ' + key)
        r.require(row['schema_version'] == 'maideup_pairwise_primary_production_call_v1'
                  and row['production_version'] == r.VERSION and type(row['batch_size']) is int
                  and row['batch_size'] == 1, 'independent production version/B1')
        r.require(row['model_fingerprint_sha256'] == models[judge]['model_fingerprint_sha256'],
                  'independent checkpoint/tokenizer/template binding')
        seen[pass_id].add(cid)
        if pass_id == 'P4_O1R3':
            first, third = by_pair[row['pair_id']]['P1_O1R1'], by_pair[row['pair_id']]['P3_O1R2']
            judges[judge] += 1
            proof.update(r.canonical({
                'p1_call_id': judge + '::' + first['trial_id'], 'p3_call_id': judge + '::' + third['trial_id'],
                'p4_call_id': cid, 'seed_R1': first['decoding_seed'], 'seed_R2': third['decoding_seed'],
                'seed_R3': row['decoding_seed'], 'review_A_blind_key': row['review_A_blind_key'],
                'review_B_blind_key': row['review_B_blind_key'], 'language': row['language'],
                'messages_sha256': row['messages_sha256'], 'user_content_sha256': row['user_content_sha256']}))
    r.require(all(seen[pass_id] == expected[pass_id] and len(seen[pass_id]) == 76792 for pass_id in pass_ids),
              'independent expected call universes')
    r.require(set(judges) == set(gate.c.JUDGES) and set(judges.values()) == {9599}, 'independent judge counts')
    tids = {trial['trial_id'] for cells in by_pair.values() for trial in cells.values()}
    for backend in r.c4.BACKENDS:
        native = {}
        for entry in r.c4.jsonl(r.ROOT / r.c5.REPORT_REL / backend / 'sweep/native_inputs.jsonl'):
            if entry['trial_id'] not in tids:
                continue
            r.require(entry['trial_id'] not in native, 'duplicate qualified input')
            native[entry['trial_id']] = tuple(entry[key] for key in (
                'input_ids_sha256', 'input_token_count', 'attention_mask_sha256'))
        r.require(set(native) == tids, 'independent missing tokenized inputs')
        for cells in by_pair.values():
            first, third, fourth = (native[cells[pass_id]['trial_id']] for pass_id in pass_ids)
            r.require(first == third == fourth and all(value is not None for value in fourth),
                      'independent tokenized input drift')
    units = [unit for unit in r.c4.jsonl(r.ROOT / r.UNIT_REL) if unit['pass_id'] == 'P4_O1R3']
    r.require(len(units) == 8, 'independent task count')
    for number, unit in enumerate(units):
        backend = r.c4.BACKENDS[number]
        r.require(set(unit) == r.UNIT_FIELDS and unit['backend_id'] == backend
                  and unit['judge_id'] == 'pairwise_primary_v1::' + backend and unit['pass_order'] == 4,
                  'independent task mapping/identity')
        r.require(unit['expected_calls'] == 9599
                  and unit['output_namespace'] == str(r.PRODUCTION_REL / 'P4_O1R3' / backend)
                  and unit['call_manifest_sha256'] == gate.sha(r.CALL_REL)
                  and unit['model_fingerprint_sha256'] == models[unit['judge_id']]['model_fingerprint_sha256'],
                  'independent unit provenance')
    return {'pairs': 9599, 'calls': 76792, 'unique_call_ids': 76792, 'judges': 8,
            'calls_per_judge': dict(judges), 'duplicates': 0, 'missing': 0,
            'exact_O1_review_placement_matches': 76792, 'exact_language_identity_matches': 76792,
            'exact_prompt_input_identity_matches': 76792, 'exact_native_input_identity_matches': 76792,
            'frozen_R3_seed_bindings': 76792, 'R1_R3_seed_distinctions': 76792, 'R2_R3_seed_distinctions': 76792,
            'non_seed_setting_mismatches': 0, 'forbidden_model_visible_fields': 0,
            'three_repeat_binding_sha256': proof.hexdigest(),
            'task_to_judge': {str(i): backend for i, backend in enumerate(r.c4.BACKENDS)}}


def main():
    upstream, namespace = independent_prior_chain(), independent_namespace()
    auth = r.c4.read_json(r.ROOT / gate.AUTH)
    auth_sha = gate.sha(gate.AUTH)
    r.require((r.ROOT / gate.AUTH.with_suffix('.sha256')).read_text().split()[0] == auth_sha,
              'independent detached authorization')
    r.require(auth['status'] == 'AUTHORIZED_P4_ONLY' and auth['authorization_scope'] == 'P4_O1R3_ONLY'
              and auth['authorized_passes'] == ['P4_O1R3'] and auth['pass_authorizations'] == gate.SCOPE,
              'independent P4-only authorization')
    r.require(auth['P4_authorized'] and auth['final_production_generation_pass']
              and not auth['automatic_later_pass_submission'] and not auth['automatic_analysis']
              and not auth['analysis_unlocked'], 'independent final-pass boundary')
    r.require(auth['expected_p4_calls'] == 76792 and auth['expected_judge_tasks'] == 8
              and auth['calls_per_judge'] == 9599 and auth['batch_size'] == 1
              and auth['max_concurrent_gpu_tasks'] == 4, 'independent topology')
    r.require(auth['frozen_chain'] == upstream, 'independent frozen-chain binding')
    for number, checksum in ((1, gate.P1_RECEIPT_SHA), (2, gate.P2_RECEIPT_SHA), (3, gate.P3_RECEIPT_SHA)):
        r.require(auth[f'P{number}_pass_receipt_sha256'] == checksum, 'independent prior PASS binding')
    for item in auth['bindings']:
        r.require(gate.sha(item['path']) == item['sha256'], 'independent authorization artifact drift')
    observed = independent_universe()
    r.require(observed == auth['p4_universe'], 'primary/independent controls disagreement')
    contract = r.verify_contract()
    r.require(gate.sha(r.CONTRACT_REL) == 'db297573955cac6859c4309f3560b3ba4f7fe4a29c6272f1d6d1d259fd118c5c',
              'independent qualified contract v2')
    r.require(contract['generation_kwargs'] == {'do_sample': True, 'temperature': 1.0, 'top_p': 1.0,
              'top_k': 0, 'num_beams': 1, 'max_new_tokens': 64, 'num_return_sequences': 1}, 'independent decoding')
    r.require(contract['batch_size'] == 1 and contract['maximum_infrastructure_attempts'] == 3
              and contract['fresh_context'] and contract['model_invalid_terminal'], 'independent terminal/retry policy')
    r.require(r.p.text_sha(ast.dump(ast.Module(body=r.qualified_native_b1_ast(), type_ignores=[]),
                                  include_attributes=False)) == contract['native_b1_ast_sha256'], 'qualified B1 branch')
    models = r.model_bindings()
    r.require(auth['model_fingerprints'] == {judge: model['model_fingerprint_sha256'] for judge, model in models.items()},
              'independent fingerprint enforcement')
    qwen = models['pairwise_primary_v1::qwen35_9b']
    r.require(qwen['thinking_disabled'] and qwen['chat_template_kwargs']['enable_thinking'] is False,
              'independent Qwen thinking disabled')
    wrapper = (r.ROOT / 'slurm/run_maideup_pairwise_primary_v1_production.sbatch').read_text()
    for line in ('#SBATCH --array=0-7%4', '#SBATCH --cpus-per-task=8', '#SBATCH --mem=64G',
                 '#SBATCH --gres=gpu:ada:1', '#SBATCH --time=08:00:00', '#SBATCH --nodelist=oignat01',
                 '#SBATCH --no-requeue', 'BACKENDS=(' + ' '.join(r.c4.BACKENDS) + ')'):
        r.require(line in wrapper, 'independent SLURM topology/mapping')
    r.require('--dependency' not in wrapper and '--mode PRODUCTION' in wrapper and '--resume' in wrapper,
              'independent qualified launch')
    proposed = r.c4.read_json(r.ROOT / gate.PROPOSED_GATE)
    r.require(proposed['status'] == 'EXPLICIT_PRODUCTION_AUTHORIZED'
              and proposed['authorization_scope'] == 'P4_O1R3_ONLY'
              and proposed['authorized_passes'] == ['P4_O1R3'] and proposed['pass_authorizations'] == gate.SCOPE,
              'independent compatibility scope')
    r.require(proposed['authorization_path'] == str(gate.AUTH) and proposed['authorization_sha256'] == auth_sha
              and proposed['previous_pass_receipt_sha256'] == gate.P3_RECEIPT_SHA
              and not proposed['automatic_analysis'] and not proposed['automatic_later_pass_submission']
              and not proposed['analysis_unlocked'], 'independent compatibility bindings')
    r.require(proposed['previous_compatibility_gate_sha256'] == gate.sha(gate.P3_GATE) ==
              gate.sha(gate.GATE) == gate.ACTIVE_P3_GATE_SHA, 'independent P3 gate snapshot')
    r.require(contract['slurm'] == auth['runtime']['slurm'], 'independent resource agreement')
    r.require(independent_namespace() == namespace and independent_prior_chain() == upstream,
              'independent pre-submission drift')
    result = {'schema_version': 'maideup_pairwise_primary_p4_authorization_audit_v1', 'status': 'PASS',
              'authorization_scope': 'P4_O1R3_ONLY', 'authorization_path': str(gate.AUTH),
              'authorization_sha256': auth_sha, 'frozen_chain_expected': gate.EXPECTED,
              'frozen_chain_observed': {path: gate.sha(path) for path in gate.EXPECTED},
              'namespace_pre_submission': namespace, 'controls': observed, 'decoding_status': 'PASS',
              'batch_size': 1, 'fingerprint_enforcement': 'PASS', 'qualified_runtime_contract_sha256': gate.sha(r.CONTRACT_REL),
              'proposed_compatibility_gate_path': str(gate.PROPOSED_GATE),
              'proposed_compatibility_gate_sha256': gate.sha(gate.PROPOSED_GATE),
              'auditor_sha256': r.c4.file_sha(Path(__file__)), 'P4_authorized': True, 'P4_submitted': False,
              'automatic_analysis': False, 'analysis_unlocked': False, 'scientific_analysis': 'NOT PERFORMED',
              'scientific_outcomes_inspected': False, 'timestamp_utc': r.utc()}
    for number, checksum in ((1, gate.P1_RECEIPT_SHA), (2, gate.P2_RECEIPT_SHA), (3, gate.P3_RECEIPT_SHA)):
        result[f'P{number}_receipt_status'] = 'PASS'
        result[f'P{number}_receipt_sha256'] = checksum
    path = r.ROOT / gate.REPORT / 'independent_authorization_audit_v1.json'
    r.exclusive_json(path, result)
    path.chmod(0o444)
    with path.with_suffix('.sha256').open('x') as handle:
        handle.write(r.c4.file_sha(path) + '  ' + path.name + '\n')
    path.with_suffix('.sha256').chmod(0o444)
    print({'status': 'PASS', 'authorization_sha256': auth_sha,
           'audit_sha256': r.c4.file_sha(path), 'controls': observed}, flush=True)


if __name__ == '__main__':
    main()
