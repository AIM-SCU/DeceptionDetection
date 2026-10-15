#!/usr/bin/env python3
"""Independent, outcome-free four-pass raw production audit and composition gate.

Replays raw histories independently of both C6 ledger_state and the P4 auditor.
Checks parser integrity, but never aggregates or compares generated assignments.
Publishes the composition only after the independent global audit passes.
"""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path

import audit_maideup_pairwise_primary_v1_p4_completion as bindings

r = bindings.r
REPORT = Path('reports/maideup_pairwise_primary_v1/production_complete_v1')
AUDIT = REPORT / 'independent_global_production_audit_v1.json'
COMPOSITION = r.PRODUCTION_REL / 'production_complete_composition_v1.json'
PASSES = tuple(item[0] for item in r.p.PASSES)
PRIOR = {
    PASSES[0]: bindings.retest_audit.gate.P1_RECEIPT_SHA,
    PASSES[1]: bindings.retest_audit.gate.P2_RECEIPT_SHA,
    PASSES[2]: bindings.retest_audit.gate.P3_RECEIPT_SHA,
}
CONTROL_KEYS = (
    'review_A_blind_key', 'review_B_blind_key', 'review_A_rendered_review_sha256',
    'review_B_rendered_review_sha256', 'language', 'user_content_sha256',
    'messages_sha256', 'input_ids_sha256', 'input_token_count', 'attention_mask_sha256',
    'model_fingerprint_sha256', 'tokenizer_config_sha256', 'chat_template_sha256',
    'decoding_contract_sha256', 'effective_generation_kwargs', 'batch_size',
)


def freeze(path, payload):
    path = r.ROOT / path
    r.exclusive_json(path, payload)
    with path.with_suffix('.sha256').open('x') as handle:
        handle.write(r.c4.file_sha(path) + '  ' + path.name + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    r.fsync_directory(path.parent)
    path.chmod(0o444)
    path.with_suffix('.sha256').chmod(0o444)


def history_step(state, row):
    """Global audit's own event replay, including durable token finalization."""
    n, phase = row['attempt_number'], row['event']
    r.require(type(n) is int and 1 <= n <= 3, 'global: illegal attempt number')
    if phase == 'started':
        r.require(n == state.get('n', 0) + 1 and state.get('phase') in
                  (None, 'infrastructure_failure'), 'global: retry after terminal/incomplete attempt')
    else:
        r.require(n == state.get('n'), 'global: event without matching start')
        previous = {'tokens_completed': 'started', 'completed_generation': 'tokens_completed',
                    'infrastructure_failure': 'started'}
        r.require(phase in previous and state.get('phase') == previous[phase],
                  'global: duplicate/conflicting/out-of-order event')
    keys = ('generated_continuation_token_ids', 'input_ids_sha256', 'input_token_count',
            'attention_mask_sha256', 'applied_seed', 'continuation_sha256',
            'continuation_length', 'header_sha256', 'gpu_uuid')
    if phase == 'tokens_completed':
        state['tokens'] = tuple(row[key] for key in keys)
    elif phase == 'completed_generation':
        r.require(state.pop('tokens') == tuple(row[key] for key in keys),
                  'global: terminal differs from durable token generation')
    state.update(n=n, phase=phase)


def register_unit(units, pair_id, judge_id, pass_id):
    key = (pair_id, judge_id)
    mask = units.get(key, 0)
    bit = 1 << PASSES.index(pass_id)
    r.require(not mask & bit, 'global: duplicate pair/judge/pass scientific unit')
    units[key] = mask | bit


def receipt_binding(number, pass_id):
    path = r.PRODUCTION_REL / pass_id / 'reconciliation' / f'pass{number}_reconciliation_receipt_v1.json'
    digest = bindings.sha(path)
    if pass_id in PRIOR:
        r.require(digest == PRIOR[pass_id], 'STOP: global prior receipt hash drift')
    r.require((r.ROOT / path.with_suffix('.sha256')).read_text().split()[0] == digest,
              'global: detached PASS receipt hash')
    receipt = r.c4.read_json(r.ROOT / path)
    r.require(receipt['status'] == 'PASS' and receipt['scope'] == 'PRODUCTION'
              and receipt['pass_id'] == pass_id and receipt['experiment_id'] == r.p.EXPERIMENT_ID
              and receipt['production_version'] == r.VERSION, 'global: authentic PASS identity')
    r.require(receipt['expected_calls'] == receipt['terminal_completed_calls'] == 76792
              and receipt['terminal_infrastructure_failures'] == 0, 'global: receipt universe')
    r.require(all(receipt['counts'][key] == 0 for key in (
        'terminal_infrastructure_failure', 'missing', 'duplicate_terminal', 'conflicting_completed',
        'wrong_pass', 'wrong_judge', 'wrong_seed', 'wrong_fingerprint', 'wrong_prompt_input')),
        'global: unresolved receipt accounting')
    artifact = {'pass_id': pass_id, 'receipt_path': str(path), 'receipt_sha256': digest}
    for name in ('canonical_terminal_index', 'raw_output_inventory', 'independent_audit'):
        pk, hk = name + '_path', name + '_sha256'
        r.require(bindings.sha(receipt[pk]) == receipt[hk], 'global: bound artifact drift')
        artifact[pk], artifact[hk] = receipt[pk], receipt[hk]
    independent = r.c4.read_json(r.ROOT / receipt['independent_audit_path'])
    r.require(independent['status'] == 'PASS' and independent['pass_id'] == pass_id
              and independent['counts'] == receipt['counts'] and independent['terminal_index_rows'] == 76792,
              'global: independent per-pass audit identity')
    r.require(all(independent[key] == 0 for key in (
        'retry_policy_violations', 'corrupt_unreadable_records', 'provenance_mismatches',
        'qualification_canary_contamination')), 'global: per-pass audit findings')
    if number == 4:
        r.require(receipt['slurm_array_job_id'] == bindings.JOB
                  and receipt['authorization_sha256'] == bindings.sha(bindings.AUTH)
                  and receipt['submission_receipt_sha256'] == bindings.sha(bindings.SUBMISSION)
                  and receipt['independent_audit_script_sha256'] ==
                  r.c4.file_sha(Path(bindings.__file__)) == independent['audit_script_sha256'],
                  'global: P4 receipt authorization/implementation binding')
        for previous, expected in enumerate(PRIOR.values(), 1):
            r.require(receipt[f'P{previous}_pass_receipt_sha256'] == expected,
                      'global: P4/prior receipt binding')
    return receipt, artifact


def audit():
    auth, sub, upstream = bindings.frozen_bindings()
    production = r.ROOT / r.PRODUCTION_REL
    r.require({path.name for path in production.iterdir()} <= set(PASSES) | {
        'submissions', COMPOSITION.name, COMPOSITION.with_suffix('.sha256').name},
        'global: foreign production namespace')
    pairs = {}
    for pair in r.c4.jsonl(r.ROOT / r.c4.PAIR_REL):
        r.require(pair['pair_id'] not in pairs, 'global: duplicate frozen pair')
        pairs[pair['pair_id']] = {repeat: pair['seed_' + repeat] for repeat in ('R1', 'R2', 'R3')}
    trials = {}
    for trial in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'execution_trial_manifest_v1.jsonl'):
        r.p.validate_execution_record(trial)
        r.require(trial['trial_id'] not in trials and trial['pair_id'] in pairs,
                  'global: duplicate/foreign execution trial')
        r.require(trial['decoding_seed'] == pairs[trial['pair_id']][trial['repeat_id']],
                  'global: frozen seed/orientation/repeat drift')
        trials[trial['trial_id']] = trial
    r.require(len(pairs) == 9599 and len(trials) == 38396, 'global: frozen trial universe')
    expected_ids = {judge + '::' + trial_id for judge in bindings.contracts.JUDGES for trial_id in trials}
    r.require(len(expected_ids) == 307168, 'global: unique expected scientific universe')
    actual_ids, units, controls = set(), {}, {}
    per_pass, per_judge, artifacts, per_cell, evidence = {}, Counter(), [], [], {}
    runtime_hashes = {
        'runner_sha256': bindings.sha('scripts/run_maideup_pairwise_primary_v1_production.py'),
        'production_contract_sha256': bindings.sha(r.CONTRACT_REL),
        'execution_manifest_sha256': bindings.sha(r.c4.DATA_REL / 'execution_trial_manifest_v1.jsonl'),
        'call_manifest_sha256': bindings.sha(r.CALL_REL),
        'decoding_contract_sha256': bindings.sha(r.c4.CONFIG_REL / 'decoding_contract_v1.json'),
    }
    total_retries, max_attempt, control_matches = 0, 0, Counter()
    for number, pass_id in enumerate(PASSES, 1):
        receipt, artifact = receipt_binding(number, pass_id)
        r.require({path.name for path in (production / pass_id).iterdir()} <=
                  set(r.c4.BACKENDS) | {'reconciliation'}, 'global: foreign pass output')
        artifacts.append(artifact)
        inventory = r.c4.read_json(r.ROOT / receipt['raw_output_inventory_path'])['files']
        inventory_map = {}
        for item in inventory:
            r.require(item['path'] not in inventory_map and item['pass_id'] == pass_id
                      and item['judge'] in r.c4.BACKENDS, 'global: inventory ownership/duplicate')
            path = r.ROOT / item['path']
            r.require(bindings.sha(item['path']) == item['sha256']
                      and path.stat().st_size == item['byte_size'], 'global: raw inventory drift')
            inventory_map[item['path']] = item
            evidence[item['path']] = item['sha256']
        grouped = {backend: {} for backend in r.c4.BACKENDS}
        for call in r.c4.jsonl(r.ROOT / r.CALL_REL):
            if call['pass_id'] != pass_id:
                continue
            trial = r.execution_for_call(call)
            r.require(trial == trials[call['trial_id']] and call['call_id'] in expected_ids,
                      'global: call/execution/expected universe drift')
            cells = grouped[call['judge_id'].split('::')[1]]
            r.require(call['call_id'] not in cells, 'global: duplicate expected call')
            cells[call['call_id']] = call
        indexes = {backend: {} for backend in r.c4.BACKENDS}
        for index in r.c4.jsonl(r.ROOT / receipt['canonical_terminal_index_path']):
            r.require(index['pass_id'] == pass_id and index['call_id'] in expected_ids,
                      'global: canonical index contamination')
            backend = index['judge_id'].split('::')[1]
            cell = indexes[backend]
            r.require(index['call_id'] not in cell, 'global: duplicate canonical terminal')
            cell[index['call_id']] = index
        pass_total, parser_counts = 0, Counter()
        for task, backend in enumerate(r.c4.BACKENDS):
            calls, index = grouped[backend], indexes[backend]
            r.require(len(calls) == len(index) == 9599 and set(calls) == set(index),
                      'global: per-judge/pass canonical universe')
            native = r.native_reference_inputs(backend, {call['trial_id'] for call in calls.values()})
            directory = r.ROOT / r.PRODUCTION_REL / pass_id / backend
            histories, terminal_ids, headers, header_hashes = {}, set(), {}, {}
            ledgers = sorted(directory.glob('attempts_*.jsonl'))
            r.require([p.name for p in ledgers] == [f'attempts_{i:06d}.jsonl' for i in range(len(ledgers))],
                      'global: noncanonical/missing ledger segment')
            for file in directory.rglob('*'):
                if file.is_file() and file.name != '.writer.lock':
                    rel_file = str(file.relative_to(r.ROOT))
                    r.require(rel_file in inventory_map and not file.name.endswith('.tmp'),
                              'global: un-inventoried/incomplete output')
                    r.require(file.suffix == '.json' or file in ledgers,
                              'global: unknown/contaminating output file')
            for path in ledgers:
                rel = str(path.relative_to(r.ROOT))
                r.require(rel in inventory_map, 'global: un-inventoried raw ledger')
                offset, records = 0, 0
                with path.open('rb') as handle:
                    for line_number, line in enumerate(handle, 1):
                        r.require(line.endswith(b'\n'), 'global: corrupt/incomplete raw record')
                        row = r.p.strict_json(line.decode('utf-8'))
                        cid = row['call_id']
                        r.require(cid in calls and row['canary_only'] is False and row['scientific_use'] is True,
                                  'global: wrong pass/judge/canary record')
                        r.validate_attempt(row, calls[cid], native[row['trial_id']], check_header=False)
                        r.require(row['output_namespace'] == str(directory.relative_to(r.ROOT)),
                                  'global: wrong raw namespace')
                        header_path = row['header_path']
                        r.require((r.ROOT / header_path).resolve().is_relative_to(directory.resolve()),
                                  'global: foreign header')
                        if header_path not in headers:
                            r.require(bindings.sha(header_path) == row['header_sha256'], 'global: header hash')
                            header = r.c4.read_json(r.ROOT / header_path)
                            proof_path = Path(header_path).parent / 'fingerprint_verification.json'
                            proof = r.c4.read_json(r.ROOT / proof_path)
                            r.require(bindings.sha(proof_path) == header['fingerprint_verification_sha256']
                                      and proof['verified_this_job'] is True and proof['backend_key'] == backend
                                      and proof['slurm_job_id'] == header['slurm_job_id']
                                      and proof['backend_fingerprint_sha256'] == proof['expected_backend_fingerprint_sha256']
                                      == auth['model_fingerprints'][row['judge_id']], 'global: checkpoint fingerprint proof')
                            r.require(header['canary_only'] is False and header['scientific_use'] is True
                                      and header['pass_id'] == pass_id and header['judge_id'] == row['judge_id']
                                      and header['production_version'] == r.VERSION, 'global: header identity')
                            model = r.model_bindings()[row['judge_id']]
                            r.require(header['tokenizer_config_sha256'] == model['tokenizer_config_sha256']
                                      and header['chat_template_sha256'] == model['chat_template_value_sha256'],
                                      'global: tokenizer/template drift')
                            headers[header_path] = header
                            header_hashes[header_path] = row['header_sha256']
                        header = headers[header_path]
                        r.require(row['header_sha256'] == header_hashes[header_path],
                                  'global: raw/header hash binding drift')
                        for key, expected in runtime_hashes.items():
                            r.require(row[key] == header[key] == expected, 'global: runtime provenance drift')
                        for key in ('model_fingerprint_sha256', 'gpu_uuid', 'gpu_model', 'dtype',
                                    'tokenizer_config_sha256', 'chat_template_sha256', 'slurm_job_id', 'slurm_task_id'):
                            r.require(row[key] == header[key], 'global: raw/header drift')
                        scheduler = receipt['slurm_tasks'][str(task)]
                        r.require(row['slurm_task_id'] == str(task) and row['slurm_job_id'] == scheduler['JobIDRaw']
                                  and scheduler['JobID'] == receipt['slurm_array_job_id'] + '_' + str(task)
                                  and scheduler['judge'] == backend and scheduler['State'] == 'COMPLETED'
                                  and scheduler['ExitCode'] == '0:0',
                                  'global: SLURM task/array provenance')
                        history_step(histories.setdefault(cid, {}), row)
                        if row['event'] == 'completed_generation':
                            chosen = index[cid]
                            r.require(cid not in terminal_ids and cid not in actual_ids, 'global: duplicate terminal call')
                            r.require(chosen['raw_ledger_path'] == rel
                                      and chosen['raw_ledger_sha256'] == inventory_map[rel]['sha256']
                                      and chosen['raw_line_number'] == line_number and chosen['raw_byte_offset'] == offset
                                      and chosen['raw_byte_length'] == len(line)
                                      and chosen['raw_record_sha256'] == hashlib.sha256(line).hexdigest()
                                      and chosen['terminal_record_sha256'] == hashlib.sha256(r.canonical(row)).hexdigest(),
                                      'global: canonical terminal selection/pointer')
                            for key in set(chosen) & set(row):
                                r.require(chosen[key] == row[key], 'global: canonical/raw provenance mismatch')
                            terminal_ids.add(cid)
                            actual_ids.add(cid)
                            register_unit(units, row['pair_id'], row['judge_id'], pass_id)
                            if pass_id != PASSES[1]:
                                key = row['pair_id'], row['judge_id']
                                control = r.canonical({field: row[field] for field in CONTROL_KEYS})
                                if number == 1:
                                    controls[key] = control
                                else:
                                    r.require(controls[key] == control, 'global: actual three-repeat O1/input identity drift')
                                    control_matches[pass_id] += 1
                            parser_counts[row['parser_status']] += 1
                        offset += len(line)
                        records += 1
                r.require(records == inventory_map[rel]['record_count'] and offset == inventory_map[rel]['byte_size']
                          and bindings.sha(rel) == inventory_map[rel]['sha256'], 'global: raw ledger count/byte drift')
            r.require(set(histories) == set(calls) == terminal_ids
                      and all(state['phase'] == 'completed_generation' for state in histories.values()),
                      'global: unresolved infrastructure/missing terminal')
            attempts = max(state['n'] for state in histories.values())
            retries = sum(state['n'] > 1 for state in histories.values())
            total_retries += retries
            max_attempt = max(max_attempt, attempts)
            pass_total += len(terminal_ids)
            per_judge[backend] += len(terminal_ids)
            per_cell.append({'pass_id': pass_id, 'judge': backend, 'terminal_completed': len(terminal_ids),
                             'maximum_attempt': attempts, 'retry_calls': retries})
            print('global audit:', pass_id, backend, len(terminal_ids), 'completed', flush=True)
        r.require(pass_total == 76792 and parser_counts['model_valid'] == receipt['counts']['parser_valid']
                  and parser_counts['model_invalid'] == receipt['counts']['parser_invalid'],
                  'global: raw/pass receipt operational accounting')
        per_pass[pass_id] = pass_total
    r.require(actual_ids == expected_ids and len(actual_ids) == 307168, 'global: missing/foreign scientific calls')
    r.require(set(per_judge) == set(r.c4.BACKENDS) and set(per_judge.values()) == {38396},
              'global: judge accounting')
    r.require(len(units) == 76792 and all(mask == 15 for mask in units.values()), 'global: incomplete four-call units')
    r.require(len(controls) == 76792 and set(control_matches.values()) == {76792}, 'global: actual O1 input accounting')
    r.require(bindings.frozen_bindings()[2] == upstream, 'global: frozen chain changed during audit')
    for path, digest in evidence.items():
        r.require(bindings.sha(path) == digest, 'global: raw evidence changed during audit')
    result = {
        'schema_version': 'maideup_pairwise_primary_independent_global_production_audit_v1',
        'status': 'PASS', 'experiment_id': r.p.EXPERIMENT_ID, 'production_version': r.VERSION,
        'expected_scientific_calls': 307168, 'terminal_completed_calls': len(actual_ids),
        'unique_scientific_calls': len(actual_ids), 'missing': 0, 'duplicate_conflict': 0,
        'unresolved_infrastructure_terminals': 0, 'provenance_mismatches': 0,
        'qualification_canary_contamination': 0, 'retry_policy_violations': 0,
        'per_pass': per_pass, 'per_judge': dict(per_judge), 'per_judge_pass': per_cell,
        'pair_judge_units': len(units), 'complete_four_call_units': len(units),
        'actual_O1_P1_P3_input_matches': control_matches[PASSES[2]],
        'actual_O1_P1_P4_input_matches': control_matches[PASSES[3]],
        'frozen_seed_orientation_repeat_bindings': len(actual_ids),
        'retry_calls': total_retries, 'maximum_attempt_observed': max_attempt,
        'pass_artifacts': artifacts, 'frozen_chain': upstream, 'model_fingerprints': auth['model_fingerprints'],
        'production_contract_path': str(r.CONTRACT_REL), 'production_contract_sha256': bindings.sha(r.CONTRACT_REL),
        'analysis_freeze_path': str(bindings.contracts.FREEZE), 'analysis_freeze_sha256': bindings.sha(bindings.contracts.FREEZE),
        'audit_script_path': str(Path(__file__).resolve().relative_to(r.ROOT)),
        'audit_script_sha256': r.c4.file_sha(Path(__file__)), 'raw_histories_replayed_independently': True,
        'scientific_analysis': 'NOT PERFORMED', 'scientific_outcomes_compared': False,
        'analysis_unlocked': False, 'timestamp_utc': r.utc(),
    }
    freeze(AUDIT, result)
    print({'status': 'PASS', 'global_audit_sha256': bindings.sha(AUDIT)}, flush=True)


def composition():
    auth, sub, upstream = bindings.frozen_bindings()
    result = r.c4.read_json(r.ROOT / AUDIT)
    r.require(result['status'] == 'PASS' and result['expected_scientific_calls'] ==
              result['terminal_completed_calls'] == result['unique_scientific_calls'] == 307168,
              'composition: independent global PASS required')
    r.require(all(result[key] == 0 for key in (
        'missing', 'duplicate_conflict', 'unresolved_infrastructure_terminals',
        'provenance_mismatches', 'qualification_canary_contamination', 'retry_policy_violations'))
        and result['pair_judge_units'] == result['complete_four_call_units'] == 76792
        and set(result['per_pass']) == set(PASSES) and set(result['per_pass'].values()) == {76792}
        and set(result['per_judge']) == set(r.c4.BACKENDS) and set(result['per_judge'].values()) == {38396},
        'composition: unresolved global findings/composition counts')
    r.require(result['audit_script_sha256'] == r.c4.file_sha(Path(__file__))
              and result['frozen_chain'] == upstream, 'composition: global audit implementation/chain drift')
    r.require((r.ROOT / AUDIT.with_suffix('.sha256')).read_text().split()[0] == bindings.sha(AUDIT),
              'composition: detached global audit drift')
    for number, pass_id in enumerate(PASSES, 1):
        receipt, artifact = receipt_binding(number, pass_id)
        r.require(artifact == result['pass_artifacts'][number - 1], 'composition: pass artifacts drift')
        for item in r.c4.read_json(r.ROOT / receipt['raw_output_inventory_path'])['files']:
            r.require(bindings.sha(item['path']) == item['sha256'], 'composition: raw evidence drift')
    payload = {
        'schema_version': 'maideup_pairwise_primary_production_complete_composition_v1',
        'status': 'PRODUCTION_COMPLETE_ANALYSIS_READY', 'scope': 'PRODUCTION',
        'experiment_id': r.p.EXPERIMENT_ID, 'production_version': r.VERSION,
        'pass_artifacts': result['pass_artifacts'], 'expected_scientific_calls': 307168,
        'terminal_completed_calls': 307168, 'unique_scientific_calls': 307168,
        'missing': 0, 'duplicate_conflict': 0, 'unresolved_infrastructure_terminals': 0,
        'per_pass': result['per_pass'], 'per_judge': result['per_judge'],
        'pair_judge_units': 76792, 'complete_four_call_units': 76792,
        'per_judge_pass': result['per_judge_pass'], 'frozen_chain': upstream,
        'model_fingerprints': auth['model_fingerprints'],
        'production_contract_path': result['production_contract_path'],
        'production_contract_sha256': result['production_contract_sha256'],
        'analysis_freeze_path': result['analysis_freeze_path'], 'analysis_freeze_sha256': result['analysis_freeze_sha256'],
        'independent_global_audit_path': str(AUDIT), 'independent_global_audit_sha256': bindings.sha(AUDIT),
        'composition_publisher_script_path': result['audit_script_path'],
        'composition_publisher_script_sha256': result['audit_script_sha256'],
        'scientific_analysis': 'NOT PERFORMED', 'analysis_unlocked': False, 'automatic_analysis': False,
        'next_gate': 'UNLOCK AND RUN FROZEN CHECKPOINT-7 ANALYSIS', 'timestamp_utc': r.utc(),
    }
    freeze(COMPOSITION, payload)
    print({'status': payload['status'], 'composition_path': str(COMPOSITION),
           'composition_sha256': bindings.sha(COMPOSITION)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('audit', 'composition'))
    args = parser.parse_args()
    {'audit': audit, 'composition': composition}[args.stage]()
