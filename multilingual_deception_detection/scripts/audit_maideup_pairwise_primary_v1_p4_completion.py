#!/usr/bin/env python3
"""Independent operational P4 audit; never evaluate or aggregate assignments.

Uses frozen C6 per-record validation, with separate history reconstruction,
terminal selection, universe accounting, and byte-addressed evidence pointers.
Does not import the production runner, ledger_state, or scientific analysis.
"""
import argparse
from collections import Counter
import csv
import hashlib
import os
from pathlib import Path

import maideup_pairwise_primary_v1_analysis_contract as contracts
import audit_maideup_pairwise_primary_v1_p4_authorization as retest_audit

r = contracts.r
PASS = 'P4_O1R3'
JOB = '2168647'
REPORT = Path('reports/maideup_pairwise_primary_v1/p4_completion_v1')
AUTH = Path('configs/judge/maideup_pairwise_primary_v1/production_authorization_p4_v1.json')
AUTH_AUDIT = Path('reports/maideup_pairwise_primary_v1/p4_production_authorization_v1/independent_authorization_audit_v1.json')
SUBMISSION = AUTH_AUDIT.parent / 'p4_submission_receipt_v1.json'
SLURM = Path('reports/maideup_pairwise_primary_v1/p4_completion_v1/slurm_accounting_2168647_v1.txt')
BINDINGS = {
    str(AUTH): 'eb4888d3af371de35efee35940a3c1027a3dd3c878135b01f68ede8d83cdf829',
    str(AUTH_AUDIT): 'fe38a41c1658e328dcf8fce5c3eeae60f748bab6488d22ecf2e8a4eb648bb7f8',
    str(SUBMISSION): '369d8a058a25b34b3e1c47d1935f5c6802d350d1b09c10f48ae914d3c81db3eb',
}


def sha(path):
    return r.c4.file_sha(r.ROOT / path)


def frozen_bindings():
    for path, expected in BINDINGS.items():
        r.require(sha(path) == expected, 'STOP: gate binding drift: ' + path)
    auth = r.c4.read_json(r.ROOT / AUTH)
    sub = r.c4.read_json(r.ROOT / SUBMISSION)
    r.require(auth['status'] == 'AUTHORIZED_P4_ONLY' and auth['authorized_passes'] == [PASS], 'P4 authorization')
    r.require(sub['slurm_array_job_id'] == JOB and sub['pass_id'] == PASS, 'submission/job binding')
    r.require(sub['expected_tasks'] == 8 and sub['task_range'] == '0-7' and sub['max_concurrency'] == 4, 'array topology')
    r.require(not sub['automatic_later_pass_dependency'] and not sub['automatic_analysis'] and not sub['analysis_unlocked'], 'analysis boundary')
    r.require(sub['authorization_path'] == str(AUTH) and sub['authorization_sha256'] == BINDINGS[str(AUTH)], 'submission authorization binding')
    r.require(sub['authorization_audit_path'] == str(AUTH_AUDIT) and sub['authorization_audit_sha256'] == BINDINGS[str(AUTH_AUDIT)], 'submission audit binding')
    r.require(auth['experiment_id'] == sub['experiment_id'] == r.p.EXPERIMENT_ID and auth['production_version'] == sub['production_version'] == r.VERSION, 'experiment/version binding')
    r.require(auth['batch_size'] == sub['batch_size'] == 1 and auth['maximum_infrastructure_attempts'] == 3, 'frozen B1/retry policy')
    r.require(auth['expected_p4_calls'] == sub['expected_p4_calls'] == 76792 and auth['calls_per_judge'] == sub['calls_per_judge'] == 9599, 'authorization/submission universe')
    r.require(sha(sub['submission_response_path']) == sub['submission_response_sha256'], 'submission response drift')
    r.require(sha(sub['scheduler_inspection_path']) == sub['scheduler_inspection_sha256'], 'submission scheduler evidence drift')
    r.require(sha(sub['submission_tool_result_path']) == sub['submission_tool_result_sha256'], 'submission tool evidence drift')
    r.require(sha(contracts.CONFIG / 'production_submission_authorization_v1.json') == sub['active_compatibility_gate_sha256'], 'active compatibility gate drift')
    for item in auth['bindings']:
        r.require(sha(item['path']) == item['sha256'], 'STOP: authorization drift: ' + item['path'])
    retest_audit.independent_prior_chain()  # Hash P1/P2 evidence; never compare assignments.
    r.require(r.c4.read_json(r.ROOT / AUTH_AUDIT)['status'] == 'PASS', 'authorization audit')
    r.require(sub['status'] == 'P4_SUBMITTED', 'submission receipt status')
    r.require(auth['pass_authorizations'] == retest_audit.gate.SCOPE and auth['P4_authorized'], 'later-pass authorization')
    upstream = dict(auth['frozen_chain'])
    r.require(upstream == retest_audit.gate.EXPECTED, 'frozen chain allowlist/binding')
    r.require(all(sha(path) == expected for path, expected in upstream.items()), 'frozen chain drift')
    contracts.verify_upstream()
    contracts.verify_freeze()  # Hashes opaque C7 artifacts; executes no analysis.
    return auth, sub, upstream


def scheduler(sub):
    with (r.ROOT / SLURM).open() as handle:
        rows = list(csv.DictReader(handle, delimiter='|'))
    tasks = {}
    for row in rows:
        if '.' in row['JobID']:
            continue
        r.require(row['JobID'].startswith(JOB + '_'), 'wrong scheduler array')
        task = row['JobID'].split('_')[1]
        r.require(task in sub['task_to_judge'] and task not in tasks, 'scheduler task identity')
        r.require(row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0', 'scheduler recovery required')
        tasks[task] = dict(row, judge=sub['task_to_judge'][task])
    r.require(set(tasks) == {str(i) for i in range(8)}, 'missing scheduler tasks')
    events = sorted((row[key], delta) for row in tasks.values() for key, delta in (('Start', 1), ('End', -1)))
    concurrent = maximum = 0
    for timestamp, delta in events:
        r.require(timestamp not in ('Unknown', 'None', ''), 'missing scheduler timing')
        concurrent += delta
        maximum = max(maximum, concurrent)
    r.require(concurrent == 0 and maximum == 4, 'array concurrency')
    return tasks


def advance(history, row):
    """Independent state machine; retain operational token hashes, no labels."""
    number, event = row['attempt_number'], row['event']
    r.require(type(number) is int and 1 <= number <= 3, 'fourth/invalid attempt')
    prior_number = history.get('number', 0)
    prior_phase = history.get('phase')
    r.require(prior_phase != 'completed_generation', 'record after terminal generation')
    if event == 'started':
        r.require(number == prior_number + 1 and (prior_number == 0 or prior_phase == 'infrastructure_failure'), 'illegal retry')
    else:
        r.require(number == prior_number, 'event without start')
        allowed = {'tokens_completed': 'started', 'completed_generation': 'tokens_completed', 'infrastructure_failure': 'started'}
        r.require(event in allowed and prior_phase == allowed[event], 'illegal/duplicate event')
    keys = ('generated_continuation_token_ids', 'input_ids_sha256', 'input_token_count', 'attention_mask_sha256', 'applied_seed', 'continuation_sha256', 'continuation_length', 'gpu_uuid', 'header_sha256')
    if event == 'tokens_completed':
        history['token_identity'] = {key: row[key] for key in keys}
    if event == 'completed_generation':
        r.require(history['token_identity'] == {key: row[key] for key in keys}, 'terminal/token provenance drift')
        history.pop('token_identity')
    history.update(number=number, phase=event)


def index_base(row):
    # Independently reproduce the qualified terminal-index contract.
    return {key: row[key] for key in ('call_id', 'attempt_id', 'trial_id', 'judge_id', 'pass_id', 'output_namespace', 'raw_response_sha256', 'continuation_sha256', 'parser_status')} | {
        'terminal_record_sha256': hashlib.sha256(r.canonical(row)).hexdigest()}


def inventory_item(path, backend, count=None):
    return {'path': str(path.relative_to(r.ROOT)), 'sha256': r.c4.file_sha(path),
            'byte_size': path.stat().st_size, 'record_count': count,
            'judge': backend, 'pass_id': PASS,
            'record_count_unit': 'json_objects' if path.suffix in ('.json', '.jsonl') else 'lines'}


def audit():
    auth, sub, upstream = frozen_bindings()
    tasks = scheduler(sub)
    retest_controls = retest_audit.independent_universe()
    r.require(retest_controls == auth['p4_universe'], 'retest/seed universe drift')
    pass_directory = r.ROOT / r.PRODUCTION_REL / PASS
    r.require({p.name for p in pass_directory.iterdir()} <= set(r.c4.BACKENDS) | {'reconciliation'}, 'foreign pass output')
    execution = {x['trial_id']: x for x in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'execution_trial_manifest_v1.jsonl') if x['pass_id'] == PASS}
    seeds = {x['pair_id']: x['seed_R3'] for x in r.c4.jsonl(r.ROOT / r.c4.PAIR_REL)}
    r.require(len(execution) == len(seeds) == 9599, 'pair/trial universe')
    grouped = {backend: {} for backend in r.c4.BACKENDS}
    seen = set()
    for call in r.c4.jsonl(r.ROOT / r.CALL_REL):
        if call['pass_id'] != PASS:
            continue
        trial = r.execution_for_call(call)
        r.require(trial == execution.get(call['trial_id']), 'execution/call mismatch')
        r.require(call['orientation'] == 'O1' and call['repeat_id'] == 'R3' and call['pass_order'] == 4, 'P4 orientation/repeat')
        r.require(call['decoding_seed'] == seeds[call['pair_id']], 'R3 seed mismatch')
        r.require(call['call_id'] not in seen and not set(call) & r.FORBIDDEN, 'duplicate/forbidden universe')
        seen.add(call['call_id'])
        grouped[call['judge_id'].split('::')[1]][call['call_id']] = call
    r.require(len(seen) == 76792 and all(len(calls) == 9599 for calls in grouped.values()), 'P4 universe')
    reviews = {x['blind_review_key']: x for x in r.c4.jsonl(r.ROOT / r.c4.DATA_REL / 'blind_review_store_v1.jsonl')}
    for trial in execution.values():
        r.p.messages_for_execution(trial, reviews)
    del reviews
    primary = r.c4.read_json(r.ROOT / REPORT / 'qualified_reconciliation_v1.json')
    totals = Counter()
    inventory, all_index, per_judge = [], [], []
    qualified_digest = hashlib.sha256()
    expected_hashes = {
        'runner_sha256': sha('scripts/run_maideup_pairwise_primary_v1_production.py'),
        'production_contract_sha256': sha(r.CONTRACT_REL),
        'execution_manifest_sha256': sha(r.c4.DATA_REL / 'execution_trial_manifest_v1.jsonl'),
        'call_manifest_sha256': sha(r.CALL_REL),
        'decoding_contract_sha256': sha(r.c4.CONFIG_REL / 'decoding_contract_v1.json'),
    }
    for task_number, backend in enumerate(r.c4.BACKENDS):
        directory = r.ROOT / r.PRODUCTION_REL / PASS / backend
        calls = grouped[backend]
        native = r.native_reference_inputs(backend, {x['trial_id'] for x in calls.values()})
        r.require(set(native) == {x['trial_id'] for x in calls.values()}, 'missing qualified native inputs')
        histories, terminals, headers, header_hashes = {}, {}, {}, {}
        ledger_counts = {}
        segments = sorted(directory.glob('attempts_*.jsonl'))
        r.require([p.name for p in segments] == [f'attempts_{i:06d}.jsonl' for i in range(len(segments))], 'missing/noncanonical ledger segments')
        for path in sorted(directory.glob('attempts_*.jsonl')):
            path_sha, offset, count = r.c4.file_sha(path), 0, 0
            with path.open('rb') as handle:
                for line_number, line in enumerate(handle, 1):
                    r.require(line.endswith(b'\n'), 'corrupt/incomplete raw record')
                    row = r.p.strict_json(line.decode('utf-8'))
                    cid = row['call_id']
                    r.require(cid in calls, 'wrong judge/pass record')
                    r.validate_attempt(row, calls[cid], native[row['trial_id']], check_header=False)
                    r.require(row['canary_only'] is False and row['scientific_use'] is True, 'qualification/canary contamination')
                    r.require(row['output_namespace'] == str(directory.relative_to(r.ROOT)), 'wrong namespace')
                    header_rel = row['header_path']
                    r.require((r.ROOT / header_rel).resolve().is_relative_to(directory.resolve()), 'foreign job header')
                    if header_rel not in headers:
                        header = r.c4.read_json(r.ROOT / header_rel)
                        r.require(sha(header_rel) == row['header_sha256'], 'header hash drift')
                        r.require(header['judge_id'] == calls[cid]['judge_id'] and header['pass_id'] == PASS and header['production_version'] == r.VERSION, 'header identity')
                        r.require(header['canary_only'] is False and header['scientific_use'] is True, 'header contamination')
                        proof_rel = Path(header_rel).parent / 'fingerprint_verification.json'
                        proof = r.c4.read_json(r.ROOT / proof_rel)
                        r.require(sha(proof_rel) == header['fingerprint_verification_sha256'], 'fingerprint evidence hash')
                        r.require(proof['verified_this_job'] is True and proof['backend_key'] == backend and proof['slurm_job_id'] == header['slurm_job_id'], 'fingerprint job identity')
                        r.require(proof['backend_fingerprint_sha256'] == proof['expected_backend_fingerprint_sha256'] == auth['model_fingerprints'][header['judge_id']], 'fingerprint mismatch')
                        model = r.model_bindings()[header['judge_id']]
                        r.require(header['tokenizer_config_sha256'] == model['tokenizer_config_sha256'] and header['chat_template_sha256'] == model['chat_template_value_sha256'], 'tokenizer/template drift')
                        headers[header_rel] = header
                        header_hashes[header_rel] = sha(header_rel)
                    header = headers[header_rel]
                    r.require(row['header_sha256'] == header_hashes[header_rel], 'header binding')
                    for key in expected_hashes:
                        r.require(row[key] == header[key] == expected_hashes[key], 'runtime provenance mismatch: ' + key)
                    for key in ('model_fingerprint_sha256', 'gpu_uuid', 'gpu_model', 'dtype', 'tokenizer_config_sha256', 'chat_template_sha256', 'slurm_job_id', 'slurm_task_id'):
                        r.require(row[key] == header[key], 'header/attempt provenance: ' + key)
                    r.require(row['slurm_task_id'] == str(task_number) and row['slurm_job_id'] == tasks[str(task_number)]['JobIDRaw'], 'SLURM task provenance')
                    advance(histories.setdefault(cid, {}), row)
                    if row['event'] == 'completed_generation':
                        base = index_base(row)
                        terminals[cid] = (base, base | {
                            'raw_ledger_path': str(path.relative_to(r.ROOT)),
                            'raw_ledger_sha256': path_sha, 'raw_line_number': line_number,
                            'raw_byte_offset': offset, 'raw_byte_length': len(line),
                            'raw_record_sha256': hashlib.sha256(line).hexdigest(),
                            'attempt_number': row['attempt_number'], 'header_path': header_rel,
                            'header_sha256': row['header_sha256'], 'production_version': r.VERSION,
                            **{key: row[key] for key in (
                                'pair_id', 'orientation', 'repeat_id', 'decoding_seed',
                                'batch_size', 'messages_sha256', 'user_content_sha256',
                                'input_ids_sha256', 'attention_mask_sha256',
                                'model_fingerprint_sha256', 'tokenizer_config_sha256',
                                'chat_template_sha256', 'decoding_contract_sha256',
                                'review_A_blind_key', 'review_B_blind_key')}})
                    offset += len(line)
                    count += 1
            r.require(r.c4.file_sha(path) == path_sha and offset == path.stat().st_size, 'raw bytes changed')
            ledger_counts[path] = count
        r.require(all(sha(path) == digest for path, digest in header_hashes.items()), 'header bytes changed during audit')
        exhausted = sum(x['phase'] == 'infrastructure_failure' and x['number'] == 3 for x in histories.values())
        report = {'judge': backend, 'expected': len(calls), 'terminal_completed': len(terminals),
                  'parser_valid': sum(x[0]['parser_status'] == 'model_valid' for x in terminals.values()),
                  'model_invalid': sum(x[0]['parser_status'] == 'model_invalid' for x in terminals.values()),
                  'infrastructure_terminal': exhausted, 'missing': len(calls) - len(terminals) - exhausted,
                  'duplicate_conflict': 0, 'maximum_attempt_observed': max((x['number'] for x in histories.values()), default=0),
                  'calls_requiring_infrastructure_retry': sum(x['number'] > 1 for x in histories.values())}
        r.require(report['terminal_completed'] == 9599 and report['infrastructure_terminal'] == report['missing'] == 0, 'P4 recovery required')
        r.require(report['parser_valid'] + report['model_invalid'] == 9599, 'parser accounting')
        per_judge.append(report)
        totals.update({k: v for k, v in report.items() if isinstance(v, int) and k != 'maximum_attempt_observed'})
        for cid in calls:
            base, enhanced = terminals[cid]
            qualified_digest.update(r.canonical(base))
            all_index.append(enhanced)
        for path in sorted(directory.rglob('*')):
            if not path.is_file() or path.name == '.writer.lock':
                continue
            r.require(not path.name.endswith('.tmp'), 'incomplete output file')
            if path.suffix == '.jsonl':
                r.require(path in ledger_counts, 'unknown raw JSONL output')
                count = ledger_counts[path]
            else:
                r.require(path.suffix == '.json', 'unknown raw output file')
                r.c4.read_json(path)
                count = 1
            inventory.append(inventory_item(path, backend, count))
        for suffix in ('out', 'err'):
            path = r.ROOT / f'logs/pairwise_prod_v1_{JOB}_{task_number}.{suffix}'
            if path.exists():
                with path.open('rb') as handle:
                    count = sum(1 for _ in handle)
                inventory.append(inventory_item(path, backend, count))
        print(backend, report, flush=True)
    compare = {'expected': totals['expected'], 'terminal_completed': totals['terminal_completed'],
               'terminal_infrastructure_failure': totals['infrastructure_terminal'], 'missing': totals['missing'],
               'duplicate_terminal': 0, 'conflicting_completed': 0, 'wrong_pass': 0, 'wrong_judge': 0,
               'wrong_seed': 0, 'wrong_fingerprint': 0, 'wrong_prompt_input': 0,
               'parser_valid': totals['parser_valid'], 'parser_invalid': totals['model_invalid']}
    r.require(primary['counts'] == compare and qualified_digest.hexdigest() == primary['canonical_terminal_index_sha256'], 'independent/qualified disagreement')
    inventory_by_path = {x['path']: x for x in inventory}
    for item in primary['raw_inventory']:
        r.require(inventory_by_path[item['path']]['sha256'] == item['sha256'], 'qualified raw inventory disagreement')
    r.require(len(all_index) == len({x['call_id'] for x in all_index}) == 76792, 'terminal index count')
    # Publish only after all raw ledgers pass. Raw evidence is never rewritten.
    r.exclusive_json(r.ROOT / REPORT / 'raw_output_inventory_v1.json', {
        'schema_version': 'maideup_pairwise_primary_p4_raw_inventory_v1', 'pass_id': PASS,
        'slurm_array_job_id': JOB, 'immutable_raw_evidence': True, 'files': inventory})
    index_path = r.ROOT / REPORT / 'canonical_terminal_index_v1.jsonl'
    with index_path.open('xb') as handle:
        for row in all_index:
            handle.write(r.canonical(row))
        handle.flush()
        os.fsync(handle.fileno())
    r.fsync_directory(index_path.parent)
    # Independently replay every evidence pointer without using semantic outputs.
    handles = {}
    try:
        for index in r.c4.jsonl(index_path):
            path = index['raw_ledger_path']
            r.require(inventory_by_path[path]['sha256'] == index['raw_ledger_sha256'], 'index/raw inventory mismatch')
            if path not in handles:
                handles[path] = (r.ROOT / path).open('rb')
            handle = handles[path]
            handle.seek(index['raw_byte_offset'])
            line = handle.read(index['raw_byte_length'])
            r.require(hashlib.sha256(line).hexdigest() == index['raw_record_sha256'], 'raw pointer byte mismatch')
            raw = r.p.strict_json(line.decode('utf-8'))
            r.require(raw['event'] == 'completed_generation' and all(raw[key] == index[key] for key in ('call_id', 'attempt_id', 'trial_id', 'judge_id', 'pass_id', 'parser_status')), 'wrong selected terminal')
            r.require(hashlib.sha256(r.canonical(raw)).hexdigest() == index['terminal_record_sha256'], 'terminal record hash mismatch')
    finally:
        for handle in handles.values():
            handle.close()
    for item in inventory:
        r.require(sha(item['path']) == item['sha256'] and (r.ROOT / item['path']).stat().st_size == item['byte_size'], 'raw evidence drift')
    r.require(frozen_bindings()[2] == upstream, 'frozen upstream changed')
    result = {'schema_version': 'maideup_pairwise_primary_p4_independent_completion_audit_v1',
              'status': 'PASS', 'pass_id': PASS, 'slurm_array_job_id': JOB, 'counts': compare,
              'per_judge': per_judge, 'slurm_tasks': tasks, 'slurm_accounting_sha256': sha(SLURM),
              'calls_requiring_infrastructure_retry': totals['calls_requiring_infrastructure_retry'],
              'maximum_attempt_observed': max(x['maximum_attempt_observed'] for x in per_judge),
              'retry_policy_violations': 0, 'corrupt_unreadable_records': 0, 'provenance_mismatches': 0,
              'fingerprint_mismatches': 0, 'seed_mismatches': 0, 'input_hash_mismatches': 0,
              'wrong_pass_judge_records': 0, 'qualification_canary_contamination': 0,
              'terminal_index_rows': 76792, 'terminal_index_path': str(index_path.relative_to(r.ROOT)),
              'terminal_index_sha256': sha(index_path), 'raw_output_inventory_path': str(REPORT / 'raw_output_inventory_v1.json'),
              'raw_output_inventory_sha256': sha(REPORT / 'raw_output_inventory_v1.json'),
              'qualified_terminal_index_sha256': qualified_digest.hexdigest(),
              'qualified_reconciliation_sha256': sha(REPORT / 'qualified_reconciliation_v1.json'),
              'audit_script_sha256': r.c4.file_sha(Path(__file__)), 'authorization_bindings': BINDINGS,
              'upstream_frozen_chain': upstream, 'model_fingerprints': auth['model_fingerprints'],
              'three_repeat_control_provenance': retest_controls, 'max_concurrent_gpu_tasks_observed': 4,
              'scientific_analysis': 'NOT PERFORMED', 'scientific_outcomes_inspected': False,
              'analysis_unlocked': False, 'next_gate': 'INDEPENDENT GLOBAL PRODUCTION AUDIT', 'timestamp_utc': r.utc()}
    r.exclusive_json(r.ROOT / REPORT / 'independent_reconciliation_audit_v1.json', result)
    for path in (index_path, r.ROOT / REPORT / 'raw_output_inventory_v1.json', r.ROOT / REPORT / 'independent_reconciliation_audit_v1.json'):
        path.chmod(0o444)
    print({'status': 'PASS', 'audit_sha256': sha(REPORT / 'independent_reconciliation_audit_v1.json'), 'counts': compare}, flush=True)


def publish_receipt():
    auth, sub, upstream = frozen_bindings()
    result = r.c4.read_json(r.ROOT / REPORT / 'independent_reconciliation_audit_v1.json')
    r.require(result['status'] == 'PASS' and result['counts']['terminal_completed'] == 76792
              and result['pass_id'] == PASS and result['slurm_array_job_id'] == JOB, 'audit incomplete')
    r.require(result['slurm_tasks'] == scheduler(sub), 'scheduler drift')
    r.require(result['upstream_frozen_chain'] == upstream, 'receipt chain drift')
    r.require(result['three_repeat_control_provenance'] == auth['p4_universe'], 'receipt retest control drift')
    r.require(result['audit_script_sha256'] == r.c4.file_sha(Path(__file__)), 'auditor changed')
    for path_key, hash_key in (('terminal_index_path', 'terminal_index_sha256'), ('raw_output_inventory_path', 'raw_output_inventory_sha256')):
        r.require(sha(result[path_key]) == result[hash_key], 'audit artifact drift')
    for item in r.c4.read_json(r.ROOT / result['raw_output_inventory_path'])['files']:
        r.require(sha(item['path']) == item['sha256'], 'raw output drift before receipt')
    directory = r.PRODUCTION_REL / PASS / 'reconciliation'
    qualified = r.c4.read_json(r.ROOT / directory / 'pass_reconciliation_receipt_v1.json')
    r.require(qualified['scope'] == 'PRODUCTION' and qualified['status'] == 'PASS' and qualified['counts'] == result['counts'], 'qualified receipt disagreement')
    r.require(sha(qualified['canonical_terminal_index_path']) == qualified['canonical_terminal_index_sha256'] == result['qualified_terminal_index_sha256'], 'qualified index disagreement')
    for item in qualified['raw_inventory']:
        r.require(sha(item['path']) == item['sha256'], 'qualified evidence drift')
    r.require(all(result[key] == 0 for key in (
        'retry_policy_violations', 'corrupt_unreadable_records', 'provenance_mismatches',
        'fingerprint_mismatches', 'seed_mismatches', 'input_hash_mismatches',
        'wrong_pass_judge_records', 'qualification_canary_contamination')), 'independent findings')
    receipt = {
        'schema_version': 'maideup_pairwise_primary_pass4_reconciliation_receipt_v1',
        'status': 'PASS', 'scope': 'PRODUCTION', 'experiment_id': r.p.EXPERIMENT_ID,
        'production_version': r.VERSION, 'pass_id': PASS, 'slurm_array_job_id': JOB,
        'P1_pass_receipt_path': auth['P1_pass_receipt_path'],
        'P1_pass_receipt_sha256': auth['P1_pass_receipt_sha256'],
        'P1_independent_reconciliation_sha256': auth['P1_independent_reconciliation_sha256'],
        'P2_pass_receipt_path': auth['P2_pass_receipt_path'],
        'P2_pass_receipt_sha256': auth['P2_pass_receipt_sha256'],
        'P2_independent_reconciliation_sha256': auth['P2_independent_reconciliation_sha256'],
        'P3_pass_receipt_path': auth['P3_pass_receipt_path'],
        'P3_pass_receipt_sha256': auth['P3_pass_receipt_sha256'],
        'P3_independent_reconciliation_sha256': auth['P3_independent_reconciliation_sha256'],
        'three_repeat_control_provenance': result['three_repeat_control_provenance'],
        'calls_requiring_infrastructure_retry': result['calls_requiring_infrastructure_retry'],
        'maximum_attempt_observed': result['maximum_attempt_observed'],
        'authorization_path': str(AUTH), 'authorization_sha256': sha(AUTH),
        'authorization_audit_sha256': sha(AUTH_AUDIT), 'submission_receipt_path': str(SUBMISSION),
        'submission_receipt_sha256': sha(SUBMISSION), 'expected_calls': 76792,
        'terminal_completed_calls': 76792, 'terminal_infrastructure_failures': 0,
        'parser_valid_terminal_generations': result['counts']['parser_valid'],
        'model_invalid_terminal_generations': result['counts']['parser_invalid'],
        'counts': result['counts'], 'per_judge': result['per_judge'],
        'canonical_terminal_index_path': result['terminal_index_path'],
        'canonical_terminal_index_sha256': result['terminal_index_sha256'],
        'raw_output_inventory_path': result['raw_output_inventory_path'],
        'raw_output_inventory_sha256': result['raw_output_inventory_sha256'],
        'reconciliation_script_sha256': sha('scripts/reconcile_maideup_pairwise_primary_v1_production_pass.py'),
        'qualified_reconciliation_receipt_path': str(directory / 'pass_reconciliation_receipt_v1.json'),
        'qualified_reconciliation_receipt_sha256': sha(directory / 'pass_reconciliation_receipt_v1.json'),
        'independent_audit_path': str(REPORT / 'independent_reconciliation_audit_v1.json'),
        'independent_audit_sha256': sha(REPORT / 'independent_reconciliation_audit_v1.json'),
        'independent_audit_script_sha256': result['audit_script_sha256'],
        'model_fingerprints': auth['model_fingerprints'], 'upstream_frozen_chain': upstream,
        'authorization_frozen_bindings': auth['bindings'], 'batch_size': 1,
        'maximum_infrastructure_attempts': 3, 'retry_policy_violations': 0,
        'slurm_tasks': result['slurm_tasks'], 'slurm_accounting_sha256': sha(SLURM),
        'max_concurrent_gpu_tasks_observed': result['max_concurrent_gpu_tasks_observed'],
        'corrupt_unreadable_records': result['corrupt_unreadable_records'],
        'provenance_mismatches': result['provenance_mismatches'],
        'scientific_analysis': 'NOT PERFORMED', 'scientific_outcomes_inspected': False,
        'analysis_unlocked': False, 'automatic_analysis': False,
        'next_gate': 'INDEPENDENT GLOBAL PRODUCTION AUDIT', 'timestamp_utc': r.utc()}
    path = r.ROOT / directory / 'pass4_reconciliation_receipt_v1.json'
    r.exclusive_json(path, receipt)
    detached = path.with_suffix('.sha256')
    with detached.open('x') as handle:
        handle.write(r.c4.file_sha(path) + '  ' + path.name + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    r.fsync_directory(path.parent)
    path.chmod(0o444)
    detached.chmod(0o444)
    print({'status': 'P4_RECONCILED_PASS', 'receipt_path': str(path.relative_to(r.ROOT)), 'receipt_sha256': r.c4.file_sha(path)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('audit', 'receipt'))
    args = parser.parse_args()
    {'audit': audit, 'receipt': publish_receipt}[args.stage]()
