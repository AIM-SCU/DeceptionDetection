#!/usr/bin/env python3
"""Publish the explicitly named P3 receipt from immutable independent evidence."""
import os
from pathlib import Path

import audit_maideup_pairwise_primary_v1_p3_completion as audit

r = audit.r


def main():
    auth, sub, upstream = audit.frozen_bindings()
    result = r.c4.read_json(r.ROOT / audit.REPORT / 'independent_reconciliation_audit_v1.json')
    r.require(result['status'] == 'PASS' and result['pass_id'] == audit.PASS
              and result['slurm_array_job_id'] == audit.JOB, 'independent PASS identity')
    counts = result['counts']
    r.require(counts['expected'] == counts['terminal_completed'] == result['terminal_index_rows'] == 76792,
              'incomplete terminal universe')
    r.require(counts['parser_valid'] + counts['parser_invalid'] == 76792, 'parser accounting')
    r.require(all(counts[key] == 0 for key in (
        'terminal_infrastructure_failure', 'missing', 'duplicate_terminal',
        'conflicting_completed', 'wrong_pass', 'wrong_judge', 'wrong_seed',
        'wrong_fingerprint', 'wrong_prompt_input')), 'unresolved accounting')
    r.require(all(result[key] == 0 for key in (
        'retry_policy_violations', 'corrupt_unreadable_records', 'provenance_mismatches',
        'fingerprint_mismatches', 'seed_mismatches', 'input_hash_mismatches',
        'wrong_pass_judge_records', 'qualification_canary_contamination')), 'independent findings')
    r.require(result['audit_script_sha256'] == r.c4.file_sha(Path(audit.__file__)), 'auditor drift')
    r.require(result['retest_control_provenance'] == auth['p3_universe'], 'retest provenance drift')
    r.require(result['upstream_frozen_chain'] == upstream, 'frozen chain binding')
    r.require(result['slurm_tasks'] == audit.scheduler(sub), 'scheduler drift')
    for path_key, hash_key in (
            ('terminal_index_path', 'terminal_index_sha256'),
            ('raw_output_inventory_path', 'raw_output_inventory_sha256')):
        r.require(audit.sha(result[path_key]) == result[hash_key], 'audit artifact drift')
    for item in r.c4.read_json(r.ROOT / result['raw_output_inventory_path'])['files']:
        path = r.ROOT / item['path']
        r.require(r.c4.file_sha(path) == item['sha256'] and path.stat().st_size == item['byte_size'],
                  'immutable raw evidence drift')
    directory = r.ROOT / r.PRODUCTION_REL / audit.PASS / 'reconciliation'
    qualified_path = directory / 'pass_reconciliation_receipt_v1.json'
    qualified = r.c4.read_json(qualified_path)
    r.require(qualified['status'] == 'PASS' and qualified['scope'] == 'PRODUCTION'
              and qualified['pass_id'] == audit.PASS and qualified['counts'] == counts,
              'qualified reconciliation disagreement')
    r.require(audit.sha(qualified['canonical_terminal_index_path']) ==
              qualified['canonical_terminal_index_sha256'] == result['qualified_terminal_index_sha256'],
              'qualified index drift')
    # Retain the first publisher's byte-identical derived artifact in the report.
    # Its inherited P2 filename/schema is corrected only in the new P3 receipt.
    draft_path = directory / 'pass2_reconciliation_receipt_v1.json'
    draft = r.c4.read_json(draft_path)
    r.require(draft['status'] == 'PASS' and draft['pass_id'] == audit.PASS
              and draft['slurm_array_job_id'] == audit.JOB and draft['counts'] == counts,
              'derived receipt disagreement')
    r.require(draft['independent_audit_sha256'] == audit.sha(draft['independent_audit_path'])
              and draft['independent_audit_script_sha256'] == result['audit_script_sha256'],
              'derived audit binding drift')
    r.require(draft['qualified_reconciliation_receipt_sha256'] == r.c4.file_sha(qualified_path),
              'derived qualified binding drift')
    r.require(draft['P1_pass_receipt_sha256'] == auth['P1_pass_receipt_sha256']
              and draft['P2_pass_receipt_sha256'] == auth['P2_pass_receipt_sha256'],
              'prior PASS receipt binding drift')
    draft_sha = r.c4.file_sha(draft_path)
    r.require(draft_path.with_suffix('.sha256').read_text().split()[0] == draft_sha,
              'derived detached checksum drift')
    archive = r.ROOT / audit.REPORT / 'receipt_draft_v1'
    archive.mkdir(exist_ok=False)
    os.rename(draft_path, archive / draft_path.name)
    os.rename(draft_path.with_suffix('.sha256'), archive / draft_path.with_suffix('.sha256').name)
    r.fsync_directory(archive)
    receipt = dict(draft, schema_version='maideup_pairwise_primary_pass3_reconciliation_receipt_v1',
                   receipt_publisher_script_path=str(Path(__file__).resolve().relative_to(r.ROOT)),
                   receipt_publisher_script_sha256=r.c4.file_sha(Path(__file__)),
                   superseded_derived_receipt_path=str((archive / draft_path.name).relative_to(r.ROOT)),
                   superseded_derived_receipt_sha256=draft_sha, timestamp_utc=r.utc())
    path = directory / 'pass3_reconciliation_receipt_v1.json'
    r.exclusive_json(path, receipt)
    with path.with_suffix('.sha256').open('x') as handle:
        handle.write(r.c4.file_sha(path) + '  ' + path.name + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    r.fsync_directory(directory)
    path.chmod(0o444)
    path.with_suffix('.sha256').chmod(0o444)
    print({'status': 'P3_RECONCILED_PASS', 'receipt_path': str(path.relative_to(r.ROOT)),
           'receipt_sha256': r.c4.file_sha(path)}, flush=True)


if __name__ == '__main__':
    main()
