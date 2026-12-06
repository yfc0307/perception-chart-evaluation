"""Independently audit all AMT caches and re-decode complete source audio on CPU.

No inference, cache mutation, timing estimation, or retrieval evaluation occurs.
Explicit extraction failures are distinguished from missing/corrupt outputs.
"""
from __future__ import annotations

import argparse
import gzip
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / 'src')]

import numpy as np

from music_chart.audio import atomic_json, decode_audio, sha256_file
from fourview.amt import _records, _source_digest, validate_note_events
from fourview.config import load_config


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_record(record, cache_root, fingerprint, reported_failures):
    rid = record['recording_id']
    result = {'recording_id': rid, 'split': record['split'], 'charts': len(record['chart_ids'])}
    try:
        require(sha256_file(record['audio_path']) == record['audio_sha256'], 'Source audio hash mismatch')
        waveform = decode_audio(record['audio_path'], fingerprint['sample_rate'])
        duration = len(waveform) / fingerprint['sample_rate']
        del waveform
        result['decoded_duration_seconds'] = duration
        arrays, metas = {}, {}
        result['cache_sha256'] = {}
        for view, folder in [('S', 'scores'), ('H', 'hidden')]:
            path = cache_root / folder / f'{rid}.npz'
            require(path.is_file(), f'Missing {view} cache')
            result['cache_sha256'][view] = sha256_file(path)
            with np.load(path, allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files}
            meta = json.loads(str(data['metadata'].item()))
            require(meta.get('schema') == 1, f'{view}: cache schema mismatch')
            require(meta.get('recording_id') == rid, f'{view}: recording identity mismatch')
            require(meta.get('audio_sha256') == record['audio_sha256'], f'{view}: audio identity mismatch')
            require(meta.get('extractor_fingerprint') == fingerprint, f'{view}: extractor fingerprint mismatch')
            require(data['duration'].shape == () and data['duration'].dtype == np.float64,
                    f'{view}: incorrect duration storage')
            require(float(data['duration']) == duration, f'{view}: duration differs from complete fresh decode')
            require(meta.get('status') in ('ok', 'failed'), f'{view}: unknown cache status')
            arrays[view], metas[view] = data, meta
        require(metas['S']['status'] == metas['H']['status'], 'S/H status mismatch')
        notes, features, times = arrays['S']['note_events'], arrays['H']['features'], arrays['H']['times']
        require(notes.dtype == np.float32 and notes.ndim == 2 and notes.shape[1] == 5, 'Invalid note storage')
        require(features.dtype == np.float16 and features.ndim == 2 and features.shape[1] == 1024,
                'Invalid hidden-feature storage')
        require(times.dtype == np.float32 and times.shape == (len(features),), 'Invalid hidden-time storage')
        require(all(np.isfinite(a).all() for a in (notes, features, times)), 'Nonfinite cache array')
        status = metas['S']['status']
        result['status'] = status
        if status == 'failed':
            require(rid in reported_failures, 'Failure absent from final extraction report')
            require(len(notes) == len(features) == len(times) == 0, 'Failed entry contains unvalidated outputs')
            expected = reported_failures[rid]['error_type']
            require(all(m['error_type'] == expected for m in metas.values()), 'Failure type differs from report')
            result['failure'] = reported_failures[rid]
        else:
            require(rid not in reported_failures, 'Successful entry listed as failed')
            validated = validate_note_events(notes, duration)
            require(np.array_equal(validated, notes), 'Stored notes are not in canonical chronological order')
            frame_count = math.ceil(duration / fingerprint['pool_seconds'])
            require(len(features) == frame_count, 'Hidden features omit part of the full recording')
            positions = np.arange(frame_count) * fingerprint['pool_seconds']
            expected_times = ((positions + np.minimum(positions + fingerprint['pool_seconds'], duration)) / 2).astype(np.float32)
            require(np.array_equal(times, expected_times), 'Hidden timestamps differ from full-audio pooling grid')
            require((times >= 0).all() and (times < duration).all() and (np.diff(times) > 0).all(),
                    'Hidden timestamps out of range or unordered')
            require(not (features == 0).all(), 'Entire hidden representation is zero')
            result.update(notes=len(notes), percussion_events=int(notes[:, 4].sum()),
                          zero_duration_events=int((notes[:, 1] == 0).sum()),
                          hidden_frames=frame_count, empty_successful_score=(len(notes) == 0),
                          notes_per_second=len(notes) / duration,
                          diagnostics=metas['S'].get('diagnostics', {}))
        if 'primary_extractor' in fingerprint and status == 'ok':
            routes = {}
            for view in ('S', 'H'):
                lineage = metas[view].get('recovery', {})
                route = lineage.get('route')
                routes[view] = route
                if route == 'primary_reuse':
                    original = Path(lineage['primary_cache_path'])
                    require(sha256_file(original) == lineage['primary_cache_sha256'], 'Primary cache lineage hash changed')
                    require(lineage['primary_extractor'] == fingerprint['primary_extractor'], 'Primary lineage settings changed')
                    with np.load(original, allow_pickle=False) as previous:
                        original_meta = json.loads(str(previous['metadata'].item()))
                        require(original_meta['status'] == 'ok' and original_meta['extractor_fingerprint'] == fingerprint['primary_extractor'],
                                'Invalid primary reuse source')
                        for key in (('note_events',) if view == 'S' else ('features', 'times')):
                            require(np.array_equal(previous[key], arrays[view][key]), f'Reused {view} arrays changed')
                elif view == 'H' and route == 'independent_hidden_recovery':
                    require('primary_failure' in lineage, 'Hidden recovery lacks failure lineage')
                elif view == 'S' and route in ('constrained_greedy_recovery', 'bounded_negative_interval_quarantine'):
                    trace_path = Path(lineage['trace_path'])
                    require(sha256_file(trace_path) == lineage['trace_sha256'], 'Raw recovery trace changed')
                    with gzip.open(trace_path, 'rt', encoding='utf-8') as handle:
                        trace = json.load(handle)
                    require(trace['status'] == 'ok' and trace['recording_id'] == rid, 'Invalid recovery trace identity/status')
                    chunks = trace['generation']['chunks']
                    require(len(chunks) == math.ceil(duration / 5.), 'Recovery did not transcribe every audio chunk')
                    require(all(c['eos_emitted'] and c['token_count'] == len(c['tokens']) for c in chunks),
                            'Recovery contains incomplete/truncated token streams')
                    diagnostic = trace['note_diagnostics']
                    policy = fingerprint['recovery_policy']
                    require(diagnostic['negative_intervals_dropped'] <= policy['maximum_negative_intervals']
                            and diagnostic['negative_fraction'] <= policy['maximum_negative_fraction'], 'Quarantine budget exceeded')
                    raw = np.asarray(diagnostic['raw_rows'], np.float64).reshape(-1, 5)
                    kept = raw[raw[:, 1] >= raw[:, 0]].copy()
                    kept[:, 1] = np.minimum(kept[:, 1], duration) - kept[:, 0]
                    expected_notes = validate_note_events(kept.astype(np.float32), duration)
                    require(np.array_equal(expected_notes, notes), 'Recovered notes do not match recorded raw predictions')
                    result['recovery_negative_intervals_dropped'] = diagnostic['negative_intervals_dropped']
                else:
                    raise ValueError(f'Unknown recovery route for {view}: {route}')
            result['recovery_routes'] = routes
        result['integrity_valid'] = True
    except Exception as error:
        result.update(integrity_valid=False, integrity_error_type=type(error).__name__, integrity_error=str(error))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs' / 'extract_amt_local.json'))
    parser.add_argument('--output', default=str(ROOT / 'artifacts' / 'amt_validation.json'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    require(1 <= args.workers <= 8, 'Use 1..8 CPU validation workers')
    started = time.monotonic()
    config = load_config(args.config)
    cache = Path(config['data']['view_cache_dir'])
    records = _records(config, 'all', None)
    fingerprint = json.loads((cache / 'amt_extraction.json').read_text(encoding='utf-8'))['extractor_fingerprint']
    reported = json.loads((cache / 'amt_last_report.json').read_text(encoding='utf-8'))
    failure_map = {f['recording_id']: f for f in reported['failures']}
    manifest_ids = {r['recording_id'] for r in records}
    checks = {
        'unique_manifest_ids': len(manifest_ids) == len(records),
        'reported_failures_unique': len(failure_map) == len(reported['failures']),
        'failure_ids_in_manifest': set(failure_map) <= manifest_ids,
        'weights_hash': sha256_file(config['amt']['weights_path']) == fingerprint['weights_sha256'],
        'model_config_hash': sha256_file(Path(config['amt']['weights_path']).parent / 'config.json') == fingerprint['model_config_sha256'],
        'adapter_hash': sha256_file(ROOT / 'fourview' / 'amt.py') == fingerprint['adapter_sha256'],
        'upstream_source_hash': _source_digest(Path(config['amt']['source_dir'])) == fingerprint['source_sha256'],
    }
    if 'primary_extractor' in fingerprint:
        checks['recovery_adapter_hash'] = sha256_file(ROOT / 'fourview' / 'amt_recovery.py') == fingerprint['recovery_adapter_sha256']
        checks['constraint_source_hash'] = sha256_file(ROOT / 'fourview' / 'amt_constraints.py') == fingerprint['constraints_source_sha256']
    inventory = {}
    for folder in ['scores', 'hidden']:
        found = {p.stem for p in (cache / folder).glob('*.npz')}
        inventory[folder] = {'files': len(found), 'missing_ids': sorted(manifest_ids - found),
                             'unexpected_ids': sorted(found - manifest_ids),
                             'temporary_files': [p.name for p in (cache / folder).glob('*.tmp')]}
        checks[f'{folder}_exact_inventory'] = found == manifest_ids
        checks[f'{folder}_no_partial_writes'] = not inventory[folder]['temporary_files']
    families = defaultdict(set)
    for record in records:
        families[record['split_group_id']].add(record['split'])
    checks['families_do_not_cross_splits'] = all(len(s) == 1 for s in families.values())
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(audit_record, r, cache, fingerprint, failure_map) for r in records]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % 100 == 0 or len(results) == len(records):
                print(json.dumps({'audited': len(results), 'requested': len(records),
                                  'integrity_errors': sum(not r['integrity_valid'] for r in results)}), flush=True)
    results.sort(key=lambda r: r['recording_id'])
    valid = [r for r in results if r['integrity_valid'] and r['status'] == 'ok']
    failures = [r for r in results if r['integrity_valid'] and r['status'] == 'failed']
    errors = [r for r in results if not r['integrity_valid']]
    split_counts = {}
    for split in sorted({r['split'] for r in results}):
        cohort = [r for r in results if r['split'] == split]
        successful = [r for r in valid if r['split'] == split]
        split_counts[split] = {'recordings': len(cohort), 'successful': len(successful),
                               'failed': sum(r['split'] == split for r in failures),
                               'charts': sum(r['charts'] for r in cohort),
                               'charts_with_scores': sum(r['charts'] for r in successful)}
    checks['report_success_count'] = len(valid) == reported['completed'] + reported['resumed']
    checks['report_failure_count'] = len(failures) == len(reported['failures'])
    integrity_ok = all(checks.values()) and not errors
    output = {
        'verified_utc': datetime.now(timezone.utc).isoformat(),
        'status': ('valid_with_recorded_failures' if failures else 'fully_valid') if integrity_ok else 'integrity_errors',
        'scope': 'All sources rehashed and fully decoded at 16 kHz; all S/H arrays, provenance and coverage checked. No AMT inference or retrieval evaluation.',
        'recordings': len(records), 'successful_pairs': len(valid), 'failed_pairs': len(failures),
        'integrity_errors': errors, 'checks': checks, 'inventory': inventory,
        'all_recordings_have_successful_amt_views': integrity_ok and len(valid) == len(records),
        'splits': split_counts, 'notes': sum(r['notes'] for r in valid),
        'percussion_events': sum(r['percussion_events'] for r in valid),
        'zero_duration_events': sum(r['zero_duration_events'] for r in valid),
        'hidden_frames': sum(r['hidden_frames'] for r in valid),
        'empty_successful_scores': sum(r['empty_successful_score'] for r in valid),
        'full_source_audio_seconds': sum(r.get('decoded_duration_seconds', 0) for r in results),
        'successful_audio_seconds': sum(r['decoded_duration_seconds'] for r in valid),
        'failure_types': dict(Counter(r['failure']['error_type'] for r in failures)),
        'elapsed_seconds': time.monotonic() - started,
        'validator_sha256': sha256_file(__file__), 'extractor_fingerprint': fingerprint, 'records': results,
    }
    atomic_json(args.output, output)
    print(json.dumps({k: v for k, v in output.items() if k not in ('records', 'extractor_fingerprint', 'inventory')}, indent=2), flush=True)
    return 0 if integrity_ok else 2


if __name__ == '__main__':
    raise SystemExit(main())
