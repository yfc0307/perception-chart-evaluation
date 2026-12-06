"""Recover the failed teacher views into a separate, versioned cache."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / 'src')]

import numpy as np
import torch
from music_chart.audio import decode_audio, sha256_file
from fourview.amt import MuScriptorBackend, _records, _atomic_npz
from fourview.amt_constraints import constrained_generation
from fourview.amt_recovery import (recovery_fingerprint, stage_primary_cache, generation_budget,
    events_to_recovered_notes, matching_recovery_cache, write_recovery_cache, RecoveryRejected)
from fourview.config import load_config
from fourview.status_io import atomic_json


def select_recovery_records(records, original_failures, *, recording_id=None, shard_index=0, shards=1):
    """Assign immutable failed-ID ranks, independent of current cache progress."""
    if shards not in (1, 2) or not 0 <= shard_index < shards:
        raise ValueError('Recovery supports one or two shards, with a valid zero-based shard index')
    if recording_id and shards != 1:
        raise ValueError('--recording-id cannot be combined with multiple shards')
    by_id = {record['recording_id']: record for record in records}
    if not set(original_failures) <= set(by_id):
        raise ValueError('Primary failure report contains unknown recording IDs')
    ids = sorted(original_failures)
    if recording_id:
        if recording_id not in original_failures:
            raise ValueError('--recording-id must identify a primary failed recording')
        return [by_id[recording_id]]
    return [by_id[rid] for index, rid in enumerate(ids) if index % shards == shard_index]


def recovery_output_paths(artifacts, destination, *, shard_index=0, shards=1):
    if shards == 1:
        return Path(artifacts) / 'amt_recovery_job.json', Path(destination) / 'amt_last_report.json'
    return (Path(artifacts) / f'amt_recovery_job_shard{shard_index}.json',
            Path(artifacts) / f'amt_recovery_report_shard{shard_index}.json')


def verify_staged_cache(source, destination, records, original_failures, primary_fp, fingerprint):
    """Check staging prerequisites without decompressing immutable AMT caches."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError('Recovery must use a separate cache directory')
    for root, expected in ((source, primary_fp), (destination, fingerprint)):
        manifest = root / 'amt_extraction.json'
        if not manifest.is_file() or json.loads(manifest.read_text(encoding='utf-8')).get('extractor_fingerprint') != expected:
            raise ValueError(f'Unstaged or incompatible extraction manifest: {manifest}')
    expected_primary_files = 0
    for record in records:
        if record['recording_id'] in original_failures:
            continue
        for folder in ('scores', 'hidden'):
            path = destination / folder / f"{record['recording_id']}.npz"
            if not path.is_file():
                raise ValueError(f'Primary successful cache has not been staged: {path}')
            expected_primary_files += 1
    source_visual = source / 'visual'
    if not source_visual.is_dir():
        raise ValueError('Primary visual cache is absent')
    visual_files = 0
    for original in source_visual.rglob('*'):
        if not original.is_file():
            continue
        copied = destination / original.relative_to(source)
        if not copied.is_file() or sha256_file(copied) != sha256_file(original):
            raise ValueError(f'Visual cache has not been staged intact: {copied}')
        visual_files += 1
    return {'mode': 'verified_existing_staging', 'primary_success_files_present': expected_primary_files,
            'visual_files_hash_verified': visual_files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--source-root', default=str(ROOT / 'artifacts' / 'views'))
    parser.add_argument('--recording-id')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--skip-stage', action='store_true')
    args = parser.parse_args()
    if args.shards not in (1, 2) or not 0 <= args.shard_index < args.shards:
        parser.error('Use one or two shards and a valid zero-based --shard-index')
    if args.recording_id and args.shards != 1:
        parser.error('--recording-id is exclusive with multiple shards')
    if args.shards > 1 and not args.skip_stage:
        parser.error('Parallel shards require --skip-stage after one verified staging pass')
    config = load_config(args.config)
    source, destination = Path(args.source_root).resolve(), Path(config['data']['view_cache_dir'])
    original_report = json.loads((source / 'amt_last_report.json').read_text(encoding='utf-8'))
    original_failures = {r['recording_id']: r for r in original_report['failures']}
    primary_fp = json.loads((source / 'amt_extraction.json').read_text(encoding='utf-8'))['extractor_fingerprint']
    records = _records(config, 'all', None)
    selected = select_recovery_records(records, original_failures, recording_id=args.recording_id,
                                      shard_index=args.shard_index, shards=args.shards)
    fingerprint = recovery_fingerprint(primary_fp)
    folder = ROOT / 'artifacts' / ('amt_recovery_' + destination.name)
    folder.mkdir(exist_ok=True)
    status_path, report_path = recovery_output_paths(ROOT / 'artifacts', destination,
                                                     shard_index=args.shard_index, shards=args.shards)
    started = time.monotonic()
    status = {'status': 'staging', 'pid': os.getpid(), 'parent_pid': os.getppid(),
              'started_utc': datetime.now(timezone.utc).isoformat(), 'cache_root': str(destination),
              'script_sha256': sha256_file(__file__), 'config': str(Path(args.config).resolve()),
              'extractor_fingerprint': fingerprint, 'recovered_this_run': 0, 'failures_this_run': [],
              'shard_index': args.shard_index, 'shards': args.shards,
              'selected_recording_ids': [record['recording_id'] for record in selected]}
    last_update = [0.]
    def progress(**update):
        status.update(update, updated_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic() - started)
        try:
            atomic_json(status_path, status)
        except PermissionError as error:
            print(f'Telemetry update skipped: {error}', file=sys.stderr, flush=True)
    progress()
    try:
        staged = (verify_staged_cache(source, destination, records, original_failures, primary_fp, fingerprint)
                  if args.skip_stage else stage_primary_cache(source, destination, records, primary_fp, fingerprint))
        progress(status='loading', staged=staged)
        backend = MuScriptorBackend(config)
        if backend.fingerprint != primary_fp:
            raise ValueError('Primary extractor changed before recovery')
        from muscriptor.events import ProgressEvent
        for record in selected:
            rid = record['recording_id']
            pending = [v for v in ('H', 'S') if not matching_recovery_cache(destination, record, v, fingerprint)]
            if not pending:
                continue
            if rid not in original_failures:
                raise ValueError(f'Unexplained missing primary success: {rid}')
            progress(status='recovering', recording_id=rid, pending=pending)
            if sha256_file(record['audio_path']) != record['audio_sha256']:
                raise ValueError('Source audio changed')
            wave = decode_audio(record['audio_path'], 16000)
            duration = len(wave) / 16000
            if 'H' in pending:
                progress(stage='hidden_features')
                hidden = backend.extract(wave, ('H',))
                write_recovery_cache(destination, record, 'H', fingerprint, hidden, duration,
                                     route='independent_hidden_recovery',
                                     lineage={'primary_failure': original_failures[rid]})
            if 'S' not in pending:
                continue
            is_eos = 'did not emit EOS' in original_failures[rid]['message']
            routes = [(4000, True), (8000, True)] if is_eos else [(2000, False)]
            success, attempts = False, []
            for budget, constrained in routes:
                stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                trace_path = folder / f'{rid}_{budget}_{int(constrained)}_{stamp}.json.gz'
                trace = {'recording_id': rid, 'budget': budget, 'constrained': constrained,
                         'duration': duration, 'started_utc': datetime.now(timezone.utc).isoformat()}
                progress(stage='transcription', token_budget=budget, constrained=constrained)
                def events():
                    for event in backend.transcriber.transcribe((torch.from_numpy(wave), 16000),
                            use_sampling=False, prelude_forcing=True, batch_size=1, no_eos_is_ok=False):
                        if isinstance(event, ProgressEvent) and (time.monotonic() - last_update[0] >= 5 or event.completed == event.total):
                            last_update[0] = time.monotonic()
                            progress(chunks_completed=event.completed, chunks_total=event.total)
                        yield event
                try:
                    with torch.inference_mode(), generation_budget(backend.transcriber, budget) as tokens:
                        trace['generation'] = tokens
                        with (constrained_generation(backend.transcriber) if constrained else nullcontext({})) as constraints:
                            trace['constraints'] = constraints
                            notes, diagnostic = events_to_recovered_notes(events(), duration,
                                                        backend.transcriber._program_for_instrument)
                    if len(tokens['chunks']) != math.ceil(duration / 5.) or not all(c['eos_emitted'] for c in tokens['chunks']):
                        raise RuntimeError('A generated chunk lacks EOS')
                    trace.update(status='ok', note_diagnostics=diagnostic)
                    with gzip.open(trace_path, 'wt', encoding='utf-8') as handle:
                        json.dump(trace, handle, allow_nan=False)
                    cache_diagnostic = {k: v for k, v in diagnostic.items() if k != 'raw_rows'}
                    cache_diagnostic.update(token_budget=budget, constrained=constrained,
                                            chunk_token_counts=[c['token_count'] for c in tokens['chunks']],
                                            all_chunks_emitted_eos=True)
                    if constrained:
                        emitted = int(constraints['total_emitted_tokens'])
                        forced = int(constraints['total_forced_tokens'])
                        generated = emitted - forced
                        interventions = int(constraints['total_interventions'])
                        cache_diagnostic.update(
                            constraint_total_interventions=interventions,
                            constraint_interventions_by_reason=constraints['interventions_by_reason'],
                            constraint_emitted_tokens=emitted,
                            constraint_forced_tokens=forced,
                            constraint_generated_tokens=generated,
                            constraint_intervention_fraction_generated_tokens=interventions / max(1, generated))
                    write_recovery_cache(destination, record, 'S', fingerprint, {'note_events': notes}, duration,
                        route='constrained_greedy_recovery' if constrained else 'bounded_negative_interval_quarantine',
                        diagnostics=cache_diagnostic,
                        lineage={'primary_failure': original_failures[rid], 'trace_path': str(trace_path),
                                 'trace_sha256': sha256_file(trace_path), 'token_budget': budget})
                    success = True
                    status['recovered_this_run'] += 1
                    print(json.dumps({'event': 'recovered', 'recording_id': rid, 'budget': budget,
                                      'constrained': constrained, 'notes': len(notes),
                                      'negative_intervals_dropped': diagnostic['negative_intervals_dropped']}), flush=True)
                    break
                except (RuntimeError, ValueError) as error:
                    if isinstance(error, torch.cuda.OutOfMemoryError):
                        raise
                    trace.update(status='failed', error_type=type(error).__name__, error=str(error))
                    if isinstance(error, RecoveryRejected):
                        trace['note_diagnostics'] = error.diagnostics
                    with gzip.open(trace_path, 'wt', encoding='utf-8') as handle:
                        json.dump(trace, handle, allow_nan=False)
                    attempts.append({'budget': budget, 'constrained': constrained,
                                     'error_type': type(error).__name__, 'message': str(error)})
                    print(json.dumps({'event': 'retry_failed', 'recording_id': rid, **attempts[-1]}), flush=True)
            if not success:
                failure = {'recording_id': rid, 'error_type': attempts[-1]['error_type'],
                           'message': attempts[-1]['message'], 'attempts': attempts}
                status['failures_this_run'].append(failure)
                meta = {'schema': 1, 'recording_id': rid, 'audio_sha256': record['audio_sha256'],
                        'status': 'failed', 'error_type': failure['error_type'],
                        'extractor_fingerprint': fingerprint, 'recovery': {'route': 'exhausted', 'attempts': attempts}}
                _atomic_npz(destination / 'scores' / f'{rid}.npz', note_events=np.empty((0, 5), np.float32),
                            duration=np.asarray(duration, np.float64), metadata=np.asarray(json.dumps(meta)))
            progress(stage='recording_complete')
        # Shards never inspect files another shard may be replacing on Windows.
        # Full-corpus aggregation is a separate read after both workers finish.
        coverage_records = selected if args.shards > 1 else records
        coverage = {v: sum(matching_recovery_cache(destination, r, v, fingerprint) for r in coverage_records) for v in ('S', 'H')}
        failures = []
        for record in coverage_records:
            if not matching_recovery_cache(destination, record, 'S', fingerprint):
                failures.append(next((f for f in status['failures_this_run'] if f['recording_id'] == record['recording_id']),
                                     original_failures.get(record['recording_id'], {'recording_id': record['recording_id']})))
        report = {'split': 'all', 'requested': len(coverage_records), 'views': ['S', 'H'],
                  'completed': status['recovered_this_run'], 'resumed': coverage['S'] - status['recovered_this_run'],
                  'failures': failures, 'coverage': coverage, 'pid': os.getpid(),
                  'elapsed_seconds': time.monotonic() - started, 'policy': fingerprint['recovery_policy'],
                  'shard_index': args.shard_index, 'shards': args.shards,
                  'coverage_scope': 'selected_shard' if args.shards > 1 else 'full_corpus',
                  'corpus_recordings': len(records),
                  'selected_recording_ids': [record['recording_id'] for record in selected]}
        atomic_json(report_path, report)
        completed = all(n == len(coverage_records) for n in coverage.values())
        final_status = ('shard_complete' if completed else 'shard_incomplete') if args.shards > 1 else ('complete' if completed else 'incomplete')
        progress(status=final_status,
                 coverage=coverage, finished_utc=datetime.now(timezone.utc).isoformat())
        selected_complete = all(matching_recovery_cache(destination, r, v, fingerprint)
                                for r in selected for v in ('S', 'H'))
        return 0 if selected_complete else 2
    except BaseException as error:
        progress(status='failed', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
