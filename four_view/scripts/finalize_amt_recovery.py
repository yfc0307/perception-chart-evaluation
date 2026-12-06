"""Aggregate independent recovery workers before the full integrity audit."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / 'src')]

import numpy as np
from fourview.amt import _records
from fourview.amt_recovery import recovery_fingerprint, matching_recovery_cache
from fourview.config import load_config
from fourview.status_io import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    cache = Path(config['data']['view_cache_dir'])
    fp = json.loads((cache / 'amt_extraction.json').read_text(encoding='utf-8'))['extractor_fingerprint']
    if recovery_fingerprint(fp['primary_extractor']) != fp:
        raise ValueError('Recovery implementation changed after caches were created')
    records = _records(config, 'all', None)
    coverage, routes, failures, details = Counter(), Counter(), [], []
    for record in records:
        rid = record['recording_id']
        for view, folder in [('S', 'scores'), ('H', 'hidden')]:
            if not matching_recovery_cache(cache, record, view, fp):
                failures.append({'recording_id': rid, 'view': view, 'error_type': 'UnresolvedRecovery',
                                 'message': 'Missing or explicitly failed recovery cache'})
                continue
            coverage[view] += 1
            with np.load(cache / folder / f'{rid}.npz', allow_pickle=False) as archive:
                meta = json.loads(str(archive['metadata'].item()))
                route = meta['recovery']['route']
                routes[f'{view}:{route}'] += 1
                if view == 'S' and route != 'primary_reuse':
                    with gzip.open(meta['recovery']['trace_path'], 'rt', encoding='utf-8') as handle:
                        trace = json.load(handle)
                    constraints = trace.get('constraints', {})
                    details.append({'recording_id': rid, 'split': record['split'], 'route': route,
                                    'notes': len(archive['note_events']), 'budget': trace['budget'],
                                    'chunks': len(trace['generation']['chunks']),
                                    'negative_intervals_dropped': trace['note_diagnostics']['negative_intervals_dropped'],
                                    'constraint_interventions': constraints.get('total_interventions', 0),
                                    'constraint_interventions_by_reason': constraints.get('interventions_by_reason', {}),
                                    'raw_trace': meta['recovery']['trace_path']})
    if failures:
        atomic_json(ROOT / 'artifacts' / 'amt_recovery_unresolved.json', {'coverage': dict(coverage), 'failures': failures})
        print(json.dumps({'coverage': dict(coverage), 'unresolved': len(failures)}))
        return 2
    report = {'split': 'all', 'requested': len(records), 'views': ['S', 'H'],
              'completed': len(details), 'resumed': routes['S:primary_reuse'], 'failures': [],
              'coverage': dict(coverage), 'policy': fp['recovery_policy'],
              'finished_utc': datetime.now(timezone.utc).isoformat()}
    atomic_json(cache / 'amt_last_report.json', report)
    summary = {**report, 'routes': dict(routes), 'recovered_records': details,
               'negative_intervals_dropped': sum(r['negative_intervals_dropped'] for r in details),
               'cache_root': str(cache), 'extractor_fingerprint': fp,
               'note': 'Recovery establishes valid complete outputs, not independently measured transcription accuracy.'}
    atomic_json(ROOT / 'artifacts' / 'amt_recovery_summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('recovered_records', 'extractor_fingerprint')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
