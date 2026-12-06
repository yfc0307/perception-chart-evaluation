"""Rebuild the published chart inputs from user-supplied, hash-matched osu files.

The public manifest supplies the original selection, timing reference and split.
This command does not re-query ranked status, estimate musical timing or invent
the private collection audit used in the original study.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from music_chart.osu import parse_osu, note_content_hash, make_bars, encode_chart
from music_chart.preprocess import sha256_file, audio_duration, _find_ffprobe


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def prepare(source, output, manifest, ffprobe=None):
    source, output, manifest = [Path(p).resolve() for p in (source, output, manifest)]
    if not source.is_dir() or output.exists():
        raise ValueError('Source must exist and output must be a new directory')
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Source and output must be separate directories')
    rows = read_rows(manifest)
    expected = {int(row['beatmap_id']): row for row in rows}
    if len(expected) != len(rows) or any(i <= 0 for i in expected):
        raise ValueError('Published Beatmap IDs must be positive and unique')
    found, audio_hashes, unmatched = {}, {}, []
    for path in sorted(source.rglob('*.osu')):
        try:
            chart = parse_osu(path)
        except (ValueError, UnicodeError):
            continue
        bid = chart.metadata['beatmap_id']
        if bid not in expected:
            continue
        row = expected[bid]
        if sha256_file(path) != row['chart_sha256']:
            unmatched.append(bid)
            continue
        audio = (path.parent / chart.audio_filename.replace('\\', '/')).resolve()
        if source not in audio.parents or not audio.is_file():
            raise ValueError(f'Missing or escaping audio reference for BeatmapID {bid}')
        digest = audio_hashes.setdefault(audio, sha256_file(audio))
        if digest != row['audio_sha256']:
            raise ValueError(f'Audio hash differs for BeatmapID {bid}')
        if note_content_hash(chart.notes) != row['content_sha256']:
            raise ValueError(f'Parsed note content differs for BeatmapID {bid}')
        if 'rec_' + digest[:16] != row['audio_file_id']:
            raise ValueError(f'Audio-file identity differs for BeatmapID {bid}')
        found.setdefault(bid, (chart, audio, row))
    missing = sorted(set(expected) - set(found))
    if missing:
        raise ValueError(f'{len(missing)} published charts missing or different bytes, first IDs: {missing[:20]}. '
                         'Current redownloads may have changed. Do not relabel changed files as exact reproduction.')
    probe = _find_ffprobe(ffprobe)
    grouped = defaultdict(list)
    for chart, audio, row in found.values():
        grouped[row['audio_file_id']].append((chart, audio, row))
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + '.building-', dir=output.parent))
    (staging / 'charts').mkdir()
    records, charts, groups = [], [], defaultdict(list)
    for rid, entries in sorted(grouped.items()):
        entries.sort(key=lambda item: item[0].metadata['beatmap_id'])
        reference_bid = entries[0][2]['reference_beatmap_id']
        references = [item for item in entries if item[0].metadata['beatmap_id'] == reference_bid]
        if len(references) != 1:
            raise ValueError(f'Published reference chart missing for {rid}')
        reference, _, refrow = references[0]
        timing = reference.timing_points
        first = min(chart.notes[0].start_ms for chart, _, _ in entries)
        last = max(chart.last_event_ms for chart, _, _ in entries)
        bars = make_bars(timing, first, last)
        audio = min((a for _, a, _ in entries), key=str)
        duration = audio_duration(audio, probe)
        if abs(duration - refrow['duration_seconds']) > 1e-5:
            raise ValueError(f'Container duration differs for {rid}')
        song = refrow['song_id']
        split = 'val' if refrow['split'] == 'validation' else refrow['split']
        if any(row['song_id'] != song or row['split'] != refrow['split'] for _, _, row in entries):
            raise ValueError('Inconsistent published song/split mapping')
        retained_ids = []
        for chart, _, row in entries:
            arrays = encode_chart(chart, bars, timing)
            cid = 'chart_' + hashlib.sha256((rid + row['content_sha256']).encode()).hexdigest()[:24]
            if cid != row['chart_id']:
                raise ValueError('Chart identity differs after feature preparation')
            if (len(arrays['bar_features']), len(arrays['event_masks']), len(chart.notes)) != (
                row['n_bars'], row['n_events'], row['n_notes']):
                raise ValueError(f'Feature counts differ for {cid}')
            np.savez_compressed(staging / 'charts' / (cid + '.npz'), **arrays)
            retained_ids.append(cid)
            charts.append({'chart_id': cid, 'recording_id': rid, 'split_group_id': song, 'split': split,
                           'chart_cache_path': 'charts/' + cid + '.npz', 'chart_path': str(chart.path.resolve()),
                           'audio_path': str(audio), 'metadata': chart.metadata, 'sr': row['sr'],
                           'chart_sha256': row['chart_sha256'], 'content_sha256': row['content_sha256'],
                           'n_bars': row['n_bars'], 'n_events': row['n_events'], 'n_notes': row['n_notes']})
        records.append({'recording_id': rid, 'split_group_id': song, 'split': split,
                        'audio_path': str(audio), 'audio_sha256': refrow['audio_sha256'],
                        'duration_seconds': duration, 'chart_ids': retained_ids,
                        'reference_chart_id': refrow['reference_chart_id'], 'reference_beatmap_id': reference_bid,
                        'reference_chart_sha256': refrow['reference_chart_sha256']})
        groups[song].append(rid)
    for filename, values, key in [('recordings.jsonl', records, 'recording_id'), ('charts.jsonl', charts, 'chart_id')]:
        (staging / filename).write_text(''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in sorted(values, key=lambda v:v[key])), encoding='utf-8')
    split_by_song = {r['split_group_id']: r['split'] for r in records}
    write_json(staging / 'split_manifest.json', {'schema_version': 1, 'seed': 20261202,
        'method': 'Original published song assignment, no new random split',
        'groups': [{'split_group_id': song, 'split': split_by_song[song], 'recording_ids': ids}
                   for song, ids in sorted(groups.items())]})
    report = {'status': 'complete', 'source_selection': 'published ranked chart IDs and source hashes',
              'public_manifest_sha256': sha256_file(manifest), 'charts': len(charts), 'audio_files': len(records),
              'songs': len(groups), 'new_ranked_status_query': False, 'new_split': False,
              'source_audio_and_chart_hashes_verified': True, 'source_writes': False,
              'scope': 'Rebuilt features from verified public source identities. Original private collection audit is not recreated.'}
    write_json(staging / 'audit.json', report)
    staging.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/processed')
    parser.add_argument('--manifest', type=Path, default=ROOT/'data/ranked_charts.jsonl')
    parser.add_argument('--ffprobe')
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.manifest, args.ffprobe), indent=2))


if __name__ == '__main__':
    main()
