"""Portable entry point for the released training and extraction implementation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'four_view')]


def aggregate_live(args):
    from fourview.song_benchmark import summarize_perturbations, summarize_generators
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose a new output folder for the song-level summary')
    output.mkdir(parents=True, exist_ok=True)
    def read(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))
    for label, folder, manifest_name in [('temporal', args.temporal, 'candidates.json'),
                                         ('lanes', args.lanes, 'manifest.json')]:
        if folder is None:
            continue
        folder = Path(folder)
        rows, manifest = read(folder/'scores.json'), read(folder/manifest_name)
        entries = manifest['charts'] if label == 'temporal' else manifest['entries']
        audits = {(entry['chart_id'], variant['condition'], variant['variant_id']): variant['audit']
                  for entry in entries for variant in entry['variants']}
        for row in rows:
            audit = audits[row['chart_id'], row['condition'], row['variant_id']]
            for name in ('actual_changed_fraction', 'actual_changed_note_fraction'):
                if name in audit:
                    row[name] = audit[name]
        result = summarize_perturbations(rows)
        (output/(label+'.json')).write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    if args.generated:
        result = summarize_generators(read(Path(args.generated)/'scores.json'))
        (output/'generated.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print('Wrote equal-song summaries to', output)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'fourview':
        from fourview.cli import main as run
        return run(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == 'cache-audio':
        from music_chart.audio import main as run
        return run(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('fourview', help='Train, evaluate, render or extract AMT with the original implementation')
    sub.add_parser('cache-audio', help='Extract frozen MERT features')
    command = sub.add_parser('aggregate-live', help='Reaggregate new raw benchmark scores at song level')
    command.add_argument('--temporal', type=Path)
    command.add_argument('--lanes', type=Path)
    command.add_argument('--generated', type=Path)
    command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not any((args.temporal, args.lanes, args.generated)):
        parser.error('At least one score directory is required')
    aggregate_live(args)


if __name__ == '__main__':
    main()
