"""Validate external selected generator exports before importing their charts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'four_view'), str(ROOT/'four_view/scripts')]
from music_chart.audio import sha256_file
from music_chart.osu import parse_osu
from prepare_generated_chart_evaluation import encode_generated


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def make_inventory(source_root, parent_test, processed):
    source_root, parent_test, processed = map(lambda p:Path(p).resolve(), (source_root, parent_test, processed))
    parent = read(parent_test/'candidates.json')
    evaluation = read(parent_test/'evaluation.json')
    if evaluation['status'] != 'passed' or evaluation['candidates_sha256'] != sha256_file(parent_test/'candidates.json'):
        raise ValueError('Parent temporal test did not pass or changed')
    targets = sorted({c['recording_id'] for c in parent['charts'] if c['variants']})
    records = {r['recording_id']:r for r in (json.loads(line) for line in (processed/'recordings.jsonl').read_text(encoding='utf-8').splitlines())}
    charts = {r['chart_id']:r for r in (json.loads(line) for line in (processed/'charts.jsonl').read_text(encoding='utf-8').splitlines())}
    result = {'targets': targets, 'generators': {}}
    for generator in ('mug','mapper'):
        rows = []
        for rid in targets:
            record = records[rid]
            chart_path = source_root/generator/rid/'original/generated.osu'
            metadata_path = source_root/generator/'_metadata/generation'/f'{rid}.json'
            meta = read(metadata_path)
            chart = parse_osu(chart_path)
            audio_path = (chart_path.parent/chart.audio_filename.replace('\\','/')).resolve()
            if source_root not in audio_path.parents:
                raise ValueError('Generated audio reference escapes source root')
            checks = {
                'completed': meta['status']=='completed',
                'recording_id': meta['song_id']==rid,
                'manifest_audio_sha': meta['audio_sha256']==record['audio_sha256'],
                'audio_file_sha': sha256_file(audio_path)==record['audio_sha256'],
                'chart_file_sha': sha256_file(chart_path)==meta['chart_sha256']==meta['selected']['sha256'],
                'ranked_reference_sha': meta['reference_chart_sha256']==record['reference_chart_sha256'],
                'within_tolerance': meta['selected']['within_tolerance'] and
                                    abs(meta['star_rating']-meta['target_sr'])<=meta['sr_tolerance'],
            }
            if not all(checks.values()):
                raise ValueError(f'Failed generated provenance check for {generator}/{rid}: {checks}')
            refpath = Path(charts[record['reference_chart_id']]['chart_cache_path'])
            if not refpath.is_absolute():
                refpath = processed/refpath
            with np.load(refpath, allow_pickle=False) as cached:
                timing = cached['timing_points']
            arrays, _, _ = encode_generated(chart_path, timing, record['duration_seconds'])
            checks['reference_timing_equal'] = True
            rows.append({'recording_id': rid, 'model': meta['model'], 'chart_path':str(chart_path),
                         'audio_path':str(audio_path), 'metadata_path':str(metadata_path),
                         'chart_sha256':meta['chart_sha256'], 'audio_sha256':record['audio_sha256'],
                         'target_sr':meta['target_sr'], 'star_rating':meta['star_rating'], 'checks':checks,
                         'encoding_check':{'status':'passed','bars':len(arrays['bar_features'])}})
        result['generators'][generator] = {'count':len(rows),'all_checks_passed':True,'rows':rows}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--parent-test',type=Path,default=ROOT/'four_view/artifacts/bar_shuffle_v1/test')
    parser.add_argument('--processed',type=Path,default=ROOT/'artifacts/processed')
    parser.add_argument('--output',type=Path,default=ROOT/'four_view/artifacts/generated_evaluation_preflight/source_inventory.json')
    args=parser.parse_args()
    if args.output.exists():
        raise ValueError('Inventory destination already exists')
    result=make_inventory(args.source_root,args.parent_test,args.processed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Validated generated exports for',len(result['targets']),'audio files')


if __name__=='__main__':
    main()
