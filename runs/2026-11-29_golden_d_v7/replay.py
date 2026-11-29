"""Prepare the frozen v7 stereo inputs and verify the replay against the archived v3 selections."""
import argparse
from pathlib import Path

import numpy as np
import torch

from method import MANIFEST, ROOT, archived, prev, read, sha, write

OUT = ROOT/'outputs/golden_d_v7_rw100'
REFERENCE = ROOT/'runs/2026-11-29_v3_midshoulder_head100'


def prepare():
    receipt = read(REFERENCE/'evidence/inputs.json')
    assert sha(prev.TM)==receipt['manifest']
    assert sha(prev.base.OUT/'prepared.json')==receipt['archive_prepared']
    paths = prev.ref.camera_files()
    assert [sha(p) for p in paths]==receipt['cameras']
    pairs = prev.pair_images(prev.TM)
    records = {r['pair']:r['image_ids'] for r in read(prev.base.GOLD/'evidence/preparation.json')['pairs']}
    batches = [[] for _ in range(archived.SHARDS)]
    for i,row in enumerate(r for r in read(prev.base.OUT/'prepared.json')['items'] if r['condition']=='rw20000'):
        pair = row['pair']
        views = pairs[int(pair[-3:])-1]
        assert [eye['id'] for eye in views]==records[pair]
        images = [prev.TM.parent/eye['image'] for eye in views]
        assert [sha(p) for p in images]==[eye['image_sha256'] for eye in views]
        assert np.allclose(row['inputs']['views']['left']['camera']['left_to_view'],np.eye(4))
        batches[i%archived.SHARDS].append(dict(pair=pair,images=[str(p) for p in images],
            left_to_right=row['inputs']['views']['right']['camera']['left_to_view'],
            points=[{k:p[k] for k in ('name','xy','valid')} for p in row['points']]))
    assert sum(map(len,batches))==100
    OUT.mkdir(parents=True,exist_ok=False)
    for i,items in enumerate(batches):
        write(OUT/f'input_{i}.json',dict(cameras=[str(p) for p in paths],items=items))


def verify():
    torch.set_num_threads(1)
    truth_path = archived.TRUTH
    result_path = REFERENCE/'evidence/results.json'
    assert sha(truth_path)==read(REFERENCE/'evidence/inputs.json')['truth']
    truth = read(truth_path)
    published = {r['pair']:r['scores']['stereo_mid'] for r in read(result_path)['rows']}
    model,_ = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    obs = prev.ref.common.OBS
    natives = np.asarray(prev.ref.common.NATIVE_IDS)[obs]
    rows = []
    for i in range(archived.SHARDS):
        base = archived.checked_folder(i)
        replay = OUT/str(i)
        old_rows = {r['pair']:r for r in read(base/'prepared.json')['items'] if r['mode']=='stereo_mid'}
        old = {r['pair']:r for r in read(base/'selection.json')['rows'] if r['mode']=='stereo_mid'}
        result = read(replay/'selection.json')
        assert result['exit_status']==0 and result['selected_sha256']==sha(replay/'selected.npz')
        new_rows = {r['pair']:r for r in read(replay/'prepared.json')['items']}
        with np.load(base/'selected.npz') as stored, np.load(replay/'selected.npz') as new:
            for row in result['rows']:
                pair = row['pair']
                assert row['status']=='ok'
                for key in ('head_position','initial_body_rotation','points'):
                    assert new_rows[pair][key]==old_rows[pair][key], (pair,key)
                ref = old[pair]
                expected = {name:stored[name][ref['index']] for name in stored.files}
                delta = max(float(np.max(abs(new[k][row['index']]-v))) for k,v in expected.items())
                predicted = prev.ref.full_joints(new,layer,row['index'])[natives]
                gt = np.asarray(truth[pair]['gt'])[obs]
                error = 1000*np.linalg.norm(predicted-gt,axis=1)
                pa = float(1000*np.linalg.norm(prev.align(predicted,gt)-gt,axis=1).mean())
                assert abs(pa-published[pair]['pa_mm'])<.01
                assert abs(float(error.mean())-published[pair]['nonpa_mm'])<.01
                assert row['choice']==ref['choice'] and row['checkpoint']==ref['checkpoint']
                rows.append(dict(pair=pair,choice=row['choice'],checkpoint=row['checkpoint'],
                                 max_parameter_delta=delta,pa_mm=pa,nonpa_mm=float(error.mean()),
                                 squared_joint_error_mm2=float((error**2).sum())))
    assert len(rows)==100 and len({r['pair'] for r in rows})==100
    summary = dict(pairs=len(rows), pa_mm=float(np.mean([r['pa_mm'] for r in rows])),
                   nonpa_mm=float(np.mean([r['nonpa_mm'] for r in rows])),
                   rmse_mm=float(np.sqrt(sum(r['squared_joint_error_mm2'] for r in rows)/(len(rows)*len(obs)))),
                   max_parameter_delta=max(r['max_parameter_delta'] for r in rows))
    result = dict(method='golden-d-2d-v7',summary=summary,rows=rows,
                  reference_results_sha256=sha(result_path),exit_status=0)
    write(OUT/'verification.json',result)
    print(summary)


def check():
    manifest = read(MANIFEST)
    assert read(ROOT/'configs/golden_d.current.json')==manifest
    previous = ROOT/manifest['body_manifest']
    assert sha(previous)==manifest['body_manifest_sha256']
    for spec in (manifest,read(previous)):
        for entry in spec['locked_files']:
            assert sha(ROOT/entry['path'])==entry['sha256'],entry['path']
    print('Verified v7 and inherited v3 file hashes')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','verify','check'))
    parser.add_argument('--out',type=Path,default=OUT)
    args = parser.parse_args()
    OUT = args.out.resolve()
    {'prepare':prepare,'verify':verify,'check':check}[args.stage]()
