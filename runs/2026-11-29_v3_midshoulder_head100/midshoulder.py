"""Prepare four shoulder-derived Head conditions and run the archived v3 solver."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
OUT = ROOT / 'outputs/v3_midshoulder_head100_20261129'
PRIOR = ROOT / 'runs/2026-11-28_estimated_head_v3_24'
sys.path.insert(0, str(PRIOR))
import runner as solver

prev, read, write, sha = solver.prev, solver.read, solver.write, solver.sha
search, wrist = solver.search, solver.wrist
MODES = ('official_mid', 'stereo_mid', 'official_right', 'stereo_right')
SHARDS = 8
TRUTH = prev.ref.SOURCE / 'reference.json'


def prepare():
    archive = read(search.RUN / 'evidence/test_search.json')
    for name in ('prepared', 'protocol'):
        assert sha(prev.base.OUT / f'{name}.json') == archive[f'{name}_sha256']
    assert sha(TRUTH) == read(search.RUN / 'evidence/test_results.json')['truth_sha256']
    assert sha(prev.TM) == read(prev.RUN / 'evidence/splits.json')['hashes']['test_manifest']
    cfg = read(prev.base.OUT / 'protocol.json')
    rows = [r for r in read(prev.base.OUT / 'prepared.json')['items'] if r['condition'] == 'rw20000']
    truth = read(TRUTH)
    model, camera = prev.ref.common.setup_model()
    layer = model.layer['neutral']
    rest = (layer.J_regressor @ layer.v_template).detach().numpy()
    cams = [camera(p) for p in prev.ref.camera_files()]
    assert len(rows) == len(truth) == 100
    native = (16, 17)
    ids = [prev.ref.common.NATIVE_IDS.index(i) for i in native]
    batches = [[] for _ in range(SHARDS)]
    for i, row in enumerate(rows):
        official = np.asarray(truth[row['pair']]['gt'])[ids]
        stereo = np.stack([solver.stereo_joint(row, name, cams) for name in ('L_Shoulder', 'R_Shoulder')])
        rotation = np.asarray(row['initial_body_rotation'])
        for side, points in [('official', official), ('stereo', stereo)]:
            for region, point, template in [('mid', points.mean(0), rest[list(native)].mean(0)),
                                            ('right', points[1], rest[17])]:
                mode = f'{side}_{region}'
                head = point + rotation @ (rest[15] - template)
                fields = ('pair', 'points', 'inputs', 'initial_body_rotation')
                batches[i % SHARDS].append(dict({k:row[k] for k in fields},
                    mode=mode, condition='baseline' if mode==MODES[0] else mode,
                    head_position=head.tolist()))
    receipts = []
    for i, batch in enumerate(batches):
        folder = OUT / str(i)
        folder.mkdir(exist_ok=True)
        write(folder / 'prepared.json', dict(items=batch))
        write(folder / 'protocol.json', cfg)
        receipts.append(dict(prepared=sha(folder/'prepared.json'), protocol=sha(folder/'protocol.json')))
    write(RUN / 'evidence/inputs.json', dict(pair_count=len(rows), modes=MODES,
        manifest=sha(prev.TM), truth=sha(TRUTH), archive_prepared=archive['prepared_sha256'],
        cameras=[sha(p) for p in prev.ref.camera_files()], shards=receipts,
        head_weight=cfg['head_position_weight'], head_sigma_m=cfg['head_position_sigma_m'],
        exit_status=0))


def checked_folder(index):
    folder = OUT / str(index)
    expected = read(RUN / 'evidence/inputs.json')['shards'][index]
    for name in expected:
        assert sha(folder / f'{name}.json') == expected[name]
    return folder


def select(folder):
    cfg = read(folder/'protocol.json')
    rows = read(folder/'prepared.json')['items']
    fit = read(folder/'fit_complete.json')
    diagnostic = read(folder/'diagnostic_20000.json')
    assert fit['steps'] == 20000 and fit['exit_status'] == 0
    assert fit['ids'] == diagnostic['ids']
    with np.load(folder/'budget_20000.npz') as archive:
        pack = dict(archive)
    assert not pack['betas'].any()
    assert sha(prev.TM) == read(RUN/'evidence/inputs.json')['manifest']
    pairs = prev.pair_images(prev.TM)
    identities = {r['pair']:r['image_ids'] for r in read(prev.base.GOLD/'evidence/preparation.json')['pairs']}
    model, camera = prev.ref.common.setup_model()
    adapters = [read(p)['input_adapter'] for p in prev.ref.camera_files()]
    poses, records = [], []
    active_pair = None
    with torch.no_grad():
        for i, row in enumerate(rows):
            pair = row['pair']
            assert fit['ids'][i] == [pair, row['condition'], '2d']
            entry = dict(pair=pair, mode=row['mode'], checkpoint=int(pack['selected_step'][i]))
            records.append(entry)
            if entry['checkpoint'] < 0:
                entry['status'] = 'no feasible checkpoint'
                continue
            assert diagnostic['selected_feasible'][i]
            if active_pair != pair:
                eyes = pairs[int(pair[-3:])-1]
                assert [r['id'] for r in eyes] == identities[pair]
                paths = [prev.TM.parent/r['image'] for r in eyes]
                assert [sha(p) for p in paths] == [r['image_sha256'] for r in eyes]
                images = [cv2.imread(str(p)) for p in paths]
                assert all(im is not None for im in images)
                active_pair = pair
            arms = wrist.frame_candidates(row, pack, i, model, camera, images, adapters, cfg)
            baseline = {k:pack[k][i] for k in search.FIELDS}
            wrist_seed = {k:v.copy() for k,v in baseline.items()}
            for (s,e,_), options in zip(wrist.ARMS, arms):
                wrist_seed['body_pose'][[s-1,e-1]] = min(options, key=lambda o:o['loss'])['pose']
            options, probes = search.frame(row, wrist_seed, baseline, model, camera, cfg)
            assert abs(options[0]['loss'] - pack['loss'][i]) < 2e-6
            best = min(options, key=lambda o:o['loss'])
            entry.update(status='ok', index=len(poses), choice=best['name'], loss=best['loss'], probes=probes)
            poses.append({k:best.get(k,baseline[k]) for k in search.FIELDS})
    path = folder/'selected.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, **{k:np.stack([p[k] for p in poses]) for k in search.FIELDS})
    write(folder/'selection.json', dict(rows=records, selected_sha256=sha(path), exit_status=0))


if __name__ == '__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    job = sys.argv[1]
    if job == 'prepare':
        prepare()
    else:
        index = int(sys.argv[2])
        sys.addaudithook(lambda event,args: prev.base.fit.forbid_gt(event,args))
        def exclude_reference(event,args):
            if event=='open' and args and isinstance(args[0], str) and Path(args[0]).name == TRUTH.name:
                raise PermissionError('Official evaluation reference excluded from optimization')
        sys.addaudithook(exclude_reference)
        if job == 'fit':
            solver.OUT = checked_folder(index)
            solver.fit()
        else:
            assert job == 'select'
            select(checked_folder(index))
