"""Use the male SMPL-X layer throughout the archived DV10h postprocessing stages."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
from egosmplx_pipeline.io import read, sha

from body_fit import RUN, male_setup

PRIOR = RUN.parent / '2026-12-04_dv10h_egosmplx_init' / 'post.py'
SPEC = importlib.util.spec_from_file_location('dv10h_postprocess', PRIOR)
post = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(post)


def completed_body(output, method, shard):
    results = {}
    receipts = []
    for base in (output, output / 'retry'):
        folder = base / method / str(shard)
        if not folder.is_dir():
            continue
        select = read(folder / 'selection.json')
        completed = read(folder / 'fit_complete.json')
        assert completed['exit_status'] == 0 and completed['steps'] == 20000
        rowset = read(folder / 'prepared.json')['items']
        initialization = read(folder / 'initialization.json')
        assert [row['pair'] for row in rowset] == [row['pair'] for row in select['rows']]
        if select['selected_sha256'] is None:
            continue
        archive = folder / 'selected.npz'
        assert sha(archive) == select['selected_sha256']
        receipts.append(dict(poses_sha256=sha(archive), prepared_sha256=sha(folder / 'prepared.json')))
        with np.load(archive, allow_pickle=False) as fitted:
            for row_index, (row, pick) in enumerate(zip(rowset, select['rows'])):
                key = row['pair']
                if pick['status'] != 'ok':
                    continue
                assert key not in results
                index = pick['index']
                params = {name: fitted[name][index] for name in ('body_pose', 'global0', 'betas', 'delta', 'translation')}
                assert not params['betas'].any()
                assert not np.asarray(initialization['initial_parameters'][0][row_index]).any()
                results[key] = dict(row=row, params=params, selection=pick,
                                    initial_bodyvar=initialization['initial_parameters'][0][row_index],
                                    initial_translation=initialization['initial_parameters'][2][row_index])
    return results, receipts


def cases_for_v10h(output, shard):
    directory = output / 'dv10h_body' / str(shard)
    data = read(output / 'manifests' / f'{shard}.json')
    body, receipts = completed_body(output, 'dv10h_body', shard)
    cameras = list(map(Path, data['cameras']))
    cases = {}
    for sample in data['items']:
        key = sample['pair']
        case = body[key]
        params, row = case['params'], case['row']
        pose = np.vstack([params[name].reshape(-1, 3) for name in ('body_pose', 'delta', 'translation')]
                         + [np.zeros((30, 3), np.float32)])
        pack = {name: params[name] for name in ('global0', 'betas')}
        # The shared restart fitter accepts explicit pose and beta seeds for its fixed layer.
        row = dict(row, ego_body_pose=np.zeros((21, 3)).tolist(), ego_betas=np.zeros(10).tolist())
        views = [np.asarray(row['inputs']['views'][eye]['camera']['left_to_view']) for eye in post.SIDES]
        cases[key] = dict(row=row, body=pose, pack=pack, views=views, body_result=case['selection'],
                          image_paths=list(map(Path, sample['images'])),
                          initial_bodyvar=case['initial_bodyvar'], initial_translation=case['initial_translation'])
    assert len(cases) == len(body) == len(data['items'])
    return cases, cameras, read(directory / 'protocol.json'), receipts


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] in {'early', 'seed', 'select'}:
        common = post.arm_modules().src.v3.ref.common
        common.setup_model = male_setup(common.setup_model)
        post.body_cases = cases_for_v10h
    post.main()
