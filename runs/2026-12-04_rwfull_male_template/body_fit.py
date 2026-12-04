"""Run the archived v3/v7 fitter with the SMPL-X male mean template."""
import argparse
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import cv2
import torch
from egosmplx_pipeline.io import read, sha, write

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
REFERENCE = ROOT / 'outputs/rwfull_validation_20261204'
NETWORK = RUN.parent / '2026-12-04_dv3_egosmplx_init'


def male_setup(setup):
    def load():
        model, camera = setup()
        layer = model.layer['male']
        return SimpleNamespace(layer=dict(model.layer, neutral=layer), face=layer.faces,
                               joint_idx=model.joint_idx), camera
    return load


def fit(output, method, shard, retry=False):
    v7 = runpy.run_path(str(NETWORK / 'fit.py'))['v7']
    folder = REFERENCE / ('dv3' if method == 'dv3' else 'body') / str(shard)
    prepared = folder / 'prepared.json'
    report = read(folder / 'inputs.json')
    assert sha(prepared) == report['solver_input_sha256']
    items = read(prepared)['items']
    indexed = {row['pair']: row for row in items}
    input_file = REFERENCE / 'body' / f'input_{shard}.json'
    assert sha(input_file) == report['source_sha256']
    source = read(input_file)
    assert list(map(sha, source['cameras'])) == report['camera_sha256']
    assert [r['pair'] for r in source['items']] == list(indexed)
    v7.prepare_row = lambda item, *_: (indexed[item['pair']], None)
    v7.render_selected = lambda *_: None
    setup = male_setup(v7.prev.ref.common.setup_model)
    v7.prev.ref.common.setup_model = v7.prev.base.fit.setup_model = setup
    destination = output / method / str(shard)
    if retry:
        previous = read(destination / 'selection.json')
        failed = {row['pair'] for row in previous['rows'] if row['status'] == 'no feasible checkpoint'}
        assert failed and failed <= indexed.keys()
        bundle = output / 'retry' / method / f'input_{shard}.json'
        source['items'] = [item for item in source['items'] if item['pair'] in failed]
        # The archived validation bundle uses absolute paths.
        assert all(Path(path).is_absolute() for path in source['cameras'])
        assert all(Path(path).is_absolute() for item in source['items'] for path in item['images'])
        write(bundle, source)
        destination, input_file = bundle.parent / str(shard), bundle
        original = v7.prev.base.trial.TorsoOnly

        class PositiveStart(original):
            def __init__(self, rows, cfg, model, camera):
                super().__init__(rows, cfg, model, camera)
                with torch.no_grad():
                    xyz = self.forward()[0][:, self.native_ids]
                    for i, points in enumerate(xyz):
                        transforms = self.transforms[i, :, 2]
                        assert (transforms[:, 2] > 0).all() and self.selected[i].any()
                        z = transforms[:, :3] @ points[self.selected[i]].T + transforms[:, 3, None]
                        shift = ((.01 - z.min(dim=1).values) / transforms[:, 2]).max().clamp_min(0.)
                        self.tr[i, 2] += shift
                        self.initialization[rows[i]['pair']]['depth_start_shift_m'] = shift.item()
                    assert self.objective(self.forward())[1].all()

        select = v7.select

        def select_candidates(*args):
            v7.prev.base.trial.TorsoOnly = original
            return select(*args)

        v7.prev.base.trial.TorsoOnly = PositiveStart
        v7.select = select_candidates
    sys.addaudithook(v7.exclude_references)
    return v7.run(input_file, destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('method', choices=('dv3', 'dv10h_body'))
    parser.add_argument('shard', type=int)
    parser.add_argument('--retry', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sys.exit(fit(args.output.resolve(), args.method, args.shard, args.retry))
