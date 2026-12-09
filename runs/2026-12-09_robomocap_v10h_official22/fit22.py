"""Use the archived v10h fitting stages with a 22-point observation row."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
TWELVE_RUN = ROOT / 'runs/2026-12-09_robomocap_v10h_official2d'


def use_head_projection(problem_class):
    original = problem_class.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        # The metric-group masks built by the original constructor retain Head.
        # Only the positive-Z guard exempts this signed-angle synthetic sample.
        head = self.native_ids == 15
        assert len(self.native_ids) == 22 and int(head.sum()) == 1
        assert bool(self.valid[:, :, head].all())
        assert bool(self.group_ids['body'][:, head].all())
        self.selected = self.selected & ~head[None, :]

    problem_class.__init__ = init


def extend_body_row(method):
    original = method.prepare_row

    def prepare(item, cameras, rest):
        core = [point for point in item['points'] if 'native_index' not in point]
        extras = [point for point in item['points'] if 'native_index' in point]
        row, reason = original(dict(item, points=core), cameras, rest)
        row['points'].extend(dict(point, group='body', index=None, accepted=False) for point in extras)
        assert sorted(point['native_index'] for point in row['points']) == list(range(22))
        return row, reason

    method.prepare_row = prepare


def run(stage, out):
    sys.path.insert(0, str(out))
    import run_v10h as adapter

    sys.addaudithook(adapter.exclude_labels)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    method = adapter.load('robo_v7_22', ROOT / 'runs/2026-11-29_golden_d_v7/method.py')
    use_head_projection(method.prev.base.fit.Problem)
    if stage == 'body':
        extend_body_row(method)
        method.render_selected = lambda *args: None
        sys.addaudithook(method.exclude_references)
        sys.exit(method.run(out / 'body/input_0.json', out / 'body/0'))
    if stage == 'early':
        stages, _ = adapter.pipeline(ROOT, out)
        stages.early(0)
    else:
        finish = adapter.load('robo_22_finish', TWELVE_RUN / 'finish.py')
        finish.select(ROOT, out, adapter)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('body','early','select'))
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.stage, args.out.resolve())
